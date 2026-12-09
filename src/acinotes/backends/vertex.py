"""Backend `vertex`: modelos en Google Cloud (Vertex AI).

Hay dos formas de hablar con Vertex AI, y el campo `api` de la configuración elige cuál:

    api: genai              -> modelos propios de Google, con la librería `google-genai`
    api: openai_compatible  -> modelos abiertos de Model Garden (jueces), con la librería
                               `openai` apuntando al endpoint de Vertex compatible con OpenAI

Credenciales (sección 11 y conversación sobre credenciales):
- NUNCA están en un fichero del proyecto. Se obtienen con google.auth.default(), que las
  busca en el entorno: en Colab, tras google.colab.auth.authenticate_user(); en un
  ordenador, tras `gcloud auth application-default login`.
- Se pasan explícitamente al cliente (evita el error 404 de metadata.google.internal).
- El ID del proyecto sale de la variable de entorno de project.yaml (GOOGLE_CLOUD_PROJECT).

Este módulo no se ha podido ejecutar contra Google Cloud en el entorno donde se escribió:
las pruebas usan clientes simulados. Se comprueba en Colab con el notebook 02.
"""

from __future__ import annotations

import math
import time

from acinotes.backends.base import Backend, Respuesta
from acinotes.config import proyecto_google_cloud

# Permiso ("scope") que se pide a las credenciales: acceso a los servicios de Google Cloud.
AMBITO_CLOUD = "https://www.googleapis.com/auth/cloud-platform"
# Códigos HTTP que indican un problema pasajero: vale la pena reintentar.
# 429 = demasiadas peticiones; 500/502/503/504 = error temporal del servidor.
CODIGOS_REINTENTABLES = {429, 500, 502, 503, 504}


# ---------------------------------------------------------------------------
# 1. Piezas que hablan con Google (separadas para poder simularlas en las pruebas)
# ---------------------------------------------------------------------------
def _credenciales():
    """Credenciales de Google Cloud del entorno (nunca de un fichero del proyecto).

    google.auth.default (librería google-auth) devuelve (credenciales, proyecto).
    El proyecto que devuelve se ignora: usamos el de la variable de entorno.
    """
    import google.auth

    credenciales, _ = google.auth.default(scopes=[AMBITO_CLOUD])
    return credenciales


def _refrescar(credenciales) -> str:
    """Devuelve un token de acceso válido, renovándolo si ha caducado (duran ~1 hora)."""
    from google.auth.transport.requests import Request

    if not credenciales.valid:
        credenciales.refresh(Request())
    return credenciales.token


def _crear_cliente_genai(proyecto: str, region: str, credenciales):
    """Cliente de la librería google-genai configurado para Vertex AI."""
    from google import genai

    return genai.Client(vertexai=True, project=proyecto, location=region, credentials=credenciales)


def _crear_cliente_openai(url_base: str, token: str):
    """Cliente de la librería openai apuntando al endpoint de Vertex (no a OpenAI)."""
    from openai import OpenAI

    return OpenAI(base_url=url_base, api_key=token)


def url_openai_compatible(proyecto: str, region: str) -> str:
    """Dirección del endpoint de Vertex compatible con OpenAI.

    La región "global" usa el dominio sin prefijo; las demás, "<región>-aiplatform...".
    """
    dominio = "aiplatform.googleapis.com" if region == "global" else f"{region}-aiplatform.googleapis.com"
    return f"https://{dominio}/v1/projects/{proyecto}/locations/{region}/endpoints/openapi"


def semilla_int32(semilla: int) -> int:
    """Semilla válida para Vertex, que solo acepta enteros con signo de 32 bits (0 a 2.147.483.647).

    semilla_de_nota (generate.py) da números de 0 a 4.294.967.295 (32 bits sin signo): la
    mitad no caben. `%` (resto de la división, de serie) los lleva al rango válido.
    Las semillas que ya cabían no cambian, así que una ejecución a medias se reanuda igual.
    En predictions.jsonl se sigue guardando la semilla original (la de semilla_de_nota).
    """
    return semilla % 2**31


def _es_reintentable(error: Exception) -> bool:
    """¿Es un error pasajero (límite de peticiones, servidor ocupado, conexión)?"""
    # Las librerías guardan el código HTTP con nombres distintos: probamos los habituales.
    for atributo in ("code", "status_code", "status"):
        valor = getattr(error, atributo, None)
        if isinstance(valor, int) and valor in CODIGOS_REINTENTABLES:
            return True
    # type(error).__name__ es el nombre de la clase del error, p. ej. "RateLimitError".
    nombre = type(error).__name__
    return any(pista in nombre for pista in ("RateLimit", "Timeout", "Connection", "Unavailable"))


def probabilidades_tras_prefijo(contenido: list, prefijo: str, candidatos: list[str]) -> tuple[dict, bool]:
    """Lee las probabilidades de los candidatos en el token que sigue a `prefijo`.

    `contenido` es la lista de tokens de la respuesta con sus alternativas (logprobs de la
    API compatible con OpenAI): cada elemento tiene .token, .logprob y .top_logprobs.

    Ejemplo: respuesta "Score: 4", tokenizada como ["Score", ":", " 4"]. Al llegar a " 4"
    el texto anterior ya contiene "Score:", y " 4" sin espacios es "4", un candidato: se
    suman las probabilidades de sus alternativas que también sean candidatos.

    Lección de la sección 11: según el tokenizador, el espacio antes de la cifra puede ir
    pegado a ella (" 4") o ser un token aparte (" " y luego "4"). Por eso se quitan los
    espacios (.strip()) y se juntan " 4" y "4" como la misma cifra.

    Si el modelo no escribió el prefijo, se usa el primer token que sea un candidato.
    Devuelve ({candidato: probabilidad}, prefijo_encontrado).
    """
    def leer(entrada) -> dict:
        probs = {c: 0.0 for c in candidatos}
        for alternativa in entrada.top_logprobs or []:
            limpio = alternativa.token.strip()
            if limpio in probs:
                # math.exp convierte la log-probabilidad en probabilidad (exp(-0.1) ≈ 0.90).
                probs[limpio] += math.exp(alternativa.logprob)
        elegido = entrada.token.strip()
        if probs.get(elegido) == 0.0:
            probs[elegido] = math.exp(entrada.logprob)
        return probs

    acumulado = ""
    for entrada in contenido:
        if prefijo.strip().lower() in acumulado.lower() and entrada.token.strip() in candidatos:
            return leer(entrada), True
        acumulado += entrada.token
    for entrada in contenido:                      # plan B: sin prefijo
        if entrada.token.strip() in candidatos:
            return leer(entrada), False
    return {c: 0.0 for c in candidatos}, False


def con_reintentos(funcion, reintentos: int, espera_inicial: float):
    """Llama a `funcion()`; si falla por un error pasajero, espera y lo vuelve a intentar.

    La espera se duplica en cada intento (2 s, 4 s, 8 s...): "espera exponencial".
    Los errores que no son pasajeros (p. ej. credenciales mal) se lanzan enseguida.
    """
    espera = espera_inicial
    for intento in range(reintentos + 1):
        try:
            return funcion()
        except Exception as error:   # noqa: BLE001  (se filtra justo debajo)
            if intento == reintentos or not _es_reintentable(error):
                raise
            print(f"  Error pasajero ({type(error).__name__}); reintento en {espera:.0f} s")
            time.sleep(espera)
            espera *= 2


# ---------------------------------------------------------------------------
# 2. El backend
# ---------------------------------------------------------------------------
class BackendVertex(Backend):

    def __init__(self, alias: str, cfg_modelo: dict, cfg: dict):
        super().__init__(alias, cfg_modelo, cfg)
        if not cfg_modelo.get("model_id"):
            raise ValueError(f"El modelo '{alias}' no tiene model_id en la configuración")
        self.api = cfg_modelo.get("api", "genai")
        if self.api not in ("genai", "openai_compatible"):
            raise ValueError(f"api '{self.api}' no válida para '{alias}': usa genai u openai_compatible")

        opciones_api = cfg["project"]["api"]
        self.reintentos = opciones_api["reintentos"]
        self.espera_inicial = opciones_api["espera_inicial_segundos"]

        self.proyecto = proyecto_google_cloud(cfg)
        self.region = cfg_modelo.get("region") or "global"
        self.credenciales = _credenciales()
        if self.api == "genai":
            self.cliente = _crear_cliente_genai(self.proyecto, self.region, self.credenciales)
        else:
            self.url = url_openai_compatible(self.proyecto, self.region)
            self.cliente = _crear_cliente_openai(self.url, _refrescar(self.credenciales))

    # ------------------------------------------------------------------
    def contar_tokens(self, mensajes: list[dict], cfg_generacion: dict) -> int:
        """Estimación del tamaño del prompt: 1 token ≈ 3 caracteres (por exceso).

        Solo se usa para comprobar que el prompt cabe en el contexto, que en estos
        modelos es enorme (cientos de miles de tokens): una estimación basta y evita
        una llamada extra a la API por nota. Los tokens reales los da la respuesta.
        """
        return sum(len(m["content"]) for m in mensajes) // 3

    def generate(self, mensajes: list[dict], cfg_generacion: dict) -> Respuesta:
        if self.api == "genai":
            return self._generar_genai(mensajes, cfg_generacion)
        return self._generar_openai(mensajes, cfg_generacion)

    # ------------------------------------------------------------------
    # Modelos de Google (google-genai)
    # ------------------------------------------------------------------
    @staticmethod
    def _mensajes_a_genai(mensajes: list[dict]) -> tuple[str | None, list[dict]]:
        """Traduce nuestros mensajes al formato de google-genai.

        Diferencias: el mensaje de sistema va aparte (system_instruction) y el papel
        "assistant" se llama "model". Cada mensaje lleva su texto dentro de "parts".
        """
        sistema = None
        contenidos = []
        for mensaje in mensajes:
            if mensaje["role"] == "system":
                sistema = mensaje["content"]
                continue
            papel = "model" if mensaje["role"] == "assistant" else "user"
            contenidos.append({"role": papel, "parts": [{"text": mensaje["content"]}]})
        return sistema, contenidos

    def _generar_genai(self, mensajes: list[dict], cfg_generacion: dict) -> Respuesta:
        sistema, contenidos = self._mensajes_a_genai(mensajes)
        configuracion = dict(cfg_generacion["parametros"])     # los del fabricante (vacío = por defecto)
        configuracion["seed"] = semilla_int32(cfg_generacion["semilla"])
        # include_thoughts: que devuelva también el resumen del razonamiento, para guardarlo aparte.
        configuracion["thinking_config"] = {"include_thoughts": True}
        if sistema:
            configuracion["system_instruction"] = sistema
        limite_total = self.cfg_modelo.get("max_tokens_salida_total")
        if limite_total:
            configuracion["max_output_tokens"] = limite_total

        inicio = time.perf_counter()
        respuesta = con_reintentos(
            lambda: self.cliente.models.generate_content(
                model=self.cfg_modelo["model_id"], contents=contenidos, config=configuracion,
            ),
            self.reintentos, self.espera_inicial,
        )
        segundos = time.perf_counter() - inicio
        return self._leer_respuesta_genai(respuesta, segundos)

    @staticmethod
    def _leer_respuesta_genai(respuesta, segundos: float) -> Respuesta:
        """Saca texto, razonamiento, tokens y motivo de fin de una respuesta de google-genai."""
        uso = respuesta.usage_metadata
        # `or 0`: si el valor viene vacío (None), usamos 0.
        tokens_entrada = (getattr(uso, "prompt_token_count", None) or 0) if uso else 0
        tokens_nota = (getattr(uso, "candidates_token_count", None) or 0) if uso else 0
        tokens_razon = (getattr(uso, "thoughts_token_count", None) or 0) if uso else 0

        candidatos = respuesta.candidates or []
        if not candidatos:
            # Sin respuesta (p. ej. bloqueada por los filtros de seguridad).
            return Respuesta(texto="", tokens_entrada=tokens_entrada, segundos=segundos,
                             motivo_fin="sin_respuesta")
        candidato = candidatos[0]
        partes = (candidato.content.parts if candidato.content else None) or []
        # Las partes marcadas con thought=True son el (resumen del) razonamiento.
        texto = "".join(p.text for p in partes if p.text and not getattr(p, "thought", False))
        razon = "".join(p.text for p in partes if p.text and getattr(p, "thought", False))

        # finish_reason es un "enum" (valor con nombre): .name da "STOP", "MAX_TOKENS"...
        fin = getattr(candidato.finish_reason, "name", str(candidato.finish_reason))
        motivo = {"STOP": "stop", "MAX_TOKENS": "length"}.get(fin, fin.lower())
        return Respuesta(
            texto=texto, razonamiento=razon or None, tokens_entrada=tokens_entrada,
            tokens_nota=tokens_nota, tokens_razonamiento=tokens_razon,
            segundos=segundos, motivo_fin=motivo,
        )

    # ------------------------------------------------------------------
    # Modelos abiertos de Model Garden (endpoint compatible con OpenAI)
    # ------------------------------------------------------------------
    def _llamar_openai(self, **argumentos):
        """Una llamada a chat.completions con el token renovado y reintentos."""
        def llamada():
            self.cliente.api_key = _refrescar(self.credenciales)
            return self.cliente.chat.completions.create(model=self.cfg_modelo["model_id"], **argumentos)
        return con_reintentos(llamada, self.reintentos, self.espera_inicial)

    def _generar_openai(self, mensajes: list[dict], cfg_generacion: dict) -> Respuesta:
        argumentos = dict(cfg_generacion["parametros"])
        argumentos["seed"] = semilla_int32(cfg_generacion["semilla"])
        argumentos["max_tokens"] = (self.cfg_modelo.get("max_tokens_salida_total")
                                    or cfg_generacion["max_tokens_nota"])
        inicio = time.perf_counter()
        respuesta = self._llamar_openai(messages=mensajes, **argumentos)
        segundos = time.perf_counter() - inicio

        eleccion = respuesta.choices[0]
        uso = respuesta.usage
        detalles = getattr(uso, "completion_tokens_details", None)
        tokens_razon = (getattr(detalles, "reasoning_tokens", None) or 0) if detalles else 0
        tokens_salida = (getattr(uso, "completion_tokens", None) or 0) if uso else 0
        return Respuesta(
            texto=eleccion.message.content or "",
            # Algunos modelos abiertos devuelven el razonamiento en un campo aparte.
            razonamiento=getattr(eleccion.message, "reasoning_content", None),
            tokens_entrada=(getattr(uso, "prompt_tokens", None) or 0) if uso else 0,
            tokens_nota=tokens_salida - tokens_razon,
            tokens_razonamiento=tokens_razon,
            segundos=segundos,
            motivo_fin="length" if eleccion.finish_reason == "length" else "stop",
        )

    def next_token_probs(self, mensajes: list[dict], prefill: str, candidatos: list[str],
                         cfg_generacion: dict) -> dict:
        """Probabilidades de "1"…"5" tras "Score:" (G-Eval, sección 7.3).

        La API compatible con OpenAI no deja empezar la respuesta por un texto fijo
        (prefill), así que el prompt pide responder "Score: X" y se buscan las
        probabilidades en el token de la cifra (ver probabilidades_tras_prefijo).
        """
        if self.api != "openai_compatible":
            raise NotImplementedError("next_token_probs solo está implementado para api: openai_compatible")
        argumentos = dict(cfg_generacion["parametros"])
        respuesta = self._llamar_openai(
            messages=mensajes, max_tokens=cfg_generacion["max_tokens_nota"],
            seed=semilla_int32(cfg_generacion["semilla"]), logprobs=True,
            top_logprobs=self.cfg_modelo.get("top_logprobs", 5), **argumentos,
        )
        eleccion = respuesta.choices[0]
        datos = getattr(eleccion, "logprobs", None)
        contenido = (getattr(datos, "content", None) or []) if datos else []
        probs, encontrado = probabilidades_tras_prefijo(contenido, prefill, candidatos)
        uso = respuesta.usage
        return {
            "probs": probs,
            "masa": sum(probs.values()),
            "prefijo_encontrado": encontrado,
            "texto": eleccion.message.content or "",
            "tokens_entrada": (getattr(uso, "prompt_tokens", None) or 0) if uso else 0,
            "tokens_salida": (getattr(uso, "completion_tokens", None) or 0) if uso else 0,
        }

    def comprobar_logprobs(self) -> dict:
        """Comprobación del hito H0: ¿devuelve este modelo probabilidades por token?

        Pide un solo token con las 5 alternativas más probables (top_logprobs=5).
        Devuelve {"admite": True/False, "alternativas": {token: log-probabilidad}}.
        Se usa para decidir cómo hará G-Eval su puntuación (sección 7.3).
        """
        if self.api != "openai_compatible":
            raise ValueError("comprobar_logprobs solo está implementado para api: openai_compatible")
        respuesta = self._llamar_openai(
            messages=[{"role": "user", "content": "Reply with a single digit from 1 to 5."}],
            max_tokens=1, temperature=0, logprobs=True, top_logprobs=5,
        )
        datos = getattr(respuesta.choices[0], "logprobs", None)
        contenido = getattr(datos, "content", None) if datos else None
        if not contenido:
            return {"admite": False, "alternativas": {}}
        alternativas = {alt.token: alt.logprob for alt in (contenido[0].top_logprobs or [])}
        return {"admite": bool(alternativas), "alternativas": alternativas}


def crear(alias: str, cfg_modelo: dict, cfg: dict, **opciones) -> BackendVertex:
    # `opciones` (p. ej. adaptador LoRA) no se usan en modelos de la nube.
    return BackendVertex(alias, cfg_modelo, cfg)
