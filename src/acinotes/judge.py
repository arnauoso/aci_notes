"""El juez: todas las llamadas al modelo juez pasan por aquí (secciones 4.2, 7.3, 7.4 y 8).

Qué añade a un backend normal:
- Caché (llm_cache.py): una petición repetida no se vuelve a pagar.
- Cuenta de llamadas, tokens y coste (con los precios de prices.yaml), para el JSON de la
  métrica y la tabla de costes (T5).
- Límite de gasto: si el coste de las llamadas NUEVAS supera `importe_maximo`, se detiene.
- Seguridad con hilos: G-Eval y entidades evalúan varias notas a la vez (llamadas
  simultáneas); un "cerrojo" (threading.Lock) evita que dos hilos actualicen la cuenta a la vez.

Esquema:

    métrica (geval.py / entities.py)
        │ juez.texto(...) / juez.json(...) / juez.probabilidades(...)
        ▼
    Juez ──► ¿en caché? ── sí ──► respuesta guardada (coste 0)
        │                  no
        ▼
    backend (vertex.py) ──► API de Vertex AI ──► se guarda en caché y se suma el coste
"""

from __future__ import annotations

import threading

from acinotes.backends import crear_backend
from acinotes.config import obtener_juez, ruta
from acinotes.costs import coste_llamada, precios_de
from acinotes.llm_cache import CacheLLM


class PresupuestoSuperado(RuntimeError):
    """Se lanza cuando el gasto de una ejecución supera el `importe_maximo` configurado."""


class Juez:

    def __init__(self, cfg: dict, tarea: str, importe_maximo: float | None = None, backend=None):
        """`tarea` es "geval" o "entidades" (judges.yaml > usos). `backend` solo para pruebas."""
        self.alias, self.cfg_juez = obtener_juez(cfg, tarea)
        self.backend = backend if backend is not None else crear_backend(self.alias, self.cfg_juez, cfg)
        self.cache = CacheLLM(ruta(cfg, "cache") / "llm")
        self.precios = precios_de(cfg, self.alias)
        self.importe_maximo = importe_maximo
        self._cerrojo = threading.Lock()
        self.cuenta = {"llamadas": 0, "llamadas_cache": 0, "tokens_entrada": 0, "tokens_salida": 0,
                       "importe": 0.0, "importe_ahorrado_cache": 0.0}

    # ------------------------------------------------------------------
    # Contabilidad
    # ------------------------------------------------------------------
    def _anotar(self, tokens_entrada: int, tokens_salida: int, desde_cache: bool) -> None:
        coste = coste_llamada(self.precios, tokens_entrada, tokens_salida) or 0.0
        # `with self._cerrojo:` solo deja entrar a un hilo a la vez en este bloque.
        with self._cerrojo:
            if desde_cache:
                self.cuenta["llamadas_cache"] += 1
                self.cuenta["importe_ahorrado_cache"] += coste
            else:
                self.cuenta["llamadas"] += 1
                self.cuenta["tokens_entrada"] += tokens_entrada
                self.cuenta["tokens_salida"] += tokens_salida
                self.cuenta["importe"] += coste

    def _comprobar_presupuesto(self) -> None:
        if self.importe_maximo is not None and self.cuenta["importe"] >= self.importe_maximo:
            raise PresupuestoSuperado(
                f"Gasto del juez ({self.cuenta['importe']:.2f} USD) por encima del máximo "
                f"({self.importe_maximo:.2f} USD, metrics.yaml > importe_maximo). Lo hecho queda en caché: "
                "al volver a lanzar no se repite."
            )

    def resumen_coste(self) -> dict:
        """Copia de la cuenta, con el juez usado, para guardarla en el JSON de la métrica."""
        with self._cerrojo:
            return {"juez": self.alias, "model_id": self.cfg_juez.get("model_id"),
                    **{k: (round(v, 6) if isinstance(v, float) else v) for k, v in self.cuenta.items()}}

    # ------------------------------------------------------------------
    # Peticiones
    # ------------------------------------------------------------------
    def _cfg_generacion(self, max_tokens: int, parametros: dict | None, semilla: int) -> dict:
        base = dict(self.cfg_juez.get("parametros") or {})
        if parametros:
            base.update(parametros)
        return {"parametros": base, "enable_thinking": False, "max_tokens_nota": max_tokens,
                "max_tokens_razonamiento": 0, "semilla": semilla}

    def _peticion(self, tipo: str, mensajes: list[dict], cfg_gen: dict, extra: dict | None = None) -> dict:
        """Todo lo que define la petición: si algo cambia, la huella de la caché cambia."""
        return {"tipo": tipo, "modelo": self.cfg_juez.get("model_id"), "mensajes": mensajes,
                "parametros": cfg_gen["parametros"], "max_tokens": cfg_gen["max_tokens_nota"],
                "semilla": cfg_gen["semilla"], **(extra or {})}

    def texto(self, mensajes: list[dict], max_tokens: int, parametros: dict | None = None,
              semilla: int = 0) -> str:
        """Respuesta de texto libre (p. ej. los pasos de G-Eval, o las muestras sin logprobs)."""
        cfg_gen = self._cfg_generacion(max_tokens, parametros, semilla)
        peticion = self._peticion("texto", mensajes, cfg_gen)
        guardada = self.cache.leer(peticion)
        if guardada is not None:
            self._anotar(guardada["tokens_entrada"], guardada["tokens_salida"], desde_cache=True)
            return guardada["texto"]
        self._comprobar_presupuesto()
        respuesta = self.backend.generate(mensajes, cfg_gen)
        salida = respuesta.tokens_nota + respuesta.tokens_razonamiento
        self.cache.guardar(peticion, {"texto": respuesta.texto, "tokens_entrada": respuesta.tokens_entrada,
                                      "tokens_salida": salida})
        self._anotar(respuesta.tokens_entrada, salida, desde_cache=False)
        return respuesta.texto

    def json(self, mensajes: list[dict], esquema, max_tokens: int, reintentos: int,
             texto_reintento: str | None = None, nombre_esquema: str = "") -> dict:
        """Respuesta JSON validada por `esquema` (una función). Ver Backend.generate_json.

        `nombre_esquema` entra en la huella de la caché: dos validaciones distintas con los
        mismos mensajes no deben compartir respuesta. Los fallos NO se guardan en caché,
        para poder reintentarlos más adelante.
        """
        cfg_gen = self._cfg_generacion(max_tokens, None, 0)
        peticion = self._peticion("json", mensajes, cfg_gen,
                                  {"esquema": nombre_esquema, "reintentos": reintentos})
        guardada = self.cache.leer(peticion)
        if guardada is not None:
            self._anotar(guardada["tokens_entrada"], guardada["tokens_salida"], desde_cache=True)
            return guardada
        self._comprobar_presupuesto()
        try:
            resultado = self.backend.generate_json(mensajes, esquema, cfg_gen, reintentos, texto_reintento)
        except ValueError as error:
            entrada, salida = getattr(error, "tokens", (0, 0))
            self._anotar(entrada, salida, desde_cache=False)       # los intentos fallidos también cuestan
            raise
        self.cache.guardar(peticion, resultado)
        self._anotar(resultado["tokens_entrada"], resultado["tokens_salida"], desde_cache=False)
        return resultado

    def probabilidades(self, mensajes: list[dict], candidatos: list[str], prefijo: str,
                       max_tokens: int) -> dict:
        """Probabilidad de cada candidato tras `prefijo` (G-Eval con logprobs)."""
        cfg_gen = self._cfg_generacion(max_tokens, None, 0)
        peticion = self._peticion("probabilidades", mensajes, cfg_gen,
                                  {"candidatos": candidatos, "prefijo": prefijo,
                                   "top_logprobs": self.cfg_juez.get("top_logprobs")})
        guardada = self.cache.leer(peticion)
        if guardada is not None:
            self._anotar(guardada["tokens_entrada"], guardada["tokens_salida"], desde_cache=True)
            return guardada
        self._comprobar_presupuesto()
        resultado = self.backend.next_token_probs(mensajes, prefijo, candidatos, cfg_gen)
        self.cache.guardar(peticion, resultado)
        self._anotar(resultado["tokens_entrada"], resultado["tokens_salida"], desde_cache=False)
        return resultado
