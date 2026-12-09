"""Backend `hf_local`: modelos de pesos abiertos en la GPU propia (Colab), con `transformers`.

Qué hace, a grandes rasgos:
1. Carga el modelo cuantizado a 4 bits (bitsandbytes) y su procesador/tokenizador.
   Las clases y opciones salen de models.yaml: aquí no se nombra ningún modelo.
2. Convierte los mensajes en tokens con la plantilla de chat del modelo, pasando
   el interruptor `enable_thinking` (razonar o no).
3. Genera con los parámetros del fabricante y una semilla fija por nota.

Presupuestos separados en modo thinking (sección 4.3):

    prompt ──► FASE 1: razonamiento (hasta max_tokens_razonamiento; se para en </think>)
                 │  ¿se agotó sin cerrar?  -> se añade el texto de cierre (models.yaml >
                 │                            texto_cierre_razonamiento, que acaba en </think>)
                 │                            y se marca razonamiento_truncado = True
                 ▼
               FASE 2: nota (hasta max_tokens_nota)
                          Solo si el razonamiento se cortó: se prohíbe generar <think>,
                          para que el modelo no vuelva a empezar a razonar en lugar de
                          escribir la nota (fallo visto en H0 con una nota virtscribe).

En modo no-thinking solo hay fase 2. Las notas cuyo razonamiento termina solo no pasan
por ninguno de los dos arreglos: su generación es idéntica a la de antes.

IMPORTANTE: este fichero necesita torch, transformers y bitsandbytes (grupo [ml]) y
una GPU. No se ha podido ejecutar en el entorno donde se escribió; se comprueba en
Colab en el hito H0.

Términos:
- *token*: trozo de texto (una palabra o parte de ella) que el modelo procesa como un número.
- *tensor*: tabla de números de torch (como una lista de listas) que puede vivir en la GPU.
- *logits*: puntuación que da el modelo a cada token posible antes de elegir el siguiente.
"""

from __future__ import annotations

import gc
import time

# torch: la librería de cálculo con tensores (en GPU) sobre la que funciona transformers.
import torch
# transformers (de Hugging Face): carga modelos y tokenizadores y genera texto.
import transformers
from transformers import BitsAndBytesConfig, LogitsProcessor, LogitsProcessorList, set_seed

from acinotes.chat_tokens import ids_parada
from acinotes.backends.base import Backend, Respuesta

# Parámetros de muestreo que `model.generate()` acepta directamente.
PARAMETROS_NATIVOS = {"temperature", "top_p", "top_k", "min_p", "repetition_penalty"}


class PenalizacionPresencia(LogitsProcessor):
    """Penalización de presencia (presence_penalty), que `generate()` no trae de serie.

    Idea: a cada token que YA ha aparecido en la salida generada se le resta una
    cantidad fija de su puntuación (logit), para que el modelo tienda a no repetirse.
    Es la misma definición que usan vLLM y la API de OpenAI: solo cuentan los tokens
    generados, no los del prompt.

    `inicio` es la posición donde empieza la salida (= longitud del prompt).
    """

    def __init__(self, penalizacion: float, inicio: int):
        self.penalizacion = penalizacion
        self.inicio = inicio

    # __call__ hace que el objeto se pueda "llamar" como una función: generate() lo
    # llama en cada paso con los tokens hasta ahora (input_ids) y las puntuaciones (scores).
    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        generados = input_ids[:, self.inicio:]
        if generados.shape[1] == 0:
            return scores
        # Máscara de verdadero/falso del tamaño de `scores`: True en los tokens ya generados.
        mascara = torch.zeros_like(scores, dtype=torch.bool)
        # scatter_(dim, índices, valor) pone `valor` en las posiciones indicadas.
        mascara.scatter_(1, generados, True)
        return scores - self.penalizacion * mascara.to(scores.dtype)


class BackendHFLocal(Backend):

    def __init__(self, alias: str, cfg_modelo: dict, cfg: dict, adaptador: str | None = None):
        super().__init__(alias, cfg_modelo, cfg)
        model_id = cfg_modelo["model_id"]

        # getattr(módulo, "Nombre") obtiene algo de un módulo a partir de su nombre en texto:
        # getattr(transformers, "AutoProcessor") es lo mismo que transformers.AutoProcessor.
        clase_modelo = getattr(transformers, cfg_modelo["clase_modelo"])
        clase_procesador = getattr(transformers, cfg_modelo["clase_procesador"])
        dtype = getattr(torch, cfg_modelo["dtype_calculo"])   # p. ej. torch.float16

        opciones_carga = {"device_map": "auto", "dtype": dtype}
        cuantizacion = cfg_modelo.get("cuantizacion_4bit")
        if cuantizacion:
            # BitsAndBytesConfig describe cómo comprimir los pesos a 4 bits al cargarlos.
            opciones_carga["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type=cuantizacion["tipo"],
                bnb_4bit_compute_dtype=dtype,
                bnb_4bit_use_double_quant=cuantizacion.get("doble_cuantizacion", False),
            )

        # from_pretrained descarga (la primera vez) y carga el modelo de Hugging Face.
        self.procesador = clase_procesador.from_pretrained(model_id)
        # Un "procesador" multimodal lleva dentro el tokenizador (.tokenizer); si se cargó
        # directamente un tokenizador, no tiene ese atributo y se usa tal cual.
        self.tokenizador = getattr(self.procesador, "tokenizer", self.procesador)
        self.modelo = clase_modelo.from_pretrained(model_id, **opciones_carga)

        if adaptador:
            # peft: librería de Hugging Face para LoRA. Añade el adaptador entrenado (fase F5).
            from peft import PeftModel
            self.modelo = PeftModel.from_pretrained(self.modelo, adaptador)
        # .eval() pone el modelo en modo "uso" (no entrenamiento).
        self.modelo.eval()

        etiquetas = cfg_modelo.get("etiquetas_razonamiento") or {}
        self.etiqueta_inicio = etiquetas.get("inicio")
        self.etiqueta_fin = etiquetas.get("fin")
        # Número de token de "</think>", para parar la fase 1 justo ahí.
        self.id_fin_razonamiento = self._id_de_etiqueta(self.etiqueta_fin)
        # Número de token de "<think>", para prohibirlo en la nota si el razonamiento se cortó.
        self.id_inicio_razonamiento = self._id_de_etiqueta(self.etiqueta_inicio)
        # Texto para cerrar un razonamiento cortado; por defecto, solo la etiqueta de fin.
        self.texto_cierre = cfg_modelo.get("texto_cierre_razonamiento") or (
            f"{self.etiqueta_fin}\n\n" if self.etiqueta_fin else None
        )
        self.ids_fin = self._ids_fin_de_texto()

    # ------------------------------------------------------------------
    # Preparación
    # ------------------------------------------------------------------
    def _id_de_etiqueta(self, etiqueta: str | None) -> int | None:
        """Número de token de una etiqueta como "<think>", o None si el tokenizador no la tiene.

        convert_tokens_to_ids (de transformers) devuelve el token "desconocido" (unk)
        si la etiqueta no existe en el vocabulario: en ese caso devolvemos None.
        """
        if not etiqueta:
            return None
        identificador = self.tokenizador.convert_tokens_to_ids(etiqueta)
        if identificador is None or identificador == self.tokenizador.unk_token_id:
            return None
        return identificador

    def _ids_fin_de_texto(self) -> list[int]:
        """Tokens con los que se detiene la generación (eos = end of sequence).

        Los del modelo (generation_config) MÁS el de fin de turno de la plantilla de chat
        (ver chat_tokens.py): algunos modelos solo traen el de fin de documento, y sin el
        de fin de turno el modelo seguía escribiendo después de terminar la nota.
        """
        ids = ids_parada(self.modelo, self.procesador, self.tokenizador,
                         self.cfg_modelo.get("formato_contenido"))
        print("Tokens de parada:", {i: self.tokenizador.convert_ids_to_tokens(i) for i in ids})
        return ids

    def _formatear(self, mensajes: list[dict]) -> list[dict]:
        """Adapta el formato del contenido a lo que espera el modelo (models.yaml > formato_contenido)."""
        if self.cfg_modelo.get("formato_contenido") == "lista":
            return [
                {"role": m["role"], "content": [{"type": "text", "text": m["content"]}]}
                for m in mensajes
            ]
        return mensajes

    def _tokenizar(self, mensajes: list[dict], enable_thinking: bool) -> dict:
        """Aplica la plantilla de chat y devuelve los tensores de entrada en la GPU.

        apply_chat_template (de transformers) une los mensajes con las marcas especiales
        del modelo (quién habla, dónde empieza la respuesta...). Con return_dict=True
        devuelve un diccionario con input_ids (los tokens) y attention_mask.
        enable_thinking se pasa a la plantilla, que activa o desactiva el razonamiento.
        """
        entrada = self.procesador.apply_chat_template(
            self._formatear(mensajes),
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=enable_thinking,
        )
        return {clave: valor.to(self.modelo.device) for clave, valor in entrada.items()}

    def contar_tokens(self, mensajes: list[dict], cfg_generacion: dict) -> int:
        entrada = self._tokenizar(mensajes, cfg_generacion.get("enable_thinking", False))
        return int(entrada["input_ids"].shape[1])

    def _opciones_muestreo(self, parametros: dict, inicio_salida: int) -> dict:
        """Traduce los parámetros del fabricante a opciones de generate()."""
        desconocidos = set(parametros) - PARAMETROS_NATIVOS - {"presence_penalty"}
        if desconocidos:
            raise ValueError(f"Parámetros de generación no soportados por hf_local: {desconocidos}")

        opciones = {k: v for k, v in parametros.items() if k in PARAMETROS_NATIVOS}
        # do_sample=True = elegir el siguiente token al azar según sus probabilidades
        # (con la semilla fija es reproducible). Con temperatura 0 se elige siempre el más probable.
        opciones["do_sample"] = parametros.get("temperature", 1.0) > 0
        if not opciones["do_sample"]:
            opciones = {"do_sample": False}

        penalizacion = parametros.get("presence_penalty", 0.0)
        if penalizacion:
            opciones["logits_processor"] = LogitsProcessorList(
                [PenalizacionPresencia(penalizacion, inicio_salida)]
            )
        return opciones

    def _generar(self, input_ids, max_nuevos: int, ids_parada: list[int], opciones: dict):
        """Una llamada a model.generate(). Devuelve la secuencia completa (prompt + nuevos)."""
        # torch.no_grad(): no guardar información para entrenar (ahorra memoria).
        with torch.no_grad():
            return self.modelo.generate(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                max_new_tokens=max_nuevos,
                eos_token_id=ids_parada,
                pad_token_id=self.tokenizador.pad_token_id or self.ids_fin[0],
                **opciones,
            )

    # ------------------------------------------------------------------
    # Generación
    # ------------------------------------------------------------------
    def generate(self, mensajes: list[dict], cfg_generacion: dict) -> Respuesta:
        # set_seed (de transformers) fija la semilla de Python, numpy y torch a la vez.
        set_seed(cfg_generacion["semilla"])
        thinking = bool(cfg_generacion.get("enable_thinking"))
        entrada = self._tokenizar(mensajes, thinking)
        ids_prompt = entrada["input_ids"]
        n_prompt = ids_prompt.shape[1]
        opciones = self._opciones_muestreo(cfg_generacion["parametros"], inicio_salida=n_prompt)

        inicio = time.perf_counter()
        secuencia = ids_prompt
        razonamiento = None
        tokens_razonamiento = 0
        truncado = False

        # ---- FASE 1: razonamiento (solo en modo thinking) ----
        if thinking and self.id_fin_razonamiento is not None:
            salida = self._generar(
                secuencia, cfg_generacion["max_tokens_razonamiento"],
                self.ids_fin + [self.id_fin_razonamiento], opciones,
            )
            nuevos = salida[0, n_prompt:]
            tokens_razonamiento = int(nuevos.shape[0])
            ultimo = int(nuevos[-1]) if tokens_razonamiento else None

            if ultimo in self.ids_fin:
                # Terminó sin abrir/cerrar el razonamiento: lo generado es directamente la nota.
                texto = self.tokenizador.decode(nuevos, skip_special_tokens=True)
                return Respuesta(
                    texto=texto, tokens_entrada=n_prompt, tokens_nota=tokens_razonamiento,
                    segundos=time.perf_counter() - inicio, motivo_fin="stop",
                )

            if ultimo == self.id_fin_razonamiento:
                razonamiento = self.tokenizador.decode(nuevos[:-1], skip_special_tokens=True)
                secuencia = salida
            else:
                # Se agotó el presupuesto de razonamiento: lo cerramos nosotros con el
                # texto de cierre de models.yaml (una frase de transición + </think>).
                truncado = True
                razonamiento = self.tokenizador.decode(nuevos, skip_special_tokens=True)
                cierre = self.tokenizador(
                    self.texto_cierre, add_special_tokens=False, return_tensors="pt",
                )["input_ids"].to(salida.device)
                # torch.cat une dos tensores uno detrás de otro (dim=1 = a lo largo de la secuencia).
                secuencia = torch.cat([salida, cierre], dim=1)
            if self.etiqueta_inicio:
                razonamiento = razonamiento.replace(self.etiqueta_inicio, "").strip()

        # ---- FASE 2: la nota ----
        n_antes_nota = secuencia.shape[1]
        max_nota = cfg_generacion["max_tokens_nota"]
        opciones_nota = opciones
        if truncado and self.id_inicio_razonamiento is not None:
            # suppress_tokens (opción de generate) pone a "imposible" los tokens de la lista:
            # el modelo no puede abrir otro <think> y tiene que escribir la nota.
            # dict(opciones, clave=valor) copia el diccionario añadiendo esa clave.
            opciones_nota = dict(opciones, suppress_tokens=[self.id_inicio_razonamiento])
        salida = self._generar(secuencia, max_nota, self.ids_fin, opciones_nota)
        nuevos_nota = salida[0, n_antes_nota:]
        segundos = time.perf_counter() - inicio

        n_nota = int(nuevos_nota.shape[0])
        termino_solo = n_nota > 0 and int(nuevos_nota[-1]) in self.ids_fin
        motivo = "length" if (n_nota >= max_nota and not termino_solo) else "stop"

        return Respuesta(
            texto=self.tokenizador.decode(nuevos_nota, skip_special_tokens=True),
            razonamiento=razonamiento,
            tokens_entrada=n_prompt,
            tokens_nota=n_nota,
            tokens_razonamiento=tokens_razonamiento,
            segundos=segundos,
            motivo_fin=motivo,
            razonamiento_truncado=truncado,
        )

    def liberar(self) -> None:
        """Libera la GPU antes de cargar otro modelo (lección de la sección 11)."""
        del self.modelo
        gc.collect()                       # gc (de serie): recoge la memoria sin uso
        if torch.cuda.is_available():
            torch.cuda.empty_cache()       # devuelve a la GPU la memoria libre de torch


def crear(alias: str, cfg_modelo: dict, cfg: dict, **opciones) -> BackendHFLocal:
    return BackendHFLocal(alias, cfg_modelo, cfg, adaptador=opciones.get("adaptador"))
