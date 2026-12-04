"""Interfaz común de todos los backends (sección 9.2).

Un *backend* es el código que sabe hablar con un tipo de modelo: un modelo local de
Hugging Face (hf_local), un modelo en la nube (vertex) o uno falso para pruebas (dummy).
Todos ofrecen los mismos métodos, así que el resto del código no necesita saber
cuál está usando:

    backend.generate(mensajes, cfg_generacion)        -> Respuesta     (generación y jueces)
    backend.next_token_probs(mensajes, prefill, cands, cfg) -> probabilidades (G-Eval)
    backend.generate_json(mensajes, esquema, cfg)           -> objeto JSON validado (entidades)

`cfg_generacion` es un diccionario que prepara generate.py a partir de models.yaml:
    {"parametros": {"temperature": 0.7, ...},   # los del fabricante
     "enable_thinking": False,
     "max_tokens_nota": 1024,
     "max_tokens_razonamiento": 8192,
     "semilla": 1234567}                        # semilla fija de esta nota
"""

from __future__ import annotations

import json
from dataclasses import dataclass


def extraer_json(texto: str):
    """Saca el primer objeto JSON de un texto, aunque venga rodeado de otras cosas.

    Los modelos a veces envuelven el JSON en ```json … ``` o añaden una frase antes o después.
    json.JSONDecoder().raw_decode (de serie) lee un JSON desde una posición y dice dónde
    termina, ignorando lo que venga detrás (lección de la sección 11).

    Ejemplo: 'Here it is:\\n```json\\n{"a": 1}\\n```'  ->  {"a": 1}
    Lanza ValueError si no hay ningún objeto JSON válido.
    """
    inicio = texto.find("{")
    if inicio < 0:
        raise ValueError("la respuesta no contiene ningún objeto JSON ('{')")
    try:
        objeto, _ = json.JSONDecoder().raw_decode(texto[inicio:])
    except json.JSONDecodeError as error:
        raise ValueError(f"JSON mal formado: {error.msg}") from error
    return objeto


@dataclass
class Respuesta:
    """Lo que devuelve `generate`. Los valores después del "=" son los de por defecto."""

    texto: str                         # salida del modelo, sin limpiar
    razonamiento: str | None = None    # si el backend ya lo separó del texto
    tokens_entrada: int = 0            # tokens del prompt
    tokens_nota: int = 0               # tokens generados de la nota
    tokens_razonamiento: int = 0       # tokens generados de razonamiento
    segundos: float = 0.0              # tiempo de generación
    motivo_fin: str = "stop"           # "stop" = terminó solo; "length" = llegó al límite
    razonamiento_truncado: bool = False


class Backend:
    """Clase base: define los métodos que cada backend debe implementar.

    Una *clase* es un molde para crear objetos que guardan datos (atributos, como
    self.alias) y saben hacer cosas (métodos, como generate). `self` es el propio
    objeto: dentro de un método, self.alias es "el alias de ESTE backend".

    Los backends concretos *heredan* de esta clase (class BackendDummy(Backend)) y
    sustituyen los métodos que lanzan NotImplementedError.
    """

    def __init__(self, alias: str, cfg_modelo: dict, cfg: dict):
        self.alias = alias              # nombre del modelo en models.yaml
        self.cfg_modelo = cfg_modelo    # su configuración
        self.cfg = cfg                  # configuración completa del proyecto

    def generate(self, mensajes: list[dict], cfg_generacion: dict) -> Respuesta:
        raise NotImplementedError

    def contar_tokens(self, mensajes: list[dict], cfg_generacion: dict) -> int:
        """Tokens que ocupa el prompt (para comprobar que cabe en el contexto)."""
        raise NotImplementedError

    def next_token_probs(self, mensajes: list[dict], prefill: str, candidatos: list[str],
                         cfg_generacion: dict) -> dict:
        """Probabilidad de cada candidato ("1"…"5") justo después de `prefill` ("Score:").

        Devuelve {"probs": {"1": p1, ...}, "masa": suma, "texto": respuesta,
                  "tokens_entrada": n, "tokens_salida": n}. Lo implementa cada backend.
        """
        raise NotImplementedError(f"El backend de '{self.alias}' no da probabilidades por token")

    def generate_json(self, mensajes: list[dict], esquema, cfg_generacion: dict,
                      reintentos: int = 3, texto_reintento: str | None = None) -> dict:
        """Pide una respuesta en JSON, la valida y, si no vale, la vuelve a pedir (7.4 y 11).

        `esquema` es una FUNCIÓN que recibe el objeto leído y lo devuelve validado (o lanza
        ValueError explicando qué falla). Si falla, se añade a la conversación la respuesta
        anterior y un mensaje con el error (`texto_reintento`, con el marcador {error}), y se
        vuelve a pedir. Repetir la misma petición con temperatura 0 daría la misma respuesta.

        Devuelve {"objeto": …, "crudos": [textos recibidos], "intentos": n,
                  "tokens_entrada": n, "tokens_salida": n}.
        Si tras todos los reintentos no hay JSON válido, lanza ValueError con los textos crudos.
        """
        texto_reintento = texto_reintento or (
            "Your previous answer was not valid: {error}. Reply again with only the corrected JSON object."
        )
        conversacion = list(mensajes)
        crudos, tokens_entrada, tokens_salida = [], 0, 0
        ultimo_error = ""
        for intento in range(1, reintentos + 2):        # 1 intento + `reintentos` reintentos
            respuesta = self.generate(conversacion, cfg_generacion)
            crudos.append(respuesta.texto)
            tokens_entrada += respuesta.tokens_entrada
            tokens_salida += respuesta.tokens_nota + respuesta.tokens_razonamiento
            try:
                objeto = esquema(extraer_json(respuesta.texto))
                return {"objeto": objeto, "crudos": crudos, "intentos": intento,
                        "tokens_entrada": tokens_entrada, "tokens_salida": tokens_salida}
            except ValueError as error:
                ultimo_error = str(error)
                conversacion = conversacion + [
                    {"role": "assistant", "content": respuesta.texto},
                    {"role": "user", "content": texto_reintento.replace("{error}", ultimo_error)},
                ]
        error = ValueError(f"JSON no válido tras {reintentos + 1} intentos: {ultimo_error}")
        # Se adjuntan los textos y tokens al error para poder guardarlos y contar el coste.
        error.crudos = crudos
        error.tokens = (tokens_entrada, tokens_salida)
        raise error

    def liberar(self) -> None:
        """Libera memoria (GPU) al terminar. Por defecto no hace nada."""
