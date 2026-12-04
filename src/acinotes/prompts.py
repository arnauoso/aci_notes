"""Construcción de los mensajes del prompt (sección 5).

Un *mensaje* es un diccionario con un papel (`role`) y un texto (`content`).
Los modelos de chat reciben una lista de mensajes:

    zero-shot (k=0):  system · user
    one-shot  (k=1):  system · [user · assistant] · user
    few-shot  (k=3):  system · 3 × [user · assistant] · user

Cada ejemplo va como un turno previo: el "usuario" pide la nota de la conversación
del ejemplo y el "asistente" responde con su nota real. Así el modelo ve el formato
esperado antes de la conversación que de verdad tiene que resumir.

El texto del prompt no está aquí: se lee de configs/prompts.yaml.
"""

from __future__ import annotations

import hashlib


def instruccion_usuario(src: str, cfg_prompts: dict) -> str:
    """Devuelve la instrucción del usuario con la transcripción dentro.

    Se usa .replace() y no .format() a propósito: las transcripciones podrían
    contener llaves { } y .format() las interpretaría como huecos para rellenar.
    """
    return cfg_prompts["usuario"].replace(cfg_prompts["marcador_transcripcion"], src)


def construir_mensajes(src: str, ejemplos: list, cfg_prompts: dict) -> list[dict]:
    """Lista de mensajes para una consulta.

    Parámetros:
        src       transcripción de la consulta que hay que resumir
        ejemplos  lista de `Consulta` de train (0, 1 o 3); de cada una se usan .src y .tgt
        cfg_prompts  el contenido de configs/prompts.yaml (cfg["prompts"])
    """
    mensajes = [{"role": "system", "content": cfg_prompts["sistema"]}]
    for ejemplo in ejemplos:
        mensajes.append({"role": "user", "content": instruccion_usuario(ejemplo.src, cfg_prompts)})
        mensajes.append({"role": "assistant", "content": ejemplo.tgt})
    mensajes.append({"role": "user", "content": instruccion_usuario(src, cfg_prompts)})
    return mensajes


def huella_prompt(cfg_prompts: dict) -> str:
    """Huella SHA-256 del texto del prompt (sistema + usuario), para guardarla en meta.json.

    Si alguien cambia el prompt, la huella cambia y se ve que dos ejecuciones
    no usaron el mismo texto.
    """
    texto = cfg_prompts["sistema"] + "\n\n" + cfg_prompts["usuario"]
    # .encode("utf-8") convierte el texto en bytes, que es lo que acepta hashlib.
    return hashlib.sha256(texto.encode("utf-8")).hexdigest()
