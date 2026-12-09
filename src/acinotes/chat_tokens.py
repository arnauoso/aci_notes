"""Tokens especiales del formato de chat: con cuál termina el modelo su turno y cuándo parar.

Por qué existe este módulo (fase F5):
- Un modelo tiene dos tipos de "fin":
    · fin de DOCUMENTO: separa textos sueltos en el preentrenamiento;
    · fin de TURNO: cierra cada mensaje en una conversación (chat).
- La lista de "tokens de parada" que trae el modelo (generation_config.eos_token_id)
  puede incluir solo el de fin de documento. Si la generación no se detiene con el fin
  de turno, cuando el modelo termina la nota sigue escribiendo, y lo que añade se pega a
  la nota (las secciones repetidas que vimos en E6).
- Aquí se detecta el fin de turno con la propia plantilla de chat del modelo (sin
  escribir su nombre) y se añade a la lista de parada.

Lo usan los dos lados, para que no puedan desincronizarse:
- backends/hf_local.py: para saber cuándo detener la generación;
- train_lora.py: para enseñar al modelo a terminar cada nota con ese mismo token.

Las funciones de texto (primer_token_tras_marca, unir_ids_parada...) son puras y se
prueban sin GPU; las que reciben el procesador o el modelo se comprueban en Colab.
"""

from __future__ import annotations

# Texto de relleno para la conversación de prueba: raro a propósito, para encontrarlo
# sin confusión en el texto que genera la plantilla.
MARCA_RESPUESTA = "ZQXMARCAFINRESPUESTAZQX"


def formatear_contenido(mensajes: list[dict], formato_contenido: str | None) -> list[dict]:
    """Adapta los mensajes al formato que espera el modelo (models.yaml > formato_contenido).

    Con "lista", el contenido va como [{"type": "text", "text": ...}] (modelos multimodales);
    con cualquier otro valor, se deja como texto.
    """
    if formato_contenido == "lista":
        return [{"role": m["role"], "content": [{"type": "text", "text": m["content"]}]}
                for m in mensajes]
    return mensajes


def primer_token_tras_marca(texto: str, marca: str, tokenizar) -> int:
    """Primer token que la plantilla de chat escribe justo DESPUÉS de la respuesta.

    texto      la conversación de prueba ya formateada por la plantilla del modelo
    marca      el texto que se puso como respuesta del asistente
    tokenizar  función texto -> lista de ids

    .index(marca) (de serie) da dónde empieza la marca; lo que va detrás es lo que la
    plantilla añade al cerrar el turno del asistente. Su primer token es el de fin de turno.

    Ejemplo (una plantilla de chat habitual): "...assistant\\nMARCA<|im_end|>\\n" -> id de "<|im_end|>".
    """
    if marca not in texto:
        raise ValueError("La plantilla de chat no ha incluido la respuesta de prueba.")
    resto = texto[texto.index(marca) + len(marca):]
    ids = tokenizar(resto)
    if not ids:
        raise ValueError("La plantilla de chat no escribe nada tras la respuesta del asistente.")
    return ids[0]


def como_lista(ids) -> list[int]:
    """eos_token_id puede ser None, un número o una lista: siempre se devuelve una lista."""
    if ids is None:
        return []
    return list(ids) if isinstance(ids, (list, tuple)) else [ids]


def unir_ids_parada(ids_modelo: list[int], id_turno: int | None) -> list[int]:
    """Tokens de parada del modelo + el de fin de turno, sin repetir y en ese orden.

    Ejemplo: unir_ids_parada([248044], 248046) -> [248044, 248046]
             unir_ids_parada([248046, 248044], 248046) -> [248046, 248044]  (ya estaba)
    """
    ids = list(ids_modelo)
    if id_turno is not None and id_turno not in ids:
        ids.append(id_turno)
    if not ids:
        raise ValueError("El modelo no tiene ningún token de parada.")
    return ids


def comprobar_detiene(id_fin: int, ids_parada: list[int]) -> None:
    """El token de fin que se enseña al entrenar debe ser uno de los que detienen la generación."""
    if id_fin not in ids_parada:
        raise ValueError(f"El token de fin de turno ({id_fin}) no detiene la generación "
                         f"(tokens de parada: {ids_parada}). Revisa el modelo antes de entrenar.")


def id_fin_de_turno(procesador, tokenizador, formato_contenido: str | None) -> int:
    """Token con el que el modelo cierra SU TURNO en una conversación.

    Se escribe con la plantilla del modelo (apply_chat_template, de transformers) una
    conversación de prueba: "Hola" y una respuesta inventada (MARCA_RESPUESTA). El primer
    token que la plantilla pone tras la respuesta es el de fin de turno.
    add_generation_prompt=False: la conversación acaba con la respuesta ya escrita.
    """
    mensajes = formatear_contenido([{"role": "user", "content": "Hola"},
                                    {"role": "assistant", "content": MARCA_RESPUESTA}],
                                   formato_contenido)
    texto = procesador.apply_chat_template(mensajes, tokenize=False, add_generation_prompt=False)
    return primer_token_tras_marca(
        texto, MARCA_RESPUESTA, lambda t: tokenizador(t, add_special_tokens=False)["input_ids"])


def ids_parada(modelo, procesador, tokenizador, formato_contenido: str | None) -> list[int]:
    """Lista completa de tokens con los que se detiene la generación.

    = los del modelo (generation_config.eos_token_id, o el eos del tokenizador si no hay)
    + el de fin de turno de la plantilla de chat.
    """
    del_modelo = como_lista(modelo.generation_config.eos_token_id) or como_lista(tokenizador.eos_token_id)
    return unir_ids_parada(del_modelo, id_fin_de_turno(procesador, tokenizador, formato_contenido))
