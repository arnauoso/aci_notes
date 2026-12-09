"""Pruebas de chat_tokens.py: fin de turno y tokens de parada, sin GPU (con objetos falsos)."""

from __future__ import annotations

import pytest

from acinotes.chat_tokens import (
    MARCA_RESPUESTA,
    como_lista,
    formatear_contenido,
    id_fin_de_turno,
    ids_parada,
    unir_ids_parada,
)

FIN_DOCUMENTO, FIN_TURNO, SALTO = 248044, 248046, 198


class TokenizadorFalso:
    """Reconoce las marcas especiales y un salto de línea; lo demás no debería aparecer."""
    eos_token_id = FIN_DOCUMENTO
    vocabulario = {"<|im_end|>": FIN_TURNO, "<|endoftext|>": FIN_DOCUMENTO, "\n": SALTO}

    def __call__(self, texto, add_special_tokens=False):
        ids = []
        while texto:
            for pieza, numero in self.vocabulario.items():
                if texto.startswith(pieza):
                    ids.append(numero)
                    texto = texto[len(pieza):]
                    break
            else:
                raise AssertionError(f"texto inesperado: {texto!r}")
        return {"input_ids": ids}


class ProcesadorFalso:
    """Plantilla de chat habitual: cada mensaje acaba con <|im_end|>."""
    def __init__(self):
        self.recibido = None

    def apply_chat_template(self, mensajes, tokenize=False, add_generation_prompt=False):
        self.recibido = mensajes
        partes = []
        for m in mensajes:
            contenido = m["content"] if isinstance(m["content"], str) else m["content"][0]["text"]
            partes.append(f"<|im_start|>{m['role']}\n{contenido}<|im_end|>\n")
        return "".join(partes)


class ModeloFalso:
    def __init__(self, eos):
        self.generation_config = type("Config", (), {"eos_token_id": eos})()


def test_como_lista_y_unir():
    assert como_lista(None) == [] and como_lista(5) == [5] and como_lista((1, 2)) == [1, 2]
    assert unir_ids_parada([FIN_DOCUMENTO], FIN_TURNO) == [FIN_DOCUMENTO, FIN_TURNO]
    assert unir_ids_parada([FIN_TURNO, FIN_DOCUMENTO], FIN_TURNO) == [FIN_TURNO, FIN_DOCUMENTO]
    with pytest.raises(ValueError):
        unir_ids_parada([], None)


def test_formatear_contenido():
    mensajes = [{"role": "user", "content": "hola"}]
    assert formatear_contenido(mensajes, None) == mensajes
    assert formatear_contenido(mensajes, "lista")[0]["content"] == [{"type": "text", "text": "hola"}]


def test_id_fin_de_turno_con_plantilla():
    procesador = ProcesadorFalso()
    assert id_fin_de_turno(procesador, TokenizadorFalso(), "lista") == FIN_TURNO
    # La respuesta de prueba llega en el formato de contenido del modelo.
    assert procesador.recibido[1]["content"][0]["text"] == MARCA_RESPUESTA


def test_ids_parada_anade_el_fin_de_turno():
    """El caso real de F5: el modelo solo trae el fin de documento."""
    ids = ids_parada(ModeloFalso([FIN_DOCUMENTO]), ProcesadorFalso(), TokenizadorFalso(), "lista")
    assert ids == [FIN_DOCUMENTO, FIN_TURNO]
    # Si el modelo no trae lista, se usa el eos del tokenizador.
    assert ids_parada(ModeloFalso(None), ProcesadorFalso(), TokenizadorFalso(), None) == [FIN_DOCUMENTO, FIN_TURNO]


def test_entrenamiento_y_generacion_usan_lo_mismo():
    """train_lora y hf_local deben sacar los tokens de chat_tokens (no de copias propias)."""
    from pathlib import Path

    raiz = Path(__file__).resolve().parent.parent / "src" / "acinotes"
    entrenamiento = (raiz / "train_lora.py").read_text(encoding="utf-8")
    generacion = (raiz / "backends" / "hf_local.py").read_text(encoding="utf-8")
    assert "from acinotes.chat_tokens import" in entrenamiento
    assert "from acinotes.chat_tokens import ids_parada" in generacion
    assert "generation_config.eos_token_id" not in entrenamiento
    assert "generation_config.eos_token_id" not in generacion
