"""Pruebas de acinotes.prompts y acinotes.examples."""

import pytest

from acinotes.data import Consulta
from acinotes.examples import ejemplos_para, seleccionar_ejemplos
from acinotes.prompts import construir_mensajes, huella_prompt, instruccion_usuario


def _consulta(file, src="[doctor] hi", tgt="NOTE"):
    return Consulta(file=file, subset=file.rsplit("-", 1)[1], src=src, tgt=tgt, split="train")


# ---------------- Prompt ----------------
def test_texto_literal_de_la_guia(cfg):
    """Comprueba frases clave del texto de la sección 5 (debe ser literal)."""
    p = cfg["prompts"]
    assert p["sistema"].startswith("You are an experienced medical scribe.")
    assert p["sistema"].endswith("Never copy facts from them.")
    assert p["usuario"].startswith("Write the clinical note for the conversation below.")
    assert "CHIEF COMPLAINT\nHISTORY OF PRESENT ILLNESS\nREVIEW OF SYSTEMS" in p["usuario"]
    assert p["usuario"].endswith("CONVERSATION:\n{src}\n\nCLINICAL NOTE:")


def test_transcripcion_con_llaves(cfg):
    # Una transcripción con llaves no debe romper nada (por eso no se usa .format()).
    texto = instruccion_usuario("[doctor] dose {x}", cfg["prompts"])
    assert "[doctor] dose {x}" in texto and "{src}" not in texto


@pytest.mark.parametrize("k, roles", [
    (0, ["system", "user"]),
    (1, ["system", "user", "assistant", "user"]),
    (3, ["system"] + ["user", "assistant"] * 3 + ["user"]),
])
def test_estructura_de_mensajes(cfg, k, roles):
    ejemplos = [_consulta(f"D2N00{i}-aci", src=f"src{i}", tgt=f"nota{i}") for i in range(k)]
    mensajes = construir_mensajes("[doctor] real", ejemplos, cfg["prompts"])
    assert [m["role"] for m in mensajes] == roles
    assert "[doctor] real" in mensajes[-1]["content"]
    if k:
        assert mensajes[2]["content"] == "nota0"      # la respuesta del ejemplo es su nota real


def test_huella_estable(cfg):
    assert huella_prompt(cfg["prompts"]) == huella_prompt(dict(cfg["prompts"]))
    cambiado = dict(cfg["prompts"], sistema=cfg["prompts"]["sistema"] + " ")
    assert huella_prompt(cambiado) != huella_prompt(cfg["prompts"])


# ---------------- Ejemplos ----------------
def _train():
    return [_consulta(f"D2N{n:03d}-{s}") for s in ("aci", "virtassist", "virtscribe") for n in range(1, 8)]


def test_seleccion_determinista_y_por_subconjunto():
    train = _train()
    a = seleccionar_ejemplos(train, ["aci", "virtassist", "virtscribe"], 42)
    b = seleccionar_ejemplos(list(reversed(train)), ["virtscribe", "aci", "virtassist"], 42)
    # Misma selección aunque cambie el orden de los datos o de los subconjuntos.
    for s in a:
        assert [c.file for c in a[s]] == [c.file for c in b[s]]
        assert len(a[s]) == 3
        assert all(c.subset == s for c in a[s])
    otra = seleccionar_ejemplos(train, ["aci", "virtassist", "virtscribe"], 7)
    assert any([c.file for c in a[s]] != [c.file for c in otra[s]] for s in a)


def test_one_shot_es_el_primero_de_few_shot():
    seleccion = seleccionar_ejemplos(_train(), ["aci", "virtassist", "virtscribe"], 42)
    consulta = Consulta(file="D2N100-aci", subset="aci", src="", tgt="", split="valid")
    assert ejemplos_para(consulta, seleccion, 1) == ejemplos_para(consulta, seleccion, 3)[:1]
    assert ejemplos_para(consulta, seleccion, 0) == []


def test_pocos_ejemplos_da_error():
    with pytest.raises(ValueError):
        seleccionar_ejemplos(_train()[:2], ["aci"], 42)


def test_un_ejemplo_no_puede_ser_la_propia_consulta():
    seleccion = seleccionar_ejemplos(_train(), ["aci", "virtassist", "virtscribe"], 42)
    propia = seleccion["aci"][0]
    with pytest.raises(ValueError):
        ejemplos_para(propia, seleccion, 3)
