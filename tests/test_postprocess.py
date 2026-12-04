"""Pruebas de la partición en bloques (acinotes.postprocess)."""

import copy

from acinotes.postprocess import (
    limpiar_linea_encabezado,
    normalizar_espacios,
    partir_en_bloques,
)
from conftest import NOTA_EJEMPLO


def test_limpiar_markdown():
    assert limpiar_linea_encabezado("## PLAN") == "PLAN"
    assert limpiar_linea_encabezado("**CHIEF COMPLAINT**") == "CHIEF COMPLAINT"
    assert limpiar_linea_encabezado("RESULTS:") == "RESULTS"
    assert limpiar_linea_encabezado("**PLAN:**") == "PLAN"
    assert limpiar_linea_encabezado("**PLAN**:") == "PLAN"


def test_particion_basica(cfg):
    bloques = partir_en_bloques(NOTA_EJEMPLO, cfg["sections"])
    assert bloques["OTHER"] == ""
    assert bloques["subjective"].startswith("CHIEF COMPLAINT")
    assert "HISTORY OF PRESENT ILLNESS" in bloques["subjective"]
    assert bloques["objective_exam"] == "PHYSICAL EXAM\n\nSwelling of the left knee."
    assert bloques["objective_results"] == ""          # no hay RESULTS en la nota
    assert bloques["assessment_and_plan"].endswith("Ibuprofen 400 mg.")


def test_texto_antes_del_primer_encabezado_va_a_other(cfg):
    bloques = partir_en_bloques("Seen today.\nPLAN\nRest.", cfg["sections"])
    assert bloques["OTHER"] == "Seen today."
    assert bloques["assessment_and_plan"] == "PLAN\nRest."


def test_encabezados_con_markdown(cfg):
    nota = "**CHIEF COMPLAINT**\nCough.\n## RESULTS:\nNormal chest X-ray."
    bloques = partir_en_bloques(nota, cfg["sections"])
    assert bloques["subjective"] == "**CHIEF COMPLAINT**\nCough."
    assert bloques["objective_results"] == "## RESULTS:\nNormal chest X-ray."


def test_no_son_encabezados(cfg):
    # En minúsculas, o en mayúsculas pero fuera de la tabla: se quedan en el bloque anterior.
    nota = "PLAN\nRest.\nResults: normal.\nHIV\nNegative."
    bloques = partir_en_bloques(nota, cfg["sections"])
    assert bloques["objective_results"] == ""
    assert bloques["assessment_and_plan"] == nota


def test_limite_de_caracteres(cfg):
    secciones = copy.deepcopy(cfg["sections"])
    secciones["max_caracteres"] = 3       # "PLAN" tiene 4: deja de contar como encabezado
    bloques = partir_en_bloques("CC\nPain.\nPLAN\nRest.", secciones)
    assert bloques["subjective"] == "CC\nPain.\nPLAN\nRest."


def test_normalizar_espacios():
    assert normalizar_espacios("PLAN\n\nRest.  \n") == "PLAN Rest."
