"""Pruebas de la limpieza de notas generadas (acinotes.postprocess, sección 7.1)."""

from acinotes.postprocess import (
    limpiar_salida,
    normalizar_encabezados,
    partir_en_bloques,
    quitar_markdown,
    separar_razonamiento,
)


def test_separar_razonamiento():
    assert separar_razonamiento("<think>\npienso\n</think>\n\nNOTA") == ("pienso", "\n\nNOTA", False)
    # La plantilla puso <think> en el prompt: la salida solo trae el cierre.
    assert separar_razonamiento("pienso</think>NOTA") == ("pienso", "NOTA", False)
    assert separar_razonamiento("<think>pienso sin acabar") == ("pienso sin acabar", "", True)
    assert separar_razonamiento("NOTA") == (None, "NOTA", False)


def test_quitar_markdown():
    assert quitar_markdown("## PLAN\n- **Ibuprofen** 400 mg") == "PLAN\nIbuprofen 400 mg"
    assert quitar_markdown("• Cardiovascular: normal") == "Cardiovascular: normal"
    # Las listas numeradas se conservan.
    assert quitar_markdown("1. CHF.") == "1. CHF."


def test_normalizar_encabezados(cfg):
    nota = "Chief complaint:\nCough.\nPhysical Exam\nClear lungs.\nPlan includes rest."
    esperado = "CHIEF COMPLAINT\nCough.\nPHYSICAL EXAM\nClear lungs.\nPlan includes rest."
    assert normalizar_encabezados(nota, cfg["sections"]) == esperado


def test_limpieza_completa(cfg):
    salida = "<think>razono</think>\n\n**Chief Complaint**\nKnee pain.\n## Results:\n- X-ray normal."
    limpia = limpiar_salida(salida, cfg["sections"])
    assert limpia["razonamiento"] == "razono"
    assert limpia["nota"] == "CHIEF COMPLAINT\nKnee pain.\nRESULTS\nX-ray normal."
    bloques = partir_en_bloques(limpia["nota"], cfg["sections"])
    assert bloques["objective_results"] == "RESULTS\nX-ray normal."


def test_razonamiento_ya_separado_por_el_backend(cfg):
    limpia = limpiar_salida("PLAN\nRest.", cfg["sections"], razonamiento="ya separado")
    assert limpia["razonamiento"] == "ya separado"
    assert limpia["nota"] == "PLAN\nRest."
