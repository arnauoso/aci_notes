"""Pruebas de la fase F6: estadística (stats.py) y tablas (tables.py). Sin GPU ni internet."""

from __future__ import annotations

import pytest

from acinotes.config import ErrorConfig, validar_config
from acinotes.stats import (
    corregir_bh,
    corregir_holm,
    kappa_cohen,
    spearman,
    wilcoxon_emparejado,
)
from acinotes.tables import (
    a_numero,
    elegir_ejecuciones,
    fila_coste,
    generar_tablas,
    leer_tabla,
    tabla_t1,
    tabla_t4,
)

OPCIONES = {"bootstrap_repeticiones": 200, "confianza": 0.95, "semilla": 42}


# --- stats.py ---------------------------------------------------------------
def test_holm_y_bh_a_mano():
    assert corregir_holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert corregir_bh([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.04, 0.04])
    # Los None se respetan y no cuentan en el número de comparaciones.
    assert corregir_holm([0.02, None, 0.5]) == [pytest.approx(0.04), None, pytest.approx(0.5)]
    assert corregir_holm([0.9, 0.8]) == [1.0, 1.0]


def test_bh_igual_que_scipy():
    from scipy.stats import false_discovery_control

    ps = [0.001, 0.2, 0.03, 0.04, 0.5, 0.012]
    assert corregir_bh(ps) == pytest.approx(list(false_discovery_control(ps)))


def test_wilcoxon():
    a = [0.30, 0.32, 0.28, 0.35, 0.31, 0.29, 0.33, 0.30]
    b = [v + 0.05 for v in a]          # b siempre mejor
    resultado = wilcoxon_emparejado(a, b)
    assert resultado["n"] == 8 and resultado["diferencia"] == pytest.approx(0.05)
    assert resultado["p"] < 0.05
    # Iguales: p = 1. Parejas con None: se quitan.
    assert wilcoxon_emparejado(a, a)["p"] == 1.0
    assert wilcoxon_emparejado([1, None, 3], [2, 5, None])["n"] == 1


def test_spearman_y_kappa():
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40])["rho"] == pytest.approx(1.0)
    assert spearman([1, 2], [1, 2])["rho"] is None          # demasiado pocos
    resultado = kappa_cohen(["ok", "ok", "error", "ok"], ["ok", "error", "error", "ok"])
    assert resultado["kappa"] == pytest.approx(0.5) and resultado["acuerdo"] == 0.75
    assert kappa_cohen(["a", "a"], ["a", "a"])["kappa"] is None


# --- tables.py: funciones sueltas ------------------------------------------
def test_elegir_ejecuciones():
    ejecuciones = [
        {"run_id": "valid__zeroshot__m__v__20261201T1000Z", "experimento": "E1", "split": "valid", "n_notas": 20, "limite": None},
        {"run_id": "valid__zeroshot__m__v__20261202T1000Z", "experimento": "E1", "split": "valid", "n_notas": 20, "limite": None},
        {"run_id": "valid__zeroshot__m__v__20261203T1000Z", "experimento": "E1", "split": "valid", "n_notas": 3, "limite": 3},
        {"run_id": "valid__thinking__m__v__20261203T1000Z", "experimento": "E4", "split": "valid", "n_notas": 12, "limite": None},
        {"run_id": "test1__zeroshot__m__v__20261204T1000Z", "experimento": "E1", "split": "test1", "n_notas": 40, "limite": None},
        {"run_id": "valid__fewshot__m__v__20261201T1000Z", "experimento": "E10", "split": "valid", "n_notas": 20, "limite": None},
    ]
    elegidas = elegir_ejecuciones(ejecuciones, "valid", 20)
    # La más reciente completa; E4 (incompleta) fuera; E10 después de E1.
    assert elegidas == {"E1": "valid__zeroshot__m__v__20261202T1000Z",
                        "E10": "valid__fewshot__m__v__20261201T1000Z"}


def test_a_numero():
    assert a_numero("0.5") == 0.5
    assert a_numero("") is None and a_numero("True") is None and a_numero("abc") is None


def _filas(experimento, valores):
    return [{"experimento": experimento, "run_id": f"r{experimento}", "file": f"f{i}", "subset": "aci",
             "bloque": "nota", "metrica": "rouge", "submetrica": "rouge1", "valor": v}
            for i, v in enumerate(valores)]


def test_t1_y_t4():
    filas = _filas("E1", [0.3, 0.4, 0.35, 0.32, 0.31, 0.38]) + _filas("E3", [0.4, 0.5, 0.45, 0.42, 0.41, 0.48])
    t1 = tabla_t1(filas, OPCIONES)
    assert [f["experimento"] for f in t1] == ["E1", "E3"]
    assert t1[0]["media"] == pytest.approx(0.343333, abs=1e-5) and t1[0]["n"] == 6
    assert t1[0]["ic_inf"] <= t1[0]["media"] <= t1[0]["ic_sup"]

    comparaciones = [{"pregunta": "P1", "a": "E1", "b": "E3"}, {"pregunta": "P3", "a": "E1", "b": "E4"}]
    t4 = tabla_t4(filas, comparaciones, "holm", 0.05)
    assert t4[0]["diferencia"] == pytest.approx(0.1) and t4[0]["n"] == 6
    # Con 2 comparaciones válidas no, solo 1 (E4 falta): Holm multiplica por 1.
    assert t4[0]["p_corregida"] == pytest.approx(t4[0]["p"])
    assert t4[1]["p"] is None and "E4" in t4[1]["motivo"]


def test_fila_coste_local_y_api():
    registros = [{"seconds": s, "cost": None, "tokens": {"input": 100, "note": 50, "reasoning": 0},
                  "hit_limit": False, "reasoning_truncated": False} for s in (10, 20, 60)]
    local = fila_coste("E1", "r", registros, {"modelo": {"backend": "hf_local"}}, None)
    assert local["latencia_mediana_s"] == 20 and local["horas_gpu"] == pytest.approx(90 / 3600)
    assert local["coste_por_nota"] is None and "gratuita" in local["nota_coste"]
    assert local["coste_equivalente_por_nota"] is None          # sin precio de GPU
    con_precio = fila_coste("E1", "r", registros, {"modelo": {"backend": "hf_local"}}, None, 0.36)
    # media 30 s por nota -> 30 / 3600 h × 0,36 $/h = 0,003 $
    assert con_precio["coste_gpu_por_nota"] == pytest.approx(0.003)
    assert con_precio["coste_equivalente_por_nota"] == pytest.approx(0.003)
    assert con_precio["coste_equivalente_fuente"] == "gpu alquilada"

    for registro, coste in zip(registros, (0.01, 0.02, 0.03)):
        registro["cost"] = coste
    api = fila_coste("E7", "r", registros, {"modelo": {"backend": "vertex"}, "moneda": "USD"}, 0.5)
    assert api["coste_por_1000_notas"] == pytest.approx(20.0) and api["horas_gpu"] is None
    assert api["coste_evaluacion_total"] == 0.5 and api["moneda"] == "USD"
    assert api["coste_equivalente_por_nota"] == pytest.approx(0.02) and api["coste_gpu_por_nota"] is None


# --- configuración ----------------------------------------------------------
def test_config_stats(cfg):
    validar_config(cfg)
    cfg["stats"]["correccion"] = "bonferroni"
    with pytest.raises(ErrorConfig):
        validar_config(cfg)


def test_config_stats_experimento_inexistente(cfg):
    cfg["stats"]["comparaciones"].append({"pregunta": "P9", "a": "E1", "b": "E99"})
    with pytest.raises(ErrorConfig):
        validar_config(cfg)


# --- de principio a fin con el backend dummy --------------------------------
def test_generar_tablas_de_principio_a_fin(cfg_con_datos_falsos, capsys):
    from acinotes.evaluate import evaluar_ejecucion
    from acinotes.generate import ejecutar_experimento

    cfg = cfg_con_datos_falsos
    for experimento in ("EX1", "EX2"):
        carpeta = ejecutar_experimento(cfg, experimento, "valid")          # las 9 notas
        evaluar_ejecucion(cfg, carpeta.name, ["length"])
    cfg["stats"]["metricas"] = ["length", "geval"]                         # geval no calculada
    cfg["stats"]["comparaciones"] = [{"pregunta": "PX", "a": "EX1", "b": "EX2"}]

    carpeta = generar_tablas(cfg, "valid")
    salida = capsys.readouterr().out
    assert "falta la métrica geval" in salida

    ejecuciones = leer_tabla(carpeta, "ejecuciones")
    assert [f["experimento"] for f in ejecuciones] == ["EX1", "EX2"]
    t1 = leer_tabla(carpeta, "T1")
    assert {f["experimento"] for f in t1} == {"EX1", "EX2"} and all(f["n"] == "9" for f in t1)
    assert leer_tabla(carpeta, "T2") and leer_tabla(carpeta, "T3")
    t4 = leer_tabla(carpeta, "T4")
    assert t4 and all(f["a"] == "EX1" and f["b"] == "EX2" for f in t4)
    t5 = leer_tabla(carpeta, "T5")
    assert [f["n_notas"] for f in t5] == ["9", "9"]
    for nombre in ("metricas_largo", "meta"):
        assert (carpeta / (f"{nombre}.csv" if nombre != "meta" else "meta.json")).exists()
