"""Pruebas de la fase F7: gráficos (figures.py). Sin GPU ni internet."""

from __future__ import annotations

import csv

import pytest

from acinotes.figures import (
    experimentos_de,
    familia,
    generar_graficos,
    info_experimentos,
    puntuacion_relativa,
    ultima_carpeta_tablas,
)

MEDIDAS = ["rouge.rouge1", "geval.media", "entities.alucinacion", "length.ratio"]


def _escribir_tablas(carpeta, experimentos, con_t6=False):
    """Escribe un T1 y un T5 mínimos (valores inventados) como los de generar_tablas."""
    carpeta.mkdir(parents=True)
    with open(carpeta / "T1.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["experimento", "run_id", "metrica", "submetrica", "media", "ic_inf", "ic_sup", "n"])
        w.writeheader()
        for posicion, e in enumerate(experimentos):
            for medida in MEDIDAS:
                metrica, submetrica = medida.split(".")
                v = 0.5 + 0.05 * posicion
                w.writerow({"experimento": e, "run_id": "r", "metrica": metrica, "submetrica": submetrica,
                            "media": v, "ic_inf": v - 0.02, "ic_sup": v + 0.02, "n": 20})
            # una medida vacía (como cobertura_dialogo desactivada): no debe romper nada
            w.writerow({"experimento": e, "run_id": "r", "metrica": "entities",
                        "submetrica": "cobertura_dialogo", "media": "", "ic_inf": "", "ic_sup": "", "n": 0})
    with open(carpeta / "T5.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["experimento", "latencia_mediana_s", "tokens_razonamiento_media",
                               "coste_equivalente_por_nota", "nota_coste"])
        w.writeheader()
        for posicion, e in enumerate(experimentos):
            w.writerow({"experimento": e, "latencia_mediana_s": 30 + 10 * posicion,
                        "tokens_razonamiento_media": 0, "coste_equivalente_por_nota": 0.003 * (posicion + 1),
                        "nota_coste": ""})
    if con_t6:
        with open(carpeta / "T6.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, ["seccion", "metrica", "submetrica", "referencia_humana", "n", "rho",
                                   "ic_inf", "ic_sup"])
            w.writeheader()
            for referencia in ("media", "consistencia"):
                w.writerow({"seccion": "metricas_vs_humanos", "metrica": "rouge", "submetrica": "rouge1",
                            "referencia_humana": referencia, "n": 27, "rho": 0.4, "ic_inf": 0.1, "ic_sup": 0.6})
                w.writerow({"seccion": "metricas_vs_humanos", "metrica": "geval", "submetrica": "media",
                            "referencia_humana": referencia, "n": 27, "rho": 0.7, "ic_inf": "", "ic_sup": ""})
            w.writerow({"seccion": "acuerdo_anotadores", "metrica": "humano", "submetrica": "media",
                        "referencia_humana": "A-B", "n": 27, "rho": 0.8})


def test_familias_y_preguntas(cfg):
    info = info_experimentos(cfg)
    assert info["E1"]["familia"] == "base" and info["E4"]["familia"] == "thinking"
    assert info["E6"]["familia"] == "lora" and info["E7"]["familia"] == "gemini-pro"
    assert info["E6"]["nombre"].endswith("+ LoRA")
    assert familia({"modelo": "modelo-x", "modo": "x", "lora": False}, cfg["figures"]) == "base"
    assert experimentos_de(cfg, "P4") == ["E1", "E3", "E6"]
    assert experimentos_de(cfg, "P1") == ["E1", "E2", "E3", "E7", "E8", "E9"]


def test_puntuacion_relativa():
    assert puntuacion_relativa([0.2, 0.4, None], "alto") == [0.0, 1.0, None]
    assert puntuacion_relativa([0.2, 0.4], "bajo") == [1.0, 0.0]
    assert puntuacion_relativa([0.8, 1.05, 1.4], "uno") == pytest.approx([0.2 / 0.35, 1.0, 0.0])
    assert puntuacion_relativa([0.3], "alto") == [0.5]          # uno solo: color neutro


def test_sin_tablas_da_error_claro(cfg_temporal):
    with pytest.raises(FileNotFoundError, match="notebook 06"):
        ultima_carpeta_tablas(cfg_temporal, "valid")


def test_generar_graficos_completo(cfg_temporal, capsys):
    base = cfg_temporal["raiz"] / "reports" / "tablas"
    _escribir_tablas(base / "valid__20261201T1000Z", ["E1"])                       # antigua
    _escribir_tablas(base / "valid__20261207T1000Z", [f"E{i}" for i in range(1, 10)], con_t6=True)
    rutas = generar_graficos(cfg_temporal, "valid")
    assert set(rutas) == {"G1_ejemplos", "G2_modelo_grande", "G3_thinking", "G4_lora", "G5_humana",
                          "G6_coste", "G7_latencia", "matriz_resumen"}
    for ruta_png in rutas.values():
        assert ruta_png.exists() and ruta_png.with_suffix(".pdf").exists()
        assert "valid__20261207T1000Z" in str(ruta_png)                           # la más reciente


def test_generar_graficos_con_lo_que_hay(cfg_temporal, capsys):
    """Como ahora en valid: solo E1, E3 y E6. G2, G3 y G5 no se generan, y se avisa."""
    _escribir_tablas(cfg_temporal["raiz"] / "reports" / "tablas" / "valid__20261207T1000Z", ["E1", "E3", "E6"])
    rutas = generar_graficos(cfg_temporal, "valid")
    salida = capsys.readouterr().out
    assert set(rutas) == {"G1_ejemplos", "G4_lora", "G6_coste", "G7_latencia", "matriz_resumen"}
    assert "G2_modelo_grande: no se genera" in salida and "no hay T6" in salida
