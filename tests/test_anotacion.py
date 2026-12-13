"""Pruebas de la fase F8: anotación humana y T6 (annotation.py). Sin GPU ni internet."""

from __future__ import annotations

import csv
import json
import random

import pytest

from acinotes.annotation import (
    calcular_t6,
    describir_entidad,
    elegir_indices,
    elegir_indices_con_errores,
    elegir_notas,
    elegir_notas_entidades,
    leer_hoja,
    nombre_hoja,
    poner_codigos,
    preparar_anotacion,
)
from acinotes.config import ruta
from acinotes.evaluate import id_metrica
from acinotes.stats import kappa_ponderada

EXPERIMENTOS = [f"E{i}" for i in range(1, 10)]


# --- muestra ----------------------------------------------------------------
def test_cada_sistema_una_vez_por_subconjunto():
    ficheros = {s: [f"D{i:03d}-{s}" for i in range(8)] for s in ("aci", "virtassist", "virtscribe")}
    notas = poner_codigos(elegir_notas(ficheros, EXPERIMENTOS, 3, semilla=42), 42)
    assert len(notas) == 27 and len({n["file"] for n in notas}) == 9           # 9 diálogos
    for subconjunto in ficheros:
        del_sub = [n["experimento"] for n in notas if n["subset"] == subconjunto]
        assert sorted(del_sub) == sorted(EXPERIMENTOS)                         # cada sistema 1 vez
    for consulta in {n["consulta"] for n in notas}:
        sistemas = [n["experimento"] for n in notas if n["consulta"] == consulta]
        assert len(sistemas) == 3 and len(set(sistemas)) == 3                  # 3 sistemas distintos
    # Códigos N01..N27 seguidos dentro de cada consulta
    assert [n["codigo"] for n in notas] == [f"N{i:02d}" for i in range(1, 28)]
    assert [n["consulta"] for n in notas][:3] == ["C1", "C1", "C1"]
    # Misma semilla, misma muestra
    assert notas == poner_codigos(elegir_notas(ficheros, EXPERIMENTOS, 3, semilla=42), 42)


def test_consultas_por_subconjunto_con_dos_sistemas():
    """Diseño de 2026-12-11: E3 y E9, los 2 en cada consulta, 3 consultas por subconjunto."""
    ficheros = {s: [f"D{i:03d}-{s}" for i in range(8)] for s in ("aci", "virtassist", "virtscribe")}
    notas = poner_codigos(elegir_notas(ficheros, ["E3", "E9"], 2, semilla=42,
                                       consultas_por_subconjunto=3), 42)
    assert len(notas) == 18 and len({n["file"] for n in notas}) == 9           # 9 diálogos
    for consulta in {n["consulta"] for n in notas}:
        sistemas = sorted(n["experimento"] for n in notas if n["consulta"] == consulta)
        assert sistemas == ["E3", "E9"]                                        # los 2 en cada una
    for subconjunto in ficheros:
        assert len({n["file"] for n in notas if n["subset"] == subconjunto}) == 3
    entidades = elegir_notas_entidades(notas, 4, semilla=42)
    sistemas = [next(n["experimento"] for n in notas if n["codigo"] == c) for c in entidades]
    assert sorted(sistemas) == ["E3", "E3", "E9", "E9"]                        # 2 por sistema


def test_grupos_se_turnan():
    """4 sistemas de 2 en 2 y 4 consultas: cada sistema sale 2 veces por subconjunto."""
    ficheros = {"aci": [f"D{i:03d}" for i in range(10)]}
    notas = elegir_notas(ficheros, ["E1", "E2", "E3", "E4"], 2, semilla=1, consultas_por_subconjunto=4)
    conteo = {e: [n["experimento"] for n in notas].count(e) for e in ["E1", "E2", "E3", "E4"]}
    assert conteo == {"E1": 2, "E2": 2, "E3": 2, "E4": 2}


def test_entran_todos_los_errores_del_juez():
    veredictos = [{"status": "supported"}] * 30
    veredictos = [dict(v) for v in veredictos]
    for i in (3, 17, 25):
        veredictos[i]["status"] = "not_found"
    veredictos[9]["status"] = "contradicted"
    indices = elegir_indices_con_errores(veredictos, 20, semilla=5)
    assert len(indices) == 20 and indices == sorted(indices)
    assert {3, 9, 17, 25} <= set(indices)                                     # todos los errores
    # Más errores que el máximo: solo errores
    todos_error = [{"status": "contradicted"}] * 25
    assert len(elegir_indices_con_errores(todos_error, 20, semilla=5)) == 20
    # Menos entidades que el máximo: todas
    assert elegir_indices_con_errores(veredictos[:8], 20, semilla=5) == list(range(8))


def test_notas_preferidas_primero():
    ficheros = {s: [f"D{i:03d}-{s}" for i in range(8)] for s in ("aci", "virtassist", "virtscribe")}
    notas = poner_codigos(elegir_notas(ficheros, ["E3", "E9"], 2, semilla=42,
                                       consultas_por_subconjunto=3), 42)
    # Las 4 primeras notas (2 consultas, los 2 sistemas) no son preferidas: no deben salir
    no_preferidas = {"N01", "N02", "N03", "N04"}
    preferidas = {n["codigo"] for n in notas} - no_preferidas
    por_codigo = {n["codigo"]: n for n in notas}
    for semilla in range(20):
        elegidas = elegir_notas_entidades(notas, 4, semilla=semilla, preferidas=preferidas)
        assert sorted(por_codigo[c]["experimento"] for c in elegidas) == ["E3", "E3", "E9", "E9"]
        assert not set(elegidas) & no_preferidas                              # solo preferidas
    # Con prioridades: la nota con más errores entra siempre
    prioridades = {c: 1 for c in preferidas} | {"N10": 9}
    assert "N10" in elegir_notas_entidades(notas, 4, semilla=3, preferidas=prioridades)


def test_notas_de_entidades_repartidas():
    ficheros = {s: [f"D{i:03d}-{s}" for i in range(8)] for s in ("aci", "virtassist", "virtscribe")}
    notas = poner_codigos(elegir_notas(ficheros, EXPERIMENTOS, 3, semilla=7), 7)
    elegidas = elegir_notas_entidades(notas, 10, semilla=7)
    assert len(elegidas) == 10 and len(set(elegidas)) == 10
    por_codigo = {n["codigo"]: n for n in notas}
    sistemas = [por_codigo[c]["experimento"] for c in elegidas]
    subconjuntos = [por_codigo[c]["subset"] for c in elegidas]
    assert max(sistemas.count(e) for e in set(sistemas)) <= 2
    assert max(subconjuntos.count(s) for s in set(subconjuntos)) <= 4


def test_indices_y_descripcion():
    assert elegir_indices(5, 15, 1) == [0, 1, 2, 3, 4]
    indices = elegir_indices(40, 15, 1)
    assert len(indices) == 15 and indices == sorted(indices)
    texto = describir_entidad({"text": "knee pain", "type": "symptom", "polarity": "negated",
                               "attributes": {"laterality": "left"}})
    assert texto == "knee pain (symptom; NEGADA; laterality: left)"


def test_kappa_ponderada_cuenta_la_distancia():
    cerca = kappa_ponderada([4, 4, 2, 2], [5, 5, 1, 1], [1, 2, 3, 4, 5])["kappa"]
    lejos = kappa_ponderada([4, 4, 2, 2], [1, 1, 5, 5], [1, 2, 3, 4, 5])["kappa"]
    assert cerca > 0 > lejos


# --- de principio a fin ------------------------------------------------------
def _metricas_falsas(cfg, run_id, registros, azar):
    """Escribe G-Eval, entidades y ROUGE por nota (valores inventados) como los de evaluate."""
    carpeta = ruta(cfg, "metricas") / run_id
    carpeta.mkdir(parents=True, exist_ok=True)
    criterios = list(cfg["judge_prompts"]["geval"]["criterios"])
    columnas = {"geval": criterios + ["media"], "entities": ["fidelidad", "alucinacion", "recall"],
                "rouge": ["rouge1", "rouge2", "rougeLsum"]}
    detalles = []
    for metrica, submetricas in columnas.items():
        with open(carpeta / f"{id_metrica(cfg, metrica)}__per_note.csv", "w", encoding="utf-8", newline="") as f:
            escritor = csv.DictWriter(f, ["file", "subset", "bloque"] + submetricas)
            escritor.writeheader()
            for r in registros:
                valores = {s: round(azar.uniform(1, 5) if metrica == "geval" else azar.random(), 3)
                           for s in submetricas}
                escritor.writerow({"file": r["file"], "subset": r["subset"], "bloque": "nota", **valores})
    for r in registros:
        e_gen = [{"text": f"dato {i}", "type": "symptom", "polarity": "present", "attributes": {}}
                 for i in range(azar.randint(3, 20))]
        veredictos = [{"status": azar.choice(["supported", "inferred", "contradicted", "not_found"]),
                       "severity": azar.choice(["major", "minor"])} for _ in e_gen]
        detalles.append({"file": r["file"], "subset": r["subset"], "bloque": "nota",
                         "detalle": {"e_gen": e_gen, "v_gen_dialogo": veredictos}})
    with open(carpeta / f"{id_metrica(cfg, 'entities')}__detail.jsonl", "w", encoding="utf-8") as f:
        for linea in detalles:
            f.write(json.dumps(linea) + "\n")


def _rellenar(ruta_xlsx, azar, vacias=0):
    """Rellena una hoja como lo haría un anotador (valores al azar)."""
    from openpyxl import load_workbook

    libro = load_workbook(ruta_xlsx)
    hoja = libro["G-Eval"]
    for fila in hoja.iter_rows(min_row=2):
        for celda in fila[2:7]:
            celda.value = azar.randint(2, 5)
    hoja = libro["Entidades"]
    for fila in hoja.iter_rows(min_row=2):
        fila[4].value = azar.choice(["respaldada", "inferida", "contradicha", "no encontrada"])
        fila[5].value = azar.choice(["grave", "leve"])
    for fila in list(libro["G-Eval"].iter_rows(min_row=2))[:vacias]:
        fila[2].value = None
    libro.save(ruta_xlsx)


def test_anotacion_de_principio_a_fin(cfg_con_datos_falsos, capsys):
    from acinotes.generate import ejecutar_experimento, leer_predicciones
    from acinotes.tables import generar_tablas

    cfg = cfg_con_datos_falsos
    # Esta prueba usa el diseño original (3 sistemas por consulta, una consulta por grupo),
    # sea cual sea el de annotation.yaml.
    cfg["annotation"]["sistemas_por_consulta"] = 3
    cfg["annotation"].pop("consultas_por_subconjunto", None)
    cfg["annotation"]["notas_entidades"] = 10
    cfg["annotation"]["entidades_por_nota"] = 15
    cfg["annotation"]["priorizar_errores_juez"] = False
    (cfg["raiz"] / "configs" / "experiments" / "EX3.yaml").write_text(
        "id: EX3\nmodelo: modelo-prueba\nmodo: nothink\nestrategia: zero-shot\nk: 0\n"
        "lora: false\nsplits: [valid]\n", encoding="utf-8")
    azar = random.Random(0)
    for experimento in ("EX1", "EX2", "EX3"):
        carpeta = ejecutar_experimento(cfg, experimento, "valid")
        _metricas_falsas(cfg, carpeta.name, leer_predicciones(carpeta), azar)

    carpeta = preparar_anotacion(cfg, "valid", experimentos=["EX1", "EX2", "EX3"])
    for fichero in ("textos.html", "hoja_A.xlsx", "hoja_B.xlsx", "clave_notas.csv", "clave_entidades.csv"):
        assert (carpeta / fichero).exists()
    with open(carpeta / "clave_notas.csv", encoding="utf-8") as f:
        clave = list(csv.DictReader(f))
    assert len(clave) == 9 and len({c["file"] for c in clave}) == 3          # 3 consultas × 3 sistemas
    texto = (carpeta / "textos.html").read_text(encoding="utf-8")
    assert "EX1" not in texto and "N01" in texto                              # anónimo

    # Una hoja sin rellenar: todo son problemas, pero no se rompe
    sin_rellenar = leer_hoja(carpeta / nombre_hoja("A"), cfg)
    assert len(sin_rellenar["problemas"]) >= 9 * 5

    _rellenar(carpeta / "hoja_A.xlsx", azar)
    _rellenar(carpeta / "hoja_B.xlsx", azar, vacias=2)
    ruta_t6 = calcular_t6(cfg, "valid")
    salida = capsys.readouterr().out
    assert "Hoja B: 2 celdas vacías" in salida

    with open(ruta_t6, encoding="utf-8") as f:
        t6 = list(csv.DictReader(f))
    secciones = {f["seccion"] for f in t6}
    assert secciones == {"acuerdo_anotadores", "juez_vs_humanos", "metricas_vs_humanos"}
    consistencia = next(f for f in t6 if f["seccion"] == "acuerdo_anotadores" and f["submetrica"] == "consistencia")
    assert consistencia["n"] == "7"                                           # 9 − 2 vacías
    # El juez se compara con los humanos en los 5 criterios y la media, aunque medidas_p5
    # solo incluya algunos (fallo corregido el 2026-12-12: antes salían con n = 0)
    juez_geval = {f["submetrica"]: f for f in t6 if f["seccion"] == "juez_vs_humanos" and f["metrica"] == "geval"}
    assert set(juez_geval) == set(cfg["judge_prompts"]["geval"]["criterios"]) | {"media"}
    assert all(int(f["n"]) > 0 for f in juez_geval.values())
    p5 = [f for f in t6 if f["seccion"] == "metricas_vs_humanos"]
    assert {f["referencia_humana"] for f in p5} == {"media", "consistencia"}
    assert any(f["metrica"] == "rouge" and f["rho"] for f in p5)
    assert (carpeta / "T6_confusion.csv").exists()

    # generar_tablas copia T6 a la carpeta de tablas
    tablas = generar_tablas(cfg, "valid")
    assert (tablas / "T6.csv").exists()
