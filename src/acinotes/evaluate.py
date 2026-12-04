"""Evaluación: aplica las métricas a las notas generadas y guarda los resultados (secciones 7 y 9.1).

Flujo de `evaluar_ejecucion(cfg, run_id)`:

    predictions/<run_id>/predictions.jsonl
              │  para cada nota: la nota completa y sus 4 bloques (postprocess.partir_en_bloques)
              ▼
    unidades de evaluación: (file, subset, bloque, pred, ref)
              │  para cada métrica activa de configs/metrics.yaml
              ▼
    metrics/<run_id>/<métrica>-<versión>__per_note.csv   una fila por nota y bloque
    metrics/<run_id>/<métrica>-<versión>.json            configuración, tiempo, resúmenes

La carpeta de métricas tiene el MISMO nombre que la de predicciones (sección 9).

Bloques: se evalúa un bloque solo si la nota de referencia lo tiene. Si la referencia no
tiene, por ejemplo, RESULTS, no hay con qué comparar y esa pareja se excluye (se cuenta
cuántas). Si la referencia lo tiene y la nota generada no, se evalúa contra un texto vacío:
es una omisión y debe puntuar bajo.

Reanudar: si el JSON de una métrica ya existe, esa métrica se salta. Nunca se sobrescribe.
"""

from __future__ import annotations

import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from acinotes.config import ruta
from acinotes.data import cargar_split
from acinotes.generate import leer_predicciones
from acinotes.naming import separar_run_id
from acinotes.metrics import crear_metrica, metricas_activas
from acinotes.postprocess import partir_en_bloques
from acinotes.provenance import info_hardware, versiones_librerias
from acinotes.stats import media_e_intervalo

# Librerías cuya versión se guarda con cada métrica, para poder reproducir los resultados.
LIBRERIAS_METRICAS = ["rouge-score", "nltk", "bert-score", "transformers", "torch", "numpy"]

# Nombre de la "unidad" nota completa, junto a los bloques de sections.yaml.
NOTA_COMPLETA = "nota"
# Nombre del grupo que reúne todos los subconjuntos en el resumen.
TODOS = "todos"


# ---------------------------------------------------------------------------
# 1. Unidades de evaluación
# ---------------------------------------------------------------------------
def unidades_de_evaluacion(registros: list[dict], cfg: dict, por_bloque: bool) -> tuple[list[dict], dict]:
    """Convierte los registros de predicciones en parejas (pred, ref) para puntuar.

    Devuelve (unidades, excluidas):
        unidades  [{"file", "subset", "bloque", "pred", "ref", "src", "pred_vacia"}, ...]
                  (src = el diálogo, si el registro lo trae; lo usan las métricas con juez)
        excluidas {bloque: nº de notas cuya referencia no tiene ese bloque}
    """
    secciones = cfg["sections"]
    unidades = []
    excluidas = {bloque: 0 for bloque in secciones["bloques"]}
    for registro in registros:
        pred, ref = registro["pred"], registro["ref"]
        unidades.append({"file": registro["file"], "subset": registro["subset"],
                         "bloque": NOTA_COMPLETA, "pred": pred, "ref": ref,
                         "src": registro.get("src"), "pred_vacia": not pred.strip()})
        if not por_bloque:
            continue
        bloques_pred = partir_en_bloques(pred, secciones)
        bloques_ref = partir_en_bloques(ref, secciones)
        for bloque in secciones["bloques"]:
            if not bloques_ref[bloque].strip():
                excluidas[bloque] += 1
                continue
            unidades.append({"file": registro["file"], "subset": registro["subset"],
                             "bloque": bloque, "pred": bloques_pred[bloque],
                             "ref": bloques_ref[bloque], "src": registro.get("src"),
                             "pred_vacia": not bloques_pred[bloque].strip()})
    return unidades, (excluidas if por_bloque else {})


# ---------------------------------------------------------------------------
# 2. Resumen: media e intervalo por bloque y por subconjunto
# ---------------------------------------------------------------------------
def resumir(unidades: list[dict], submetricas: list[str], cfg: dict) -> dict:
    """Devuelve {bloque: {grupo: {submétrica: {"media", "ic_inf", "ic_sup", "n"}}}}.

    `grupo` es "todos" o un subconjunto (aci, virtassist, virtscribe).
    """
    opciones = cfg["metrics"]["resumen"]
    orden_bloques = [NOTA_COMPLETA] + list(cfg["sections"]["bloques"])
    resumen = {}
    for bloque in orden_bloques:
        del_bloque = [u for u in unidades if u["bloque"] == bloque]
        if not del_bloque:
            continue
        grupos = {TODOS: del_bloque}
        for subconjunto in cfg["project"]["subconjuntos"]:
            grupos[subconjunto] = [u for u in del_bloque if u["subset"] == subconjunto]
        resumen[bloque] = {}
        for grupo, lista in grupos.items():
            if not lista:
                continue
            resumen[bloque][grupo] = {
                sub: media_e_intervalo([u.get(sub) for u in lista],
                                       opciones["bootstrap_repeticiones"],
                                       opciones["confianza"], opciones["semilla"])
                for sub in submetricas
            }
            resumen[bloque][grupo]["pred_vacias"] = sum(1 for u in lista if u["pred_vacia"])
    return resumen


# ---------------------------------------------------------------------------
# 3. Guardar
# ---------------------------------------------------------------------------
def _guardar_csv(ruta_csv: Path, unidades: list[dict], submetricas: list[str]) -> None:
    """Una fila por nota y bloque. Las columnas extra (p. ej. `truncado`) van al final."""
    base = ["file", "subset", "bloque", "pred_vacia"]
    extras = sorted({clave for u in unidades for clave in u}
                    - set(base) - set(submetricas) - {"pred", "ref", "src"})
    columnas = base + list(submetricas) + extras
    with open(ruta_csv, "w", encoding="utf-8", newline="") as f:
        # csv.DictWriter (de serie) escribe diccionarios como filas de un CSV.
        # extrasaction="ignore": no escribir las claves que no están en `columnas` (pred, ref).
        escritor = csv.DictWriter(f, fieldnames=columnas, extrasaction="ignore")
        escritor.writeheader()
        escritor.writerows(unidades)


def _guardar_detalles(ruta_jsonl: Path, unidades: list[dict], detalles: list[dict]) -> None:
    """Una línea JSON por pareja con la información extra de la métrica (p. ej. entidades)."""
    with open(ruta_jsonl, "w", encoding="utf-8") as f:
        for unidad, detalle in zip(unidades, detalles):
            fila = {"file": unidad["file"], "subset": unidad["subset"], "bloque": unidad["bloque"],
                    "detalle": detalle}
            f.write(json.dumps(fila, ensure_ascii=False) + "\n")


def id_metrica(cfg: dict, nombre: str) -> str:
    """"rouge-v1": nombre + versión de metrics.yaml (sin cargar la métrica)."""
    return f"{nombre}-{cfg['metrics']['metricas'][nombre]['version']}"


# ---------------------------------------------------------------------------
# 4. Evaluar
# ---------------------------------------------------------------------------
def evaluar_registros(cfg: dict, registros: list[dict], carpeta_salida: Path,
                      nombres: list[str] | None = None, origen: str = "") -> dict:
    """Calcula las métricas `nombres` (por defecto, las activas) y guarda sus ficheros.

    Devuelve {nombre_métrica: ruta del JSON}. Las métricas ya calculadas se saltan.
    """
    nombres = nombres or metricas_activas(cfg)
    carpeta_salida = Path(carpeta_salida)
    carpeta_salida.mkdir(parents=True, exist_ok=True)
    resultados = {}
    for nombre in nombres:
        identificador = id_metrica(cfg, nombre)
        ruta_json = carpeta_salida / f"{identificador}.json"
        if ruta_json.exists():
            print(f"  {identificador}: ya calculada, se salta")
            resultados[nombre] = ruta_json
            continue

        print(f"  {identificador}: calculando…")
        metrica = crear_metrica(nombre, cfg)
        try:
            unidades, excluidas = unidades_de_evaluacion(registros, cfg, metrica.por_bloque)
            inicio = time.perf_counter()
            predicciones = [u["pred"] for u in unidades]
            referencias = [u["ref"] for u in unidades]
            if metrica.necesita_dialogo:
                if any(u["src"] is None for u in unidades):
                    raise ValueError(f"La métrica {identificador} necesita el diálogo y faltan transcripciones")
                puntuaciones = metrica.puntuar(predicciones, referencias,
                                               dialogos=[u["src"] for u in unidades])
            else:
                puntuaciones = metrica.puntuar(predicciones, referencias)
            segundos = time.perf_counter() - inicio
            for unidad, puntuacion in zip(unidades, puntuaciones):
                unidad.update(puntuacion)       # .update añade las claves de `puntuacion`

            # Primero el CSV y al final el JSON: si el JSON existe, la métrica está completa.
            _guardar_csv(carpeta_salida / f"{identificador}__per_note.csv", unidades, metrica.submetricas)
            if metrica.detalles is not None:
                _guardar_detalles(carpeta_salida / f"{identificador}__detail.jsonl", unidades, metrica.detalles)
            salida = {
                "metrica": metrica.descripcion(),
                "id": identificador,
                "origen": origen,
                "fecha": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                # Coste de la evaluación: tiempo y, en las métricas con juez, dinero y tokens.
                "coste": {"segundos": round(segundos, 2), **metrica.coste()},
                "versiones": versiones_librerias(LIBRERIAS_METRICAS),
                "hardware": info_hardware(),
                "n_notas": len(registros),
                "excluidas_por_referencia_sin_bloque": excluidas,
                "resumen": resumir(unidades, metrica.submetricas, cfg),
            }
            with open(ruta_json, "w", encoding="utf-8") as f:
                json.dump(salida, f, indent=2, ensure_ascii=False)
            print(f"  {identificador}: hecho en {segundos:.1f} s")
            resultados[nombre] = ruta_json
        finally:
            metrica.liberar()
    return resultados


def evaluar_ejecucion(cfg: dict, run_id: str, nombres: list[str] | None = None) -> dict:
    """Evalúa predictions/<run_id> y guarda en metrics/<run_id> (mismo nombre)."""
    registros = leer_predicciones(ruta(cfg, "predicciones") / run_id)
    if not registros:
        raise FileNotFoundError(f"No hay predicciones en predictions/{run_id}")
    # Las predicciones no guardan el diálogo: se toma del split (el primer campo del run_id).
    dialogos = {c.file: c.src for c in cargar_split(cfg, separar_run_id(run_id)["split"])}
    for registro in registros:
        registro["src"] = dialogos.get(registro["file"])
    print(f"{run_id}: {len(registros)} notas")
    return evaluar_registros(cfg, registros, ruta(cfg, "metricas") / run_id, nombres, origen=run_id)


def leer_resumen(ruta_json: Path) -> dict:
    """Lee el JSON de una métrica ya calculada."""
    with open(ruta_json, encoding="utf-8") as f:
        return json.load(f)


def leer_por_nota(cfg: dict, run_id: str, nombre: str) -> list[dict]:
    """Filas del CSV por nota de una métrica ya calculada (los números vienen como texto)."""
    ruta_csv = ruta(cfg, "metricas") / run_id / f"{id_metrica(cfg, nombre)}__per_note.csv"
    with open(ruta_csv, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def leer_detalles(cfg: dict, run_id: str, nombre: str) -> list[dict]:
    """Líneas del fichero de detalle (<id>__detail.jsonl) de una métrica con juez."""
    ruta_jsonl = ruta(cfg, "metricas") / run_id / f"{id_metrica(cfg, nombre)}__detail.jsonl"
    with open(ruta_jsonl, encoding="utf-8") as f:
        return [json.loads(linea) for linea in f if linea.strip()]


def comprobar_juez(cfg: dict, run_ids: list[str], masa_minima: float = 0.9) -> dict:
    """Aceptación de F4 (tabla 10.2): masa de probabilidad ≥ 0,9 y JSON válido en todas las notas.

    Mira el CSV por nota de G-Eval (columnas masa_<criterio>) y de entidades (json_fallido).
    Devuelve {"notas", "masa_minima_vista", "llamadas_masa_baja", "json_fallidos", "aceptado"}.
    """
    masas, fallidos, notas = [], 0, 0
    for run_id in run_ids:
        for fila in leer_por_nota(cfg, run_id, "geval"):
            masas += [float(v) for k, v in fila.items() if k.startswith("masa_") and v != ""]
        for fila in leer_por_nota(cfg, run_id, "entities"):
            notas += 1
            fallidos += fila.get("json_fallido") == "True"
    bajas = sum(1 for m in masas if m < masa_minima)
    return {"notas": notas, "masa_minima_vista": min(masas) if masas else None,
            "llamadas_masa_baja": bajas, "json_fallidos": fallidos,
            "aceptado": bool(masas) and bajas == 0 and fallidos == 0}


# Valores que se muestran en la tabla rápida: (métrica, submétrica).
COLUMNAS_TABLA = [("rouge", "rouge1"), ("rouge", "rouge2"), ("rouge", "rougeLsum"),
                  ("bertscore", "f1"), ("bleurt", "bleurt"), ("length", "ratio")]


def tabla_resumen(cfg: dict, run_ids: list[str], bloque: str = NOTA_COMPLETA,
                  grupo: str = TODOS) -> list[dict]:
    """Una fila por ejecución con la media de las métricas principales (las que existan).

    Es una vista rápida para revisar; las tablas del informe (T1–T6) llegan en la fase F6.
    """
    filas = []
    for run_id in run_ids:
        fila = {"run_id": run_id}
        for metrica, submetrica in COLUMNAS_TABLA:
            ruta_json = ruta(cfg, "metricas") / run_id / f"{id_metrica(cfg, metrica)}.json"
            valor = None
            if ruta_json.exists():
                datos = leer_resumen(ruta_json)["resumen"].get(bloque, {}).get(grupo, {})
                valor = (datos.get(submetrica) or {}).get("media")
            fila[f"{metrica}.{submetrica}"] = valor
        filas.append(fila)
    return filas
