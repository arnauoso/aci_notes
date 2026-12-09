"""Tablas T1–T5 y CSV largo (fase F6, secciones 3, 8 y 12).

Flujo de `generar_tablas(cfg, "valid")`:

    predictions/  ──► elegir_ejecuciones: por experimento, la ejecución más reciente
                      COMPLETA del split (todas las notas, sin límite)
                            │
    metrics/<run_id>/*__per_note.csv ──► tabla_larga: una fila por (nota, bloque, métrica, valor)
                            │
            ┌───────────────┼──────────────┬───────────────┬───────────────┐
            ▼               ▼              ▼               ▼               ▼
         T1 sistema     T2 subconjunto   T3 bloque     T4 Wilcoxon     T5 coste y latencia
         × métrica                                      por pares      (de predictions.jsonl)

    reports/tablas/<split>__<fecha>/  T1.csv … T5.csv, metricas_largo.csv, ejecuciones.csv, meta.json

Cada vez se crea una carpeta nueva con la fecha: nunca se sobrescriben tablas anteriores.
T6 (métricas frente a la anotación humana) se genera en F8.

Todo lo que sale de aquí son números calculados a partir de los ficheros: nada se escribe a mano.
"""

from __future__ import annotations

import csv
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path

from acinotes.config import ruta
from acinotes.data import cargar_split
from acinotes.evaluate import NOTA_COMPLETA, TODOS, id_metrica, leer_por_nota, leer_resumen
from acinotes.generate import leer_predicciones, listar_ejecuciones
from acinotes.naming import crear_stamp, separar_run_id
from acinotes.stats import corregir, media_e_intervalo, wilcoxon_emparejado

CARPETA_TABLAS = "tablas"


def orden_experimento(identificador: str) -> tuple:
    """Clave para ordenar ids de experimento por su número: "E2" antes que "E10".

    Separa letras y cifras: "E10" -> ("E", 10). Si no hay cifras, número 0.
    .rstrip("0123456789") (de serie) quita las cifras del final.
    """
    letras = identificador.rstrip("0123456789")
    cifras = identificador[len(letras):]
    return (letras, int(cifras) if cifras else 0)


# ---------------------------------------------------------------------------
# 1. Qué ejecución representa a cada experimento
# ---------------------------------------------------------------------------
def elegir_ejecuciones(ejecuciones: list[dict], split: str, n_notas_split: int) -> dict:
    """Para cada experimento, el run_id más reciente y completo del split.

    `ejecuciones` es lo que devuelve listar_ejecuciones (generate.py):
        [{"run_id", "experimento", "split", "n_notas", "limite"}, ...]
    Completa = sin límite y con todas las notas del split.
    "Más reciente" = mayor stamp (el último campo del run_id, AAAAMMDDTHHMMZ: al ser
    texto con la fecha de mayor a menor unidad, ordenarlo como texto ordena por fecha).

    Devuelve {"E1": "valid__...", ...} solo con los experimentos que tienen alguna completa.
    """
    elegidas: dict[str, str] = {}
    for ejecucion in ejecuciones:
        if ejecucion["split"] != split or ejecucion.get("limite"):
            continue
        if ejecucion["n_notas"] != n_notas_split:
            continue
        actual = elegidas.get(ejecucion["experimento"])
        if actual is None or separar_run_id(ejecucion["run_id"])["stamp"] > separar_run_id(actual)["stamp"]:
            elegidas[ejecucion["experimento"]] = ejecucion["run_id"]
    # Ordenar por número de experimento: E2 antes que E10.
    return dict(sorted(elegidas.items(), key=lambda par: orden_experimento(par[0])))


# ---------------------------------------------------------------------------
# 2. CSV largo: una fila por valor
# ---------------------------------------------------------------------------
def a_numero(texto) -> float | None:
    """Convierte el texto del CSV en número; "" o un texto no numérico -> None.

    float("0.42") (de serie) convierte texto en número decimal; si no puede, lanza
    ValueError, que aquí se convierte en None. "True"/"False" no son puntuaciones: None.
    """
    if texto is None or texto == "" or texto in ("True", "False"):
        return None
    try:
        return float(texto)
    except ValueError:
        return None


def submetricas_de(cfg: dict, run_id: str, metrica: str) -> list[str] | None:
    """Submétricas de una métrica calculada (las del resumen de su JSON); None si no existe.

    Se leen del JSON y no del CSV porque el CSV también tiene columnas auxiliares
    (masa_..., json_fallido...) que no son puntuaciones.
    """
    ruta_json = ruta(cfg, "metricas") / run_id / f"{id_metrica(cfg, metrica)}.json"
    if not ruta_json.exists():
        return None
    resumen = leer_resumen(ruta_json)["resumen"]
    claves = resumen.get(NOTA_COMPLETA, {}).get(TODOS, {})
    return [clave for clave in claves if clave != "pred_vacias"]


def tabla_larga(cfg: dict, elegidas: dict, metricas: list[str]) -> tuple[list[dict], list[str]]:
    """Todas las puntuaciones por nota, en formato largo.

    Devuelve (filas, avisos):
        filas   [{"experimento", "run_id", "file", "subset", "bloque", "metrica",
                  "submetrica", "valor"}, ...]
        avisos  textos del tipo "E6: falta la métrica geval"
    """
    filas, avisos = [], []
    for experimento, run_id in elegidas.items():
        for metrica in metricas:
            submetricas = submetricas_de(cfg, run_id, metrica)
            if submetricas is None:
                avisos.append(f"{experimento}: falta la métrica {metrica} ({run_id})")
                continue
            for fila_csv in leer_por_nota(cfg, run_id, metrica):
                for submetrica in submetricas:
                    filas.append({
                        "experimento": experimento, "run_id": run_id,
                        "file": fila_csv["file"], "subset": fila_csv["subset"],
                        "bloque": fila_csv["bloque"], "metrica": metrica,
                        "submetrica": submetrica, "valor": a_numero(fila_csv.get(submetrica)),
                    })
    return filas, avisos


# ---------------------------------------------------------------------------
# 3. T1–T3: medias con intervalo
# ---------------------------------------------------------------------------
def _agrupar(filas: list[dict], claves: list[str]) -> dict:
    """Agrupa filas por los valores de `claves`: {(v1, v2, ...): [valores], ...}.

    Mantiene el orden en que aparece cada grupo por primera vez (los diccionarios de
    Python conservan el orden de inserción).
    """
    grupos: dict[tuple, list] = {}
    for fila in filas:
        clave = tuple(fila[c] for c in claves)
        # .setdefault(clave, []) devuelve la lista del grupo, creándola si no existe.
        grupos.setdefault(clave, []).append(fila["valor"])
    return grupos


def tabla_medias(filas: list[dict], claves: list[str], opciones: dict) -> list[dict]:
    """Una fila por grupo con media, intervalo del 95 % (bootstrap) y n."""
    salida = []
    for clave, valores in _agrupar(filas, claves).items():
        estadistica = media_e_intervalo(valores, opciones["bootstrap_repeticiones"],
                                        opciones["confianza"], opciones["semilla"])
        # dict(zip(...)) empareja cada nombre de columna con su valor.
        salida.append({**dict(zip(claves, clave)), **estadistica})
    return salida


def tabla_t1(filas: list[dict], opciones: dict) -> list[dict]:
    """T1: sistema × métrica, nota completa, todos los subconjuntos."""
    notas = [f for f in filas if f["bloque"] == NOTA_COMPLETA]
    return tabla_medias(notas, ["experimento", "run_id", "metrica", "submetrica"], opciones)


def tabla_t2(filas: list[dict], opciones: dict) -> list[dict]:
    """T2: como T1, separado por subconjunto (aci, virtassist, virtscribe)."""
    notas = [f for f in filas if f["bloque"] == NOTA_COMPLETA]
    # sorted con key: agrupa primero por subconjunto para que la tabla se lea mejor.
    notas = sorted(notas, key=lambda f: f["subset"])
    return tabla_medias(notas, ["subset", "experimento", "metrica", "submetrica"], opciones)


def tabla_t3(filas: list[dict], opciones: dict) -> list[dict]:
    """T3: por bloque de la nota (solo métricas calculadas por bloque)."""
    bloques = [f for f in filas if f["bloque"] != NOTA_COMPLETA]
    return tabla_medias(bloques, ["bloque", "experimento", "metrica", "submetrica"], opciones)


# ---------------------------------------------------------------------------
# 4. T4: comparaciones por pares
# ---------------------------------------------------------------------------
def tabla_t4(filas: list[dict], comparaciones: list[dict], metodo: str, alfa: float) -> list[dict]:
    """T4: Wilcoxon emparejado por consulta, nota completa, con p corregida.

    Para cada comparación (a, b) de stats.yaml y cada submétrica: se emparejan las notas
    que tienen valor en los dos experimentos (mismo `file`) y se aplica Wilcoxon.
    La corrección se hace por familias: todas las comparaciones de una misma submétrica.
    Si falta alguno de los dos experimentos, la fila sale con p vacía y un motivo.
    """
    notas = [f for f in filas if f["bloque"] == NOTA_COMPLETA]
    # valores[(experimento, metrica, submetrica)] = {file: valor}
    valores: dict[tuple, dict] = {}
    for fila in notas:
        valores.setdefault((fila["experimento"], fila["metrica"], fila["submetrica"]), {})[fila["file"]] = fila["valor"]
    submetricas = list(dict.fromkeys((f["metrica"], f["submetrica"]) for f in notas))

    salida = []
    for metrica, submetrica in submetricas:
        familia = []
        for comparacion in comparaciones:
            a, b = comparacion["a"], comparacion["b"]
            de_a = valores.get((a, metrica, submetrica))
            de_b = valores.get((b, metrica, submetrica))
            fila = {"pregunta": comparacion.get("pregunta"), "a": a, "b": b,
                    "metrica": metrica, "submetrica": submetrica}
            if de_a is None or de_b is None:
                faltan = [e for e, d in ((a, de_a), (b, de_b)) if d is None]
                fila.update({"n": 0, "media_a": None, "media_b": None, "diferencia": None,
                             "estadistico": None, "p": None,
                             "motivo": f"faltan {', '.join(faltan)}"})
            else:
                comunes = sorted(set(de_a) & set(de_b))   # notas presentes en los dos
                fila.update(wilcoxon_emparejado([de_a[f] for f in comunes], [de_b[f] for f in comunes]))
                fila["motivo"] = ""
            familia.append(fila)
        corregidas = corregir([fila["p"] for fila in familia], metodo)
        for fila, p_corregida in zip(familia, corregidas):
            fila["p_corregida"] = p_corregida
            fila["correccion"] = metodo
            fila["significativa"] = None if p_corregida is None else p_corregida < alfa
        salida.extend(familia)
    return salida


# ---------------------------------------------------------------------------
# 5. T5: coste y latencia
# ---------------------------------------------------------------------------
def _media(valores: list) -> float | None:
    limpios = [v for v in valores if v is not None]
    # statistics.mean (de serie en Python) calcula la media de una lista.
    return statistics.mean(limpios) if limpios else None


def fila_coste(experimento: str, run_id: str, registros: list[dict], meta: dict,
               coste_evaluacion: float | None, precio_gpu_hora: float | None = None) -> dict:
    """Una fila de T5 a partir de las notas generadas (predictions.jsonl) y su meta.json.

    - latencia: MEDIANA de segundos por nota (sección 8); statistics.median es de serie.
    - coste por nota: media del campo `cost` de cada registro (API); None si no hay precio.
    - modelos locales sin precio (Colab gratuito): horas de GPU y "no aplica (gratuito)".
    - coste equivalente por nota (para comparar todos en el mismo eje, gráfico G6):
      el de la API si lo hay; en local, segundos medios por nota / 3600 × precio_gpu_hora
      (prices.yaml > gpu: lo que costaría alquilar la GPU). None si no hay precio.
    """
    segundos = [r["seconds"] for r in registros]
    costes = [r.get("cost") for r in registros]
    coste_nota = _media(costes)
    local = meta.get("modelo", {}).get("backend") == "hf_local"
    if coste_nota is not None:
        nota_coste = ""
    elif local:
        nota_coste = "no aplica (GPU gratuita de Colab)"
    else:
        nota_coste = "sin precio en prices.yaml"
    coste_gpu = None
    if local and precio_gpu_hora is not None and segundos:
        coste_gpu = statistics.mean(segundos) / 3600 * precio_gpu_hora
    coste_equivalente = coste_nota if coste_nota is not None else coste_gpu
    return {
        "experimento": experimento,
        "run_id": run_id,
        "n_notas": len(registros),
        "latencia_mediana_s": statistics.median(segundos) if segundos else None,
        "latencia_media_s": _media(segundos),
        "segundos_totales": sum(segundos),
        "horas_gpu": sum(segundos) / 3600 if local else None,
        "tokens_entrada_media": _media([r["tokens"]["input"] for r in registros]),
        "tokens_nota_media": _media([r["tokens"]["note"] for r in registros]),
        "tokens_razonamiento_media": _media([r["tokens"]["reasoning"] for r in registros]),
        "notas_en_limite": sum(1 for r in registros if r.get("hit_limit")),
        "razonamientos_cortados": sum(1 for r in registros if r.get("reasoning_truncated")),
        "coste_por_nota": coste_nota,
        "coste_por_1000_notas": coste_nota * 1000 if coste_nota is not None else None,
        "coste_generacion_total": sum(c for c in costes if c is not None) if coste_nota is not None else None,
        "coste_evaluacion_total": coste_evaluacion,
        "moneda": (meta.get("moneda") or "") if coste_nota is not None or coste_evaluacion else "",
        "nota_coste": nota_coste,
        "coste_gpu_por_nota": coste_gpu,
        "coste_equivalente_por_nota": coste_equivalente,
        "coste_equivalente_fuente": ("api" if coste_nota is not None
                                     else "gpu alquilada" if coste_gpu is not None else ""),
    }


def coste_evaluacion(cfg: dict, run_id: str, metricas: list[str]) -> float | None:
    """Suma del importe de las métricas con coste (las del juez) ya calculadas para run_id."""
    total, alguno = 0.0, False
    for metrica in metricas:
        ruta_json = ruta(cfg, "metricas") / run_id / f"{id_metrica(cfg, metrica)}.json"
        if not ruta_json.exists():
            continue
        importe = (leer_resumen(ruta_json).get("coste") or {}).get("importe")
        if importe is not None:
            total += importe
            alguno = True
    return total if alguno else None


def tabla_t5(cfg: dict, elegidas: dict, metricas: list[str]) -> list[dict]:
    """T5: coste y latencia por nota de cada experimento.

    El precio de la GPU sale de prices.yaml > gpu > colab_t4 > por_hora (null = sin precio).
    """
    precio_gpu_hora = (cfg["prices"].get("gpu") or {}).get("colab_t4", {}).get("por_hora")
    filas = []
    for experimento, run_id in elegidas.items():
        carpeta = ruta(cfg, "predicciones") / run_id
        with open(carpeta / "meta.json", encoding="utf-8") as f:
            meta = json.load(f)
        filas.append(fila_coste(experimento, run_id, leer_predicciones(carpeta), meta,
                                coste_evaluacion(cfg, run_id, metricas), precio_gpu_hora))
    return filas


# ---------------------------------------------------------------------------
# 6. Guardar y función principal
# ---------------------------------------------------------------------------
def guardar_csv(ruta_csv: Path, filas: list[dict]) -> None:
    """Escribe una lista de diccionarios como CSV (columnas = claves de la primera fila)."""
    columnas = list(dict.fromkeys(clave for fila in filas for clave in fila)) if filas else ["vacia"]
    with open(ruta_csv, "w", encoding="utf-8", newline="") as f:
        escritor = csv.DictWriter(f, fieldnames=columnas)
        escritor.writeheader()
        escritor.writerows(filas)


def generar_tablas(cfg: dict, split: str = "valid") -> Path:
    """Genera T1–T5, el CSV largo y la lista de ejecuciones usadas. Devuelve la carpeta.

    Imprime qué ejecución representa a cada experimento y qué falta (experimentos sin
    ejecución completa, métricas sin calcular), para que nada se quede fuera sin avisar.
    """
    cfg_stats = cfg["stats"]
    metricas = cfg_stats["metricas"]
    n_split = len(cargar_split(cfg, split))
    elegidas = elegir_ejecuciones(listar_ejecuciones(cfg), split, n_split)
    if not elegidas:
        raise ValueError(f"No hay ninguna ejecución completa de '{split}' ({n_split} notas).")

    print(f"Ejecuciones completas de {split} ({n_split} notas):")
    for experimento, run_id in elegidas.items():
        print(f"  {experimento}: {run_id}")
    faltan = [e for e in sorted({c[l] for c in cfg_stats["comparaciones"] for l in ("a", "b")},
                                key=orden_experimento) if e not in elegidas]
    if faltan:
        print(f"  Sin ejecución completa: {', '.join(faltan)}")

    filas, avisos = tabla_larga(cfg, elegidas, metricas)
    for aviso in avisos:
        print("  AVISO", aviso)

    opciones = cfg["metrics"]["resumen"]
    carpeta = ruta(cfg, "informes") / CARPETA_TABLAS / f"{split}__{crear_stamp()}"
    # exist_ok=False: si ya existiera (dos llamadas en el mismo minuto), error en vez de pisarla.
    carpeta.mkdir(parents=True, exist_ok=False)
    tablas = {
        "T1": tabla_t1(filas, opciones),
        "T2": tabla_t2(filas, opciones),
        "T3": tabla_t3(filas, opciones),
        "T4": tabla_t4(filas, cfg_stats["comparaciones"], cfg_stats["correccion"], cfg_stats["alfa"]),
        "T5": tabla_t5(cfg, elegidas, metricas),
    }
    for nombre, contenido in tablas.items():
        guardar_csv(carpeta / f"{nombre}.csv", contenido)
    guardar_csv(carpeta / "metricas_largo.csv", filas)
    guardar_csv(carpeta / "ejecuciones.csv",
                [{"experimento": e, "run_id": r} for e, r in elegidas.items()])
    copiar_t6(cfg, split, carpeta)
    with open(carpeta / "meta.json", "w", encoding="utf-8") as f:
        json.dump({"split": split, "fecha": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   "ejecuciones": elegidas, "sin_ejecucion": faltan, "avisos": avisos,
                   "stats": cfg_stats, "resumen": opciones},
                  f, indent=2, ensure_ascii=False)
    print(f"Tablas en: {carpeta}")
    return carpeta


def copiar_t6(cfg: dict, split: str, carpeta: Path) -> None:
    """Copia T6 (F8) de la anotación más reciente del split, si ya se calculó.

    T6 no se calcula aquí: sale de las hojas de anotación (annotation.py > calcular_t6).
    Se copia para que cada carpeta de tablas esté completa y el notebook 07 dibuje G5.
    """
    base = ruta(cfg, "anotaciones")
    anotaciones = sorted(base.glob(f"{split}__*")) if base.exists() else []
    if anotaciones and (anotaciones[-1] / "T6.csv").exists():
        for nombre in ("T6.csv", "T6_confusion.csv"):
            if (anotaciones[-1] / nombre).exists():
                (carpeta / nombre).write_bytes((anotaciones[-1] / nombre).read_bytes())
        print(f"  T6 copiada de {anotaciones[-1].name}")


def leer_tabla(carpeta: Path, nombre: str) -> list[dict]:
    """Lee una tabla generada (p. ej. "T1") como lista de diccionarios (valores como texto)."""
    with open(Path(carpeta) / f"{nombre}.csv", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))
