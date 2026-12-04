"""Resultados publicados de ACI-Bench: comprobación de nuestras métricas (aceptación de F3).

Idea: el repositorio de ACI-Bench incluye las notas que generaron otros sistemas (los de
la tabla publicada; cuáles se usan lo dice project.yaml > referencias_publicadas) y sus
puntuaciones publicadas. Si calculamos NUESTRAS métricas sobre esas mismas notas,
deberíamos obtener valores parecidos a los publicados:

    notas de un sistema (repositorio) ──► nuestras métricas ──► ¿ROUGE-1 ≈ el de la tabla publicada?

Qué se puede esperar:
- ROUGE con los ajustes del script oficial (`rouge_oficial` en metrics.yaml: sin raíces de
  palabras, frases partidas por saltos de línea): prácticamente igual a lo publicado.
  Esta es la prueba de aceptación.
- ROUGE con los ajustes de la guía (`rouge`): algo más alto, porque compara raíces de palabras
  ("injured" = "injury") y parte rougeLsum en frases reales con nltk. Solo se informa.
- BERTScore y BLEURT: NO comparables en valor, porque el artículo usó otros modelos
  (deberta-xlarge-mnli y BLEURT-20) y la guía usa Longformer y bleurt-base-512.
  Solo se informa, y se mira que el orden entre sistemas sea el mismo.

Sobre test1: aquí no se evalúa NINGÚN sistema nuestro; solo se comprueba la implementación
de las métricas con notas de otros sistemas. No influye en ninguna decisión de nuestros modelos.
"""

from __future__ import annotations

import csv
import json
import shutil
import tempfile
from pathlib import Path

from acinotes.config import ruta
from acinotes.data import _clonar_repositorio, cargar_split
from acinotes.evaluate import evaluar_registros, id_metrica, leer_resumen
from acinotes.naming import normalizar_campo
from acinotes.provenance import commit_git, sha256_de_fichero

NOMBRE_MANIFIESTO = "MANIFEST_PUBLICADAS.json"
# Columna de la tabla publicada -> submétrica de ROUGE. Los valores se multiplican por 100.
COLUMNAS_ROUGE = {
    "ROUGE-1": "rouge1",
    "ROUGE-2": "rouge2",
    "ROUGE-L": "rougeLsum",   # las tablas de ACI-Bench llaman "ROUGE-L" a rougeLsum
}
# Columnas que no se comparan con tolerancia (otros modelos): (métrica, submétrica).
COLUMNAS_INFORMATIVAS = {
    "BERTScore": ("bertscore", "f1"),
    "BLEURT": ("bleurt", "bleurt"),
}
# El ROUGE de la guía (sección 7.2), que se muestra como información si está calculado.
ROUGE_GUIA = "rouge"


def _carpeta(cfg: dict) -> Path:
    return cfg["raiz"] / cfg["project"]["referencias_publicadas"]["carpeta"]


def ruta_local(cfg: dict, ruta_en_repo: str) -> Path:
    """Dónde queda en nuestro proyecto un fichero del repositorio (por su nombre)."""
    return _carpeta(cfg) / Path(ruta_en_repo).name


# ---------------------------------------------------------------------------
# 1. Descargar
# ---------------------------------------------------------------------------
def importar_publicadas(cfg: dict, desde_carpeta: Path | None = None) -> dict:
    """Copia la tabla y las predicciones publicadas a data/published (nunca sobrescribe)."""
    opciones = cfg["project"]["referencias_publicadas"]
    fuente = cfg["project"]["fuente_datos"]
    destino = _carpeta(cfg)
    destino.mkdir(parents=True, exist_ok=True)
    ficheros = [opciones["tabla"], *opciones["sistemas"].values()]

    with tempfile.TemporaryDirectory() as temporal:
        if desde_carpeta is None:
            raiz_clon = Path(temporal) / "aci-bench"
            _clonar_repositorio(fuente["repositorio"], raiz_clon, fuente.get("commit"))
        else:
            raiz_clon = Path(desde_carpeta)
        huellas = {}
        for relativo in ficheros:
            origen = raiz_clon / relativo
            if not origen.is_file():
                raise FileNotFoundError(f"No existe {relativo} en el repositorio")
            copia = ruta_local(cfg, relativo)
            huella = sha256_de_fichero(origen)
            if copia.exists() and sha256_de_fichero(copia) != huella:
                raise FileExistsError(f"{copia} ya existe con otro contenido; no se sobrescribe")
            if not copia.exists():
                shutil.copy2(origen, copia)
            huellas[relativo] = huella
        commit = commit_git(raiz_clon)

    manifiesto = {"repositorio": fuente["repositorio"], "commit": commit, "ficheros": huellas}
    ruta_manifiesto = destino / NOMBRE_MANIFIESTO
    if not ruta_manifiesto.exists():
        with open(ruta_manifiesto, "w", encoding="utf-8") as f:
            json.dump(manifiesto, f, indent=2)
    return manifiesto


# ---------------------------------------------------------------------------
# 2. Leer predicciones y tabla
# ---------------------------------------------------------------------------
def registros_publicados(cfg: dict, sistema: str) -> list[dict]:
    """Las notas publicadas de `sistema`, emparejadas con nuestras referencias del split.

    Los ficheros publicados usan "D2N088"; nuestros identificadores, "D2N088-virtassist".
    Se emparejan por la parte anterior al último guion.
    """
    opciones = cfg["project"]["referencias_publicadas"]
    lista = cargar_split(cfg, opciones["split"])
    consultas = {c.file.rsplit("-", 1)[0]: c for c in lista}
    if len(consultas) != len(lista):
        raise ValueError("Dos consultas comparten el identificador corto: no se pueden emparejar")
    registros = []
    with open(ruta_local(cfg, opciones["sistemas"][sistema]), encoding="utf-8", newline="") as f:
        # csv.DictReader (de serie) lee cada fila como un diccionario {columna: valor}.
        for fila in csv.DictReader(f):
            consulta = consultas.get(fila["encounter_id"])
            if consulta is None:
                raise KeyError(f"{fila['encounter_id']} no está en el split {opciones['split']}")
            registros.append({"file": consulta.file, "subset": consulta.subset,
                              "pred": fila["note"], "ref": consulta.tgt, "src": consulta.src})
    if len(registros) != len(consultas):
        raise ValueError(f"{sistema}: {len(registros)} notas publicadas para {len(consultas)} consultas")
    return registros


def leer_tabla_publicada(ruta_tabla: Path) -> dict:
    """Lee una tabla de ACI-Bench (tables/*.csv). Devuelve {sección: {modelo: {columna: valor}}}.

    El fichero tiene varias tablas seguidas; cada una empieza con su título (p. ej. "ALL") en una
    línea sin comas, seguida de la cabecera "Model,ROUGE-1,...". Las líneas sin comas dentro de
    una tabla son títulos de grupo ("BART-based") y se ignoran. "NA" = sin valor (None).
    """
    lineas = [l.strip() for l in Path(ruta_tabla).read_text(encoding="utf-8").splitlines()]
    tablas = {}
    seccion, columnas = None, None
    for i, linea in enumerate(lineas):
        if not linea:
            continue
        siguiente = lineas[i + 1] if i + 1 < len(lineas) else ""
        if "," not in linea and siguiente.startswith("Model,"):
            seccion = linea
            tablas[seccion] = {}
        elif linea.startswith("Model,"):
            columnas = linea.split(",")[1:]
        elif "," in linea and seccion is not None and columnas is not None:
            partes = linea.split(",")
            valores = [None if v == "NA" else float(v) for v in partes[1:]]
            tablas[seccion][partes[0]] = dict(zip(columnas, valores))
    return tablas


# ---------------------------------------------------------------------------
# 3. Comparar
# ---------------------------------------------------------------------------
def carpeta_metricas_publicadas(cfg: dict, sistema: str) -> Path:
    """metrics/<split>__publicado__<sistema>: no es una ejecución nuestra, por eso no lleva fecha."""
    split = cfg["project"]["referencias_publicadas"]["split"]
    return ruta(cfg, "metricas") / f"{split}__publicado__{normalizar_campo(sistema)}"


def _media_calculada(cfg: dict, carpeta: Path, metrica: str, submetrica: str) -> float | None:
    """Media ×100 de una métrica ya calculada sobre la nota completa, o None si no existe."""
    ruta_json = carpeta / f"{id_metrica(cfg, metrica)}.json"
    if not ruta_json.exists():
        return None
    media = leer_resumen(ruta_json)["resumen"]["nota"]["todos"][submetrica]["media"]
    return round(media * 100, 2)


def comparar_con_publicado(cfg: dict, sistema: str) -> list[dict]:
    """Filas {sistema, columna, metrica, nuestro, publicado, diferencia, dentro_tolerancia}.

    - ROUGE con los ajustes oficiales (metrics.yaml > comprobacion_publicada > metrica_rouge):
      se compara con tolerancia. Es la prueba de aceptación.
    - ROUGE de la guía, BERTScore y BLEURT: solo información (dentro_tolerancia = None),
      y solo si están calculados.
    """
    opciones = cfg["project"]["referencias_publicadas"]
    comprobacion = cfg["metrics"]["comprobacion_publicada"]
    tabla = leer_tabla_publicada(ruta_local(cfg, opciones["tabla"]))
    publicados = tabla[opciones["seccion_tabla"]][sistema]
    carpeta = carpeta_metricas_publicadas(cfg, sistema)

    def fila(columna, metrica, submetrica, comparable):
        nuestro = _media_calculada(cfg, carpeta, metrica, submetrica)
        publicado = publicados.get(columna)
        diferencia = round(nuestro - publicado, 2) if None not in (nuestro, publicado) else None
        dentro = None
        if comparable and diferencia is not None:
            dentro = abs(diferencia) <= comprobacion["tolerancia_rouge"]
        return {"sistema": sistema, "columna": columna, "metrica": metrica, "nuestro": nuestro,
                "publicado": publicado, "diferencia": diferencia, "dentro_tolerancia": dentro}

    filas = []
    for columna, submetrica in COLUMNAS_ROUGE.items():
        filas.append(fila(columna, comprobacion["metrica_rouge"], submetrica, comparable=True))
    for columna, submetrica in COLUMNAS_ROUGE.items():
        if _media_calculada(cfg, carpeta, ROUGE_GUIA, submetrica) is not None:
            filas.append(fila(columna, ROUGE_GUIA, submetrica, comparable=False))
    for columna, (metrica, submetrica) in COLUMNAS_INFORMATIVAS.items():
        if _media_calculada(cfg, carpeta, metrica, submetrica) is not None:
            filas.append(fila(columna, metrica, submetrica, comparable=False))
    return filas


def comprobar_publicadas(cfg: dict, nombres: list[str] | None = None) -> dict:
    """Aceptación de F3: calcula nuestras métricas sobre cada sistema publicado y compara.

    Por defecto calcula solo el ROUGE con ajustes oficiales (rápido). Con `nombres` se pueden
    calcular otras (p. ej. ["bertscore", "bleurt"]) para verlas como información.
    Devuelve {"filas": [...], "aceptado": True/False}. Aceptado = todos los ROUGE oficiales
    de todos los sistemas dentro de la tolerancia de metrics.yaml.
    """
    nombres = nombres or [cfg["metrics"]["comprobacion_publicada"]["metrica_rouge"]]
    filas = []
    for sistema in cfg["project"]["referencias_publicadas"]["sistemas"]:
        print(f"Sistema publicado: {sistema}")
        evaluar_registros(cfg, registros_publicados(cfg, sistema),
                          carpeta_metricas_publicadas(cfg, sistema), nombres,
                          origen=f"publicado:{sistema}")
        filas.extend(comparar_con_publicado(cfg, sistema))
    comprobadas = [f["dentro_tolerancia"] for f in filas if f["dentro_tolerancia"] is not None]
    return {"filas": filas, "aceptado": bool(comprobadas) and all(comprobadas)}
