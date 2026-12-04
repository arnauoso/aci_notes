"""Datos de ACI-Bench: descarga, lectura y comprobación de la partición en bloques.

Esquema del flujo:

    GitHub wyim/aci-bench                       data/raw/
    data/challenge_data_json/*.json ── importar_datos() ──> *.json + MANIFEST.json (SHA-256)
                                                               │
                         cargar_split(cfg, "valid") <──────────┤  lista de Consulta
                         cargar_bloques_oficiales(cfg, ...) <──┘  {bloque: {file: texto}}
                                                               │
                         comprobar_particion(cfg) ── compara nuestra partición (postprocess)
                                                     con los ficheros oficiales por bloque

Cada fichero de ACI-Bench es un JSON con esta forma:
    {"data": [{"file": "D2N071-virtassist", "src": "[doctor] hi ...", "tgt": "CHIEF COMPLAINT ..."}, ...]}
"""

from __future__ import annotations

# `json` (de serie) lee y escribe ficheros JSON (texto con diccionarios y listas).
import json
# `shutil` (de serie) copia ficheros; `tempfile` crea carpetas temporales que se borran solas.
import shutil
import subprocess
import tempfile
# `dataclass` (de serie) crea clases sencillas para guardar datos con nombre.
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from acinotes.config import ruta
from acinotes.postprocess import normalizar_espacios, partir_en_bloques
from acinotes.provenance import commit_git, sha256_de_fichero

NOMBRE_MANIFIESTO = "MANIFEST.json"
# Texto con el que los ficheros oficiales por bloque marcan un bloque vacío.
MARCA_VACIO = "#####EMPTY#####"


# ---------------------------------------------------------------------------
# 1. Una consulta de ACI-Bench
# ---------------------------------------------------------------------------
@dataclass
class Consulta:
    """Una consulta médico-paciente.

    `@dataclass` crea automáticamente el constructor, así que se puede escribir:
        Consulta(file="D2N071-virtassist", subset="virtassist", src="...", tgt="...", split="valid")
    y luego leer los campos con consulta.file, consulta.src, etc.
    """

    file: str     # identificador, p. ej. "D2N071-virtassist"
    subset: str   # aci / virtassist / virtscribe
    src: str      # transcripción con [doctor] / [patient]
    tgt: str      # nota clínica de referencia
    split: str    # nombre corto del split (train, valid, test1...)


def subconjunto_de(file: str) -> str:
    """El subconjunto es lo que va tras el último guion: "D2N071-virtassist" -> "virtassist"."""
    # .rsplit("-", 1) parte el texto por el ÚLTIMO guion como mucho una vez:
    #   "D2N071-virtassist".rsplit("-", 1) -> ["D2N071", "virtassist"]
    # [-1] se queda con el último elemento de la lista.
    return file.rsplit("-", 1)[-1]


# ---------------------------------------------------------------------------
# 2. Leer los ficheros descargados
# ---------------------------------------------------------------------------
def leer_json_aci(ruta_fichero: Path) -> list[dict]:
    """Lee un fichero JSON de ACI-Bench y devuelve la lista que hay bajo "data"."""
    with open(ruta_fichero, encoding="utf-8") as f:
        contenido = json.load(f)
    return contenido["data"]


def fichero_de_split(cfg: dict, split: str) -> Path:
    """Ruta en data/raw del fichero completo (_full.json) de un split corto ("valid"...)."""
    splits = cfg["project"]["splits"]
    if split not in splits:
        raise KeyError(f"Split desconocido '{split}'. Disponibles: {', '.join(splits)}")
    return ruta(cfg, "datos_raw") / splits[split]


def cargar_split(cfg: dict, split: str) -> list[Consulta]:
    """Carga todas las consultas de un split como una lista de `Consulta`."""
    ruta_fichero = fichero_de_split(cfg, split)
    if not ruta_fichero.is_file():
        raise FileNotFoundError(
            f"No existe {ruta_fichero}. Descarga los datos con: python scripts/import_data.py"
        )
    consultas = []
    for elemento in leer_json_aci(ruta_fichero):
        consultas.append(
            Consulta(
                file=elemento["file"],
                subset=subconjunto_de(elemento["file"]),
                src=elemento["src"],
                tgt=elemento["tgt"],
                split=split,
            )
        )
    return consultas


def cargar_bloques_oficiales(cfg: dict, split: str) -> dict:
    """Carga los ficheros oficiales por bloque de un split.

    Para "valid" lee valid_subjective.json, valid_objective_exam.json, etc.
    (el nombre sale de cambiar "_full.json" por "_<bloque>.json").
    Devuelve {bloque: {file: texto_del_bloque}}.

    Ojo: en esos ficheros el identificador lleva el bloque al final
    ("D2N001-virtassist-objective_exam"). Se lo quitamos para que coincida
    con el de _full.json ("D2N001-virtassist").
    """
    fichero_completo = fichero_de_split(cfg, split)
    resultado = {}
    for bloque in cfg["sections"]["bloques"]:
        nombre = fichero_completo.name.replace("_full.json", f"_{bloque}.json")
        sufijo = f"-{bloque}"
        textos = {}
        for elemento in leer_json_aci(fichero_completo.with_name(nombre)):
            identificador = elemento["file"]
            # .endswith(sufijo) (de serie) dice si el texto termina en `sufijo`.
            if identificador.endswith(sufijo):
                # identificador[:-len(sufijo)] = el texto sin sus últimos len(sufijo) caracteres.
                identificador = identificador[: -len(sufijo)]
            texto = elemento["tgt"]
            # Los bloques vacíos vienen marcados como "objective_exam: #####EMPTY#####.":
            # los convertimos en texto vacío.
            if MARCA_VACIO in texto:
                texto = ""
            textos[identificador] = texto
        resultado[bloque] = textos
    return resultado


# ---------------------------------------------------------------------------
# 3. Descargar los datos (import_data)
# ---------------------------------------------------------------------------
def _clonar_repositorio(url: str, destino: Path, commit: str | None) -> None:
    """Clona el repositorio de GitHub con `git` (debe estar instalado)."""
    if commit is None:
        # --depth 1: solo la última versión, sin historia (más rápido).
        subprocess.run(["git", "clone", "--depth", "1", url, str(destino)], check=True)
    else:
        subprocess.run(["git", "clone", url, str(destino)], check=True)
        subprocess.run(["git", "-C", str(destino), "checkout", commit], check=True)


def importar_datos(cfg: dict, desde_carpeta: Path | None = None) -> dict:
    """Copia los JSON de ACI-Bench a data/raw y guarda su huella SHA-256 en MANIFEST.json.

    - Sin `desde_carpeta`: clona el repositorio de project.yaml en una carpeta temporal.
    - Con `desde_carpeta`: usa un clon que ya tengas en disco (útil sin internet).

    Nunca sobrescribe: si un fichero ya existe con contenido distinto, se detiene con error.
    Devuelve el manifiesto (diccionario con repositorio, commit, fecha y huellas).
    """
    fuente = cfg["project"]["fuente_datos"]
    destino = ruta(cfg, "datos_raw")
    destino.mkdir(parents=True, exist_ok=True)

    # TemporaryDirectory crea una carpeta temporal que se borra al salir del `with`.
    with tempfile.TemporaryDirectory() as carpeta_temporal:
        if desde_carpeta is None:
            raiz_clon = Path(carpeta_temporal) / "aci-bench"
            _clonar_repositorio(fuente["repositorio"], raiz_clon, fuente.get("commit"))
        else:
            raiz_clon = Path(desde_carpeta)

        origen = raiz_clon / fuente["carpeta"]
        # sorted(...) ordena la lista de ficheros para que el resultado sea siempre igual.
        ficheros = sorted(origen.glob("*.json"))
        if not ficheros:
            raise FileNotFoundError(f"No hay ficheros .json en {origen}")

        huellas = {}
        for fichero in ficheros:
            huella = sha256_de_fichero(fichero)
            copia = destino / fichero.name
            if copia.exists():
                if sha256_de_fichero(copia) != huella:
                    raise FileExistsError(
                        f"{copia} ya existe con otro contenido. No se sobrescribe: "
                        "bórralo a mano si de verdad quieres reemplazarlo."
                    )
                # Ya estaba y es idéntico: no hace falta copiarlo.
            else:
                # copy2 copia el fichero conservando su fecha de modificación.
                shutil.copy2(fichero, copia)
            huellas[fichero.name] = huella

        commit = commit_git(raiz_clon)

    # Todos los ficheros de los splits del proyecto deben estar.
    for split, nombre in cfg["project"]["splits"].items():
        if nombre not in huellas:
            raise FileNotFoundError(f"Falta el fichero {nombre} del split {split}")

    manifiesto = {
        "repositorio": fuente["repositorio"],
        "carpeta": fuente["carpeta"],
        "commit": commit,
        "fecha_descarga": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "ficheros": huellas,
    }
    ruta_manifiesto = destino / NOMBRE_MANIFIESTO
    if ruta_manifiesto.exists():
        # Ya había un manifiesto. Si describe exactamente los mismos ficheros, se
        # conserva el original (con la fecha de la primera descarga). Si no, algo no
        # cuadra y paramos en lugar de sobrescribirlo.
        with open(ruta_manifiesto, encoding="utf-8") as f:
            anterior = json.load(f)
        if anterior.get("ficheros") != huellas:
            raise FileExistsError(
                f"{ruta_manifiesto} describe otros ficheros. Revisa data/raw antes de continuar."
            )
        return anterior
    with open(ruta_manifiesto, "w", encoding="utf-8") as f:
        # indent=2 escribe el JSON con sangría, legible para personas.
        json.dump(manifiesto, f, indent=2, ensure_ascii=False)
    return manifiesto


# ---------------------------------------------------------------------------
# 4. Comprobar la partición en bloques (aceptación de F0: >= 99 %)
# ---------------------------------------------------------------------------
def comprobar_particion(cfg: dict, splits: list[str] | None = None) -> dict:
    """Parte las notas de referencia con nuestra tabla y las compara con los ficheros oficiales.

    Dos bloques "coinciden" si su texto es igual tras normalizar los espacios.
    Devuelve:
        {"por_split": {"train": {"total": 268, "coinciden": 268, "proporcion": 1.0}, ...},
         "total": ..., "coinciden": ..., "proporcion": ...,
         "discrepancias": [{"split": ..., "file": ..., "bloque": ..., "conocida": bool}, ...],
         "aceptado": True/False}
    """
    if splits is None:
        # list(diccionario) devuelve la lista de sus claves: ["train", "valid", ...].
        splits = list(cfg["project"]["splits"])
    conocidas = set(cfg["project"]["comprobacion_bloques"]["excepciones_conocidas"])

    por_split = {}
    discrepancias = []
    for split in splits:
        oficiales = cargar_bloques_oficiales(cfg, split)
        total = 0
        coinciden = 0
        for consulta in cargar_split(cfg, split):
            nuestros = partir_en_bloques(consulta.tgt, cfg["sections"])
            for bloque in cfg["sections"]["bloques"]:
                total += 1
                oficial = oficiales[bloque].get(consulta.file, "")
                if normalizar_espacios(nuestros[bloque]) == normalizar_espacios(oficial):
                    coinciden += 1
                else:
                    discrepancias.append({
                        "split": split,
                        "file": consulta.file,
                        "bloque": bloque,
                        "conocida": consulta.file in conocidas,
                    })
        por_split[split] = {
            "total": total,
            "coinciden": coinciden,
            "proporcion": coinciden / total if total else 0.0,
        }

    # sum(...) suma los valores de todos los splits.
    total = sum(r["total"] for r in por_split.values())
    coinciden = sum(r["coinciden"] for r in por_split.values())
    proporcion = coinciden / total if total else 0.0
    return {
        "por_split": por_split,
        "total": total,
        "coinciden": coinciden,
        "proporcion": proporcion,
        "discrepancias": discrepancias,
        "aceptado": proporcion >= cfg["project"]["comprobacion_bloques"]["tolerancia_minima"],
    }
