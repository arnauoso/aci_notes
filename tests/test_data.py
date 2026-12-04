"""Pruebas de acinotes.data con un repositorio falso (sin internet)."""

import json

import pytest

from acinotes.config import ruta
from acinotes.data import (
    cargar_bloques_oficiales,
    cargar_split,
    comprobar_particion,
    importar_datos,
    subconjunto_de,
)
from acinotes.provenance import sha256_de_fichero


def test_subconjunto():
    assert subconjunto_de("D2N071-virtassist") == "virtassist"
    assert subconjunto_de("D2N001-aci") == "aci"


def test_importar_y_cargar(cfg_temporal, repo_falso):
    manifiesto = importar_datos(cfg_temporal, desde_carpeta=repo_falso)
    carpeta = ruta(cfg_temporal, "datos_raw")

    # Las huellas del manifiesto coinciden con los ficheros copiados.
    for nombre, huella in manifiesto["ficheros"].items():
        assert sha256_de_fichero(carpeta / nombre) == huella
    assert (carpeta / "MANIFEST.json").is_file()

    consultas = cargar_split(cfg_temporal, "valid")
    assert len(consultas) == 9
    assert [c.subset for c in consultas].count("virtscribe") == 3
    assert consultas[0].split == "valid"


def test_reimportar_igual_no_falla(cfg_temporal, repo_falso):
    primero = importar_datos(cfg_temporal, desde_carpeta=repo_falso)
    segundo = importar_datos(cfg_temporal, desde_carpeta=repo_falso)
    # Se conserva el manifiesto original (misma fecha de descarga).
    assert segundo == primero


def test_nunca_sobrescribe(cfg_temporal, repo_falso):
    importar_datos(cfg_temporal, desde_carpeta=repo_falso)
    # Alguien cambia un fichero ya descargado...
    copia = ruta(cfg_temporal, "datos_raw") / cfg_temporal["project"]["splits"]["train"]
    copia.write_text(json.dumps({"data": []}), encoding="utf-8")
    # ...y al volver a importar se detiene en lugar de pisarlo.
    with pytest.raises(FileExistsError):
        importar_datos(cfg_temporal, desde_carpeta=repo_falso)


def test_bloques_oficiales_quitan_sufijo_y_marca_vacia(cfg_temporal, repo_falso):
    importar_datos(cfg_temporal, desde_carpeta=repo_falso)
    oficiales = cargar_bloques_oficiales(cfg_temporal, "valid")
    assert "D2Nvalid1-aci" in oficiales["subjective"]
    assert oficiales["objective_results"]["D2Nvalid1-aci"] == ""


def test_comprobar_particion_repo_falso(cfg_temporal, repo_falso):
    importar_datos(cfg_temporal, desde_carpeta=repo_falso)
    resultado = comprobar_particion(cfg_temporal)
    assert resultado["proporcion"] == 1.0
    assert resultado["aceptado"]
