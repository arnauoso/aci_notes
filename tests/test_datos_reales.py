"""Comprobación con los datos reales de ACI-Bench (criterio de aceptación de F0).

Solo se ejecuta si ya se han descargado con `python scripts/import_data.py`;
si no, pytest la marca como "skipped" (saltada) en lugar de fallar.
"""

import pytest

from acinotes.data import cargar_split, comprobar_particion, fichero_de_split


@pytest.fixture
def cfg_con_datos(cfg):
    if not fichero_de_split(cfg, "train").is_file():
        pytest.skip("Datos reales no descargados (ejecuta scripts/import_data.py)")
    return cfg


def test_tamano_de_los_splits(cfg_con_datos):
    # Tabla de la sección 2: consultas y reparto aci / virtassist / virtscribe.
    esperado = {"train": (67, 35, 20, 12), "valid": (20, 11, 5, 4), "test1": (40, 22, 10, 8)}
    for split, (total, aci, virtassist, virtscribe) in esperado.items():
        consultas = cargar_split(cfg_con_datos, split)
        subconjuntos = [c.subset for c in consultas]
        assert len(consultas) == total
        assert subconjuntos.count("aci") == aci
        assert subconjuntos.count("virtassist") == virtassist
        assert subconjuntos.count("virtscribe") == virtscribe


def test_particion_99_por_ciento(cfg_con_datos):
    resultado = comprobar_particion(cfg_con_datos)
    assert resultado["aceptado"], f"Solo coincide el {resultado['proporcion']:.2%} de los bloques"
