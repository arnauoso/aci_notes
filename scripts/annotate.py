"""Anotación humana (fase F8): preparar las hojas y calcular T6.

Uso (desde la carpeta aci_notes/; no necesita GPU):
    python scripts/annotate.py preparar --split test1
    python scripts/annotate.py preparar --split valid --experimentos E1 E3 E6   # prueba
    python scripts/annotate.py calcular --split test1

`preparar` crea annotations/<split>__<fecha>/ con textos.html, hoja_A.xlsx, hoja_B.xlsx y
las claves. `calcular` lee las dos hojas rellenadas de la carpeta más reciente del split
y escribe T6.csv (y la copia en la carpeta de tablas más reciente del split).
"""

from __future__ import annotations

import argparse
import sys

from acinotes.annotation import calcular_t6, preparar_anotacion
from acinotes.config import cargar_config


def leer_argumentos(argumentos: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Anotación humana (F8).")
    parser.add_argument("accion", choices=["preparar", "calcular"])
    parser.add_argument("--split", default="test1")
    parser.add_argument("--experimentos", nargs="*", default=None,
                        help="solo para preparar: experimentos de la muestra (por defecto, annotation.yaml)")
    return parser.parse_args(argumentos)


def main(argumentos: list[str] | None = None) -> int:
    opciones = leer_argumentos(argumentos)
    cfg = cargar_config()
    if opciones.accion == "preparar":
        preparar_anotacion(cfg, opciones.split, opciones.experimentos)
    else:
        calcular_t6(cfg, opciones.split)
    return 0


if __name__ == "__main__":
    sys.exit(main())
