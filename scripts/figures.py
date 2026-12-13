"""Genera los gráficos G1–G7 y la matriz resumen de un split (fase F7).

Uso (desde la carpeta aci_notes/; no necesita GPU):
    python scripts/figures.py                 # test1, la evaluación final
    python scripts/figures.py --split valid   # desarrollo

Lee las tablas más recientes del split (reports/tablas/<split>__<fecha>/, del notebook 06)
y guarda las imágenes en su subcarpeta graficos/.
"""

from __future__ import annotations

import argparse
import sys

from acinotes.config import cargar_config
from acinotes.figures import generar_graficos


def leer_argumentos(argumentos: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gráficos G1–G7 y matriz resumen.")
    parser.add_argument("--split", default="test1", help="test1 (por defecto) o valid")
    return parser.parse_args(argumentos)


def main(argumentos: list[str] | None = None) -> int:
    opciones = leer_argumentos(argumentos)
    generar_graficos(cargar_config(), opciones.split)
    return 0


if __name__ == "__main__":
    sys.exit(main())
