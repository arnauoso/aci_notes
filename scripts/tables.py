"""Genera las tablas T1–T5 de un split (fase F6).

Uso (desde la carpeta aci_notes/; no necesita GPU):
    python scripts/tables.py --split valid
    python scripts/tables.py --split test1

Qué entra: por cada experimento, su ejecución más reciente completa del split, y las
métricas de configs/stats.yaml que estén calculadas. Salida: reports/tablas/<split>__<fecha>/.
"""

from __future__ import annotations

import argparse
import sys

from acinotes.config import cargar_config
from acinotes.tables import generar_tablas


def leer_argumentos(argumentos: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tablas T1–T5 (estadística y agregación).")
    parser.add_argument("--split", default="valid", help="valid, test1...")
    return parser.parse_args(argumentos)


def main(argumentos: list[str] | None = None) -> int:
    opciones = leer_argumentos(argumentos)
    generar_tablas(cargar_config(), opciones.split)
    return 0


if __name__ == "__main__":
    sys.exit(main())
