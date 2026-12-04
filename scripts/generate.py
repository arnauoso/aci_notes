"""Genera las notas de un experimento.

Uso (desde la carpeta aci_notes/):
    python scripts/generate.py --experimento E3 --split valid
    python scripts/generate.py --experimento E3 --split valid --limite 3     # 3 notas, una por subconjunto
    python scripts/generate.py --experimento E3 --split valid --resume RUN_ID
    python scripts/generate.py --experimento E1 --split valid --limite 3 --backend dummy   # sin GPU

Toda la lógica está en acinotes.generate; este script solo lee las opciones y la llama.
"""

from __future__ import annotations

import argparse
import sys

from acinotes.config import cargar_config
from acinotes.generate import ejecutar_experimento


def leer_argumentos(argumentos: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Genera notas clínicas para un experimento.")
    parser.add_argument("--experimento", required=True, help="Id del experimento: E1 ... E9")
    parser.add_argument("--split", required=True, help="valid, test1...")
    parser.add_argument("--limite", type=int, default=None,
                        help="Generar solo N notas, repartidas por subconjunto.")
    parser.add_argument("--resume", default=None, metavar="RUN_ID",
                        help="Continuar una ejecución anterior (salta las notas ya hechas).")
    parser.add_argument("--adaptador", default=None, help="Carpeta del adaptador LoRA (E6).")
    parser.add_argument("--backend", default=None,
                        help="Forzar otro backend, p. ej. 'dummy' para probar sin GPU.")
    return parser.parse_args(argumentos)


def main(argumentos: list[str] | None = None) -> int:
    opciones = leer_argumentos(argumentos)
    cfg = cargar_config()
    carpeta = ejecutar_experimento(
        cfg, opciones.experimento, opciones.split,
        limite=opciones.limite, reanudar=opciones.resume,
        adaptador=opciones.adaptador, forzar_backend=opciones.backend,
    )
    print(f"Predicciones en: {carpeta}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
