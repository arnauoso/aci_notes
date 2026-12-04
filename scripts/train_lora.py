"""Entrena el adaptador LoRA del modelo pequeño (fase F5).

Uso (desde la carpeta aci_notes/, con GPU):
    python scripts/train_lora.py --inspeccionar          # solo ver los módulos (sin GPU ni pesos)
    python scripts/train_lora.py --limite 3              # prueba rápida con 3 + 3 consultas
    python scripts/train_lora.py                         # entrenamiento completo
    python scripts/train_lora.py --resume RUN_ID         # continuar uno cortado

La configuración está en configs/lora.yaml; la lógica, en acinotes.train_lora.
"""

from __future__ import annotations

import argparse
import sys

from acinotes.config import cargar_config


def leer_argumentos(argumentos: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ajuste fino LoRA del modelo pequeño.")
    parser.add_argument("--inspeccionar", action="store_true",
                        help="Solo mostrar qué módulos recibirían LoRA (no entrena).")
    parser.add_argument("--limite", type=int, default=None,
                        help="Usar solo N consultas de train y N de valid (prueba rápida).")
    parser.add_argument("--resume", default=None, metavar="RUN_ID",
                        help="Continuar un entrenamiento cortado desde su último checkpoint.")
    return parser.parse_args(argumentos)


def main(argumentos: list[str] | None = None) -> int:
    opciones = leer_argumentos(argumentos)
    cfg = cargar_config()
    # Se importa aquí para que --help funcione aunque falten torch o peft.
    from acinotes.train_lora import entrenar_lora, inspeccionar_modulos

    if opciones.inspeccionar:
        inspeccionar_modulos(cfg)
        return 0
    carpeta = entrenar_lora(cfg, reanudar=opciones.resume, limite=opciones.limite)
    print(f"Adaptador: {carpeta}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
