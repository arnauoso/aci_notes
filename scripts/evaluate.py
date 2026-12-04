"""Calcula las métricas automáticas de una o varias ejecuciones.

Uso (desde la carpeta aci_notes/):
    python scripts/evaluate.py --run RUN_ID                    # todas las métricas activas
    python scripts/evaluate.py --run RUN_ID --metricas rouge,length
    python scripts/evaluate.py --todas                         # todas las carpetas de predictions/
    python scripts/evaluate.py --comprobar-publicadas          # aceptación de F3

Toda la lógica está en acinotes.evaluate y acinotes.published.
"""

from __future__ import annotations

import argparse
import sys

from acinotes.config import cargar_config, ruta
from acinotes.evaluate import evaluar_ejecucion
from acinotes.published import comprobar_publicadas, importar_publicadas


def leer_argumentos(argumentos: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calcula métricas automáticas.")
    grupo = parser.add_mutually_exclusive_group(required=True)
    # action="append": se puede repetir --run varias veces y se juntan en una lista.
    grupo.add_argument("--run", action="append", help="run_id (carpeta de predictions/). Repetible.")
    grupo.add_argument("--todas", action="store_true", help="Evaluar todas las carpetas de predictions/.")
    grupo.add_argument("--comprobar-publicadas", action="store_true",
                       help="Comprobar las métricas con los resultados publicados de ACI-Bench.")
    parser.add_argument("--metricas", default=None,
                        help="Lista separada por comas (por defecto, las activas de metrics.yaml).")
    return parser.parse_args(argumentos)


def main(argumentos: list[str] | None = None) -> int:
    opciones = leer_argumentos(argumentos)
    cfg = cargar_config()
    nombres = opciones.metricas.split(",") if opciones.metricas else None

    if opciones.comprobar_publicadas:
        importar_publicadas(cfg)
        resultado = comprobar_publicadas(cfg, nombres)
        print(f"\n{'sistema':<9} {'columna':<10} {'métrica':<14} {'nuestro':>8} {'publicado':>10} {'dif.':>7}  ¿ok?")
        for f in resultado["filas"]:
            ok = {True: "sí", False: "NO", None: "(solo informa)"}[f["dentro_tolerancia"]]
            nuestro = "-" if f["nuestro"] is None else f"{f['nuestro']:.2f}"
            dif = "-" if f["diferencia"] is None else f"{f['diferencia']:+.2f}"
            print(f"{f['sistema']:<9} {f['columna']:<10} {f['metrica']:<14} {nuestro:>8} "
                  f"{f['publicado']:>10.2f} {dif:>7}  {ok}")
        print("\nACEPTADO" if resultado["aceptado"] else "\nNO ACEPTADO")
        return 0 if resultado["aceptado"] else 1

    if opciones.todas:
        run_ids = sorted(c.name for c in ruta(cfg, "predicciones").iterdir() if c.is_dir())
    else:
        run_ids = opciones.run
    for run_id in run_ids:
        evaluar_ejecucion(cfg, run_id, nombres)
    return 0


if __name__ == "__main__":
    sys.exit(main())
