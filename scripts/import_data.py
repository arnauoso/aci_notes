"""Descarga los datos de ACI-Bench a data/raw y comprueba la partición en bloques.

Uso (desde la carpeta aci_notes/):
    python scripts/import_data.py                         # clona el repositorio de GitHub
    python scripts/import_data.py --desde-carpeta RUTA    # usa un clon que ya tengas
    python scripts/import_data.py --sin-comprobar         # solo descarga

Devuelve el código de salida 0 si todo va bien y 1 si la comprobación de bloques
no llega al mínimo de project.yaml (99 %).

Este script solo "llama": toda la lógica está en el paquete (acinotes.data),
como pide la sección 11 (los scripts y notebooks no llevan lógica propia).
"""

from __future__ import annotations

# `argparse` (de serie) lee las opciones escritas en la línea de comandos (--desde-carpeta...).
import argparse
# `sys` (de serie): sys.exit(código) termina el programa con ese código de salida.
import sys
from pathlib import Path

from acinotes.config import cargar_config
from acinotes.data import comprobar_particion, importar_datos


def leer_argumentos(argumentos: list[str] | None = None) -> argparse.Namespace:
    """Define y lee las opciones del script."""
    parser = argparse.ArgumentParser(description="Descarga ACI-Bench y comprueba los bloques.")
    parser.add_argument(
        "--desde-carpeta", type=Path, default=None,
        help="Raíz de un clon local de wyim/aci-bench (en lugar de clonarlo de GitHub).",
    )
    parser.add_argument(
        "--sin-comprobar", action="store_true",
        help="No comprobar la partición en bloques tras la descarga.",
    )
    # parse_args(None) lee los argumentos reales de la línea de comandos;
    # en las pruebas se le puede pasar una lista para simularlos.
    return parser.parse_args(argumentos)


def main(argumentos: list[str] | None = None) -> int:
    opciones = leer_argumentos(argumentos)
    cfg = cargar_config()

    # 1. Descargar (o copiar) los ficheros y guardar sus huellas.
    manifiesto = importar_datos(cfg, desde_carpeta=opciones.desde_carpeta)
    print(f"Datos en: {cfg['raiz'] / cfg['project']['rutas']['datos_raw']}")
    print(f"Commit de ACI-Bench: {manifiesto['commit']}")
    print(f"Ficheros: {len(manifiesto['ficheros'])} (huellas SHA-256 en MANIFEST.json)")

    if opciones.sin_comprobar:
        return 0

    # 2. Comprobar la partición en bloques frente a los ficheros oficiales.
    resultado = comprobar_particion(cfg)
    print("\nComprobación de bloques (sección 9.4):")
    # Las f-strings con {valor:<8} alinean el texto a la izquierda en 8 caracteres;
    # {valor:.2%} escribe un número como porcentaje con 2 decimales.
    print(f"  {'split':<8} {'coinciden':>10} {'total':>6} {'%':>8}")
    for split, datos in resultado["por_split"].items():
        print(f"  {split:<8} {datos['coinciden']:>10} {datos['total']:>6} {datos['proporcion']:>8.2%}")
    print(f"  {'TOTAL':<8} {resultado['coinciden']:>10} {resultado['total']:>6} {resultado['proporcion']:>8.2%}")

    if resultado["discrepancias"]:
        print("\nBloques que no coinciden:")
        for d in resultado["discrepancias"]:
            nota = " (excepción conocida)" if d["conocida"] else ""
            print(f"  {d['split']:<6} {d['file']:<20} {d['bloque']}{nota}")

    minimo = cfg["project"]["comprobacion_bloques"]["tolerancia_minima"]
    if resultado["aceptado"]:
        print(f"\nOK: {resultado['proporcion']:.2%} >= {minimo:.0%}")
        return 0
    print(f"\nFALLO: {resultado['proporcion']:.2%} < {minimo:.0%}")
    return 1


# Este bloque solo se ejecuta si se lanza el fichero directamente
# (python scripts/import_data.py), no si otro módulo lo importa.
if __name__ == "__main__":
    sys.exit(main())
