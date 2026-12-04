"""Procedencia: datos para saber exactamente de dónde sale cada resultado (sección 9.3).

Aquí hay funciones pequeñas que se usan al descargar datos (huella SHA-256) y,
desde la fase F1, al escribir `meta.json` en cada ejecución (commit de git,
versiones de librerías, hardware).
"""

from __future__ import annotations

# `hashlib` (de serie) calcula "huellas" (hashes) de ficheros. Un SHA-256 es una
# cadena de 64 caracteres que cambia por completo si cambia un solo byte del fichero:
# sirve para comprobar que dos ficheros son idénticos.
import hashlib
# `importlib.metadata` (de serie) consulta la versión de las librerías instaladas.
import importlib.metadata
# `platform` (de serie) da información del sistema (Python, sistema operativo).
import platform
# `subprocess` (de serie) ejecuta otros programas, como `git`, desde Python.
import subprocess
from pathlib import Path


def sha256_de_fichero(ruta: Path) -> str:
    """Huella SHA-256 de un fichero, leyéndolo por trozos para no llenar la memoria."""
    huella = hashlib.sha256()
    # "rb" = leer en modo binario (bytes), que es lo que necesita hashlib.
    with open(ruta, "rb") as f:
        # iter(función, b"") llama a la función una y otra vez hasta que devuelve b""
        # (fin del fichero). Cada vuelta lee 1 MB (1024 * 1024 bytes).
        for trozo in iter(lambda: f.read(1024 * 1024), b""):
            huella.update(trozo)
    # .hexdigest() devuelve la huella como texto hexadecimal (0-9, a-f).
    return huella.hexdigest()


def commit_git(carpeta: Path) -> str | None:
    """Commit de git actual de `carpeta`, o None si no es un repositorio git."""
    try:
        # subprocess.run ejecuta el comando; capture_output=True guarda lo que imprime;
        # text=True lo devuelve como texto; check=True lanza error si git falla.
        resultado = subprocess.run(
            ["git", "-C", str(carpeta), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True,
        )
        return resultado.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        # CalledProcessError: no es un repositorio. FileNotFoundError: git no está instalado.
        return None


def versiones_librerias(nombres: list[str]) -> dict:
    """Versión instalada de cada librería; None si no está instalada."""
    versiones = {}
    for nombre in nombres:
        try:
            versiones[nombre] = importlib.metadata.version(nombre)
        except importlib.metadata.PackageNotFoundError:
            versiones[nombre] = None
    return versiones


def info_hardware() -> dict:
    """Python, sistema y GPU (si torch está instalado y hay GPU)."""
    info = {
        "python": platform.python_version(),
        "sistema": platform.platform(),
        "gpu": None,
    }
    try:
        # Importamos torch aquí dentro y no arriba: así este módulo funciona
        # también en ordenadores sin torch (por ejemplo, para las pruebas).
        import torch

        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return info
