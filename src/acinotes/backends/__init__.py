"""Backends: el código que habla con cada tipo de modelo (sección 9.2).

`crear_backend` elige el backend según el campo `backend` de models.yaml.
El módulo de cada backend se importa solo cuando hace falta: así el backend
`dummy` funciona en un ordenador sin torch ni transformers.
"""

from __future__ import annotations

# `importlib` (de serie) permite importar un módulo a partir de su nombre en texto.
import importlib

from acinotes.backends.base import Backend, Respuesta

# Nombre del backend en models.yaml -> módulo de Python que lo implementa.
MODULOS = {
    "dummy": "acinotes.backends.dummy",
    "hf_local": "acinotes.backends.hf_local",
    "vertex": "acinotes.backends.vertex",
}


def crear_backend(alias: str, cfg_modelo: dict, cfg: dict, **opciones) -> Backend:
    """Crea el backend de un modelo.

    `**opciones` recoge parámetros extra con nombre (por ejemplo adaptador="adapters/...")
    y se los pasa tal cual al backend.
    """
    nombre = cfg_modelo["backend"]
    if nombre not in MODULOS:
        raise ValueError(f"Backend desconocido: {nombre}. Disponibles: {', '.join(MODULOS)}")
    try:
        modulo = importlib.import_module(MODULOS[nombre])
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError(
            f"No se pudo cargar el backend '{nombre}' ({error}). "
            "¿Están instaladas sus librerías? hf_local necesita el grupo [ml]; vertex, el grupo [cloud]."
        ) from error
    # Cada módulo de backend tiene una función `crear(...)` que devuelve el objeto.
    return modulo.crear(alias, cfg_modelo, cfg, **opciones)


__all__ = ["Backend", "Respuesta", "crear_backend"]
