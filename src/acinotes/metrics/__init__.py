"""Métricas: un módulo por métrica, todos con la misma interfaz (secciones 7 y 9.1).

Qué métricas existen lo dice configs/metrics.yaml (campo `modulo` de cada una).
Añadir una métrica = escribir su módulo (con una clase que herede de Metrica y una
función `crear`) y añadir una entrada en metrics.yaml. Este fichero no cambia.
"""

from __future__ import annotations

import importlib

from acinotes.metrics.base import Metrica


def crear_metrica(nombre: str, cfg: dict) -> Metrica:
    """Crea la métrica `nombre` según configs/metrics.yaml."""
    metricas = cfg["metrics"]["metricas"]
    if nombre not in metricas:
        raise KeyError(f"Métrica '{nombre}' no definida en metrics.yaml. Disponibles: {', '.join(metricas)}")
    cfg_metrica = metricas[nombre]
    try:
        modulo = importlib.import_module(cfg_metrica["modulo"])
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError(
            f"No se pudo cargar la métrica '{nombre}' ({error}). ¿Está instalado el grupo [eval]?"
        ) from error
    return modulo.crear(nombre, cfg_metrica, cfg)


def metricas_activas(cfg: dict) -> list[str]:
    """Nombres de las métricas con `activa: true` en metrics.yaml."""
    return [nombre for nombre, m in cfg["metrics"]["metricas"].items() if m.get("activa", True)]


__all__ = ["Metrica", "crear_metrica", "metricas_activas"]
