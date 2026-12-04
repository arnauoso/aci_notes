"""Longitud: palabras de la nota generada, de la real y la proporción entre ellas.

No mide calidad, pero ayuda a interpretar las demás métricas: una nota mucho más corta
suele tener recall bajo (omite cosas) y una mucho más larga, precisión baja.
`ratio` = palabras generadas / palabras de referencia (1 = misma longitud).
No necesita ninguna librería externa.
"""

from __future__ import annotations

from acinotes.metrics.base import Metrica


class MetricaLongitud(Metrica):

    submetricas = ["palabras_pred", "palabras_ref", "ratio"]

    def puntuar(self, predicciones: list[str], referencias: list[str]) -> list[dict]:
        resultados = []
        for prediccion, referencia in zip(predicciones, referencias):
            palabras_pred = len(prediccion.split())
            palabras_ref = len(referencia.split())
            resultados.append({
                "palabras_pred": palabras_pred,
                "palabras_ref": palabras_ref,
                # Si la referencia está vacía, la proporción no tiene sentido: None.
                "ratio": palabras_pred / palabras_ref if palabras_ref else None,
            })
        return resultados


def crear(nombre: str, cfg_metrica: dict, cfg: dict) -> MetricaLongitud:
    return MetricaLongitud(nombre, cfg_metrica, cfg)
