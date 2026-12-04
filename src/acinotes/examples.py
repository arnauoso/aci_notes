"""Selección de los ejemplos de one-shot y few-shot (sección 5).

Regla de la guía:
- Para cada subconjunto (aci, virtassist, virtscribe) se eligen 3 consultas de `train`
  al azar, con semilla fija (42), y en un orden fijo.
- Cada consulta usa los k primeros de SU subconjunto: k=1 usa el primero, k=3 los tres.
  Por eso el ejemplo de one-shot es siempre el primero de few-shot.

Ejemplo (los identificadores son inventados):
    seleccion = {"aci": [D2N040-aci, D2N012-aci, D2N051-aci], "virtassist": [...], ...}
    consulta D2N080-aci con k=1  -> [D2N040-aci]
    consulta D2N080-aci con k=3  -> [D2N040-aci, D2N012-aci, D2N051-aci]
"""

from __future__ import annotations

# `random` (de serie) genera números al azar. random.Random(semilla) crea un
# generador propio: con la misma semilla, siempre da la misma secuencia.
import random


def seleccionar_ejemplos(train: list, subconjuntos: list[str], semilla: int, k_max: int = 3) -> dict:
    """Elige `k_max` consultas de train por subconjunto. Devuelve {subconjunto: [Consulta, ...]}."""
    seleccion = {}
    for subconjunto in subconjuntos:
        # Candidatas del subconjunto, ordenadas por identificador para que el punto de
        # partida sea siempre el mismo, venga como venga el orden del fichero.
        candidatas = sorted(
            [c for c in train if c.subset == subconjunto],
            key=lambda consulta: consulta.file,
        )
        if len(candidatas) < k_max:
            raise ValueError(
                f"El subconjunto '{subconjunto}' solo tiene {len(candidatas)} consultas en train; "
                f"hacen falta {k_max}."
            )
        # Un generador por subconjunto, con semilla "42-aci", "42-virtassist"...:
        # así la elección de un subconjunto no depende del orden en que se procesan.
        generador = random.Random(f"{semilla}-{subconjunto}")
        # .sample(lista, n) elige n elementos distintos al azar; el orden resultante
        # también sale de la semilla, así que es fijo.
        seleccion[subconjunto] = generador.sample(candidatas, k_max)
    return seleccion


def ejemplos_para(consulta, seleccion: dict, k: int) -> list:
    """Los k primeros ejemplos del subconjunto de `consulta`."""
    ejemplos = seleccion[consulta.subset][:k]
    # Seguridad: un ejemplo nunca puede ser la propia consulta.
    for ejemplo in ejemplos:
        if ejemplo.file == consulta.file:
            raise ValueError(f"La consulta {consulta.file} aparece entre sus propios ejemplos")
    return ejemplos


def ids_seleccion(seleccion: dict) -> dict:
    """Versión con solo los identificadores, para guardarla en meta.json."""
    return {subconjunto: [c.file for c in consultas] for subconjunto, consultas in seleccion.items()}
