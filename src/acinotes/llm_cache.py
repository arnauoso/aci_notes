"""Caché de llamadas a modelos de pago (secciones 7.4 y 11).

Idea: antes de llamar al juez, se calcula una "huella" (hash) de la petición exacta
(modelo, mensajes, parámetros). Si ya existe un fichero con esa huella, se devuelve su
respuesta guardada sin llamar a la API: es gratis e instantáneo, y el resultado es idéntico.

    petición ──► huella SHA-256 ──► cache/llm/ab/abcd1234….json  ¿existe?
                                        sí → respuesta guardada
                                        no → llamar a la API y guardar la respuesta

Ventajas:
- Reanudar una evaluación cortada no repite llamadas (ni gasta).
- Las métricas ponderadas (7.5) reutilizan las llamadas de las de entidades.
- Reproducibilidad: aunque el modelo cambie o lo retiren, las respuestas quedan guardadas.

Los ficheros se reparten en subcarpetas por las 2 primeras letras de la huella, para no
tener miles de ficheros en una sola carpeta (Drive va lento con eso).
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path


def huella_peticion(peticion: dict) -> str:
    """Huella SHA-256 de una petición. Las mismas claves y valores dan siempre la misma huella."""
    # sort_keys=True: el orden de las claves no cambia la huella.
    texto = json.dumps(peticion, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(texto.encode("utf-8")).hexdigest()


class CacheLLM:
    """Caché en disco: un fichero JSON por petición."""

    def __init__(self, carpeta: Path):
        self.carpeta = Path(carpeta)

    def _ruta(self, huella: str) -> Path:
        return self.carpeta / huella[:2] / f"{huella}.json"

    def leer(self, peticion: dict) -> dict | None:
        """Respuesta guardada para esta petición, o None si no está."""
        ruta = self._ruta(huella_peticion(peticion))
        if not ruta.exists():
            return None
        with open(ruta, encoding="utf-8") as f:
            return json.load(f)["respuesta"]

    def guardar(self, peticion: dict, respuesta: dict) -> None:
        """Guarda la respuesta. Escribe primero un fichero temporal y luego lo renombra:
        así, si el programa se corta a mitad, nunca queda un fichero de caché a medias."""
        ruta = self._ruta(huella_peticion(peticion))
        ruta.parent.mkdir(parents=True, exist_ok=True)
        contenido = {
            "fecha": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "peticion": peticion,
            "respuesta": respuesta,
        }
        # mkstemp (de tempfile) crea un fichero temporal en la misma carpeta y devuelve su ruta.
        descriptor, temporal = tempfile.mkstemp(dir=ruta.parent, suffix=".tmp")
        with os.fdopen(descriptor, "w", encoding="utf-8") as f:
            json.dump(contenido, f, ensure_ascii=False, default=str)
        # os.replace (de serie) renombra de golpe: el fichero aparece completo o no aparece.
        os.replace(temporal, ruta)
