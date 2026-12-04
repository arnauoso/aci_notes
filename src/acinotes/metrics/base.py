"""Interfaz común de todas las métricas (secciones 7 y 9.1).

Cada métrica es una clase que hereda de `Metrica` y define:
    submetricas   lista de los valores que produce (p. ej. ["precision", "recall", "f1"])
    puntuar(predicciones, referencias) -> una lista con un diccionario por pareja:
        [{"f1": 0.71, "precision": 0.69, ...}, ...]
    Puede añadir datos extra que no son puntuaciones (p. ej. "truncado": True).

El resto (partir en bloques, resumir, guardar ficheros) lo hace evaluate.py igual para
todas: por eso añadir una métrica es solo escribir esta clase.
"""

from __future__ import annotations


class Metrica:

    submetricas: list[str] = []
    # Las métricas con juez necesitan también el diálogo: evaluate.py se lo pasa en
    # puntuar(..., dialogos=[...]) solo si esto es True.
    necesita_dialogo: bool = False
    # Información extra por pareja (p. ej. las entidades extraídas). Si la métrica la rellena
    # en puntuar(), evaluate.py la guarda en <id>__detail.jsonl, en el mismo orden.
    detalles: list[dict] | None = None

    def __init__(self, nombre: str, cfg_metrica: dict, cfg: dict):
        self.nombre = nombre
        self.version = cfg_metrica["version"]
        self.opciones = cfg_metrica.get("opciones") or {}
        self.por_bloque = cfg_metrica.get("por_bloque", True)
        self.cfg = cfg
        self._comprobar_version_transformers()

    def _comprobar_version_transformers(self) -> None:
        """Se detiene si la métrica pide una versión de transformers menor que la instalada.

        La opción `requiere_transformers_menor_que` de metrics.yaml (p. ej. 5) indica que
        con versiones iguales o mayores la métrica da resultados incorrectos.
        """
        limite = self.opciones.get("requiere_transformers_menor_que")
        if limite is None:
            return
        instalada = version_principal("transformers")
        if instalada is not None and instalada >= limite:
            raise RuntimeError(
                f"La métrica '{self.nombre}' necesita transformers < {limite} y está instalada la "
                f"versión {instalada}. Instala la correcta en una sesión NUEVA de Colab: "
                f'!pip install "transformers<{limite}"  (ver configs/metrics.yaml).'
            )

    @property
    def id(self) -> str:
        """Nombre con versión, usado en los ficheros: "rouge-v1".

        @property permite usarlo como un atributo (metrica.id), sin paréntesis.
        """
        return f"{self.nombre}-{self.version}"

    def puntuar(self, predicciones: list[str], referencias: list[str]) -> list[dict]:
        raise NotImplementedError

    def descripcion(self) -> dict:
        """Lo que se guarda en el JSON de resultados para saber cómo se calculó."""
        return {"nombre": self.nombre, "version": self.version, "opciones": self.opciones,
                "submetricas": self.submetricas}

    def coste(self) -> dict:
        """Coste en dinero de la última llamada a puntuar(). Por defecto, sin coste (None)."""
        return {"importe": None}

    def liberar(self) -> None:
        """Libera memoria (GPU) al terminar. Por defecto no hace nada."""


def version_principal(libreria: str) -> int | None:
    """Número principal de la versión instalada: "5.25.0" -> 5. None si no está instalada."""
    import importlib.metadata

    try:
        return int(importlib.metadata.version(libreria).split(".")[0])
    except importlib.metadata.PackageNotFoundError:
        return None


def dispositivo() -> str:
    """"cuda" si hay GPU disponible, si no "cpu". Para métricas que usan modelos."""
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"
