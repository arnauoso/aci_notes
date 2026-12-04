"""Nombres de las ejecuciones (`run_id`) y de sus carpetas (secciones 9.1 y 9.3).

Formato:
    run_id = <split>__<system>__<model>__<variant>__<stamp>
    p. ej.   valid__fewshot__mi-modelo-4b__k3-nothink-4bit__20261126T1015Z
    (aquí no se escribe un modelo real a propósito: ningún módulo nombra modelos concretos)

Reglas:
- Cada campo va en minúsculas; todo lo que no sea a-z, 0-9 o "." se cambia por "-".
  Por eso un campo nunca puede contener "_" y el separador "__" no es ambiguo.
- `stamp` es la fecha y hora en UTC con el formato AAAAMMDDTHHMMZ.
- Una carpeta de resultados nunca se sobrescribe.
"""

from __future__ import annotations

# `re` (de serie) trabaja con expresiones regulares: patrones para buscar o
# reemplazar texto.
import re
# `datetime` (de serie) maneja fechas y horas; `timezone.utc` es la zona UTC.
from datetime import datetime, timezone
from pathlib import Path

SEPARADOR = "__"
CAMPOS = ["split", "system", "model", "variant", "stamp"]
# Patrón del stamp: 8 cifras, "T", 4 cifras, "Z".
PATRON_STAMP = re.compile(r"^\d{8}T\d{4}Z$")


def normalizar_campo(texto: str) -> str:
    """Convierte un texto en un campo válido de run_id.

    Ejemplo:  "Mi-Modelo3.5-4B" -> "mi-modelo3.5-4b"
              "k3 nothink_4bit" -> "k3-nothink-4bit"
    """
    # str(texto) por si llega un número; .lower() pasa a minúsculas (de serie).
    texto = str(texto).lower()
    # re.sub(patrón, reemplazo, texto) cambia cada carácter que encaje con el
    # patrón. [^a-z0-9.] significa "cualquier carácter que NO sea a-z, 0-9 o punto".
    texto = re.sub(r"[^a-z0-9.]", "-", texto)
    if not texto:
        raise ValueError("Un campo del run_id no puede estar vacío")
    return texto


def crear_stamp(momento: datetime | None = None) -> str:
    """Fecha y hora en UTC con formato AAAAMMDDTHHMMZ (p. ej. "20261126T1015Z").

    Sin argumentos usa el momento actual.
    """
    if momento is None:
        momento = datetime.now(timezone.utc)
    # .astimezone(timezone.utc) pasa la hora a UTC si venía en otra zona.
    # .strftime(formato) escribe la fecha con ese formato:
    #   %Y año, %m mes, %d día, %H hora, %M minuto.
    return momento.astimezone(timezone.utc).strftime("%Y%m%dT%H%MZ")


def crear_run_id(split: str, system: str, model: str, variant: str, stamp: str | None = None) -> str:
    """Construye el run_id a partir de sus cinco campos."""
    stamp = stamp or crear_stamp()
    if not PATRON_STAMP.match(stamp):
        raise ValueError(f"Stamp no válido: {stamp!r}. Formato esperado: AAAAMMDDTHHMMZ")
    campos = [normalizar_campo(split), normalizar_campo(system),
              normalizar_campo(model), normalizar_campo(variant), stamp]
    # "__".join(lista) une los textos de la lista poniendo "__" entre ellos.
    return SEPARADOR.join(campos)


def separar_run_id(run_id: str) -> dict:
    """Hace lo contrario que `crear_run_id`: devuelve un diccionario con los cinco campos.

    Ejemplo: separar_run_id("valid__fewshot__mi-modelo-4b__k3-nothink-4bit__20261126T1015Z")
        -> {"split": "valid", "system": "fewshot", "model": "mi-modelo-4b",
            "variant": "k3-nothink-4bit", "stamp": "20261126T1015Z"}
    """
    partes = run_id.split(SEPARADOR)
    if len(partes) != len(CAMPOS):
        raise ValueError(f"run_id no válido (se esperan 5 campos separados por '__'): {run_id}")
    # zip(a, b) empareja elementos de dos listas: (CAMPOS[0], partes[0]), ...
    # dict(...) convierte esas parejas en un diccionario.
    return dict(zip(CAMPOS, partes))


def crear_carpeta_ejecucion(base: Path, run_id: str, reanudar: bool = False) -> Path:
    """Crea `base/run_id` y la devuelve. Nunca sobrescribe resultados.

    - Si la carpeta no existe: se crea.
    - Si existe y reanudar=False: error (para no pisar resultados).
    - Si existe y reanudar=True: se devuelve tal cual, para continuar (--resume).
    """
    carpeta = Path(base) / run_id
    if carpeta.exists() and not reanudar:
        raise FileExistsError(
            f"La carpeta {carpeta} ya existe. Usa --resume para continuarla; nunca se sobrescribe."
        )
    # parents=True crea también las carpetas intermedias; exist_ok=True no falla si ya existe.
    carpeta.mkdir(parents=True, exist_ok=True)
    return carpeta
