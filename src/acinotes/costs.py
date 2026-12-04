"""Coste de las llamadas a modelos de pago (sección 8).

Coste de una llamada = tokens de entrada × precio de entrada + tokens de salida × precio de salida.
Los precios están en configs/prices.yaml, por alias de modelo y "por millón de tokens".

Detalles:
- Los tokens de razonamiento se cobran como salida (así lo indica la página de precios
  de Vertex AI), por eso salida = tokens de nota + tokens de razonamiento.
- Algunos modelos cobran más si el prompt es muy largo (p. ej. más de 200.000 tokens):
  si prices.yaml define `umbral_contexto_largo`, por encima se usan los precios "_largo".
- Si falta algún precio, el coste es None (desconocido): nunca se inventa.
- Los modelos locales (Colab) no tienen coste por token: su coste se calcula aparte
  con las horas de GPU (fase F6, tabla T5).

Ejemplo, con 10.000 tokens de entrada, 600 de nota y 2.000 de razonamiento, a 2 $ y 12 $ por millón:
    10.000 × 2 / 1.000.000 + 2.600 × 12 / 1.000.000 = 0,02 + 0,0312 = 0,0512 $
"""

from __future__ import annotations


def precios_de(cfg: dict, alias: str) -> dict | None:
    """Precios de un modelo en prices.yaml (o None si no está)."""
    return (cfg["prices"].get("api") or {}).get(alias)


def coste_llamada(precios: dict | None, tokens_entrada: int, tokens_salida: int) -> float | None:
    """Coste en la moneda de prices.yaml de una llamada. None si falta algún precio."""
    if not precios:
        return None
    entrada = precios.get("entrada_por_millon")
    salida = precios.get("salida_por_millon")
    umbral = precios.get("umbral_contexto_largo")
    if umbral and tokens_entrada > umbral:
        entrada = precios.get("entrada_por_millon_largo")
        salida = precios.get("salida_por_millon_largo")
    if entrada is None or salida is None:
        return None
    return (tokens_entrada * entrada + tokens_salida * salida) / 1_000_000
