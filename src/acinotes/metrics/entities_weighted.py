"""Métricas de dominio: entidades ponderadas por la gravedad clínica de cada error (sección 7.5).

Sigue el criterio de CREOLA (Asgari et al., 2025), aplicado a entidades. Cada error
(entidad no encontrada o contradicha) pesa según su gravedad: leve = 1, grave = 3
(análisis de sensibilidad: grave = 5). Las entidades correctas pesan 1.

    alucinación ponderada = Σ pesos de los errores de E_gen (frente al diálogo)
                            / (nº de E_gen correctas + Σ pesos de sus errores)
    omisión ponderada     = lo mismo con las E_ref que faltan en la nota generada
    fidelidad ponderada = 1 − alucinación ponderada;  cobertura ponderada = 1 − omisión ponderada

Ejemplo: 10 entidades generadas, 8 correctas, 1 error leve y 1 grave (peso 3):
    alucinación normal    = 2 / 10            = 0,20
    alucinación ponderada = (1 + 3) / (8 + 4) = 0,33  -> el error grave pesa más

Además: errores graves por nota (inventos y omisiones), una cifra fácil de interpretar,
y en el detalle por nota, los errores por tipo de entidad (solo descriptivo).

Usa el MISMO analizador que entities.py: si `entities` ya se calculó, todas las llamadas
salen de la caché y esta métrica no cuesta nada.
"""

from __future__ import annotations

from acinotes.judge import Juez
from acinotes.metrics.base import Metrica
from acinotes.metrics.entities import CORRECTOS, ERRORES, AnalizadorEntidades


def ponderada(verificaciones: list[dict], pesos: dict) -> float | None:
    """Σ pesos de los errores / (nº de correctas + Σ pesos de los errores). None si no hay entidades."""
    if not verificaciones:
        return None
    correctas = sum(1 for v in verificaciones if v["status"] in CORRECTOS)
    peso_errores = sum(pesos[v["severity"]] for v in verificaciones if v["status"] in ERRORES)
    total = correctas + peso_errores
    return peso_errores / total if total else None


def errores_por_tipo(entidades: list[dict], verificaciones: list[dict]) -> dict:
    """{tipo: {"grave": n, "leve": n}} de los errores. Solo descriptivo (7.5)."""
    cuenta = {}
    for entidad, v in zip(entidades, verificaciones):
        if v["status"] in ERRORES:
            # .setdefault(clave, valor) devuelve cuenta[clave], creándola con `valor` si no existe.
            por_gravedad = cuenta.setdefault(entidad["type"], {"grave": 0, "leve": 0})
            por_gravedad[v["severity"]] += 1
    return cuenta


def metricas_ponderadas(analisis: dict, pesos: dict, pesos_sensibilidad: dict) -> dict:
    claves = ["alucinacion_ponderada", "fidelidad_ponderada", "omision_ponderada", "cobertura_ponderada",
              "alucinacion_ponderada_sens", "omision_ponderada_sens", "graves_invento", "graves_omision"]
    if "error" in analisis:
        return {**{k: None for k in claves}, "json_fallido": True}
    inventos = analisis["v_gen_dialogo"]
    omisiones = analisis["v_ref_generada"]
    aluc = ponderada(inventos, pesos)
    omis = ponderada(omisiones, pesos)
    return {
        "alucinacion_ponderada": aluc,
        "fidelidad_ponderada": None if aluc is None else 1 - aluc,
        "omision_ponderada": omis,
        "cobertura_ponderada": None if omis is None else 1 - omis,
        "alucinacion_ponderada_sens": ponderada(inventos, pesos_sensibilidad),
        "omision_ponderada_sens": ponderada(omisiones, pesos_sensibilidad),
        "graves_invento": sum(1 for v in inventos if v["status"] in ERRORES and v["severity"] == "grave"),
        "graves_omision": sum(1 for v in omisiones if v["status"] in ERRORES and v["severity"] == "grave"),
        "json_fallido": False,
    }


class MetricaEntidadesPonderadas(Metrica):

    necesita_dialogo = True
    submetricas = ["alucinacion_ponderada", "fidelidad_ponderada", "omision_ponderada", "cobertura_ponderada",
                   "alucinacion_ponderada_sens", "omision_ponderada_sens", "graves_invento", "graves_omision"]

    def __init__(self, nombre: str, cfg_metrica: dict, cfg: dict, juez: Juez | None = None):
        super().__init__(nombre, cfg_metrica, cfg)
        self.analizador = AnalizadorEntidades(cfg, self.opciones, juez)
        self.pesos = dict(self.opciones["pesos"])
        self.pesos_sensibilidad = dict(self.opciones["pesos_sensibilidad"])

    def puntuar(self, predicciones: list[str], referencias: list[str], dialogos: list[str] | None = None) -> list[dict]:
        if dialogos is None:
            raise ValueError("Las métricas de entidades necesitan los diálogos")
        analisis = self.analizador.analizar_todas(dialogos, referencias, predicciones)
        self.detalles = []
        for a in analisis:
            if "error" in a:
                self.detalles.append({"error": a["error"]})
            else:
                self.detalles.append({
                    "errores_invento_por_tipo": errores_por_tipo(a["e_gen"], a["v_gen_dialogo"]),
                    "errores_omision_por_tipo": errores_por_tipo(a["e_ref"], a["v_ref_generada"]),
                })
        return [metricas_ponderadas(a, self.pesos, self.pesos_sensibilidad) for a in analisis]

    def coste(self) -> dict:
        return self.analizador.juez.resumen_coste()

    def descripcion(self) -> dict:
        return {**super().descripcion(), "juez": self.analizador.juez.alias}


def crear(nombre: str, cfg_metrica: dict, cfg: dict) -> MetricaEntidadesPonderadas:
    return MetricaEntidadesPonderadas(nombre, cfg_metrica, cfg)
