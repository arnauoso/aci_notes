"""Entidades clínicas: datos inventados, contradichos u omitidos (sección 7.4).

Tres documentos por consulta:
    diálogo (dialogo) · nota de referencia (referencia) · nota generada (generada)

Paso 1, extracción: el juez saca la lista de entidades de un documento, con el mismo
esquema para todos: texto, tipo (symptom, medication...), polaridad (present/negated) y
atributos (dosis, lateralidad...).
    E_ref = entidades de la referencia   E_gen = de la generada   E_dial = del diálogo

Paso 2, verificación: el juez comprueba cada entidad de una lista frente al TEXTO de otro
documento: supported / inferred / contradicted / not_found, con la evidencia literal y,
si es un error, su gravedad (grave/leve, sección 7.5).

Métricas por nota:
    E_gen frente al diálogo   -> fidelidad = (respaldadas + inferidas) / nº de E_gen
                                 alucinación = 1 − fidelidad (desglosada en no encontradas
                                 y contradichas)
    E_gen frente a la ref.    -> precisión = E_gen que están en la referencia / nº de E_gen
    E_ref frente a la generada -> recall = E_ref que están en la generada / nº de E_ref
                                 (recall bajo = omisiones);  F1 = media armónica de las dos
    E_ref frente al diálogo   -> anclaje de la referencia (línea base: ¿cuánto de la nota
                                 real sale del diálogo?)
    E_dial frente a la generada (opcional) -> cobertura del diálogo
Las inferidas cuentan como correctas [Equipo], y se informa de cuántas hay.

Coste: E_ref, E_dial y sus verificaciones son iguales para todos los sistemas; gracias a la
caché, solo se pagan una vez por consulta.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from acinotes.judge import Juez
from acinotes.metrics.base import Metrica

ESTADOS = ("supported", "inferred", "contradicted", "not_found")
CORRECTOS = {"supported", "inferred"}
ERRORES = {"contradicted", "not_found"}
POLARIDADES = ("present", "negated")


# ---------------------------------------------------------------------------
# 1. El analizador: extrae y verifica entidades (lo usan entities y entities_weighted)
# ---------------------------------------------------------------------------
class AnalizadorEntidades:

    def __init__(self, cfg: dict, opciones: dict, juez: Juez | None = None):
        self.textos = cfg["judge_prompts"]["entidades"]
        self.tipos = list(self.textos["tipos"])
        self.gravedad = dict(self.textos["gravedad"])           # {"major": "grave", "minor": "leve"}
        self.opciones = opciones
        self.juez = juez or Juez(cfg, opciones["tarea_juez"], opciones.get("importe_maximo"))

    # ---- validación de las respuestas JSON (si algo falla, ValueError explica qué) ----
    def validar_extraccion(self, objeto) -> list[dict]:
        if not isinstance(objeto, dict) or not isinstance(objeto.get("entities"), list):
            raise ValueError('se esperaba un objeto {"entities": [...]}')
        entidades = []
        for i, e in enumerate(objeto["entities"], 1):
            if not isinstance(e, dict):
                raise ValueError(f"la entidad {i} no es un objeto")
            texto = str(e.get("text") or "").strip()
            if not texto:
                raise ValueError(f'la entidad {i} no tiene "text"')
            if e.get("type") not in self.tipos:
                raise ValueError(f'la entidad {i} tiene "type" = {e.get("type")!r}; debe ser uno de {self.tipos}')
            if e.get("polarity") not in POLARIDADES:
                raise ValueError(f'la entidad {i} tiene "polarity" = {e.get("polarity")!r}; debe ser present o negated')
            atributos = e.get("attributes") or {}
            if not isinstance(atributos, dict):
                raise ValueError(f'"attributes" de la entidad {i} debe ser un objeto')
            entidades.append({"text": texto, "type": e["type"], "polarity": e["polarity"],
                              "attributes": {str(k): str(v) for k, v in atributos.items()}})
        return entidades

    def validador_verificacion(self, n: int):
        """Devuelve una función que valida la verificación de una lista de n entidades."""
        def validar(objeto) -> list[dict]:
            if not isinstance(objeto, dict) or not isinstance(objeto.get("results"), list):
                raise ValueError('se esperaba un objeto {"results": [...]}')
            por_id = {}
            for r in objeto["results"]:
                if not isinstance(r, dict) or not isinstance(r.get("id"), int):
                    raise ValueError('cada resultado necesita un "id" entero')
                if r.get("status") not in ESTADOS:
                    raise ValueError(f'id {r["id"]}: "status" = {r.get("status")!r}; debe ser uno de {list(ESTADOS)}')
                gravedad = r.get("severity")
                if r["status"] in ERRORES:
                    if gravedad not in self.gravedad:
                        raise ValueError(f'id {r["id"]}: un error necesita "severity" = "major" o "minor"')
                    gravedad = self.gravedad[gravedad]
                else:
                    gravedad = None
                por_id[r["id"]] = {"status": r["status"], "evidence": str(r.get("evidence") or ""),
                                   "severity": gravedad}
            esperados = set(range(1, n + 1))
            if set(por_id) != esperados:
                faltan = sorted(esperados - set(por_id))
                sobran = sorted(set(por_id) - esperados)
                raise ValueError(f"hacen falta exactamente los ids 1..{n} (faltan {faltan}, sobran {sobran})")
            return [por_id[i] for i in range(1, n + 1)]
        return validar

    # ---- llamadas al juez ----
    def _mensajes(self, contenido: str) -> list[dict]:
        return [{"role": "system", "content": self.textos["sistema"]}, {"role": "user", "content": contenido}]

    def extraer(self, texto: str, documento: str) -> list[dict]:
        """Entidades de un documento ("dialogo", "referencia" o "generada")."""
        contenido = (self.textos["extraer"].replace("{tipos}", ", ".join(self.tipos))
                     .replace("{documento}", self.textos["nombres_documento"][documento])
                     .replace("{texto}", texto if texto.strip() else "(empty)"))
        resultado = self.juez.json(self._mensajes(contenido), self.validar_extraccion,
                                   self.opciones["max_tokens_json"], self.opciones["reintentos_json"],
                                   self.textos["reintento"], nombre_esquema="extraccion-v1")
        return resultado["objeto"]

    @staticmethod
    def formatear(entidades: list[dict]) -> str:
        """Lista numerada para el prompt: '1. [symptom, negated] chest pain (laterality: left)'."""
        lineas = []
        for i, e in enumerate(entidades, 1):
            atributos = "; ".join(f"{k}: {v}" for k, v in e["attributes"].items())
            lineas.append(f"{i}. [{e['type']}, {e['polarity']}] {e['text']}" + (f" ({atributos})" if atributos else ""))
        return "\n".join(lineas)

    def verificar(self, entidades: list[dict], texto: str, documento: str) -> list[dict]:
        """Estado de cada entidad frente al texto de otro documento (lista vacía si no hay entidades)."""
        if not entidades:
            return []
        contenido = (self.textos["verificar"].replace("{guia_gravedad}", self.textos["guia_gravedad"])
                     .replace("{entidades}", self.formatear(entidades))
                     .replace("{documento}", self.textos["nombres_documento"][documento])
                     .replace("{texto}", texto if texto.strip() else "(empty)"))
        resultado = self.juez.json(self._mensajes(contenido), self.validador_verificacion(len(entidades)),
                                   self.opciones["max_tokens_json"], self.opciones["reintentos_json"],
                                   self.textos["reintento"], nombre_esquema="verificacion-v1")
        return resultado["objeto"]

    def analizar(self, dialogo: str, referencia: str, generada: str) -> dict:
        """Extracciones y verificaciones de una consulta. Si el JSON falla, {"error": ...}."""
        try:
            e_ref = self.extraer(referencia, "referencia")
            e_gen = self.extraer(generada, "generada")
            analisis = {
                "e_ref": e_ref, "e_gen": e_gen,
                "v_gen_dialogo": self.verificar(e_gen, dialogo, "dialogo"),
                "v_gen_referencia": self.verificar(e_gen, referencia, "referencia"),
                "v_ref_generada": self.verificar(e_ref, generada, "generada"),
                "v_ref_dialogo": self.verificar(e_ref, dialogo, "dialogo"),
            }
            if self.opciones.get("cobertura_dialogo"):
                e_dial = self.extraer(dialogo, "dialogo")
                analisis["e_dial"] = e_dial
                analisis["v_dial_generada"] = self.verificar(e_dial, generada, "generada")
            return analisis
        except ValueError as error:
            return {"error": str(error), "crudos": getattr(error, "crudos", [])}

    def analizar_todas(self, dialogos: list[str], referencias: list[str], generadas: list[str]) -> list[dict]:
        """analizar() para todas las notas, varias a la vez (ver geval.py sobre los hilos)."""
        with ThreadPoolExecutor(max_workers=self.opciones.get("paralelo", 1)) as grupo:
            return list(grupo.map(self.analizar, dialogos, referencias, generadas))


# ---------------------------------------------------------------------------
# 2. Métricas a partir del análisis
# ---------------------------------------------------------------------------
def proporcion(estados: list[str], aceptados: set) -> float | None:
    """Proporción de estados dentro de `aceptados` (None si la lista está vacía)."""
    return sum(1 for s in estados if s in aceptados) / len(estados) if estados else None


def metricas_entidades(analisis: dict) -> dict:
    """Métricas de la sección 7.4 de una nota (valores None si el análisis falló)."""
    claves = ["fidelidad", "alucinacion", "alucinacion_no_encontrada", "alucinacion_contradicha",
              "precision", "recall", "f1", "anclaje_referencia", "cobertura_dialogo"]
    if "error" in analisis:
        return {**{k: None for k in claves}, "json_fallido": True}

    gen_dial = [v["status"] for v in analisis["v_gen_dialogo"]]
    fidelidad = proporcion(gen_dial, CORRECTOS)
    precision = proporcion([v["status"] for v in analisis["v_gen_referencia"]], CORRECTOS)
    recall = proporcion([v["status"] for v in analisis["v_ref_generada"]], CORRECTOS)
    f1 = None
    if precision is not None and recall is not None:
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    cobertura = None
    if "v_dial_generada" in analisis:
        cobertura = proporcion([v["status"] for v in analisis["v_dial_generada"]], CORRECTOS)
    return {
        "fidelidad": fidelidad,
        "alucinacion": None if fidelidad is None else 1 - fidelidad,
        "alucinacion_no_encontrada": proporcion(gen_dial, {"not_found"}),
        "alucinacion_contradicha": proporcion(gen_dial, {"contradicted"}),
        "precision": precision, "recall": recall, "f1": f1,
        "anclaje_referencia": proporcion([v["status"] for v in analisis["v_ref_dialogo"]], CORRECTOS),
        "cobertura_dialogo": cobertura,
        # Datos extra (no se resumen con intervalo, pero van al CSV por nota):
        "n_gen": len(analisis["e_gen"]), "n_ref": len(analisis["e_ref"]),
        "inferidas_gen": sum(1 for s in gen_dial if s == "inferred"),
        "json_fallido": False,
    }


class MetricaEntidades(Metrica):

    necesita_dialogo = True
    submetricas = ["fidelidad", "alucinacion", "alucinacion_no_encontrada", "alucinacion_contradicha",
                   "precision", "recall", "f1", "anclaje_referencia", "cobertura_dialogo"]

    def __init__(self, nombre: str, cfg_metrica: dict, cfg: dict, juez: Juez | None = None):
        super().__init__(nombre, cfg_metrica, cfg)
        self.analizador = AnalizadorEntidades(cfg, self.opciones, juez)

    def puntuar(self, predicciones: list[str], referencias: list[str], dialogos: list[str] | None = None) -> list[dict]:
        if dialogos is None:
            raise ValueError("Las métricas de entidades necesitan los diálogos")
        analisis = self.analizador.analizar_todas(dialogos, referencias, predicciones)
        self.detalles = analisis
        return [metricas_entidades(a) for a in analisis]

    def coste(self) -> dict:
        return self.analizador.juez.resumen_coste()

    def descripcion(self) -> dict:
        return {**super().descripcion(), "juez": self.analizador.juez.alias}


def crear(nombre: str, cfg_metrica: dict, cfg: dict) -> MetricaEntidades:
    return MetricaEntidades(nombre, cfg_metrica, cfg)
