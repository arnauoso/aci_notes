"""G-Eval: el juez puntúa cada nota de 1 a 5 en cinco criterios (sección 7.3).

El juez ve el DIÁLOGO y la NOTA GENERADA (no la nota de referencia).

1. Pasos de evaluación (auto-CoT): para cada criterio, el juez escribe una vez los pasos
   que debería seguir un clínico para puntuarlo. Se guardan en un fichero y se reutilizan
   siempre (fichero_pasos en metrics.yaml). Así todas las notas se juzgan con los mismos pasos.
2. Una llamada por nota y criterio. La respuesta es "Score: X".
3. Puntuación ponderada por probabilidades (si el juez las da):

       puntuación = Σ s · p(s) / Σ p(j)     para s, j = 1…5

   Ejemplo: p(3)=0,1, p(4)=0,7, p(5)=0,2 → (3·0,1 + 4·0,7 + 5·0,2) / 1,0 = 4,1.
   Así se obtienen valores con decimales, más finos que un entero.
   La "masa" es Σ p(j): cuánta probabilidad puso el juez en las cifras 1–5. Si es menor
   que `masa_minima` (0,5), la puntuación no es fiable y se descarta (queda vacía).
   Si el juez no da probabilidades: media de n respuestas muestreadas (judges.yaml).

Submétricas: una por criterio (consistencia, completitud...) y su media ("media").
"""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

from acinotes.judge import Juez
from acinotes.metrics.base import Metrica

CANDIDATOS = ["1", "2", "3", "4", "5"]


def puntuacion_ponderada(probs: dict) -> tuple[float | None, float]:
    """(Σ s·p(s) / Σ p, masa). Si la masa es 0, la puntuación es None."""
    masa = sum(probs.values())
    if masa <= 0:
        return None, 0.0
    return sum(int(s) * p for s, p in probs.items()) / masa, masa


def leer_cifra(texto: str, prefijo: str) -> int | None:
    """La cifra 1–5 tras el prefijo ("Score: 4" -> 4), o None si no aparece."""
    # re.escape protege los símbolos del prefijo; \s* = espacios opcionales; ([1-5]) = la cifra.
    encontrado = re.search(re.escape(prefijo.strip()) + r"\s*([1-5])", texto)
    return int(encontrado.group(1)) if encontrado else None


class MetricaGEval(Metrica):

    necesita_dialogo = True

    def __init__(self, nombre: str, cfg_metrica: dict, cfg: dict, juez: Juez | None = None):
        super().__init__(nombre, cfg_metrica, cfg)
        self.textos = cfg["judge_prompts"]["geval"]
        self.criterios = list(self.opciones["criterios"])
        desconocidos = [c for c in self.criterios if c not in self.textos["criterios"]]
        if desconocidos:
            raise KeyError(f"Criterios sin texto en judge_prompts.yaml: {desconocidos}")
        self.submetricas = self.criterios + ["media"]
        self.juez = juez or Juez(cfg, self.opciones["tarea_juez"], self.opciones.get("importe_maximo"))
        self.usa_logprobs = bool(self.juez.cfg_juez.get("logprobs"))
        self.pasos = self._cargar_o_generar_pasos()

    # ------------------------------------------------------------------
    # Paso 1: pasos de evaluación (auto-CoT), una vez por criterio
    # ------------------------------------------------------------------
    def _cargar_o_generar_pasos(self) -> dict:
        ruta = self.cfg["raiz"] / self.opciones["fichero_pasos"]
        guardados = json.loads(ruta.read_text(encoding="utf-8")) if ruta.exists() else {}
        faltan = [c for c in self.criterios if c not in guardados]
        for criterio in faltan:
            definicion = self.textos["criterios"][criterio]
            mensaje = (self.textos["pasos"].replace("{nombre}", definicion["nombre"])
                       .replace("{descripcion}", definicion["descripcion"]))
            texto = self.juez.texto([{"role": "system", "content": self.textos["sistema"]},
                                     {"role": "user", "content": mensaje}],
                                    self.opciones["max_tokens_pasos"])
            guardados[criterio] = {"pasos": texto.strip(), "juez": self.juez.cfg_juez.get("model_id"),
                                   "fecha": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        if faltan:
            # Solo se AÑADEN criterios nuevos; los pasos ya guardados nunca cambian.
            ruta.parent.mkdir(parents=True, exist_ok=True)
            ruta.write_text(json.dumps(guardados, indent=2, ensure_ascii=False), encoding="utf-8")
        return {c: guardados[c]["pasos"] for c in self.criterios}

    # ------------------------------------------------------------------
    # Paso 2 y 3: puntuar
    # ------------------------------------------------------------------
    def _mensajes(self, criterio: str, dialogo: str, nota: str) -> list[dict]:
        definicion = self.textos["criterios"][criterio]
        texto = self.textos["puntuar"]
        for marcador, valor in (("{nombre}", definicion["nombre"]),
                                ("{descripcion}", definicion["descripcion"]),
                                ("{pasos}", self.pasos[criterio]),
                                ("{dialogo}", dialogo), ("{nota}", nota)):
            texto = texto.replace(marcador, valor)
        return [{"role": "system", "content": self.textos["sistema"]}, {"role": "user", "content": texto}]

    def _puntuar_criterio(self, criterio: str, dialogo: str, nota: str) -> dict:
        mensajes = self._mensajes(criterio, dialogo, nota)
        prefijo = self.textos["prefijo"]
        if self.usa_logprobs:
            r = self.juez.probabilidades(mensajes, CANDIDATOS, prefijo, self.opciones["max_tokens_respuesta"])
            puntuacion, masa = puntuacion_ponderada(r["probs"])
            detalle = {"probs": r["probs"], "texto": r["texto"], "prefijo_encontrado": r["prefijo_encontrado"]}
        else:
            # Sin probabilidades: media de n respuestas con temperatura > 0 (cada una con su semilla).
            n = self.juez.cfg_juez.get("muestras_sin_logprobs", 20)
            temperatura = self.juez.cfg_juez.get("temperatura_muestras", 1.0)
            cifras = [leer_cifra(self.juez.texto(mensajes, self.opciones["max_tokens_respuesta"],
                                                 {"temperature": temperatura}, semilla=i), prefijo)
                      for i in range(n)]
            validas = [c for c in cifras if c is not None]
            puntuacion = sum(validas) / len(validas) if validas else None
            masa = len(validas) / n                      # proporción de respuestas válidas
            detalle = {"muestras": cifras}
        fiable = puntuacion is not None and masa >= self.opciones["masa_minima"]
        return {"puntuacion": puntuacion if fiable else None, "masa": masa, "detalle": detalle}

    def _puntuar_nota(self, dialogo: str, nota: str) -> tuple[dict, dict]:
        fila, detalle = {}, {}
        for criterio in self.criterios:
            r = self._puntuar_criterio(criterio, dialogo, nota)
            fila[criterio] = r["puntuacion"]
            fila[f"masa_{criterio}"] = r["masa"]
            detalle[criterio] = r["detalle"]
        validas = [fila[c] for c in self.criterios if fila[c] is not None]
        fila["media"] = sum(validas) / len(validas) if len(validas) == len(self.criterios) else None
        fila["descartadas"] = len(self.criterios) - len(validas)
        return fila, detalle

    def puntuar(self, predicciones: list[str], referencias: list[str], dialogos: list[str] | None = None) -> list[dict]:
        if dialogos is None:
            raise ValueError("G-Eval necesita los diálogos")
        # ThreadPoolExecutor (de serie, concurrent.futures) ejecuta varias notas a la vez en
        # "hilos": mientras una espera la respuesta de la API, otra ya ha enviado su petición.
        # .map devuelve los resultados en el MISMO orden que las entradas.
        with ThreadPoolExecutor(max_workers=self.opciones.get("paralelo", 1)) as grupo:
            resultados = list(grupo.map(self._puntuar_nota, dialogos, predicciones))
        self.detalles = [detalle for _, detalle in resultados]
        return [fila for fila, _ in resultados]

    def coste(self) -> dict:
        return self.juez.resumen_coste()

    def descripcion(self) -> dict:
        return {**super().descripcion(), "juez": self.juez.alias, "usa_logprobs": self.usa_logprobs,
                "pasos": self.pasos}


def crear(nombre: str, cfg_metrica: dict, cfg: dict) -> MetricaGEval:
    return MetricaGEval(nombre, cfg_metrica, cfg)
