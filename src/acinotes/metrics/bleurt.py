"""BLEURT: un modelo entrenado para imitar cómo puntúa una persona una traducción o un resumen (7.2).

Recibe la nota real y la generada juntas y devuelve una puntuación (más alto = mejor;
no está limitada a 0-1, puede ser negativa).

Se usa la versión `Elron/bleurt-base-512` de Hugging Face, que solo lee 512 tokens en
total (las dos notas juntas). Las notas completas son más largas: se recortan y se marca
`truncado = True`. Por eso BLEURT es más fiable por bloque que sobre la nota completa.
"""

from __future__ import annotations

from acinotes.metrics.base import Metrica, dispositivo


class MetricaBleurt(Metrica):

    submetricas = ["bleurt"]

    def __init__(self, nombre: str, cfg_metrica: dict, cfg: dict):
        super().__init__(nombre, cfg_metrica, cfg)
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.dispositivo = dispositivo()
        modelo = self.opciones["modelo"]
        self.tokenizador = AutoTokenizer.from_pretrained(modelo)
        self.modelo = AutoModelForSequenceClassification.from_pretrained(modelo).to(self.dispositivo)
        self.modelo.eval()
        self.max_tokens = self.opciones.get("max_tokens", 512)
        self.lote = self.opciones.get("lote", 8)

    def puntuar(self, predicciones: list[str], referencias: list[str]) -> list[dict]:
        resultados = []
        # Se procesan de `lote` en `lote` parejas para no llenar la memoria.
        for inicio in range(0, len(predicciones), self.lote):
            refs = referencias[inicio:inicio + self.lote]
            cands = predicciones[inicio:inicio + self.lote]
            # ¿Cuántos tokens ocupa cada pareja sin recortar? Para marcar las que se recortan.
            longitudes = [len(ids) for ids in self.tokenizador(refs, cands)["input_ids"]]
            # El orden importa: primero la referencia, después la nota generada (ficha del modelo).
            entrada = self.tokenizador(
                refs, cands, padding="longest", truncation=True,
                max_length=self.max_tokens, return_tensors="pt",
            ).to(self.dispositivo)
            with self.torch.no_grad():
                # El modelo devuelve una puntuación por pareja: .logits tiene forma (lote, 1).
                puntuaciones = self.modelo(**entrada).logits.squeeze(-1).tolist()
            for puntuacion, longitud in zip(puntuaciones, longitudes):
                resultados.append({"bleurt": puntuacion, "truncado": longitud > self.max_tokens})
        return resultados

    def descripcion(self) -> dict:
        return {**super().descripcion(), "dispositivo": self.dispositivo}

    def liberar(self) -> None:
        import gc
        del self.modelo
        gc.collect()
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()


def crear(nombre: str, cfg_metrica: dict, cfg: dict) -> MetricaBleurt:
    return MetricaBleurt(nombre, cfg_metrica, cfg)
