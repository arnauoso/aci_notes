"""BERTScore: parecido de significado entre la nota generada y la real (7.2).

Cada palabra de las dos notas se convierte en un vector (lista de números que representa
su significado en contexto) con un modelo de lenguaje. Después se empareja cada palabra
de una nota con la más parecida de la otra:
- precision: lo generado, ¿se parece a algo de la referencia?
- recall: lo de la referencia, ¿aparece (con otras palabras) en lo generado?
- f1: combinación de las dos.
No detecta negaciones invertidas: "no fever" y "fever" tienen vectores muy parecidos.

Librería: `bert-score`. El modelo por defecto solo lee 512 tokens y las notas son más
largas, así que se usa Longformer (4.096 tokens), con la capa 14 (sección 7.2).
"""

from __future__ import annotations

from acinotes.metrics.base import Metrica, dispositivo


class MetricaBertScore(Metrica):

    submetricas = ["precision", "recall", "f1"]

    def __init__(self, nombre: str, cfg_metrica: dict, cfg: dict):
        super().__init__(nombre, cfg_metrica, cfg)
        from bert_score import BERTScorer

        self.dispositivo = dispositivo()
        # BERTScorer (de bert_score) carga el modelo una vez y luego puntúa muchas parejas.
        self.calculador = BERTScorer(
            model_type=self.opciones["modelo"],
            num_layers=self.opciones["num_layers"],
            batch_size=self.opciones.get("lote", 4),
            device=self.dispositivo,
        )
        # Truco de la sección 7.2: subir el límite del tokenizador para que no corte a 512.
        self.calculador._tokenizer.model_max_length = self.opciones["max_tokens"]

    def puntuar(self, predicciones: list[str], referencias: list[str]) -> list[dict]:
        # .score devuelve tres tensores (P, R, F) con un valor por pareja.
        # .tolist() (de torch) los convierte en listas normales de Python.
        # OJO: .score() tiene su propio batch_size (64 por defecto) e ignora el que se dio al
        # crear BERTScorer. Hay que pasárselo aquí; si no, procesa 64 notas a la vez y la T4
        # se queda sin memoria (visto en Colab, 2026-12-03).
        precision, recall, f1 = self.calculador.score(
            predicciones, referencias, batch_size=self.opciones.get("lote", 1),
        )
        return [
            {"precision": p, "recall": r, "f1": f}
            for p, r, f in zip(precision.tolist(), recall.tolist(), f1.tolist())
        ]

    def descripcion(self) -> dict:
        return {**super().descripcion(), "dispositivo": self.dispositivo}

    def liberar(self) -> None:
        import gc
        del self.calculador
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass


def crear(nombre: str, cfg_metrica: dict, cfg: dict) -> MetricaBertScore:
    return MetricaBertScore(nombre, cfg_metrica, cfg)
