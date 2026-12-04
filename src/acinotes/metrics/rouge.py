"""ROUGE: cuántas palabras y secuencias de palabras comparte la nota generada con la real (7.2).

- rouge1 / rouge2: palabras sueltas / parejas de palabras seguidas en común.
- rougeL: la secuencia común más larga (en el mismo orden, no necesariamente seguidas).
- rougeLsum: igual que rougeL pero frase a frase. Es la que las tablas de ACI-Bench llaman "ROUGE-L".
Se usa la "F-measure", que combina precisión (cuánto de lo generado está en la referencia)
y recall (cuánto de la referencia está en lo generado). Va de 0 a 1.

Librería: `rouge-score` (de Google). `use_stemmer=True` compara raíces de palabras
("injured" e "injury" cuentan como iguales). `split_summaries=True` parte en frases con
la librería `nltk`, que necesita el paquete de datos "punkt_tab".
"""

from __future__ import annotations

from acinotes.metrics.base import Metrica


class MetricaRouge(Metrica):

    def __init__(self, nombre: str, cfg_metrica: dict, cfg: dict):
        super().__init__(nombre, cfg_metrica, cfg)
        # Se importan aquí para que el resto del paquete funcione sin estas librerías.
        import nltk
        from rouge_score import rouge_scorer

        # nltk.download descarga datos de nltk (solo la primera vez; quiet=True sin mensajes).
        nltk.download("punkt_tab", quiet=True)
        self.submetricas = list(self.opciones["tipos"])
        # RougeScorer (de rouge_score) prepara el cálculo con los tipos y opciones elegidos.
        self.calculador = rouge_scorer.RougeScorer(
            self.submetricas,
            use_stemmer=self.opciones.get("use_stemmer", True),
            split_summaries=self.opciones.get("split_summaries", True),
        )

    def puntuar(self, predicciones: list[str], referencias: list[str]) -> list[dict]:
        resultados = []
        # zip recorre las dos listas a la vez: (pred1, ref1), (pred2, ref2)...
        for prediccion, referencia in zip(predicciones, referencias):
            # Ojo al orden de score(): primero la referencia (target), luego la predicción.
            puntuaciones = self.calculador.score(referencia, prediccion)
            resultados.append({tipo: puntuaciones[tipo].fmeasure for tipo in self.submetricas})
        return resultados


def crear(nombre: str, cfg_metrica: dict, cfg: dict) -> MetricaRouge:
    return MetricaRouge(nombre, cfg_metrica, cfg)
