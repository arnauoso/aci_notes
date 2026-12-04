"""Backend `dummy`: un modelo falso que responde siempre lo mismo.

Sirve para probar todo el flujo (prompts, generación, guardado, limpieza) sin GPU
ni internet. Su respuesta incluye a propósito Markdown y, en modo thinking, un
razonamiento entre etiquetas, para que la limpieza tenga algo que hacer.

Se puede cambiar la respuesta con el campo `respuesta` del modelo en la configuración.
"""

from __future__ import annotations

import time

from acinotes.backends.base import Backend, Respuesta

RESPUESTA_POR_DEFECTO = (
    "**CHIEF COMPLAINT**\n"
    "Knee pain.\n\n"
    "## Physical exam:\n"
    "- Swelling of the left knee.\n\n"
    "ASSESSMENT AND PLAN\n"
    "1. Knee sprain. Ibuprofen 400 mg."
)


class BackendDummy(Backend):

    def contar_tokens(self, mensajes: list[dict], cfg_generacion: dict) -> int:
        # Aproximación: una "palabra" = un token.
        return sum(len(m["content"].split()) for m in mensajes)

    def generate(self, mensajes: list[dict], cfg_generacion: dict) -> Respuesta:
        inicio = time.perf_counter()
        nota = self.cfg_modelo.get("respuesta", RESPUESTA_POR_DEFECTO)
        texto = nota
        tokens_razonamiento = 0
        if cfg_generacion.get("enable_thinking"):
            razonamiento = "The patient reports knee pain; I will write the note."
            texto = f"<think>\n{razonamiento}\n</think>\n\n{nota}"
            tokens_razonamiento = len(razonamiento.split())
        return Respuesta(
            texto=texto,
            tokens_entrada=self.contar_tokens(mensajes, cfg_generacion),
            tokens_nota=len(nota.split()),
            tokens_razonamiento=tokens_razonamiento,
            # time.perf_counter() (de serie) mide el tiempo con precisión.
            segundos=time.perf_counter() - inicio,
            motivo_fin="stop",
        )


    def next_token_probs(self, mensajes: list[dict], prefill: str, candidatos: list[str],
                         cfg_generacion: dict) -> dict:
        """Probabilidades fijas (o las del campo `probs` de la configuración), para pruebas."""
        fijas = self.cfg_modelo.get("probs", {"3": 0.08, "4": 0.7, "5": 0.2})
        probs = {c: float(fijas.get(c, 0.0)) for c in candidatos}
        return {"probs": probs, "masa": sum(probs.values()), "prefijo_encontrado": True,
                "texto": f"{prefill} 4", "tokens_entrada": self.contar_tokens(mensajes, cfg_generacion),
                "tokens_salida": 3}


def crear(alias: str, cfg_modelo: dict, cfg: dict, **opciones) -> BackendDummy:
    return BackendDummy(alias, cfg_modelo, cfg)
