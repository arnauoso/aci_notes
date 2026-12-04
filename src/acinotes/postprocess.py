"""Posprocesado de notas (sección 7.1) y partición en bloques (sección 9.4).

Dos tareas:
1. Partir una nota en sus cuatro bloques
   (subjective, objective_exam, objective_results, assessment_and_plan).
2. Limpiar las notas generadas, igual para todos los modelos (sección 7.1):
   separar el razonamiento <think>…</think>, quitar el Markdown y normalizar los
   encabezados. La nota cruda se guarda aparte; se evalúa la limpia.

Cómo se parte una nota, con un ejemplo:

    texto de la nota                      bloque al que va
    ─────────────────────────────────     ────────────────
    Patient seen today.                   OTHER  (antes del primer encabezado)
    CHIEF COMPLAINT                       subjective
    Knee pain.                            subjective
    PHYSICAL EXAM                         objective_exam
    Swelling of the left knee.            objective_exam
    ASSESSMENT AND PLAN                   assessment_and_plan
    Ibuprofen 400 mg.                     assessment_and_plan

Cada línea va al bloque del último encabezado visto. La línea del encabezado
también se guarda en su bloque, igual que en los ficheros oficiales de ACI-Bench.
"""

from __future__ import annotations

import re


# ---------------------------------------------------------------------------
# 1. Reconocer encabezados
# ---------------------------------------------------------------------------
def limpiar_linea_encabezado(linea: str) -> str:
    """Quita a una línea el Markdown y los ":" finales, para ver si es un encabezado.

    Ejemplos:
        "## PLAN"            -> "PLAN"
        "**CHIEF COMPLAINT**" -> "CHIEF COMPLAINT"
        "RESULTS:"           -> "RESULTS"
        "**PLAN:**"          -> "PLAN"
    """
    # .strip() (de serie) quita espacios y saltos de línea al principio y al final.
    texto = linea.strip()
    # Quita almohadillas iniciales de Markdown ("#", "##"...) y el espacio siguiente.
    # En el patrón, ^ = "al principio", #+ = "una o más #", \s* = "espacios, si hay".
    texto = re.sub(r"^#+\s*", "", texto)
    # Se repite dos veces porque los símbolos pueden ir en cualquier orden:
    # "**PLAN:**" necesita quitar "**", luego ":", y "**PLAN**:" al revés.
    for _ in range(2):
        # .strip("*_ ") quita asteriscos, guiones bajos y espacios de los extremos.
        texto = texto.strip("*_ \t")
        # .rstrip(":") quita los ":" solo del final (r = right, derecha).
        texto = texto.rstrip(":").strip()
    return texto


def mapa_encabezados(cfg_secciones: dict) -> dict:
    """Convierte la tabla de sections.yaml en un diccionario encabezado -> bloque.

    sections.yaml tiene   {"subjective": ["CC", "HPI", ...], ...}
    y devolvemos          {"CC": "subjective", "HPI": "subjective", ...}
    para poder preguntar directamente "¿a qué bloque va este encabezado?".
    """
    mapa = {}
    for bloque, encabezados in cfg_secciones["encabezados"].items():
        for encabezado in encabezados:
            mapa[encabezado] = bloque
    return mapa


def bloque_de_linea(linea: str, mapa: dict, max_caracteres: int) -> str | None:
    """Si la línea es un encabezado conocido, devuelve su bloque; si no, None."""
    texto = limpiar_linea_encabezado(linea)
    if not texto or len(texto) > max_caracteres:
        return None
    # Debe estar en mayúsculas: "Plan" o "plan" no cuentan como encabezado.
    if texto != texto.upper():
        return None
    # .get(clave) devuelve el valor o None si la clave no está.
    return mapa.get(texto)


# ---------------------------------------------------------------------------
# 2. Partir una nota en bloques
# ---------------------------------------------------------------------------
def partir_en_bloques(nota: str, cfg_secciones: dict) -> dict:
    """Parte una nota en bloques según la tabla de encabezados de sections.yaml.

    Devuelve un diccionario con TODOS los bloques (vacíos si no aparecen) más el
    bloque del texto sin encabezado ("OTHER"). Ejemplo:
        {"OTHER": "", "subjective": "CHIEF COMPLAINT\\nKnee pain.", "objective_exam": "", ...}
    """
    mapa = mapa_encabezados(cfg_secciones)
    max_caracteres = cfg_secciones["max_caracteres"]
    bloque_otro = cfg_secciones["bloque_sin_encabezado"]

    # Una lista de líneas por bloque. Empezamos con todas vacías.
    lineas_por_bloque: dict[str, list[str]] = {bloque_otro: []}
    for bloque in cfg_secciones["bloques"]:
        lineas_por_bloque[bloque] = []

    # Hasta ver el primer encabezado, el texto va a OTHER.
    bloque_actual = bloque_otro
    # .split("\n") parte el texto en una lista de líneas.
    for linea in nota.split("\n"):
        bloque_nuevo = bloque_de_linea(linea, mapa, max_caracteres)
        if bloque_nuevo is not None:
            bloque_actual = bloque_nuevo
        lineas_por_bloque[bloque_actual].append(linea)

    # Unimos las líneas de cada bloque y quitamos los espacios de los extremos.
    resultado = {}
    for bloque, lineas in lineas_por_bloque.items():
        resultado[bloque] = "\n".join(lineas).strip()
    return resultado


def normalizar_espacios(texto: str) -> str:
    """Deja un solo espacio entre palabras (quita saltos de línea y espacios repetidos).

    Se usa para comparar bloques sin que importen las líneas en blanco:
        "PLAN\\n\\nRest.  "  ->  "PLAN Rest."
    """
    # .split() sin argumentos parte por cualquier espacio en blanco (espacios,
    # tabuladores, saltos de línea) y descarta los vacíos.
    return " ".join(texto.split())


# ---------------------------------------------------------------------------
# 3. Limpieza de las notas generadas (sección 7.1)
# ---------------------------------------------------------------------------
def separar_razonamiento(texto: str, inicio: str = "<think>", fin: str = "</think>") -> tuple:
    """Separa el razonamiento de la nota. Devuelve (razonamiento, nota, razonamiento_truncado).

    Casos:
        "<think>pienso…</think>\\n\\nNOTA"  -> ("pienso…", "\\n\\nNOTA", False)
        "pienso…</think>NOTA"             -> ("pienso…", "NOTA", False)   (la plantilla puso <think>)
        "<think>pienso… (se cortó)"       -> ("pienso… (se cortó)", "", True)
        "NOTA sin razonamiento"           -> (None, "NOTA sin razonamiento", False)
    """
    if fin in texto:
        # .split(fin, 1) parte solo por la PRIMERA aparición de `fin`: [antes, después].
        antes, despues = texto.split(fin, 1)
        return antes.replace(inicio, "").strip(), despues, False
    if inicio in texto:
        # Empezó a razonar y no cerró la etiqueta: se agotó el presupuesto.
        return texto.replace(inicio, "").strip(), "", True
    return None, texto, False


# Viñetas al principio de línea: "- ", "* ", "• ", "+ " (con sangría opcional).
_PATRON_VINETA = re.compile(r"^(\s*)[-*•+]\s+")
# Almohadillas de título de Markdown al principio de línea: "#", "##"...
_PATRON_TITULO = re.compile(r"^\s*#+\s*")


def quitar_markdown(nota: str) -> str:
    """Quita títulos (#), asteriscos y viñetas, línea a línea.

    Ejemplo:
        "## PLAN\\n- **Ibuprofen** 400 mg"  ->  "PLAN\\nIbuprofen 400 mg"
    Las listas numeradas ("1. CHF.") se conservan: también aparecen en las notas de referencia.
    """
    lineas_limpias = []
    for linea in nota.split("\n"):
        linea = _PATRON_TITULO.sub("", linea)
        # r"\1" deja la sangría que había (lo que capturó el primer paréntesis del patrón).
        linea = _PATRON_VINETA.sub(r"\1", linea)
        linea = linea.replace("*", "")
        lineas_limpias.append(linea)
    return "\n".join(lineas_limpias)


def normalizar_encabezados(nota: str, cfg_secciones: dict) -> str:
    """Escribe cada encabezado reconocido en su forma canónica: mayúsculas, sin ":" ni Markdown.

    Aquí también se aceptan encabezados que el modelo escribió sin mayúsculas
    ("Chief complaint:" -> "CHIEF COMPLAINT"), siempre que la línea entera sea un
    encabezado de la tabla. Así la partición en bloques (que exige mayúsculas)
    funciona igual para todos los modelos.
    """
    mapa = mapa_encabezados(cfg_secciones)
    max_caracteres = cfg_secciones["max_caracteres"]
    lineas = []
    for linea in nota.split("\n"):
        candidato = limpiar_linea_encabezado(linea).upper()
        if candidato and len(candidato) <= max_caracteres and candidato in mapa:
            lineas.append(candidato)
        else:
            lineas.append(linea)
    return "\n".join(lineas)


def limpiar_salida(texto: str, cfg_secciones: dict, etiquetas: dict | None = None,
                   razonamiento: str | None = None) -> dict:
    """Aplica toda la limpieza a la salida de un modelo.

    Parámetros:
        texto         lo que devolvió el modelo (puede incluir el razonamiento)
        etiquetas     {"inicio": "<think>", "fin": "</think>"} o None si el modelo no razona en texto
        razonamiento  si el backend ya separó el razonamiento, viene aquí y no se busca en `texto`

    Devuelve {"razonamiento": ..., "nota": ..., "razonamiento_truncado": bool}.
    """
    # Aunque el backend ya haya separado el razonamiento, se buscan etiquetas sobrantes.
    etiquetas = etiquetas or {"inicio": "<think>", "fin": "</think>"}
    encontrado, nota, truncado = separar_razonamiento(texto, etiquetas["inicio"], etiquetas["fin"])
    if razonamiento is None:
        razonamiento = encontrado

    nota = quitar_markdown(nota)
    nota = normalizar_encabezados(nota, cfg_secciones)
    return {"razonamiento": razonamiento, "nota": nota.strip(), "razonamiento_truncado": truncado}
