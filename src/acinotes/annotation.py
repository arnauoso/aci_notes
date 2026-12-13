"""Anotación humana y validación de las métricas (fase F8, sección 8).

Tres pasos:

    1. preparar_anotacion(cfg, "test1")     elige la muestra y crea, en una carpeta nueva
                                             annotations/<split>__<fecha>/:
         textos.html       diálogos y notas para leer (agrupadas por consulta)
         hoja_A.xlsx       hoja de cada anotador (desplegables; mismo contenido)
         hoja_B.xlsx
         clave_notas.csv   qué sistema es cada nota  ┐ NO abrirlos hasta terminar
         clave_entidades.csv  lo que dijo el juez    ┘ de anotar
    2. Cada anotador rellena SU hoja por separado y la vuelve a dejar en la carpeta.
    3. calcular_t6(cfg, "test1")             lee las dos hojas y escribe T6.csv (+ matrices
                                             de confusión) en la carpeta de anotación y en
                                             la de tablas más reciente del split.

Muestra (configs/annotation.yaml): en cada subconjunto se eligen consultas al azar y cada
una se anota con varios sistemas distintos.
- Sin `consultas_por_subconjunto`: cada sistema sale una vez por subconjunto
  (con 9 sistemas y 3 por consulta: 9 consultas, 27 notas).
- Con `consultas_por_subconjunto`: ese número de consultas en cada subconjunto, y los grupos
  de sistemas se van turnando (con 2 sistemas, 2 por consulta y 3 consultas: 9 consultas,
  18 notas; cada consulta con los 2 sistemas).

T6 tiene tres secciones (columna `seccion`):
    acuerdo_anotadores   A frente a B: kappa (normal y ponderada), acuerdo y Spearman
    juez_vs_humanos      juez frente a cada anotador (entidades) o a su media (G-Eval)
    metricas_vs_humanos  P5: Spearman de cada métrica automática con la valoración humana
"""

from __future__ import annotations

import csv
import html
import json
import random
from datetime import datetime, timezone
from pathlib import Path

from acinotes.config import ruta
from acinotes.data import cargar_split
from acinotes.evaluate import NOTA_COMPLETA, leer_detalles, leer_por_nota
from acinotes.generate import leer_predicciones, listar_ejecuciones
from acinotes.naming import crear_stamp
from acinotes.stats import kappa_cohen, kappa_ponderada, spearman, spearman_con_intervalo
from acinotes.tables import CARPETA_TABLAS, a_numero, elegir_ejecuciones, guardar_csv

ESCALA = [1, 2, 3, 4, 5]
HOJA_GEVAL = "G-Eval"
HOJA_ENTIDADES = "Entidades"


def nombre_hoja(anotador: str) -> str:
    """Nombre del fichero de cada anotador: hoja_A.xlsx, hoja_B.xlsx."""
    return f"hoja_{anotador}.xlsx"


# ---------------------------------------------------------------------------
# 1. Elegir la muestra (funciones puras: se pueden probar sin ficheros)
# ---------------------------------------------------------------------------
def elegir_notas(ficheros_por_subconjunto: dict, experimentos: list[str], por_consulta: int,
                 semilla: int, consultas_por_subconjunto: int | None = None) -> list[dict]:
    """Elige las consultas y reparte los sistemas. Devuelve una fila por nota a anotar.

    En cada subconjunto:
      - se barajan los experimentos y se parten en g = nº de experimentos / por_consulta
        grupos de `por_consulta`;
      - se eligen n consultas al azar: n = `consultas_por_subconjunto`, o g si no se da;
      - la consulta i se anota con los sistemas del grupo i % g (% = resto de la división:
        los grupos se van turnando 0, 1, ..., g-1, 0, 1, ...).
    Sin `consultas_por_subconjunto` (n = g), cada sistema aparece exactamente una vez por
    subconjunto, como en el diseño original. Si n es múltiplo de g, cada sistema aparece
    n / g veces por subconjunto. Con g = 1 (todos los sistemas en cada consulta), cada
    consulta se anota con todos.

    random.Random(semilla) (de serie) es un generador de azar propio con semilla fija:
    la misma semilla da siempre la misma muestra. .sample(lista, n) elige n sin repetir.

    Devuelve [{"consulta": "C1", "file", "subset", "experimento"}, ...]; los códigos de
    consulta y de nota definitivos se ponen después, en poner_codigos.
    """
    azar = random.Random(semilla)
    n_grupos = len(experimentos) // por_consulta
    n_consultas = consultas_por_subconjunto or n_grupos
    notas = []
    for subconjunto, ficheros in ficheros_por_subconjunto.items():
        ficheros = sorted(ficheros)
        if len(ficheros) < n_consultas:
            raise ValueError(f"El subconjunto {subconjunto} tiene {len(ficheros)} consultas; "
                             f"hacen falta {n_consultas}.")
        elegidos = azar.sample(ficheros, n_consultas)
        mezclados = azar.sample(experimentos, len(experimentos))
        for i, fichero in enumerate(elegidos):
            grupo = i % n_grupos
            for experimento in mezclados[grupo * por_consulta:(grupo + 1) * por_consulta]:
                notas.append({"file": fichero, "subset": subconjunto, "experimento": experimento})
    return notas


def poner_codigos(notas: list[dict], semilla: int) -> list[dict]:
    """Pone los códigos anónimos: consultas C1, C2… y notas N01, N02…, en orden aleatorio.

    Las notas de una misma consulta llevan números seguidos (N01–N03 = C1), para leer el
    diálogo una vez; dentro de la consulta, el orden de los sistemas es aleatorio.
    """
    azar = random.Random(semilla + 1)
    ficheros = list(dict.fromkeys(n["file"] for n in notas))   # sin repetir, en orden
    azar.shuffle(ficheros)                                      # .shuffle: baraja en su sitio
    resultado = []
    for numero_consulta, fichero in enumerate(ficheros, start=1):
        de_la_consulta = [dict(n) for n in notas if n["file"] == fichero]
        azar.shuffle(de_la_consulta)
        for nota in de_la_consulta:
            nota["consulta"] = f"C{numero_consulta}"
            nota["codigo"] = f"N{len(resultado) + 1:02d}"       # :02d = con dos cifras (N01)
            resultado.append(nota)
    return resultado


def elegir_notas_entidades(notas: list[dict], n: int, semilla: int,
                           preferidas: set[str] | dict | None = None) -> list[str]:
    """Códigos de las n notas que llevan anotación de entidades, repartidas.

    Se recorren las notas en orden aleatorio y se acepta una si su sistema y su
    subconjunto no han llegado al máximo (n repartido a partes iguales, redondeando
    hacia arriba). Si con esos máximos no se llega a n, se completan sin límite.

    `preferidas` (opcional): notas que se prueban antes que las demás. Puede ser un conjunto
    de códigos, o un diccionario {código: prioridad} (p. ej. nº de errores que marcó el
    juez): se prueban de mayor a menor prioridad. El reparto por sistema y subconjunto se
    mantiene; solo cambia el orden en que se prueban.
    """
    import math

    azar = random.Random(semilla + 2)
    candidatas = azar.sample(notas, len(notas))
    if preferidas:
        # Un conjunto se convierte en diccionario con prioridad 1 para todas.
        prioridad = preferidas if isinstance(preferidas, dict) else dict.fromkeys(preferidas, 1)
        # .sort (de serie) es "estable": entre las que empatan, conserva el orden al azar.
        # La clave es la prioridad en negativo: de mayor a menor (sin prioridad = 0, al final).
        candidatas.sort(key=lambda nota: -prioridad.get(nota["codigo"], 0))
    max_sistema = math.ceil(n / len({x["experimento"] for x in notas}))
    max_subconjunto = math.ceil(n / len({x["subset"] for x in notas}))
    por_sistema, por_subconjunto, elegidas = {}, {}, []
    for nota in candidatas:
        if len(elegidas) == n:
            break
        if (por_sistema.get(nota["experimento"], 0) < max_sistema
                and por_subconjunto.get(nota["subset"], 0) < max_subconjunto):
            elegidas.append(nota["codigo"])
            por_sistema[nota["experimento"]] = por_sistema.get(nota["experimento"], 0) + 1
            por_subconjunto[nota["subset"]] = por_subconjunto.get(nota["subset"], 0) + 1
    for nota in candidatas:                     # por si los máximos no dejaron llegar a n
        if len(elegidas) < n and nota["codigo"] not in elegidas:
            elegidas.append(nota["codigo"])
    return sorted(elegidas)


def elegir_indices(total: int, maximo: int, semilla: int) -> list[int]:
    """Hasta `maximo` posiciones al azar de una lista de `total`, en su orden original."""
    if total <= maximo:
        return list(range(total))
    return sorted(random.Random(semilla).sample(range(total), maximo))


def elegir_indices_con_errores(veredictos: list[dict], maximo: int, semilla: int,
                               estados_error: tuple = ("contradicted", "not_found")) -> list[int]:
    """Hasta `maximo` posiciones de una nota: primero TODAS las que el juez marcó como error.

    1. Errores = entidades con estado del juez en `estados_error` (contradicha o no encontrada).
    2. Si hay más errores que `maximo`, se eligen `maximo` de ellos al azar.
    3. Si hay menos, se completa al azar con el resto hasta `maximo`.
    Se devuelven en el orden original de la nota, así en la hoja los errores no salen
    juntos ni al principio (la anotación sigue siendo a ciegas).
    """
    azar = random.Random(semilla)
    errores = [i for i, v in enumerate(veredictos) if v.get("status") in estados_error]
    resto = [i for i, v in enumerate(veredictos) if v.get("status") not in estados_error]
    if len(errores) >= maximo:
        return sorted(azar.sample(errores, maximo))
    return sorted(errores + azar.sample(resto, min(maximo - len(errores), len(resto))))


def describir_entidad(entidad: dict) -> str:
    """Texto de una entidad para la hoja: 'pain in left knee (symptom; laterality: left)'.

    Se marca NEGADA en mayúsculas si el juez la extrajo como ausente o descartada.
    """
    detalles = [entidad.get("type", "")]
    if entidad.get("polarity") == "negated":
        detalles.append("NEGADA")
    for clave, valor in (entidad.get("attributes") or {}).items():
        detalles.append(f"{clave}: {valor}")
    return f"{entidad.get('text', '')} ({'; '.join(d for d in detalles if d)})"


# ---------------------------------------------------------------------------
# 2. Escribir los ficheros
# ---------------------------------------------------------------------------
def escribir_textos(ruta_html: Path, notas: list[dict], dialogos: dict, predicciones: dict) -> None:
    """textos.html: por cada consulta, su diálogo y sus notas, para leer en el navegador.

    html.escape (de serie) convierte <, > y & en texto seguro para una página web.
    `white-space: pre-wrap` respeta los saltos de línea originales.
    """
    bloques = []
    for consulta in dict.fromkeys(n["consulta"] for n in notas):
        de_la_consulta = [n for n in notas if n["consulta"] == consulta]
        dialogo = dialogos[de_la_consulta[0]["file"]]
        partes = [f"<h2>Consulta {consulta}</h2>",
                  "<details open><summary>Diálogo</summary>",
                  f"<div class='texto dialogo'>{html.escape(dialogo)}</div></details>"]
        for nota in de_la_consulta:
            partes.append(f"<h3>Nota {nota['codigo']}</h3>")
            partes.append(f"<div class='texto nota'>{html.escape(predicciones[nota['codigo']])}</div>")
        bloques.append("<section>" + "\n".join(partes) + "</section>")
    estilo = ("body{font-family:system-ui,sans-serif;max-width:980px;margin:2rem auto;padding:0 1rem;"
              "color:#191919}section{border-top:2px solid #ccc;margin-top:2rem}"
              ".texto{white-space:pre-wrap;font-size:14px;line-height:1.5;padding:.8rem;border-radius:6px}"
              ".dialogo{background:#f4f4f4;max-height:28rem;overflow:auto}.nota{background:#eef5fd}"
              "summary{cursor:pointer;font-weight:600;margin:.5rem 0}")
    pagina = (f"<!DOCTYPE html><html lang='es'><head><meta charset='utf-8'><title>Textos para anotar"
              f"</title><style>{estilo}</style></head><body><h1>Textos para anotar</h1>"
              f"<p>{len(notas)} notas de {len(bloques)} consultas. Las notas de una misma consulta "
              f"comparten diálogo. Puntúa en tu hoja (<code>hoja_X.xlsx</code>).</p>"
              + "\n".join(bloques) + "</body></html>")
    ruta_html.write_text(pagina, encoding="utf-8")


def texto_instrucciones(cfg: dict, anotador: str) -> list[str]:
    """Líneas de la pestaña Instrucciones (criterios y guía de gravedad, los mismos del juez)."""
    criterios = cfg["judge_prompts"]["geval"]["criterios"]
    estados = cfg["annotation"]["estados"]
    lineas = [
        f"Hoja del anotador {anotador}. Rellénala SIN hablar con el otro anotador y sin abrir clave_*.csv.",
        "Los textos se leen en textos.html (ábrelo en el navegador).",
        "",
        "PESTAÑA G-Eval: puntúa cada nota de 1 (muy mala) a 5 (excelente) en cada criterio,",
        "comparándola con el DIÁLOGO (no hay nota de referencia). Usa los desplegables.",
        "Si dudas, marca la columna 'duda' y explica en 'comentario'. No cambies las columnas grises.",
        "",
    ]
    for identificador, criterio in criterios.items():
        lineas.append(f"{identificador} ({criterio['nombre']}): {' '.join(criterio['descripcion'].split())}")
    lineas += [
        "",
        "PESTAÑA Entidades: cada fila es un dato de la nota generada. Mira si el DIÁLOGO lo dice:",
        f"  {estados['supported']}: el diálogo lo dice con el mismo sentido (sinónimos valen)",
        f"  {estados['inferred']}: no lo dice literalmente, pero se deduce de forma directa y sin duda",
        f"  {estados['contradicted']}: el diálogo dice algo incompatible (negación al revés, otra dosis, otro lado...)",
        f"  {estados['not_found']}: el diálogo no lo menciona",
        "Si es contradicha o no encontrada, indica la gravedad con la guía siguiente.",
        "'NEGADA' en la entidad significa que la nota la da como ausente o descartada.",
        "",
        "GUÍA DE GRAVEDAD (la misma que usa el juez):",
    ]
    lineas += cfg["judge_prompts"]["entidades"]["guia_gravedad"].splitlines()
    return lineas


def escribir_hoja(ruta_xlsx: Path, anotador: str, notas: list[dict], entidades: list[dict],
                  cfg: dict) -> None:
    """Crea la hoja de un anotador con openpyxl (librería de Excel; viene en Colab).

    - Workbook() crea un libro; .create_sheet(nombre) añade una pestaña; .append(fila)
      escribe una fila al final.
    - DataValidation(type="list", formula1='"1,2,3"') crea un desplegable que solo
      deja elegir esos valores; .add("C2:C28") lo aplica a ese rango de celdas.
    - PatternFill pinta el fondo (gris = no tocar); Font(bold=True) = negrita.
    - freeze_panes = "B2" deja fija la primera fila y la primera columna al desplazarse.
    """
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    gris = PatternFill("solid", fgColor="EEEEEE")
    negrita = Font(bold=True)
    libro = Workbook()

    instrucciones = libro.active
    instrucciones.title = "Instrucciones"
    for linea in texto_instrucciones(cfg, anotador):
        instrucciones.append([linea])
    instrucciones.column_dimensions["A"].width = 140

    criterios = list(cfg["judge_prompts"]["geval"]["criterios"])
    geval = libro.create_sheet(HOJA_GEVAL)
    geval.append(["codigo", "consulta"] + criterios + ["duda", "comentario"])
    for nota in notas:
        geval.append([nota["codigo"], nota["consulta"]] + [None] * len(criterios) + [None, None])
    _formatear(geval, n_fijas=2, gris=gris, negrita=negrita)
    ultima = len(notas) + 1
    escala = DataValidation(type="list", formula1='"' + ",".join(map(str, ESCALA)) + '"', allow_blank=True)
    duda = DataValidation(type="list", formula1='"sí"', allow_blank=True)
    geval.add_data_validation(escala)
    geval.add_data_validation(duda)
    for columna in range(3, 3 + len(criterios)):
        letra = geval.cell(row=1, column=columna).column_letter
        escala.add(f"{letra}2:{letra}{ultima}")
        geval.column_dimensions[letra].width = 14
    letra_duda = geval.cell(row=1, column=3 + len(criterios)).column_letter
    duda.add(f"{letra_duda}2:{letra_duda}{ultima}")
    geval.column_dimensions[geval.cell(row=1, column=4 + len(criterios)).column_letter].width = 60

    hoja_ent = libro.create_sheet(HOJA_ENTIDADES)
    hoja_ent.append(["id", "nota", "consulta", "entidad", "estado", "gravedad", "duda", "comentario"])
    for entidad in entidades:
        hoja_ent.append([entidad["id"], entidad["codigo"], entidad["consulta"], entidad["texto"],
                         None, None, None, None])
    _formatear(hoja_ent, n_fijas=4, gris=gris, negrita=negrita)
    hoja_ent.column_dimensions["D"].width = 70
    for columna in "EFG":
        hoja_ent.column_dimensions[columna].width = 15
    hoja_ent.column_dimensions["H"].width = 50
    for fila in hoja_ent.iter_rows(min_row=2, min_col=4, max_col=4):
        fila[0].alignment = Alignment(wrap_text=True, vertical="top")
    ultima = len(entidades) + 1
    estados = DataValidation(type="list", allow_blank=True,
                             formula1='"' + ",".join(cfg["annotation"]["estados"].values()) + '"')
    gravedades = DataValidation(type="list", allow_blank=True,
                                formula1='"' + ",".join(cfg["annotation"]["gravedades"].values()) + '"')
    duda_ent = DataValidation(type="list", formula1='"sí"', allow_blank=True)
    for validacion, letra in ((estados, "E"), (gravedades, "F"), (duda_ent, "G")):
        hoja_ent.add_data_validation(validacion)
        validacion.add(f"{letra}2:{letra}{max(ultima, 2)}")

    libro.save(ruta_xlsx)


def _formatear(hoja, n_fijas: int, gris, negrita) -> None:
    """Cabecera en negrita, columnas fijas en gris y paneles inmovilizados."""
    for celda in hoja[1]:
        celda.font = negrita
    for fila in hoja.iter_rows(min_row=2, max_col=n_fijas):
        for celda in fila:
            celda.fill = gris
    hoja.freeze_panes = hoja.cell(row=2, column=n_fijas + 1)


# ---------------------------------------------------------------------------
# 3. Preparar la anotación
# ---------------------------------------------------------------------------
def preparar_anotacion(cfg: dict, split: str = "test1", experimentos: list[str] | None = None) -> Path:
    """Elige la muestra y crea la carpeta de anotación. Devuelve la carpeta.

    Necesita, para cada experimento, una ejecución completa del split con la métrica
    `entities` calculada (de ella salen las entidades a anotar y lo que dijo el juez).
    `experimentos` = None -> los de annotation.yaml (para probar con menos, p. ej. en valid).
    """
    opciones = cfg["annotation"]
    experimentos = experimentos or opciones["experimentos"]
    semilla = cfg["project"]["semilla"]
    if len(experimentos) % opciones["sistemas_por_consulta"]:
        raise ValueError(f"{len(experimentos)} experimentos no se pueden repartir de "
                         f"{opciones['sistemas_por_consulta']} en {opciones['sistemas_por_consulta']}.")

    consultas = {c.file: c for c in cargar_split(cfg, split)}
    elegidas = elegir_ejecuciones(listar_ejecuciones(cfg), split, len(consultas))
    faltan = [e for e in experimentos if e not in elegidas]
    if faltan:
        raise ValueError(f"Sin ejecución completa de {split}: {', '.join(faltan)}. Genera esas notas antes.")

    por_subconjunto = {s: [f for f, c in consultas.items() if c.subset == s]
                       for s in cfg["project"]["subconjuntos"]}
    notas = poner_codigos(elegir_notas(por_subconjunto, experimentos, opciones["sistemas_por_consulta"],
                                       semilla, opciones.get("consultas_por_subconjunto")), semilla)
    for nota in notas:
        nota["run_id"] = elegidas[nota["experimento"]]

    # Textos de las notas generadas.
    predicciones = {}
    for nota in notas:
        registros = leer_predicciones(ruta(cfg, "predicciones") / nota["run_id"])
        predicciones[nota["codigo"]] = next(r["pred"] for r in registros if r["file"] == nota["file"])

    # Entidades: las que el juez extrajo de la nota generada y su veredicto frente al diálogo.
    analisis = {}
    for nota in notas:
        try:
            detalles = leer_detalles(cfg, nota["run_id"], "entities")
        except FileNotFoundError:
            raise FileNotFoundError(f"{nota['experimento']}: falta la métrica entities de {nota['run_id']}. "
                                    "Calcúlala antes (notebook 04).") from None
        linea = next((d for d in detalles if d["file"] == nota["file"] and d["bloque"] == NOTA_COMPLETA), None)
        detalle = (linea or {}).get("detalle") or {}
        if detalle.get("e_gen") and detalle.get("v_gen_dialogo"):
            analisis[nota["codigo"]] = detalle
    validas = [n for n in notas if n["codigo"] in analisis]
    # priorizar_errores_juez (annotation.yaml): muestra enriquecida con errores del juez.
    priorizar = opciones.get("priorizar_errores_juez", False)
    estados_error = ("contradicted", "not_found")
    # {código de nota: nº de entidades que el juez marcó como error}, solo las que tienen alguno.
    con_error = {}
    for codigo, detalle in analisis.items():
        n_errores = sum(v.get("status") in estados_error for v in detalle["v_gen_dialogo"])
        if n_errores:
            con_error[codigo] = n_errores
    con_entidades = set(elegir_notas_entidades(validas, min(opciones["notas_entidades"], len(validas)), semilla,
                                               preferidas=con_error if priorizar else None))

    entidades = []
    for nota in notas:
        nota["entidades"] = nota["codigo"] in con_entidades
        if not nota["entidades"]:
            continue
        detalle = analisis[nota["codigo"]]
        semilla_nota = semilla + int(nota["codigo"][1:])
        if priorizar:
            indices = elegir_indices_con_errores(detalle["v_gen_dialogo"], opciones["entidades_por_nota"],
                                                 semilla_nota, estados_error)
        else:
            indices = elegir_indices(len(detalle["e_gen"]), opciones["entidades_por_nota"], semilla_nota)
        for numero, indice in enumerate(indices, start=1):
            veredicto = detalle["v_gen_dialogo"][indice]
            entidades.append({
                "id": f"{nota['codigo']}-{numero:02d}", "codigo": nota["codigo"], "consulta": nota["consulta"],
                "indice_juez": indice, "texto": describir_entidad(detalle["e_gen"][indice]),
                "estado_juez": opciones["estados"].get(veredicto.get("status"), ""),
                "gravedad_juez": opciones["gravedades"].get(veredicto.get("severity") or "", ""),
            })

    carpeta = ruta(cfg, "anotaciones") / f"{split}__{crear_stamp()}"
    carpeta.mkdir(parents=True, exist_ok=False)
    escribir_textos(carpeta / "textos.html", notas, {f: c.src for f, c in consultas.items()}, predicciones)
    for anotador in opciones["anotadores"]:
        escribir_hoja(carpeta / nombre_hoja(anotador), anotador, notas, entidades, cfg)
    guardar_csv(carpeta / "clave_notas.csv",
                [{k: n[k] for k in ("codigo", "consulta", "experimento", "run_id", "file", "subset", "entidades")}
                 for n in notas])
    guardar_csv(carpeta / "clave_entidades.csv",
                [{k: e[k] for k in ("id", "codigo", "indice_juez", "estado_juez", "gravedad_juez")}
                 for e in entidades])
    with open(carpeta / "meta.json", "w", encoding="utf-8") as f:
        json.dump({"split": split, "fecha": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   "semilla": semilla, "ejecuciones": {e: elegidas[e] for e in experimentos},
                   "opciones": opciones}, f, indent=2, ensure_ascii=False)

    print(f"Muestra de {split}: {len(notas)} notas de {len({n['consulta'] for n in notas})} consultas; "
          f"entidades en {len(con_entidades)} notas ({len(entidades)} filas por anotador).")
    print(f"Carpeta: {carpeta}")
    return carpeta


# ---------------------------------------------------------------------------
# 4. Leer las hojas rellenadas
# ---------------------------------------------------------------------------
def ultima_carpeta_anotacion(cfg: dict, split: str) -> Path:
    """La carpeta de anotación más reciente del split (annotations/<split>__<fecha>)."""
    base = ruta(cfg, "anotaciones")
    candidatas = sorted(base.glob(f"{split}__*")) if base.exists() else []
    if not candidatas:
        raise FileNotFoundError(f"No hay anotaciones de '{split}' en {base}. Ejecuta antes preparar_anotacion.")
    return candidatas[-1]


def _limpio(valor) -> str:
    """Texto de una celda sin espacios sobrantes ('' si está vacía)."""
    return "" if valor is None else str(valor).strip()


def leer_hoja(ruta_xlsx: Path, cfg: dict) -> dict:
    """Lee la hoja rellenada de un anotador.

    load_workbook(..., data_only=True) (de openpyxl) abre el Excel y da los valores
    (no las fórmulas). Devuelve:
        {"geval": {codigo: {criterio: 1–5 o None}},
         "entidades": {id: {"estado", "gravedad"}},
         "problemas": [textos]}   celdas vacías o valores no válidos
    """
    from openpyxl import load_workbook

    criterios = list(cfg["judge_prompts"]["geval"]["criterios"])
    estados_validos = set(cfg["annotation"]["estados"].values())
    gravedades_validas = set(cfg["annotation"]["gravedades"].values())
    errores = {cfg["annotation"]["estados"]["contradicted"], cfg["annotation"]["estados"]["not_found"]}
    libro = load_workbook(ruta_xlsx, data_only=True)
    problemas, geval, entidades = [], {}, {}

    filas = list(libro[HOJA_GEVAL].iter_rows(values_only=True))
    cabecera = [_limpio(c) for c in filas[0]]
    for fila in filas[1:]:
        datos = dict(zip(cabecera, fila))
        codigo = _limpio(datos.get("codigo"))
        if not codigo:
            continue
        geval[codigo] = {}
        for criterio in criterios:
            texto = _limpio(datos.get(criterio))
            numero = a_numero(texto)
            if numero is None or numero not in ESCALA:
                problemas.append(f"{HOJA_GEVAL} {codigo} {criterio}: {texto or 'vacía'}")
                geval[codigo][criterio] = None
            else:
                geval[codigo][criterio] = int(numero)

    filas = list(libro[HOJA_ENTIDADES].iter_rows(values_only=True))
    cabecera = [_limpio(c) for c in filas[0]]
    for fila in filas[1:]:
        datos = dict(zip(cabecera, fila))
        identificador = _limpio(datos.get("id"))
        if not identificador:
            continue
        estado, gravedad = _limpio(datos.get("estado")).lower(), _limpio(datos.get("gravedad")).lower()
        if estado not in estados_validos:
            problemas.append(f"{HOJA_ENTIDADES} {identificador} estado: {estado or 'vacía'}")
            estado = None
        if estado in errores and gravedad not in gravedades_validas:
            problemas.append(f"{HOJA_ENTIDADES} {identificador} gravedad: {gravedad or 'vacía'}")
        entidades[identificador] = {"estado": estado,
                                    "gravedad": gravedad if estado in errores and gravedad in gravedades_validas else None}
    return {"geval": geval, "entidades": entidades, "problemas": problemas}


# ---------------------------------------------------------------------------
# 5. T6: acuerdo y validación de las métricas
# ---------------------------------------------------------------------------
def media_lista(valores: list) -> float | None:
    """Media de los valores que no son None (None si no queda ninguno)."""
    validos = [v for v in valores if v is not None]
    return sum(validos) / len(validos) if validos else None


def fila_t6(seccion: str, metrica: str, submetrica: str, referencia: str, **resultados) -> dict:
    """Una fila de T6 con todas las columnas (vacías las que no aplican)."""
    fila = {"seccion": seccion, "metrica": metrica, "submetrica": submetrica, "referencia_humana": referencia}
    for clave in ("n", "rho", "p", "ic_inf", "ic_sup", "kappa", "kappa_ponderada", "acuerdo"):
        fila[clave] = resultados.get(clave)
    return fila


def matriz_confusion(filas_de: list, columnas_de: list, categorias: list[str], nombre: str) -> list[dict]:
    """Matriz de confusión como filas de CSV: una fila por categoría de `filas_de`."""
    matriz = []
    for categoria_fila in categorias:
        fila = {"comparacion": nombre, "fila": categoria_fila}
        for categoria_columna in categorias:
            fila[categoria_columna] = sum(1 for a, b in zip(filas_de, columnas_de)
                                          if a == categoria_fila and b == categoria_columna)
        matriz.append(fila)
    return matriz


def calcular_t6(cfg: dict, split: str = "test1", carpeta: Path | None = None) -> Path:
    """Lee las dos hojas y escribe T6.csv y T6_confusion.csv. Devuelve la ruta de T6.csv.

    Si alguna hoja tiene celdas vacías o valores no válidos, lo imprime y sigue con lo que
    hay (esas parejas se quitan del cálculo); n en cada fila dice cuántas entraron.
    """
    opciones = cfg["annotation"]
    carpeta = Path(carpeta) if carpeta else ultima_carpeta_anotacion(cfg, split)
    anotador_1, anotador_2 = opciones["anotadores"]
    hojas = {}
    for anotador in (anotador_1, anotador_2):
        hojas[anotador] = leer_hoja(carpeta / nombre_hoja(anotador), cfg)
        problemas = hojas[anotador]["problemas"]
        print(f"Hoja {anotador}: {len(problemas)} celdas vacías o no válidas")
        for problema in problemas[:20]:
            print("   ", problema)
        if len(problemas) > 20:
            print(f"    ... y {len(problemas) - 20} más")

    with open(carpeta / "clave_notas.csv", encoding="utf-8", newline="") as f:
        notas = list(csv.DictReader(f))
    with open(carpeta / "clave_entidades.csv", encoding="utf-8", newline="") as f:
        clave_entidades = list(csv.DictReader(f))
    criterios = list(cfg["judge_prompts"]["geval"]["criterios"])
    codigos = [n["codigo"] for n in notas]
    filas = []

    # --- Valoración humana por nota: cada anotador y la media de los dos ---
    def humano(anotador: str, codigo: str, criterio: str):
        puntos = hojas[anotador]["geval"].get(codigo, {})
        if criterio == "media":
            valores = [puntos.get(c) for c in criterios]
            return media_lista(valores) if all(v is not None for v in valores) else None
        return puntos.get(criterio)

    def media_humana(codigo: str, criterio: str):
        valores = [humano(anotador_1, codigo, criterio), humano(anotador_2, codigo, criterio)]
        return media_lista(valores) if all(v is not None for v in valores) else None

    # --- 1. Acuerdo entre anotadores ---
    for criterio in criterios:
        uno = [humano(anotador_1, c, criterio) for c in codigos]
        dos = [humano(anotador_2, c, criterio) for c in codigos]
        normal, ponderada, rho = kappa_cohen(uno, dos), kappa_ponderada(uno, dos, ESCALA), spearman(uno, dos)
        filas.append(fila_t6("acuerdo_anotadores", "humano", criterio, f"{anotador_1}-{anotador_2}",
                             n=normal["n"], kappa=normal["kappa"], kappa_ponderada=ponderada["kappa"],
                             acuerdo=normal["acuerdo"], rho=rho["rho"], p=rho["p"]))
    rho = spearman([humano(anotador_1, c, "media") for c in codigos], [humano(anotador_2, c, "media") for c in codigos])
    filas.append(fila_t6("acuerdo_anotadores", "humano", "media", f"{anotador_1}-{anotador_2}", **rho))

    ids = [e["id"] for e in clave_entidades]
    errores = {opciones["estados"]["contradicted"], opciones["estados"]["not_found"]}

    def estado(anotador_o_juez: str, identificador: str):
        if anotador_o_juez == "juez":
            return next(e["estado_juez"] for e in clave_entidades if e["id"] == identificador) or None
        return hojas[anotador_o_juez]["entidades"].get(identificador, {}).get("estado")

    def gravedad(anotador_o_juez: str, identificador: str):
        if anotador_o_juez == "juez":
            return next(e["gravedad_juez"] for e in clave_entidades if e["id"] == identificador) or None
        return hojas[anotador_o_juez]["entidades"].get(identificador, {}).get("gravedad")

    def binario(valor):
        return None if valor is None else ("error" if valor in errores else "correcta")

    confusiones = []
    categorias = list(opciones["estados"].values())
    parejas = [(anotador_1, anotador_2, "acuerdo_anotadores"), ("juez", anotador_1, "juez_vs_humanos"),
               ("juez", anotador_2, "juez_vs_humanos")]
    if ids:
        for primero, segundo, seccion in parejas:
            nombre = f"{primero}-{segundo}"
            uno, dos = [estado(primero, i) for i in ids], [estado(segundo, i) for i in ids]
            resultado = kappa_cohen(uno, dos)
            filas.append(fila_t6(seccion, "entidades", "estado", nombre, n=resultado["n"],
                                 kappa=resultado["kappa"], acuerdo=resultado["acuerdo"]))
            resultado = kappa_cohen([binario(v) for v in uno], [binario(v) for v in dos])
            filas.append(fila_t6(seccion, "entidades", "estado_binario", nombre, n=resultado["n"],
                                 kappa=resultado["kappa"], acuerdo=resultado["acuerdo"]))
            # Gravedad: solo en las entidades que los dos consideran error.
            ambos_error = [i for i in ids if estado(primero, i) in errores and estado(segundo, i) in errores]
            resultado = kappa_cohen([gravedad(primero, i) for i in ambos_error],
                                    [gravedad(segundo, i) for i in ambos_error])
            filas.append(fila_t6(seccion, "entidades", "gravedad", nombre, n=resultado["n"],
                                 kappa=resultado["kappa"], acuerdo=resultado["acuerdo"]))
            confusiones += matriz_confusion(uno, dos, categorias, nombre)

    # --- 2. Juez (G-Eval) frente a la media humana ---
    automaticas = {}   # (codigo, "metrica.submetrica") -> valor
    # Las medidas de P5 y, siempre, los 5 criterios de G-Eval y su media (para comparar el
    # juez con los humanos criterio a criterio, estén o no en medidas_p5).
    # dict.fromkeys (de serie) quita repetidas y conserva el orden.
    medidas_a_cargar = list(dict.fromkeys(opciones["medidas_p5"]
                                          + [f"geval.{c}" for c in criterios] + ["geval.media"]))
    for nota in notas:
        for medida in medidas_a_cargar:
            metrica, submetrica = medida.split(".", 1)
            try:
                por_nota = leer_por_nota(cfg, nota["run_id"], metrica)
            except FileNotFoundError:
                continue
            fila_nota = next((f for f in por_nota if f["file"] == nota["file"] and f["bloque"] == NOTA_COMPLETA), None)
            if fila_nota is not None:
                automaticas[(nota["codigo"], medida)] = a_numero(fila_nota.get(submetrica))
    repeticiones, semilla = opciones["bootstrap_repeticiones"], cfg["project"]["semilla"]
    for criterio in criterios + ["media"]:
        resultado = spearman_con_intervalo([automaticas.get((c, f"geval.{criterio}")) for c in codigos],
                                           [media_humana(c, criterio) for c in codigos], repeticiones, semilla=semilla)
        filas.append(fila_t6("juez_vs_humanos", "geval", criterio, criterio, **resultado))

    # --- 3. Métricas automáticas frente a la valoración humana (P5) ---
    for referencia in opciones["referencias_humanas"]:
        humanos = [media_humana(c, referencia) for c in codigos]
        for medida in opciones["medidas_p5"]:
            metrica, submetrica = medida.split(".", 1)
            valores = [automaticas.get((c, medida)) for c in codigos]
            if all(v is None for v in valores):
                print(f"  AVISO: sin valores de {medida} (¿métrica sin calcular?)")
                continue
            resultado = spearman_con_intervalo(valores, humanos, repeticiones, semilla=semilla)
            filas.append(fila_t6("metricas_vs_humanos", metrica, submetrica, referencia, **resultado))

    guardar_csv(carpeta / "T6.csv", filas)
    if confusiones:
        guardar_csv(carpeta / "T6_confusion.csv", confusiones)
    print(f"T6 en: {carpeta / 'T6.csv'}")

    # Copia en la carpeta de tablas más reciente del split, para que el notebook 07 dibuje G5.
    base_tablas = ruta(cfg, "informes") / CARPETA_TABLAS
    tablas = sorted(base_tablas.glob(f"{split}__*")) if base_tablas.exists() else []
    if tablas:
        for nombre in ("T6.csv", "T6_confusion.csv"):
            if (carpeta / nombre).exists():
                (tablas[-1] / nombre).write_bytes((carpeta / nombre).read_bytes())
        print(f"Copiada también en: {tablas[-1]}")
    return carpeta / "T6.csv"


def resumen_t6(ruta_t6: Path) -> list[dict]:
    """T6 con los números redondeados, para mostrarla en el notebook."""
    with open(ruta_t6, encoding="utf-8", newline="") as f:
        filas = list(csv.DictReader(f))
    for fila in filas:
        for clave, valor in fila.items():
            numero = a_numero(valor)
            if numero is not None and clave != "n":
                fila[clave] = round(numero, 3)
    return sorted(filas, key=lambda f: (f["seccion"], f["referencia_humana"]))

