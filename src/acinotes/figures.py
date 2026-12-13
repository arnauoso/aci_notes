"""Gráficos G1–G7 y matriz resumen sistema × métrica (fase F7, sección 12).

Los gráficos NO calculan estadística nueva: leen las tablas que ya generó F6.

    reports/tablas/<split>__<fecha>/
        T1.csv  (media e intervalo del 95 % por experimento y medida)  ──┐
        T5.csv  (coste y latencia por experimento)                     ──┼─► generar_graficos
        T6.csv  (métricas frente a la valoración humana; solo tras F8) ──┘
                                                                            │
        graficos/G1_ejemplos.png (+ .pdf) … G7_latencia.png, matriz_resumen.png ◄┘

Qué experimentos entran en cada gráfico lo decide configs/stats.yaml (las comparaciones
de cada pregunta P1–P4), y cómo se dibujan, configs/figures.yaml (medidas, colores).
Si a un gráfico le faltan datos (p. ej. E7–E9 aún no generados en ese split), se dibuja
con lo que hay y se avisa; si no hay nada, no se crea y se avisa.

Librería: matplotlib (la de gráficos más usada en Python; viene instalada en Colab).
Se usa `Figure` directamente (en vez de `matplotlib.pyplot`) para que cada gráfico sea un
objeto independiente que se guarda y se cierra, sin que el notebook lo muestre dos veces.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

# Figure es la "hoja" de un gráfico; dentro tiene uno o varios Axes (paneles).
from matplotlib.figure import Figure
# LinearSegmentedColormap crea una escala de color continua a partir de unos pocos colores.
from matplotlib.colors import LinearSegmentedColormap

from acinotes.config import cargar_experimento, listar_experimentos, ruta
from acinotes.tables import CARPETA_TABLAS, a_numero, leer_tabla, orden_experimento

CARPETA_GRAFICOS = "graficos"

# Colores de texto y ejes (tinta principal y secundaria) y de la cuadrícula.
TINTA = "#191919"
TINTA_SECUNDARIA = "#666666"
CUADRICULA = "#e6e6e6"
# Forma del marcador por familia: segunda pista además del color (daltonismo, impresión en gris).
MARCADORES = {"base": "o", "thinking": "s", "lora": "D"}
MARCADOR_OTRO = "^"
# Escala azul de un solo tono (claro = peor, oscuro = mejor) para la matriz resumen.
ESCALA_MATRIZ = ["#eaf3fe", "#9dc8f7", "#338ced", "#1757ac", "#0e3d7e"]


# ---------------------------------------------------------------------------
# 1. Leer las tablas de F6
# ---------------------------------------------------------------------------
def ultima_carpeta_tablas(cfg: dict, split: str) -> Path:
    """La carpeta de tablas más reciente del split: reports/tablas/<split>__<fecha>/.

    El nombre termina en la fecha AAAAMMDDTHHMMZ, así que ordenar los nombres como texto
    ordena por fecha; max() (de serie) se queda con el último.
    """
    base = ruta(cfg, "informes") / CARPETA_TABLAS
    candidatas = [c for c in base.glob(f"{split}__*") if (c / "T1.csv").exists()] if base.exists() else []
    if not candidatas:
        raise FileNotFoundError(f"No hay tablas de '{split}' en {base}. Genera antes las tablas (notebook 06).")
    return max(candidatas, key=lambda c: c.name)


def leer_t1(carpeta: Path) -> dict:
    """T1 como diccionario {(experimento, "metrica.submetrica"): {"media", "ic_inf", "ic_sup", "n"}}.

    Los CSV guardan todo como texto: a_numero (tables.py) lo pasa a número o None si está vacío.
    """
    resultado = {}
    for fila in leer_tabla(carpeta, "T1"):
        medida = f"{fila['metrica']}.{fila['submetrica']}"
        resultado[(fila["experimento"], medida)] = {
            clave: a_numero(fila[clave]) for clave in ("media", "ic_inf", "ic_sup", "n")
        }
    return resultado


def leer_t5(carpeta: Path) -> dict:
    """T5 como {experimento: {columna: número o None}}. Las columnas de texto se quedan igual."""
    resultado = {}
    for fila in leer_tabla(carpeta, "T5"):
        convertida = {}
        for clave, valor in fila.items():
            numero = a_numero(valor)
            convertida[clave] = numero if numero is not None or valor == "" else valor
        resultado[fila["experimento"]] = convertida
    return resultado


def valor(t1: dict, experimento: str, medida: str) -> dict | None:
    """Media e intervalo de una medida, o None si no está o no tiene media."""
    dato = t1.get((experimento, medida))
    return dato if dato and dato["media"] is not None else None


# ---------------------------------------------------------------------------
# 2. Quién es cada experimento: familia, color, marcador y nombre
# ---------------------------------------------------------------------------
def familia(experimento: dict, cfg_fig: dict) -> str:
    """Familia de un experimento (su configuración de configs/experiments/E*.yaml).

    Orden de la decisión: con LoRA -> "lora"; con thinking -> "thinking"; si el modelo tiene
    color propio en figures.yaml (un modelo grande) -> su alias; si no -> "base".
    """
    if experimento.get("lora"):
        return "lora"
    if experimento.get("modo") == "think":
        return "thinking"
    if experimento["modelo"] in cfg_fig["colores"]:
        return experimento["modelo"]
    return "base"


def nombre_familia(experimento: dict, cfg_fig: dict) -> str:
    """Nombre legible para la leyenda: "<modelo>", "<modelo> con thinking" o "<modelo> + LoRA"."""
    nombre = cfg_fig.get("nombres_modelos", {}).get(experimento["modelo"], experimento["modelo"])
    tipo = familia(experimento, cfg_fig)
    if tipo == "lora":
        return f"{nombre} + LoRA"
    if tipo == "thinking":
        return f"{nombre} con thinking"
    return nombre


def info_experimentos(cfg: dict) -> dict:
    """{id: {"k", "estrategia", "familia", "nombre", "color", "marcador"}} de todos los experimentos."""
    cfg_fig = cfg["figures"]
    info = {}
    for identificador in listar_experimentos(cfg):
        experimento = cargar_experimento(identificador, cfg)
        tipo = familia(experimento, cfg_fig)
        info[identificador] = {
            "k": experimento["k"],
            "estrategia": experimento["estrategia"],
            "familia": tipo,
            "nombre": nombre_familia(experimento, cfg_fig),
            # .get(clave, por_defecto) (de serie): el color de la familia o el de "otro".
            "color": cfg_fig["colores"].get(tipo, cfg_fig["colores"].get("otro", TINTA_SECUNDARIA)),
            "marcador": MARCADORES.get(tipo, MARCADOR_OTRO),
        }
    return info


def experimentos_de(cfg: dict, pregunta: str) -> list[str]:
    """Experimentos que aparecen en las comparaciones de una pregunta (stats.yaml), ordenados.

    dict.fromkeys(...) quita repetidos conservando el orden (truco de serie de Python).
    """
    ids = dict.fromkeys(lado for c in cfg["stats"]["comparaciones"] if c.get("pregunta") == pregunta
                        for lado in (c["a"], c["b"]))
    return sorted(ids, key=orden_experimento)


# ---------------------------------------------------------------------------
# 3. Piezas de dibujo comunes
# ---------------------------------------------------------------------------
def etiqueta_eje(medida_cfg: dict) -> str:
    """Etiqueta del eje Y con el sentido de "mejor": ↑ (más es mejor), ↓ (menos), → 1 (ideal 1)."""
    if medida_cfg.get("mejor") is None:          # medida descriptiva (p. ej. tokens): sin flecha
        return medida_cfg["etiqueta"]
    flecha = {"alto": "↑ mejor", "bajo": "↓ mejor", "uno": "ideal = 1"}[medida_cfg["mejor"]]
    return f"{medida_cfg['etiqueta']}  ({flecha})"


def estilo_panel(ax, titulo: str | None = None) -> None:
    """Aspecto común: sin marco arriba ni a la derecha, cuadrícula suave, texto gris."""
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    for lado in ("left", "bottom"):
        ax.spines[lado].set_color(TINTA_SECUNDARIA)
    ax.tick_params(colors=TINTA_SECUNDARIA, labelsize=9)
    ax.yaxis.grid(True, color=CUADRICULA, linewidth=0.8)
    ax.set_axisbelow(True)                       # la cuadrícula, detrás de las marcas
    if titulo:
        ax.set_title(titulo, fontsize=10, color=TINTA, loc="left")


def nueva_figura(n_paneles: int, titulo: str, subtitulo: str, alto: float = 3.6,
                 columnas: int | None = None, ancho_panel: float = 3.9) -> tuple[Figure, list]:
    """Crea una figura con `n_paneles` paneles en una fila (o en `columnas` columnas).

    Figure(figsize=(ancho, alto)) mide en pulgadas. subplots(...) crea la rejilla de paneles;
    squeeze=False hace que siempre devuelva una tabla 2D, y .flatten() la pasa a una lista.
    """
    columnas = columnas or n_paneles
    filas = math.ceil(n_paneles / columnas)
    figura = Figure(figsize=(ancho_panel * columnas, alto * filas + 0.9), layout="constrained")
    paneles = list(figura.subplots(filas, columnas, squeeze=False).flatten())
    for sobrante in paneles[n_paneles:]:         # paneles vacíos de la última fila
        sobrante.set_visible(False)
    figura.suptitle(f"{titulo}\n{subtitulo}", x=0.01, ha="left", fontsize=11, color=TINTA)
    return figura, paneles[:n_paneles]


def barra_error(dato: dict) -> list[list[float]] | None:
    """Distancia de la media a cada extremo del intervalo, como la pide matplotlib: [[abajo], [arriba]].

    None si no hay intervalo (p. ej. latencia o coste de T5): así no se dibuja ninguna barra.
    """
    if dato.get("ic_inf") is None or dato.get("ic_sup") is None:
        return None
    return [[max(dato["media"] - dato["ic_inf"], 0.0)], [max(dato["ic_sup"] - dato["media"], 0.0)]]


def leyenda(figura: Figure, entradas: dict) -> None:
    """Leyenda única debajo de la figura. entradas = {nombre: (color, marcador)}."""
    from matplotlib.lines import Line2D   # Line2D: una "muestra" de línea/marcador para la leyenda

    if len(entradas) < 2:                 # con una sola serie la leyenda sobra
        return
    muestras = [Line2D([], [], color=color, marker=marcador, linestyle="", markersize=8)
                for color, marcador in entradas.values()]
    figura.legend(muestras, list(entradas), loc="outside lower center", ncols=len(entradas),
                  frameon=False, fontsize=9, labelcolor=TINTA)


def barras_por_estrategia(ax, info: dict, ids: list[str], obtener) -> dict:
    """Barras agrupadas: en el eje X cada estrategia (k = 0, 1, 3) y una barra por familia.

    `obtener(id)` devuelve {"media", "ic_inf", "ic_sup"} o None. Cada barra lleva el id del
    experimento encima (etiqueta directa) y su intervalo como barra de error.
    Devuelve las familias dibujadas, para la leyenda.
    """
    ks = sorted({info[i]["k"] for i in ids})
    familias = list(dict.fromkeys(info[i]["nombre"] for i in ids))
    ancho = 0.8 / len(familias)
    dibujadas = {}
    for posicion_k, k in enumerate(ks):
        for posicion_f, nombre in enumerate(familias):
            candidatos = [i for i in ids if info[i]["k"] == k and info[i]["nombre"] == nombre]
            dato = obtener(candidatos[0]) if candidatos else None
            if dato is None:
                continue
            x = posicion_k - 0.4 + ancho * (posicion_f + 0.5)
            ax.bar(x, dato["media"], width=ancho * 0.92, color=info[candidatos[0]]["color"],
                   yerr=barra_error(dato), ecolor=TINTA_SECUNDARIA, capsize=3, error_kw={"linewidth": 1})
            ax.annotate(candidatos[0], (x, dato.get("ic_sup") or dato["media"]), xytext=(0, 3),
                        textcoords="offset points", ha="center", fontsize=8, color=TINTA)
            dibujadas[nombre] = (info[candidatos[0]]["color"], info[candidatos[0]]["marcador"])
    estrategias = {info[i]["k"]: info[i]["estrategia"] for i in ids}
    ax.set_xticks(range(len(ks)), [f"{estrategias[k]}\n(k = {k})" for k in ks])
    return dibujadas


# Posiciones de prueba para una etiqueta, en puntos respecto al marcador: (dx, dy, alineación
# horizontal, alineación vertical). Se prueban en orden y se usa la primera que no pisa nada.
POSICIONES_ETIQUETA = [
    (8, 0, "left", "center"), (-8, 0, "right", "center"), (0, 9, "center", "bottom"),
    (0, -9, "center", "top"), (7, 7, "left", "bottom"), (7, -7, "left", "top"),
    (-7, 7, "right", "bottom"), (-7, -7, "right", "top"),
]
# Si ninguna cabe: más lejos, unida al punto con una línea fina.
POSICIONES_LEJANAS = [(22, 12), (22, -12), (-22, 12), (-22, -12), (0, 22), (0, -22), (30, 0), (-30, 0)]


def pedir_etiqueta(ax, x: float, y: float, texto: str, dato: dict | None = None) -> None:
    """Apunta que el punto (x, y) lleva la etiqueta `texto`; se coloca al guardar.

    Se guarda en una lista dentro del propio panel (ax.etiquetas_pendientes): un objeto de
    Python admite atributos nuevos. `dato` (con ic_inf, ic_sup) sirve para no tapar la barra
    de error. Se colocan todas a la vez en colocar_etiquetas, cuando ya se sabe dónde cae cada
    cosa en la imagen.
    """
    if not hasattr(ax, "etiquetas_pendientes"):
        ax.etiquetas_pendientes = []
    ax.etiquetas_pendientes.append((x, y, texto, dato or {}))


def pedir_linea(ax, xs: list[float], ys: list[float]) -> None:
    """Apunta una línea dibujada (xs, ys) para que las etiquetas no se pongan encima."""
    if not hasattr(ax, "lineas_ocupadas"):
        ax.lineas_ocupadas = []
    ax.lineas_ocupadas.append((list(xs), list(ys)))


def colocar_etiquetas(figura: Figure) -> None:
    """Coloca las etiquetas pedidas sin que se pisen entre sí ni tapen puntos o barras de error.

    Cómo:
    1. FigureCanvasAgg (de matplotlib) "dibuja" la figura en memoria; así se sabe en qué
       píxel cae cada punto (ax.transData.transform pasa de datos a píxeles).
    2. Para cada etiqueta se prueban las posiciones de POSICIONES_ETIQUETA. Cada intento se
       dibuja con ax.annotate y se mide su caja con get_window_extent; si choca con algo
       ya ocupado (.overlaps), se borra (.remove()) y se prueba la siguiente.
    3. Si ninguna cabe, se pone más lejos con una línea fina hasta el punto.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.transforms import Bbox

    FigureCanvasAgg(figura)
    figura.canvas.draw()
    pintor = figura.canvas.get_renderer()
    for ax in figura.axes:
        pendientes = getattr(ax, "etiquetas_pendientes", [])
        if not pendientes:
            continue
        ocupado = []
        for x, y, _, dato in pendientes:            # los marcadores y sus barras de error
            px, py = ax.transData.transform((x, y))
            ocupado.append(Bbox.from_extents(px - 6, py - 6, px + 6, py + 6))
            if dato.get("ic_inf") is not None and dato.get("ic_sup") is not None:
                _, abajo = ax.transData.transform((x, dato["ic_inf"]))
                _, arriba = ax.transData.transform((x, dato["ic_sup"]))
                ocupado.append(Bbox.from_extents(px - 5, min(abajo, arriba), px + 5, max(abajo, arriba)))
        # Las líneas que unen puntos (G1): cajitas a lo largo de cada tramo, cada ~4 píxeles.
        for xs, ys in getattr(ax, "lineas_ocupadas", []):
            puntos = [ax.transData.transform(punto) for punto in zip(xs, ys)]
            for (x0, y0), (x1, y1) in zip(puntos, puntos[1:]):
                pasos = max(int(((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5 / 4), 1)
                for paso in range(pasos + 1):
                    t = paso / pasos
                    px, py = x0 + t * (x1 - x0), y0 + t * (y1 - y0)
                    ocupado.append(Bbox.from_extents(px - 2, py - 2, px + 2, py + 2))
        caja_panel = ax.get_window_extent(pintor)
        for x, y, texto, _ in pendientes:
            colocada = None
            for dx, dy, ha, va in POSICIONES_ETIQUETA:
                nota = ax.annotate(texto, (x, y), xytext=(dx, dy), textcoords="offset points",
                                   ha=ha, va=va, fontsize=8, color=TINTA)
                caja = nota.get_window_extent(pintor).expanded(1.08, 1.15)
                dentro = caja_panel.contains(caja.x0, caja.y0) and caja_panel.contains(caja.x1, caja.y1)
                if dentro and not any(caja.overlaps(otra) for otra in ocupado):
                    colocada = caja
                    break
                nota.remove()
            if colocada is None:
                mejor = None
                for dx, dy in POSICIONES_LEJANAS:
                    nota = ax.annotate(texto, (x, y), xytext=(dx, dy), textcoords="offset points",
                                       ha="center", va="center", fontsize=8, color=TINTA,
                                       arrowprops={"arrowstyle": "-", "color": TINTA_SECUNDARIA,
                                                   "linewidth": 0.6, "shrinkA": 0, "shrinkB": 4})
                    caja = nota.get_window_extent(pintor).expanded(1.08, 1.15)
                    choques = sum(caja.overlaps(otra) for otra in ocupado)
                    if mejor is None or choques < mejor[0]:
                        if mejor is not None:
                            mejor[1].remove()
                        mejor = (choques, nota, caja)
                    else:
                        nota.remove()
                    if choques == 0:
                        break
                colocada = mejor[2]
            ocupado.append(colocada)


def puntos_por_estrategia(ax, info: dict, ids: list[str], obtener) -> dict:
    """Como barras_por_estrategia, pero con un punto y su intervalo en lugar de una barra.

    Un punto no necesita empezar en cero, así que el eje se ajusta a los datos y se ven las
    diferencias (con barras, 0,55 frente a 0,63 parecen casi iguales). Cada familia se
    desplaza un poco a izquierda o derecha dentro de su estrategia para no taparse.
    """
    ks = sorted({info[i]["k"] for i in ids})
    familias = list(dict.fromkeys(info[i]["nombre"] for i in ids))
    dibujadas = {}
    for posicion_k, k in enumerate(ks):
        for posicion_f, nombre in enumerate(familias):
            candidatos = [i for i in ids if info[i]["k"] == k and info[i]["nombre"] == nombre]
            dato = obtener(candidatos[0]) if candidatos else None
            if dato is None:
                continue
            x = posicion_k + (posicion_f - (len(familias) - 1) / 2) * 0.28
            exp = info[candidatos[0]]
            ax.errorbar([x], [dato["media"]], yerr=barra_error(dato), color=exp["color"],
                        marker=exp["marcador"], markersize=9, capsize=3, linewidth=1.2,
                        markeredgecolor="white", markeredgewidth=1.5)
            pedir_etiqueta(ax, x, dato["media"], candidatos[0], dato)
            dibujadas[nombre] = (exp["color"], exp["marcador"])
    estrategias = {info[i]["k"]: info[i]["estrategia"] for i in ids}
    ax.set_xticks(range(len(ks)), [f"{estrategias[k]}\n(k = {k})" for k in ks])
    ax.set_xlim(-0.6, len(ks) - 0.4)
    ax.margins(y=0.12)
    return dibujadas


def guardar(figura: Figure, carpeta: Path, nombre: str, cfg_fig: dict) -> Path:
    """Coloca las etiquetas, guarda la figura en cada formato de figures.yaml y devuelve el png."""
    colocar_etiquetas(figura)
    for formato in cfg_fig["formatos"]:
        figura.savefig(carpeta / f"{nombre}.{formato}", dpi=cfg_fig["dpi"], facecolor="white")
    return carpeta / f"{nombre}.png"


# ---------------------------------------------------------------------------
# 4. Los gráficos
# ---------------------------------------------------------------------------
def grafico_g1(cfg, info, t1, subtitulo) -> Figure | None:
    """G1 (P1): efecto del número de ejemplos. Eje X: k; una línea por familia de modelo."""
    ids = [i for i in experimentos_de(cfg, "P1") if any(valor(t1, i, m["medida"]) for m in cfg["figures"]["medidas_clave"])]
    if not ids:
        return None
    medidas = cfg["figures"]["medidas_clave"]
    figura, paneles = nueva_figura(len(medidas), "G1 · Efecto del número de ejemplos en el prompt (P1)", subtitulo)
    entradas = {}
    for ax, medida in zip(paneles, medidas):
        estilo_panel(ax, etiqueta_eje(medida))
        familias = list(dict.fromkeys(info[i]["nombre"] for i in ids))
        for posicion, nombre in enumerate(familias):
            serie = sorted((info[i]["k"], i) for i in ids if info[i]["nombre"] == nombre and valor(t1, i, medida["medida"]))
            if not serie:
                continue
            color, marcador = info[serie[0][1]]["color"], info[serie[0][1]]["marcador"]
            # Desplazamiento horizontal pequeño por familia, para que los intervalos no se tapen.
            desplazamiento = (posicion - (len(familias) - 1) / 2) * 0.12
            xs = [k + desplazamiento for k, _ in serie]
            datos = [valor(t1, i, medida["medida"]) for _, i in serie]
            ax.plot(xs, [d["media"] for d in datos], color=color, linewidth=2)
            pedir_linea(ax, xs, [d["media"] for d in datos])
            for x, d, (_, i) in zip(xs, datos, serie):
                ax.errorbar([x], [d["media"]], yerr=barra_error(d), color=color, marker=marcador,
                            markersize=8, capsize=3, linewidth=1.2, markeredgecolor="white", markeredgewidth=1.5)
                pedir_etiqueta(ax, x, d["media"], i, d)
            entradas[nombre] = (color, marcador)
        ks = sorted({info[i]["k"] for i in experimentos_de(cfg, "P1")})
        ax.set_xticks(ks)
        ax.set_xlim(min(ks) - 0.6, max(ks) + 0.8)
        ax.set_xlabel("ejemplos en el prompt (k)", fontsize=9, color=TINTA_SECUNDARIA)
    leyenda(figura, entradas)
    return figura


def grafico_barras(cfg, info, t1, t5, pregunta, titulo, subtitulo, extra=()) -> Figure | None:
    """G2 y G3: barras por estrategia para los experimentos de una pregunta.

    `extra` añade paneles de T5: [(columna, etiqueta, mejor), ...] (p. ej. latencia en G3).
    """
    medidas = cfg["figures"]["medidas_clave"]
    ids = [i for i in experimentos_de(cfg, pregunta)
           if any(valor(t1, i, m["medida"]) for m in medidas) or i in t5]
    if len({info[i]["nombre"] for i in ids}) < 2:   # sin los dos lados no hay comparación
        return None
    figura, paneles = nueva_figura(len(medidas) + len(extra), titulo, subtitulo,
                                   columnas=3 if extra else None)
    entradas = {}
    for ax, medida in zip(paneles, medidas):
        estilo_panel(ax, etiqueta_eje(medida))
        entradas.update(puntos_por_estrategia(ax, info, ids, lambda i, m=medida["medida"]: valor(t1, i, m)))
    for ax, (columna, etiqueta, mejor) in zip(paneles[len(medidas):], extra):
        estilo_panel(ax, etiqueta_eje({"etiqueta": etiqueta, "mejor": mejor}))
        def desde_t5(i, c=columna):
            numero = (t5.get(i) or {}).get(c)
            return {"media": numero, "ic_inf": None, "ic_sup": None} if isinstance(numero, float) else None
        entradas.update(barras_por_estrategia(ax, info, ids, desde_t5))
    leyenda(figura, entradas)
    return figura


def grafico_g4(cfg, info, t1, subtitulo) -> Figure | None:
    """G4 (P4): efecto de LoRA. Una barra por experimento (E1, E3, E6), con su estrategia."""
    medidas = cfg["figures"]["medidas_clave"]
    ids = [i for i in experimentos_de(cfg, "P4") if any(valor(t1, i, m["medida"]) for m in medidas)]
    if len({info[i]["nombre"] for i in ids}) < 2:   # hace falta LoRA y al menos una base
        return None
    figura, paneles = nueva_figura(len(medidas), "G4 · Efecto del ajuste fino LoRA (P4)", subtitulo)
    entradas = {}
    for ax, medida in zip(paneles, medidas):
        estilo_panel(ax, etiqueta_eje(medida))
        for x, i in enumerate(ids):
            dato = valor(t1, i, medida["medida"])
            if dato is None:
                continue
            ax.errorbar([x], [dato["media"]], yerr=barra_error(dato), color=info[i]["color"],
                        marker=info[i]["marcador"], markersize=10, capsize=4, linewidth=1.4,
                        markeredgecolor="white", markeredgewidth=1.5)
            entradas[info[i]["nombre"]] = (info[i]["color"], info[i]["marcador"])
        ax.set_xlim(-0.5, len(ids) - 0.5)
        ax.margins(y=0.12)
        ax.set_xticks(range(len(ids)), [f"{i}\n{info[i]['estrategia']}" for i in ids])
    leyenda(figura, entradas)
    return figura


def grafico_dispersion(cfg, info, t1, t5, columna_x, etiqueta_x, titulo, subtitulo,
                       escala_log=False) -> Figure | None:
    """G6 y G7: un punto por experimento; X = coste o latencia (T5), Y = cada medida clave."""
    medidas = cfg["figures"]["medidas_clave"]
    ids = [i for i in sorted(t5, key=orden_experimento)
           if isinstance(t5[i].get(columna_x), float) and t5[i][columna_x] > 0]
    if not ids:
        return None
    figura, paneles = nueva_figura(len(medidas), titulo, subtitulo)
    entradas = {}
    for ax, medida in zip(paneles, medidas):
        estilo_panel(ax, etiqueta_eje(medida))
        ax.xaxis.grid(True, color=CUADRICULA, linewidth=0.8)
        for i in ids:
            dato = valor(t1, i, medida["medida"])
            if dato is None:
                continue
            x = t5[i][columna_x]
            ax.errorbar([x], [dato["media"]], yerr=barra_error(dato), color=info[i]["color"],
                        marker=info[i]["marcador"], markersize=9, capsize=3, linewidth=1,
                        markeredgecolor="white", markeredgewidth=1.5)
            pedir_etiqueta(ax, x, dato["media"], i, dato)
            entradas[info[i]["nombre"]] = (info[i]["color"], info[i]["marcador"])
        if escala_log:
            formato_eje_log(ax)
        ax.set_xlabel(etiqueta_x, fontsize=9, color=TINTA_SECUNDARIA)
    leyenda(figura, entradas)
    return figura


def formato_eje_log(ax) -> None:
    """Eje X logarítmico (cada marca grande vale 10 veces la anterior) con números legibles.

    De matplotlib.ticker: LogLocator pone marcas en 1, 2 y 5 de cada potencia de 10;
    FuncFormatter escribe cada marca con una función nuestra (0.004 en vez de 4×10⁻³);
    NullFormatter deja sin texto las marcas pequeñas, que si no se pisan.
    """
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    ax.set_xscale("log")
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    izquierda, derecha = ax.get_xlim()
    ax.set_xlim(izquierda / 1.3, derecha * 1.6)    # margen para las etiquetas de los puntos


def puntuacion_relativa(valores: list[float | None], mejor: str) -> list[float | None]:
    """Pasa una columna de la matriz a 0–1, donde 1 = el mejor experimento de esa columna.

    alto: tal cual; bajo: con signo cambiado; uno: lo más cerca de 1 es lo mejor.
    Si todos son iguales (o solo hay uno), todos valen 0,5. Es solo para el color: las
    celdas muestran el valor real.
    """
    if mejor == "alto":
        orientados = valores
    elif mejor == "bajo":
        orientados = [None if v is None else -v for v in valores]
    else:
        orientados = [None if v is None else -abs(v - 1) for v in valores]
    presentes = [v for v in orientados if v is not None]
    if not presentes:
        return [None] * len(valores)
    minimo, maximo = min(presentes), max(presentes)
    if maximo == minimo:
        return [None if v is None else 0.5 for v in orientados]
    return [None if v is None else (v - minimo) / (maximo - minimo) for v in orientados]


def grafico_matriz(cfg, info, t1, subtitulo_matriz) -> Figure | None:
    """Matriz resumen: filas = experimentos, columnas = medidas. Color = posición relativa
    dentro de cada columna (más oscuro = mejor); el número de la celda es la media real."""
    columnas = cfg["figures"]["matriz"]
    ids = sorted({e for e, _ in t1}, key=orden_experimento)
    if not ids:
        return None
    figura = Figure(figsize=(1.05 * len(columnas) + 2.6, 0.5 * len(ids) + 2.0), layout="constrained")
    ax = figura.subplots()
    escala = LinearSegmentedColormap.from_list("azul", ESCALA_MATRIZ)
    for c, columna in enumerate(columnas):
        medias = [(valor(t1, i, columna["medida"]) or {}).get("media") for i in ids]
        for f, (media, relativa) in enumerate(zip(medias, puntuacion_relativa(medias, columna["mejor"]))):
            if media is None:
                ax.add_patch(_celda(c, f, "#f5f5f5"))
                ax.text(c, f, "—", ha="center", va="center", fontsize=8, color=TINTA_SECUNDARIA)
                continue
            ax.add_patch(_celda(c, f, escala(relativa)))
            ax.text(c, f, f"{media:.3f}" if abs(media) < 10 else f"{media:.1f}", ha="center", va="center",
                    fontsize=8, color="white" if relativa > 0.55 else TINTA)
    ax.set_xlim(-0.5, len(columnas) - 0.5)
    ax.set_ylim(len(ids) - 0.5, -0.5)            # al revés: el primer experimento arriba
    ax.set_xticks(range(len(columnas)), [etiqueta_eje(c).replace("  (", "\n(") for c in columnas],
                  rotation=0, fontsize=7.5, color=TINTA)
    ax.set_yticks(range(len(ids)), [f"{i} · {info[i]['nombre']} · {info[i]['estrategia']}" for i in ids],
                  fontsize=8.5, color=TINTA)
    ax.tick_params(length=0)
    for lado in ax.spines.values():
        lado.set_visible(False)
    ax.xaxis.tick_top()
    figura.suptitle("Matriz resumen: sistema × métrica\n" + subtitulo_matriz
                    + " · número: media · color: posición dentro de cada columna (más oscuro = mejor)",
                    x=0.01, ha="left", fontsize=10, color=TINTA)
    return figura


def _celda(columna: int, fila: int, color) -> "Rectangle":
    """Un cuadrado de la matriz con un borde blanco de separación (Rectangle, de matplotlib)."""
    from matplotlib.patches import Rectangle

    return Rectangle((columna - 0.5, fila - 0.5), 1, 1, facecolor=color, edgecolor="white", linewidth=2)


# Nombres de G5 que no están en figures.yaml o que allí son más cortos.
NOMBRES_G5 = {"geval.media": "G-Eval (media)", "geval.consistencia": "G-Eval (consistencia)",
              "entities.fidelidad": "Fidelidad", "entities.alucinacion": "Alucinación",
              "entities_weighted.alucinacion_ponderada": "Alucinación ponderada"}


def grafico_g5(cfg, carpeta: Path, subtitulo) -> Figure | None:
    """G5 (P5): correlación de cada métrica automática con la valoración humana (T6, de F8).

    Usa las filas de T6 con seccion = "metricas_vs_humanos": un panel por referencia
    humana (media de los 5 criterios, consistencia...) y una barra horizontal por medida
    con su rho de Spearman y su intervalo del 95 %. Si no existe T6.csv, no se dibuja.
    """
    if not (Path(carpeta) / "T6.csv").exists():
        return None
    filas = [f for f in leer_tabla(carpeta, "T6")
             if f.get("seccion") == "metricas_vs_humanos" and a_numero(f.get("rho")) is not None]
    if not filas:
        return None
    referencias = list(dict.fromkeys(f["referencia_humana"] for f in filas))
    # Orden de los paneles: el de annotation.yaml (media primero); las que no estén, al final.
    orden = (cfg.get("annotation") or {}).get("referencias_humanas") or []
    referencias.sort(key=lambda r: orden.index(r) if r in orden else len(orden))
    medidas = list(dict.fromkeys(f"{f['metrica']}.{f['submetrica']}" for f in filas))
    # Orden de las barras: por rho frente a la primera referencia (la más alta arriba).
    rho_principal = {f"{f['metrica']}.{f['submetrica']}": a_numero(f["rho"])
                     for f in filas if f["referencia_humana"] == referencias[0]}
    medidas.sort(key=lambda m: rho_principal.get(m, -2))
    n_notas = max(int(a_numero(f["n"]) or 0) for f in filas)
    # Medidas en las que menos es mejor (alucinación, omisión...): según figures.yaml.
    sentido = {m["medida"]: m["mejor"] for m in cfg["figures"]["matriz"] + cfg["figures"]["medidas_clave"]}
    # Nombres legibles: los de figures.yaml (matriz y medidas clave) y, para G-Eval, el criterio.
    # Si una medida no tiene nombre, se deja su código (p. ej. "rouge.rouge1").
    nombres = {m["medida"]: m["etiqueta"] for m in cfg["figures"]["medidas_clave"] + cfg["figures"]["matriz"]}
    nombres.update(NOMBRES_G5)
    etiquetas = [f"{nombres.get(m, m)} (↓)" if sentido.get(m) == "bajo" else nombres.get(m, m) for m in medidas]
    figura, paneles = nueva_figura(len(referencias), "G5 · Correlación de las métricas con la valoración humana (P5)",
                                   f"{subtitulo.split(' · ')[0]} · {n_notas} notas con las dos anotaciones"
                                   " · barras: ρ de Spearman con IC del 95 % (bootstrap)\n"
                                   "(↓) = menos es mejor: en esas medidas, lo deseable es un ρ negativo",
                                   alto=0.32 * len(medidas) + 1.2, ancho_panel=4.4)
    for posicion, (ax, referencia) in enumerate(zip(paneles, referencias)):
        estilo_panel(ax, f"Frente a la {referencia} humana")
        ax.yaxis.grid(False)
        ax.xaxis.grid(True, color=CUADRICULA, linewidth=0.8)
        de_la_referencia = {f"{f['metrica']}.{f['submetrica']}": f for f in filas if f["referencia_humana"] == referencia}
        for y, medida in enumerate(medidas):
            fila = de_la_referencia.get(medida)
            if fila is None:
                continue
            rho = a_numero(fila["rho"])
            inf, sup = a_numero(fila.get("ic_inf")), a_numero(fila.get("ic_sup"))
            error = [[rho - inf], [sup - rho]] if inf is not None and sup is not None else None
            ax.barh(y, rho, height=0.6, color=cfg["figures"]["colores"]["base"], xerr=error,
                    ecolor=TINTA_SECUNDARIA, capsize=3, error_kw={"linewidth": 1})
        # Los nombres de las medidas solo en el primer panel: las filas son las mismas en todos.
        # tick_params(labelleft=False) (de matplotlib) oculta los textos y deja las marcas.
        ax.set_yticks(range(len(medidas)), etiquetas, fontsize=8, color=TINTA)
        if posicion > 0:
            ax.tick_params(axis="y", labelleft=False)
        ax.axvline(0, color=TINTA_SECUNDARIA, linewidth=1)
        ax.set_xlim(-1, 1)
        ax.set_xlabel("ρ de Spearman (1 = mismo orden que los humanos)", fontsize=9, color=TINTA_SECUNDARIA)
    return figura


# ---------------------------------------------------------------------------
# 5. Función principal
# ---------------------------------------------------------------------------
def generar_graficos(cfg: dict, split: str = "valid", carpeta: Path | None = None) -> dict:
    """Genera G1–G7 y la matriz a partir de las tablas de F6. Devuelve {nombre: ruta del png}.

    carpeta = None -> usa las tablas más recientes del split (reports/tablas/<split>__*).
    Las imágenes van a <carpeta>/graficos/; si se vuelven a generar, se sobrescriben
    (las tablas no cambian, así que los gráficos salen iguales salvo cambios en figures.yaml).
    """
    carpeta = Path(carpeta) if carpeta else ultima_carpeta_tablas(cfg, split)
    t1, t5 = leer_t1(carpeta), leer_t5(carpeta)
    info = info_experimentos(cfg)
    if any("coste_equivalente_por_nota" not in fila for fila in t5.values()):
        print("AVISO: T5 no tiene la columna coste_equivalente_por_nota (tablas anteriores a F7). "
              "Vuelve a generar las tablas con el notebook 06 para tener G3 y G6 completos.")

    n_notas = sorted({int(d["n"]) for d in t1.values() if d["n"]})
    base_subtitulo = f"split {split} · {', '.join(map(str, n_notas))} notas por experimento"
    subtitulo = base_subtitulo + " · barras de error: intervalo de confianza del 95 % (bootstrap)"
    medidas = ", ".join(m["etiqueta"] for m in cfg["figures"]["medidas_clave"])
    print(f"Tablas: {carpeta}\nExperimentos con datos: {', '.join(sorted({e for e, _ in t1}, key=orden_experimento))}")
    print(f"Medidas de los paneles: {medidas}")

    graficos = {
        "G1_ejemplos": grafico_g1(cfg, info, t1, subtitulo),
        "G2_modelo_grande": grafico_barras(cfg, info, t1, t5, "P2",
                                           "G2 · Modelo pequeño frente a grande (P2)", subtitulo),
        "G3_thinking": grafico_barras(cfg, info, t1, t5, "P3",
                                      "G3 · Efecto del thinking en calidad, latencia y coste (P3)", subtitulo,
                                      extra=[("latencia_mediana_s", "Latencia mediana (s/nota)", "bajo"),
                                             ("tokens_razonamiento_media", "Tokens de razonamiento (media por nota)", None),
                                             ("coste_equivalente_por_nota", "Coste equivalente ($/nota)", "bajo")]),
        "G4_lora": grafico_g4(cfg, info, t1, subtitulo),
        "G5_humana": grafico_g5(cfg, carpeta, subtitulo),
        "G6_coste": grafico_dispersion(cfg, info, t1, t5, "coste_equivalente_por_nota",
                                       "coste por nota ($, escala log; local = GPU alquilada)",
                                       "G6 · Rendimiento frente a coste", subtitulo, escala_log=True),
        "G7_latencia": grafico_dispersion(cfg, info, t1, t5, "latencia_mediana_s",
                                          "latencia mediana por nota (s, escala log)",
                                          "G7 · Rendimiento frente a latencia", subtitulo, escala_log=True),
        "matriz_resumen": grafico_matriz(cfg, info, t1, base_subtitulo),
    }

    salida = Path(carpeta) / CARPETA_GRAFICOS
    salida.mkdir(exist_ok=True)
    rutas = {}
    for nombre, figura in graficos.items():
        if figura is None:
            motivo = ("no hay T6 (revisión humana, F8)" if nombre.startswith("G5")
                      else "faltan experimentos: no hay los dos lados de la comparación")
            print(f"  {nombre}: no se genera ({motivo})")
            continue
        rutas[nombre] = guardar(figura, salida, nombre, cfg["figures"])
        print(f"  {nombre}: {rutas[nombre].name}")
    print(f"Gráficos en: {salida}")
    return rutas
