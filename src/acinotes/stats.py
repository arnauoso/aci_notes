"""Estadística (sección 3).

Contenido:
- media_e_intervalo: media con intervalo de confianza por *bootstrap* (F3).
- wilcoxon_emparejado: compara dos sistemas nota a nota (F6, tabla T4).
- corregir_holm / corregir_bh: corrigen las p cuando se hacen muchas comparaciones (F6).
- spearman / kappa_cohen: acuerdo entre métricas y anotadores humanos (F8, tabla T6).

¿Qué es el bootstrap? Tenemos, por ejemplo, 20 puntuaciones (una por nota) y su media.
Para saber cuánto podría cambiar esa media con otras 20 notas parecidas:
1. Se sacan 20 notas AL AZAR de nuestras 20, pudiendo repetir (es una "remuestra").
2. Se calcula la media de esa remuestra.
3. Se repite 1.000 veces: salen 1.000 medias ligeramente distintas.
4. El intervalo del 95 % va del percentil 2,5 al 97,5 de esas 1.000 medias.
Cuanto más ancho el intervalo, menos seguros estamos de la media (pocas notas o muy dispersas).
"""

from __future__ import annotations

import math

# numpy: librería de cálculo con tablas de números (arrays). Hace estas operaciones rápido.
import numpy as np


def media_e_intervalo(valores: list, repeticiones: int = 1000, confianza: float = 0.95,
                      semilla: int = 42) -> dict:
    """Media, intervalo de confianza por bootstrap y número de valores.

    Los valores None o NaN (no calculables) se ignoran.
    Devuelve {"media": ..., "ic_inf": ..., "ic_sup": ..., "n": ...}.
    """
    limpios = [float(v) for v in valores if v is not None and not math.isnan(float(v))]
    n = len(limpios)
    if n == 0:
        return {"media": None, "ic_inf": None, "ic_sup": None, "n": 0}
    datos = np.array(limpios)
    if n == 1:
        valor = float(datos[0])
        return {"media": valor, "ic_inf": valor, "ic_sup": valor, "n": 1}

    # default_rng(semilla): generador de números al azar de numpy, reproducible con la semilla.
    generador = np.random.default_rng(semilla)
    # integers(0, n, (repeticiones, n)): tabla de `repeticiones` filas con n posiciones al azar.
    posiciones = generador.integers(0, n, size=(repeticiones, n))
    # datos[posiciones] toma esos valores; .mean(axis=1) hace la media de cada fila (cada remuestra).
    medias = datos[posiciones].mean(axis=1)
    alfa = (1 - confianza) / 2
    return {
        "media": float(datos.mean()),
        # np.quantile(medias, 0.025) = el valor por debajo del cual queda el 2,5 % de las medias.
        "ic_inf": float(np.quantile(medias, alfa)),
        "ic_sup": float(np.quantile(medias, 1 - alfa)),
        "n": n,
    }


# ---------------------------------------------------------------------------
# Comparaciones emparejadas (F6, tabla T4)
# ---------------------------------------------------------------------------
def wilcoxon_emparejado(valores_a: list, valores_b: list) -> dict:
    """Prueba de Wilcoxon de rangos con signo para dos sistemas evaluados en las MISMAS notas.

    Idea: para cada nota se calcula la diferencia b − a. Si los dos sistemas fueran
    igual de buenos, las diferencias positivas y negativas se compensarían. La prueba
    ordena las diferencias por tamaño (rangos) y mira si las de un signo pesan más.
    La p es la probabilidad de ver una diferencia así de grande por puro azar si en
    realidad los sistemas fueran iguales: p pequeña (< 0,05) = diferencia "significativa".

    Se usa Wilcoxon y no la t de Student porque no supone que las diferencias sigan una
    campana (con 20–40 notas no se puede comprobar).

    `valores_a` y `valores_b` van emparejados por posición (misma nota). Las parejas
    con algún None o NaN se quitan. Devuelve {"n", "media_a", "media_b", "diferencia",
    "estadistico", "p"}; si todas las diferencias son 0, p = 1 (no hay nada que probar).
    """
    # scipy: librería de cálculo científico; scipy.stats tiene las pruebas estadísticas.
    from scipy.stats import wilcoxon

    parejas = [(float(a), float(b)) for a, b in zip(valores_a, valores_b)
               if a is not None and b is not None
               and not math.isnan(float(a)) and not math.isnan(float(b))]
    n = len(parejas)
    if n == 0:
        return {"n": 0, "media_a": None, "media_b": None, "diferencia": None,
                "estadistico": None, "p": None}
    a = np.array([pareja[0] for pareja in parejas])
    b = np.array([pareja[1] for pareja in parejas])
    resultado = {"n": n, "media_a": float(a.mean()), "media_b": float(b.mean()),
                 "diferencia": float((b - a).mean())}
    if np.all(a == b):
        resultado.update({"estadistico": 0.0, "p": 1.0})
        return resultado
    # wilcoxon(x, y) compara x e y emparejados; alternative="two-sided": no se presupone
    # cuál es mejor. Devuelve el estadístico y la p.
    prueba = wilcoxon(b, a, alternative="two-sided")
    resultado.update({"estadistico": float(prueba.statistic), "p": float(prueba.pvalue)})
    return resultado


def corregir_holm(ps: list) -> list:
    """Corrección de Holm para muchas comparaciones a la vez.

    Problema: con 14 comparaciones al 5 %, es fácil que alguna salga "significativa" por
    azar. Holm lo evita así: ordena las p de menor a mayor y multiplica la 1.ª por 14,
    la 2.ª por 13, ..., la última por 1; cada p corregida es al menos tan grande como la
    anterior (no puede bajar) y como máximo 1.

    Ejemplo: corregir_holm([0.01, 0.04, 0.03]) -> [0.03, 0.06, 0.06]
    Los None (comparaciones que no se pudieron hacer) se devuelven como None.
    """
    posiciones = [i for i, p in enumerate(ps) if p is not None]
    m = len(posiciones)
    # Posiciones ordenadas por su p, de menor a mayor.
    ordenadas = sorted(posiciones, key=lambda i: ps[i])
    corregidas: list = [None] * len(ps)
    maximo = 0.0
    for rango, i in enumerate(ordenadas):
        valor = min(1.0, ps[i] * (m - rango))
        maximo = max(maximo, valor)    # no puede ser menor que la anterior
        corregidas[i] = maximo
    return corregidas


def corregir_bh(ps: list) -> list:
    """Corrección de Benjamini-Hochberg (menos estricta que Holm).

    Controla la proporción esperada de falsos positivos entre las diferencias que se dan
    por buenas. Se ordenan las p de mayor a menor; cada una se multiplica por m / rango
    y no puede superar a la siguiente más grande.

    Ejemplo: corregir_bh([0.01, 0.04, 0.03]) -> [0.03, 0.04, 0.04]
    """
    posiciones = [i for i, p in enumerate(ps) if p is not None]
    m = len(posiciones)
    ordenadas = sorted(posiciones, key=lambda i: ps[i], reverse=True)
    corregidas: list = [None] * len(ps)
    minimo = 1.0
    for k, i in enumerate(ordenadas):
        rango = m - k                  # rango de la p en orden ascendente (1 = la menor)
        minimo = min(minimo, ps[i] * m / rango)
        corregidas[i] = min(1.0, minimo)
    return corregidas


def corregir(ps: list, metodo: str) -> list:
    """Aplica la corrección indicada en configs/stats.yaml ("holm" o "bh")."""
    if metodo == "holm":
        return corregir_holm(ps)
    if metodo == "bh":
        return corregir_bh(ps)
    raise ValueError(f"Corrección desconocida: {metodo}")


# ---------------------------------------------------------------------------
# Acuerdo (F8, tabla T6)
# ---------------------------------------------------------------------------
def spearman(x: list, y: list) -> dict:
    """Correlación de Spearman: ¿ordenan x e y las notas de la misma manera?

    Va de −1 (orden contrario) a 1 (mismo orden); 0 = sin relación. Usa los rangos
    (posiciones) y no los valores, así que no importa que estén en escalas distintas
    (p. ej. juez de 1 a 5 y humanos de 1 a 5 con decimales).
    Devuelve {"rho", "p", "n"}; las parejas con None se quitan.
    """
    from scipy.stats import spearmanr

    parejas = [(float(a), float(b)) for a, b in zip(x, y) if a is not None and b is not None]
    if len(parejas) < 3:
        return {"rho": None, "p": None, "n": len(parejas)}
    resultado = spearmanr([p[0] for p in parejas], [p[1] for p in parejas])
    return {"rho": float(resultado.statistic), "p": float(resultado.pvalue), "n": len(parejas)}


def kappa_cohen(etiquetas_1: list, etiquetas_2: list) -> dict:
    """Kappa de Cohen: acuerdo entre dos anotadores, descontando el acuerdo por azar.

    kappa = (acuerdo observado − acuerdo esperado por azar) / (1 − acuerdo esperado)
    1 = acuerdo perfecto; 0 = el que se tendría por azar; < 0 = peor que el azar.

    Ejemplo: dos anotadores que marcan 4 entidades
        ["ok", "ok", "error", "ok"] y ["ok", "error", "error", "ok"]
        observado = 3/4; esperado = P(ambos ok) + P(ambos error) = 3/4·2/4 + 1/4·2/4 = 0,5
        kappa = (0,75 − 0,5) / (1 − 0,5) = 0,5
    Devuelve {"kappa", "acuerdo", "n"}; las parejas con None se quitan.
    """
    parejas = [(a, b) for a, b in zip(etiquetas_1, etiquetas_2) if a is not None and b is not None]
    n = len(parejas)
    if n == 0:
        return {"kappa": None, "acuerdo": None, "n": 0}
    categorias = {a for a, _ in parejas} | {b for _, b in parejas}
    observado = sum(1 for a, b in parejas if a == b) / n
    esperado = sum(
        (sum(1 for a, _ in parejas if a == c) / n) * (sum(1 for _, b in parejas if b == c) / n)
        for c in categorias
    )
    if esperado == 1:
        # Los dos usan siempre la misma única categoría: kappa no está definido.
        return {"kappa": None, "acuerdo": observado, "n": n}
    return {"kappa": (observado - esperado) / (1 - esperado), "acuerdo": observado, "n": n}


def kappa_ponderada(etiquetas_1: list, etiquetas_2: list, categorias: list) -> dict:
    """Kappa de Cohen ponderada cuadrática: para escalas ordenadas (p. ej. 1–5).

    La kappa normal trata igual cualquier desacuerdo; aquí cuenta la distancia:
    peso de un desacuerdo entre las categorías i y j = (i − j)² / (k − 1)², con k categorías.
    Así, un 4 frente a un 5 pesa 1/16 y un 1 frente a un 5 pesa 1 (con k = 5).

    kappa = 1 − (desacuerdo ponderado observado) / (desacuerdo ponderado esperado por azar)
    `categorias` = la escala en orden (p. ej. [1, 2, 3, 4, 5]).
    Devuelve {"kappa", "n"}; las parejas con None se quitan.
    """
    parejas = [(a, b) for a, b in zip(etiquetas_1, etiquetas_2) if a is not None and b is not None]
    n, k = len(parejas), len(categorias)
    if n == 0 or k < 2:
        return {"kappa": None, "n": n}
    posicion = {c: i for i, c in enumerate(categorias)}

    def peso(i: int, j: int) -> float:
        return (i - j) ** 2 / (k - 1) ** 2

    observado = sum(peso(posicion[a], posicion[b]) for a, b in parejas) / n
    # Esperado por azar: cada anotador elige con sus propias frecuencias, sin mirar al otro.
    frec_1 = [sum(1 for a, _ in parejas if a == c) / n for c in categorias]
    frec_2 = [sum(1 for _, b in parejas if b == c) / n for c in categorias]
    esperado = sum(frec_1[i] * frec_2[j] * peso(i, j) for i in range(k) for j in range(k))
    if esperado == 0:
        return {"kappa": None, "n": n}
    return {"kappa": 1 - observado / esperado, "n": n}


def spearman_con_intervalo(x: list, y: list, repeticiones: int = 2000, confianza: float = 0.95,
                           semilla: int = 42) -> dict:
    """Spearman (ver spearman) con su intervalo de confianza por bootstrap.

    Bootstrap: se repite `repeticiones` veces el cálculo con una muestra de las mismas
    notas sacada al azar con reemplazo (numpy.random.default_rng(semilla).integers),
    y el intervalo son los percentiles 2,5 y 97,5 de las rho obtenidas.
    Devuelve {"rho", "p", "n", "ic_inf", "ic_sup"}.
    """
    import numpy as np
    from scipy.stats import spearmanr

    resultado = spearman(x, y)
    parejas = [(float(a), float(b)) for a, b in zip(x, y) if a is not None and b is not None]
    resultado.update({"ic_inf": None, "ic_sup": None})
    if resultado["rho"] is None:
        return resultado
    datos = np.array(parejas)
    generador = np.random.default_rng(semilla)
    rhos = []
    for _ in range(repeticiones):
        muestra = datos[generador.integers(0, len(datos), len(datos))]
        # Si una columna sale constante, rho no está definida (nan): se descarta.
        if np.ptp(muestra[:, 0]) == 0 or np.ptp(muestra[:, 1]) == 0:
            continue
        rhos.append(spearmanr(muestra[:, 0], muestra[:, 1]).statistic)
    if rhos:
        alfa = (1 - confianza) / 2
        resultado["ic_inf"] = float(np.quantile(rhos, alfa))
        resultado["ic_sup"] = float(np.quantile(rhos, 1 - alfa))
    return resultado
