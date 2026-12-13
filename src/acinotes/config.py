"""Lectura y validación de la configuración (ficheros YAML de `configs/`).

Idea principal: el código no lleva nada "fijo" (modelos, rutas, semillas, precios).
Todo se lee de los YAML de `configs/` con las funciones de este módulo.

Esquema:

    configs/project.yaml   ─┐
    configs/sections.yaml  ─┤
    configs/models.yaml    ─┼─> cargar_config() ──> diccionario `cfg`
    configs/judges.yaml    ─┤                        cfg["project"], cfg["models"], ...
    configs/prices.yaml    ─┘
    configs/experiments/E*.yaml ──> cargar_experimento("E3")
"""

# `from __future__ import annotations` permite escribir tipos como `dict | None`
# también en Python 3.10 sin problemas. No cambia lo que hace el código.
from __future__ import annotations

# `os` (de serie en Python) da acceso a variables de entorno, como ACINOTES_ROOT.
import os
# `Path` (de serie, módulo `pathlib`) representa una ruta de fichero o carpeta.
# Permite unir rutas con `/`:  Path("configs") / "models.yaml"  ->  configs/models.yaml
from pathlib import Path

# `yaml` viene de la librería PyYAML. `yaml.safe_load` convierte el texto de un
# fichero YAML en diccionarios y listas de Python.
import yaml

# Nombres de los ficheros de configuración que se cargan siempre.
# La clave (izquierda) es el nombre con el que se guardan dentro de `cfg`.
FICHEROS_CONFIG = {
    "project": "project.yaml",
    "sections": "sections.yaml",
    "models": "models.yaml",
    "judges": "judges.yaml",
    "prices": "prices.yaml",
    "prompts": "prompts.yaml",
    "metrics": "metrics.yaml",
    "judge_prompts": "judge_prompts.yaml",
    "lora": "lora.yaml",
    "stats": "stats.yaml",
    "figures": "figures.yaml",
    "annotation": "annotation.yaml",
}


class ErrorConfig(Exception):
    """Error propio para problemas de configuración.

    Una *clase* que hereda de `Exception` crea un tipo de error nuevo. Así, cuando
    algo falla en la configuración, el mensaje dice claramente que el problema
    está en los YAML y no en otra parte del código.
    """


# ---------------------------------------------------------------------------
# 1. Encontrar la carpeta raíz del proyecto
# ---------------------------------------------------------------------------
def raiz_proyecto(desde: Path | None = None) -> Path:
    """Devuelve la carpeta raíz del proyecto (la que contiene `configs/` y `pyproject.toml`).

    Orden de búsqueda:
    1. Si existe la variable de entorno ACINOTES_ROOT, se usa esa carpeta
       (útil en Colab, donde el proyecto puede estar en Google Drive).
    2. Si no, se sube carpeta a carpeta desde `desde` (por defecto, la carpeta
       actual) hasta encontrar una que tenga `configs/` y `pyproject.toml`.
    """
    # os.environ.get devuelve el valor de la variable de entorno o None si no existe.
    variable = os.environ.get("ACINOTES_ROOT")
    if variable:
        return Path(variable).resolve()

    # Path.cwd() = carpeta actual; .resolve() la convierte en ruta absoluta.
    inicio = Path(desde).resolve() if desde else Path.cwd().resolve()

    # `[inicio, *inicio.parents]` es una lista con la carpeta y todas sus "madres":
    #   /a/b/c  ->  [/a/b/c, /a/b, /a, /]
    for carpeta in [inicio, *inicio.parents]:
        if (carpeta / "configs").is_dir() and (carpeta / "pyproject.toml").is_file():
            return carpeta

    raise ErrorConfig(
        f"No encuentro la raíz del proyecto desde {inicio}. "
        "Ejecuta desde dentro de aci_notes/ o define la variable ACINOTES_ROOT."
    )


# ---------------------------------------------------------------------------
# 2. Leer ficheros YAML
# ---------------------------------------------------------------------------
def cargar_yaml(ruta: Path) -> dict:
    """Lee un fichero YAML y lo devuelve como diccionario."""
    ruta = Path(ruta)
    if not ruta.is_file():
        raise ErrorConfig(f"No existe el fichero de configuración {ruta}")
    # `with open(...) as f` abre el fichero y lo cierra solo al terminar el bloque.
    # encoding="utf-8" evita problemas con tildes y eñes.
    with open(ruta, encoding="utf-8") as f:
        contenido = yaml.safe_load(f)
    # Un YAML vacío devuelve None: lo convertimos en diccionario vacío.
    return contenido or {}


def cargar_config(raiz: Path | None = None) -> dict:
    """Carga todos los YAML de `configs/` en un único diccionario y lo valida.

    Devuelve, por ejemplo:
        cfg["project"]["semilla"]                       -> 42
        cfg["models"]["modelos"][<alias>]["backend"]    -> "hf_local"
        cfg["raiz"]                                      -> Path de la raíz
    """
    raiz = Path(raiz) if raiz else raiz_proyecto()
    carpeta_configs = raiz / "configs"

    cfg: dict = {"raiz": raiz}
    # .items() recorre el diccionario por parejas (clave, valor).
    for nombre, fichero in FICHEROS_CONFIG.items():
        cfg[nombre] = cargar_yaml(carpeta_configs / fichero)

    validar_config(cfg)
    return cfg


def cargar_experimento(id_experimento: str, cfg: dict) -> dict:
    """Carga `configs/experiments/<id>.yaml` (por ejemplo "E3") y comprueba que es coherente."""
    ruta = cfg["raiz"] / "configs" / "experiments" / f"{id_experimento}.yaml"
    experimento = cargar_yaml(ruta)
    validar_experimento(experimento, cfg)
    return experimento


def listar_experimentos(cfg: dict) -> list[str]:
    """Devuelve los ids de todos los experimentos definidos (["E1", "E2", ...])."""
    carpeta = cfg["raiz"] / "configs" / "experiments"
    # .glob("E*.yaml") busca ficheros cuyo nombre encaje con el patrón.
    # .stem es el nombre sin extensión: "E3.yaml" -> "E3".
    # Solo se aceptan "E" + número (E1, E10...); .isdigit() (de serie) dice si son todo cifras.
    ids = [r.stem for r in carpeta.glob("E*.yaml") if r.stem[1:].isdigit()]
    # sorted(..., key=...) ordena por el número: E2 antes que E10.
    return sorted(ids, key=lambda texto: int(texto[1:]))


# ---------------------------------------------------------------------------
# 3. Acceso cómodo a partes de la configuración
# ---------------------------------------------------------------------------
def ruta(cfg: dict, nombre: str) -> Path:
    """Ruta absoluta de una carpeta de `project.yaml > rutas` (p. ej. "datos_raw")."""
    rutas = cfg["project"]["rutas"]
    if nombre not in rutas:
        raise ErrorConfig(f"La ruta '{nombre}' no está en project.yaml > rutas")
    return cfg["raiz"] / rutas[nombre]


def obtener_modelo(cfg: dict, alias: str) -> dict:
    """Devuelve la configuración de un modelo generador por su alias (de models.yaml)."""
    modelos = cfg["models"]["modelos"]
    if alias not in modelos:
        raise ErrorConfig(
            f"El modelo '{alias}' no está en configs/models.yaml. "
            f"Disponibles: {', '.join(modelos)}"
        )
    return modelos[alias]


def obtener_juez(cfg: dict, tarea: str) -> tuple[str, dict]:
    """Devuelve (alias, configuración) del juez asignado a una tarea ("geval" o "entidades")."""
    usos = cfg["judges"]["usos"]
    if tarea not in usos:
        raise ErrorConfig(f"No hay juez asignado a la tarea '{tarea}' en judges.yaml > usos")
    alias = usos[tarea]
    return alias, cfg["judges"]["jueces"][alias]


def proyecto_google_cloud(cfg: dict) -> str:
    """ID del proyecto de Google Cloud, leído de la variable de entorno de project.yaml.

    No se guarda en ningún fichero: cada persona define la variable en su sesión
    (por defecto GOOGLE_CLOUD_PROJECT).
    """
    variable = cfg["project"]["google_cloud"]["variable_proyecto"]
    valor = os.environ.get(variable)
    if not valor:
        raise ErrorConfig(
            f"Falta la variable de entorno {variable} con el ID del proyecto de Google Cloud. "
            f'En Colab: import os; os.environ["{variable}"] = "tu-proyecto"'
        )
    return valor


# ---------------------------------------------------------------------------
# 4. Validación: detectar errores de configuración cuanto antes
# ---------------------------------------------------------------------------
def _exigir_claves(diccionario: dict, claves: list[str], donde: str) -> None:
    """Lanza ErrorConfig si falta alguna de las `claves` en `diccionario`.

    El guion bajo inicial (_exigir_claves) indica que es una función "interna"
    de este módulo, que no hace falta usar desde fuera.
    """
    faltan = [clave for clave in claves if clave not in diccionario]
    # Versión larga equivalente de la línea anterior:
    #   faltan = []
    #   for clave in claves:
    #       if clave not in diccionario:
    #           faltan.append(clave)
    if faltan:
        raise ErrorConfig(f"Faltan claves en {donde}: {', '.join(faltan)}")


def validar_config(cfg: dict) -> None:
    """Comprueba que los YAML tienen la estructura que espera el código."""
    _exigir_claves(
        cfg["project"],
        ["rutas", "fuente_datos", "splits", "subconjuntos", "semilla", "comprobacion_bloques",
         "google_cloud", "api"],
        "project.yaml",
    )
    _exigir_claves(cfg["prompts"], ["sistema", "usuario", "marcador_transcripcion"], "prompts.yaml")
    if cfg["prompts"]["marcador_transcripcion"] not in cfg["prompts"]["usuario"]:
        raise ErrorConfig("El texto `usuario` de prompts.yaml no contiene el marcador de la transcripción")
    _exigir_claves(
        cfg["sections"],
        ["max_caracteres", "bloque_sin_encabezado", "bloques", "encabezados"],
        "sections.yaml",
    )
    _exigir_claves(cfg["models"], ["modelos"], "models.yaml")
    _exigir_claves(cfg["judges"], ["jueces", "usos"], "judges.yaml")

    # Cada modelo debe decir qué backend lo ejecuta y tener al menos un modo.
    backends_validos = {"hf_local", "vertex", "dummy"}
    todos = {**cfg["models"]["modelos"], **cfg["judges"]["jueces"]}
    for alias, modelo in todos.items():
        _exigir_claves(modelo, ["backend", "model_id"], f"el modelo '{alias}'")
        if modelo["backend"] not in backends_validos:
            raise ErrorConfig(
                f"Backend '{modelo['backend']}' del modelo '{alias}' no válido. "
                f"Usa uno de: {sorted(backends_validos)}"
            )
    for alias, modelo in cfg["models"]["modelos"].items():
        if not modelo.get("modos"):
            raise ErrorConfig(f"El modelo '{alias}' de models.yaml no tiene `modos`")
        _exigir_claves(modelo, ["max_tokens_nota"], f"el modelo '{alias}'")
        # Si hay texto de cierre del razonamiento, tiene que incluir la etiqueta de fin:
        # si no, el modelo seguiría "dentro" del razonamiento al escribir la nota.
        cierre = modelo.get("texto_cierre_razonamiento")
        if cierre:
            fin = (modelo.get("etiquetas_razonamiento") or {}).get("fin")
            if not fin or fin not in cierre:
                raise ErrorConfig(
                    f"El texto_cierre_razonamiento del modelo '{alias}' debe contener "
                    "la etiqueta de fin de etiquetas_razonamiento"
                )

    # Los jueces asignados a cada tarea deben existir.
    for tarea, alias in cfg["judges"]["usos"].items():
        if alias not in cfg["judges"]["jueces"]:
            raise ErrorConfig(f"El juez '{alias}' (tarea {tarea}) no está en judges.yaml > jueces")

    # LoRA: el modelo debe existir, ser local y tener el modo indicado.
    _exigir_claves(cfg["lora"], ["modelo", "modo", "r", "alpha", "dropout", "modulos", "epocas",
                                 "tasa_aprendizaje", "lote", "acumulacion", "max_tokens"], "lora.yaml")
    modelo_lora = obtener_modelo(cfg, cfg["lora"]["modelo"])
    if modelo_lora["backend"] != "hf_local":
        raise ErrorConfig("lora.yaml: el modelo a ajustar debe usar el backend hf_local")
    if cfg["lora"]["modo"] not in modelo_lora["modos"]:
        raise ErrorConfig(f"lora.yaml: el modo '{cfg['lora']['modo']}' no existe en ese modelo")

    # Estadística: correcciones conocidas y comparaciones entre experimentos que existen.
    _exigir_claves(cfg["stats"], ["metricas", "correccion", "alfa", "comparaciones"], "stats.yaml")
    if cfg["stats"]["correccion"] not in ("holm", "bh"):
        raise ErrorConfig("stats.yaml: correccion debe ser 'holm' o 'bh'")
    experimentos = set(listar_experimentos(cfg))
    for comparacion in cfg["stats"]["comparaciones"]:
        for lado in ("a", "b"):
            if comparacion[lado] not in experimentos:
                raise ErrorConfig(f"stats.yaml: el experimento {comparacion[lado]} no existe")
    desconocidas = set(cfg["stats"]["metricas"]) - set(cfg["metrics"]["metricas"])
    if desconocidas:
        raise ErrorConfig(f"stats.yaml: métricas que no están en metrics.yaml: {desconocidas}")

    # Gráficos: medidas con el sentido de "mejor" conocido.
    _exigir_claves(cfg["figures"], ["formatos", "dpi", "medidas_clave", "matriz", "colores"], "figures.yaml")
    for medida in cfg["figures"]["medidas_clave"] + cfg["figures"]["matriz"]:
        _exigir_claves(medida, ["medida", "etiqueta", "mejor"], "figures.yaml (medida)")
        if medida["mejor"] not in ("alto", "bajo", "uno"):
            raise ErrorConfig(f"figures.yaml: mejor debe ser alto, bajo o uno ({medida['medida']})")
        if "." not in medida["medida"]:
            raise ErrorConfig(f"figures.yaml: la medida va como metrica.submetrica ({medida['medida']})")

    # Anotación humana (F8).
    anotacion = cfg["annotation"]
    _exigir_claves(anotacion, ["experimentos", "sistemas_por_consulta", "notas_entidades",
                               "entidades_por_nota", "anotadores", "estados", "gravedades",
                               "medidas_p5", "referencias_humanas", "bootstrap_repeticiones"],
                   "annotation.yaml")
    if len(anotacion["anotadores"]) != 2:
        raise ErrorConfig("annotation.yaml: anotadores debe tener exactamente 2 nombres")
    if len(anotacion["experimentos"]) % anotacion["sistemas_por_consulta"]:
        raise ErrorConfig("annotation.yaml: el nº de experimentos debe ser múltiplo de sistemas_por_consulta")
    # consultas_por_subconjunto es opcional. Si está, debe ser un múltiplo del nº de grupos de
    # sistemas, para que todos los sistemas salgan las mismas veces.
    consultas = anotacion.get("consultas_por_subconjunto")
    if consultas is not None:
        grupos = len(anotacion["experimentos"]) // anotacion["sistemas_por_consulta"]
        if not isinstance(consultas, int) or consultas < 1 or consultas % grupos:
            raise ErrorConfig(f"annotation.yaml: consultas_por_subconjunto debe ser un entero positivo "
                              f"múltiplo de {grupos} (nº de experimentos / sistemas_por_consulta)")

    # Un encabezado no puede pertenecer a dos bloques a la vez.
    vistos: dict[str, str] = {}
    for bloque, encabezados in cfg["sections"]["encabezados"].items():
        for encabezado in encabezados:
            if encabezado in vistos:
                raise ErrorConfig(
                    f"El encabezado '{encabezado}' está en dos bloques: {vistos[encabezado]} y {bloque}"
                )
            vistos[encabezado] = bloque


def validar_experimento(experimento: dict, cfg: dict) -> None:
    """Comprueba que un experimento usa un modelo, un modo y un split que existen."""
    nombre = experimento.get("id", "?")
    _exigir_claves(
        experimento,
        ["id", "modelo", "modo", "estrategia", "k", "lora", "splits"],
        f"el experimento {nombre}",
    )
    modelo = obtener_modelo(cfg, experimento["modelo"])
    if experimento["modo"] not in modelo["modos"]:
        raise ErrorConfig(
            f"El experimento {nombre} usa el modo '{experimento['modo']}', "
            f"que no existe en el modelo '{experimento['modelo']}'"
        )
    if experimento["k"] not in (0, 1, 3):
        raise ErrorConfig(f"El experimento {nombre} tiene k={experimento['k']}; se espera 0, 1 o 3")
    for split in experimento["splits"]:
        if split not in cfg["project"]["splits"]:
            raise ErrorConfig(f"El experimento {nombre} usa el split '{split}', que no existe")
