"""Ejecución de un experimento de generación (secciones 3, 5 y 9).

Flujo de `ejecutar_experimento(cfg, "E3", "valid")`:

    configs/experiments/E3.yaml ─► modelo, modo, k
    data/raw (split "valid")    ─► consultas
    data/raw (split "train")    ─► ejemplos (3 por subconjunto, semilla 42)
                                       │
            para cada consulta:        ▼
              mensajes = prompt + k ejemplos + transcripción   (prompts.py)
              respuesta = backend.generate(mensajes, ...)      (backends/)
              limpia = limpiar_salida(respuesta.texto)         (postprocess.py)
              se añade una línea a predictions/<run_id>/predictions.jsonl
                                       │
                                       ▼
    predictions/<run_id>/predictions.jsonl  (una línea JSON por nota)
    predictions/<run_id>/meta.json          (fecha, commit, configuración, huella del prompt...)

Reanudar (--resume): si la ejecución se corta, se vuelve a lanzar con el mismo run_id y
se saltan las notas que ya están en predictions.jsonl. Nunca se sobrescribe nada.
"""

from __future__ import annotations

import copy
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from acinotes.backends import crear_backend
from acinotes.config import cargar_experimento, obtener_modelo, ruta
from acinotes.costs import coste_llamada, precios_de
from acinotes.data import cargar_split
from acinotes.examples import ejemplos_para, ids_seleccion, seleccionar_ejemplos
from acinotes.naming import crear_carpeta_ejecucion, crear_run_id, separar_run_id
from acinotes.postprocess import limpiar_salida
from acinotes.prompts import construir_mensajes, huella_prompt
from acinotes.provenance import commit_git, info_hardware, versiones_librerias

FICHERO_PREDICCIONES = "predictions.jsonl"
FICHERO_META = "meta.json"
LIBRERIAS_REGISTRADAS = ["torch", "transformers", "bitsandbytes", "peft", "accelerate",
                         "google-genai", "openai", "pyyaml"]
# Partes de meta.json que deben coincidir para poder reanudar una ejecución.
CLAVES_COMPARABLES = ["experimento", "split", "modelo", "huella_prompt", "ejemplos",
                      "semilla_base", "adaptador"]


# ---------------------------------------------------------------------------
# 1. Piezas pequeñas
# ---------------------------------------------------------------------------
def semilla_de_nota(semilla_base: int, file: str) -> int:
    """Semilla fija para cada nota, calculada a partir de la semilla global y su id.

    Depende solo de (semilla, id): da igual el orden en que se generen las notas
    o si la ejecución se reanuda. Ejemplo: semilla_de_nota(42, "D2N068-virtassist")
    siempre devuelve el mismo número.
    """
    huella = hashlib.sha256(f"{semilla_base}:{file}".encode("utf-8")).hexdigest()
    # int(texto, 16) convierte un número hexadecimal en entero; 8 cifras hex = 32 bits.
    return int(huella[:8], 16)


def sistema_y_variante(experimento: dict, cfg_modelo: dict) -> tuple[str, str]:
    """Los campos `system` y `variant` del run_id.

    Ejemplo: few-shot, k=3, modo nothink, sufijo 4bit  ->  ("fewshot", "k3-nothink-4bit")
    """
    sistema = "lora" if experimento["lora"] else experimento["estrategia"].replace("-", "")
    partes = [f"k{experimento['k']}", experimento["modo"]]
    if cfg_modelo.get("sufijo_variante"):
        partes.append(cfg_modelo["sufijo_variante"])
    return sistema, "-".join(partes)


def elegir_muestra(consultas: list, n: int, subconjuntos: list[str]) -> list:
    """Elige n consultas repartidas por subconjunto, por turnos (aci, virtassist, virtscribe, aci...).

    Sirve para las pruebas cortas (p. ej. 3 notas = una de cada subconjunto).
    """
    # Una "cola" de consultas por subconjunto, en el orden del fichero.
    colas = {s: [c for c in consultas if c.subset == s] for s in subconjuntos}
    muestra = []
    while len(muestra) < n and any(colas.values()):
        for s in subconjuntos:
            if colas[s] and len(muestra) < n:
                # .pop(0) saca el primer elemento de la lista.
                muestra.append(colas[s].pop(0))
    return muestra


def preparar_cfg_generacion(cfg_modelo: dict, cfg_modo: dict, semilla: int) -> dict:
    """Junta lo que necesita backend.generate() (ver backends/base.py)."""
    return {
        "parametros": dict(cfg_modo.get("parametros") or {}),
        "enable_thinking": bool(cfg_modo.get("enable_thinking", False)),
        "max_tokens_nota": cfg_modelo["max_tokens_nota"],
        "max_tokens_razonamiento": cfg_modelo.get("max_tokens_razonamiento", 0),
        "semilla": semilla,
    }


def mensajes_que_caben(backend, consulta, ejemplos: list, cfg: dict, cfg_modelo: dict,
                       cfg_generacion: dict) -> tuple[list, list]:
    """Construye el prompt; si no cabe en el contexto, quita ejemplos desde el último (sección 5).

    Devuelve (mensajes, ejemplos_usados).
    """
    limite = cfg_modelo.get("max_tokens_contexto")
    # Espacio que hay que reservar para la salida (nota + razonamiento si lo hay).
    reserva = cfg_generacion["max_tokens_nota"]
    if cfg_generacion["enable_thinking"]:
        reserva += cfg_generacion["max_tokens_razonamiento"]

    usados = list(ejemplos)
    while True:
        mensajes = construir_mensajes(consulta.src, usados, cfg["prompts"])
        if limite is None:
            return mensajes, usados
        if backend.contar_tokens(mensajes, cfg_generacion) + reserva <= limite or not usados:
            return mensajes, usados
        quitado = usados.pop()   # .pop() sin número saca el ÚLTIMO elemento
        print(f"  AVISO {consulta.file}: el prompt no cabe; se quita el ejemplo {quitado.file}")


# ---------------------------------------------------------------------------
# 2. meta.json y reanudación
# ---------------------------------------------------------------------------
def _crear_meta(run_id, experimento, split, alias, cfg_modelo, cfg, seleccion, adaptador,
                backend_forzado, limite) -> dict:
    return {
        "run_id": run_id,
        "fecha_inicio": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "experimento": experimento,
        "split": split,
        "modelo": {"alias": alias, **cfg_modelo},
        "huella_prompt": huella_prompt(cfg["prompts"]),
        "ejemplos": ids_seleccion(seleccion),
        "semilla_base": cfg["project"]["semilla"],
        # Precios usados para el coste (con su fecha y fuente), o None si es un modelo local.
        "precios": precios_de(cfg, alias),
        "moneda": cfg["prices"].get("moneda"),
        "adaptador": adaptador,
        "backend_forzado": backend_forzado,
        "limite": limite,
        "commit_git": commit_git(cfg["raiz"]),
        "hardware": info_hardware(),
        "versiones": versiones_librerias(LIBRERIAS_REGISTRADAS),
    }


def _comprobar_meta_compatible(meta_guardada: dict, meta_nueva: dict) -> None:
    """Al reanudar, la configuración debe ser la misma que la de la ejecución original."""
    for clave in CLAVES_COMPARABLES:
        # json.dumps(..., sort_keys=True) permite comparar diccionarios sin que importe el orden.
        if json.dumps(meta_guardada.get(clave), sort_keys=True, default=str) != \
           json.dumps(meta_nueva.get(clave), sort_keys=True, default=str):
            raise ValueError(
                f"No se puede reanudar: '{clave}' ha cambiado respecto a la ejecución original."
            )


def leer_predicciones(carpeta: Path) -> list[dict]:
    """Lee predictions.jsonl: una línea = un registro JSON."""
    ruta_fichero = Path(carpeta) / FICHERO_PREDICCIONES
    if not ruta_fichero.exists():
        return []
    registros = []
    with open(ruta_fichero, encoding="utf-8") as f:
        for linea in f:
            if linea.strip():
                registros.append(json.loads(linea))
    return registros


def listar_ejecuciones(cfg: dict) -> list[dict]:
    """Todas las ejecuciones de predictions/, con su experimento, split y nº de notas.

    Devuelve [{"run_id", "experimento", "split", "n_notas", "limite", "adaptador",
    "backend_forzado"}, ...] ordenado por run_id.
    Lee el meta.json de cada carpeta; las carpetas sin meta.json se ignoran.
    """
    ejecuciones = []
    carpeta_base = ruta(cfg, "predicciones")
    if not carpeta_base.exists():
        return []
    for carpeta in sorted(c for c in carpeta_base.iterdir() if c.is_dir()):
        ruta_meta = carpeta / FICHERO_META
        if not ruta_meta.exists():
            continue
        with open(ruta_meta, encoding="utf-8") as f:
            meta = json.load(f)
        ejecuciones.append({"run_id": carpeta.name, "experimento": meta["experimento"]["id"],
                            "split": meta["split"], "n_notas": len(leer_predicciones(carpeta)),
                            "limite": meta.get("limite"), "adaptador": meta.get("adaptador"),
                            "backend_forzado": meta.get("backend_forzado")})
    return ejecuciones


# ---------------------------------------------------------------------------
# 3. El experimento completo
# ---------------------------------------------------------------------------
def ejecutar_experimento(cfg: dict, id_experimento: str, split: str, limite: int | None = None,
                         reanudar: str | None = None, adaptador: str | None = None,
                         forzar_backend: str | None = None) -> Path:
    """Genera las notas de un experimento en un split. Devuelve la carpeta de predicciones.

    Parámetros:
        id_experimento  "E1" ... "E9"
        split           "valid", "test1"...
        limite          generar solo n notas (repartidas por subconjunto); None = todas
        reanudar        run_id de una ejecución anterior que se quiere continuar
        adaptador       carpeta del adaptador LoRA (experimentos con lora: true)
        forzar_backend  usar otro backend (p. ej. "dummy" para probar sin GPU)
    """
    experimento = cargar_experimento(id_experimento, cfg)
    if split not in experimento["splits"]:
        raise ValueError(f"El experimento {id_experimento} no se define para el split '{split}'")
    if experimento["lora"] and not adaptador:
        raise ValueError(f"{id_experimento} usa LoRA: indica la carpeta del adaptador (fase F5)")

    alias = experimento["modelo"]
    # deepcopy: copia independiente, para poder cambiar el backend sin tocar `cfg`.
    cfg_modelo = copy.deepcopy(obtener_modelo(cfg, alias))
    if forzar_backend:
        cfg_modelo["backend"] = forzar_backend
    cfg_modo = cfg_modelo["modos"][experimento["modo"]]

    # Datos y ejemplos.
    consultas = cargar_split(cfg, split)
    if limite:
        consultas = elegir_muestra(consultas, limite, cfg["project"]["subconjuntos"])
    seleccion = seleccionar_ejemplos(
        cargar_split(cfg, "train"), cfg["project"]["subconjuntos"], cfg["project"]["semilla"],
    )

    # Carpeta y meta.json.
    sistema, variante = sistema_y_variante(experimento, cfg_modelo)
    run_id = reanudar or crear_run_id(split, sistema, alias, variante)
    carpeta = crear_carpeta_ejecucion(ruta(cfg, "predicciones"), run_id, reanudar=bool(reanudar))
    meta = _crear_meta(run_id, experimento, split, alias, cfg_modelo, cfg, seleccion,
                       adaptador, forzar_backend, limite)
    ruta_meta = carpeta / FICHERO_META
    if ruta_meta.exists():
        with open(ruta_meta, encoding="utf-8") as f:
            _comprobar_meta_compatible(json.load(f), meta)
    else:
        with open(ruta_meta, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False, default=str)

    hechas = {registro["file"] for registro in leer_predicciones(carpeta)}
    pendientes = [c for c in consultas if c.file not in hechas]
    print(f"{run_id}: {len(pendientes)} notas pendientes ({len(hechas)} ya hechas)")
    if not pendientes:
        return carpeta

    precios = precios_de(cfg, alias)
    coste_total = 0.0
    backend = crear_backend(alias, cfg_modelo, cfg, adaptador=adaptador)
    try:
        # "a" = añadir al final del fichero sin borrar lo que ya hay.
        with open(carpeta / FICHERO_PREDICCIONES, "a", encoding="utf-8") as salida:
            # enumerate(lista, 1) da parejas (número, elemento) empezando en 1.
            for numero, consulta in enumerate(pendientes, 1):
                semilla = semilla_de_nota(cfg["project"]["semilla"], consulta.file)
                cfg_generacion = preparar_cfg_generacion(cfg_modelo, cfg_modo, semilla)
                ejemplos = ejemplos_para(consulta, seleccion, experimento["k"])
                mensajes, usados = mensajes_que_caben(
                    backend, consulta, ejemplos, cfg, cfg_modelo, cfg_generacion,
                )

                respuesta = backend.generate(mensajes, cfg_generacion)
                limpia = limpiar_salida(
                    respuesta.texto, cfg["sections"],
                    etiquetas=cfg_modelo.get("etiquetas_razonamiento"),
                    razonamiento=respuesta.razonamiento,
                )

                registro = {
                    "file": consulta.file,
                    "subset": consulta.subset,
                    "examples": [e.file for e in usados],
                    "examples_dropped": len(ejemplos) - len(usados),
                    "pred_raw": respuesta.texto,
                    "pred": limpia["nota"],
                    "reasoning": limpia["razonamiento"],
                    "ref": consulta.tgt,
                    "tokens": {
                        "input": respuesta.tokens_entrada,
                        "note": respuesta.tokens_nota,
                        "reasoning": respuesta.tokens_razonamiento,
                    },
                    "length_words": len(limpia["nota"].split()),
                    "seconds": round(respuesta.segundos, 3),
                    "finish_reason": respuesta.motivo_fin,
                    "hit_limit": respuesta.motivo_fin == "length",
                    "reasoning_truncated": respuesta.razonamiento_truncado
                                           or limpia["razonamiento_truncado"],
                    "seed": semilla,
                    # Coste de esta nota (None si el modelo no tiene precio por token).
                    "cost": coste_llamada(
                        precios, respuesta.tokens_entrada,
                        respuesta.tokens_nota + respuesta.tokens_razonamiento,
                    ),
                }
                if registro["cost"] is not None:
                    coste_total += registro["cost"]
                salida.write(json.dumps(registro, ensure_ascii=False) + "\n")
                # flush() escribe ya en disco: si Colab se corta, lo hecho no se pierde.
                salida.flush()

                aviso = " ¡LÍMITE!" if registro["hit_limit"] else ""
                coste = f", {registro['cost']:.4f} $" if registro["cost"] is not None else ""
                print(f"  [{numero}/{len(pendientes)}] {consulta.file}: "
                      f"{registro['seconds']:.1f} s, {respuesta.tokens_nota} tokens de nota{coste}{aviso}")
        if precios:
            print(f"Coste de esta ejecución: {coste_total:.4f} {cfg['prices'].get('moneda', '')}")
    finally:
        # `finally` se ejecuta siempre, aunque haya un error: la GPU se libera igualmente.
        backend.liberar()
    return carpeta


# ---------------------------------------------------------------------------
# 4. Completar un experimento (empezar, reanudar o no hacer nada)
# ---------------------------------------------------------------------------
def huella_adaptador(adaptador: str | None) -> str | None:
    """Identifica un adaptador por sus dos últimas carpetas: "<run_id del entrenamiento>/mejor".

    La ruta completa cambia según quién la abra en Colab (la carpeta propia está en
    /content/drive/MyDrive/..., la compartida en /content/drive/.shortcut-targets-by-id/...),
    pero estas dos carpetas son siempre las mismas.
    Path(...).parts (de pathlib) parte una ruta en sus carpetas.
    """
    if not adaptador:
        return None
    return "/".join(Path(adaptador).parts[-2:])


def elegir_accion(ejecuciones: list[dict], id_experimento: str, split: str, total: int,
                  adaptador: str | None = None, forzar_backend: str | None = None) -> tuple[str, dict | None]:
    """Decide qué hacer con un experimento. Función pura (se prueba sin GPU).

    Se miran solo las ejecuciones del mismo experimento y split, SIN límite (las pruebas
    de pocas notas no cuentan), con el mismo adaptador y el mismo backend forzado.
    Devuelve:
        ("completo", fila)   ya hay una con todas las notas: no hacer nada
        ("reanudar", fila)   hay alguna a medias: continuar la más reciente
        ("empezar", None)    no hay ninguna
    """
    candidatas = [fila for fila in ejecuciones
                  if fila["experimento"] == id_experimento and fila["split"] == split
                  and not fila.get("limite")
                  and huella_adaptador(fila.get("adaptador")) == huella_adaptador(adaptador)
                  and fila.get("backend_forzado") == forzar_backend]
    if not candidatas:
        return "empezar", None
    # La más reciente: el run_id acaba en la fecha (AAAAMMDDTHHMMZ), que ordenada como
    # texto va de la más antigua a la más reciente.
    def fecha(fila):
        return separar_run_id(fila["run_id"])["stamp"]
    completas = [fila for fila in candidatas if fila["n_notas"] >= total]
    if completas:
        return "completo", max(completas, key=fecha)
    return "reanudar", max(candidatas, key=fecha)


def generar_completo(cfg: dict, id_experimento: str, split: str = "valid",
                     adaptador: str | None = None, forzar_backend: str | None = None) -> Path:
    """Deja un experimento con TODAS las notas del split. Devuelve la carpeta de predicciones.

    - Si ya hay una ejecución completa, no hace nada (no gasta GPU).
    - Si hay una a medias (p. ej. se cortó la sesión de Colab), la reanuda.
    - Si no hay ninguna, empieza una nueva.

    Pensada para lanzar varias veces la misma celda hasta que todo esté hecho:
        for e in ["E1", "E2", "E3"]:
            generar_completo(cfg, e, "test1")
    """
    total = len(cargar_split(cfg, split))
    accion, fila = elegir_accion(listar_ejecuciones(cfg), id_experimento, split, total,
                                 adaptador, forzar_backend)
    carpeta_base = ruta(cfg, "predicciones")
    if accion == "completo":
        print(f"{id_experimento} ({split}): ya está completo ({total} notas) en {fila['run_id']}. No hago nada.")
        return carpeta_base / fila["run_id"]
    if accion == "reanudar":
        if adaptador and fila.get("adaptador") != adaptador:
            # Mismo adaptador, pero abierto desde otra ruta (p. ej. otra cuenta de Colab):
            # la reanudación exige la ruta guardada en meta.json.
            raise ValueError(
                f"{fila['run_id']} se empezó con el adaptador en '{fila.get('adaptador')}'. "
                "Para reanudarla, pasa esa misma ruta (o continúa desde la misma cuenta de Colab).")
        print(f"{id_experimento} ({split}): reanudo {fila['run_id']} ({fila['n_notas']} de {total} notas)")
        return ejecutar_experimento(cfg, id_experimento, split, reanudar=fila["run_id"],
                                    adaptador=adaptador, forzar_backend=forzar_backend)
    print(f"{id_experimento} ({split}): no hay ninguna ejecución; empiezo una nueva")
    return ejecutar_experimento(cfg, id_experimento, split, adaptador=adaptador,
                                forzar_backend=forzar_backend)
