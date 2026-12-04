"""Ajuste fino con LoRA (QLoRA) del modelo pequeño (fase F5, sección 6).

Idea de LoRA en una frase: en lugar de cambiar los miles de millones de pesos del modelo,
se congelan y se añaden, en algunas capas, dos matrices pequeñas (A y B, de "rango" r)
cuyo producto se suma a la salida de la capa. Solo se entrenan esas matrices: el
"adaptador". Pesa unos pocos MB y se guarda aparte del modelo.
QLoRA = lo mismo, pero con el modelo base comprimido a 4 bits para que quepa en la T4.

Flujo de este módulo:

    train (67 consultas) ──► tokenizar: prompt de E6 (zero-shot, sin thinking) + nota real
    valid (20 consultas) ──►     · etiquetas = -100 en el prompt (no cuenta en la pérdida)
                                 · ejemplos de más de max_tokens: se EXCLUYEN (no se cortan)
                                      │
                                      ▼
            modelo en 4 bits + LoRA ──► Trainer de Hugging Face, 3 épocas
                                      │   al final de cada época: pérdida en valid y
                                      │   punto de control (checkpoint) del adaptador
                                      ▼
            adapters/<run_id>/
                checkpoints/checkpoint-<paso>/   un adaptador por época
                mejor/                           el de la época con menor pérdida en valid
                meta.json                        configuración, pérdidas, época elegida...

El adaptador de `mejor/` se usa luego en E6:
    ejecutar_experimento(cfg, "E6", "valid", adaptador=".../mejor")

Hay dos tipos de funciones:
- "puras" (elegir_modulos, construir_ejemplo, rellenar, perdidas_por_epoca, mejor_epoca...):
  solo trabajan con listas y números; se prueban sin GPU (tests/test_lora.py);
- "pesadas" (inspeccionar_modulos, entrenar_lora): importan torch, transformers y peft
  DENTRO de la función, para que este fichero se pueda importar sin esas librerías.
  Necesitan GPU (salvo inspeccionar_modulos) y solo se pueden comprobar en Colab.

Aquí no se nombra ningún modelo: todo sale de configs/lora.yaml y configs/models.yaml.

Términos:
- *época*: una pasada completa por todos los ejemplos de entrenamiento.
- *pérdida* (loss): cuánto se equivoca el modelo al predecir el siguiente token de la nota
  real; cuanto más baja, mejor. Se mide en train (para aprender) y en valid (para elegir).
- *paso* (step): una actualización de los pesos. Con lote 1 y acumulación 4, un paso = 4 ejemplos.
- *-100*: valor especial de las etiquetas que la función de pérdida de torch ignora.
"""

from __future__ import annotations

import gc
import json
import math
from datetime import datetime, timezone
from pathlib import Path

from acinotes.config import obtener_modelo, ruta
from acinotes.data import cargar_split
from acinotes.generate import elegir_muestra
from acinotes.naming import crear_carpeta_ejecucion, crear_run_id
from acinotes.prompts import construir_mensajes, huella_prompt
from acinotes.provenance import commit_git, info_hardware, versiones_librerias

# Valor que la pérdida ignora (convención de torch y transformers).
IGNORAR = -100
FICHERO_META = "meta.json"
CARPETA_CHECKPOINTS = "checkpoints"
CARPETA_MEJOR = "mejor"
LIBRERIAS_REGISTRADAS = ["torch", "transformers", "bitsandbytes", "peft", "accelerate", "pyyaml"]
# Partes de la configuración que deben coincidir para reanudar un entrenamiento.
CLAVES_COMPARABLES = ["lora", "modelo", "huella_prompt", "limite", "modulos_objetivo"]


# ---------------------------------------------------------------------------
# 1. Funciones puras (se prueban sin GPU)
# ---------------------------------------------------------------------------
def sufijos_objetivo(cfg_lora: dict) -> list[str]:
    """Finales de nombre de los módulos donde se pone LoRA: atención y, si se pide, MLP."""
    sufijos = list(cfg_lora["modulos"])
    if cfg_lora.get("incluir_mlp"):
        sufijos += list(cfg_lora.get("modulos_mlp", []))
    return sufijos


def elegir_modulos(nombres: list[str], sufijos: list[str], excluir: list[str]) -> list[str]:
    """Nombres completos de los módulos donde se añade LoRA.

    Un módulo se elige si el ÚLTIMO trozo de su nombre (tras el último punto) está en
    `sufijos` y su nombre no contiene ninguno de los textos de `excluir`.

    Ejemplo:
        nombres = ["model.language_model.layers.3.self_attn.q_proj",
                   "model.visual.blocks.0.attn.q_proj",
                   "model.language_model.layers.3.mlp.up_proj"]
        elegir_modulos(nombres, ["q_proj"], ["visual"])
            -> ["model.language_model.layers.3.self_attn.q_proj"]
    """
    elegidos = []
    for nombre in nombres:
        # .rsplit(".", 1) parte el texto por el ÚLTIMO punto: "a.b.c" -> ["a.b", "c"].
        final = nombre.rsplit(".", 1)[-1]
        if final not in sufijos:
            continue
        # any(...) es True si alguna de las condiciones lo es.
        if any(texto in nombre for texto in excluir):
            continue
        elegidos.append(nombre)
    return elegidos


def resumen_sufijos(nombres: list[str], excluir: list[str]) -> dict:
    """Cuenta cuántas capas lineales hay con cada final de nombre (sin las excluidas).

    Sirve para ver de un vistazo la estructura del modelo, p. ej.
    {"q_proj": 8, "in_proj_qkv": 24, ...}: en un modelo híbrido, la atención "clásica"
    solo está en parte de las capas.
    """
    cuentas: dict[str, int] = {}
    for nombre in nombres:
        if any(texto in nombre for texto in excluir):
            continue
        final = nombre.rsplit(".", 1)[-1]
        # .get(clave, 0) devuelve 0 si la clave aún no está en el diccionario.
        cuentas[final] = cuentas.get(final, 0) + 1
    # sorted(..., key=...) ordena; aquí, de más frecuente a menos.
    return dict(sorted(cuentas.items(), key=lambda par: (-par[1], par[0])))


def construir_ejemplo(ids_prompt: list[int], ids_respuesta: list[int], max_tokens: int) -> dict | None:
    """Une prompt y respuesta en un ejemplo de entrenamiento; None si no cabe.

    - input_ids: los tokens de prompt + respuesta, seguidos.
    - labels:    lo que el modelo debe aprender a predecir. En el prompt se pone -100
                 (no cuenta para la pérdida): solo aprende a escribir la NOTA.
    - Si el total pasa de max_tokens, se devuelve None: el ejemplo se excluye entero
      (la guía pide excluir, no cortar, para no enseñarle notas incompletas).

    Ejemplo: construir_ejemplo([1, 2, 3], [7, 8], 10)
        -> {"input_ids": [1, 2, 3, 7, 8], "labels": [-100, -100, -100, 7, 8]}
    """
    if len(ids_prompt) + len(ids_respuesta) > max_tokens:
        return None
    return {
        "input_ids": list(ids_prompt) + list(ids_respuesta),
        "labels": [IGNORAR] * len(ids_prompt) + list(ids_respuesta),
    }


def rellenar(lote: list[dict], id_relleno: int) -> dict:
    """Junta varios ejemplos de distinta longitud en listas de la misma longitud.

    Se añaden tokens de relleno por la derecha hasta la longitud del más largo:
    - input_ids:      relleno con id_relleno
    - labels:         relleno con -100 (no cuenta)
    - attention_mask: 1 en los tokens reales, 0 en el relleno (el modelo no los "mira")

    Con lote 1 (lo configurado) no hace falta rellenar, pero la función vale para cualquier lote.
    Devuelve listas de Python; el "collator" del Trainer las convierte en tensores.
    """
    longitud = max(len(ejemplo["input_ids"]) for ejemplo in lote)
    resultado = {"input_ids": [], "labels": [], "attention_mask": []}
    for ejemplo in lote:
        falta = longitud - len(ejemplo["input_ids"])
        resultado["input_ids"].append(ejemplo["input_ids"] + [id_relleno] * falta)
        resultado["labels"].append(ejemplo["labels"] + [IGNORAR] * falta)
        resultado["attention_mask"].append([1] * len(ejemplo["input_ids"]) + [0] * falta)
    return resultado


def pasos_totales(n_ejemplos: int, lote: int, acumulacion: int, epocas: int) -> int:
    """Número de actualizaciones de pesos en todo el entrenamiento.

    math.ceil (de serie en Python) redondea hacia arriba: 67 ejemplos / 4 por paso = 16,75 -> 17.
    """
    return math.ceil(n_ejemplos / (lote * acumulacion)) * epocas


def pasos_calentamiento(total: int, proporcion: float) -> int:
    """Pasos de "calentamiento": la tasa de aprendizaje sube poco a poco al principio."""
    return math.ceil(total * proporcion)


def perdidas_por_epoca(log_history: list[dict]) -> list[dict]:
    """Resume el historial del Trainer en una fila por época.

    `log_history` es la lista de registros que el Trainer va guardando, por ejemplo:
        {"loss": 1.9, "epoch": 0.24, "step": 5}            (pérdida de entrenamiento)
        {"eval_loss": 1.4, "epoch": 1.0, "step": 17}       (pérdida en valid al final de la época)
    Devuelve:
        [{"epoca": 1, "paso": 17, "eval_loss": 1.4, "train_loss": 1.7}, ...]
    donde train_loss es la media de las pérdidas de entrenamiento registradas en esa época.
    """
    filas = []
    inicio_epoca = 0.0
    for registro in log_history:
        if "eval_loss" not in registro:
            continue
        fin_epoca = registro["epoch"]
        perdidas_train = [r["loss"] for r in log_history
                          if "loss" in r and inicio_epoca < r["epoch"] <= fin_epoca]
        filas.append({
            # round() de serie: 1.0000001 -> 1
            "epoca": round(fin_epoca),
            "paso": registro.get("step"),
            "eval_loss": registro["eval_loss"],
            "train_loss": sum(perdidas_train) / len(perdidas_train) if perdidas_train else None,
        })
        inicio_epoca = fin_epoca
    return filas


def mejor_epoca(filas: list[dict]) -> dict:
    """La fila con menor pérdida en valid (si empatan, la primera)."""
    if not filas:
        raise ValueError("No hay pérdidas de validación: ¿se ha evaluado al final de cada época?")
    # min(lista, key=función) devuelve el elemento con el menor valor de la función.
    return min(filas, key=lambda fila: fila["eval_loss"])


def variante_lora(cfg_lora: dict, cfg_modelo: dict, limite: int | None) -> str:
    """Campo `variant` del run_id, p. ej. "r16-a32-e3-4bit" (o "...-mlp", "...-lim4")."""
    variante = f"r{cfg_lora['r']}-a{cfg_lora['alpha']}-e{cfg_lora['epocas']}"
    if cfg_lora.get("incluir_mlp"):
        variante += "-mlp"
    if limite:
        variante += f"-lim{limite}"
    if cfg_modelo.get("sufijo_variante"):
        variante += f"-{cfg_modelo['sufijo_variante']}"
    return variante


def comprobar_meta_compatible(meta_guardada: dict, meta_nueva: dict) -> None:
    """Al reanudar, la configuración debe ser la misma que la del entrenamiento original."""
    for clave in CLAVES_COMPARABLES:
        if json.dumps(meta_guardada.get(clave), sort_keys=True, default=str) != \
           json.dumps(meta_nueva.get(clave), sort_keys=True, default=str):
            raise ValueError(f"No se puede reanudar: '{clave}' ha cambiado respecto al original.")


# ---------------------------------------------------------------------------
# 2. Inspección de módulos sin pesos ni GPU (hito H0 de F5)
# ---------------------------------------------------------------------------
def nombres_capas_lineales(modelo) -> list[str]:
    """Nombres de todas las capas lineales del modelo.

    named_modules() (de torch) recorre todas las piezas del modelo con su nombre completo.
    isinstance(m, torch.nn.Linear) es True para capas lineales; las capas de 4 bits de
    bitsandbytes (Linear4bit) son "hijas" de nn.Linear, así que también cuentan.
    """
    import torch

    return [nombre for nombre, modulo in modelo.named_modules()
            if isinstance(modulo, torch.nn.Linear)]


def inspeccionar_modulos(cfg: dict) -> dict:
    """Muestra qué módulos recibirían LoRA, SIN descargar los pesos ni usar GPU.

    - AutoConfig.from_pretrained (transformers) descarga solo config.json (unos KB).
    - init_empty_weights (de la librería accelerate) crea el modelo "vacío": con su
      estructura y nombres, pero sin memoria para los pesos. Así se ve la arquitectura
      en segundos, incluso en un entorno sin GPU.

    Devuelve {"sufijos": {final: cuántas}, "objetivo": [nombres elegidos],
              "excluidos": {final: cuántas}} e imprime un resumen.
    """
    import transformers
    from accelerate import init_empty_weights

    cfg_lora = cfg["lora"]
    cfg_modelo = obtener_modelo(cfg, cfg_lora["modelo"])
    configuracion = transformers.AutoConfig.from_pretrained(cfg_modelo["model_id"])
    clase = getattr(transformers, cfg_modelo["clase_modelo"])
    with init_empty_weights():
        modelo = clase.from_config(configuracion)

    nombres = nombres_capas_lineales(modelo)
    excluir = cfg_lora.get("excluir_si_contiene", [])
    objetivo = elegir_modulos(nombres, sufijos_objetivo(cfg_lora), excluir)
    excluidos = [n for n in nombres if any(t in n for t in excluir)]

    resultado = {
        "sufijos": resumen_sufijos(nombres, excluir),
        "objetivo": objetivo,
        "excluidos": resumen_sufijos(excluidos, []),
    }
    print("Capas lineales del modelo de lenguaje (final del nombre: cuántas):")
    for final, cuantas in resultado["sufijos"].items():
        marca = "  <- LoRA" if final in sufijos_objetivo(cfg_lora) else ""
        print(f"  {final}: {cuantas}{marca}")
    print(f"Excluidas por {excluir}: {sum(resultado['excluidos'].values())} capas lineales")
    print(f"Módulos que recibirían LoRA: {len(objetivo)}")
    for nombre in objetivo[:4]:
        print("  ", nombre)
    if not objetivo:
        print("AVISO: ningún módulo coincide con lora.yaml > modulos. Revisa los nombres.")
    return resultado


# ---------------------------------------------------------------------------
# 3. Carga y tokenización (necesitan transformers; el modelo, GPU)
# ---------------------------------------------------------------------------
def _formatear_lista(mensajes: list[dict]) -> list[dict]:
    """Mismo formato de contenido que hf_local cuando models.yaml dice formato_contenido: lista."""
    return [{"role": m["role"], "content": [{"type": "text", "text": m["content"]}]}
            for m in mensajes]


def tokenizar_consultas(consultas: list, procesador, tokenizador, cfg: dict, cfg_modelo: dict,
                        id_fin: int, max_tokens: int, enable_thinking: bool) -> tuple[list, list]:
    """Convierte consultas en ejemplos de entrenamiento. Devuelve (ejemplos, excluidos).

    - El prompt es EXACTAMENTE el de E6: construir_mensajes(src, [], ...) (zero-shot) con
      la plantilla de chat del modelo, add_generation_prompt=True (deja abierto el turno del
      asistente) y el mismo enable_thinking que en la generación.
    - La respuesta es la nota real (tgt) seguida del token de fin (id_fin), para que el
      modelo aprenda también a TERMINAR la nota.
    - tokenizador(texto, add_special_tokens=False) (de transformers) convierte texto en ids
      sin añadir marcas extra: las marcas ya las pone la plantilla.
    """
    ejemplos, excluidos = [], []
    for consulta in consultas:
        mensajes = construir_mensajes(consulta.src, [], cfg["prompts"])
        if cfg_modelo.get("formato_contenido") == "lista":
            mensajes = _formatear_lista(mensajes)
        # tokenize=False: devuelve el TEXTO con las marcas de la plantilla, sin tokenizar.
        texto_prompt = procesador.apply_chat_template(
            mensajes, add_generation_prompt=True, tokenize=False, enable_thinking=enable_thinking,
        )
        ids_prompt = tokenizador(texto_prompt, add_special_tokens=False)["input_ids"]
        if not ejemplos and not excluidos:
            # Solo con la primera consulta: comprobar que el prompt da los MISMOS tokens que
            # en la generación (backends/hf_local.py tokeniza con tokenize=True). Si no,
            # el modelo se entrenaría con un prompt distinto del que verá en E6.
            ids_generacion = procesador.apply_chat_template(
                mensajes, add_generation_prompt=True, tokenize=True, return_dict=True,
                return_tensors="pt", enable_thinking=enable_thinking,
            )["input_ids"][0].tolist()
            if ids_generacion != list(ids_prompt):
                raise ValueError("El prompt de entrenamiento no coincide con el de generación "
                                 f"({len(ids_prompt)} frente a {len(ids_generacion)} tokens).")
            print(f"Tokenización comprobada: el prompt coincide con el de generación "
                  f"({len(ids_prompt)} tokens en {consulta.file}).")
        ids_respuesta = tokenizador(consulta.tgt, add_special_tokens=False)["input_ids"] + [id_fin]
        ejemplo = construir_ejemplo(ids_prompt, ids_respuesta, max_tokens)
        if ejemplo is None:
            excluidos.append({"file": consulta.file,
                              "tokens": len(ids_prompt) + len(ids_respuesta)})
        else:
            ejemplo["file"] = consulta.file
            ejemplos.append(ejemplo)
    return ejemplos, excluidos


def _cargar_modelo_4bit(cfg_modelo: dict):
    """Carga procesador, tokenizador y modelo en 4 bits, igual que backends/hf_local.py."""
    import torch
    import transformers
    from transformers import BitsAndBytesConfig

    clase_modelo = getattr(transformers, cfg_modelo["clase_modelo"])
    clase_procesador = getattr(transformers, cfg_modelo["clase_procesador"])
    dtype = getattr(torch, cfg_modelo["dtype_calculo"])
    opciones = {"device_map": "auto", "dtype": dtype}
    cuantizacion = cfg_modelo.get("cuantizacion_4bit")
    if cuantizacion:
        opciones["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=cuantizacion["tipo"],
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=cuantizacion.get("doble_cuantizacion", False),
        )
    procesador = clase_procesador.from_pretrained(cfg_modelo["model_id"])
    tokenizador = getattr(procesador, "tokenizer", procesador)
    modelo = clase_modelo.from_pretrained(cfg_modelo["model_id"], **opciones)
    return procesador, tokenizador, modelo, dtype


def _id_fin(modelo, tokenizador) -> int:
    """Primer token de fin del modelo (el que cierra el turno del asistente).

    generation_config.eos_token_id puede ser un número o una lista; si es lista, el primero
    es el de fin de turno, que es el que la generación produce al acabar la nota.
    """
    ids = modelo.generation_config.eos_token_id
    if ids is None:
        ids = tokenizador.eos_token_id
    return ids[0] if isinstance(ids, (list, tuple)) else ids


# ---------------------------------------------------------------------------
# 4. El entrenamiento completo (GPU)
# ---------------------------------------------------------------------------
def entrenar_lora(cfg: dict, reanudar: str | None = None, limite: int | None = None) -> Path:
    """Entrena el adaptador LoRA. Devuelve la carpeta del mejor adaptador (adapters/<run_id>/mejor).

    Parámetros:
        reanudar  run_id de un entrenamiento cortado: continúa desde su último checkpoint
        limite    usar solo n consultas de train y n de valid (repartidas por subconjunto),
                  para una prueba rápida; el run_id lleva "-lim<n>" para no confundirla
    """
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import Trainer, TrainingArguments
    from transformers.trainer_utils import get_last_checkpoint

    cfg_lora = cfg["lora"]
    alias = cfg_lora["modelo"]
    cfg_modelo = obtener_modelo(cfg, alias)
    cfg_modo = cfg_modelo["modos"][cfg_lora["modo"]]
    subconjuntos = cfg["project"]["subconjuntos"]

    # --- Datos. test1 no se toca: valid sirve para elegir la época (sección 6).
    consultas_train = cargar_split(cfg, "train")
    consultas_valid = cargar_split(cfg, "valid")
    if limite:
        consultas_train = elegir_muestra(consultas_train, limite, subconjuntos)
        consultas_valid = elegir_muestra(consultas_valid, limite, subconjuntos)

    # --- Carpeta: adapters/<run_id>/ (nunca se sobrescribe; se reanuda con `reanudar`).
    run_id = reanudar or crear_run_id("train", "lora", alias, variante_lora(cfg_lora, cfg_modelo, limite))
    carpeta = crear_carpeta_ejecucion(ruta(cfg, "adaptadores"), run_id, reanudar=bool(reanudar))
    carpeta_checkpoints = carpeta / CARPETA_CHECKPOINTS

    # --- Modelo y tokenización.
    procesador, tokenizador, modelo, dtype = _cargar_modelo_4bit(cfg_modelo)
    id_fin = _id_fin(modelo, tokenizador)
    pensar = cfg_modo.get("enable_thinking", False)
    entrenamiento, excl_train = tokenizar_consultas(
        consultas_train, procesador, tokenizador, cfg, cfg_modelo, id_fin, cfg_lora["max_tokens"], pensar)
    validacion, excl_valid = tokenizar_consultas(
        consultas_valid, procesador, tokenizador, cfg, cfg_modelo, id_fin, cfg_lora["max_tokens"], pensar)
    print(f"Ejemplos: train {len(entrenamiento)} (excluidos {len(excl_train)}), "
          f"valid {len(validacion)} (excluidos {len(excl_valid)})")
    for excluido in excl_train + excl_valid:
        print(f"  excluido por largo: {excluido['file']} ({excluido['tokens']} tokens)")
    if not entrenamiento or not validacion:
        raise ValueError("No quedan ejemplos de train o de valid tras excluir los largos.")

    # --- Módulos objetivo, leídos del modelo ya cargado.
    excluir = cfg_lora.get("excluir_si_contiene", [])
    objetivo = elegir_modulos(nombres_capas_lineales(modelo), sufijos_objetivo(cfg_lora), excluir)
    if not objetivo:
        raise ValueError("Ningún módulo coincide con lora.yaml > modulos (ver inspeccionar_modulos).")
    print(f"Módulos con LoRA: {len(objetivo)}")

    # --- meta.json (al empezar; se completa al terminar).
    meta = {
        "run_id": run_id,
        "fecha_inicio": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "estado": "en curso",
        "lora": cfg_lora,
        "modelo": {"alias": alias, **cfg_modelo},
        "huella_prompt": huella_prompt(cfg["prompts"]),
        "limite": limite,
        "modulos_objetivo": objetivo,
        "id_fin": id_fin,
        "ejemplos": {"train": [e["file"] for e in entrenamiento],
                     "valid": [e["file"] for e in validacion]},
        "excluidos": {"train": excl_train, "valid": excl_valid},
        "semilla": cfg["project"]["semilla"],
        "commit_git": commit_git(cfg["raiz"]),
        "hardware": info_hardware(),
        "versiones": versiones_librerias(LIBRERIAS_REGISTRADAS),
    }
    ruta_meta = carpeta / FICHERO_META
    if ruta_meta.exists():
        with open(ruta_meta, encoding="utf-8") as f:
            comprobar_meta_compatible(json.load(f), meta)
    _guardar_json(ruta_meta, meta)

    # --- LoRA sobre el modelo de 4 bits.
    # prepare_model_for_kbit_training (de peft) prepara un modelo cuantizado para entrenar:
    # congela los pesos de 4 bits, pasa a 32 bits las piezas pequeñas (normalizaciones) para
    # que el entrenamiento sea estable y activa el gradient checkpointing si se pide.
    modelo = prepare_model_for_kbit_training(
        modelo,
        use_gradient_checkpointing=cfg_lora.get("gradient_checkpointing", True),
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    # LoraConfig describe el adaptador. target_modules recibe la lista EXACTA de nombres,
    # así el codificador de visión queda fuera aunque tenga módulos con el mismo final.
    configuracion_lora = LoraConfig(
        r=cfg_lora["r"],
        lora_alpha=cfg_lora["alpha"],
        lora_dropout=cfg_lora["dropout"],
        target_modules=objetivo,
        bias="none",
        task_type="CAUSAL_LM",
    )
    # get_peft_model (de peft) añade las matrices A y B a esos módulos y congela el resto.
    modelo = get_peft_model(modelo, configuracion_lora)
    modelo.print_trainable_parameters()   # cuántos pesos se entrenan (de peft)

    # --- Parámetros del entrenamiento (TrainingArguments, de transformers).
    total = pasos_totales(len(entrenamiento), cfg_lora["lote"], cfg_lora["acumulacion"], cfg_lora["epocas"])
    argumentos = TrainingArguments(
        output_dir=str(carpeta_checkpoints),
        num_train_epochs=cfg_lora["epocas"],
        per_device_train_batch_size=cfg_lora["lote"],
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=cfg_lora["acumulacion"],
        learning_rate=cfg_lora["tasa_aprendizaje"],
        lr_scheduler_type=cfg_lora.get("programa", "cosine"),
        # Se calculan los pasos de calentamiento aquí (y no con una proporción) porque el
        # nombre de esa opción ha cambiado entre versiones de transformers.
        warmup_steps=pasos_calentamiento(total, cfg_lora.get("calentamiento", 0.0)),
        optim=cfg_lora.get("optimizador", "paged_adamw_8bit"),
        # Precisión mixta: fp16 en la T4 (no tiene bf16), según dtype_calculo de models.yaml.
        fp16=dtype == torch.float16,
        bf16=dtype == torch.bfloat16,
        gradient_checkpointing=cfg_lora.get("gradient_checkpointing", True),
        gradient_checkpointing_kwargs={"use_reentrant": False},
        # Al final de cada época: evaluar en valid y guardar un checkpoint.
        eval_strategy="epoch",
        save_strategy="epoch",
        # Al acabar, dejar cargado el checkpoint con menor eval_loss.
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=cfg_lora.get("registro_cada_pasos", 5),
        seed=cfg["project"]["semilla"],
        data_seed=cfg["project"]["semilla"],
        # Nuestros ejemplos llevan "file", que el modelo no acepta: el collator lo quita.
        remove_unused_columns=False,
        # Con un modelo de peft, el Trainer no sabe cómo se llaman las etiquetas; sin esto
        # no calcularía la pérdida en valid.
        label_names=["labels"],
        report_to="none",
    )

    id_relleno = tokenizador.pad_token_id if tokenizador.pad_token_id is not None else id_fin

    def juntar(lote: list[dict]) -> dict:
        """"Collator": convierte una lista de ejemplos en tensores para el modelo."""
        relleno = rellenar(lote, id_relleno)
        # torch.tensor (de torch) convierte listas de números en tensores.
        return {clave: torch.tensor(valor) for clave, valor in relleno.items()}

    # Trainer (de transformers) hace el bucle de entrenamiento: pasa los ejemplos por el
    # modelo, calcula la pérdida, ajusta los pesos, evalúa y guarda checkpoints.
    # Una lista de diccionarios le sirve como "dataset".
    entrenador = Trainer(
        model=modelo,
        args=argumentos,
        train_dataset=entrenamiento,
        eval_dataset=validacion,
        data_collator=juntar,
    )

    # Reanudar: get_last_checkpoint (transformers) busca el último checkpoint de la carpeta.
    ultimo = get_last_checkpoint(str(carpeta_checkpoints)) if carpeta_checkpoints.exists() else None
    if reanudar and ultimo:
        print(f"Reanudando desde {ultimo}")
    try:
        entrenador.train(resume_from_checkpoint=ultimo if reanudar else None)

        # --- Guardar el mejor adaptador y completar meta.json.
        filas = perdidas_por_epoca(entrenador.state.log_history)
        mejor = mejor_epoca(filas)
        carpeta_mejor = carpeta / CARPETA_MEJOR
        # save_pretrained (de peft) guarda SOLO el adaptador (unos MB), no el modelo entero.
        entrenador.model.save_pretrained(str(carpeta_mejor))
        meta.update({
            "estado": "terminado",
            "fecha_fin": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "perdidas": filas,
            "mejor_epoca": mejor["epoca"],
            "mejor_checkpoint": entrenador.state.best_model_checkpoint,
            "pasos": entrenador.state.global_step,
            "historial": entrenador.state.log_history,
        })
        _guardar_json(ruta_meta, meta)
        print("Pérdidas por época:")
        for fila in filas:
            marca = "  <- mejor" if fila is mejor else ""
            train = f"{fila['train_loss']:.4f}" if fila["train_loss"] is not None else "-"
            print(f"  época {fila['epoca']}: train {train}, valid {fila['eval_loss']:.4f}{marca}")
        print(f"Adaptador elegido en: {carpeta_mejor}")
        return carpeta_mejor
    finally:
        # Liberar la GPU aunque haya un error (gc = recolector de basura de Python).
        del entrenador, modelo
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def leer_meta_lora(carpeta: Path) -> dict:
    """Lee el meta.json de un entrenamiento (acepta la carpeta del run o su subcarpeta mejor/)."""
    carpeta = Path(carpeta)
    if carpeta.name == CARPETA_MEJOR:
        carpeta = carpeta.parent
    with open(carpeta / FICHERO_META, encoding="utf-8") as f:
        return json.load(f)


def listar_adaptadores(cfg: dict) -> list[dict]:
    """Entrenamientos de adapters/: [{"run_id", "estado", "mejor_epoca", "mejor"}], por run_id."""
    base = ruta(cfg, "adaptadores")
    if not base.exists():
        return []
    filas = []
    for carpeta in sorted(c for c in base.iterdir() if c.is_dir()):
        if not (carpeta / FICHERO_META).exists():
            continue
        meta = leer_meta_lora(carpeta)
        mejor = carpeta / CARPETA_MEJOR
        filas.append({"run_id": carpeta.name, "estado": meta.get("estado"),
                      "mejor_epoca": meta.get("mejor_epoca"),
                      "mejor": str(mejor) if mejor.exists() else None})
    return filas


def _guardar_json(ruta_fichero: Path, datos: dict) -> None:
    """Escribe un JSON legible (indentado, con tildes tal cual)."""
    with open(ruta_fichero, "w", encoding="utf-8") as f:
        json.dump(datos, f, indent=2, ensure_ascii=False, default=str)
