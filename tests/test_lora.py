"""Pruebas de la fase F5 que no necesitan GPU: funciones puras y configuración.

El entrenamiento en sí (entrenar_lora) y la inspección del modelo real necesitan
torch, transformers y peft (y GPU para entrenar): se comprueban en Colab (notebook 05).
"""

from __future__ import annotations

import json

import pytest

from acinotes.config import ErrorConfig, validar_config
from acinotes.naming import separar_run_id
from acinotes.train_lora import (
    IGNORAR,
    comprobar_meta_compatible,
    construir_ejemplo,
    elegir_modulos,
    leer_meta_lora,
    listar_adaptadores,
    mejor_epoca,
    pasos_calentamiento,
    pasos_totales,
    perdidas_por_epoca,
    rellenar,
    resumen_sufijos,
    sufijos_objetivo,
    variante_lora,
)

NOMBRES = [
    "model.language_model.layers.0.linear_attn.in_proj_qkv",
    "model.language_model.layers.0.linear_attn.out_proj",
    "model.language_model.layers.0.mlp.up_proj",
    "model.language_model.layers.3.self_attn.q_proj",
    "model.language_model.layers.3.self_attn.k_proj",
    "model.language_model.layers.3.self_attn.v_proj",
    "model.language_model.layers.3.self_attn.o_proj",
    "model.language_model.layers.3.mlp.up_proj",
    "model.visual.blocks.0.attn.q_proj",
    "lm_head",
]


def test_elegir_modulos_excluye_vision_y_otros():
    elegidos = elegir_modulos(NOMBRES, ["q_proj", "k_proj", "v_proj", "o_proj"], ["visual", "vision"])
    assert elegidos == [n for n in NOMBRES[3:7]]
    # Un final parecido ("out_proj") no cuenta: se compara el final completo.
    assert not any(n.endswith("out_proj") for n in elegidos)


def test_sufijos_objetivo_con_y_sin_mlp(cfg):
    lora = dict(cfg["lora"], incluir_mlp=False)
    assert sufijos_objetivo(lora) == lora["modulos"]
    lora["incluir_mlp"] = True
    assert sufijos_objetivo(lora) == lora["modulos"] + lora["modulos_mlp"]


def test_resumen_sufijos_cuenta_sin_excluidos():
    resumen = resumen_sufijos(NOMBRES, ["visual"])
    assert resumen["up_proj"] == 2
    assert resumen["q_proj"] == 1          # el de visión no cuenta
    assert list(resumen)[0] == "up_proj"   # el más frecuente primero


def test_construir_ejemplo_pone_ignorar_en_el_prompt():
    ejemplo = construir_ejemplo([1, 2, 3], [7, 8], max_tokens=10)
    assert ejemplo == {"input_ids": [1, 2, 3, 7, 8], "labels": [IGNORAR] * 3 + [7, 8]}


def test_construir_ejemplo_excluye_los_largos():
    assert construir_ejemplo([1] * 8, [2] * 3, max_tokens=10) is None
    assert construir_ejemplo([1] * 7, [2] * 3, max_tokens=10) is not None   # justo cabe


def test_rellenar_iguala_longitudes():
    lote = [{"input_ids": [1, 2, 3], "labels": [IGNORAR, 2, 3]},
            {"input_ids": [4], "labels": [4]}]
    relleno = rellenar(lote, id_relleno=0)
    assert relleno["input_ids"] == [[1, 2, 3], [4, 0, 0]]
    assert relleno["labels"] == [[IGNORAR, 2, 3], [4, IGNORAR, IGNORAR]]
    assert relleno["attention_mask"] == [[1, 1, 1], [1, 0, 0]]


def test_pasos():
    assert pasos_totales(67, lote=1, acumulacion=4, epocas=3) == 17 * 3
    assert pasos_calentamiento(51, 0.1) == 6


HISTORIAL = [
    {"loss": 2.0, "epoch": 0.5, "step": 5},
    {"loss": 1.6, "epoch": 1.0, "step": 10},
    {"eval_loss": 1.5, "epoch": 1.0, "step": 10},
    {"loss": 1.2, "epoch": 1.5, "step": 15},
    {"eval_loss": 1.3, "epoch": 2.0, "step": 20},
    {"eval_loss": 1.4, "epoch": 3.0, "step": 30},
    {"train_runtime": 100.0, "epoch": 3.0, "step": 30},
]


def test_perdidas_por_epoca_y_mejor():
    filas = perdidas_por_epoca(HISTORIAL)
    assert [f["epoca"] for f in filas] == [1, 2, 3]
    assert filas[0]["train_loss"] == pytest.approx(1.8)
    assert filas[1]["train_loss"] == pytest.approx(1.2)
    assert filas[2]["train_loss"] is None
    assert mejor_epoca(filas)["epoca"] == 2


def test_mejor_epoca_sin_datos():
    with pytest.raises(ValueError):
        mejor_epoca([])


def test_variante_y_run_id(cfg):
    from acinotes.config import obtener_modelo
    from acinotes.naming import crear_run_id

    lora = cfg["lora"]
    modelo = obtener_modelo(cfg, lora["modelo"])
    variante = variante_lora(lora, modelo, limite=None)
    assert variante.startswith(f"r{lora['r']}-a{lora['alpha']}-e{lora['epocas']}")
    assert "lim" not in variante
    assert "-lim3" in variante_lora(lora, modelo, limite=3)
    campos = separar_run_id(crear_run_id("train", "lora", lora["modelo"], variante))
    assert campos["split"] == "train" and campos["system"] == "lora"


def test_meta_incompatible_no_se_reanuda():
    base = {"lora": {"r": 16}, "modelo": {"alias": "m"}, "huella_prompt": "x",
            "limite": None, "modulos_objetivo": ["a"]}
    comprobar_meta_compatible(base, dict(base))
    with pytest.raises(ValueError):
        comprobar_meta_compatible(base, dict(base, lora={"r": 8}))


def test_config_lora_valida(cfg):
    validar_config(cfg)   # la configuración real es válida


def test_config_lora_modelo_no_local(cfg):
    alias_remoto = next(a for a, m in cfg["models"]["modelos"].items() if m["backend"] != "hf_local")
    cfg["lora"]["modelo"] = alias_remoto
    with pytest.raises(ErrorConfig):
        validar_config(cfg)


def test_config_lora_modo_inexistente(cfg):
    cfg["lora"]["modo"] = "no-existe"
    with pytest.raises(ErrorConfig):
        validar_config(cfg)


def test_lora_coincide_con_e6(cfg):
    """El adaptador debe entrenarse con el mismo modelo y modo con que se usa en E6."""
    from acinotes.config import cargar_experimento

    e6 = cargar_experimento("E6", cfg)
    assert e6["lora"] and e6["k"] == 0
    assert (e6["modelo"], e6["modo"]) == (cfg["lora"]["modelo"], cfg["lora"]["modo"])


def test_listar_adaptadores(cfg_temporal):
    from acinotes.config import ruta

    base = ruta(cfg_temporal, "adaptadores")
    assert listar_adaptadores(cfg_temporal) == []
    carpeta = base / "train__lora__m__r16__20261203T1000Z"
    (carpeta / "mejor").mkdir(parents=True)
    (carpeta / "meta.json").write_text(json.dumps({"estado": "terminado", "mejor_epoca": 2}))
    filas = listar_adaptadores(cfg_temporal)
    assert filas[0]["mejor_epoca"] == 2 and filas[0]["mejor"].endswith("mejor")
    assert leer_meta_lora(carpeta / "mejor")["estado"] == "terminado"


def test_script_argumentos():
    """El script lee bien sus opciones (se carga desde su ruta, sin ejecutarlo)."""
    import importlib.util
    from pathlib import Path

    fichero = Path(__file__).resolve().parent.parent / "scripts" / "train_lora.py"
    especificacion = importlib.util.spec_from_file_location("script_train_lora", fichero)
    script = importlib.util.module_from_spec(especificacion)
    especificacion.loader.exec_module(script)
    opciones = script.leer_argumentos(["--limite", "3"])
    assert opciones.limite == 3 and not opciones.inspeccionar and opciones.resume is None
    assert script.leer_argumentos(["--inspeccionar"]).inspeccionar
