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


def test_preparar_para_entrenar_congela_sin_tocar_precision():
    """Con un modelo falso (sin torch): congela todo y activa el checkpointing."""
    from acinotes.train_lora import preparar_para_entrenar

    class Parametro:
        def __init__(self):
            self.requires_grad = True
            self.dtype = "float16"

    class ModeloFalso:
        def __init__(self):
            self.pesos = [Parametro(), Parametro()]
            self.llamadas = []

        def parameters(self):
            return iter(self.pesos)

        def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
            self.llamadas.append(("checkpointing", gradient_checkpointing_kwargs))

        def enable_input_require_grads(self):
            self.llamadas.append(("input_grads", None))

    modelo = ModeloFalso()
    preparar_para_entrenar(modelo, gradient_checkpointing=True)
    assert all(not p.requires_grad for p in modelo.pesos)
    assert all(p.dtype == "float16" for p in modelo.pesos)          # no pasa a 32 bits
    assert modelo.llamadas == [("checkpointing", {"use_reentrant": False}), ("input_grads", None)]

    sin = ModeloFalso()
    preparar_para_entrenar(sin, gradient_checkpointing=False)
    assert sin.llamadas == []


def test_train_lora_no_usa_prepare_model_for_kbit_training():
    """La función estándar pasaba a 32 bits piezas enormes (OOM en la T4): no se llama."""
    from pathlib import Path

    codigo = (Path(__file__).resolve().parent.parent / "src" / "acinotes" / "train_lora.py").read_text(encoding="utf-8")
    assert "prepare_model_for_kbit_training(" not in codigo
    assert "import LoraConfig, get_peft_model\n" in codigo


def test_posiciones_a_conservar():
    """Cuántas posiciones finales hacen falta para la pérdida de la nota."""
    from acinotes.train_lora import IGNORAR, construir_ejemplo, posiciones_a_conservar

    # Prompt de 3 tokens y nota de 2: la nota empieza en la posición 3 -> 5 - 3 + 1 = 3.
    ejemplo = construir_ejemplo([1, 2, 3], [7, 8], max_tokens=10)
    assert posiciones_a_conservar([ejemplo["labels"]]) == 3
    # Comprobación a mano: las posiciones 2, 3 y 4 predicen los tokens 3, 4 (y nada):
    # entre ellas están las que predicen los dos tokens de la nota (7 en 3 y 8 en 4).
    etiquetas = ejemplo["labels"]
    k = 3
    objetivo = etiquetas[-k:][1:]
    assert objetivo == [7, 8]

    # Lote rellenado por la derecha: se toma el máximo.
    lote = [[IGNORAR, IGNORAR, 5, 6, IGNORAR, IGNORAR],      # nota en 2-3 (relleno al final)
            [IGNORAR, IGNORAR, IGNORAR, IGNORAR, IGNORAR, 9]]  # nota en 5
    assert posiciones_a_conservar(lote) == 6 - 2 + 1
    # Sin nota: al menos 1.
    assert posiciones_a_conservar([[IGNORAR, IGNORAR]]) == 1


def test_conservar_no_pierde_tokens_de_la_nota():
    """Para cualquier tamaño, todas las etiquetas de la nota quedan dentro del objetivo."""
    from acinotes.train_lora import IGNORAR, construir_ejemplo, posiciones_a_conservar

    for n_prompt in (1, 5, 40):
        for n_nota in (1, 2, 17):
            ejemplo = construir_ejemplo(list(range(n_prompt)), list(range(100, 100 + n_nota)), 1000)
            k = posiciones_a_conservar([ejemplo["labels"]])
            objetivo = ejemplo["labels"][-k:][1:]
            assert [e for e in objetivo if e != IGNORAR] == list(range(100, 100 + n_nota))


def test_primer_token_tras_marca_con_plantilla_falsa():
    """El token de fin es el que la plantilla pone tras la respuesta, no el primero de la lista."""
    from acinotes.chat_tokens import MARCA_RESPUESTA, comprobar_detiene, primer_token_tras_marca

    # Plantilla tipo Qwen y un "tokenizador" falso que reconoce las marcas especiales.
    texto = f"<|im_start|>user\nHola<|im_end|>\n<|im_start|>assistant\n{MARCA_RESPUESTA}<|im_end|>\n"
    vocabulario = {"<|im_end|>": 248046, "\n": 198}

    def tokenizar(t):
        ids = []
        while t:
            for pieza, numero in vocabulario.items():
                if t.startswith(pieza):
                    ids.append(numero)
                    t = t[len(pieza):]
                    break
            else:
                raise AssertionError(f"texto inesperado: {t!r}")
        return ids

    id_fin = primer_token_tras_marca(texto, MARCA_RESPUESTA, tokenizar)
    assert id_fin == 248046                                   # <|im_end|>, no <|endoftext|>
    comprobar_detiene(id_fin, [248044, 248046])               # está entre los de parada: bien
    with pytest.raises(ValueError):
        comprobar_detiene(id_fin, [248044])                   # si no detiene: error claro
    with pytest.raises(ValueError):
        primer_token_tras_marca("sin la respuesta", MARCA_RESPUESTA, tokenizar)
