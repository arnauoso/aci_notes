"""Pruebas de acinotes.config y de los YAML de configs/."""

import copy
from pathlib import Path

import pytest

from acinotes.config import (
    ErrorConfig,
    cargar_experimento,
    listar_experimentos,
    obtener_juez,
    obtener_modelo,
    validar_config,
    validar_experimento,
)


def test_carga_basica(cfg):
    assert cfg["project"]["semilla"] == 42
    assert set(cfg["project"]["splits"]) == {"train", "valid", "test1", "test2", "test3"}


def test_los_nueve_experimentos_son_validos(cfg):
    ids = listar_experimentos(cfg)
    assert ids == [f"E{i}" for i in range(1, 10)]
    for id_experimento in ids:
        experimento = cargar_experimento(id_experimento, cfg)
        # Cada experimento apunta a un modelo que existe en models.yaml.
        assert obtener_modelo(cfg, experimento["modelo"])


def test_juez_asignado(cfg):
    alias, juez = obtener_juez(cfg, "geval")
    assert juez["backend"] in {"hf_local", "vertex", "dummy"}


def test_modelo_inexistente(cfg):
    with pytest.raises(ErrorConfig):
        obtener_modelo(cfg, "no-existe")
    experimento = {"id": "EX", "modelo": "no-existe", "modo": "x", "estrategia": "zero-shot",
                   "k": 0, "lora": False, "splits": ["valid"]}
    with pytest.raises(ErrorConfig):
        validar_experimento(experimento, cfg)


def test_backend_no_valido(cfg):
    # copy.deepcopy (de serie) hace una copia completa, para no estropear `cfg`.
    roto = copy.deepcopy(cfg)
    primer_alias = list(roto["models"]["modelos"])[0]
    roto["models"]["modelos"][primer_alias]["backend"] = "inventado"
    with pytest.raises(ErrorConfig):
        validar_config(roto)


def test_ningun_modulo_nombra_un_modelo(cfg):
    """Regla DEBE (secciones 4 y 10.1): el código no nombra modelos concretos.

    Busca en todos los .py de src/ los alias, los identificadores y el nombre de
    familia de cada modelo y juez de la configuración.
    """
    prohibidos = set()
    todos = {**cfg["models"]["modelos"], **cfg["judges"]["jueces"]}
    for alias, modelo in todos.items():
        prohibidos.add(alias.lower())
        prohibidos.add(alias.split("-")[0].lower())          # familia: "qwen3.5", "gemini"...
        if modelo.get("model_id"):
            prohibidos.add(str(modelo["model_id"]).lower())
            prohibidos.add(str(modelo["model_id"]).split("/")[0].lower())  # organización

    carpeta_src = Path(cfg["raiz"]) / "src"
    encontrados = []
    for fichero in carpeta_src.rglob("*.py"):
        texto = fichero.read_text(encoding="utf-8").lower()
        for nombre in prohibidos:
            if nombre in texto:
                encontrados.append(f"{fichero.name}: {nombre}")
    assert encontrados == [], f"Nombres de modelos en el código: {encontrados}"
