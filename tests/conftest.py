"""Piezas compartidas por las pruebas (pytest las carga solo, por llamarse conftest.py).

Un *fixture* de pytest es una función que prepara algo para una prueba. Si una prueba
tiene un parámetro llamado igual que el fixture (por ejemplo `cfg`), pytest llama
al fixture y le pasa su resultado.

`tmp_path` es un fixture que trae pytest: una carpeta temporal nueva para cada prueba.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from acinotes.config import cargar_config

# Raíz real del proyecto: la carpeta "madre" de tests/.
RAIZ = Path(__file__).resolve().parent.parent

# Nota de ejemplo con varios bloques (en inglés, como ACI-Bench).
NOTA_EJEMPLO = (
    "CHIEF COMPLAINT\n\nKnee pain.\n\n"
    "HISTORY OF PRESENT ILLNESS\n\nThe patient reports left knee pain for 2 weeks.\n\n"
    "PHYSICAL EXAM\n\nSwelling of the left knee.\n\n"
    "ASSESSMENT AND PLAN\n\nKnee sprain. Ibuprofen 400 mg.\n"
)
# Cómo deben quedar los bloques de NOTA_EJEMPLO en los ficheros oficiales simulados.
BLOQUES_EJEMPLO = {
    "subjective": "CHIEF COMPLAINT\n\nKnee pain.\n\nHISTORY OF PRESENT ILLNESS\n\n"
                  "The patient reports left knee pain for 2 weeks.\n\n",
    "objective_exam": "PHYSICAL EXAM\n\nSwelling of the left knee.\n\n",
    "objective_results": "objective_results: #####EMPTY#####.\n",
    "assessment_and_plan": "ASSESSMENT AND PLAN\n\nKnee sprain. Ibuprofen 400 mg.\n",
}


@pytest.fixture
def cfg() -> dict:
    """Configuración real del proyecto (los YAML de configs/)."""
    return cargar_config(RAIZ)


@pytest.fixture
def cfg_temporal(tmp_path: Path) -> dict:
    """Configuración real, pero con la raíz en una carpeta temporal.

    Así las pruebas que escriben ficheros (data/raw...) no tocan el proyecto de verdad.
    """
    shutil.copytree(RAIZ / "configs", tmp_path / "configs")
    (tmp_path / "pyproject.toml").write_text("", encoding="utf-8")
    return cargar_config(tmp_path)


def _escribir_json(ruta: Path, elementos: list[dict]) -> None:
    ruta.write_text(json.dumps({"data": elementos}), encoding="utf-8")


@pytest.fixture
def repo_falso(tmp_path: Path, cfg: dict) -> Path:
    """Crea una copia en miniatura del repositorio de ACI-Bench (sin internet).

    Para cada split escribe el fichero _full.json con 9 consultas (3 de cada
    subconjunto, para que haya ejemplos de few-shot) y los cuatro ficheros por
    bloque, imitando el formato real (sufijo -<bloque> en el identificador y la
    marca #####EMPTY##### en los bloques vacíos).
    """
    raiz_repo = tmp_path / "repo_falso"
    carpeta = raiz_repo / cfg["project"]["fuente_datos"]["carpeta"]
    carpeta.mkdir(parents=True)
    for split, nombre in cfg["project"]["splits"].items():
        ids = [f"D2N{split}{n}-{s}" for s in cfg["project"]["subconjuntos"] for n in (1, 2, 3)]
        _escribir_json(
            carpeta / nombre,
            [{"file": i, "src": f"[doctor] hello, this is {i}\n[patient] hi", "tgt": NOTA_EJEMPLO}
             for i in ids],
        )
        for bloque, texto in BLOQUES_EJEMPLO.items():
            _escribir_json(
                carpeta / nombre.replace("_full.json", f"_{bloque}.json"),
                [{"file": f"{i}-{bloque}", "src": "...", "tgt": texto} for i in ids],
            )
    return raiz_repo


@pytest.fixture
def cfg_con_datos_falsos(cfg_temporal: dict, repo_falso: Path) -> dict:
    """Proyecto temporal con los datos falsos ya importados y un modelo `dummy` añadido.

    El modelo de prueba se añade solo en memoria (no en models.yaml), con un
    experimento EX1 (few-shot k=3, sin thinking) y otro EX2 (zero-shot, con thinking).
    """
    from acinotes.data import importar_datos

    importar_datos(cfg_temporal, desde_carpeta=repo_falso)
    cfg_temporal["models"]["modelos"]["modelo-prueba"] = {
        "backend": "dummy",
        "model_id": "ninguno",
        "max_tokens_nota": 1024,
        "max_tokens_razonamiento": 64,
        "max_tokens_contexto": None,
        "sufijo_variante": "test",
        "etiquetas_razonamiento": {"inicio": "<think>", "fin": "</think>"},
        "modos": {
            "nothink": {"enable_thinking": False, "parametros": {"temperature": 0.7}},
            "think": {"enable_thinking": True, "parametros": {"temperature": 1.0}},
        },
    }
    carpeta_exp = cfg_temporal["raiz"] / "configs" / "experiments"
    (carpeta_exp / "EX1.yaml").write_text(
        "id: EX1\nmodelo: modelo-prueba\nmodo: nothink\nestrategia: few-shot\nk: 3\n"
        "lora: false\nsplits: [valid]\n", encoding="utf-8")
    (carpeta_exp / "EX2.yaml").write_text(
        "id: EX2\nmodelo: modelo-prueba\nmodo: think\nestrategia: zero-shot\nk: 0\n"
        "lora: false\nsplits: [valid]\n", encoding="utf-8")
    return cfg_temporal
