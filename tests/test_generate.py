"""Pruebas de la generación completa con el backend `dummy` (sin GPU ni internet)."""

import json
import py_compile
from pathlib import Path

import pytest

from acinotes.backends import crear_backend
from acinotes.config import proyecto_google_cloud, ErrorConfig
from acinotes.generate import (
    elegir_muestra,
    ejecutar_experimento,
    leer_predicciones,
    semilla_de_nota,
    sistema_y_variante,
)
from acinotes.naming import separar_run_id

CAMPOS_REGISTRO = {"file", "subset", "examples", "pred_raw", "pred", "reasoning", "ref", "tokens",
                   "seconds", "finish_reason", "hit_limit", "reasoning_truncated", "seed"}


def test_semilla_por_nota():
    assert semilla_de_nota(42, "D2N068-virtassist") == semilla_de_nota(42, "D2N068-virtassist")
    assert semilla_de_nota(42, "D2N068-virtassist") != semilla_de_nota(42, "D2N069-virtassist")
    assert semilla_de_nota(42, "D2N068-virtassist") != semilla_de_nota(43, "D2N068-virtassist")


def test_sistema_y_variante():
    exp = {"lora": False, "estrategia": "few-shot", "k": 3, "modo": "nothink"}
    assert sistema_y_variante(exp, {"sufijo_variante": "4bit"}) == ("fewshot", "k3-nothink-4bit")
    exp_lora = {"lora": True, "estrategia": "zero-shot", "k": 0, "modo": "nothink"}
    assert sistema_y_variante(exp_lora, {"sufijo_variante": None}) == ("lora", "k0-nothink")


def test_muestra_repartida(cfg_con_datos_falsos):
    from acinotes.data import cargar_split
    muestra = elegir_muestra(cargar_split(cfg_con_datos_falsos, "valid"), 3,
                             ["aci", "virtassist", "virtscribe"])
    assert [c.subset for c in muestra] == ["aci", "virtassist", "virtscribe"]


def test_generacion_few_shot(cfg_con_datos_falsos):
    carpeta = ejecutar_experimento(cfg_con_datos_falsos, "EX1", "valid", limite=3)
    campos = separar_run_id(carpeta.name)
    assert campos["system"] == "fewshot" and campos["variant"] == "k3-nothink-test"

    registros = leer_predicciones(carpeta)
    assert len(registros) == 3
    for r in registros:
        assert CAMPOS_REGISTRO <= set(r)            # <= entre conjuntos: "está contenido en"
        assert len(r["examples"]) == 3
        # Los ejemplos son de train y del mismo subconjunto.
        assert all(e.startswith("D2Ntrain") and e.endswith(r["subset"]) for e in r["examples"])
        assert r["reasoning"] is None
        assert "**" not in r["pred"] and "#" not in r["pred"]
        assert r["pred"].startswith("CHIEF COMPLAINT")
        assert "PHYSICAL EXAM" in r["pred"]          # "## Physical exam:" normalizado

    meta = json.loads((carpeta / "meta.json").read_text(encoding="utf-8"))
    assert meta["experimento"]["id"] == "EX1"
    assert len(meta["huella_prompt"]) == 64


def test_generacion_thinking(cfg_con_datos_falsos):
    carpeta = ejecutar_experimento(cfg_con_datos_falsos, "EX2", "valid", limite=2)
    for r in leer_predicciones(carpeta):
        assert r["examples"] == []
        assert r["reasoning"].startswith("The patient reports")
        assert "<think>" in r["pred_raw"] and "think>" not in r["pred"]
        assert r["tokens"]["reasoning"] > 0


def test_reanudar_no_repite(cfg_con_datos_falsos):
    carpeta = ejecutar_experimento(cfg_con_datos_falsos, "EX1", "valid", limite=2)
    # Se reanuda pidiendo 4: solo se generan las 2 que faltan.
    ejecutar_experimento(cfg_con_datos_falsos, "EX1", "valid", limite=4, reanudar=carpeta.name)
    ficheros = [r["file"] for r in leer_predicciones(carpeta)]
    assert len(ficheros) == 4 and len(set(ficheros)) == 4


def test_no_se_reanuda_con_otra_configuracion(cfg_con_datos_falsos):
    carpeta = ejecutar_experimento(cfg_con_datos_falsos, "EX1", "valid", limite=1)
    cfg_con_datos_falsos["prompts"]["sistema"] += " Cambio."
    with pytest.raises(ValueError):
        ejecutar_experimento(cfg_con_datos_falsos, "EX1", "valid", limite=2, reanudar=carpeta.name)


def test_quitar_ejemplos_si_no_caben(cfg_con_datos_falsos):
    modelo = cfg_con_datos_falsos["models"]["modelos"]["modelo-prueba"]
    # Contexto diminuto: el dummy cuenta palabras, así que no cabe ningún ejemplo
    # (cada uno añade ~330 palabras).
    modelo["max_tokens_contexto"] = 1024 + 400
    carpeta = ejecutar_experimento(cfg_con_datos_falsos, "EX1", "valid", limite=1)
    registro = leer_predicciones(carpeta)[0]
    assert registro["examples_dropped"] > 0
    assert len(registro["examples"]) + registro["examples_dropped"] == 3


def test_lora_sin_adaptador_da_error(cfg):
    with pytest.raises(ValueError):
        ejecutar_experimento(cfg, "E6", "valid", limite=1)


def test_backend_desconocido(cfg):
    with pytest.raises(ValueError):
        crear_backend("x", {"backend": "inventado"}, cfg)


def test_proyecto_google_cloud(cfg, monkeypatch):
    # monkeypatch (de pytest) cambia variables de entorno solo durante esta prueba.
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    with pytest.raises(ErrorConfig):
        proyecto_google_cloud(cfg)
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "mi-proyecto")
    assert proyecto_google_cloud(cfg) == "mi-proyecto"


def test_hf_local_compila(cfg):
    """hf_local no se puede ejecutar sin GPU; al menos se comprueba que no tiene errores de sintaxis."""
    fichero = Path(cfg["raiz"]) / "src" / "acinotes" / "backends" / "hf_local.py"
    py_compile.compile(str(fichero), doraise=True)


# --- generar_completo: empezar, reanudar o no hacer nada ---------------------
def _fila(run_id, n, limite=None, adaptador=None, experimento="E1", split="valid"):
    return {"run_id": run_id, "experimento": experimento, "split": split, "n_notas": n,
            "limite": limite, "adaptador": adaptador, "backend_forzado": None}


def test_elegir_accion():
    from acinotes.generate import elegir_accion

    antigua = _fila("valid__zeroshot__m__v__20261201T1000Z", 3, limite=3)     # prueba de F1
    assert elegir_accion([antigua], "E1", "valid", 20) == ("empezar", None)
    medias = [_fila("valid__zeroshot__m__v__20261202T1000Z", 7),
              _fila("valid__zeroshot__m__v__20261203T1000Z", 12)]
    accion, fila = elegir_accion([antigua] + medias, "E1", "valid", 20)
    assert accion == "reanudar" and fila["n_notas"] == 12                       # la más reciente
    completa = _fila("valid__zeroshot__m__v__20261201T0900Z", 20)
    accion, fila = elegir_accion(medias + [completa], "E1", "valid", 20)
    assert accion == "completo" and fila is completa
    # Otro split u otro experimento no cuentan.
    assert elegir_accion([completa], "E1", "test1", 40)[0] == "empezar"
    assert elegir_accion([completa], "E3", "valid", 20)[0] == "empezar"


def test_elegir_accion_distingue_adaptadores():
    from acinotes.generate import elegir_accion, huella_adaptador

    viejo = "/content/drive/MyDrive/aci_notes/adapters/train__lora__m__r16__20261204T1758Z/mejor"
    nuevo = "/content/drive/MyDrive/aci_notes/adapters/train__lora__m__r16__20261205T1700Z/mejor"
    # El mismo adaptador visto desde la carpeta compartida (otra cuenta de Colab).
    nuevo_compartido = "/content/drive/.shortcut-targets-by-id/1V9Z/aci_notes/adapters/train__lora__m__r16__20261205T1700Z/mejor"
    assert huella_adaptador(nuevo) == huella_adaptador(nuevo_compartido)
    hecha_con_viejo = _fila("valid__lora__m__v__20261204T2000Z", 20, adaptador=viejo, experimento="E6")
    assert elegir_accion([hecha_con_viejo], "E6", "valid", 20, adaptador=nuevo)[0] == "empezar"
    hecha_con_nuevo = _fila("valid__lora__m__v__20261205T2059Z", 20, adaptador=nuevo_compartido, experimento="E6")
    assert elegir_accion([hecha_con_viejo, hecha_con_nuevo], "E6", "valid", 20, adaptador=nuevo)[0] == "completo"


def test_generar_completo_de_principio_a_fin(cfg_con_datos_falsos, capsys):
    from acinotes.generate import generar_completo

    cfg = cfg_con_datos_falsos
    carpeta = generar_completo(cfg, "EX1", "valid")              # empieza
    assert "empiezo una nueva" in capsys.readouterr().out
    total = len(leer_predicciones(carpeta))
    assert total == 9

    # Simular que la sesión se cortó: quedan solo 4 notas.
    fichero = carpeta / "predictions.jsonl"
    lineas = fichero.read_text(encoding="utf-8").splitlines(keepends=True)
    fichero.write_text("".join(lineas[:4]), encoding="utf-8")
    assert generar_completo(cfg, "EX1", "valid") == carpeta      # reanuda la misma carpeta
    assert "reanudo" in capsys.readouterr().out
    assert len(leer_predicciones(carpeta)) == 9

    generar_completo(cfg, "EX1", "valid")                        # ya completo: no hace nada
    assert "No hago nada" in capsys.readouterr().out
