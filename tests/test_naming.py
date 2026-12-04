"""Pruebas de acinotes.naming (nombres de las ejecuciones)."""

from datetime import datetime, timezone

import pytest

from acinotes.naming import (
    crear_carpeta_ejecucion,
    crear_run_id,
    crear_stamp,
    normalizar_campo,
    separar_run_id,
)


def test_ejemplo_de_la_guia():
    # El ejemplo exacto de la sección 9.1.
    run_id = crear_run_id("valid", "fewshot", "Qwen3.5-4B", "k3-nothink-4bit", "20261126T1015Z")
    assert run_id == "valid__fewshot__qwen3.5-4b__k3-nothink-4bit__20261126T1015Z"


def test_normalizar_campo():
    assert normalizar_campo("Qwen3.5-4B") == "qwen3.5-4b"
    # El guion bajo se convierte en guion: así "__" solo puede ser el separador.
    assert normalizar_campo("k3 nothink_4bit") == "k3-nothink-4bit"
    with pytest.raises(ValueError):
        normalizar_campo("")


def test_separar_es_lo_contrario_de_crear():
    run_id = crear_run_id("test1", "zeroshot", "modelo-x", "k0", "20261201T0900Z")
    assert separar_run_id(run_id) == {
        "split": "test1", "system": "zeroshot", "model": "modelo-x",
        "variant": "k0", "stamp": "20261201T0900Z",
    }


def test_stamp_en_utc():
    # 10:15 en Madrid (UTC+1 en noviembre) = 09:15 UTC.
    from datetime import timedelta
    madrid = timezone(timedelta(hours=1))
    assert crear_stamp(datetime(2026, 11, 26, 10, 15, tzinfo=madrid)) == "20261126T0915Z"
    assert crear_stamp(datetime(2026, 11, 26, 10, 15, tzinfo=timezone.utc)) == "20261126T1015Z"


def test_stamp_no_valido():
    with pytest.raises(ValueError):
        crear_run_id("valid", "a", "b", "c", "2026-11-26")


def test_carpeta_nunca_se_sobrescribe(tmp_path):
    carpeta = crear_carpeta_ejecucion(tmp_path, "valid__a__b__c__20261126T1015Z")
    assert carpeta.is_dir()
    with pytest.raises(FileExistsError):
        crear_carpeta_ejecucion(tmp_path, "valid__a__b__c__20261126T1015Z")
    # Con reanudar=True (--resume) sí se puede volver a abrir.
    assert crear_carpeta_ejecucion(tmp_path, "valid__a__b__c__20261126T1015Z", reanudar=True) == carpeta
