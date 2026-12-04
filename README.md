# aci_notes: notas clínicas con LLMs en ACI-Bench

Código del proyecto descrito en *Guía del proyecto v5*. Estado: **fase F6** (F0–F5 y la
estadística: tablas T1–T5; F5 pendiente de probar con GPU).

Notebooks: `01_generar.ipynb` (modelo pequeño, GPU T4), `02_vertex.ipynb` (modelos en
Google Cloud, sin GPU) `03_evaluar.ipynb` (métricas; GPU recomendable para BERTScore y BLEURT; sesión con
`transformers<5`) `04_juez.ipynb` (juez en Google Cloud, sin GPU) `05_lora.ipynb` (ajuste fino LoRA y E6, GPU T4) y `06_tablas.ipynb` (tablas T1–T5, sin GPU).

## Instalación

```bash
cd aci_notes
pip install -e ".[dev]"          # paquete + pytest
# Más adelante, según la fase:  pip install -e ".[ml,eval,cloud,report]"
```

En Colab, si el proyecto está en Google Drive, define la raíz antes de usarlo:

```python
import os
os.environ["ACINOTES_ROOT"] = "/content/drive/MyDrive/aci_notes"
```

## Descargar los datos (F0)

```bash
python scripts/import_data.py
```

Clona `wyim/aci-bench`, copia los JSON a `data/raw/`, guarda sus huellas SHA-256 y el commit
en `data/raw/MANIFEST.json` y comprueba que la partición en bloques coincide al menos en
un 99 % con los ficheros oficiales. Sin internet: `--desde-carpeta RUTA_A_UN_CLON`.

## Generar notas (F1)

En Colab, con GPU T4: `notebooks/01_generar.ipynb`. Desde la terminal:

```bash
python scripts/generate.py --experimento E3 --split valid --limite 3
python scripts/generate.py --experimento E3 --split valid --resume RUN_ID     # continuar
python scripts/generate.py --experimento E3 --split valid --limite 3 --backend dummy   # sin GPU
```

Salida: `predictions/<run_id>/predictions.jsonl` (una línea por nota) y `meta.json`.

## Ajuste fino LoRA (F5)

Configuración en `configs/lora.yaml`. En Colab, con GPU T4: `notebooks/05_lora.ipynb`. Desde la terminal:

```bash
python scripts/train_lora.py --inspeccionar      # qué módulos reciben LoRA (sin GPU ni pesos)
python scripts/train_lora.py --limite 3          # prueba rápida
python scripts/train_lora.py                     # entrenamiento completo
python scripts/train_lora.py --resume RUN_ID     # continuar uno cortado
python scripts/generate.py --experimento E6 --split valid --adaptador adapters/RUN_ID/mejor
```

Salida: `adapters/<run_id>/` con `checkpoints/` (uno por época), `mejor/` (el de menor
pérdida en valid) y `meta.json` (configuración, pérdidas por época, época elegida, excluidos).

## Tablas (F6)

Configuración en `configs/stats.yaml` (métricas, parejas de T4, corrección). Sin GPU:

```bash
python scripts/tables.py --split valid
```

Salida: `reports/tablas/<split>__<fecha>/` con `T1.csv`–`T5.csv`, `metricas_largo.csv`,
`ejecuciones.csv` (qué ejecución representa a cada experimento: la más reciente completa) y `meta.json`.
T6 se genera en F8.

## Credenciales

Ninguna credencial va en el proyecto. Vertex AI usa `google.auth.default()` (en Colab,
`google.colab.auth.authenticate_user()`), y el ID del proyecto se lee de la variable de
entorno `GOOGLE_CLOUD_PROJECT`.

## Pruebas

```bash
python -m pytest -q
```

No necesitan GPU ni internet. `test_datos_reales.py` solo se ejecuta si ya se han descargado los datos.

## Estructura

```text
configs/        YAML: proyecto, encabezados, modelos, jueces, precios, experimentos E1–E9
src/acinotes/   paquete (config, naming, provenance, data, postprocess; el resto en fases siguientes)
scripts/        comandos de línea (import_data, generate, evaluate, train_lora, tables)
tests/          pruebas con pytest
data/raw/       datos descargados
predictions/  metrics/  reports/  cache/  adapters/   resultados (se llenan desde F1)
```

Cambiar de modelo = editar solo `configs/models.yaml` o `configs/judges.yaml`.
