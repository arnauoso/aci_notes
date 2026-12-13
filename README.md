# aci_notes: notas clínicas con LLMs en ACI-Bench

Código del proyecto *De la consulta a la nota: generació de notes clíniques amb LLMs assequibles i
avaluació de la seva fidelitat*. A partir de una conversación médico-paciente de
[ACI-Bench](https://github.com/wyim/aci-bench), un LLM escribe la nota clínica (formato SOAP) y el
proyecto mide su calidad y su fidelidad al diálogo.

El código compara:

- **Estrategias de prompting:** zero-shot, one-shot y few-shot (k = 3).
- **Tamaño del modelo:** Qwen 3.5-4B (abierto, en una GPU T4 con 4 bits) frente a Gemini Pro (Vertex AI).
- **Razonamiento:** Qwen con y sin *thinking*.
- **Ajuste fino:** Qwen con un adaptador LoRA (QLoRA) frente a few-shot.
- **Métricas:** las de ACI-Bench (ROUGE, BERTScore, BLEURT), un LLM como juez (G-Eval y entidades
  clínicas) y métricas de entidades ponderadas por la gravedad clínica del error, validadas con una
  anotación humana.

## Experimentos

| Id | Modelo | Modo | Estrategia |
| --- | --- | --- | --- |
| E1 | Qwen 3.5-4B | sin *thinking* | zero-shot |
| E2 | Qwen 3.5-4B | sin *thinking* | one-shot |
| E3 | Qwen 3.5-4B | sin *thinking* | few-shot (k = 3) |
| E4 | Qwen 3.5-4B | *thinking* | zero-shot |
| E5 | Qwen 3.5-4B | *thinking* | few-shot (k = 3) |
| E6 | Qwen 3.5-4B + LoRA | sin *thinking* | zero-shot |
| E7–E9 | Gemini Pro | por defecto | zero-, one- y few-shot |

Cada experimento se define en `configs/experiments/E*.yaml`. El juez es DeepSeek V4.1 Flash
(Vertex AI, Model Garden), con temperatura 0.

Datos: 67 consultas de entrenamiento (ejemplos del few-shot y entrenamiento del LoRA), 20 de
validación (desarrollo) y 40 de test (`test1`, resultados finales).

## Flujo de trabajo

```text
01 / 02 / 05  Generar notas      → predictions/<run_id>/
03            Métricas de texto  → metrics/<run_id>/
04            Juez (G-Eval, entidades, ponderadas) → metrics/<run_id>/
06            Tablas T1–T5       → reports/tablas/<split>__<fecha>/
08            Anotación humana y T6 → annotations/<split>__<fecha>/
07            Gráficos G1–G7     → reports/tablas/<split>__<fecha>/graficos/
```

Cada paso lee lo que dejó el anterior en disco. Ningún paso sobrescribe resultados: cada ejecución
crea una carpeta nueva con su `meta.json` (configuración, versiones, semillas y commit de los datos).

## Estructura del código

```text
configs/        configuración en YAML (ver abajo); cambiar de modelo = editar solo estos ficheros
src/acinotes/   paquete de Python con toda la lógica
scripts/        los mismos pasos desde la línea de comandos
notebooks/      los mismos pasos en Google Colab (solo llaman al paquete)
tests/          pruebas con pytest (sin GPU ni internet)
data/raw/       ACI-Bench descargado (no se sube; ver MANIFEST.json)
predictions/  metrics/  reports/  annotations/  adapters/  cache/   resultados
```

### Paquete `src/acinotes/`

| Módulo | Qué hace |
| --- | --- |
| `config.py` | Lee y valida los YAML de `configs/`; rutas del proyecto (`ACINOTES_ROOT`). |
| `data.py` | Descarga ACI-Bench, lee cada split y comprueba la partición de las notas en bloques. |
| `examples.py` | Elige los ejemplos del one-shot y del few-shot (al azar con semilla fija, del mismo subconjunto). |
| `prompts.py` | Construye los mensajes del prompt (rol, tarea, estructura SOAP, instrucciones de calidad y ejemplos). |
| `generate.py` | Ejecuta un experimento: genera, reanuda ejecuciones cortadas y guarda `predictions.jsonl` y `meta.json`. |
| `backends/` | Un backend por tipo de modelo: `hf_local` (transformers en la GPU), `vertex` (Gemini y juez en Google Cloud) y `dummy` (pruebas). |
| `chat_tokens.py` | Tokens de fin de turno del formato de chat del modelo. |
| `postprocess.py` | Limpia la nota generada y la divide en los bloques de ACI-Bench. |
| `train_lora.py` | Ajuste fino QLoRA del modelo pequeño: entrenamiento, checkpoints por época y elección de la mejor. |
| `metrics/` | Una métrica por módulo: `rouge`, `bertscore`, `bleurt`, `length`, `geval`, `entities` y `entities_weighted`. |
| `judge.py` | Todas las llamadas al modelo juez (prompts, probabilidades por token, JSON). |
| `llm_cache.py` | Caché en disco de las llamadas a modelos de pago: repetir un paso no vuelve a pagar. |
| `costs.py` | Coste por nota a partir de los tokens y `configs/prices.yaml`. |
| `evaluate.py` | Aplica las métricas a una ejecución y guarda resúmenes, valores por nota y detalles. |
| `published.py` | Recalcula las métricas sobre las notas publicadas de ACI-Bench para validar la implementación. |
| `stats.py` | Bootstrap, Wilcoxon emparejado con corrección de Holm, Spearman y kappa. |
| `tables.py` | Tablas T1–T5 y CSV largo; elige qué ejecución representa a cada experimento. |
| `annotation.py` | Prepara las hojas de anotación humana y calcula T6 (acuerdo entre anotadores y frente al juez). |
| `figures.py` | Gráficos G1–G7 y matriz resumen. |
| `naming.py`, `provenance.py` | Nombres de las ejecuciones (`run_id`) y datos de procedencia de cada resultado. |

### Configuración `configs/`

| Fichero | Contenido |
| --- | --- |
| `project.yaml` | Rutas, splits y semillas. |
| `models.yaml` | Modelos generadores: identificador, cuantización, parámetros de muestreo y fuentes. |
| `judges.yaml` | Modelos juez y qué juez usa cada métrica. |
| `experiments/E*.yaml` | Modelo, modo y número de ejemplos de cada experimento. |
| `prompts.yaml`, `sections.yaml` | Texto del prompt y encabezados de la nota. |
| `judge_prompts.yaml` | Rúbrica de G-Eval y prompts de extracción y verificación de entidades. |
| `metrics.yaml` | Métricas activas, sus modelos y opciones, pesos de gravedad y límite de gasto. |
| `lora.yaml` | Hiperparámetros del LoRA. |
| `prices.yaml` | Precios por token y por hora de GPU, con fecha y fuente. |
| `stats.yaml`, `figures.yaml`, `annotation.yaml` | Comparaciones estadísticas, gráficos y diseño de la anotación humana. |

## Requisitos

- Python 3.10 o superior.
- GPU NVIDIA con unos 15 GB (una T4 de Colab basta) para generar con Qwen y entrenar el LoRA.
- Un proyecto de Google Cloud con Vertex AI activado para Gemini y el juez.
- Dependencias por grupos en `pyproject.toml`:

```bash
pip install -e ".[dev]"            # paquete + pytest
pip install -e ".[ml]"             # generar con Qwen y entrenar el LoRA (transformers 5)
pip install -e ".[eval]"           # métricas de texto (transformers < 5)
pip install -e ".[cloud]"          # Gemini y el juez en Vertex AI
pip install -e ".[report]"         # tablas, gráficos y hojas de anotación
```

`[ml]` y `[eval]` necesitan versiones distintas de `transformers`: instálalos en entornos (o sesiones
de Colab) separados. Con transformers 5, BERTScore con Longformer da resultados incorrectos.

## Credenciales

Ninguna credencial se guarda en el proyecto. Vertex AI usa `google.auth.default()` (en Colab,
`google.colab.auth.authenticate_user()`). El ID del proyecto de Google Cloud se lee de la variable de
entorno `GOOGLE_CLOUD_PROJECT`; en Colab, de los *Secrets* con ese mismo nombre.

## Reproducir los experimentos

### Opción A: Google Colab (la usada en el proyecto)

1. Copia la carpeta del repositorio en Google Drive (por defecto, `MyDrive/aci_notes`). Si usas otra
   ruta, cambia `RAIZ` en la primera celda de cada notebook.
2. Ejecuta los notebooks en este orden. Todos se pueden volver a lanzar: retoman lo que falte y no
   repiten lo que ya está hecho (ni lo vuelven a pagar).

| Paso | Notebook | Entorno | Tiempo y coste aproximados (`test1`, 40 notas) |
| --- | --- | --- | --- |
| 1 | `01_generar.ipynb`: datos y E1–E5 | GPU T4 | E1–E3: 30–40 min cada uno. E4–E5: unas 7 h cada uno (*thinking*). |
| 2 | `05_lora.ipynb`: entrenar el LoRA | GPU T4 | Unos 35 min. E6 se genera después con el notebook 01 (sección 5b). |
| 3 | `02_vertex.ipynb`: E7–E9 con Gemini | CPU | Unos 2 $ por experimento. |
| 4 | `03_evaluar.ipynb`: ROUGE, BERTScore, BLEURT y longitud | GPU T4 recomendada, **sesión nueva** | Unos minutos por experimento; sin coste. |
| 5 | `04_juez.ipynb`: G-Eval, entidades y ponderadas | CPU | Unos 0,60 $ por experimento. |
| 6 | `06_tablas.ipynb`: tablas T1–T5 | CPU | Segundos. |
| 7 | `08_anotacion.ipynb`: anotación humana y T6 | CPU | Unas 2,5 h por anotador. |
| 8 | `07_graficos.ipynb`: gráficos G1–G7 | CPU | Segundos. |

El coste total en Google Cloud del proyecto fue de unos 12 $.

### Opción B: línea de comandos

```bash
export ACINOTES_ROOT=$(pwd)
export GOOGLE_CLOUD_PROJECT=<tu-proyecto>          # solo para Gemini y el juez

# 1. Datos
python scripts/import_data.py                       # sin internet: --desde-carpeta RUTA_A_UN_CLON

# 2. Generación (añade --limite 3 para una prueba rápida; --resume RUN_ID para continuar)
for e in E1 E2 E3 E4 E5 E7 E8 E9; do
    python scripts/generate.py --experimento $e --split test1
done

# 3. LoRA y E6
python scripts/train_lora.py
python scripts/generate.py --experimento E6 --split test1 --adaptador adapters/<RUN_ID>/mejor

# 4. Métricas de cada ejecución (RUN_ID = carpeta de predictions/; --run se puede repetir).
#    Las de texto, en un entorno con transformers < 5. --todas evalúa todas las carpetas,
#    también las pruebas cortas: con el juez, eso también se paga.
python scripts/evaluate.py --run <RUN_ID> --metricas rouge,bertscore,bleurt,length
python scripts/evaluate.py --run <RUN_ID> --metricas geval,entities,entities_weighted

# 5. Tablas, anotación humana y gráficos
python scripts/tables.py --split test1
python scripts/annotate.py preparar --split test1
python scripts/annotate.py calcular --split test1   # cuando las dos hojas estén rellenadas
python scripts/figures.py --split test1
```

`python scripts/<script>.py --help` muestra todas las opciones de cada paso. Para validar la
implementación de las métricas con los resultados publicados de ACI-Bench:
`python scripts/evaluate.py --comprobar-publicadas`.

## Resultados

| Carpeta | Contenido |
| --- | --- |
| `predictions/<run_id>/` | `predictions.jsonl` (una nota por línea, con tokens, tiempo y coste) y `meta.json`. |
| `metrics/<run_id>/` | Resumen por métrica (`<metrica>-v1.json`), valores por nota (CSV) y detalles del juez. |
| `adapters/<run_id>/` | Checkpoints del LoRA por época, `mejor/` (menor pérdida en validación) y `meta.json`. |
| `reports/tablas/<split>__<fecha>/` | T1–T6, `metricas_largo.csv`, `ejecuciones.csv` y `graficos/` (png y pdf). |
| `annotations/<split>__<fecha>/` | Textos y hojas de anotación, claves (ocultas a los anotadores) y T6. |

| Tabla | Contenido |
| --- | --- |
| T1 | Sistema × métrica: media e intervalo de confianza del 95 % (bootstrap). |
| T2, T3 | Lo mismo por subconjunto de ACI-Bench y por bloque de la nota. |
| T4 | Comparaciones por pares: Wilcoxon emparejado con corrección de Holm. |
| T5 | Coste y latencia por nota. |
| T6 | Acuerdo entre anotadores, juez frente a humanos y métricas frente a humanos. |

El nombre de cada ejecución (`run_id`) codifica split, estrategia, modelo, variante y fecha. Cuando
hay varias ejecuciones de un mismo experimento, las tablas usan la más reciente y completa
(`ejecuciones.csv` dice cuál).

## Pruebas

```bash
python -m pytest -q
```

No necesitan GPU, internet ni credenciales. `test_datos_reales.py` solo se ejecuta si los datos ya
están descargados.
