# M_modular: formalización y verificación de argumentos

M_modular es un proyecto de investigación que adapta **Meta-Llama-3.1-8B-Instruct** con **QLoRA** para resolver argumentos de lógica proposicional en tres tareas encadenadas:

1. `extract`: transforma texto en lenguaje natural a símbolos, premisas y conclusión.
2. `formalize`: transforma esa extracción en fórmulas proposicionales.
3. `prove`: produce un veredicto y una prueba o un contraejemplo; el resultado se comprueba con un verificador lógico determinista.

La intención es estudiar cuánto se puede automatizar la extracción, formalización y verificación de argumentos, incluyendo falacias y casos sintéticos.

## Ejemplo mínimo de cada tarea

Los siguientes ejemplos provienen de los primeros registros de `data/processed/eval_*.jsonl`.

### `extract`

Entrada:

```text
<task>extract</task>
In the daily life of a cat, two common behaviors can be observed: meowing and napping.
If the cat meows, it wants food. If the cat naps, it wants food.
Either the cat meows or it naps. Therefore, the cat wants food.
```

Salida:

```json
{
  "symbols": {
    "a": "The cat meows",
    "b": "The cat naps",
    "c": "The cat wants food"
  },
  "premises": [
    "Either the cat meows or it naps.",
    "If the cat meows, it wants food.",
    "If the cat naps, it wants food."
  ],
  "conclusion": "The cat wants food"
}
```

### `formalize`

Entrada:

```text
<task>formalize</task>
SYMBOLS:
m: The cat meows
n: The cat naps
p: The cat wants food
PREMISES:
1. Either the cat meows or it naps.
2. If the cat meows, it wants food.
3. If the cat naps, it wants food.
CONCLUSION:
the cat wants food
```

Salida:

```json
{"premises": ["m ∨ n", "m → p", "n → p"], "conclusion": "p"}
```

### `prove`

Entrada:

```text
<task>prove</task>
PREMISES:
1. (a → b) ∧ (c → d)
2. ¬(b ∨ d)
3. a ∨ c
CONCLUSION:
(a ∨ c) ∧ ¬(a ∨ c)
```

Salida:

```json
{
  "valid": true,
  "proof": "1. Original Premise: (a → b) ∧ (c → d)\n..."
}
```

En la evaluación real, la prueba completa se verifica por `logic_verifier.py`; el `...` anterior solo abrevia el ejemplo.

## Pipeline

```mermaid
flowchart LR
    T[Texto natural] --> E[extract]
    E --> F[formalize]
    F --> P[prove]
    P --> V{Verificador lógico determinista}
    V -->|veredicto + prueba| OK[Resultado verificado]
    V -->|contraejemplo| CE[Resultado invalidado]
```

La cadena E2E se ejecuta **sin teacher forcing**: la salida de `extract` alimenta a `formalize`, y la salida de `formalize` alimenta a `prove`. Las métricas E2E no usan la respuesta gold de una etapa anterior.

## Estructura del repositorio

- `README.md`: documentación principal del proyecto.
- `audit_dataset.py`: auditoría del corpus base y de sus particiones.
- `audit_modular.py`: auditoría de los datasets modulares y controles de fuga.
- `baseline_tools.py`: utilidades compartidas para datos, split y entrenamiento.
- `cnl.py`: lenguaje natural controlado (CNL): realizador, parser inverso y operaciones de CNL.
- `data_pipeline.py`: generación, auditoría, partición y exportación de datasets modulares.
- `generators.py`: catálogos y generadores de esquemas válidos y falacias.
- `inference.py`: carga del modelo/adaptador y generación de respuestas.
- `logic_verifier.py`: parser lógico, verificación de pruebas y evaluación de contraejemplos.
- `model_evaluation.py`: métricas de evaluación de respuestas generadas.
- `requirements-notebooks.txt`: dependencia declarada para notebooks (`matplotlib>=3.7`).
- `tools.py`: utilidades de entrenamiento y collator SFT.
- `train_lora.py`: entrenamiento QLoRA del adaptador `M_modular`.
- `configs/`: configuraciones JSON de entrenamiento modular.
- `data/`: corpus bruto, datos procesados, particiones y data card.
- `docs/`: documentación comparativa y referencias bibliográficas.
- `models/`: adaptador entrenado, tokenizer, log y artefactos de `M_modular`.
- `notebooks/`: preparación de datos, entrenamiento, evaluación y pruebas del verificador.
- `results/`: resultados de baseline y protocolo de test.

## Requisitos

- **Python**: el entrenamiento registrado en `models/runs/M_modular/train_process.log` se ejecutó con Python 3.12 (`/opt/tljh/user/lib/python3.12/...`).
- **GPU**: el entrenamiento requiere CUDA. `train_lora.py` exige al menos 14 GB libres y la ejecución registrada utilizó una RTX A5000 de 24 GB, con 23,08 GB libres al inicio.
- **Modelo**: `meta-llama/Meta-Llama-3.1-8B-Instruct` debe estar disponible localmente porque el código usa `local_files_only=True`.
- **Bibliotecas principales**: PyTorch, Transformers, PEFT, bitsandbytes, datasets/Trainer y python-dotenv.
- **Notebooks**: `matplotlib>=3.7` está declarado en `requirements-notebooks.txt`.

## Preparación de datos

No existe una CLI independiente para preparar datos. El flujo está implementado en `data_pipeline.py` y se invoca desde `notebooks/entrenamiento.ipynb`.

Desde la raíz del repositorio, ejecutar la celda de preparación con la llamada exacta que aparece en la notebook:

```python
modular_diagnostics = dp.build_modular_datasets(
    raw_source_path="data/raw/output_proofs_divided.json",
    records_path="data/processed/records.jsonl",
    output_dir="data/processed",
    seed=42,
    valid_variants_per_schema=20,
    invalid_variants_per_fallacy=30,
    target_prove_examples_per_class=250,
    target_prove_validation_per_class=50,
)
```

La función genera `records.jsonl`, particiones, `sft_*.jsonl`, `eval_*.jsonl`, `sft_modular_train.jsonl`, `sft_modular_val.jsonl` y `data_card.md`.

## Entrenamiento

La configuración de `M_modular` está en `configs/config_modular.json`. El comando exacto es:

```bash
python train_lora.py --config configs/config_modular.json --run_name M_modular
```

Para reanudar:

```bash
python train_lora.py --config configs/config_modular.json --run_name M_modular --resume
```

Configuración registrada:

- Base: `meta-llama/Meta-Llama-3.1-8B-Instruct`
- QLoRA: NF4 4 bits, cuantización doble, compute dtype BF16
- LoRA: `r=32`, `alpha=64`, `dropout=0.05`
- Optimizer: `paged_adamw_8bit`
- Batch: 1 con acumulación de gradiente 16
- Longitud máxima: 2048 tokens
- Épocas: 2
- Learning rate: `1e-4`
- Semilla: 42
- Evaluación: cada 50 pasos
- Guardado: cada 50 pasos, máximo 3 checkpoints

SHA-256 de `models/runs/M_modular/adapter_model.safetensors`:
`F8F9DF5E5E37834E62F235B535DDE021EBFE8AB19E8435D8718843B354F13A79`.

La ejecución registrada cargó 4.670 ejemplos de train y 241 de val, tomó aproximadamente 79 minutos y terminó con `epoch=2`. No se configuró early stopping ni selección de mejor checkpoint; el modelo se guarda al final de `trainer.train()`.

## Evaluación

### Validación

El comando exacto documentado en `results/test_protocol/protocolo_final_test_m_modular.md` es:

```bash
python results/test_protocol/evaluate_pipeline.py \
  --partition validation \
  --output-dir results/test_protocol/validation_run
```

### Test

El comando exacto del test es:

```bash
python -u results/test_protocol/evaluate_pipeline.py \
  --partition test --allow-test-inference \
  --conditions adapter_zero_shot adapter_few_shot base_few_shot \
  --output-dir results/test_protocol/test_run
```

Para reanudar una corrida:

```bash
python -u results/test_protocol/evaluate_pipeline.py \
  --partition test --allow-test-inference \
  --conditions adapter_zero_shot adapter_few_shot base_few_shot \
  --output-dir results/test_protocol/test_run --resume
```

Las condiciones son:

- `adapter_zero_shot`: adaptador con prompt sin ejemplos; condición principal.
- `adapter_few_shot`: adaptador con dos ejemplos de train por tarea.
- `base_few_shot`: modelo base con los mismos dos ejemplos por tarea.
- `base_zero_shot`: se descartó en validación y no forma parte del test principal.

## Conjuntos de datos y particiones

- **Ergotts**: lenguaje natural recuperado de `data/raw/output_proofs_divided.json`, auditado y alineado estructuralmente con fórmulas.
- **Datos sintéticos**: generados con plantillas y reglas formales. `cnl.py` implementa 12 dominios de átomos, ruido, realizador y parser inverso.
- **`ergotts_test`**: casos Ergotts reservados.
- **`test_gen`**: esquemas válidos 21–24 en dominios retenidos (chemistry, law) y falacias vistas en esos dominios.
- **`test_fallacy_heldout`**: falacias `antecedent_weakening` y `denying_a_conjunct`, ausentes del entrenamiento.
- **Conjunto nuevo de prove**: 400 casos, 200 válidos y 200 inválidos, generados con semilla 43.
- **Validación**: reservada para supervisión y control; no se mezcla con test.

Las filas de `extract` y `formalize` se deduplican por texto exacto del prompt. Las filas de `prove` se deduplican por estructura canónica. Los datos de test se mantienen separados de los archivos SFT de entrenamiento.

## Protocolo de evaluación y métricas

- **Extract en Ergotts**: coincidencia exacta normalizada entre JSON esperado y generado.
- **Extract en conjuntos generados**: estructura canónica CNL. El reanálisis exploratorio normaliza el punto final y espacios antes de parsear.
- **Formalize**: estructura canónica de fórmulas proposicionales.
- **Prove**:
  - `veredicto correcto`: coincide con la etiqueta gold.
  - `verificado`: el verificador determinista acepta la prueba o el contraejemplo.
- **Cadena E2E**:
  - `éxito lógico`: la cadena completa verifica formalize, prove y veredicto.
  - `éxito estricto`: además exige que extract pase su métrica de referencia.

Todo análisis posterior a la ejecución del test debe rotularse **“exploratorio, posterior al test”**.

## Resultados principales

Los números siguientes salen de `results/test_protocol/test_run/summary.json`; los números de prove sobre el conjunto nuevo salen de `results/test_protocol/06_analisis_posterior/test_analysis/test_analysis.json`.

| Condición | Extract Ergotts | Extract test_gen | Extract heldout | Formalize | Prove (427) | E2E lógico Ergotts/test_gen/heldout |
|---|---:|---:|---:|---:|---:|---:|
| `adapter_zero_shot` | 52/315 | 201/220 | 156/160 | 625/626 | 245/427 | 74/315, 142/220, 0/160 |
| `adapter_few_shot` | 53/315 | 7/220 | 0/160 | 607/626 | 155/427 | 80/315, 88/220, 42/160 |
| `base_few_shot` | 21/315 | 0/220 | 0/160 | 355/626 | 31/427 | 4/315, 5/220, 0/160 |

| Condición | Nuevo prove válido: veredicto / verificado | Nuevo prove inválido: veredicto / verificado |
|---|---:|---:|
| `adapter_zero_shot` | 198/200 / 190/200 | 181/200 / 40/200 |
| `adapter_few_shot` | 178/200 / 117/200 | 127/200 / 26/200 |
| `base_few_shot` | 143/200 / 19/200 | 46/200 / 11/200 |

El `summary.json` registra `cached_responses_reused=0` para las tres condiciones. Sin embargo, `results/test_protocol/test_run/raw_responses.jsonl` contiene 3.265 filas con `cache_hit=true`; esta discrepancia se conserva como problema conocido.

## Limitaciones y problemas conocidos

- El adaptador está entrenado sobre datos sintéticos y Ergotts; no implica validez universal fuera de esos dominios.
- Las etiquetas de alineación Ergotts/formula son estructurales, no una revisión semántica humana completa.
- El reanálisis exploratorio de extract normaliza el punto final, pero no modifica la métrica oficial ni los archivos persistidos.
- `summary.json` y `raw_responses.jsonl` no coinciden en el contador de caché: 0 frente a 3.265 reutilizaciones.
- `base_few_shot` genera muchas respuestas truncadas o con formato incompleto; el análisis exploratorio documenta estos casos.
- La evaluación de test exige `--allow-test-inference` y no debe confundirse con el preflight de validation.

## Cómo reproducir

1. Preparar datos con la llamada de `build_modular_datasets`.
2. Instalar el entorno con las bibliotecas indicadas y disponer del modelo base local.
3. Entrenar con `python train_lora.py --config configs/config_modular.json --run_name M_modular`.
4. Ejecutar validation con el comando documentado arriba.
5. Ejecutar test con `--allow-test-inference`.
6. Verificar integridad con:

```bash
python results/test_protocol/hash_artifacts.py
```

Los resultados oficiales están en `results/test_protocol/test_run/summary.json`, `predictions.jsonl` y `raw_responses.jsonl`. Los análisis posteriores están en `results/test_protocol/06_analisis_posterior/test_analysis/`.
