# Self-Consistency and Memory Efficiency in Hospital-Acquired Infection Surveillance

**Georgia Institute of Technology** — CSE 8803: Data Science for Epidemiology, Fall 2026  
**Authors:** Shardul Dhande and Ji Hong Cha

## Overview

This project investigates how different memory architectures affect the predictive performance, consistency, and computational efficiency of hospital-onset infection (HOI) surveillance. Using longitudinal electronic health records from MIMIC-IV, we estimate the probability of a first culture-confirmed hospital-onset infection, as defined by the study's SQL labeling procedure, within the next 24 hours.

We compare five LLM-based memory configurations (Full History, Sliding Window, Mem0, Letta, and OptMem) and a logistic regression baseline. The stability experiments examine how predictions change when equivalent clinical observations are presented in different formats, duplicated, or evaluated repeatedly with the same inference settings.

This repository is a collaboration snapshot. It contains source code, documentation, and selected aggregate results; the original MIMIC-IV data and patient-level intermediate outputs are intentionally excluded. See [Data access and sharing](#data-access-and-sharing) before running the pipeline.

## Python programs

| Program | Purpose |
| --- | --- |
| [`run_infection_sql.py`](run_infection_sql.py) | Construct the infection cohort and daily outcome labels using DuckDB. |
| [`extract_mimic.py`](extract_mimic.py) | Extract laboratory features and demographics, align them to prediction cutoffs, and attach the SQL-derived labels. |
| [`build_patient_histories.py`](build_patient_histories.py) | Convert structured patient-day data into chronological text histories and separate prediction targets. |
| [`memory_models.py`](memory_models.py) | Generate patient contexts using the five memory architectures and stability input variants. |
| [`run_predictions.py`](run_predictions.py) | Generate infection-risk scores with a local Ollama model and record token usage, runtime, and prediction status. |
| [`evaluate_models.py`](evaluate_models.py) | Compare predictive performance, coverage, efficiency, stability, and subgroup results. |
| [`logistic_regression_baseline.py`](logistic_regression_baseline.py) | Fit a conventional baseline using patient-disjoint cross-validation and compare it with LLM predictions. |
| [`prepare_github.py`](prepare_github.py) | Generate a separate review-first collaboration snapshot without copying restricted patient-level outputs. |

Additional files: [`hoi_labels_table_mimic4.sql`](hoi_labels_table_mimic4.sql) contains the MIMIC-IV reference labeling SQL; [`hoi_labels_table_mimic3.sql`](hoi_labels_table_mimic3.sql) is the MIMIC-III reference. [`commands.txt`](commands.txt) contains a more extensive command reference, including stability runs and version-dependent options.

## Workflow

```mermaid
flowchart TD
    A[Authorized MIMIC-IV data] --> B[run_infection_sql.py]
    A --> C[extract_mimic.py]
    B --> C
    C --> D[build_patient_histories.py]
    D --> E[memory_models.py]
    E --> F[run_predictions.py]
    F --> G[evaluate_models.py]
    D -->|Separate targets| G
    C -->|Subgroups| G
    C --> H[logistic_regression_baseline.py]
    F -. Optional matched comparison .-> H
    G --> I[Reviewed aggregate results]
    H --> I
    I -. Manual review .-> J[prepare_github.py]
```

## Setup

Run the following commands from the root of a local research workspace, in PowerShell. Use an approved environment and obtain MIMIC-IV v3.1 independently through PhysioNet. The shared repository alone does not contain the inputs needed to rerun real-data experiments.

```powershell
python -m pip install pandas numpy duckdb scikit-learn
python -m pip install mem0ai qdrant-client letta-client
```

Use compatible package versions for the memory adapters. The LLM experiments also require a local Ollama installation. Download the models before working with restricted data:

```powershell
ollama pull llama3.2:3b
ollama pull nomic-embed-text
ollama list
```

If needed, start Ollama in a separate terminal with `ollama serve`. Configure the local Letta server (normally `http://127.0.0.1:8283`) and its local model and embedding providers separately. Obtain the appropriate OptMem implementation and verify its dependencies and license. Verify that all inference, embedding, storage, and logging are local and approved, with telemetry and cloud functionality disabled. The `--confirm-local-services` flag is an acknowledgement, not a guarantee that the services are safe.

Place the authorized MIMIC-IV source tables in `data/hosp/` and `data/icu/`, as expected by the labeling and extraction scripts. The scripts can read the required source tables as compressed CSV or CSV files.

> Commands below are reconstructed reproduction examples, not an exact original execution log. Check `python <script>.py --help`, the saved run configurations, and the script versions before executing. Fresh runs require empty or new output directories. If the collaboration snapshot already contains folder READMEs or results, use a separate workspace or change each `--out` directory and its downstream input paths consistently.

## 1. `run_infection_sql.py` — Infection cohort and labels

This script implements a local DuckDB port of the MIMIC-IV infection-labeling SQL. It constructs admission-level labels and daily prediction targets using admission information, microbiology results, antibiotic prescriptions, diagnoses, and ICU information. It checks the generated cohort and daily labels for consistency and compares aggregate counts against the reference counts.

**Input:** `data/` (authorized MIMIC-IV source tables).

**Output:** `infection_cohort_sql/`

- `hoi_admissions_mimic4.csv`: admission-level cohort and infection labels.
- `hoi_days_mimic4.csv`: daily prediction cutoffs and outcome labels.
- `eligible_cohort.csv`: compatibility cohort export.
- `label_summary.json`: aggregate label counts and validation summary.

```powershell
python -u run_infection_sql.py --root data --out infection_cohort_sql --memory-limit 2GB --threads 2
```

The label definition is a study-specific operational proxy, not an independently validated clinical diagnosis or an official HAI surveillance standard.

## 2. `extract_mimic.py` — Patient-day feature extraction

This script uses the SQL cohort and labels as the source of truth. It selects admissions, extracts laboratory measurements in chunks, normalizes supported units, and aligns available observations to daily prediction cutoffs. It keeps outcome labels and subgroup information separate from the model features.

The ten selected laboratory features are white blood cell count, neutrophil percentage, C-reactive protein, lactate, creatinine, glucose, platelets, hemoglobin, sodium, and bicarbonate. Age and recorded gender are also retained. Missing measurements are not interpreted as normal or zero.

**Inputs:** `data/` and `infection_cohort_sql/`.

**Output:** `cleaned_labeled_sql/`

- `patient_daily.csv`: structured patient-day features.
- `infection_labels.csv`: next-24-hour targets and follow-up indicators.
- `subgroups.csv`: admission-level subgroup flags for evaluation.
- `cohort_audit.csv`: patient-level cohort audit (restricted).
- `feature_summary.csv`: aggregate feature availability.
- `extraction_summary.json`: aggregate extraction statistics.

```powershell
python -u extract_mimic.py --root data --labels-dir infection_cohort_sql --out cleaned_labeled_sql --max-admissions 1000 --seed 42
```

The available extraction summary reports 1,000 admissions; verify the original sampling seed against local records. `--max-admissions 0` selects the entire eligible cohort. The extraction must be run before building histories or fitting logistic regression.

## 3. `build_patient_histories.py` — Longitudinal patient histories

This script converts the structured daily measurements into chronological text updates, one history per admission. Each history contains demographics and a sequence of daily observation blocks. It validates that the patient-day keys and cutoffs agree with the targets, and keeps future outcomes outside the model context.

**Input:** `cleaned_labeled_sql/patient_daily.csv` and `cleaned_labeled_sql/infection_labels.csv`.

**Output:** `patient_histories/`

- `patient_histories.jsonl`: chronological admission histories.
- `prediction_targets.csv`: outcome labels used only for evaluation.
- `history_summary.json`: aggregate history-generation statistics.

```powershell
python -u build_patient_histories.py --input-dir cleaned_labeled_sql --out patient_histories
```

The complete admission history is stored locally; downstream memory models must receive only observations available at the current cutoff, never the future portions of the history.

## 4. `memory_models.py` — Memory architectures

This script generates the text context supplied to the prediction model at each cutoff. Memory is reset between admissions and input variants. Outcome targets and subgroup flags are not used by this stage.

| Architecture | Description | Original-context output folder |
| --- | --- | --- |
| `full_history` | Retain all observations available through the current cutoff. | `memory_contexts/` |
| `sliding_window` | Retain the most recent fixed number of daily blocks (three in the example). | `memory_contexts/` |
| `mem0` | Store patient-specific observations and retrieve relevant memory using local embeddings. | `memory_mem0/` |
| `letta` | Maintain patient-specific agent memory using a locally configured Letta server. | `memory_letta_v6/` |
| `optmem` | Use the project's OptMem adapter to maintain compact patient memory. | `memory_optmem_v8/` |

**Input:** `patient_histories/patient_histories.jsonl`.

**Outputs:** model/variant JSONL files (for example, `full_history__original.jsonl`), `context_summary.csv`, `memory_config.json`, and version-dependent checkpoints or runtime records. The JSONL contexts contain restricted patient information and are not included in the shared repository.

### Original contexts

```powershell
python -u memory_models.py --input-dir patient_histories --models full_history sliding_window --variants original --window 3 --out memory_contexts

python -u memory_models.py --input-dir patient_histories --models mem0 --variants original --llm-model llama3.2:3b --embedding-model nomic-embed-text --top-k 3 --out memory_mem0 --confirm-local-services

python -u memory_models.py --input-dir patient_histories --models letta --variants original --llm-model llama3.2:3b --letta-model ollama/llama3.2:3b --letta-embedding ollama/nomic-embed-text:latest --core-bytes 1200 --out memory_letta_v6 --confirm-local-services
```

OptMem requires the original memo implementation. Locate it and substitute the actual path before running:

```powershell
Get-ChildItem .\optmem -Recurse -File -Filter "*memo*.py"
$memo = "optmem/memo.py" # Replace with verified path if different
python -u memory_models.py --input-dir patient_histories --models optmem --variants original --llm-model llama3.2:3b --optmem-memo "$memo" --wake-lines 8 --out memory_optmem_v8 --confirm-local-services
```

For supported memory-script versions, `--workers` enables parallel processing of independent admissions and `--resume` resumes supported single-configuration runs with the original settings. The v8-compatible script supports an optional four-worker OptMem benchmark; see `commands.txt`. The exact original worker counts and benchmark size should be checked locally.

### Stability contexts

The `original` variant uses the original observations, `reformatted` changes their presentation, and `repeated` duplicates observations without intending to introduce new clinical facts. A duplicated-input experiment is distinct from repeated inference on the same input.

```powershell
python -u memory_models.py --input-dir patient_histories --models full_history sliding_window --variants reformatted repeated --window 3 --out stability_memory_baseline

python -u memory_models.py --input-dir patient_histories --models mem0 --variants reformatted --llm-model llama3.2:3b --embedding-model nomic-embed-text --top-k 3 --out stability_memory_mem0_reformatted --confirm-local-services

python -u memory_models.py --input-dir patient_histories --models mem0 --variants repeated --llm-model llama3.2:3b --embedding-model nomic-embed-text --top-k 3 --out stability_memory_mem0_repeated --confirm-local-services

python -u memory_models.py --input-dir patient_histories --models letta --variants reformatted --llm-model llama3.2:3b --letta-model ollama/llama3.2:3b --letta-embedding ollama/nomic-embed-text:latest --core-bytes 1200 --out stability_memory_letta_reformatted --confirm-local-services
```

For the remaining Letta and OptMem variants, see `commands.txt`. These are reproduction or planned commands, not evidence that every stability experiment is complete. Use matching memory settings between the original and modified contexts.

## 5. `run_predictions.py` — Infection-risk predictions

This script reads the generated contexts and sends only the model-input text to a local Ollama inference endpoint. For each patient-day, it requests a JSON response with `infection_probability` between 0 and 1. It records prediction status, token counts, and processing time; unsuccessful predictions are not replaced with zero. A local SQLite checkpoint supports resumption with the same inputs and configuration.

**Inputs:** context JSONL files generated by `memory_models.py`.

**Outputs:** `predictions.csv` (restricted patient-level scores), `prediction_summary.csv` (aggregate), `prediction_config.json` (settings), and `checkpoint.sqlite3` (restricted).

The following commands share the 3B inference configuration. Run them in PowerShell:

```powershell
$common = @('--llm-model','llama3.2:3b','--seed','42','--temperature','0','--num-ctx','8192','--num-predict','128','--confirm-local-services')

python -u run_predictions.py --input-dir memory_contexts --models full_history sliding_window --variants original --out predictions_baseline_3b @common
python -u run_predictions.py --input-dir memory_mem0 --models mem0 --variants original --out predictions_mem0_3b @common
python -u run_predictions.py --input-dir memory_letta_v6 --models letta --variants original --out predictions_letta_3b @common
python -u run_predictions.py --input-dir memory_optmem_v8 --models optmem --variants original --out predictions_optmem_3b @common
```

For a stability prediction, use the appropriate context folder and variant. For example:

```powershell
python -u run_predictions.py --input-dir stability_memory_mem0_reformatted --models mem0 --variants reformatted --out predictions_stability_mem0_reformatted @common
```

For a same-input, same-seed second inference run (requires prediction v3-compatible options):

```powershell
python -u run_predictions.py --input-dir memory_mem0 --models mem0 --variants original --repeat-start 2 --repeat-seed-mode fixed --out predictions_repeat_mem0 @common
```

The other stability prediction commands are in `commands.txt`. Preserve model digest, prompt, seed, temperature, context limit, and cohort across comparative runs. The earlier `predictions_baseline/` folder has a separate configuration that must be verified before reproducing it. Append `--resume` to the original prediction command to resume a compatible interrupted run; do not change its inputs or inference settings.

## 6. `evaluate_models.py` — Evaluation of memory models

This script joins prediction scores to their corresponding outcomes using the admission and cutoff keys. The primary comparison uses eligible patient-days with successful predictions shared across the compared configurations. Incomplete negative follow-up windows are excluded by default; prediction failures are reported separately.

**Inputs:** one or more prediction directories containing `predictions.csv` and `prediction_config.json`; `patient_histories/prediction_targets.csv`; optional `cleaned_labeled_sql/subgroups.csv`.

**Outputs:** aggregate model comparison, coverage, efficiency, score distribution, failure breakdown, evaluation configuration, and optional subgroup and stability reports.

The evaluation measures discrimination using AUROC and AUPRC (average precision), threshold-based performance, prediction coverage, token usage, runtime, and score/alert stability. Subgroups include older age, diabetes, chronic kidney disease, chronic obstructive pulmonary disease, and ICU status. Small subgroup counts and detailed score distributions require additional disclosure review.

```powershell
$eval = @('--targets','patient_histories/prediction_targets.csv','--subgroups','cleaned_labeled_sql/subgroups.csv','--threshold','0.5')

python -u evaluate_models.py --predictions-dir predictions_baseline_3b --out evaluation_baseline_3b @eval
python -u evaluate_models.py --predictions-dir predictions_baseline_3b predictions_mem0_3b --out evaluation_memory_3b @eval
python -u evaluate_models.py --predictions-dir predictions_baseline_3b predictions_letta_3b --out evaluation_memory_letta_3b @eval
python -u evaluate_models.py --predictions-dir predictions_baseline_3b predictions_mem0_3b predictions_letta_3b predictions_optmem_3b --out evaluation_all_memory_3b @eval
```

The baseline + Letta evaluation command is a reconstruction; check its saved configuration for the actual input directories. The complete combined stability evaluation is documented in `commands.txt` and requires a v2-compatible evaluator and all required stability prediction runs. The 0.5 threshold is exploratory, not a clinically validated threshold; repeated patient-days are correlated, and the metrics should not be treated as independent observations or as significance tests.

## 7. `logistic_regression_baseline.py` — Conventional baseline

This script provides a non-LLM comparison using age, recorded gender, hospital day, and the most recent available values of the ten extracted laboratory measurements. Laboratory values are carried forward within admissions only. Missing-value imputation, missingness indicators, and scaling are fitted within the training folds rather than on the entire dataset. Cross-validation splits are patient-disjoint, so patients in a training fold do not appear in its held-out fold.

**Input:** `cleaned_labeled_sql/`, with an optional matched LLM prediction directory.

**Output:** `evaluation_logistic_regression/`

- `logistic_metrics.csv`: aggregate baseline performance.
- `fold_metrics.csv`: cross-validation fold results.
- `llm_comparison.csv`: optional matched comparison with LLM scores.
- `logistic_config.json`: feature and training settings.
- `subgroup_metrics.csv`: subgroup results when available.
- `logistic_predictions.csv`: patient-level out-of-fold predictions (restricted).

```powershell
python -u logistic_regression_baseline.py --input-dir cleaned_labeled_sql --folds 5 --seed 42 --threshold 0.5 --llm-predictions-dir predictions_baseline_3b --out evaluation_logistic_regression
```

Remove `--llm-predictions-dir predictions_baseline_3b` to run logistic regression independently of the LLM experiments. Ollama is not required. Out-of-fold evaluation is not independent external validation.

## 8. `prepare_github.py` — Collaboration snapshot

This is a utility for sharing project progress, not part of model training or evaluation. It creates a separate GitHub-ready folder with the original folder names, folder-specific READMEs, source code, selected aggregate artifacts, and a restrictive `.gitignore`. It also generates a local review report. It does not modify the source project or upload anything.

Run it from the original local project, not the shared snapshot:

```powershell
python prepare_github.py
```

Review the generated `Project_GitHub_review/review_candidates.tsv` and manually approve only permitted files in `approved_files.txt`. Then create the final snapshot:

```powershell
python prepare_github.py --out ../Project_GitHub_Final --reviewed-list ../Project_GitHub_review/approved_files.txt
```

Use fresh output and review directories for subsequent snapshots. Automated screening is not authorization to share a file; manually inspect the selected outputs, scripts, configurations, and any third-party code before committing. Keep the review directory local.

## Where to find research progress

The folder READMEs describe both the generated artifacts and which artifacts are intentionally omitted. The most useful directories for reviewing the experiments are:

| Directory | Contents to look for |
| --- | --- |
| `cleaned_labeled_sql/` | Reviewed feature and extraction summaries. |
| `memory_contexts/`, `memory_mem0/`, `memory_letta_v6/`, `memory_optmem_v8/` | Reviewed context summaries and memory settings. |
| `predictions_*_3b/` | Reviewed prediction summaries and inference settings. |
| `evaluation_baseline_3b/` | Full-history and sliding-window comparisons. |
| `evaluation_memory_3b/`, `evaluation_memory_letta_3b/` | Intermediate memory-model comparisons. |
| `evaluation_all_memory_3b/` | Overall comparison of the five LLM-based memory configurations. |
| `evaluation_logistic_regression/` | Conventional baseline and matched LLM comparisons. |
| `stability_memory_*/` | Stability context-generation progress; a folder or config alone does not establish a completed prediction/evaluation run. |
| `optmem_benchmark_4workers/` | Reviewed benchmark summaries and configuration, if available. |

Only reviewed files actually included in the snapshot will be present. To reproduce them, start with the authorized dataset and follow the pipeline above rather than treating the aggregate files as model inputs.

## Troubleshooting and reproducibility

```powershell
python memory_models.py --help
python run_predictions.py --help
python evaluate_models.py --help
python memory_models.py --self-test
python run_predictions.py --self-test
```

The built-in tests, where supported, use synthetic or mocked data; they do not validate every external service integration. Run additional synthetic smoke tests before processing real patient records. Check saved configuration files for package-compatible settings and model identifiers. Version-specific flags such as `--workers`, `--repeat-start`, `--repeat-seed-mode`, and `--require-stability-design` require the corresponding updated scripts; do not assume they exist in every copy. For exact reproduction, preserve the original dataset version, cohort selection, script versions, model digest, memory configuration, and prediction settings.

## Data access and sharing

- Obtain MIMIC-IV through [PhysioNet](https://physionet.org/content/mimiciv/3.1/) and comply with its credentialing and data-use agreement.
- Keep raw clinical data, admission-level labels, patient histories, memory contexts, individual predictions, and patient-level checkpoints in an authorized research environment. Do not commit them to this repository, even if private.
- Share only aggregate outputs that have been reviewed for disclosure risks, including rare events and small subgroups, and are permitted under the applicable agreement. Check source code and configuration files for credentials, embedded records, and sensitive local paths.
- Review the original licenses and attribution requirements before redistributing third-party implementations, including OptMem. Obtain required third-party code independently if it is not included.
- This project is for research and education only. It is not a validated clinical decision-support system.

For more information, see [`commands.txt`](commands.txt), [`SHARING_NOTES.md`](SHARING_NOTES.md), and the README within each project folder.
