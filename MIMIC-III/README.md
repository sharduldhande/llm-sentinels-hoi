# MIMIC-III: agent memory for hospital-onset infection prediction

Code for a course project (CSE 8803 EPI, Georgia Tech) that asks one question:

> When a zero-shot LLM predicts whether an inpatient will develop a hospital-onset infection (HOI)
> the next day, how much does **memory** of the earlier hospital days help, and which kind of
> memory helps most when the prompt budget is too small for the whole history?

Each scored row is a midnight in a MIMIC-III admission. The model sees a prompt built from the
patient's notes and structured data (labs, vitals, devices, antibiotics) up to that midnight and
is scored by `log P(Yes) - log P(No)` on its first answer token. Memory conditions differ only in
what they put in the prompt under a fixed token budget (1K, 4K, 16K, or no limit):

| Condition | What goes in the prompt |
|---|---|
| `no_memory` | Today's data only |
| `recent_window` | As many of the most recent earlier days as fit the budget, in time order |
| `full_history` / `full_history_newest_first` | Every earlier day (no budget) |
| `retrieval` | BM25-ranked chunks of earlier days most similar to today |
| `mem0`, `letta`, `cognee` | Memory written day by day by each product, then ranked into the budget |

Trained baselines (logistic regression and XGBoost on current-day or full-history features) are
scored on the same rows, and every comparison is paired with a bootstrap CI.

## Data

**No data is included, and none ever should be.** The code needs credentialed access to
[MIMIC-III](https://physionet.org/content/mimiciii/) on BigQuery. The PhysioNet data use agreement
forbids sharing patient-level rows and sending them to hosted LLM APIs, so:

- every SQL script either builds tables inside BigQuery or returns aggregates only;
- every model runs on the same machine through vLLM, and the memory products' servers listen on
  127.0.0.1 only;
- `.gitignore` blocks `data/`, `runs/`, Parquet, JSONL, CSV and the other formats such data would
  come in.

## Hardware

One machine with one 80 GB GPU (H100 or A100 80 GB) runs everything except Nemotron 3.5 Super, which
needs about 90 GB (an H100 NVL 94 GB or an H200). Llama 3.1 70B in 4-bit AWQ is about 40 GB of weights;
by our estimate the longest full-history prompt (about 73K tokens) adds about 24 GB of attention
cache, so it fits on one card. To split a model over several GPUs, set `TP=<n>` (tensor
parallelism). Letta needs root on that machine for Postgres (see `scripts/letta_setup.sh`).

## Layout

```
sql_cohort/                 cohort summary queries (the label scripts are in ../sql/)
memory_study/
  sql/                      extraction for the memory study: v2 labels, sample, notes, events,
                            sensitivity flags, clinical scores
  SCHEMA.md                 the four extracted tables and the visibility rule
  scripts/
    run_all.sh              every model, one after another
    run_llama8b.sh          Llama 3.1 8B: builds and saves all prompts, scores every condition,
                            writes the memory products' memory, runs baselines and evaluation
    score_model.sh          another model on the saved prompts: readout gate, then the grid
    write_memory.sh         phase A for mem0 | letta | cognee (local vLLM server on loopback)
    letta_setup.sh          Postgres + pgvector, Letta 0.16.8 server, local embeddings endpoint
  models/*.env              per-model settings (context length, readout gate, model quirks)
  memstudy/
    render.py, prompt.py    day blocks and the prompt layout
    conditions.py           memory conditions under a token budget
    mem0_writer.py,         phase A: write each product's memory day by day
    letta_writer.py,
    cognee_writer.py
    memory_checks.py        leak, event-order and per-admission isolation checks for the writers
    backends.py, runner.py  resumable scoring (vLLM, fake, prompt-only)
    sanity_check.py         readout gate for a model scored for the first time
    features.py,            tabular features and cross-fitted LR / XGBoost baselines
    baselines.py, post.py
    evaluate*.py,           weighted AUROC, paired bootstrap, sensitivity analyses,
    length_control.py,      prompt-length controls, report tables
    report_tables.py
    full_features.py,       whole-cohort tabular comparison (XGBoost, Nori, TabPFN)
    tabular_gpu.py
    synth.py                synthetic patients with the real schema (used by the tests)
    icl.py                  reference cases from other patients: builds and audits prompts with four
                            similar patients' records and known outcomes ahead of the patient's own
                            (one-day or Mem0 records; true, flipped or removed outcomes; random
                            patients); run `python -m memstudy.icl --help`, then score with
                            run_scoring.py --from-prompts
    cart_surrogate.py       surrogate decision trees (CART) fit to an LLM's scores: held-out fidelity,
                            first-split stability over patient bootstraps
  analysis/                 evaluation scripts for the later models and the clinical-score,
                            device-rule and alert-rate comparisons
  tests/                    pytest suite, synthetic data only
```

## Quick start (synthetic data, no GPU)

Python 3.11+.

```bash
cd memory_study
pip install -r ../requirements.txt
python -m pytest -q --ignore=tests/test_cognee.py   # cognee tests need cognee installed

# the whole 8B pipeline on 20 synthetic admissions, random scores, no memory products
python -c "from memstudy.synth import make_dataset, write_dataset; from memstudy.storage import Store; write_dataset(make_dataset(n_pos=10, n_neg=10), Store('/tmp/synth/data'))"
DATA=/tmp/synth/data RUNS=/tmp/synth/runs BACKEND=fake SKIP_MEMORY=1 bash scripts/run_llama8b.sh
```

Aggregate results land in `/tmp/synth/runs/s0-llama31-8b-v2/results/`. Runs are resumable:
rerunning a script skips rows that are already scored, and `status.json` in each run folder shows
progress.

## Full run

All commands run from `memory_study/`.

1. **Labels and tables (BigQuery).** Run `../sql/hoi_labels_table_mimic3.sql`, then
   `sql/v2_00` to `v2_06` in order, each with `bq query --nouse_legacy_sql < file.sql`.
2. **Export.** `bq extract` writes only to Cloud Storage, so export each table as Parquet to a
   private bucket of yours, then copy it down:

   | BigQuery table | local folder |
   |---|---|
   | `ms_v2_sample_adm`, `ms_v2_days`, `ms_v2_events`, `ms_v2_notes` | `data/v2/ms_sample_adm`, `ms_days`, `ms_events`, `ms_notes` |
   | `ms_v2_sens_flags` | `data/v2_sens/ms_sens_flags` |
   | `ms_v2_full_adm`, `ms_v2_full_events`, `ms_v2_ablation_days`, `ms_v2_ablation_cx72h`, `ms_v2_clin_scores` | `data/v2_full/` (same names) |

   For example: `bq extract --destination_format=PARQUET epi_project.ms_v2_days "gs://<your bucket>/v2/ms_days/part-*.parquet"`,
   then `gcloud storage cp -r gs://<your bucket>/v2/ms_days data/v2/`.
3. **Models.** Install vLLM on the GPU machine and log in to Hugging Face for the gated
   models (`huggingface-cli login`; the token stays in your Hugging Face cache, outside the repo).
4. **Everything:** `bash scripts/run_all.sh`. Or one step at a time:
   ```bash
   bash scripts/run_llama8b.sh                       # must come first: builds the saved prompts
   bash scripts/score_model.sh models/llama31-70b-awq.env
   bash scripts/score_model.sh models/medgemma2-e4b.env
   ```
   Each run's aggregate tables are written to `runs/<run>/results/`.
5. **Whole-cohort baselines** (CPU): `python analysis/whole_cohort_baselines.py` trains logistic
   regression and XGBoost out-of-fold on all 128,209 cohort days and writes their scores for the
   sampled days to `runs/v2-baselines/`; `python analysis/whole_cohort_baselines_primary.py` repeats
   the check on primary days only. The per-model evaluations in `analysis/eval_*.py` compare against
   these scores.
6. **Whole-cohort tabular comparison** (CPU, after step 4's 8B run): `python analysis/tabular_inputs.py`
   builds the whole-cohort features and folds and the XGBoost scores under `runs/v2-tabular-compare/`;
   then `python -m memstudy.tabular_gpu` adds Nori and TabPFN (one GPU).
7. **Further analyses** (CPU): `python -m memstudy.evaluate_sensitivity`, `python -m memstudy.report_tables`,
   `memstudy.length_control.length_control(rows, scores)` (a function), and the scripts in
   `analysis/` (run from `memory_study/`).

## Tested with

Models: Llama 3.1 8B and 70B (AWQ), MedGemma 1.5 4B, MedGemma 2 E4B and 26B-A4B, Nemotron 3.5 Super.
Packages: vLLM 0.34 for the Llama runs; Gemma 4 models need a transformers release that knows them
(5.22.2 worked); `mem0ai==2.2.1`, `letta==0.16.8`, `cognee==1.6.11`.
