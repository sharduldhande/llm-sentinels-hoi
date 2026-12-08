# Agent memory for hospital-onset infection prediction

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
- models run on a self-hosted vLLM server on the GPU machine, with all endpoints on loopback;
- patient-level tables, prompts and scores stay in BigQuery and a private GCS bucket;
- `.gitignore` blocks Parquet, JSONL, pickles and the other formats such data would come in.

To run against real data, replace the `YOUR-BUCKET` placeholder with your own private bucket and
`/path/to/epi` with your cluster folder.

## Layout

```
sql_cohort/                 HOI label tables and cohort summaries (MIMIC-III and MIMIC-IV)
memory_study/
  sql/                      extraction for the memory study: sample, notes, events, v2 labels
  SCHEMA.md                 the four extracted tables and the visibility rule
  memstudy/
    render.py, prompt.py    day blocks and the prompt layout
    conditions.py           memory conditions under a token budget
    mem0_writer.py,         phase A: write each product's memory day by day on the GPU
    letta_writer.py,
    cognee_writer.py
    memory_checks.py        leak, event-order and per-admission isolation checks for the writers
    backends.py, runner.py  resumable scoring (vLLM, fake, prompt-only, hosted API)
    features.py,            tabular features and cross-fitted LR / XGBoost baselines
    baselines.py
    evaluate*.py,           weighted AUROC, paired bootstrap, sensitivity analyses,
    length_control.py,      prompt-length controls, report tables
    report_tables.py
    synth.py                synthetic patients with the real schema (used by the tests)
  tests/                    pytest suite, synthetic data only
  pod_*.sh, pod_launch.py   launchers for a single-GPU cloud pod
  ice/                      Slurm jobs for a university GPU cluster
  colab/                    Colab scripts (model scoring, fine-tune experiment)
  analysis/                 one-off evaluation scripts (clinical-score thresholds, device scores,
                            per-model evaluations)
```

## Quick start (synthetic data, no GPU)

Python 3.11+.

```bash
cd memory_study
pip install -r ../requirements.txt
python -m pytest -q --ignore=tests/test_cognee.py   # cognee tests need cognee installed

# end-to-end scoring run on 20 synthetic admissions with the fake backend
python -c "from memstudy.synth import make_dataset, write_dataset; from memstudy.storage import Store; write_dataset(make_dataset(n_pos=10, n_neg=10), Store('/tmp/synth/data'))"
python run_scoring.py --data /tmp/synth/data --out /tmp/synth/run --backend fake \
  --configs no_memory:both:-1,recent_window:both:4000,retrieval:both:4000
```

`/tmp/synth/run/status.json` reports progress; scores are written per configuration under
`scores/`. Runs are resumable: rerunning skips rows that are already scored.

## Real runs

1. Build the label tables (`sql_cohort/hoi_labels_table_mimic3.sql`), then the study tables
   (`memory_study/sql/v2_00` to `v2_06`, in order) with `bq query --nouse_legacy_sql < file.sql`.
2. Export `ms_sample_adm`, `ms_days`, `ms_events`, `ms_notes` as Parquet to your bucket.
3. Score on a GPU: `python run_scoring.py --data gs://YOUR-BUCKET/data/v2 --out gs://YOUR-BUCKET/runs/<name> --backend vllm --model <hf model> --configs ...`
   (or the `pod_stage0.sh` / `ice/*.sbatch` wrappers, which read the same settings from `MS_*`
   environment variables).
4. Memory products: `MS_SYSTEM=mem0|letta|cognee ./pod_memory.sh` writes memory once (phase A);
   scoring then reads it with `--restrict-to-memory` and `MS_MEMORY_DIR` (phase B).
5. Baselines and evaluation run on CPU where the data lives
   (`python -m memstudy.post`, `memstudy.evaluate`, `memstudy.report_tables`); only aggregate CSVs
   should leave that machine.

Credentials (a bucket-scoped service-account key, a Hugging Face token for gated models) are read
from environment variables or files outside the repository and are never committed.

## Tested with

vLLM 0.34, Llama 3.1 8B / 70B (AWQ), MedGemma, `mem0ai==2.2.1`, `letta==0.16.8`, `cognee==1.6.11`.
