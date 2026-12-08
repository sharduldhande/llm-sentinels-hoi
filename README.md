# epi-project

Code for the CSE 8803 EPI course project (Georgia Tech, Fall 2026):
**Self-Consistency and Memory Efficiency over Long Patient Contexts: HOI Surveillance.**
Authors: Shardul Dhande and Ji Hong Cha.

Paper: [`docs/paper.pdf`](docs/paper.pdf).

The project asks how agent memory (full history, sliding windows, retrieval, and the memory products
Mem0, Letta, cognee and OptMem) affects an LLM's daily prediction of hospital-onset infection (HOI).
It was carried out on two databases, each in its own folder with its own README.

## Repository layout

```
README.md      this file: overview, layout, shared label SQL
docs/          project webpage (index.html) and the final report (paper.pdf)
sql/           shared HOI label scripts for MIMIC-IV and MIMIC-III (BigQuery)
MIMIC-IV/      Ji Hong Cha's study
  final/         Llama 3.2 3B + Gemma 4 31B, memory configs, stability, baselines (results in the paper)
  initial_3b/    earlier Llama 3.2 3B-only release, superseded by final/
MIMIC-III/     Shardul Dhande's study
  memory_study/  memory under fixed token budgets (Llama 3.1 8B/70B, MedGemma, Nemotron),
                 Mem0, Letta and cognee, whole-cohort tabular baselines, tests
  sql_cohort/    cohort summary queries
```

| Folder | Database | Start here |
|---|---|---|
| [`MIMIC-IV/`](MIMIC-IV/README.md) | MIMIC-IV v3.1 | [`MIMIC-IV/final/README_GEMMA31B.md`](MIMIC-IV/final/README_GEMMA31B.md) |
| [`MIMIC-III/`](MIMIC-III/README.md) | MIMIC-III v1.4 (with clinical notes) | [`MIMIC-III/README.md`](MIMIC-III/README.md) |
| [`sql/`](#sql-scripts-sql) | both | The shared HOI label definitions (below) |

Both studies run language models locally (vLLM on one large GPU, e.g. an H100); no patient data is
sent to a hosted API.

This repo holds code and aggregate results only. It contains no MIMIC data: under the PhysioNet
data use agreement, patient-level rows stay in BigQuery or on the machine that runs the study.

## SQL scripts (`sql/`)

Two BigQuery scripts build and save the **hospital-onset infection (HOI) labels** for the study
cohort, one for each database:

| Script | Database | Tables it writes |
|---|---|---|
| `sql/hoi_labels_table_mimic4.sql` | MIMIC-IV v3.1 (`physionet-data.mimiciv_3_1_*`) | `epi_project.hoi_admissions_mimic4`, `epi_project.hoi_days_mimic4` |
| `sql/hoi_labels_table_mimic3.sql` | MIMIC-III v1.4 (`physionet-data.mimiciii_clinical`) | `epi_project.hoi_admissions_mimic3`, `epi_project.hoi_days_mimic3` |

The two scripts apply the same definitions. They are separate files because the two databases
differ in table names, columns and time resolution.

### What each script does

Each script runs as one multi-statement job with three steps.

**1. Admission-level label table (`hoi_admissions_*`)**

- **Suspected infection** (Sepsis-3 style, Seymour et al. 2016, as in MIT-LCP mimic-code): a
  systemic antibiotic start with a culture drawn up to 72 h before it or up to 24 h after it.
  The onset time is whichever of the two came first. Topical, eye and ear antibiotics are left out.
- **Cohort:** adults (age 18 or older) with a stay of at least 3 days. Admissions whose first
  suspected infection comes within 48 h of admission are dropped as present on admission.
- **Labels:**
  - `y_confirmed` is the **primary label**: hospital-onset infection (first suspected infection
    48 h or more after admission) where a non-screening culture drawn within ±24 h of onset
    grew an organism. Unconfirmed episodes count as negatives.
  - `y_suspected` is the **broad label**, for sensitivity analysis: any suspected infection
    48 h or more after admission, confirmed or not.
- **Other columns:** `subject_id`, `hadm_id`, admission and discharge times, age, length of stay,
  `onset_time` and `onset_day` (for confirmed cases), `suspected_time`, and `at_risk_end`
  (onset time for positives, discharge time otherwise). There are also subgroup flags for ICU stay,
  diabetes, CKD and COPD, taken from ICD codes.

**2. Daily prediction table (`hoi_days_*`)**

- There is one row for every midnight after admission while the patient is still at risk
  (before onset and before discharge), with `cutoff_time` and `day_index` (1 = first midnight).
- `y = 1` if confirmed onset falls in the 24 h after that cutoff. Each positive admission has
  exactly one `y = 1` row.
- Features for a row must use only data timestamped before `cutoff_time`.
- This table covers the primary label only. The broad label ends at-risk time earlier, so it
  would need its own daily table.

**3. Sanity check**

- The last statement returns one aggregate row: admissions, confirmed and suspected infections,
  patient-days, positive days, and admissions with more than one positive day (this should be 0).
- Only this row should ever be copied out of BigQuery.

### MIMIC-III differences

- Antibiotic starts are dates only, so onset times and the 48 h cutoff are resolved to the day.
- Age comes from date of birth. Patients older than 89 have a shifted birth date (age around 300),
  so they land in the 65+ group.
- Diagnoses are ICD-9 only.
- Almost every MIMIC-III admission includes an ICU stay.

### Running

1. Create a dataset named `epi_project` in your Google Cloud project, location **US** (the same
   location as `physionet-data`). BigQuery names cannot contain hyphens, so the repo name
   `epi-project` becomes `epi_project`.
2. Run each file as a script, in the BigQuery console or with the CLI:

   ```bash
   bq query --use_legacy_sql=false < sql/hoi_labels_table_mimic4.sql
   ```

   Re-running replaces the tables.

### Expected check rows

These are the results from the Nov 25, 2026 run:

| | n_adm | n_confirmed | n_suspected | n_days | n_pos_days | n_adm_multi_pos |
|---|---|---|---|---|---|---|
| MIMIC-IV | 142,689 | 6,517 | 16,410 | 1,022,478 | 6,517 | 0 |
| MIMIC-III | 19,260 | 1,816 | 4,504 | 176,315 | 1,816 | 0 |

The cohort and label logic is copied from the project's summary queries
(`MIMIC-III/sql_cohort/hai_confirmed_summary*.sql`), and the counts match the cohort statistics
reported in the milestone.
