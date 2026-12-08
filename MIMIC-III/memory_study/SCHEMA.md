# Data schema

Four tables, built in BigQuery (`epi_project` dataset) by `sql/01_sample.sql`, `sql/02_notes.sql`
and `sql/03_events.sql`, and exported as Parquet to `data/<version>/<table>/` (see the top-level README).
All of them are patient-level: they stay in BigQuery and on the machine that runs the study.
`memstudy/synth.py` produces synthetic tables with exactly these columns for tests.

## Visibility rule

A scored row is a midnight cutoff with `day_index = n` (1 = first midnight after admission).
Items are grouped into day blocks by `hosp_day` (1 = admission date). The cutoff with
`day_index = n` may show blocks `hosp_day <= n` and nothing else. `block_date` is the date whose
end makes an item visible: `block_date = DATE(avail_time - 1 microsecond)`, and
`hosp_day = block_date - admission date + 1` (floored at 1).

## `ms_sample_adm`: one row per sampled admission

| column | type | meaning |
|---|---|---|
| `subject_id` | INTEGER | patient |
| `hadm_id` | INTEGER | admission |
| `admittime` | DATETIME | admission time (shifted) |
| `dischtime` | DATETIME | discharge time |
| `at_risk_end` | DATETIME | onset for positive admissions, discharge otherwise |
| `onset_time` | DATETIME | culture-confirmed HOI onset (null for negatives) |
| `y_adm` | INTEGER | 1 if the admission has an HOI |
| `icu` | INTEGER | any ICU stay |
| `diabetes` | INTEGER | ICD-9 250 |
| `ckd` | INTEGER | ICD-9 585 |
| `copd` | INTEGER | ICD-9 491, 492, 496 |
| `los_days` | FLOAT | length of stay |
| `age` | FLOAT | age at admission, capped at 90 |
| `gender` | STRING | F or M |
| `admission_type` | STRING | EMERGENCY, ELECTIVE, URGENT, NEWBORN |
| `n_class` | INTEGER | cohort admissions with the same `y_adm` |
| `p_adm_s1` | FLOAT | probability this admission was sampled for stage 1 |
| `p_adm_s0` | FLOAT | probability for stage 0 |
| `in_stage0` | BOOLEAN | in the stage 0 subset (400 + 400 admissions) |

## `ms_days`: one row per at-risk midnight of a sampled admission

| column | type | meaning |
|---|---|---|
| `hadm_id` | INTEGER | admission |
| `subject_id` | INTEGER | patient (bootstrap and cross-fitting cluster) |
| `cutoff_time` | DATETIME | the midnight |
| `day_index` | INTEGER | 1 = first midnight after admission |
| `y` | INTEGER | 1 if onset falls in the next 24 h |
| `in_stage0` | BOOLEAN | admission is in the stage 0 subset |
| `scored` | BOOLEAN | row is scored (all positive days; sampled non-event days, day_index >= 2) |
| `p_day` | FLOAT | probability the day was selected (1 for positive days) |
| `w_s1` | FLOAT | stage 1 weight, 1 / (p_adm_s1 * p_day); null when not scored |
| `w_s0` | FLOAT | stage 0 weight, 1 / (p_adm_s0 * p_day); null outside stage 0 |

## `ms_events`: one row per admission, day block and item

| column | type | meaning |
|---|---|---|
| `hadm_id` | INTEGER | admission |
| `block_date` | DATE | see visibility rule |
| `hosp_day` | INTEGER | day block |
| `kind` | STRING | vital, lab, device, abx, culture |
| `name` | STRING | item name, e.g. heart_rate, wbc, central_line; drug name for abx; culture_drawn |
| `n` | INTEGER | number of source rows that day |
| `v_min` | FLOAT | minimum value (vitals, labs) |
| `v_max` | FLOAT | maximum value |
| `v_first` | FLOAT | first value by chart time |
| `v_last` | FLOAT | last value by chart time |
| `abn_any` | INTEGER | labs: any value flagged abnormal |
| `txt` | STRING | abx: route; culture: specimen types, `; `-separated |

## `ms_notes`: one row per note and sampled admission

| column | type | meaning |
|---|---|---|
| `hadm_id` | INTEGER | the sampled admission the note is attached to |
| `source` | STRING | current (this admission) or prior (an earlier admission of the patient) |
| `note_id` | INTEGER | noteevents row_id |
| `category` | STRING | noteevents category |
| `description` | STRING | noteevents description |
| `chart_time` | DATETIME | charttime, else chartdate |
| `avail_time` | DATETIME | when the note could be read (see sql/02_notes.sql) |
| `block_date` | DATE | see visibility rule |
| `hosp_day` | INTEGER | day block (null for prior notes) |
| `days_before_admit` | INTEGER | prior notes: days before this admission (null for current) |
| `text` | STRING | note text |
