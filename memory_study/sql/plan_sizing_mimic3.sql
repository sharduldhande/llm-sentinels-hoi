-- Sizing numbers for the experiment plan (MIMIC-III). AGGREGATE ONLY.
-- Same temp tables as memory_pressure_mimic3.sql; day 1 rows are dropped (no events possible).
CREATE TEMP TABLE notes AS
SELECT n.subject_id, n.hadm_id, TRIM(n.category) AS category,
       COALESCE(n.storetime, n.charttime,
                DATETIME_ADD(DATETIME(CAST(n.chartdate AS DATE)), INTERVAL 1 DAY)) AS avail_time,
       IF(n.storetime IS NULL AND n.charttime IS NULL, 1, 0) AS date_only,
       LENGTH(n.text) / 4 AS tok
FROM `physionet-data.mimiciii_notes.noteevents` n
WHERE IFNULL(CAST(n.iserror AS STRING), '') != '1'
  AND n.subject_id IN (SELECT subject_id FROM epi_project.hoi_admissions_mimic3);

-- Current-admission text before each cutoff, and the part that arrived in the last 24 h
-- (the last-24 h part is roughly what a "no memory, today only" condition would see).
CREATE TEMP TABLE cur AS
SELECT d.hadm_id, d.cutoff_time,
       SUM(n.tok) AS cur_tok,
       SUM(IF(n.avail_time > DATETIME_SUB(d.cutoff_time, INTERVAL 24 HOUR), n.tok, 0)) AS last24_tok
FROM epi_project.hoi_days_mimic3 d
JOIN notes n
  ON n.hadm_id = d.hadm_id
 AND n.category != 'Discharge summary'
 AND n.avail_time <= d.cutoff_time
GROUP BY d.hadm_id, d.cutoff_time;

-- Text from earlier admissions of the same patient (fixed for the whole admission).
CREATE TEMP TABLE prior AS
SELECT a.hadm_id, SUM(n.tok) AS prior_tok, COUNT(DISTINCT n.hadm_id) AS prior_adm_with_notes
FROM epi_project.hoi_admissions_mimic3 a
JOIN notes n
  ON n.subject_id = a.subject_id
 AND n.avail_time < a.admittime
 AND (n.hadm_id IS NULL OR n.hadm_id != a.hadm_id)
GROUP BY a.hadm_id;

CREATE TEMP TABLE dt AS
SELECT d.hadm_id, d.day_index, d.y,
       IFNULL(c.cur_tok, 0)    AS cur_tok,
       IFNULL(c.last24_tok, 0) AS last24_tok,
       IFNULL(p.prior_tok, 0)  AS prior_tok,
       IFNULL(c.cur_tok, 0) + IFNULL(p.prior_tok, 0) AS all_tok
FROM epi_project.hoi_days_mimic3 d
LEFT JOIN cur c   ON c.hadm_id = d.hadm_id AND c.cutoff_time = d.cutoff_time
LEFT JOIN prior p ON p.hadm_id = d.hadm_id;

-- RESULT 1: rows and average prompt text per row under each budget (days 2+).
SELECT IF(a.y_confirmed = 1, 'positive admissions', 'negative admissions') AS adm_type,
       COUNT(DISTINCT d.hadm_id) AS n_adm, COUNT(*) AS n_days, SUM(d.y) AS n_pos_days,
       CAST(AVG(d.all_tok) AS INT64) AS mean_tok_all,
       CAST(AVG(LEAST(d.all_tok, 131072)) AS INT64) AS mean_tok_cap128k,
       CAST(AVG(LEAST(d.all_tok, 16384)) AS INT64) AS mean_tok_cap16k,
       CAST(AVG(LEAST(d.all_tok, 8192)) AS INT64)  AS mean_tok_cap8k,
       CAST(AVG(LEAST(d.all_tok, 4096)) AS INT64)  AS mean_tok_cap4k,
       CAST(AVG(LEAST(d.all_tok, 2048)) AS INT64)  AS mean_tok_cap2k,
       CAST(AVG(LEAST(d.all_tok, 1024)) AS INT64)  AS mean_tok_cap1k,
       CAST(AVG(d.cur_tok) AS INT64) AS mean_tok_this_adm,
       CAST(AVG(d.last24_tok) AS INT64) AS mean_tok_last24
FROM dt d JOIN epi_project.hoi_admissions_mimic3 a USING (hadm_id)
WHERE d.day_index >= 2
GROUP BY adm_type ORDER BY adm_type;

-- RESULT 2: charting-system era and rich-note coverage (days 2+).
WITH era AS (
  SELECT hadm_id, IF(MAX(IF(dbsource = 'metavision', 1, 0)) = 1, 'metavision', 'carevue only') AS era
  FROM `physionet-data.mimiciii_clinical.icustays` GROUP BY hadm_id
),
rich AS (
  SELECT DISTINCT hadm_id FROM notes WHERE category IN ('Physician', 'Nursing')
)
SELECT IFNULL(e.era, 'no icu stay') AS era,
       IF(r.hadm_id IS NULL, 'no', 'yes') AS has_physician_or_nursing_note,
       COUNT(DISTINCT d.hadm_id) AS n_adm, COUNT(*) AS n_days, SUM(d.y) AS n_pos_days,
       CAST(APPROX_QUANTILES(d.cur_tok, 2)[OFFSET(1)] AS INT64) AS median_tok_this_adm
FROM dt d
LEFT JOIN era e USING (hadm_id)
LEFT JOIN rich r USING (hadm_id)
WHERE d.day_index >= 2
GROUP BY era, has_physician_or_nursing_note ORDER BY era, has_physician_or_nursing_note;
