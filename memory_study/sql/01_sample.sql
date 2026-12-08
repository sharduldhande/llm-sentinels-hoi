-- Stage 0/1 sample for the memory study (MIMIC-III). Creates two tables in epi_project:
--   ms_sample_adm  one row per sampled admission, with sampling probabilities
--   ms_days        one row per at-risk midnight of a sampled admission, with the scored flag
--                  and inverse-probability weights for stage 1 and stage 0
-- Ends with an AGGREGATE-ONLY check. Patient-level rows stay in BigQuery.
--
-- Design:
--   * All positive admissions (y_confirmed = 1) plus k = 1 negative admission per positive.
--   * Stage 0 is a subset: the first 400 positive and 400 negative admissions in hash order.
--   * Scored rows: every positive day, plus about 5 non-event days per positive day, drawn by a
--     seeded hash among non-event days with day_index >= 2. Day 1 is never scored: onset needs
--     >= 48 h after admission, so no event can follow the first midnight.
--   * Weights undo both sampling steps: w = 1 / (p_admission * p_day).
-- Selection is deterministic (FARM_FINGERPRINT of a salt and the id), so reruns give the same sample.

DECLARE salt STRING DEFAULT 'epi-memory-v1';
DECLARE neg_adm_per_pos INT64 DEFAULT 1;
DECLARE n_stage0_per_class INT64 DEFAULT 400;
DECLARE neg_days_per_pos_day INT64 DEFAULT 5;
DECLARE n_pos_days INT64;
DECLARE n_nonevent_days INT64;
DECLARE p_day FLOAT64;

CREATE OR REPLACE TABLE epi_project.ms_sample_adm AS
WITH a AS (
  SELECT h.*, FARM_FINGERPRINT(CONCAT(salt, ':adm:', CAST(h.hadm_id AS STRING))) AS hkey
  FROM epi_project.hoi_admissions_mimic3 h
),
ranked AS (
  SELECT a.*,
         ROW_NUMBER() OVER (PARTITION BY y_confirmed ORDER BY hkey) AS rk,
         COUNT(*) OVER (PARTITION BY y_confirmed) AS n_class
  FROM a
),
npos AS (SELECT COUNTIF(y_confirmed = 1) AS n FROM epi_project.hoi_admissions_mimic3)
SELECT r.subject_id, r.hadm_id, r.admittime, r.dischtime, r.at_risk_end, r.onset_time,
       r.y_confirmed AS y_adm, r.icu, r.diabetes, r.ckd, r.copd, r.los_days,
       LEAST(r.age, 90) AS age,                       -- MIMIC-III shifts ages over 89 to ~300
       p.gender, ad.admission_type,
       r.n_class,
       IF(r.y_confirmed = 1, 1.0, LEAST(1.0, neg_adm_per_pos * npos.n / r.n_class)) AS p_adm_s1,
       LEAST(1.0, n_stage0_per_class / r.n_class) AS p_adm_s0,
       r.rk <= n_stage0_per_class AS in_stage0
FROM ranked r
CROSS JOIN npos
JOIN `physionet-data.mimiciii_clinical.patients` p ON p.subject_id = r.subject_id
JOIN `physionet-data.mimiciii_clinical.admissions` ad ON ad.hadm_id = r.hadm_id
WHERE r.y_confirmed = 1 OR r.rk <= neg_adm_per_pos * npos.n;

SET n_pos_days = (
  SELECT SUM(d.y) FROM epi_project.hoi_days_mimic3 d
  JOIN epi_project.ms_sample_adm s USING (hadm_id));
SET n_nonevent_days = (
  SELECT COUNTIF(d.y = 0 AND d.day_index >= 2) FROM epi_project.hoi_days_mimic3 d
  JOIN epi_project.ms_sample_adm s USING (hadm_id));
SET p_day = LEAST(1.0, neg_days_per_pos_day * n_pos_days / n_nonevent_days);

CREATE OR REPLACE TABLE epi_project.ms_days AS
WITH d AS (
  SELECT d.hadm_id, s.subject_id, d.cutoff_time, d.day_index, d.y,
         s.in_stage0, s.p_adm_s1, s.p_adm_s0,
         MOD(ABS(FARM_FINGERPRINT(CONCAT(salt, ':day:', CAST(d.hadm_id AS STRING), ':',
                                         CAST(d.day_index AS STRING)))), 1000000) / 1e6 AS u
  FROM epi_project.hoi_days_mimic3 d
  JOIN epi_project.ms_sample_adm s USING (hadm_id)
)
SELECT hadm_id, subject_id, cutoff_time, day_index, y, in_stage0,
       (y = 1) OR (day_index >= 2 AND u < p_day) AS scored,
       IF(y = 1, 1.0, p_day) AS p_day,
       IF((y = 1) OR (day_index >= 2 AND u < p_day),
          1.0 / (p_adm_s1 * IF(y = 1, 1.0, p_day)), NULL) AS w_s1,
       IF(in_stage0 AND ((y = 1) OR (day_index >= 2 AND u < p_day)),
          1.0 / (p_adm_s0 * IF(y = 1, 1.0, p_day)), NULL) AS w_s0
FROM d;

-- AGGREGATE-ONLY check.
SELECT IF(in_stage0, 'stage0 subset', 'stage1 only') AS part,
       COUNT(DISTINCT IF(y_adm = 1, hadm_id, NULL)) AS n_pos_adm,
       COUNT(DISTINCT IF(y_adm = 0, hadm_id, NULL)) AS n_neg_adm,
       (SELECT COUNT(*) FROM epi_project.ms_days dd WHERE dd.in_stage0 = s.in_stage0) AS n_days,
       (SELECT COUNTIF(scored) FROM epi_project.ms_days dd WHERE dd.in_stage0 = s.in_stage0) AS n_scored,
       (SELECT COUNTIF(scored AND y = 1) FROM epi_project.ms_days dd WHERE dd.in_stage0 = s.in_stage0) AS n_scored_pos,
       (SELECT COUNTIF(scored AND day_index < 2) FROM epi_project.ms_days dd WHERE dd.in_stage0 = s.in_stage0) AS n_scored_day1,
       ROUND(p_day, 4) AS p_day,
       ROUND(MIN(p_adm_s1), 4) AS min_p_adm_s1, ROUND(MIN(p_adm_s0), 4) AS min_p_adm_s0
FROM epi_project.ms_sample_adm s
GROUP BY in_stage0
ORDER BY part;
