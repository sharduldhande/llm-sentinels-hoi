-- Creates NEW table epi_project.ms_v2_ablation_days without modifying any existing tables.
-- Computes strictly causal (known at cutoff_time) workup-washout flags on hoi_days_mimic3_v2
-- PLUS v1_workup_naive (original v1 onset timing, censored at first suspected infection),
-- so a single full-cohort XGB/LR ablation cleanly separates:
--   1. E_v1_workup_naive : v1 onset times (with 659 abx-date shifts), zero post-workup rows
--   2. B_v2_workup_naive : v2 fixed onset times, zero post-workup rows (cutoff < first soi)
--   3. C1_v2_washout_7d  : v2 fixed onset times, >= 7d without prior suspected infection
--   4. C2_v2_washout_14d : v2 fixed onset times, >= 14d without prior suspected infection (NHSN RIT)
--   5. D_v2_all          : all v2 confirmed HOIs (incl. <=3d active-workup rows)
--
-- Ends with AGGREGATE-ONLY counts. Patient-level rows stay in BigQuery.

CREATE OR REPLACE TABLE epi_project.ms_v2_ablation_days AS
WITH adm AS (
  SELECT a.subject_id, a.hadm_id,
         CAST(a.admittime AS DATETIME) AS admittime,
         CAST(a.dischtime AS DATETIME) AS dischtime
  FROM `physionet-data.mimiciii_clinical.admissions` a
),
abx AS (
  SELECT DISTINCT hadm_id, CAST(startdate AS DATETIME) AS abx_time
  FROM `physionet-data.mimiciii_clinical.prescriptions`
  WHERE hadm_id IS NOT NULL AND startdate IS NOT NULL
    AND REGEXP_CONTAINS(LOWER(drug),
      r'amikacin|amoxicill|ampicill|augmentin|azithromycin|aztreonam|bactrim|cefazolin|cefoxitin|ceftazidime|cefepime|cefotetan|cefotaxime|ceftaroline|cefpodoxime|ceftriaxone|cefuroxime|cephalexin|cefdinir|cefadroxil|ciprofloxacin|cipro|clarithromycin|clindamycin|daptomycin|dicloxacillin|doxycycline|ertapenem|erythromycin|gentamicin|imipenem|levofloxacin|linezolid|meropenem|metronidazole|minocycline|moxifloxacin|nafcillin|nitrofurantoin|oxacillin|penicillin|piperacillin|zosyn|rifampin|sulfamethoxazole|trimethoprim|tigecycline|tobramycin|unasyn|vancomycin')
    AND NOT REGEXP_CONTAINS(LOWER(drug), r'cream|ointment|oint|gel|drops|ophth|otic|lotion|desensitization|topical')
    AND (route IS NULL OR UPPER(route) NOT IN ('OU','OS','OD','AU','AS','AD','TP','EAR','EYE'))
),
cx AS (
  SELECT DISTINCT a.hadm_id,
         COALESCE(CAST(m.charttime AS DATETIME), CAST(m.chartdate AS DATETIME)) AS cx_time,
         m.charttime IS NOT NULL AS has_cx_time
  FROM `physionet-data.mimiciii_clinical.microbiologyevents` m
  JOIN adm a
    ON m.subject_id = a.subject_id
   AND COALESCE(CAST(m.charttime AS DATETIME), CAST(m.chartdate AS DATETIME))
       BETWEEN DATETIME_SUB(a.admittime, INTERVAL 1 DAY) AND a.dischtime
),
-- Every suspected (abx, cx) pair using v2 fixed timestamp
v2_pairs AS (
  SELECT DISTINCT abx.hadm_id,
         CASE
           WHEN DATE(abx.abx_time) = DATE(cx.cx_time) AND cx.has_cx_time THEN cx.cx_time
           WHEN DATE(cx.cx_time) < DATE(abx.abx_time) AND cx.has_cx_time THEN cx.cx_time
           ELSE DATETIME_ADD(LEAST(abx.abx_time, cx.cx_time), INTERVAL 1 SECOND)
         END AS pair_time
  FROM abx JOIN cx USING (hadm_id)
  WHERE cx.cx_time BETWEEN DATETIME_SUB(abx.abx_time, INTERVAL 72 HOUR)
                       AND DATETIME_ADD(abx.abx_time, INTERVAL 24 HOUR)
),
-- Strictly causal: most recent suspected pair at or before cutoff_time
v2_with_prior AS (
  SELECT d.hadm_id, d.subject_id, d.cutoff_time, d.day_index, d.y AS y_v2,
         MAX(p.pair_time) AS last_prior_soi_time
  FROM epi_project.hoi_days_mimic3_v2 d
  LEFT JOIN v2_pairs p
    ON p.hadm_id = d.hadm_id
   AND p.pair_time <= d.cutoff_time
  WHERE d.day_index >= 2
  GROUP BY d.hadm_id, d.subject_id, d.cutoff_time, d.day_index, d.y
),
-- v1 workup-naive: rows from hoi_days_mimic3 (day_index >= 2) strictly before v1 suspected_time
v1_clean AS (
  SELECT d.hadm_id, d.day_index, d.y AS y_v1
  FROM epi_project.hoi_days_mimic3 d
  JOIN epi_project.hoi_admissions_mimic3 a USING (hadm_id)
  WHERE d.day_index >= 2
    AND (a.suspected_time IS NULL OR d.cutoff_time < a.suspected_time)
)
SELECT v.hadm_id, v.subject_id, v.day_index, v.y_v2,
       DATETIME_DIFF(v.cutoff_time, v.last_prior_soi_time, HOUR) AS hours_since_prior_soi,
       v.last_prior_soi_time IS NULL AS in_v2_workup_naive,
       (v.last_prior_soi_time IS NULL
        OR DATETIME_DIFF(v.cutoff_time, v.last_prior_soi_time, HOUR) >= 7 * 24) AS in_v2_washout_7d,
       (v.last_prior_soi_time IS NULL
        OR DATETIME_DIFF(v.cutoff_time, v.last_prior_soi_time, HOUR) >= 14 * 24) AS in_v2_washout_14d,
       c.y_v1 IS NOT NULL AS in_v1_workup_naive,
       c.y_v1
FROM v2_with_prior v
LEFT JOIN v1_clean c
  ON c.hadm_id = v.hadm_id AND c.day_index = v.day_index;

-- AGGREGATE-ONLY summary by cohort and day group
WITH expanded AS (
  SELECT 'E_v1_workup_naive' AS cohort, day_index, y_v1 AS y FROM epi_project.ms_v2_ablation_days WHERE in_v1_workup_naive
  UNION ALL
  SELECT 'B_v2_workup_naive' AS cohort, day_index, y_v2 AS y FROM epi_project.ms_v2_ablation_days WHERE in_v2_workup_naive
  UNION ALL
  SELECT 'C1_v2_washout_7d' AS cohort, day_index, y_v2 AS y FROM epi_project.ms_v2_ablation_days WHERE in_v2_washout_7d
  UNION ALL
  SELECT 'C2_v2_washout_14d' AS cohort, day_index, y_v2 AS y FROM epi_project.ms_v2_ablation_days WHERE in_v2_washout_14d
  UNION ALL
  SELECT 'D_v2_all' AS cohort, day_index, y_v2 AS y FROM epi_project.ms_v2_ablation_days
)
SELECT cohort,
       CASE
         WHEN day_index <= 3 THEN '2-3'
         WHEN day_index <= 7 THEN '4-7'
         WHEN day_index <= 14 THEN '8-14'
         ELSE '15+'
       END AS day_group,
       COUNT(*) AS n_days,
       SUM(y) AS n_pos,
       ROUND(100.0 * AVG(y), 3) AS prev_pct
FROM expanded
GROUP BY cohort, day_group
ORDER BY cohort,
         CASE day_group WHEN '2-3' THEN 1 WHEN '4-7' THEN 2 WHEN '8-14' THEN 3 ELSE 4 END;
