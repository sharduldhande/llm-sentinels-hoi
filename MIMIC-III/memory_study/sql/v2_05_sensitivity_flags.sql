-- Sensitivity analysis flags for unconfirmed infection workups on B_v2_workup_naive.
-- Creates ONE NEW table without modifying any existing tables:
--   epi_project.ms_v2_sens_flags
--
-- Exact 1:1 grain with epi_project.ms_v2_days (one row per (hadm_id, day_index), 11,038 rows):
--   hadm_id                            INT64   admission id
--   day_index                          INT64   hospital day index (>= 1)
--   adm_unconfirmed_workup             BOOL    TRUE iff this admission's follow-up in B_v2_workup_naive
--                                              was censored by an unconfirmed suspected workup
--                                              (first (abx, cx) pair < dischtime, y_adm = 0)
--   last_day_before_unconfirmed_workup BOOL    TRUE iff adm_unconfirmed_workup AND that first suspected
--                                              workup starts in (cutoff_time, cutoff_time + 24h]
--                                              (identically the admission's last followed day in ms_v2_days)
--   y_any_workup                       INT64   1 if confirmed HOI (y = 1) OR unconfirmed workup starts
--                                              in (cutoff_time, cutoff_time + 24h], else 0
--
-- Supports two sensitivity analyses on existing scored predictions (no GPU):
--   S1: drop rows with last_day_before_unconfirmed_workup = TRUE (and optionally adm_unconfirmed_workup)
--   S2: replace outcome y with y_any_workup (confirmed HOI OR unconfirmed workup starting in next 24h)
--
-- Uses the EXACT same antibiotic regex/exclusions, culture window [-1d, dischtime], (abx, cx) pairing
-- window [abx - 72h, abx + 24h], and same-day date-only antibiotic timestamp rule as v2_00–v2_03.
-- Ends with AGGREGATE-ONLY verification queries. Patient-level rows stay in BigQuery.

CREATE OR REPLACE TABLE epi_project.ms_v2_sens_flags AS
WITH adm_raw AS (
  SELECT a.subject_id,
         a.hadm_id,
         CAST(a.admittime AS DATETIME) AS admittime,
         CAST(a.dischtime AS DATETIME) AS dischtime
  FROM `physionet-data.mimiciii_clinical.admissions` a
  WHERE a.hadm_id IN (SELECT hadm_id FROM epi_project.ms_v2_sample_adm)
),
abx AS (
  SELECT DISTINCT hadm_id,
         CAST(startdate AS DATETIME) AS abx_time
  FROM `physionet-data.mimiciii_clinical.prescriptions`
  WHERE hadm_id IN (SELECT hadm_id FROM epi_project.ms_v2_sample_adm)
    AND startdate IS NOT NULL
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
  JOIN adm_raw a
    ON m.subject_id = a.subject_id
   AND COALESCE(CAST(m.charttime AS DATETIME), CAST(m.chartdate AS DATETIME))
       BETWEEN DATETIME_SUB(a.admittime, INTERVAL 1 DAY) AND a.dischtime
),
first_soi AS (
  SELECT abx.hadm_id,
         MIN(CASE
               -- Same calendar day and timestamped culture: avoid date-only abx snapping to 00:00:00
               WHEN DATE(abx.abx_time) = DATE(cx.cx_time) AND cx.has_cx_time THEN cx.cx_time
               -- Culture strictly earlier than abx calendar date and timestamped
               WHEN DATE(cx.cx_time) < DATE(abx.abx_time) AND cx.has_cx_time THEN cx.cx_time
               -- Date-only onset (abx earlier calendar day or date-only culture): +1s so midnight predicts 0-24h
               ELSE DATETIME_ADD(LEAST(abx.abx_time, cx.cx_time), INTERVAL 1 SECOND)
             END) AS first_soi_time
  FROM abx
  JOIN cx USING (hadm_id)
  WHERE cx.cx_time BETWEEN DATETIME_SUB(abx.abx_time, INTERVAL 72 HOUR)
                       AND DATETIME_ADD(abx.abx_time, INTERVAL 24 HOUR)
  GROUP BY abx.hadm_id
),
adm_flags AS (
  SELECT s.hadm_id,
         s.y_adm,
         fs.first_soi_time,
         (s.y_adm = 0
          AND fs.first_soi_time IS NOT NULL
          AND fs.first_soi_time < s.dischtime) AS adm_unconfirmed_workup
  FROM epi_project.ms_v2_sample_adm s
  LEFT JOIN first_soi fs USING (hadm_id)
)
SELECT d.hadm_id,
       d.day_index,
       af.adm_unconfirmed_workup,
       (af.adm_unconfirmed_workup
        AND af.first_soi_time > d.cutoff_time
        AND af.first_soi_time <= DATETIME_ADD(d.cutoff_time, INTERVAL 24 HOUR)) AS last_day_before_unconfirmed_workup,
       IF(d.y = 1
          OR (af.adm_unconfirmed_workup
              AND af.first_soi_time > d.cutoff_time
              AND af.first_soi_time <= DATETIME_ADD(d.cutoff_time, INTERVAL 24 HOUR)),
          1, 0) AS y_any_workup
FROM epi_project.ms_v2_days d
JOIN adm_flags af USING (hadm_id);


-- ---------------------------------------------------------------------------
-- AGGREGATE-ONLY verification checks (zero patient-level output)
-- ---------------------------------------------------------------------------
WITH joined AS (
  SELECT d.hadm_id,
         d.day_index,
         d.y,
         d.scored,
         d.in_stage0,
         d.cx_72h,
         f.adm_unconfirmed_workup,
         f.last_day_before_unconfirmed_workup,
         f.y_any_workup,
         MAX(d.day_index) OVER (PARTITION BY d.hadm_id) AS max_day_index
  FROM epi_project.ms_v2_days d
  LEFT JOIN epi_project.ms_v2_sens_flags f USING (hadm_id, day_index)
)
SELECT
  (SELECT COUNT(*) FROM epi_project.ms_v2_days) AS n_ms_v2_days,
  (SELECT COUNT(*) FROM epi_project.ms_v2_sens_flags) AS n_sens_flags,
  COUNTIF(adm_unconfirmed_workup IS NULL
          OR last_day_before_unconfirmed_workup IS NULL
          OR y_any_workup IS NULL) AS n_null_err,
  COUNTIF(last_day_before_unconfirmed_workup != (adm_unconfirmed_workup AND day_index = max_day_index)) AS n_24h_vs_max_diff,
  COUNTIF(day_index = 1 AND (last_day_before_unconfirmed_workup OR y_any_workup != 0)) AS n_day1_err,
  COUNTIF(y = 1 AND last_day_before_unconfirmed_workup) AS n_overlap_err,
  COUNTIF(scored AND in_stage0) AS s0_all_rows,
  COUNTIF(scored AND in_stage0 AND adm_unconfirmed_workup) AS s0_all_adm_unconf,
  COUNTIF(scored AND in_stage0 AND last_day_before_unconfirmed_workup) AS s0_all_last_unconf,
  COUNTIF(scored AND in_stage0 AND y = 1) AS s0_all_y,
  COUNTIF(scored AND in_stage0 AND y_any_workup = 1) AS s0_all_y_any,
  COUNTIF(scored AND in_stage0 AND NOT cx_72h) AS s0_prim_rows,
  COUNTIF(scored AND in_stage0 AND NOT cx_72h AND adm_unconfirmed_workup) AS s0_prim_adm_unconf,
  COUNTIF(scored AND in_stage0 AND NOT cx_72h AND last_day_before_unconfirmed_workup) AS s0_prim_last_unconf,
  COUNTIF(scored AND in_stage0 AND NOT cx_72h AND y = 1) AS s0_prim_y,
  COUNTIF(scored AND in_stage0 AND NOT cx_72h AND y_any_workup = 1) AS s0_prim_y_any,
  COUNTIF(scored) AS s1_all_rows,
  COUNTIF(scored AND adm_unconfirmed_workup) AS s1_all_adm_unconf,
  COUNTIF(scored AND last_day_before_unconfirmed_workup) AS s1_all_last_unconf,
  COUNTIF(scored AND NOT cx_72h AND adm_unconfirmed_workup) AS s1_prim_adm_unconf,
  COUNTIF(scored AND NOT cx_72h AND last_day_before_unconfirmed_workup) AS s1_prim_last_unconf
FROM joined;

SELECT CASE
         WHEN d.day_index = 1 THEN '1'
         WHEN d.day_index <= 3 THEN '2-3'
         WHEN d.day_index <= 7 THEN '4-7'
         WHEN d.day_index <= 14 THEN '8-14'
         ELSE '15+'
       END AS day_group,
       COUNT(*) AS all_days,
       COUNTIF(f.last_day_before_unconfirmed_workup) AS all_last_unconf,
       COUNTIF(d.scored AND d.in_stage0) AS s0_all,
       COUNTIF(d.scored AND d.in_stage0 AND f.adm_unconfirmed_workup) AS s0_adm_unconf,
       COUNTIF(d.scored AND d.in_stage0 AND f.last_day_before_unconfirmed_workup) AS s0_last_unconf,
       COUNTIF(d.scored AND d.in_stage0 AND NOT d.cx_72h) AS s0_prim,
       COUNTIF(d.scored AND d.in_stage0 AND NOT d.cx_72h AND f.adm_unconfirmed_workup) AS s0_prim_adm_unconf,
       COUNTIF(d.scored AND d.in_stage0 AND NOT d.cx_72h AND f.last_day_before_unconfirmed_workup) AS s0_prim_last_unconf,
       COUNTIF(d.scored AND d.in_stage0 AND NOT d.cx_72h AND d.y = 1) AS s0_prim_y,
       COUNTIF(d.scored AND d.in_stage0 AND NOT d.cx_72h AND f.y_any_workup = 1) AS s0_prim_y_any
FROM epi_project.ms_v2_days d
JOIN epi_project.ms_v2_sens_flags f USING (hadm_id, day_index)
GROUP BY day_group
ORDER BY CASE day_group WHEN '1' THEN 1 WHEN '2-3' THEN 2 WHEN '4-7' THEN 3 WHEN '8-14' THEN 4 ELSE 5 END;
