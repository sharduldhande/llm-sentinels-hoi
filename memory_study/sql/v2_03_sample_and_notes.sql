-- Stage 0 / Lean Stage 1 v2 sample, events, and notes for MIMIC-III on B_v2_workup_naive.
-- Creates four NEW tables in epi_project without modifying any v1 tables or v1 SQL files:
--   epi_project.ms_v2_sample_adm   one row per sampled admission (600 pos + 600 neg; S0 nested 400+400)
--   epi_project.ms_v2_days         one row per at-risk midnight (day 1..max_b_day), scored flag & exact IPW
--   epi_project.ms_v2_events       per-day structured events strictly censored at b_at_risk_end (no note_meta)
--   epi_project.ms_v2_notes        current-admission notes strictly censored at b_at_risk_end (no discharge summaries)
--
-- Exact column names & types match SCHEMA.md so memstudy/runner.py, features.py and evaluate.py
-- read gs://YOUR-BUCKET/data/v2/{ms_sample_adm,ms_days,ms_events,ms_notes}/ unchanged.
-- Ends with AGGREGATE-ONLY verification queries. Patient-level rows stay in BigQuery.

DECLARE salt STRING DEFAULT 'epi-memory-v2';
DECLARE neg_days_per_pos_day FLOAT64 DEFAULT 5.0;
DECLARE radiology_delay_hours INT64 DEFAULT 6;

-- ---------------------------------------------------------------------------
-- 1. Sampled admissions (B_v2_workup_naive, stratified by y_adm x stratum_group)
-- ---------------------------------------------------------------------------
CREATE OR REPLACE TABLE epi_project.ms_v2_sample_adm AS
WITH adm_raw AS (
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
  JOIN adm_raw a
    ON m.subject_id = a.subject_id
   AND COALESCE(CAST(m.charttime AS DATETIME), CAST(m.chartdate AS DATETIME))
       BETWEEN DATETIME_SUB(a.admittime, INTERVAL 1 DAY) AND a.dischtime
),
first_soi AS (
  SELECT abx.hadm_id,
         MIN(CASE
               WHEN DATE(abx.abx_time) = DATE(cx.cx_time) AND cx.has_cx_time THEN cx.cx_time
               WHEN DATE(cx.cx_time) < DATE(abx.abx_time) AND cx.has_cx_time THEN cx.cx_time
               ELSE DATETIME_ADD(LEAST(abx.abx_time, cx.cx_time), INTERVAL 1 SECOND)
             END) AS first_soi_time
  FROM abx JOIN cx USING (hadm_id)
  WHERE cx.cx_time BETWEEN DATETIME_SUB(abx.abx_time, INTERVAL 72 HOUR)
                       AND DATETIME_ADD(abx.abx_time, INTERVAL 24 HOUR)
  GROUP BY abx.hadm_id
),
b_adm_days AS (
  SELECT hadm_id,
         MAX(y_v2) AS y_b,
         MAX(day_index) AS max_b_day
  FROM epi_project.ms_v2_ablation_days
  WHERE in_v2_workup_naive
  GROUP BY hadm_id
),
pop AS (
  SELECT f.subject_id, f.hadm_id, f.admittime, f.dischtime,
         LEAST(COALESCE(fs.first_soi_time, f.dischtime), f.dischtime) AS b_at_risk_end,
         IF(b.y_b = 1, f.onset_time, CAST(NULL AS DATETIME)) AS b_onset_time,
         b.y_b AS y_adm,
         b.max_b_day,
         CASE
           WHEN b.max_b_day <= 3 THEN '2-3'
           WHEN b.max_b_day <= 7 THEN '4-7'
           WHEN b.max_b_day <= 14 THEN '8-14'
           ELSE '15+'
         END AS stratum_group,
         f.icu, f.diabetes, f.ckd, f.copd, f.los_days, f.age, f.gender, f.admission_type,
         FARM_FINGERPRINT(CONCAT(salt, ':adm:', CAST(f.hadm_id AS STRING))) AS hkey
  FROM epi_project.ms_v2_full_adm f
  JOIN b_adm_days b USING (hadm_id)
  LEFT JOIN first_soi fs USING (hadm_id)
),
targets AS (
  SELECT 1 AS y_adm, '2-3'  AS stratum_group, 120 AS target_s1,  80 AS target_s0 UNION ALL
  SELECT 1,          '4-7',                  180,               113              UNION ALL
  SELECT 1,          '8-14',                 223,               130              UNION ALL
  SELECT 1,          '15+',                   77,                77              UNION ALL
  SELECT 0,          '2-3',                  150,               100              UNION ALL
  SELECT 0,          '4-7',                  150,               100              UNION ALL
  SELECT 0,          '8-14',                 150,               100              UNION ALL
  SELECT 0,          '15+',                  150,               100
),
ranked AS (
  SELECT p.*,
         t.target_s1,
         t.target_s0,
         ROW_NUMBER() OVER (PARTITION BY p.y_adm, p.stratum_group ORDER BY p.hkey) AS rk,
         COUNT(*) OVER (PARTITION BY p.y_adm, p.stratum_group) AS n_stratum
  FROM pop p
  JOIN targets t USING (y_adm, stratum_group)
)
SELECT subject_id,
       hadm_id,
       admittime,
       dischtime,
       b_at_risk_end AS at_risk_end,
       b_onset_time AS onset_time,
       y_adm,
       icu,
       diabetes,
       ckd,
       copd,
       los_days,
       age,
       gender,
       admission_type,
       n_stratum AS n_class,
       LEAST(1.0, target_s1 / n_stratum) AS p_adm_s1,
       LEAST(1.0, target_s0 / n_stratum) AS p_adm_s0,
       rk <= target_s0 AS in_stage0
FROM ranked
WHERE rk <= target_s1;


-- ---------------------------------------------------------------------------
-- 2. Patient-days for sampled admissions (exact Horvitz-Thompson IPW, single p_day per stratum,
--    plus causal cx_72h flag: any microbiologyevents row visible in (cutoff - 72h, cutoff])
-- ---------------------------------------------------------------------------
CREATE OR REPLACE TABLE epi_project.ms_v2_days AS
WITH day2plus AS (
  SELECT d.hadm_id,
         s.subject_id,
         h.cutoff_time,
         d.day_index,
         d.y_v2 AS y,
         s.in_stage0,
         s.p_adm_s1,
         s.p_adm_s0,
         CASE
           WHEN d.day_index <= 3 THEN '2-3'
           WHEN d.day_index <= 7 THEN '4-7'
           WHEN d.day_index <= 14 THEN '8-14'
           ELSE '15+'
         END AS day_group
  FROM epi_project.ms_v2_ablation_days d
  JOIN epi_project.ms_v2_sample_adm s USING (hadm_id)
  JOIN epi_project.hoi_days_mimic3_v2 h
    ON h.hadm_id = d.hadm_id AND h.day_index = d.day_index
  WHERE d.in_v2_workup_naive
),
day1 AS (
  SELECT s.hadm_id,
         s.subject_id,
         DATETIME_ADD(DATETIME(DATE(s.admittime)), INTERVAL 1 DAY) AS cutoff_time,
         1 AS day_index,
         0 AS y,
         s.in_stage0,
         s.p_adm_s1,
         s.p_adm_s0,
         '1' AS day_group
  FROM epi_project.ms_v2_sample_adm s
),
all_days AS (
  SELECT * FROM day1
  UNION ALL
  SELECT * FROM day2plus
),
-- All microbiologyevents for sampled subjects (all specimen types incl. screening, matching
-- label pairing), visible at charttime else chartdate + 1 day, >= admittime - 1 day.
cx_vis AS (
  SELECT DISTINCT s.hadm_id,
         IF(m.charttime IS NOT NULL,
            CAST(m.charttime AS DATETIME),
            DATETIME_ADD(CAST(m.chartdate AS DATETIME), INTERVAL 1 DAY)) AS vis_time
  FROM epi_project.ms_v2_sample_adm s
  JOIN `physionet-data.mimiciii_clinical.microbiologyevents` m
    ON m.subject_id = s.subject_id
   AND IF(m.charttime IS NOT NULL,
          CAST(m.charttime AS DATETIME),
          DATETIME_ADD(CAST(m.chartdate AS DATETIME), INTERVAL 1 DAY))
       >= DATETIME_SUB(s.admittime, INTERVAL 1 DAY)
),
stratum_p AS (
  -- Single stratified non-event sampling probability per day_group shared by Stage 0 and Stage 1,
  -- so scored is one column and Stage 0 (scored AND in_stage0) is an exact nested subset of Stage 1.
  SELECT day_group,
         LEAST(1.0, neg_days_per_pos_day * SUM(y) / GREATEST(COUNTIF(y = 0), 1)) AS p_day_g
  FROM day2plus
  GROUP BY day_group
),
drawn AS (
  SELECT a.*,
         COALESCE(sp.p_day_g, 0.0) AS p_day_g,
         MOD(ABS(FARM_FINGERPRINT(CONCAT(salt, ':day:', CAST(a.hadm_id AS STRING), ':',
                                         CAST(a.day_index AS STRING)))), 1000000) / 1e6 AS u,
         EXISTS (
           SELECT 1 FROM cx_vis c
           WHERE c.hadm_id = a.hadm_id
             AND c.vis_time > DATETIME_SUB(a.cutoff_time, INTERVAL 72 HOUR)
             AND c.vis_time <= a.cutoff_time
         ) AS cx_72h
  FROM all_days a
  LEFT JOIN stratum_p sp USING (day_group)
)
SELECT hadm_id,
       subject_id,
       cutoff_time,
       day_index,
       y,
       in_stage0,
       (y = 1) OR (day_index >= 2 AND u < p_day_g) AS scored,
       IF(y = 1, 1.0, p_day_g) AS p_day,
       IF((y = 1) OR (day_index >= 2 AND u < p_day_g),
          1.0 / (p_adm_s1 * IF(y = 1, 1.0, p_day_g)), NULL) AS w_s1,
       IF(in_stage0 AND ((y = 1) OR (day_index >= 2 AND u < p_day_g)),
          1.0 / (p_adm_s0 * IF(y = 1, 1.0, p_day_g)), NULL) AS w_s0,
       cx_72h
FROM drawn;


-- ---------------------------------------------------------------------------
-- 3. Structured events for sampled admissions (re-censored strictly at B max_day & b_at_risk_end)
-- ---------------------------------------------------------------------------
CREATE OR REPLACE TABLE epi_project.ms_v2_events AS
WITH lim AS (
  SELECT d.hadm_id,
         MAX(d.day_index) AS max_b_day,
         MAX(d.cutoff_time) AS max_b_cutoff
  FROM epi_project.ms_v2_days d
  GROUP BY d.hadm_id
)
SELECT e.hadm_id,
       e.block_date,
       e.hosp_day,
       e.kind,
       e.name,
       e.n,
       e.v_min,
       e.v_max,
       e.v_first,
       e.v_last,
       e.abn_any,
       e.txt
FROM epi_project.ms_v2_full_events e
JOIN lim l USING (hadm_id)
WHERE e.kind != 'note_meta'
  AND e.hosp_day <= l.max_b_day
  AND DATETIME_ADD(DATETIME(e.block_date), INTERVAL 1 DAY) <= l.max_b_cutoff;


-- ---------------------------------------------------------------------------
-- 4. Current-admission clinical notes (strictly censored at b_at_risk_end and max_b_day)
-- ---------------------------------------------------------------------------
CREATE OR REPLACE TABLE epi_project.ms_v2_notes AS
WITH lim AS (
  SELECT s.hadm_id,
         s.admittime,
         s.at_risk_end,
         MAX(d.day_index) AS max_b_day,
         MAX(d.cutoff_time) AS max_b_cutoff
  FROM epi_project.ms_v2_sample_adm s
  JOIN epi_project.ms_v2_days d USING (hadm_id)
  GROUP BY s.hadm_id, s.admittime, s.at_risk_end
),
n AS (
  SELECT n.row_id AS note_id,
         n.hadm_id,
         TRIM(n.category) AS category,
         TRIM(n.description) AS description,
         n.charttime,
         n.chartdate,
         n.storetime,
         n.text,
         COALESCE(n.storetime, n.charttime,
                  DATETIME_ADD(DATETIME(CAST(n.chartdate AS DATE)), INTERVAL 1 DAY)) AS avail0
  FROM `physionet-data.mimiciii_notes.noteevents` n
  WHERE IFNULL(CAST(n.iserror AS STRING), '') != '1'
    AND TRIM(n.category) != 'Discharge summary'
    AND n.hadm_id IN (SELECT hadm_id FROM epi_project.ms_v2_sample_adm)
),
n2 AS (
  SELECT n.hadm_id,
         n.note_id,
         n.category,
         n.description,
         COALESCE(n.charttime, DATETIME(CAST(n.chartdate AS DATE))) AS chart_time,
         IF(n.category = 'Radiology' AND n.storetime IS NULL,
            DATETIME_ADD(n.avail0, INTERVAL radiology_delay_hours HOUR), n.avail0) AS avail_time,
         n.text
  FROM n
),
timed AS (
  SELECT l.hadm_id,
         'current' AS source,
         n2.note_id,
         n2.category,
         n2.description,
         n2.chart_time,
         n2.avail_time,
         DATE(DATETIME_SUB(n2.avail_time, INTERVAL 1 MICROSECOND)) AS block_date,
         GREATEST(1, DATE_DIFF(DATE(DATETIME_SUB(n2.avail_time, INTERVAL 1 MICROSECOND)),
                               DATE(l.admittime), DAY) + 1) AS hosp_day,
         CAST(NULL AS INT64) AS days_before_admit,
         n2.text,
         l.at_risk_end,
         l.max_b_day,
         l.max_b_cutoff
  FROM n2
  JOIN lim l USING (hadm_id)
)
SELECT hadm_id, source, note_id, category, description, chart_time, avail_time,
       block_date, hosp_day, days_before_admit, text
FROM timed
WHERE avail_time < at_risk_end
  AND avail_time <= max_b_cutoff
  AND hosp_day <= max_b_day;


-- ---------------------------------------------------------------------------
-- 5. AGGREGATE-ONLY CHECKS: Exact Horvitz-Thompson weights vs label-B population (both stages)
-- ---------------------------------------------------------------------------
WITH pop AS (
  SELECT CASE
           WHEN day_index <= 3 THEN '2-3'
           WHEN day_index <= 7 THEN '4-7'
           WHEN day_index <= 14 THEN '8-14'
           ELSE '15+'
         END AS day_group,
         COUNT(*) AS pop_days,
         SUM(y_v2) AS pop_pos
  FROM epi_project.ms_v2_ablation_days
  WHERE in_v2_workup_naive
  GROUP BY day_group
),
s1 AS (
  SELECT CASE
           WHEN day_index <= 3 THEN '2-3'
           WHEN day_index <= 7 THEN '4-7'
           WHEN day_index <= 14 THEN '8-14'
           ELSE '15+'
         END AS day_group,
         COUNTIF(scored) AS s1_rows,
         COUNTIF(scored AND y = 1) AS s1_pos,
         ROUND(MAX(IF(y = 0, p_day, NULL)), 4) AS p_day_neg,
         ROUND(SUM(w_s1), 1) AS s1_w_days,
         ROUND(SUM(IF(y = 1, w_s1, 0.0)), 1) AS s1_w_pos
  FROM epi_project.ms_v2_days
  WHERE day_index >= 2
  GROUP BY day_group
),
s0 AS (
  SELECT CASE
           WHEN day_index <= 3 THEN '2-3'
           WHEN day_index <= 7 THEN '4-7'
           WHEN day_index <= 14 THEN '8-14'
           ELSE '15+'
         END AS day_group,
         COUNTIF(scored AND in_stage0) AS s0_rows,
         COUNTIF(scored AND in_stage0 AND y = 1) AS s0_pos,
         ROUND(SUM(w_s0), 1) AS s0_w_days,
         ROUND(SUM(IF(y = 1, w_s0, 0.0)), 1) AS s0_w_pos
  FROM epi_project.ms_v2_days
  WHERE day_index >= 2
  GROUP BY day_group
),
by_group AS (
  SELECT p.day_group, p.pop_days, p.pop_pos, s1.p_day_neg,
         s0.s0_rows, s0.s0_pos, s0.s0_w_days, s0.s0_w_pos,
         s1.s1_rows, s1.s1_pos, s1.s1_w_days, s1.s1_w_pos
  FROM pop p
  JOIN s1 USING (day_group)
  JOIN s0 USING (day_group)
)
SELECT * FROM by_group
UNION ALL
SELECT 'ALL' AS day_group,
       SUM(pop_days), SUM(pop_pos), CAST(NULL AS FLOAT64),
       SUM(s0_rows), SUM(s0_pos), ROUND(SUM(s0_w_days), 1), ROUND(SUM(s0_w_pos), 1),
       SUM(s1_rows), SUM(s1_pos), ROUND(SUM(s1_w_days), 1), ROUND(SUM(s1_w_pos), 1)
FROM by_group
ORDER BY CASE day_group WHEN '2-3' THEN 1 WHEN '4-7' THEN 2 WHEN '8-14' THEN 3 WHEN '15+' THEN 4 ELSE 5 END;

-- AGGREGATE-ONLY table row counts & leakage assertions
SELECT
  (SELECT COUNT(*) FROM epi_project.ms_v2_sample_adm) AS n_sample_adm,
  (SELECT COUNTIF(in_stage0) FROM epi_project.ms_v2_sample_adm) AS n_s0_adm,
  (SELECT COUNTIF(y_adm = 1) FROM epi_project.ms_v2_sample_adm) AS n_s1_pos_adm,
  (SELECT COUNTIF(y_adm = 1 AND in_stage0) FROM epi_project.ms_v2_sample_adm) AS n_s0_pos_adm,
  (SELECT COUNT(*) FROM epi_project.ms_v2_days) AS n_days_rows,
  (SELECT COUNTIF(scored AND in_stage0 AND NOT cx_72h) FROM epi_project.ms_v2_days) AS n_s0_primary_rows,
  (SELECT COUNTIF(scored AND in_stage0 AND NOT cx_72h AND y = 1) FROM epi_project.ms_v2_days) AS n_s0_primary_pos,
  (SELECT COUNTIF(scored AND NOT cx_72h) FROM epi_project.ms_v2_days) AS n_s1_primary_rows,
  (SELECT COUNTIF(scored AND NOT cx_72h AND y = 1) FROM epi_project.ms_v2_days) AS n_s1_primary_pos,
  (SELECT COUNTIF(cx_72h IS NULL) FROM epi_project.ms_v2_days) AS n_cx72h_null_err,
  (SELECT COUNTIF(scored AND day_index < 2) FROM epi_project.ms_v2_days) AS n_day1_scored_err,
  (SELECT COUNT(*) FROM epi_project.ms_v2_events) AS n_events_rows,
  (SELECT COUNTIF(kind = 'abx_active') FROM epi_project.ms_v2_events) AS n_abx_active_rows,
  (SELECT COUNTIF(kind = 'note_meta') FROM epi_project.ms_v2_events) AS n_note_meta_err,
  (SELECT COUNT(*) FROM epi_project.ms_v2_notes) AS n_notes_rows,
  (SELECT COUNTIF(category = 'Discharge summary' OR source != 'current') FROM epi_project.ms_v2_notes) AS n_notes_filter_err,
  (SELECT COUNT(*) FROM epi_project.ms_v2_notes n
   JOIN epi_project.ms_v2_sample_adm s USING (hadm_id)
   WHERE n.avail_time >= s.at_risk_end) AS n_notes_leak_err;
