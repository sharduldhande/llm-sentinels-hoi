-- Creates NEW table epi_project.ms_v2_ablation_cx72h without modifying any existing tables.
-- Adds the exact causal cx_72h flag for all 128,209 full-cohort B_v2_workup_naive patient-days
-- so full-cohort XGBoost/LR baselines can be refit and evaluated on the primary rows (NOT cx_72h)
-- on free Colab CPU.
--
-- Definition (identical to ms_v2_days.cx_72h):
--   TRUE if any microbiologyevents row for the subject (all specimen types, screening included)
--   has visible time in (cutoff_time - 72h, cutoff_time], where visible time is charttime else
--   chartdate + 1 day, and visible time >= admittime - 1 day.
--
-- Ends with AGGREGATE-ONLY verification counts. Patient-level rows stay in BigQuery.

CREATE OR REPLACE TABLE epi_project.ms_v2_ablation_cx72h AS
WITH b_days AS (
  SELECT d.hadm_id, d.subject_id, d.day_index, d.y_v2,
         h.cutoff_time, a.admittime
  FROM epi_project.ms_v2_ablation_days d
  JOIN epi_project.hoi_days_mimic3_v2 h USING (hadm_id, day_index)
  JOIN epi_project.ms_v2_full_adm a USING (hadm_id)
  WHERE d.in_v2_workup_naive
),
cx_vis AS (
  SELECT DISTINCT b.hadm_id,
         IF(m.charttime IS NOT NULL,
            CAST(m.charttime AS DATETIME),
            DATETIME_ADD(CAST(m.chartdate AS DATETIME), INTERVAL 1 DAY)) AS vis_time
  FROM (SELECT DISTINCT hadm_id, subject_id, admittime FROM b_days) b
  JOIN `physionet-data.mimiciii_clinical.microbiologyevents` m
    ON m.subject_id = b.subject_id
   AND IF(m.charttime IS NOT NULL,
          CAST(m.charttime AS DATETIME),
          DATETIME_ADD(CAST(m.chartdate AS DATETIME), INTERVAL 1 DAY))
       >= DATETIME_SUB(b.admittime, INTERVAL 1 DAY)
)
SELECT b.hadm_id,
       b.day_index,
       EXISTS (
         SELECT 1 FROM cx_vis c
         WHERE c.hadm_id = b.hadm_id
           AND c.vis_time > DATETIME_SUB(b.cutoff_time, INTERVAL 72 HOUR)
           AND c.vis_time <= b.cutoff_time
       ) AS cx_72h
FROM b_days b;

-- AGGREGATE-ONLY check
SELECT CASE
         WHEN d.day_index <= 3 THEN '2-3'
         WHEN d.day_index <= 7 THEN '4-7'
         WHEN d.day_index <= 14 THEN '8-14'
         ELSE '15+'
       END AS day_group,
       COUNT(*) AS all_rows,
       SUM(d.y_v2) AS all_pos,
       COUNTIF(NOT f.cx_72h) AS prim_rows,
       SUM(IF(NOT f.cx_72h, d.y_v2, 0)) AS prim_pos,
       ROUND(100.0 * SAFE_DIVIDE(SUM(IF(NOT f.cx_72h, d.y_v2, 0)), COUNTIF(NOT f.cx_72h)), 2) AS prim_rate_pct
FROM epi_project.ms_v2_ablation_days d
JOIN epi_project.ms_v2_ablation_cx72h f USING (hadm_id, day_index)
WHERE d.in_v2_workup_naive
GROUP BY day_group
ORDER BY CASE day_group WHEN '2-3' THEN 1 WHEN '4-7' THEN 2 WHEN '8-14' THEN 3 ELSE 4 END;
