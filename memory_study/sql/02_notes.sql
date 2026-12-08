-- Timed clinical notes for the sampled admissions (MIMIC-III). Creates epi_project.ms_notes.
-- Ends with an AGGREGATE-ONLY check. Note text stays in BigQuery and the GPU runtime.
--
-- Timing rules :
--   * avail_time = storetime; else charttime; else the midnight after chartdate.
--   * Radiology has no storetime in MIMIC-III, so its charttime (exam time) is delayed 6 h.
--   * iserror = 1 dropped. Current-admission discharge summaries dropped (they describe the outcome).
--   * Only notes available before at_risk_end are kept: nothing after onset or discharge can be shown.
--   * block_date = the calendar date whose end makes the note visible: a note is visible at
--     the midnight cutoff C exactly when block_date < C. hosp_day = block_date - admission date + 1,
--     so the cutoff with day_index n sees blocks with hosp_day <= n.
--   * source = 'prior': notes from earlier admissions of the same patient (all categories,
--     discharge summaries included), kept for the stage 2 cross-admission condition.

DECLARE radiology_delay_hours INT64 DEFAULT 6;

CREATE OR REPLACE TABLE epi_project.ms_notes AS
WITH n AS (
  SELECT n.row_id AS note_id, n.subject_id, n.hadm_id AS note_hadm_id,
         TRIM(n.category) AS category, TRIM(n.description) AS description,
         n.charttime, n.chartdate, n.storetime, n.text,
         COALESCE(n.storetime, n.charttime,
                  DATETIME_ADD(DATETIME(CAST(n.chartdate AS DATE)), INTERVAL 1 DAY)) AS avail0
  FROM `physionet-data.mimiciii_notes.noteevents` n
  WHERE IFNULL(CAST(n.iserror AS STRING), '') != '1'
    AND n.subject_id IN (SELECT subject_id FROM epi_project.ms_sample_adm)
),
n2 AS (
  SELECT n.*,
         IF(n.category = 'Radiology' AND n.storetime IS NULL,
            DATETIME_ADD(n.avail0, INTERVAL radiology_delay_hours HOUR), n.avail0) AS avail_time,
         COALESCE(n.charttime, DATETIME(CAST(n.chartdate AS DATE))) AS chart_time
  FROM n
)
SELECT s.hadm_id, 'current' AS source, n2.note_id, n2.category, n2.description,
       n2.chart_time, n2.avail_time,
       DATE(DATETIME_SUB(n2.avail_time, INTERVAL 1 MICROSECOND)) AS block_date,
       GREATEST(1, DATE_DIFF(DATE(DATETIME_SUB(n2.avail_time, INTERVAL 1 MICROSECOND)),
                             DATE(s.admittime), DAY) + 1) AS hosp_day,
       CAST(NULL AS INT64) AS days_before_admit,
       n2.text
FROM n2
JOIN epi_project.ms_sample_adm s ON n2.note_hadm_id = s.hadm_id
WHERE n2.category != 'Discharge summary'
  AND n2.avail_time < s.at_risk_end
UNION ALL
SELECT s.hadm_id, 'prior' AS source, n2.note_id, n2.category, n2.description,
       n2.chart_time, n2.avail_time,
       DATE(DATETIME_SUB(n2.avail_time, INTERVAL 1 MICROSECOND)) AS block_date,
       CAST(NULL AS INT64) AS hosp_day,
       DATE_DIFF(DATE(s.admittime), DATE(n2.avail_time), DAY) AS days_before_admit,
       n2.text
FROM n2
JOIN epi_project.ms_sample_adm s
  ON n2.subject_id = s.subject_id
 AND n2.avail_time < s.admittime
 AND (n2.note_hadm_id IS NULL OR n2.note_hadm_id != s.hadm_id);

-- AGGREGATE-ONLY check.
SELECT source, category,
       COUNT(*) AS n_notes, COUNT(DISTINCT hadm_id) AS n_adm,
       CAST(APPROX_QUANTILES(LENGTH(text) / 4, 2)[OFFSET(1)] AS INT64) AS median_tok_per_note,
       CAST(SUM(LENGTH(text)) / 4 / 1e6 AS INT64) AS total_mtok
FROM epi_project.ms_notes
GROUP BY source, category
HAVING COUNT(DISTINCT hadm_id) >= 20
ORDER BY source, n_notes DESC;
