-- Saves the hospital-onset infection (HOI) labels as BigQuery tables (MIMIC-IV v3.1).
-- Cohort and label logic are copied verbatim from hai_confirmed_summary.sql, so these
-- tables reproduce results/hai_confirmed_summary.csv. Keep the two files in sync.
--
-- Before running: create a dataset named epi_project (the GitHub repo epi-project; BigQuery
-- names cannot contain hyphens) in YOUR project, location US
-- (physionet-data is in US; a dataset in another location will fail the query).
-- Run the whole file in the BigQuery console as one script. It writes two tables:
--   epi_project.hoi_admissions_mimic4  one row per cohort admission (both labels + subgroups)
--   epi_project.hoi_days_mimic4        one row per admission x midnight cutoff (primary label)
-- The tables hold patient-level rows: they stay in BigQuery. Only the last statement's
-- single aggregate row should be copied out.
--
-- Expected check row (from results/hai_confirmed_summary.csv / hai_labels_summary.csv):
--   n_adm 142689, n_confirmed 6517, n_suspected 16410, n_days 1022478, n_pos_days 6517,
--   n_adm_multi_pos 0

-- (1) Admission-level labels
CREATE OR REPLACE TABLE epi_project.hoi_admissions_mimic4 AS
WITH adm AS (
  SELECT a.subject_id, a.hadm_id, a.admittime, a.dischtime,
         p.anchor_age + (EXTRACT(YEAR FROM a.admittime) - p.anchor_year) AS age,
         DATETIME_DIFF(a.dischtime, a.admittime, MINUTE) / 1440.0 AS los_days
  FROM `physionet-data.mimiciv_3_1_hosp.admissions` a
  JOIN `physionet-data.mimiciv_3_1_hosp.patients` p USING (subject_id)
),

abx AS (
  SELECT DISTINCT hadm_id, starttime AS abx_time
  FROM `physionet-data.mimiciv_3_1_hosp.prescriptions`
  WHERE hadm_id IS NOT NULL AND starttime IS NOT NULL
    AND REGEXP_CONTAINS(LOWER(drug),
      r'amikacin|amoxicill|ampicill|augmentin|azithromycin|aztreonam|bactrim|cefazolin|cefoxitin|ceftazidime|cefepime|cefotetan|cefotaxime|ceftaroline|cefpodoxime|ceftriaxone|cefuroxime|cephalexin|cefdinir|cefadroxil|ciprofloxacin|cipro|clarithromycin|clindamycin|daptomycin|dicloxacillin|doxycycline|ertapenem|erythromycin|gentamicin|imipenem|levofloxacin|linezolid|meropenem|metronidazole|minocycline|moxifloxacin|nafcillin|nitrofurantoin|oxacillin|penicillin|piperacillin|zosyn|rifampin|sulfamethoxazole|trimethoprim|tigecycline|tobramycin|unasyn|vancomycin')
    AND NOT REGEXP_CONTAINS(LOWER(drug), r'cream|ointment|oint|gel|drops|ophth|otic|lotion|desensitization|topical')
    AND (route IS NULL OR UPPER(route) NOT IN ('OU','OS','OD','AU','AS','AD','TP','EAR','EYE'))
),

cx AS (
  SELECT DISTINCT a.hadm_id,
         COALESCE(m.charttime, CAST(m.chartdate AS DATETIME)) AS cx_time
  FROM `physionet-data.mimiciv_3_1_hosp.microbiologyevents` m
  JOIN adm a
    ON m.subject_id = a.subject_id
   AND COALESCE(m.charttime, CAST(m.chartdate AS DATETIME))
       BETWEEN DATETIME_SUB(a.admittime, INTERVAL 1 DAY) AND a.dischtime
),

soi AS (  -- first suspected-infection time per admission
  SELECT abx.hadm_id, MIN(LEAST(abx.abx_time, cx.cx_time)) AS soi_time
  FROM abx JOIN cx USING (hadm_id)
  WHERE cx.cx_time BETWEEN DATETIME_SUB(abx.abx_time, INTERVAL 72 HOUR)
                       AND DATETIME_ADD(abx.abx_time, INTERVAL 24 HOUR)
  GROUP BY abx.hadm_id
),

conf AS (  -- first episode confirmed: a non-screening culture within +/-24 h of onset grew an organism
  SELECT s.hadm_id, 1 AS confirmed
  FROM soi s
  JOIN adm a USING (hadm_id)
  JOIN `physionet-data.mimiciv_3_1_hosp.microbiologyevents` m
    ON m.subject_id = a.subject_id
   AND COALESCE(m.charttime, CAST(m.chartdate AS DATETIME))
       BETWEEN DATETIME_SUB(s.soi_time, INTERVAL 24 HOUR) AND DATETIME_ADD(s.soi_time, INTERVAL 24 HOUR)
  WHERE m.org_name IS NOT NULL AND UPPER(m.org_name) NOT LIKE '%CANCELLED%'
    AND NOT REGEXP_CONTAINS(UPPER(IFNULL(m.spec_type_desc, '')), r'SCREEN|SURVEILLANCE|RECTAL SWAB')
  GROUP BY s.hadm_id
),

base AS (
  SELECT a.*, s.soi_time, IFNULL(c.confirmed, 0) AS confirmed,
         DATETIME_DIFF(s.soi_time, a.admittime, MINUTE) / 60.0 AS soi_hours
  FROM adm a
  LEFT JOIN soi s USING (hadm_id)
  LEFT JOIN conf c USING (hadm_id)
),

cohort AS (  -- unconfirmed suspected episodes stay in the cohort as negatives, at risk until discharge
  SELECT b.*,
         IF(b.confirmed = 1 AND b.soi_time < b.dischtime, 1, 0) AS ho_inf,
         IF(b.confirmed = 1 AND b.soi_time < b.dischtime, b.soi_time, b.dischtime) AS end_time
  FROM base b
  WHERE b.age >= 18 AND b.los_days >= 3
    AND NOT (b.soi_time IS NOT NULL AND b.soi_hours < 48)
),

dx AS (
  SELECT hadm_id,
    MAX(IF((icd_version = 9  AND STARTS_WITH(icd_code, '250'))
        OR (icd_version = 10 AND REGEXP_CONTAINS(icd_code, r'^E(0[89]|1[0-3])')), 1, 0)) AS diabetes,
    MAX(IF((icd_version = 9  AND STARTS_WITH(icd_code, '585'))
        OR (icd_version = 10 AND STARTS_WITH(icd_code, 'N18')), 1, 0)) AS ckd,
    MAX(IF((icd_version = 9  AND REGEXP_CONTAINS(icd_code, r'^(491|492|496)'))
        OR (icd_version = 10 AND REGEXP_CONTAINS(icd_code, r'^J4[34]')), 1, 0)) AS copd
  FROM `physionet-data.mimiciv_3_1_hosp.diagnoses_icd`
  GROUP BY hadm_id
),

icu AS (
  SELECT DISTINCT hadm_id, 1 AS icu
  FROM `physionet-data.mimiciv_3_1_icu.icustays`
),

labels AS (
  SELECT c.subject_id, c.hadm_id, c.admittime, c.dischtime,
         c.age, c.los_days,
         -- PRIMARY label: culture-confirmed hospital-onset infection
         c.ho_inf AS y_confirmed,
         IF(c.ho_inf = 1, c.soi_time, NULL) AS onset_time,
         IF(c.ho_inf = 1, ROUND(c.soi_hours / 24, 2), NULL) AS onset_day,
         c.end_time AS at_risk_end,          -- onset for positives, discharge otherwise
         -- BROAD label (sensitivity analysis): any suspected infection >= 48 h, confirmed or not
         IF(c.soi_time IS NOT NULL AND c.soi_time < c.dischtime, 1, 0) AS y_suspected,
         c.soi_time AS suspected_time,
         IFNULL(icu.icu, 0) AS icu,
         IFNULL(dx.diabetes, 0) AS diabetes, IFNULL(dx.ckd, 0) AS ckd, IFNULL(dx.copd, 0) AS copd
  FROM cohort c
  LEFT JOIN dx USING (hadm_id)
  LEFT JOIN icu USING (hadm_id)
)
SELECT * FROM labels;


-- (2) One row per admission x midnight cutoff while at risk (primary label).
--     y = 1 if confirmed onset falls in the 24 h after the cutoff, so each positive
--     admission has exactly one y = 1 row (its last day). Features for a row must use
--     only data timestamped before cutoff_time.
CREATE OR REPLACE TABLE epi_project.hoi_days_mimic4 AS
SELECT l.subject_id, l.hadm_id,
       DATETIME(d) AS cutoff_time,
       DATE_DIFF(d, DATE(l.admittime), DAY) AS day_index,   -- 1 = first midnight after admission
       IF(l.y_confirmed = 1
          AND l.onset_time <= DATETIME_ADD(DATETIME(d), INTERVAL 24 HOUR), 1, 0) AS y
FROM epi_project.hoi_admissions_mimic4 l,
     UNNEST(GENERATE_DATE_ARRAY(DATE_ADD(DATE(l.admittime), INTERVAL 1 DAY),
                                DATE(l.at_risk_end))) AS d
WHERE DATETIME(d) < l.at_risk_end;


-- (3) Sanity check, AGGREGATE ONLY. Paste this one row back; compare with "expected".
SELECT
  (SELECT COUNT(*)          FROM epi_project.hoi_admissions_mimic4) AS n_adm,
  (SELECT SUM(y_confirmed)  FROM epi_project.hoi_admissions_mimic4) AS n_confirmed,
  (SELECT SUM(y_suspected)  FROM epi_project.hoi_admissions_mimic4) AS n_suspected,
  (SELECT COUNT(*)          FROM epi_project.hoi_days_mimic4)       AS n_days,
  (SELECT SUM(y)            FROM epi_project.hoi_days_mimic4)       AS n_pos_days,
  (SELECT COUNT(*) FROM (SELECT hadm_id FROM epi_project.hoi_days_mimic4
                         GROUP BY hadm_id HAVING SUM(y) > 1)) AS n_adm_multi_pos;  -- expect 0
