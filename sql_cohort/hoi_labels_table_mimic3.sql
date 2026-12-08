-- Saves the hospital-onset infection (HOI) labels as BigQuery tables (MIMIC-III v1.4).
-- Cohort and label logic are copied verbatim from hai_confirmed_summary_mimic3.sql, so
-- these tables reproduce results/hai_confirmed_summary_mimic3.csv. Keep them in sync.
-- MIMIC-III caveats (see that file): antibiotic starts are date-only, so onset times are
-- resolved to the day; patients over 89 have age ~300; diagnoses are ICD-9 only.
--
-- Before running: create a dataset named epi_project (the GitHub repo epi-project; BigQuery
-- names cannot contain hyphens) in YOUR project, location US.
-- Run the whole file in the BigQuery console as one script. It writes two tables:
--   epi_project.hoi_admissions_mimic3  one row per cohort admission (both labels + subgroups)
--   epi_project.hoi_days_mimic3        one row per admission x midnight cutoff (primary label)
-- Patient-level rows stay in BigQuery; copy out only the last statement's aggregate row.
--
-- Expected check row (from results/hai_confirmed_summary_mimic3.csv):
--   n_adm 19260, n_confirmed 1816, n_days 176315, n_pos_days 1816, n_adm_multi_pos 0
--   (n_suspected has no earlier MIMIC-III number to compare against)

-- (1) Admission-level labels
CREATE OR REPLACE TABLE epi_project.hoi_admissions_mimic3 AS
WITH adm AS (
  SELECT a.subject_id, a.hadm_id,
         CAST(a.admittime AS DATETIME) AS admittime,
         CAST(a.dischtime AS DATETIME) AS dischtime,
         DATETIME_DIFF(CAST(a.admittime AS DATETIME), CAST(p.dob AS DATETIME), DAY) / 365.25 AS age,
         DATETIME_DIFF(CAST(a.dischtime AS DATETIME), CAST(a.admittime AS DATETIME), MINUTE) / 1440.0 AS los_days
  FROM `physionet-data.mimiciii_clinical.admissions` a
  JOIN `physionet-data.mimiciii_clinical.patients` p USING (subject_id)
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

micro AS (
  SELECT m.subject_id,
         COALESCE(CAST(m.charttime AS DATETIME), CAST(m.chartdate AS DATETIME)) AS cx_time,
         m.org_name, m.spec_type_desc
  FROM `physionet-data.mimiciii_clinical.microbiologyevents` m
),

cx AS (
  SELECT DISTINCT a.hadm_id, m.cx_time
  FROM micro m
  JOIN adm a
    ON m.subject_id = a.subject_id
   AND m.cx_time BETWEEN DATETIME_SUB(a.admittime, INTERVAL 1 DAY) AND a.dischtime
),

soi AS (  -- first suspected-infection time per admission
  SELECT abx.hadm_id, MIN(LEAST(abx.abx_time, cx.cx_time)) AS soi_time
  FROM abx JOIN cx USING (hadm_id)
  WHERE cx.cx_time BETWEEN DATETIME_SUB(abx.abx_time, INTERVAL 72 HOUR)
                       AND DATETIME_ADD(abx.abx_time, INTERVAL 24 HOUR)
  GROUP BY abx.hadm_id
),

conf AS (  -- confirmed: a non-screening culture within +/-24 h of onset grew an organism
  SELECT s.hadm_id, 1 AS confirmed
  FROM soi s
  JOIN adm a USING (hadm_id)
  JOIN micro m
    ON m.subject_id = a.subject_id
   AND m.cx_time BETWEEN DATETIME_SUB(s.soi_time, INTERVAL 24 HOUR) AND DATETIME_ADD(s.soi_time, INTERVAL 24 HOUR)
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

cohort AS (  -- unconfirmed suspected episodes stay in the cohort as negatives
  SELECT b.*,
         IF(b.confirmed = 1 AND b.soi_time < b.dischtime, 1, 0) AS ho_inf,
         IF(b.confirmed = 1 AND b.soi_time < b.dischtime, b.soi_time, b.dischtime) AS end_time
  FROM base b
  WHERE b.age >= 18 AND b.los_days >= 3
    AND NOT (b.soi_time IS NOT NULL AND b.soi_hours < 48)
),

dx AS (
  SELECT hadm_id,
    MAX(IF(STARTS_WITH(icd9_code, '250'), 1, 0)) AS diabetes,
    MAX(IF(STARTS_WITH(icd9_code, '585'), 1, 0)) AS ckd,
    MAX(IF(REGEXP_CONTAINS(icd9_code, r'^(491|492|496)'), 1, 0)) AS copd
  FROM `physionet-data.mimiciii_clinical.diagnoses_icd`
  WHERE icd9_code IS NOT NULL
  GROUP BY hadm_id
),

icu AS (
  SELECT DISTINCT hadm_id, 1 AS icu
  FROM `physionet-data.mimiciii_clinical.icustays`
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
CREATE OR REPLACE TABLE epi_project.hoi_days_mimic3 AS
SELECT l.subject_id, l.hadm_id,
       DATETIME(d) AS cutoff_time,
       DATE_DIFF(d, DATE(l.admittime), DAY) AS day_index,   -- 1 = first midnight after admission
       IF(l.y_confirmed = 1
          AND l.onset_time <= DATETIME_ADD(DATETIME(d), INTERVAL 24 HOUR), 1, 0) AS y
FROM epi_project.hoi_admissions_mimic3 l,
     UNNEST(GENERATE_DATE_ARRAY(DATE_ADD(DATE(l.admittime), INTERVAL 1 DAY),
                                DATE(l.at_risk_end))) AS d
WHERE DATETIME(d) < l.at_risk_end;


-- (3) Sanity check, AGGREGATE ONLY. Paste this one row back; compare with "expected".
SELECT
  (SELECT COUNT(*)          FROM epi_project.hoi_admissions_mimic3) AS n_adm,
  (SELECT SUM(y_confirmed)  FROM epi_project.hoi_admissions_mimic3) AS n_confirmed,
  (SELECT SUM(y_suspected)  FROM epi_project.hoi_admissions_mimic3) AS n_suspected,
  (SELECT COUNT(*)          FROM epi_project.hoi_days_mimic3)       AS n_days,
  (SELECT SUM(y)            FROM epi_project.hoi_days_mimic3)       AS n_pos_days,
  (SELECT COUNT(*) FROM (SELECT hadm_id FROM epi_project.hoi_days_mimic3
                         GROUP BY hadm_id HAVING SUM(y) > 1)) AS n_adm_multi_pos;  -- expect 0
