-- MIMIC-III v1.4 port of hai_confirmed_summary.sql (culture-confirmed hospital-onset infection).
-- Same definitions, same output columns, AGGREGATE ONLY. Run in the BigQuery console.
--
-- Differences from the MIMIC-IV query (mention in the paper if you report these numbers):
--   * Antibiotic start times are DATE-only in MIMIC-III prescriptions (startdate), so onset
--     and the 48 h hospital-onset cutoff are resolved to the day, not the hour.
--   * Age comes from dob; patients older than 89 have shifted dob (age ~300) and fall in 65+.
--   * Diagnoses are ICD-9 only.
--   * MIMIC-III contains (almost) only admissions with an ICU stay, so the "ICU stay"
--     subgroup will be close to 100% "Yes". It is kept so the table has the same rows.
--
-- If the dataset is not found, check the name in the console Explorer
-- (`physionet-data.mimiciii_clinical` is the usual one).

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

c2 AS (
  SELECT c.hadm_id, c.subject_id, c.ho_inf, c.soi_hours, c.los_days, c.age,
         IFNULL(dx.diabetes, 0) AS diabetes, IFNULL(dx.ckd, 0) AS ckd,
         IFNULL(dx.copd, 0) AS copd, IFNULL(icu.icu, 0) AS icu
  FROM cohort c
  LEFT JOIN dx USING (hadm_id)
  LEFT JOIN icu USING (hadm_id)
),

pdays AS (  -- at-risk patient-days with midnight cutoffs
  SELECT c.hadm_id, COUNT(*) AS n_days,
         SUM(IF(c.ho_inf = 1
                AND c.soi_time <= DATETIME_ADD(DATETIME(d), INTERVAL 24 HOUR), 1, 0)) AS pos_days
  FROM cohort c,
       UNNEST(GENERATE_DATE_ARRAY(DATE_ADD(DATE(c.admittime), INTERVAL 1 DAY),
                                  DATE(c.end_time))) AS d
  WHERE DATETIME(d) < c.end_time
  GROUP BY c.hadm_id
),

grp AS (
  SELECT hadm_id, '1 Overall' AS grp, 'All' AS lvl FROM c2
  UNION ALL SELECT hadm_id, '2 ICU stay', IF(icu = 1, 'Yes', 'No') FROM c2
  UNION ALL SELECT hadm_id, '3 Age', IF(age >= 65, '65+', '18-64') FROM c2
  UNION ALL SELECT hadm_id, '4 Diabetes', IF(diabetes = 1, 'Yes', 'No') FROM c2
  UNION ALL SELECT hadm_id, '5 CKD', IF(ckd = 1, 'Yes', 'No') FROM c2
  UNION ALL SELECT hadm_id, '6 COPD', IF(copd = 1, 'Yes', 'No') FROM c2
),

flow AS (
  SELECT '0 Flow' AS grp, '1 All admissions' AS lvl, COUNT(*) AS n_adm FROM base
  UNION ALL SELECT '0 Flow', '2 Adults', COUNTIF(age >= 18) FROM base
  UNION ALL SELECT '0 Flow', '3 Adults, LOS >= 3 d', COUNTIF(age >= 18 AND los_days >= 3) FROM base
  UNION ALL SELECT '0 Flow', '4 Excluded: infection < 48 h (present on admission)',
                   COUNTIF(age >= 18 AND los_days >= 3 AND soi_time IS NOT NULL AND soi_hours < 48) FROM base
  UNION ALL SELECT '0 Flow', '5 Final cohort', COUNT(*) FROM cohort
)

SELECT grp, lvl, n_adm,
       NULL AS n_patients, NULL AS n_hoi, NULL AS hoi_pct, NULL AS patient_days,
       NULL AS pos_days, NULL AS hoi_per_1000_pdays, NULL AS median_onset_day, NULL AS median_los_days
FROM flow
UNION ALL
SELECT g.grp, g.lvl,
       COUNT(*) AS n_adm,
       COUNT(DISTINCT c2.subject_id) AS n_patients,
       SUM(c2.ho_inf) AS n_hoi,
       ROUND(100 * AVG(c2.ho_inf), 2) AS hoi_pct,
       SUM(p.n_days) AS patient_days,
       SUM(p.pos_days) AS pos_days,
       ROUND(1000 * SUM(c2.ho_inf) / SUM(p.n_days), 2) AS hoi_per_1000_pdays,
       ROUND(APPROX_QUANTILES(IF(c2.ho_inf = 1, c2.soi_hours / 24, NULL), 2 IGNORE NULLS)[SAFE_OFFSET(1)], 1) AS median_onset_day,
       ROUND(APPROX_QUANTILES(c2.los_days, 2)[SAFE_OFFSET(1)], 1) AS median_los_days
FROM grp g
JOIN c2 USING (hadm_id)
LEFT JOIN pdays p USING (hadm_id)
GROUP BY g.grp, g.lvl
ORDER BY grp, lvl;
