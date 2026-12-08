-- PRIMARY LABEL (chosen Nov 5): culture-confirmed hospital-onset infection.
-- Same cohort as hai_labels_summary.sql; an episode counts only if a non-screening culture
-- drawn within +/-24 h of onset grew an organism. Unconfirmed episodes are negatives.
--
-- Hospital-onset infection (HOI) labels + cohort summary for the EPI milestone.
-- Run in the BigQuery console (project with MIMIC-IV access). Output is AGGREGATE ONLY:
-- one row per cohort-flow step / subgroup, no patient-level rows.
--
-- Definitions (state these in the milestone):
--   Suspected infection (Sepsis-3 style, Seymour et al. 2016, as in MIT-LCP mimic-code):
--     a systemic antibiotic start with a culture drawn within 72 h BEFORE it,
--     or a culture drawn within 24 h AFTER it. Infection time = earlier of the two.
--   Hospital-onset: first suspected infection >= 48 h after admission (CDC HAI convention).
--   Present on admission (first suspected infection < 48 h): admission excluded.
--   Cohort: adults (>= 18), length of stay >= 3 days.
--   Daily cutoffs: every midnight after admission while the patient is at risk
--     (before discharge and before onset). y = 1 if onset falls in the next 24 h.
--
-- If the dataset names below are not found, try `physionet-data.mimiciv_hosp` / `mimiciv_icu`.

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
