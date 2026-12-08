-- Add-on to hai_labels_summary.sql: for hospital-onset infections (HOI) only,
-- (A) which culture specimens were drawn around onset (+/- 24 h) and whether they grew an organism,
-- (B) which care unit the patient was in at onset.
-- AGGREGATE OUTPUT ONLY. Specimen flags are not exclusive (one infection can have blood + urine).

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
micro AS (  -- culture rows mapped to admissions, with specimen category
  SELECT a.hadm_id,
         COALESCE(m.charttime, CAST(m.chartdate AS DATETIME)) AS cx_time,
         m.org_name,
         CASE
           WHEN REGEXP_CONTAINS(UPPER(m.spec_type_desc), r'SCREEN|SURVEILLANCE|RECTAL SWAB') THEN 'Screening swab'
           WHEN STARTS_WITH(UPPER(m.spec_type_desc), 'BLOOD') THEN 'Blood'
           WHEN STARTS_WITH(UPPER(m.spec_type_desc), 'URINE') THEN 'Urine'
           WHEN REGEXP_CONTAINS(UPPER(m.spec_type_desc), r'SPUTUM|BRONCH|TRACHEAL|PLEURAL|ASPIRATE') THEN 'Respiratory'
           WHEN REGEXP_CONTAINS(UPPER(m.spec_type_desc), r'STOOL|FECES') THEN 'Stool (incl. C. diff)'
           WHEN REGEXP_CONTAINS(UPPER(m.spec_type_desc), r'SWAB|TISSUE|ABSCESS|WOUND|FLUID|CATHETER') THEN 'Wound/tissue/fluid/line'
           ELSE 'Other'
         END AS spec_cat
  FROM `physionet-data.mimiciv_3_1_hosp.microbiologyevents` m
  JOIN adm a
    ON m.subject_id = a.subject_id
   AND COALESCE(m.charttime, CAST(m.chartdate AS DATETIME))
       BETWEEN DATETIME_SUB(a.admittime, INTERVAL 1 DAY) AND a.dischtime
),
cx AS (SELECT DISTINCT hadm_id, cx_time FROM micro),
soi AS (
  SELECT abx.hadm_id, MIN(LEAST(abx.abx_time, cx.cx_time)) AS soi_time
  FROM abx JOIN cx USING (hadm_id)
  WHERE cx.cx_time BETWEEN DATETIME_SUB(abx.abx_time, INTERVAL 72 HOUR)
                       AND DATETIME_ADD(abx.abx_time, INTERVAL 24 HOUR)
  GROUP BY abx.hadm_id
),
hoi AS (  -- same cohort rules as the main query, HOI cases only
  SELECT a.hadm_id, s.soi_time
  FROM adm a JOIN soi s USING (hadm_id)
  WHERE a.age >= 18 AND a.los_days >= 3
    AND DATETIME_DIFF(s.soi_time, a.admittime, MINUTE) >= 48 * 60
    AND s.soi_time < a.dischtime
),
spec AS (
  SELECT h.hadm_id, m.spec_cat,
         MAX(IF(m.org_name IS NOT NULL AND UPPER(m.org_name) NOT LIKE '%CANCELLED%', 1, 0)) AS grew
  FROM hoi h
  JOIN micro m
    ON m.hadm_id = h.hadm_id
   AND m.cx_time BETWEEN DATETIME_SUB(h.soi_time, INTERVAL 24 HOUR) AND DATETIME_ADD(h.soi_time, INTERVAL 24 HOUR)
  GROUP BY h.hadm_id, m.spec_cat
),
any_pos AS (
  SELECT hadm_id, MAX(IF(spec_cat != 'Screening swab', grew, 0)) AS confirmed,
         LOGICAL_AND(spec_cat = 'Screening swab') AS screen_only
  FROM spec GROUP BY hadm_id
),
unit_at_onset AS (
  SELECT h.hadm_id,
         ARRAY_AGG(COALESCE(t.careunit, 'Unknown') ORDER BY t.intime DESC LIMIT 1)[OFFSET(0)] AS careunit
  FROM hoi h
  LEFT JOIN `physionet-data.mimiciv_3_1_hosp.transfers` t
    ON t.hadm_id = h.hadm_id
   AND t.intime <= h.soi_time
   AND (t.outtime IS NULL OR t.outtime > h.soi_time)
  GROUP BY h.hadm_id
)

SELECT 'A Specimen near onset' AS section, spec_cat AS category,
       COUNT(DISTINCT hadm_id) AS n_hoi, SUM(grew) AS n_grew_organism
FROM spec GROUP BY spec_cat
UNION ALL
SELECT 'B Confirmation', 'Total HOI', (SELECT COUNT(*) FROM hoi), NULL
UNION ALL
SELECT 'B Confirmation', 'Culture-confirmed (organism grown, excl. screening)', COUNTIF(confirmed = 1), NULL FROM any_pos
UNION ALL
SELECT 'B Confirmation', 'Triggered only by screening swabs', COUNTIF(screen_only), NULL FROM any_pos
UNION ALL
SELECT 'C Unit at onset', careunit, COUNT(*), NULL FROM unit_at_onset GROUP BY careunit
ORDER BY section, n_hoi DESC;
