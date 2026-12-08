-- Full-cohort v2 structured events + admission metadata for MIMIC-III (all 19,457 v2 admissions).
-- Creates NEW tables without touching any v1 tables:
--   epi_project.ms_v2_full_adm     one row per cohort admission (+ prior-stay summary features)
--   epi_project.ms_v2_full_events  one row per (hadm_id, block_date, hosp_day, kind, name)
--
-- Fixes relative to memory_study/sql/03_events.sql (v1):
--   1. Built against epi_project.hoi_admissions_mimic3_v2 (fixed onset timing & first confirmed HOI).
--   2. Cultures: joined by (subject_id, time) to include null-hadm_id ED draws, and excludes
--      screening/surveillance/rectal-swab and cancelled rows. Still never shows current results.
--   3. Antibiotics: tracks BOTH daily starts (kind='abx') AND active daily exposure using
--      enddate (kind='abx_active'), visible from midnight after each active calendar date.
--   4. Ascertainment controls: adds daily note/radiology counts & token volume (kind='note_meta')
--      with the exact leakage-safe note availability rule (Radiology +6h, no discharge summaries).
--   5. Prior-stay baseline risk factors on ms_v2_full_adm: prior admission count, prior positive
--      non-screening culture, prior 90-day inpatient antibiotic exposure, prior note tokens.
--
-- Ends with AGGREGATE-ONLY checks. Patient-level rows stay in BigQuery.

DECLARE lab_delay_hours INT64 DEFAULT 3;
DECLARE radiology_delay_hours INT64 DEFAULT 6;

CREATE OR REPLACE TABLE epi_project.ms_v2_full_adm AS
WITH h AS (
  SELECT * FROM epi_project.hoi_admissions_mimic3_v2
),
prior_adm AS (
  SELECT h.hadm_id,
         COUNT(DISTINCT a2.hadm_id) AS n_prior_adm,
         MAX(IF(DATETIME_DIFF(h.admittime, CAST(a2.dischtime AS DATETIME), DAY) <= 90, 1, 0)) AS prior_adm_90d
  FROM h
  JOIN `physionet-data.mimiciii_clinical.admissions` a2
    ON a2.subject_id = h.subject_id
   AND a2.hadm_id != h.hadm_id
   AND CAST(a2.dischtime AS DATETIME) < h.admittime
  GROUP BY h.hadm_id
),
prior_micro AS (
  SELECT h.hadm_id,
         1 AS prior_pos_cx
  FROM h
  JOIN `physionet-data.mimiciii_clinical.microbiologyevents` m
    ON m.subject_id = h.subject_id
   AND COALESCE(CAST(m.charttime AS DATETIME), CAST(m.chartdate AS DATETIME)) < DATETIME_SUB(h.admittime, INTERVAL 24 HOUR)
  WHERE m.org_name IS NOT NULL
    AND UPPER(m.org_name) NOT LIKE '%CANCELLED%'
    AND NOT REGEXP_CONTAINS(UPPER(IFNULL(m.spec_type_desc, '')), r'SCREEN|SURVEILLANCE|RECTAL SWAB')
  GROUP BY h.hadm_id
),
prior_abx AS (
  SELECT h.hadm_id,
         1 AS prior_abx_90d
  FROM h
  JOIN `physionet-data.mimiciii_clinical.prescriptions` p
    ON p.subject_id = h.subject_id
   AND p.hadm_id != h.hadm_id
   AND p.startdate IS NOT NULL
   AND CAST(p.startdate AS DATETIME) < DATETIME_SUB(h.admittime, INTERVAL 24 HOUR)
   AND DATETIME_DIFF(h.admittime, CAST(p.startdate AS DATETIME), DAY) <= 90
  WHERE REGEXP_CONTAINS(LOWER(p.drug),
      r'amikacin|amoxicill|ampicill|augmentin|azithromycin|aztreonam|bactrim|cefazolin|cefoxitin|ceftazidime|cefepime|cefotetan|cefotaxime|ceftaroline|cefpodoxime|ceftriaxone|cefuroxime|cephalexin|cefdinir|cefadroxil|ciprofloxacin|cipro|clarithromycin|clindamycin|daptomycin|dicloxacillin|doxycycline|ertapenem|erythromycin|gentamicin|imipenem|levofloxacin|linezolid|meropenem|metronidazole|minocycline|moxifloxacin|nafcillin|nitrofurantoin|oxacillin|penicillin|piperacillin|zosyn|rifampin|sulfamethoxazole|trimethoprim|tigecycline|tobramycin|unasyn|vancomycin')
    AND NOT REGEXP_CONTAINS(LOWER(p.drug), r'cream|ointment|oint|gel|drops|ophth|otic|lotion|desensitization|topical')
    AND (p.route IS NULL OR UPPER(p.route) NOT IN ('OU','OS','OD','AU','AS','AD','TP','EAR','EYE'))
  GROUP BY h.hadm_id
),
prior_notes AS (
  SELECT h.hadm_id,
         COUNT(*) AS n_prior_notes,
         SUM(LENGTH(n.text) / 4.0) AS prior_note_tokens
  FROM h
  JOIN `physionet-data.mimiciii_notes.noteevents` n
    ON n.subject_id = h.subject_id
   AND (n.hadm_id IS NULL OR n.hadm_id != h.hadm_id)
   AND COALESCE(n.storetime, n.charttime,
                DATETIME_ADD(DATETIME(CAST(n.chartdate AS DATE)), INTERVAL 1 DAY)) < h.admittime
  WHERE IFNULL(CAST(n.iserror AS STRING), '') != '1'
  GROUP BY h.hadm_id
)
SELECT h.subject_id, h.hadm_id, h.admittime, h.dischtime, h.at_risk_end, h.onset_time,
       h.y_confirmed AS y_adm, h.y_suspected, h.had_prior_unconf_workup,
       h.icu, h.diabetes, h.ckd, h.copd, h.los_days,
       LEAST(h.age, 90) AS age,
       p.gender, ad.admission_type,
       IFNULL(pa.n_prior_adm, 0) AS n_prior_adm,
       IFNULL(pa.prior_adm_90d, 0) AS prior_adm_90d,
       IFNULL(pm.prior_pos_cx, 0) AS prior_pos_cx,
       IFNULL(px.prior_abx_90d, 0) AS prior_abx_90d,
       IFNULL(pn.n_prior_notes, 0) AS n_prior_notes,
       IFNULL(pn.prior_note_tokens, 0.0) AS prior_note_tokens
FROM h
JOIN `physionet-data.mimiciii_clinical.patients` p ON p.subject_id = h.subject_id
JOIN `physionet-data.mimiciii_clinical.admissions` ad ON ad.hadm_id = h.hadm_id
LEFT JOIN prior_adm pa ON pa.hadm_id = h.hadm_id
LEFT JOIN prior_micro pm ON pm.hadm_id = h.hadm_id
LEFT JOIN prior_abx px ON px.hadm_id = h.hadm_id
LEFT JOIN prior_notes pn ON pn.hadm_id = h.hadm_id;


CREATE OR REPLACE TABLE epi_project.ms_v2_full_events AS
WITH s AS (
  SELECT hadm_id, subject_id, admittime, at_risk_end FROM epi_project.ms_v2_full_adm
),
vit_raw AS (
  SELECT c.hadm_id, c.itemid, c.valuenum,
         CAST(c.charttime AS DATETIME) AS charttime,
         GREATEST(CAST(c.charttime AS DATETIME),
                  COALESCE(CAST(c.storetime AS DATETIME), CAST(c.charttime AS DATETIME))) AS avail_time
  FROM `physionet-data.mimiciii_clinical.chartevents` c
  JOIN s USING (hadm_id)
  WHERE c.itemid IN (211, 220045, 618, 615, 220210, 224690, 646, 220277, 676, 678, 223762, 223761,
                     51, 455, 6701, 220050, 220179, 225309, 52, 456, 6702, 443, 220052, 220181, 225312)
    AND c.valuenum IS NOT NULL
    AND IFNULL(c.error, 0) = 0
),
vit AS (
  SELECT hadm_id, charttime, avail_time,
         CASE
           WHEN itemid IN (211, 220045) THEN 'heart_rate'
           WHEN itemid IN (618, 615, 220210, 224690) THEN 'resp_rate'
           WHEN itemid IN (646, 220277) THEN 'spo2'
           WHEN itemid IN (676, 678, 223762, 223761) THEN 'temp_c'
           WHEN itemid IN (51, 455, 6701, 220050, 220179, 225309) THEN 'sbp'
           ELSE 'map'
         END AS name,
         IF(itemid IN (678, 223761), (valuenum - 32) * 5 / 9, valuenum) AS v
  FROM vit_raw
),
vit_ok AS (
  SELECT hadm_id, 'vital' AS kind, name, v, charttime, avail_time, 0 AS abn, CAST(NULL AS STRING) AS txt
  FROM vit
  WHERE CASE name
          WHEN 'heart_rate' THEN v BETWEEN 1 AND 300
          WHEN 'resp_rate' THEN v BETWEEN 1 AND 80
          WHEN 'spo2' THEN v BETWEEN 10 AND 100
          WHEN 'temp_c' THEN v BETWEEN 25 AND 45
          WHEN 'sbp' THEN v BETWEEN 20 AND 300
          ELSE v BETWEEN 10 AND 250
        END
),
lab AS (
  SELECT s.hadm_id, 'lab' AS kind,
         CASE l.itemid
           WHEN 51300 THEN 'wbc' WHEN 51301 THEN 'wbc' WHEN 51222 THEN 'hemoglobin'
           WHEN 51265 THEN 'platelets' WHEN 50912 THEN 'creatinine' WHEN 51006 THEN 'bun'
           WHEN 50983 THEN 'sodium' WHEN 50971 THEN 'potassium' WHEN 50882 THEN 'bicarbonate'
           WHEN 50931 THEN 'glucose' WHEN 50813 THEN 'lactate' WHEN 50885 THEN 'bilirubin'
           WHEN 51256 THEN 'neutrophils_pct' WHEN 51144 THEN 'bands_pct' WHEN 51237 THEN 'inr'
           WHEN 50862 THEN 'albumin' WHEN 50889 THEN 'crp'
         END AS name,
         l.valuenum AS v,
         CAST(l.charttime AS DATETIME) AS charttime,
         DATETIME_ADD(CAST(l.charttime AS DATETIME), INTERVAL lab_delay_hours HOUR) AS avail_time,
         IF(LOWER(IFNULL(l.flag, '')) = 'abnormal', 1, 0) AS abn,
         CAST(NULL AS STRING) AS txt
  FROM `physionet-data.mimiciii_clinical.labevents` l
  JOIN s ON l.subject_id = s.subject_id
        AND CAST(l.charttime AS DATETIME) >= DATETIME_SUB(s.admittime, INTERVAL 24 HOUR)
        AND CAST(l.charttime AS DATETIME) < s.at_risk_end
  WHERE l.itemid IN (51300, 51301, 51222, 51265, 50912, 51006, 50983, 50971, 50882, 50931,
                     50813, 50885, 51256, 51144, 51237, 50862, 50889)
    AND l.valuenum IS NOT NULL
),
mv_line_items AS (
  SELECT itemid FROM `physionet-data.mimiciii_clinical.d_items`
  WHERE dbsource = 'metavision' AND linksto = 'chartevents'
    AND REGEXP_CONTAINS(label, r'^(PICC Line|Multi Lumen|Cordis/Introducer|Dialysis Catheter|PA Catheter|Trauma [Ll]ine|Triple Introducer|Indwelling Port|Pheresis|Tunneled)')
    AND REGEXP_CONTAINS(label, r'Site Appear|Dressing Occlusive|Waveform Appear')
),
dev_chart AS (
  SELECT c.hadm_id, 'device' AS kind,
         CASE
           WHEN c.itemid IN (229, 235, 241, 247, 253, 259) THEN 'central_line'
           WHEN c.itemid IN (SELECT itemid FROM mv_line_items) THEN 'central_line'
           ELSE 'mech_vent'
         END AS name,
         CAST(NULL AS FLOAT64) AS v,
         CAST(c.charttime AS DATETIME) AS charttime,
         GREATEST(CAST(c.charttime AS DATETIME),
                  COALESCE(CAST(c.storetime AS DATETIME), CAST(c.charttime AS DATETIME))) AS avail_time,
         0 AS abn, CAST(NULL AS STRING) AS txt
  FROM `physionet-data.mimiciii_clinical.chartevents` c
  JOIN s USING (hadm_id)
  WHERE IFNULL(c.error, 0) = 0
    AND (
      (c.itemid IN (229, 235, 241, 247, 253, 259)
         AND c.value IN ('Multi-lumen', 'PA line', 'PICC line', 'Introducer', 'CCO PA Line',
                         'Dialysis Line', 'Trauma Line', 'Portacath', 'Venous Access'))
      OR c.itemid IN (SELECT itemid FROM mv_line_items)
      OR c.itemid IN (720, 722, 506, 683, 223849, 223848, 220339, 224684)
      OR (c.itemid = 226732 AND c.value IN ('Endotracheal tube', 'Tracheostomy tube'))
    )
),
dev_foley AS (
  SELECT o.hadm_id, 'device' AS kind, 'urinary_catheter' AS name, CAST(NULL AS FLOAT64) AS v,
         CAST(o.charttime AS DATETIME) AS charttime,
         GREATEST(CAST(o.charttime AS DATETIME),
                  COALESCE(CAST(o.storetime AS DATETIME), CAST(o.charttime AS DATETIME))) AS avail_time,
         0 AS abn, CAST(NULL AS STRING) AS txt
  FROM `physionet-data.mimiciii_clinical.outputevents` o
  JOIN s USING (hadm_id)
  WHERE o.itemid IN (40055, 226559)
),
abx_raw AS (
  SELECT p.hadm_id, LOWER(TRIM(p.drug)) AS name,
         DATE(p.startdate) AS sd,
         LEAST(COALESCE(DATE(p.enddate), DATE(p.startdate)), DATE(s.at_risk_end)) AS ed,
         UPPER(IFNULL(p.route, '')) AS txt
  FROM `physionet-data.mimiciii_clinical.prescriptions` p
  JOIN s USING (hadm_id)
  WHERE p.startdate IS NOT NULL
    AND REGEXP_CONTAINS(LOWER(p.drug),
      r'amikacin|amoxicill|ampicill|augmentin|azithromycin|aztreonam|bactrim|cefazolin|cefoxitin|ceftazidime|cefepime|cefotetan|cefotaxime|ceftaroline|cefpodoxime|ceftriaxone|cefuroxime|cephalexin|cefdinir|cefadroxil|ciprofloxacin|cipro|clarithromycin|clindamycin|daptomycin|dicloxacillin|doxycycline|ertapenem|erythromycin|gentamicin|imipenem|levofloxacin|linezolid|meropenem|metronidazole|minocycline|moxifloxacin|nafcillin|nitrofurantoin|oxacillin|penicillin|piperacillin|zosyn|rifampin|sulfamethoxazole|trimethoprim|tigecycline|tobramycin|unasyn|vancomycin')
    AND NOT REGEXP_CONTAINS(LOWER(p.drug), r'cream|ointment|oint|gel|drops|ophth|otic|lotion|desensitization|topical')
    AND (p.route IS NULL OR UPPER(p.route) NOT IN ('OU','OS','OD','AU','AS','AD','TP','EAR','EYE'))
),
abx_starts AS (
  SELECT hadm_id, 'abx' AS kind, name, CAST(NULL AS FLOAT64) AS v,
         DATETIME(sd) AS charttime,
         DATETIME_ADD(DATETIME(sd), INTERVAL 1 DAY) AS avail_time,
         0 AS abn, txt
  FROM abx_raw
),
abx_active AS (
  SELECT a.hadm_id, 'abx_active' AS kind, a.name, CAST(NULL AS FLOAT64) AS v,
         DATETIME(d) AS charttime,
         DATETIME_ADD(DATETIME(d), INTERVAL 1 DAY) AS avail_time,
         0 AS abn, a.txt
  FROM abx_raw a,
       UNNEST(GENERATE_DATE_ARRAY(a.sd, GREATEST(a.sd, a.ed))) AS d
),
cult AS (
  -- Joined by (subject_id, time) to match label SQL; screening/cancelled excluded; results never shown.
  SELECT DISTINCT s.hadm_id, 'culture' AS kind, 'culture_drawn' AS name, CAST(NULL AS FLOAT64) AS v,
         COALESCE(CAST(m.charttime AS DATETIME), CAST(m.chartdate AS DATETIME)) AS charttime,
         IF(m.charttime IS NOT NULL, CAST(m.charttime AS DATETIME),
            DATETIME_ADD(CAST(m.chartdate AS DATETIME), INTERVAL 1 DAY)) AS avail_time,
         0 AS abn, UPPER(TRIM(IFNULL(m.spec_type_desc, 'UNKNOWN'))) AS txt
  FROM `physionet-data.mimiciii_clinical.microbiologyevents` m
  JOIN s ON m.subject_id = s.subject_id
        AND COALESCE(CAST(m.charttime AS DATETIME), CAST(m.chartdate AS DATETIME))
            BETWEEN DATETIME_SUB(s.admittime, INTERVAL 24 HOUR) AND s.at_risk_end
  WHERE UPPER(IFNULL(m.org_name, '')) NOT LIKE '%CANCELLED%'
    AND NOT REGEXP_CONTAINS(UPPER(IFNULL(m.spec_type_desc, '')), r'SCREEN|SURVEILLANCE|RECTAL SWAB')
),
note_raw AS (
  SELECT s.hadm_id,
         TRIM(n.category) AS category,
         LENGTH(n.text) / 4.0 AS tok,
         COALESCE(n.charttime, DATETIME(CAST(n.chartdate AS DATE))) AS charttime,
         IF(TRIM(n.category) = 'Radiology' AND n.storetime IS NULL,
            DATETIME_ADD(COALESCE(n.storetime, n.charttime,
                                  DATETIME_ADD(DATETIME(CAST(n.chartdate AS DATE)), INTERVAL 1 DAY)),
                         INTERVAL radiology_delay_hours HOUR),
            COALESCE(n.storetime, n.charttime,
                     DATETIME_ADD(DATETIME(CAST(n.chartdate AS DATE)), INTERVAL 1 DAY))) AS avail_time
  FROM `physionet-data.mimiciii_notes.noteevents` n
  JOIN s ON n.hadm_id = s.hadm_id
  WHERE IFNULL(CAST(n.iserror AS STRING), '') != '1'
    AND TRIM(n.category) != 'Discharge summary'
),
note_meta AS (
  SELECT hadm_id, 'note_meta' AS kind,
         CASE
           WHEN category = 'Radiology' THEN 'radiology'
           WHEN category IN ('Nursing', 'Nursing/other') THEN 'nursing'
           WHEN category = 'Physician' THEN 'physician'
           ELSE 'other_note'
         END AS name,
         tok AS v, charttime, avail_time, 0 AS abn, CAST(NULL AS STRING) AS txt
  FROM note_raw
),
allev AS (
  SELECT * FROM vit_ok
  UNION ALL SELECT * FROM lab
  UNION ALL SELECT * FROM dev_chart
  UNION ALL SELECT * FROM dev_foley
  UNION ALL SELECT * FROM abx_starts
  UNION ALL SELECT * FROM abx_active
  UNION ALL SELECT * FROM cult
  UNION ALL SELECT * FROM note_meta
),
timed AS (
  SELECT e.*,
         DATE(DATETIME_SUB(e.avail_time, INTERVAL 1 MICROSECOND)) AS block_date,
         GREATEST(1, DATE_DIFF(DATE(DATETIME_SUB(e.avail_time, INTERVAL 1 MICROSECOND)),
                               DATE(s.admittime), DAY) + 1) AS hosp_day
  FROM allev e JOIN s USING (hadm_id)
  WHERE e.avail_time < s.at_risk_end AND e.name IS NOT NULL
)
SELECT hadm_id, block_date, hosp_day, kind, name,
       COUNT(*) AS n,
       MIN(v) AS v_min, MAX(v) AS v_max,
       ARRAY_AGG(v IGNORE NULLS ORDER BY charttime ASC LIMIT 1)[SAFE_OFFSET(0)] AS v_first,
       ARRAY_AGG(v IGNORE NULLS ORDER BY charttime DESC LIMIT 1)[SAFE_OFFSET(0)] AS v_last,
       SUM(v) AS v_sum,
       MAX(abn) AS abn_any,
       STRING_AGG(DISTINCT txt, '; ' ORDER BY txt) AS txt
FROM timed
GROUP BY hadm_id, block_date, hosp_day, kind, name;

-- AGGREGATE-ONLY checks
SELECT kind,
       IF(kind IN ('abx', 'abx_active'), CONCAT('any_', kind), name) AS item,
       COUNT(DISTINCT hadm_id) AS n_adm,
       COUNT(*) AS n_adm_days,
       ROUND(APPROX_QUANTILES(v_last, 2)[OFFSET(1)], 2) AS median_last
FROM epi_project.ms_v2_full_events
GROUP BY kind, item
ORDER BY kind, n_adm DESC;
