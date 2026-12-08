-- Per-day structured data for the sampled admissions (MIMIC-III). Creates epi_project.ms_events:
-- one row per (hadm_id, block_date, kind, name) with daily aggregates.
-- Ends with an AGGREGATE-ONLY check.
--
-- Timing . An item's avail_time is when it could be known; block_date and
-- hosp_day follow the same rule as 02_notes.sql (visible at the cutoff after block_date).
--   vitals    chartevents, avail = max(charttime, storetime); error = 1 dropped; range-checked.
--   labs      labevents has no storetime, so avail = charttime + 3 h. Joined by subject and time
--             (from 24 h before admission) because many lab rows lack hadm_id.
--   devices   presence per day from contemporaneous charting (see item lists below).
--   abx       prescriptions start dates only, so visible from the midnight after startdate.
--             Same drug list and exclusions as the HOI label (sql/hoi_labels_table_mimic3.sql).
--   culture   that a culture was drawn (specimen type), never its result. avail = charttime,
--             else the midnight after chartdate.
-- Rows with avail_time >= at_risk_end are dropped.
--
-- Item choices, both charting systems (checked by counts in the sample on Nov 28, 2026):
--   heart_rate  211 (CareVue), 220045 (MetaVision)
--   resp_rate   618, 615 | 220210, 224690
--   spo2        646 | 220277
--   temp_c      676, 678 (F, converted) | 223762, 223761 (F, converted)
--   sbp         51, 455, 6701 | 220050, 220179, 225309
--   map         52, 456, 6702, 443 | 220052, 220181, 225312
--   central_line  CareVue INV Line#1-6 [Type] (229, 235, 241, 247, 253, 259) with a central type:
--                 Multi-lumen, PA line, PICC line, Introducer, CCO PA Line, Dialysis Line,
--                 Trauma Line, Portacath, Venous Access (A-Line and IABP excluded).
--                 MetaVision daily line assessments (Site Appear / Dressing Occlusive / Waveform
--                 Appear) for PICC, Multi Lumen, Cordis/Introducer, Dialysis Catheter, PA Catheter,
--                 Trauma line, Triple Introducer, Indwelling Port, Pheresis, Tunneled lines.
--   mech_vent   720 Ventilator Mode, 722 Ventilator Type, 506 PEEP Set, 683 Tidal Volume (Set) |
--               223849, 223848, 220339, 224684, and 226732 O2 Delivery Device = Endotracheal or
--               Tracheostomy tube.
--   urinary_catheter  outputevents 40055 Urine Out Foley | 226559 Foley.
--   labs (labevents itemid): wbc 51300/51301, hemoglobin 51222, platelets 51265, creatinine 50912,
--     bun 51006, sodium 50983, potassium 50971, bicarbonate 50882, glucose 50931, lactate 50813,
--     bilirubin 50885, neutrophils_pct 51256, bands_pct 51144, inr 51237, albumin 50862, crp 50889.

DECLARE lab_delay_hours INT64 DEFAULT 3;

CREATE OR REPLACE TABLE epi_project.ms_events AS
WITH s AS (
  SELECT hadm_id, subject_id, admittime, at_risk_end FROM epi_project.ms_sample_adm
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
abx AS (
  SELECT p.hadm_id, 'abx' AS kind, LOWER(TRIM(p.drug)) AS name, CAST(NULL AS FLOAT64) AS v,
         CAST(p.startdate AS DATETIME) AS charttime,
         DATETIME_ADD(CAST(p.startdate AS DATETIME), INTERVAL 1 DAY) AS avail_time,
         0 AS abn, UPPER(IFNULL(p.route, '')) AS txt
  FROM `physionet-data.mimiciii_clinical.prescriptions` p
  JOIN s USING (hadm_id)
  WHERE p.startdate IS NOT NULL
    AND REGEXP_CONTAINS(LOWER(p.drug),
      r'amikacin|amoxicill|ampicill|augmentin|azithromycin|aztreonam|bactrim|cefazolin|cefoxitin|ceftazidime|cefepime|cefotetan|cefotaxime|ceftaroline|cefpodoxime|ceftriaxone|cefuroxime|cephalexin|cefdinir|cefadroxil|ciprofloxacin|cipro|clarithromycin|clindamycin|daptomycin|dicloxacillin|doxycycline|ertapenem|erythromycin|gentamicin|imipenem|levofloxacin|linezolid|meropenem|metronidazole|minocycline|moxifloxacin|nafcillin|nitrofurantoin|oxacillin|penicillin|piperacillin|zosyn|rifampin|sulfamethoxazole|trimethoprim|tigecycline|tobramycin|unasyn|vancomycin')
    AND NOT REGEXP_CONTAINS(LOWER(p.drug), r'cream|ointment|oint|gel|drops|ophth|otic|lotion|desensitization|topical')
    AND (p.route IS NULL OR UPPER(p.route) NOT IN ('OU','OS','OD','AU','AS','AD','TP','EAR','EYE'))
),
cult AS (
  SELECT DISTINCT m.hadm_id, 'culture' AS kind, 'culture_drawn' AS name, CAST(NULL AS FLOAT64) AS v,
         COALESCE(CAST(m.charttime AS DATETIME), CAST(m.chartdate AS DATETIME)) AS charttime,
         IF(m.charttime IS NOT NULL, CAST(m.charttime AS DATETIME),
            DATETIME_ADD(CAST(m.chartdate AS DATETIME), INTERVAL 1 DAY)) AS avail_time,
         0 AS abn, UPPER(TRIM(IFNULL(m.spec_type_desc, 'UNKNOWN'))) AS txt
  FROM `physionet-data.mimiciii_clinical.microbiologyevents` m
  JOIN s USING (hadm_id)
),
allev AS (
  SELECT * FROM vit_ok UNION ALL SELECT * FROM lab UNION ALL SELECT * FROM dev_chart
  UNION ALL SELECT * FROM dev_foley UNION ALL SELECT * FROM abx UNION ALL SELECT * FROM cult
),
timed AS (
  SELECT e.*, DATE(DATETIME_SUB(e.avail_time, INTERVAL 1 MICROSECOND)) AS block_date,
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
       MAX(abn) AS abn_any,
       STRING_AGG(DISTINCT txt, '; ' ORDER BY txt) AS txt
FROM timed
GROUP BY hadm_id, block_date, hosp_day, kind, name;

-- AGGREGATE-ONLY check: coverage and medians per item.
SELECT kind, IF(kind = 'abx', 'any antibiotic', name) AS item,
       COUNT(DISTINCT hadm_id) AS n_adm, COUNT(*) AS n_adm_days,
       ROUND(APPROX_QUANTILES(v_last, 2)[OFFSET(1)], 2) AS median_last_value
FROM epi_project.ms_events
GROUP BY kind, item
ORDER BY kind, n_adm DESC;
