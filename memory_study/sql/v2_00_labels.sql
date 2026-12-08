-- Fixed v2 HOI label tables for MIMIC-III v1.4.
-- Creates NEW tables without modifying existing v1 tables:
--   epi_project.hoi_admissions_mimic3_v2
--   epi_project.hoi_days_mimic3_v2
--
-- Two bugs fixed relative to sql/hoi_labels_table_mimic3.sql (v1):
--   1. Date-only prescriptions.startdate (00:00:00):
--      - In v1, LEAST(abx_time, cx_time) snapped 659 (36.3%) same-day timestamped cultures
--        backward to 00:00:00, shifting y=1 back by 1 full day and hiding the prodromal 24h.
--      - Here: when DATE(abx_time) = DATE(cx_time) and cx has a real charttime, use cx_time.
--        When onset is genuinely date-only (charttime IS NULL or abx on an earlier date),
--        add 1 second (00:00:01) so the midnight cutoff at DATE(onset) predicts that calendar
--        day (0-24h ahead) instead of the previous midnight (24-48h ahead), while keeping
--        the >= 48h POA threshold conservative and guaranteeing zero same-day feature leakage.
--   2. Missed later confirmed HOIs & post-workup immortal negatives:
--      - In v1, confirmation was checked ONLY around the first suspected episode (MIN soi_time),
--        mislabelling 784 real later culture-confirmed HOIs as y=0 and turning 33-58% of late
--        negatives into un-eventable "immortal negative" days after an unconfirmed workup.
--      - Here: POA exclusion (< 48h suspected infection) still uses the first suspected episode,
--        and y_confirmed / onset_time capture the FIRST culture-confirmed HOI >= 48h (even if an
--        earlier suspected episode >= 48h was culture-negative). Every admission therefore stays
--        genuinely at risk of a confirmed HOI until onset or discharge.
--
-- Ends with AGGREGATE-ONLY checks. Patient-level rows stay in BigQuery.

CREATE OR REPLACE TABLE epi_project.hoi_admissions_mimic3_v2 AS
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
         m.charttime IS NOT NULL AS has_cx_time,
         m.org_name, m.spec_type_desc
  FROM `physionet-data.mimiciii_clinical.microbiologyevents` m
),

cx AS (
  SELECT DISTINCT a.hadm_id, m.cx_time, m.has_cx_time
  FROM micro m
  JOIN adm a
    ON m.subject_id = a.subject_id
   AND m.cx_time BETWEEN DATETIME_SUB(a.admittime, INTERVAL 1 DAY) AND a.dischtime
),

pos_cx AS (
  SELECT DISTINCT a.hadm_id, m.cx_time
  FROM micro m
  JOIN adm a
    ON m.subject_id = a.subject_id
   AND m.cx_time BETWEEN DATETIME_SUB(a.admittime, INTERVAL 1 DAY) AND a.dischtime
  WHERE m.org_name IS NOT NULL AND UPPER(m.org_name) NOT LIKE '%CANCELLED%'
    AND NOT REGEXP_CONTAINS(UPPER(IFNULL(m.spec_type_desc, '')), r'SCREEN|SURVEILLANCE|RECTAL SWAB')
),

pairs AS (
  SELECT abx.hadm_id, abx.abx_time, cx.cx_time, cx.has_cx_time,
         CASE
           -- Same calendar day and timestamped culture: avoid date-only abx snapping to 00:00:00
           WHEN DATE(abx.abx_time) = DATE(cx.cx_time) AND cx.has_cx_time THEN cx.cx_time
           -- Culture strictly earlier than abx calendar date and timestamped
           WHEN DATE(cx.cx_time) < DATE(abx.abx_time) AND cx.has_cx_time THEN cx.cx_time
           -- Date-only onset (either abx earlier calendar day or date-only culture):
           -- mark 00:00:01 so the midnight starting that date predicts that day (0-24h)
           ELSE DATETIME_ADD(LEAST(abx.abx_time, cx.cx_time), INTERVAL 1 SECOND)
         END AS pair_time
  FROM abx JOIN cx USING (hadm_id)
  WHERE cx.cx_time BETWEEN DATETIME_SUB(abx.abx_time, INTERVAL 72 HOUR)
                       AND DATETIME_ADD(abx.abx_time, INTERVAL 24 HOUR)
),

first_soi AS (
  SELECT hadm_id, MIN(pair_time) AS soi_time
  FROM pairs
  GROUP BY hadm_id
),

first_conf AS (
  SELECT p.hadm_id, MIN(p.pair_time) AS conf_time
  FROM pairs p
  JOIN pos_cx pc
    ON pc.hadm_id = p.hadm_id
   AND pc.cx_time BETWEEN DATETIME_SUB(p.pair_time, INTERVAL 24 HOUR)
                      AND DATETIME_ADD(p.pair_time, INTERVAL 24 HOUR)
  GROUP BY p.hadm_id
),

base AS (
  SELECT a.*,
         s.soi_time,
         c.conf_time,
         DATETIME_DIFF(s.soi_time, a.admittime, MINUTE) / 60.0 AS soi_hours,
         DATETIME_DIFF(c.conf_time, a.admittime, MINUTE) / 60.0 AS conf_hours
  FROM adm a
  LEFT JOIN first_soi s USING (hadm_id)
  LEFT JOIN first_conf c USING (hadm_id)
),

cohort AS (
  SELECT b.*,
         IF(b.conf_time IS NOT NULL AND b.conf_time < b.dischtime, 1, 0) AS ho_inf,
         IF(b.conf_time IS NOT NULL AND b.conf_time < b.dischtime, b.conf_time, b.dischtime) AS end_time
  FROM base b
  WHERE b.age >= 18 AND b.los_days >= 3
    -- Exclude admissions with suspected infection present on admission (< 48 h)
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
)

SELECT c.subject_id, c.hadm_id, c.admittime, c.dischtime,
       c.age, c.los_days,
       c.ho_inf AS y_confirmed,
       IF(c.ho_inf = 1, c.conf_time, NULL) AS onset_time,
       IF(c.ho_inf = 1, ROUND(c.conf_hours / 24, 2), NULL) AS onset_day,
       c.end_time AS at_risk_end,
       IF(c.soi_time IS NOT NULL AND c.soi_time < c.dischtime, 1, 0) AS y_suspected,
       c.soi_time AS suspected_time,
       IF(c.ho_inf = 1 AND c.soi_time < c.conf_time, 1, 0) AS had_prior_unconf_workup,
       IFNULL(icu.icu, 0) AS icu,
       IFNULL(dx.diabetes, 0) AS diabetes, IFNULL(dx.ckd, 0) AS ckd, IFNULL(dx.copd, 0) AS copd
FROM cohort c
LEFT JOIN dx USING (hadm_id)
LEFT JOIN icu USING (hadm_id);


CREATE OR REPLACE TABLE epi_project.hoi_days_mimic3_v2 AS
SELECT l.subject_id, l.hadm_id,
       DATETIME(d) AS cutoff_time,
       DATE_DIFF(d, DATE(l.admittime), DAY) AS day_index,
       IF(l.y_confirmed = 1
          AND l.onset_time <= DATETIME_ADD(DATETIME(d), INTERVAL 24 HOUR), 1, 0) AS y
FROM epi_project.hoi_admissions_mimic3_v2 l,
     UNNEST(GENERATE_DATE_ARRAY(DATE_ADD(DATE(l.admittime), INTERVAL 1 DAY),
                                DATE(l.at_risk_end))) AS d
WHERE DATETIME(d) < l.at_risk_end;


-- AGGREGATE-ONLY comparison of v1 vs v2 overall and by day group.
SELECT 'overall' AS view,
       version,
       n_adm, n_confirmed, n_suspected, n_days_d2plus, n_pos_days, n_pos_day1, n_adm_multi_pos
FROM (
  SELECT 'v1' AS version,
         (SELECT COUNT(*) FROM epi_project.hoi_admissions_mimic3) AS n_adm,
         (SELECT SUM(y_confirmed) FROM epi_project.hoi_admissions_mimic3) AS n_confirmed,
         (SELECT SUM(y_suspected) FROM epi_project.hoi_admissions_mimic3) AS n_suspected,
         (SELECT COUNTIF(day_index >= 2) FROM epi_project.hoi_days_mimic3) AS n_days_d2plus,
         (SELECT SUM(y) FROM epi_project.hoi_days_mimic3) AS n_pos_days,
         (SELECT COUNTIF(y = 1 AND day_index = 1) FROM epi_project.hoi_days_mimic3) AS n_pos_day1,
         (SELECT COUNT(*) FROM (SELECT hadm_id FROM epi_project.hoi_days_mimic3 GROUP BY hadm_id HAVING SUM(y) > 1)) AS n_adm_multi_pos
  UNION ALL
  SELECT 'v2' AS version,
         (SELECT COUNT(*) FROM epi_project.hoi_admissions_mimic3_v2) AS n_adm,
         (SELECT SUM(y_confirmed) FROM epi_project.hoi_admissions_mimic3_v2) AS n_confirmed,
         (SELECT SUM(y_suspected) FROM epi_project.hoi_admissions_mimic3_v2) AS n_suspected,
         (SELECT COUNTIF(day_index >= 2) FROM epi_project.hoi_days_mimic3_v2) AS n_days_d2plus,
         (SELECT SUM(y) FROM epi_project.hoi_days_mimic3_v2) AS n_pos_days,
         (SELECT COUNTIF(y = 1 AND day_index = 1) FROM epi_project.hoi_days_mimic3_v2) AS n_pos_day1,
         (SELECT COUNT(*) FROM (SELECT hadm_id FROM epi_project.hoi_days_mimic3_v2 GROUP BY hadm_id HAVING SUM(y) > 1)) AS n_adm_multi_pos
)
ORDER BY version;

SELECT version,
       CASE
         WHEN day_index = 1 THEN '1'
         WHEN day_index <= 3 THEN '2-3'
         WHEN day_index <= 7 THEN '4-7'
         WHEN day_index <= 14 THEN '8-14'
         ELSE '15+'
       END AS day_group,
       COUNT(*) AS n_days,
       SUM(y) AS n_pos,
       ROUND(100.0 * AVG(y), 3) AS prev_pct
FROM (
  SELECT 'v1' AS version, day_index, y FROM epi_project.hoi_days_mimic3
  UNION ALL
  SELECT 'v2' AS version, day_index, y FROM epi_project.hoi_days_mimic3_v2
)
GROUP BY version, day_group
ORDER BY version,
         CASE day_group WHEN '1' THEN 1 WHEN '2-3' THEN 2 WHEN '4-7' THEN 3 WHEN '8-14' THEN 4 ELSE 5 END;
