-- Daily clinical scores for every label-B patient-day of the full MIMIC-III cohort.
-- Output: epi_project.ms_v2_clin_scores, one row per (hadm_id, day_index) of
-- ms_v2_ablation_days WHERE in_v2_workup_naive, with sofa, sapsii, news, mews, qsofa, sirs
-- (NULL when none of a score's inputs was seen) and n_inputs_* counts.
--
-- Time rule (same as the feature pipeline, v2_01_full_events.sql): the score for day_index n is
-- taken at the cutoff T = midnight that starts calendar day DATE(admittime) + n. An observation
-- counts only if it was charted in the 24 h before T, (T - 24 h, T], and was available by T:
-- chart values at GREATEST(charttime, storetime), lab values at charttime + 3 h.
--
-- Sources, copied rather than re-derived:
-- * NEWS, MEWS, qSOFA, SIRS: the ricu R package (eth-mds/ricu, commit c0efac720d, 2025-09-03),
--   R/callback-scores.R (news_score, mews_score, qsofa_score, sirs_score: thresholds below are
--   its map_vals cut points, intervals open on the left), R/callback-cncpt.R (gcs, avpu, supp_o2)
--   and inst/extdata/config/concept-dict.json (MIMIC-III item ids, valid ranges, unit fix).
--   ricu bins data per hour (median within the hour, its default for numeric data) and carries
--   the last value forward 24 h; at T that is the median of the last charted hour in the window.
--   A missing component scores 0 (ricu sums with na.rm = TRUE; qSOFA uses is_true).
--   GCS (ricu gcs()): each component carried forward 6 h at every hour a component is charted;
--   an hour with an ET/trach entry ('1.0 ET/Trach', 'No Response-ETT') gets total 15; missing
--   components count as normal (eye 4, verbal 5, motor 6); a charted total (item 198) is used as is.
--   AVPU from GCS (ricu avpu()): (2,3] U, (3,9] P, (9,13] V, (13,15] A, otherwise missing.
--   Deviation: ricu builds its own ventilation windows for "supplemental oxygen"; here the
--   mimic-code table mimiciii_derived.ventilation_durations is used for that part.
-- * SOFA: mimic-code mimiciii_derived.pivoted_sofa, SOFA_24hours of the latest ICU hour that
--   ended in (T - 24 h, T - 3 h]; the 3 h margin keeps labs inside it available by T.
-- * SAPS II: mimic-code mimiciii_derived.sapsii (first 24 h of an ICU stay), from the latest ICU
--   stay of the admission whose first day ended by T - 3 h, carried forward for the rest of the stay.
--
-- Prints nothing patient-level; the final SELECT returns coverage counts only.

DECLARE lab_delay_hours INT64 DEFAULT 3;

CREATE OR REPLACE TABLE epi_project.ms_v2_clin_scores AS
WITH days AS (
  SELECT d.hadm_id, d.subject_id, d.day_index,
         DATETIME_ADD(DATETIME(DATE(a.admittime)), INTERVAL d.day_index DAY) AS t
  FROM epi_project.ms_v2_ablation_days d
  JOIN epi_project.ms_v2_full_adm a USING (hadm_id)
  WHERE d.in_v2_workup_naive
),
adm AS (
  SELECT hadm_id, MIN(t) AS t_first, MAX(t) AS t_last FROM days GROUP BY hadm_id
),
-- chart observations used by ricu, with ricu's valid ranges and Fahrenheit fix
chart_raw AS (
  SELECT c.hadm_id, c.itemid, c.valuenum, LOWER(IFNULL(c.valueuom, '')) AS uom,
         CAST(c.charttime AS DATETIME) AS charttime,
         GREATEST(CAST(c.charttime AS DATETIME),
                  COALESCE(CAST(c.storetime AS DATETIME), CAST(c.charttime AS DATETIME))) AS avail_time
  FROM `physionet-data.mimiciii_clinical.chartevents` c
  JOIN adm USING (hadm_id)
  WHERE c.itemid IN (211, 220045,                                   -- hr
                     618, 619, 220210, 224688, 224689, 224690,     -- resp
                     646, 834, 220277, 226253, 50817,              -- o2sat
                     676, 677, 223762, 678, 679, 223761, 224027,   -- temp
                     51, 455, 6701, 220050, 220179,                -- sbp
                     3420, 223835,                                 -- fio2
                     184, 220739, 454, 223901, 723, 223900, 198)   -- gcs eye, motor, verbal, total
    AND c.valuenum IS NOT NULL
    AND IFNULL(c.error, 0) = 0
    AND CAST(c.charttime AS DATETIME) > DATETIME_SUB(adm.t_first, INTERVAL 30 HOUR)
    AND CAST(c.charttime AS DATETIME) <= adm.t_last
),
chart AS (
  SELECT hadm_id, charttime, avail_time,
         CASE
           WHEN itemid IN (211, 220045) THEN 'hr'
           WHEN itemid IN (618, 619, 220210, 224688, 224689, 224690) THEN 'resp'
           WHEN itemid IN (646, 834, 220277, 226253, 50817) THEN 'o2sat'
           WHEN itemid IN (676, 677, 223762, 678, 679, 223761, 224027) THEN 'temp'
           WHEN itemid IN (51, 455, 6701, 220050, 220179) THEN 'sbp'
           WHEN itemid IN (3420, 223835) THEN 'fio2'
           WHEN itemid IN (184, 220739) THEN 'egcs'
           WHEN itemid IN (454, 223901) THEN 'mgcs'
           WHEN itemid IN (723, 223900) THEN 'vgcs'
           WHEN itemid = 198 THEN 'tgcs'
         END AS name,
         IF(itemid IN (678, 679, 223761, 224027) AND STRPOS(uom, 'f') > 0,
            (valuenum - 32) * 5 / 9, valuenum) AS v
  FROM chart_raw
),
lab AS (
  SELECT a.hadm_id,
         CASE l.itemid WHEN 51301 THEN 'wbc' WHEN 51144 THEN 'bnd' WHEN 50818 THEN 'pco2'
                       WHEN 50817 THEN 'o2sat' WHEN 50816 THEN 'fio2' END AS name,
         l.valuenum AS v,
         CAST(l.charttime AS DATETIME) AS charttime,
         DATETIME_ADD(CAST(l.charttime AS DATETIME), INTERVAL lab_delay_hours HOUR) AS avail_time
  FROM `physionet-data.mimiciii_clinical.labevents` l
  JOIN adm a USING (hadm_id)
  WHERE l.itemid IN (51301, 51144, 50818, 50817, 50816)
    AND l.valuenum IS NOT NULL
    AND CAST(l.charttime AS DATETIME) > DATETIME_SUB(a.t_first, INTERVAL 30 HOUR)
    AND CAST(l.charttime AS DATETIME) <= a.t_last
),
obs AS (
  SELECT hadm_id, name, v, charttime, avail_time FROM chart
  UNION ALL
  SELECT hadm_id, name, v, charttime, avail_time FROM lab
),
obs_ok AS (
  SELECT hadm_id, name, v, charttime, avail_time,
         DATETIME_TRUNC(charttime, HOUR) AS hr_bin
  FROM obs
  WHERE CASE name
          WHEN 'hr' THEN v BETWEEN 0 AND 300
          WHEN 'resp' THEN v BETWEEN 0 AND 120
          WHEN 'o2sat' THEN v BETWEEN 50 AND 100
          WHEN 'temp' THEN v BETWEEN 32 AND 42
          WHEN 'sbp' THEN v BETWEEN 0 AND 300
          WHEN 'fio2' THEN v BETWEEN 21 AND 100
          WHEN 'egcs' THEN v BETWEEN 1 AND 4
          WHEN 'mgcs' THEN v BETWEEN 1 AND 6
          WHEN 'vgcs' THEN v BETWEEN 1 AND 5
          WHEN 'tgcs' THEN v BETWEEN 3 AND 15
          WHEN 'wbc' THEN v >= 0
          WHEN 'pco2' THEN v BETWEEN 10 AND 150
          ELSE TRUE
        END
),
-- each observation belongs to the one cutoff whose 24 h window holds its charttime
obs_day AS (
  SELECT o.*, d.day_index, d.t
  FROM obs_ok o
  JOIN days d
    ON d.hadm_id = o.hadm_id
   AND d.t = DATETIME_ADD(DATETIME(DATE(DATETIME_SUB(o.charttime, INTERVAL 1 MICROSECOND))), INTERVAL 1 DAY)
  WHERE o.avail_time <= d.t
),
-- value at T for each plain concept: median of the last charted hour in the window
last_hr AS (
  SELECT hadm_id, day_index, name, MAX(hr_bin) AS hr_bin
  FROM obs_day
  WHERE name IN ('hr', 'resp', 'o2sat', 'temp', 'sbp', 'fio2', 'wbc', 'bnd', 'pco2')
  GROUP BY 1, 2, 3
),
val AS (
  SELECT o.hadm_id, o.day_index, o.name, ANY_VALUE(o.hr_bin) AS hr_bin,
         APPROX_QUANTILES(o.v, 2)[OFFSET(1)] AS v
  FROM obs_day o
  JOIN last_hr l USING (hadm_id, day_index, name, hr_bin)
  GROUP BY 1, 2, 3
),
wide AS (
  SELECT hadm_id, day_index,
         MAX(IF(name = 'hr', v, NULL)) AS hr,
         MAX(IF(name = 'resp', v, NULL)) AS resp,
         MAX(IF(name = 'o2sat', v, NULL)) AS o2sat,
         MAX(IF(name = 'temp', v, NULL)) AS temp,
         MAX(IF(name = 'sbp', v, NULL)) AS sbp,
         MAX(IF(name = 'fio2', v, NULL)) AS fio2,
         MAX(IF(name = 'fio2', hr_bin, NULL)) AS fio2_hr,
         MAX(IF(name = 'wbc', v, NULL)) AS wbc,
         MAX(IF(name = 'bnd', v, NULL)) AS bnd,
         MAX(IF(name = 'pco2', v, NULL)) AS pco2
  FROM val
  GROUP BY 1, 2
),
-- GCS per ricu gcs(): hourly medians, 6 h carry-forward per component, ETT hours = 15
gcs_hour AS (
  SELECT hadm_id, hr_bin, MAX(avail_time) AS avail_time,
         APPROX_QUANTILES(IF(name = 'egcs', v, NULL), 2 IGNORE NULLS)[SAFE_OFFSET(1)] AS e,
         APPROX_QUANTILES(IF(name = 'vgcs', v, NULL), 2 IGNORE NULLS)[SAFE_OFFSET(1)] AS vb,
         APPROX_QUANTILES(IF(name = 'mgcs', v, NULL), 2 IGNORE NULLS)[SAFE_OFFSET(1)] AS m,
         APPROX_QUANTILES(IF(name = 'tgcs', v, NULL), 2 IGNORE NULLS)[SAFE_OFFSET(1)] AS tot
  FROM obs_ok
  WHERE name IN ('egcs', 'vgcs', 'mgcs', 'tgcs')
  GROUP BY 1, 2
),
ett AS (
  SELECT DISTINCT c.hadm_id, DATETIME_TRUNC(CAST(c.charttime AS DATETIME), HOUR) AS hr_bin
  FROM `physionet-data.mimiciii_clinical.chartevents` c
  JOIN adm USING (hadm_id)
  WHERE c.value IN ('1.0 ET/Trach', 'No Response-ETT')
    AND CAST(c.charttime AS DATETIME) > DATETIME_SUB(adm.t_first, INTERVAL 30 HOUR)
    AND CAST(c.charttime AS DATETIME) <= adm.t_last
),
gcs_locf AS (
  SELECT g.hadm_id, g.hr_bin, g.avail_time, e.hr_bin IS NOT NULL AS ett,
         LAST_VALUE(g.e IGNORE NULLS) OVER w AS e,
         LAST_VALUE(g.vb IGNORE NULLS) OVER w AS vb,
         LAST_VALUE(g.m IGNORE NULLS) OVER w AS m,
         LAST_VALUE(g.tot IGNORE NULLS) OVER w AS tot
  FROM gcs_hour g
  LEFT JOIN ett e USING (hadm_id, hr_bin)
  WINDOW w AS (PARTITION BY g.hadm_id ORDER BY UNIX_SECONDS(TIMESTAMP(g.hr_bin))
               RANGE BETWEEN 21600 PRECEDING AND CURRENT ROW)
),
gcs_val AS (
  SELECT hadm_id, hr_bin, avail_time,
         CASE WHEN ett THEN 15
              WHEN tot IS NOT NULL THEN tot
              ELSE IFNULL(e, 4) + IFNULL(vb, 5) + IFNULL(m, 6) END AS gcs
  FROM gcs_locf
),
gcs_day AS (
  SELECT d.hadm_id, d.day_index,
         ARRAY_AGG(g.gcs ORDER BY g.hr_bin DESC LIMIT 1)[OFFSET(0)] AS gcs
  FROM days d
  JOIN gcs_val g
    ON g.hadm_id = d.hadm_id
   AND g.hr_bin >= DATETIME_SUB(d.t, INTERVAL 24 HOUR) AND g.hr_bin <= d.t
   AND g.avail_time <= d.t
  GROUP BY 1, 2
),
-- ventilation (mimic-code) for supplemental oxygen: latest ventilated moment in the window
vent_day AS (
  SELECT d.hadm_id, d.day_index,
         MAX(LEAST(CAST(v.endtime AS DATETIME), d.t)) AS vent_last
  FROM days d
  JOIN `physionet-data.mimiciii_clinical.icustays` i ON i.hadm_id = d.hadm_id
  JOIN `physionet-data.mimiciii_derived.ventilation_durations` v ON v.icustay_id = i.icustay_id
  WHERE CAST(v.starttime AS DATETIME) < d.t
    AND CAST(v.endtime AS DATETIME) > DATETIME_SUB(d.t, INTERVAL 24 HOUR)
  GROUP BY 1, 2
),
sofa_day AS (
  SELECT d.hadm_id, d.day_index,
         ARRAY_AGG(s.SOFA_24hours ORDER BY s.endtime DESC LIMIT 1)[OFFSET(0)] AS sofa
  FROM days d
  JOIN `physionet-data.mimiciii_clinical.icustays` i ON i.hadm_id = d.hadm_id
  JOIN `physionet-data.mimiciii_derived.pivoted_sofa` s ON s.icustay_id = i.icustay_id
  WHERE CAST(s.endtime AS DATETIME) <= DATETIME_SUB(d.t, INTERVAL lab_delay_hours HOUR)
    AND CAST(s.endtime AS DATETIME) > DATETIME_SUB(d.t, INTERVAL 24 HOUR)
    AND s.SOFA_24hours IS NOT NULL
  GROUP BY 1, 2
),
saps_day AS (
  SELECT d.hadm_id, d.day_index,
         ARRAY_AGG(s.sapsii ORDER BY i.intime DESC LIMIT 1)[OFFSET(0)] AS sapsii
  FROM days d
  JOIN `physionet-data.mimiciii_clinical.icustays` i ON i.hadm_id = d.hadm_id
  JOIN `physionet-data.mimiciii_derived.sapsii` s ON s.icustay_id = i.icustay_id
  WHERE DATETIME_ADD(CAST(i.intime AS DATETIME), INTERVAL 24 + lab_delay_hours HOUR) <= d.t
    AND s.sapsii IS NOT NULL
  GROUP BY 1, 2
),
base AS (
  SELECT d.hadm_id, d.day_index, w.hr, w.resp, w.o2sat, w.temp, w.sbp, w.fio2, w.fio2_hr,
         w.wbc, w.bnd, w.pco2, g.gcs, v.vent_last, s.sofa, sp.sapsii,
         CASE WHEN g.gcs > 2 AND g.gcs <= 3 THEN 'U' WHEN g.gcs > 3 AND g.gcs <= 9 THEN 'P'
              WHEN g.gcs > 9 AND g.gcs <= 13 THEN 'V' WHEN g.gcs > 13 AND g.gcs <= 15 THEN 'A'
         END AS avpu,
         -- ricu supp_o2: ventilated or FiO2 > 21 at the latest hour that has either
         CASE WHEN v.vent_last IS NULL AND w.fio2 IS NULL THEN NULL
              WHEN v.vent_last IS NOT NULL
                   AND (w.fio2_hr IS NULL OR DATETIME_TRUNC(v.vent_last, HOUR) >= w.fio2_hr) THEN TRUE
              ELSE w.fio2 > 21 END AS supp_o2
  FROM days d
  LEFT JOIN wide w USING (hadm_id, day_index)
  LEFT JOIN gcs_day g USING (hadm_id, day_index)
  LEFT JOIN vent_day v USING (hadm_id, day_index)
  LEFT JOIN sofa_day s USING (hadm_id, day_index)
  LEFT JOIN saps_day sp USING (hadm_id, day_index)
),
pts AS (
  SELECT *,
    -- NEWS (ricu news_score)
    CASE WHEN resp IS NULL THEN NULL WHEN resp <= 8 THEN 3 WHEN resp <= 11 THEN 1
         WHEN resp <= 20 THEN 0 WHEN resp <= 24 THEN 2 ELSE 3 END AS n_resp,
    CASE WHEN o2sat IS NULL THEN NULL WHEN o2sat <= 91 THEN 3 WHEN o2sat <= 93 THEN 2
         WHEN o2sat <= 95 THEN 1 ELSE 0 END AS n_o2sat,
    CASE WHEN temp IS NULL THEN NULL WHEN temp <= 35 THEN 3 WHEN temp <= 36 THEN 1
         WHEN temp <= 38 THEN 0 WHEN temp <= 39 THEN 1 ELSE 2 END AS n_temp,
    CASE WHEN sbp IS NULL THEN NULL WHEN sbp <= 90 THEN 3 WHEN sbp <= 100 THEN 2
         WHEN sbp <= 110 THEN 1 WHEN sbp <= 219 THEN 0 ELSE 3 END AS n_sbp,
    CASE WHEN hr IS NULL THEN NULL WHEN hr <= 40 THEN 3 WHEN hr <= 50 THEN 1
         WHEN hr <= 90 THEN 0 WHEN hr <= 110 THEN 1 WHEN hr <= 130 THEN 2 ELSE 3 END AS n_hr,
    CASE WHEN supp_o2 THEN 2 ELSE 0 END AS n_supp,
    CASE WHEN avpu IS NULL THEN NULL WHEN avpu = 'A' THEN 0 ELSE 3 END AS n_avpu,
    -- MEWS (ricu mews_score)
    CASE WHEN sbp IS NULL THEN NULL WHEN sbp <= 70 THEN 3 WHEN sbp <= 80 THEN 2
         WHEN sbp <= 100 THEN 1 WHEN sbp <= 199 THEN 0 ELSE 2 END AS m_sbp,
    CASE WHEN hr IS NULL THEN NULL WHEN hr <= 40 THEN 2 WHEN hr <= 50 THEN 1
         WHEN hr <= 100 THEN 0 WHEN hr <= 110 THEN 1 WHEN hr <= 129 THEN 2 ELSE 3 END AS m_hr,
    CASE WHEN resp IS NULL THEN NULL WHEN resp <= 9 THEN 2 WHEN resp <= 14 THEN 0
         WHEN resp <= 20 THEN 1 WHEN resp <= 29 THEN 2 ELSE 3 END AS m_resp,
    CASE WHEN temp IS NULL THEN NULL WHEN temp <= 35 THEN 2 WHEN temp <= 38.4 THEN 0 ELSE 2 END AS m_temp,
    CASE avpu WHEN 'A' THEN 0 WHEN 'V' THEN 1 WHEN 'P' THEN 2 WHEN 'U' THEN 3 END AS m_avpu
  FROM base
)
SELECT hadm_id, day_index,
  IF(COALESCE(resp, o2sat, temp, sbp, hr, gcs) IS NULL AND supp_o2 IS NULL, NULL,
     IFNULL(n_resp, 0) + IFNULL(n_o2sat, 0) + IFNULL(n_temp, 0) + IFNULL(n_sbp, 0)
     + IFNULL(n_hr, 0) + n_supp + IFNULL(n_avpu, 0)) AS news,
  IF(COALESCE(sbp, hr, resp, temp, gcs) IS NULL, NULL,
     IFNULL(m_sbp, 0) + IFNULL(m_hr, 0) + IFNULL(m_resp, 0) + IFNULL(m_temp, 0) + IFNULL(m_avpu, 0)) AS mews,
  IF(COALESCE(gcs, sbp, resp) IS NULL, NULL,
     IF(IFNULL(gcs <= 13, FALSE), 1, 0) + IF(IFNULL(sbp <= 100, FALSE), 1, 0)
     + IF(IFNULL(resp >= 22, FALSE), 1, 0)) AS qsofa,
  IF(COALESCE(temp, hr, resp, wbc, pco2, bnd) IS NULL, NULL,
     IF(IFNULL(temp < 36 OR temp > 38, FALSE), 1, 0) + IF(IFNULL(hr > 90, FALSE), 1, 0)
     + IF(IFNULL(resp > 20, FALSE) OR IFNULL(pco2 < 32, FALSE), 1, 0)
     + IF(IFNULL(wbc < 4, FALSE) OR IFNULL(wbc > 12, FALSE) OR IFNULL(bnd > 10, FALSE), 1, 0)) AS sirs,
  sofa, sapsii,
  (IF(hr IS NULL, 0, 1) + IF(resp IS NULL, 0, 1) + IF(o2sat IS NULL, 0, 1) + IF(temp IS NULL, 0, 1)
   + IF(sbp IS NULL, 0, 1) + IF(gcs IS NULL, 0, 1) + IF(supp_o2 IS NULL, 0, 1)) AS n_inputs_news
FROM pts;

-- AGGREGATE ONLY: coverage and event rates by score availability
SELECT COUNT(*) AS n_days,
       COUNTIF(news IS NOT NULL) AS has_news, COUNTIF(mews IS NOT NULL) AS has_mews,
       COUNTIF(qsofa IS NOT NULL) AS has_qsofa, COUNTIF(sirs IS NOT NULL) AS has_sirs,
       COUNTIF(sofa IS NOT NULL) AS has_sofa, COUNTIF(sapsii IS NOT NULL) AS has_sapsii,
       COUNTIF(n_inputs_news = 7) AS news_all_inputs,
       ROUND(AVG(news), 2) AS mean_news, ROUND(AVG(mews), 2) AS mean_mews,
       ROUND(AVG(qsofa), 2) AS mean_qsofa, ROUND(AVG(sirs), 2) AS mean_sirs,
       ROUND(AVG(sofa), 2) AS mean_sofa, ROUND(AVG(sapsii), 1) AS mean_sapsii
FROM epi_project.ms_v2_clin_scores;
