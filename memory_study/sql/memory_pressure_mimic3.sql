-- Memory-pressure check (MIMIC-III v1.4). AGGREGATE ONLY: paste back the two result tables.
-- Question: at each at-risk midnight cutoff, how much clinical note text exists before it?
-- If most patient-days have far more text than a small context budget, the memory methods
-- have real work to do; if not, budgets will not separate them.
--
-- Needs epi_project.hoi_admissions_mimic3 and epi_project.hoi_days_mimic3
-- (run sql/hoi_labels_table_mimic3.sql first if they are missing).
--
-- Rules used here:
--   * A note is "available" at storetime; if that is missing, at charttime; if only a
--     chartdate exists, at the midnight after that date (conservative).
--   * Notes with iserror = 1 are dropped.
--   * Discharge summaries of the CURRENT admission are dropped (they describe the outcome).
--     Notes from EARLIER admissions are all allowed, discharge summaries included.
--   * Tokens are approximated as characters / 4 (roughly Llama-tokenizer scale for English).
--
-- Scans about 4 GB of noteevents text. Run as a script (the console runs all statements).

CREATE TEMP TABLE notes AS
SELECT n.subject_id, n.hadm_id, TRIM(n.category) AS category,
       COALESCE(n.storetime, n.charttime,
                DATETIME_ADD(DATETIME(CAST(n.chartdate AS DATE)), INTERVAL 1 DAY)) AS avail_time,
       IF(n.storetime IS NULL AND n.charttime IS NULL, 1, 0) AS date_only,
       LENGTH(n.text) / 4 AS tok
FROM `physionet-data.mimiciii_notes.noteevents` n
WHERE IFNULL(CAST(n.iserror AS STRING), '') != '1'
  AND n.subject_id IN (SELECT subject_id FROM epi_project.hoi_admissions_mimic3);

-- Current-admission text before each cutoff, and the part that arrived in the last 24 h
-- (the last-24 h part is roughly what a "no memory, today only" condition would see).
CREATE TEMP TABLE cur AS
SELECT d.hadm_id, d.cutoff_time,
       SUM(n.tok) AS cur_tok,
       SUM(IF(n.avail_time > DATETIME_SUB(d.cutoff_time, INTERVAL 24 HOUR), n.tok, 0)) AS last24_tok
FROM epi_project.hoi_days_mimic3 d
JOIN notes n
  ON n.hadm_id = d.hadm_id
 AND n.category != 'Discharge summary'
 AND n.avail_time <= d.cutoff_time
GROUP BY d.hadm_id, d.cutoff_time;

-- Text from earlier admissions of the same patient (fixed for the whole admission).
CREATE TEMP TABLE prior AS
SELECT a.hadm_id, SUM(n.tok) AS prior_tok, COUNT(DISTINCT n.hadm_id) AS prior_adm_with_notes
FROM epi_project.hoi_admissions_mimic3 a
JOIN notes n
  ON n.subject_id = a.subject_id
 AND n.avail_time < a.admittime
 AND (n.hadm_id IS NULL OR n.hadm_id != a.hadm_id)
GROUP BY a.hadm_id;

CREATE TEMP TABLE dt AS
SELECT d.hadm_id, d.day_index, d.y,
       IFNULL(c.cur_tok, 0)    AS cur_tok,
       IFNULL(c.last24_tok, 0) AS last24_tok,
       IFNULL(p.prior_tok, 0)  AS prior_tok,
       IFNULL(c.cur_tok, 0) + IFNULL(p.prior_tok, 0) AS all_tok
FROM epi_project.hoi_days_mimic3 d
LEFT JOIN cur c   ON c.hadm_id = d.hadm_id AND c.cutoff_time = d.cutoff_time
LEFT JOIN prior p ON p.hadm_id = d.hadm_id;

-- RESULT 1: token distribution per patient-day, and share of days over each budget.
WITH long AS (
  SELECT y, day_index, m.measure, m.v
  FROM dt, UNNEST([
    STRUCT('1 this admission, before cutoff' AS measure, cur_tok AS v),
    ('2 this admission, last 24 h only', last24_tok),
    ('3 earlier admissions', prior_tok),
    ('4 total available (1 + 3)', all_tok)]) m
),
tagged AS (
  SELECT measure, v, y, g
  FROM long, UNNEST([
    'a all days',
    IF(y = 1, 'b positive days', 'c negative days'),
    CASE WHEN day_index <= 1 THEN 'd day 1'
         WHEN day_index <= 3 THEN 'e days 2-3'
         WHEN day_index <= 7 THEN 'f days 4-7'
         WHEN day_index <= 14 THEN 'g days 8-14'
         ELSE 'h days 15+' END]) g
),
agg AS (
  SELECT measure, g AS grp, COUNT(*) AS n_days, SUM(y) AS n_pos_days,
         ROUND(100 * AVG(IF(v > 0, 1, 0)), 1) AS pct_any_text,
         APPROX_QUANTILES(v, 100) AS q,
         ROUND(100 * AVG(IF(v > 1024, 1, 0)), 1)   AS pct_gt_1k,
         ROUND(100 * AVG(IF(v > 2048, 1, 0)), 1)   AS pct_gt_2k,
         ROUND(100 * AVG(IF(v > 4096, 1, 0)), 1)   AS pct_gt_4k,
         ROUND(100 * AVG(IF(v > 8192, 1, 0)), 1)   AS pct_gt_8k,
         ROUND(100 * AVG(IF(v > 16384, 1, 0)), 1)  AS pct_gt_16k,
         ROUND(100 * AVG(IF(v > 32768, 1, 0)), 1)  AS pct_gt_32k,
         ROUND(100 * AVG(IF(v > 131072, 1, 0)), 1) AS pct_gt_128k
  FROM tagged
  GROUP BY measure, grp
)
SELECT measure, grp, n_days, n_pos_days, pct_any_text,
       CAST(q[OFFSET(10)] AS INT64) AS p10, CAST(q[OFFSET(25)] AS INT64) AS p25,
       CAST(q[OFFSET(50)] AS INT64) AS p50, CAST(q[OFFSET(75)] AS INT64) AS p75,
       CAST(q[OFFSET(90)] AS INT64) AS p90, CAST(q[OFFSET(99)] AS INT64) AS p99,
       pct_gt_1k, pct_gt_2k, pct_gt_4k, pct_gt_8k, pct_gt_16k, pct_gt_32k, pct_gt_128k
FROM agg
ORDER BY measure, grp;

-- RESULT 2: what the current-admission text is made of (cohort admissions, no discharge summaries).
SELECT n.category,
       COUNT(*) AS n_notes,
       COUNT(DISTINCT n.hadm_id) AS n_adm_with_note,
       ROUND(100 * COUNT(DISTINCT n.hadm_id) / (SELECT COUNT(*) FROM epi_project.hoi_admissions_mimic3), 1) AS pct_cohort_adm,
       CAST(APPROX_QUANTILES(n.tok, 2)[OFFSET(1)] AS INT64) AS median_tok_per_note,
       ROUND(100 * SUM(n.tok) / SUM(SUM(n.tok)) OVER (), 1) AS pct_of_all_tokens,
       ROUND(100 * AVG(n.date_only), 1) AS pct_date_only
FROM notes n
JOIN epi_project.hoi_admissions_mimic3 a ON a.hadm_id = n.hadm_id
WHERE n.category != 'Discharge summary'
GROUP BY n.category
ORDER BY pct_of_all_tokens DESC;
