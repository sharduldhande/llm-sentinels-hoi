"""Local DuckDB port of hoi_labels_table_mimic4.sql (MIMIC-IV v3.1).
Preserves the supplied SQL's first suspected episode, date fallback, medication
patterns, subgroup definitions and midnight labels. Not a validated clinical label.
Run only in an approved local MIMIC environment. No cloud calls.
"""
import argparse
import json
import tempfile
from pathlib import Path

# Explicit types avoid CSV inference errors, especially leading zeros in ICD codes.
TABLES = {
    'admissions': ('hosp', {'subject_id':'BIGINT','hadm_id':'BIGINT','admittime':'TIMESTAMP','dischtime':'TIMESTAMP'}),
    'patients': ('hosp', {'subject_id':'BIGINT','anchor_age':'INTEGER','anchor_year':'INTEGER'}),
    'prescriptions': ('hosp', {'hadm_id':'BIGINT','starttime':'TIMESTAMP','drug':'VARCHAR','route':'VARCHAR'}),
    'microbiologyevents': ('hosp', {'subject_id':'BIGINT','charttime':'TIMESTAMP','chartdate':'DATE','org_name':'VARCHAR','spec_type_desc':'VARCHAR'}),
    'diagnoses_icd': ('hosp', {'hadm_id':'BIGINT','icd_version':'INTEGER','icd_code':'VARCHAR'}),
    'icustays': ('icu', {'hadm_id':'BIGINT'}),
}
EXPECTED = dict(n_adm=142689, n_confirmed=6517, n_suspected=16410,
                n_days=1022478, n_pos_days=6517, n_adm_multi_pos=0)

ADMISSION_SQL = """
CREATE OR REPLACE TABLE hoi_admissions_mimic4 AS
WITH adm AS (
  SELECT a.subject_id, a.hadm_id, a.admittime, a.dischtime,
         p.anchor_age + (EXTRACT(YEAR FROM a.admittime) - p.anchor_year) AS age,
         date_sub('minute', a.admittime, a.dischtime) / 1440.0 AS los_days
  FROM admissions a
  JOIN patients p USING (subject_id)
),

abx AS (
  SELECT DISTINCT hadm_id, starttime AS abx_time
  FROM prescriptions
  WHERE hadm_id IS NOT NULL AND starttime IS NOT NULL
    AND regexp_matches(LOWER(drug),
      'amikacin|amoxicill|ampicill|augmentin|azithromycin|aztreonam|bactrim|cefazolin|cefoxitin|ceftazidime|cefepime|cefotetan|cefotaxime|ceftaroline|cefpodoxime|ceftriaxone|cefuroxime|cephalexin|cefdinir|cefadroxil|ciprofloxacin|cipro|clarithromycin|clindamycin|daptomycin|dicloxacillin|doxycycline|ertapenem|erythromycin|gentamicin|imipenem|levofloxacin|linezolid|meropenem|metronidazole|minocycline|moxifloxacin|nafcillin|nitrofurantoin|oxacillin|penicillin|piperacillin|zosyn|rifampin|sulfamethoxazole|trimethoprim|tigecycline|tobramycin|unasyn|vancomycin')
    AND NOT regexp_matches(LOWER(drug), 'cream|ointment|oint|gel|drops|ophth|otic|lotion|desensitization|topical')
    AND (route IS NULL OR UPPER(route) NOT IN ('OU','OS','OD','AU','AS','AD','TP','EAR','EYE'))
),

cx AS (
  SELECT DISTINCT a.hadm_id,
         COALESCE(m.charttime, CAST(m.chartdate AS TIMESTAMP)) AS cx_time
  FROM microbiologyevents m
  JOIN adm a
    ON m.subject_id = a.subject_id
   AND COALESCE(m.charttime, CAST(m.chartdate AS TIMESTAMP))
       BETWEEN (a.admittime - INTERVAL '1 day') AND a.dischtime
),

soi AS (  -- first suspected-infection time per admission
  SELECT abx.hadm_id, MIN(LEAST(abx.abx_time, cx.cx_time)) AS soi_time
  FROM abx JOIN cx USING (hadm_id)
  WHERE cx.cx_time BETWEEN (abx.abx_time - INTERVAL '72 hours')
                       AND (abx.abx_time + INTERVAL '24 hours')
  GROUP BY abx.hadm_id
),

conf AS (  -- first episode confirmed: a non-screening culture within +/-24 h of onset grew an organism
  SELECT s.hadm_id, 1 AS confirmed
  FROM soi s
  JOIN adm a USING (hadm_id)
  JOIN microbiologyevents m
    ON m.subject_id = a.subject_id
   AND COALESCE(m.charttime, CAST(m.chartdate AS TIMESTAMP))
       BETWEEN (s.soi_time - INTERVAL '24 hours') AND (s.soi_time + INTERVAL '24 hours')
  WHERE m.org_name IS NOT NULL AND UPPER(m.org_name) NOT LIKE '%CANCELLED%'
    AND NOT regexp_matches(UPPER(IFNULL(m.spec_type_desc, '')), 'SCREEN|SURVEILLANCE|RECTAL SWAB')
  GROUP BY s.hadm_id
),

base AS (
  SELECT a.*, s.soi_time, IFNULL(c.confirmed, 0) AS confirmed,
         date_sub('minute', a.admittime, s.soi_time) / 60.0 AS soi_hours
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
        OR (icd_version = 10 AND regexp_matches(icd_code, '^E(0[89]|1[0-3])')), 1, 0)) AS diabetes,
    MAX(IF((icd_version = 9  AND STARTS_WITH(icd_code, '585'))
        OR (icd_version = 10 AND STARTS_WITH(icd_code, 'N18')), 1, 0)) AS ckd,
    MAX(IF((icd_version = 9  AND regexp_matches(icd_code, '^(491|492|496)'))
        OR (icd_version = 10 AND regexp_matches(icd_code, '^J4[34]')), 1, 0)) AS copd
  FROM diagnoses_icd
  GROUP BY hadm_id
),

icu AS (
  SELECT DISTINCT hadm_id, 1 AS icu
  FROM icustays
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
"""

DAYS_SQL = """
CREATE OR REPLACE TABLE hoi_days_mimic4 AS
SELECT l.subject_id, l.hadm_id,
       d AS cutoff_time,
       date_diff('day', CAST(l.admittime AS DATE), CAST(d AS DATE)) AS day_index,
       IF(l.y_confirmed = 1 AND l.onset_time <= d + INTERVAL '24 hours', 1, 0) AS y
FROM hoi_admissions_mimic4 l
CROSS JOIN LATERAL generate_series(
    date_trunc('day', l.admittime) + INTERVAL '1 day',
    date_trunc('day', l.at_risk_end), INTERVAL '1 day') AS series(d)
WHERE d < l.at_risk_end;

"""

SUMMARY_SQL = """
SELECT (SELECT COUNT(*) FROM hoi_admissions_mimic4) AS n_adm,
       (SELECT COALESCE(SUM(y_confirmed),0) FROM hoi_admissions_mimic4) AS n_confirmed,
       (SELECT COALESCE(SUM(y_suspected),0) FROM hoi_admissions_mimic4) AS n_suspected,
       (SELECT COUNT(*) FROM hoi_days_mimic4) AS n_days,
       (SELECT COALESCE(SUM(y),0) FROM hoi_days_mimic4) AS n_pos_days,
       (SELECT COUNT(*) FROM (SELECT hadm_id FROM hoi_days_mimic4 GROUP BY hadm_id HAVING SUM(y)>1)) AS n_adm_multi_pos
"""


def file_at(root, module, name):
    for suffix in ('.csv.gz', '.csv'):
        p = root / module / (name + suffix)
        if p.is_file():
            return p.resolve()
    raise FileNotFoundError(f'Missing {module}/{name}.csv.gz or .csv under {root}')


def quote(value):
    return "'" + str(value).replace("'", "''") + "'"


def register_sources(con, root):
    for name, (module, columns) in TABLES.items():
        path = file_at(root, module, name)
        projection = ', '.join(f'CAST("{col}" AS {typ}) AS "{col}"' for col, typ in columns.items())
        # Read the compressed file directly. Materialize selected columns once,
        # particularly microbiology, which is queried twice by the original SQL.
        print(f'Reading {module}/{path.name} ...', flush=True)
        con.execute(f"CREATE TABLE {name} AS SELECT {projection} FROM read_csv({quote(path.as_posix())}, header=true, all_varchar=true, delim=',')")


def run(root, out, memory_limit, threads):
    import duckdb
    # Check required files before creating output.
    for name, (module, _) in TABLES.items():
        file_at(root, module, name)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError('Output directory is not empty; choose a fresh --out folder.')
    # Temporary disk-backed DB keeps RAM requirements more predictable. It is
    # removed on normal exit, while CSV results remain in the output folder.
    with tempfile.TemporaryDirectory(prefix='hoi_work_', dir=out) as work:
        con = duckdb.connect(str(Path(work)/'work.duckdb'))
        try:
            con.execute(f'SET memory_limit = {quote(memory_limit)}')
            con.execute(f'SET threads = {int(threads)}')
            con.execute(f'SET temp_directory = {quote((Path(work)/"spill").as_posix())}')
            con.execute('SET preserve_insertion_order = false')
            register_sources(con, root)
            print('Building admission-level labels (first suspected infection) ...', flush=True)
            con.execute(ADMISSION_SQL)
            print('Building daily prediction labels ...', flush=True)
            con.execute(DAYS_SQL)
            cur = con.execute(SUMMARY_SQL)
            summary = dict(zip([c[0] for c in cur.description], cur.fetchone()))
            if summary['n_adm'] == 0:
                raise ValueError('Empty eligible cohort; check source files.')
            if summary['n_adm_multi_pos'] or summary['n_confirmed'] != summary['n_pos_days']:
                raise ValueError(f'Daily label sanity check failed: {summary}')
            for table, order in [('hoi_admissions_mimic4','hadm_id'), ('hoi_days_mimic4','hadm_id, cutoff_time')]:
                dest = (out/f'{table}.csv').resolve()
                con.execute(f'COPY (SELECT * FROM {table} ORDER BY {order}) TO {quote(dest.as_posix())} (HEADER, FORMAT CSV)')
            # Compatibility export only; the updated extractor uses BOTH full tables.
            dest = (out/'eligible_cohort.csv').resolve()
            con.execute(f'COPY (SELECT hadm_id, onset_time AS infection_onset FROM hoi_admissions_mimic4 ORDER BY hadm_id) TO {quote(dest.as_posix())} (HEADER, FORMAT CSV)')
            report = {'observed':summary,'expected_mimic_iv_3_1':EXPECTED,
                      'difference':{k:summary[k]-v for k,v in EXPECTED.items()}}
            (out/'label_summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
            print(json.dumps(report, indent=2), flush=True)
            if summary != EXPECTED:
                print('NOTE: Counts differ from partner reference. Verify MIMIC version and SQL parity before modeling.', flush=True)
        finally:
            con.close()
    print(f'Finished. Output: {out.resolve()}', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=Path('data'))
    ap.add_argument('--out', type=Path, default=Path('infection_cohort_sql'))
    ap.add_argument('--memory-limit', default='2GB', help='DuckDB memory target, e.g. 1GB or 4GB')
    ap.add_argument('--threads', type=int, default=2)
    args = ap.parse_args()
    if args.threads < 1:
        ap.error('--threads must be >= 1')
    run(args.root, args.out, args.memory_limit, args.threads)


if __name__ == '__main__':
    main()