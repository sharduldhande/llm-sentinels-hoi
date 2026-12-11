#!/usr/bin/env python3
"""Read-only sensitivity audit of first-suspected vs earliest qualifying confirmed onset.
Not a validated replacement label or clinical adjudication. Aggregate output only.
Run in approved MIMIC-IV storage, with original run_infection_sql.py and raw source tables.
"""
import argparse, importlib.util, json, os, tempfile
from pathlib import Path
import duckdb

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=Path('data')); p.add_argument('--original-script',type=Path,default=Path('run_infection_sql.py')); p.add_argument('--admissions',type=Path,default=Path('infection_cohort_sql/hoi_admissions_mimic4.csv')); p.add_argument('--targets',type=Path,default=Path('patient_histories/prediction_targets.csv')); p.add_argument('--out',type=Path,required=True); p.add_argument('--memory-limit',default='2GB'); p.add_argument('--threads',type=int,default=2); a=p.parse_args(); os.umask(0o077)
    if a.out.exists(): raise SystemExit('Choose a fresh output JSON path')
    spec=importlib.util.spec_from_file_location('original_label_script',a.original_script); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    # Reuse exact medication and culture filters from the supplied local DuckDB SQL.
    sql=m.ADMISSION_SQL; abx=sql.split('abx AS (',1)[1].split('\nsoi AS (',1)[0]; conf=sql.split('conf AS (',1)[1].split('\nbase AS (',1)[0]; where=conf.split('WHERE m.org_name',1)[1].split('GROUP BY s.hadm_id',1)[0]; abx='abx AS ('+abx
    with tempfile.TemporaryDirectory(prefix='label_audit_',dir=a.out.parent) as work:
        con=duckdb.connect(str(Path(work)/'audit.duckdb'))
        try:
            con.execute(f'SET memory_limit={m.quote(a.memory_limit)}'); con.execute(f'SET threads={int(a.threads)}'); con.execute(f"SET temp_directory={m.quote(str(Path(work)/'spill'))}")
            con.execute(f"CREATE TABLE selected AS SELECT DISTINCT CAST(hadm_id AS BIGINT) hadm_id,CAST(subject_id AS BIGINT) subject_id FROM read_csv_auto({m.quote(str(a.targets.resolve()))})")
            con.execute(f"CREATE TABLE adm AS SELECT s.subject_id,s.hadm_id,CAST(l.admittime AS TIMESTAMP) admittime,CAST(l.dischtime AS TIMESTAMP) dischtime,CAST(l.suspected_time AS TIMESTAMP) suspected_time,CAST(l.onset_time AS TIMESTAMP) onset_time,CAST(l.y_confirmed AS INTEGER) y_confirmed FROM selected s JOIN read_csv_auto({m.quote(str(a.admissions.resolve()))}) l ON s.hadm_id=l.hadm_id AND s.subject_id=l.subject_id")
            n,nu=con.execute('SELECT count(*),count(distinct hadm_id) FROM adm').fetchone(); ns=con.execute('SELECT count(*) FROM selected').fetchone()[0]
            if n!=ns or nu!=ns or ns!=1000: raise ValueError('Original cohort join mismatch')
            for name in ['prescriptions','microbiologyevents']:
                module,cols=m.TABLES[name]; path=m.file_at(a.root,module,name); projection=', '.join(f'CAST("{c}" AS {typ}) AS "{c}"' for c,typ in cols.items()); condition='hadm_id IN (SELECT hadm_id FROM adm)' if name=='prescriptions' else 'subject_id IN (SELECT subject_id FROM adm)'
                print('Reading selected source columns:',name,flush=True); con.execute(f'CREATE TABLE {name} AS SELECT {projection} FROM read_csv({m.quote(path.as_posix())},header=true,all_varchar=true,delim=\',\') WHERE CAST({condition.split()[0]} AS BIGINT) '+condition.split(' ',1)[1])
            query='''WITH '''+abx+'''candidates AS (
              SELECT DISTINCT abx.hadm_id,LEAST(abx.abx_time,cx.cx_time) AS soi_time
              FROM abx JOIN cx USING(hadm_id)
              WHERE cx.cx_time BETWEEN abx.abx_time - INTERVAL '72 hours' AND abx.abx_time + INTERVAL '24 hours'
            ), qualifying AS (
              SELECT s.hadm_id,MIN(s.soi_time) AS alternate_onset
              FROM candidates s JOIN adm a USING(hadm_id)
              JOIN microbiologyevents m ON m.subject_id=a.subject_id
                AND COALESCE(m.charttime,CAST(m.chartdate AS TIMESTAMP)) BETWEEN s.soi_time-INTERVAL '24 hours' AND s.soi_time+INTERVAL '24 hours'
              WHERE m.org_name'''+where+'''
                AND date_sub('minute',a.admittime,s.soi_time)>=2880 AND s.soi_time<a.dischtime
              GROUP BY s.hadm_id
            ) SELECT COUNT(*) AS retained_admissions,
              SUM(CASE WHEN a.y_confirmed=1 THEN 1 ELSE 0 END) AS original_positive_admissions,
              COUNT(q.alternate_onset) AS alternate_candidate_admissions,
              SUM(CASE WHEN a.y_confirmed=0 AND q.alternate_onset IS NOT NULL THEN 1 ELSE 0 END) AS original_negative_with_alternate_candidate,
              SUM(CASE WHEN a.y_confirmed=1 AND q.alternate_onset IS NULL THEN 1 ELSE 0 END) AS original_positive_without_alternate_candidate,
              SUM(CASE WHEN a.y_confirmed=1 AND q.alternate_onset IS NOT NULL AND q.alternate_onset<>a.onset_time THEN 1 ELSE 0 END) AS original_positive_with_changed_candidate_time
              FROM adm a LEFT JOIN qualifying q USING(hadm_id)'''
            cur=con.execute(query); result=dict(zip([c[0] for c in cur.description],cur.fetchone())); result['scope']='retained 1000 admissions only; alternate candidate rule preserves original matching and confirmation filters; no new labels or clinical adjudication'; result['limitation']='does not recover admissions excluded for early suspected infection or change censoring, features, or scores'
        finally: con.close()
    a.out.write_text(json.dumps(result,indent=2)); print('Audit complete. Review aggregate JSON for disclosure compliance.')
if __name__=='__main__': main()
