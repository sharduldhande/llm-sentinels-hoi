#!/usr/bin/env python3
"""Fixed-cohort, fixed-prediction sensitivity analysis under earliest qualifying onset.
Run next to paired_cross_model.py in an approved MIMIC-IV environment.
No network or inference. Restricted daily labels stay local; share only reviewed aggregates.
"""
import argparse
import importlib.util
import json
import os
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from paired_cross_model import (KEY, Y, F, MODES, POLICIES, normalize, require,
                                strict_join, primary, states, audit_gate, rank,
                                bootstrap_rank, cart_audit)

K = KEY + ['cutoff']
DAY = pd.Timedelta(days=1)


def candidates(a):
    """Use the same SQL filters and retained-cohort restriction as the completed audit."""
    import duckdb
    spec = importlib.util.spec_from_file_location('original_label_script', a.original_script)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    sql = m.ADMISSION_SQL
    abx = 'abx AS (' + sql.split('abx AS (', 1)[1].split('\nsoi AS (', 1)[0]
    conf = sql.split('conf AS (', 1)[1].split('\nbase AS (', 1)[0]
    where = conf.split('WHERE m.org_name', 1)[1].split('GROUP BY s.hadm_id', 1)[0]
    with tempfile.TemporaryDirectory(prefix='label_sensitivity_', dir=a.out.parent) as work:
        con = duckdb.connect(str(Path(work) / 'work.duckdb'))
        try:
            con.execute(f'SET memory_limit={m.quote(a.memory_limit)}')
            con.execute(f'SET threads={int(a.threads)}')
            con.execute(f"SET temp_directory={m.quote(str(Path(work)/'spill'))}")
            con.execute(f"CREATE TABLE selected AS SELECT DISTINCT CAST(hadm_id AS BIGINT) hadm_id,CAST(subject_id AS BIGINT) subject_id FROM read_csv_auto({m.quote(str(a.targets.resolve()))})")
            con.execute(f"CREATE TABLE adm AS SELECT s.subject_id,s.hadm_id,CAST(l.admittime AS TIMESTAMP) admittime,CAST(l.dischtime AS TIMESTAMP) dischtime,CAST(l.suspected_time AS TIMESTAMP) suspected_time,CAST(l.onset_time AS TIMESTAMP) onset_time,CAST(l.y_confirmed AS INTEGER) y_confirmed FROM selected s JOIN read_csv_auto({m.quote(str(a.admissions.resolve()))}) l ON s.hadm_id=l.hadm_id AND s.subject_id=l.subject_id")
            require(con.execute('SELECT count(*),count(distinct hadm_id) FROM adm').fetchone() == (1000,1000), 'Retained admission join differs')
            for name in ['prescriptions','microbiologyevents']:
                module, cols = m.TABLES[name]
                path = m.file_at(a.root,module,name)
                projection = ', '.join(f'CAST("{c}" AS {typ}) AS "{c}"' for c,typ in cols.items())
                col = 'hadm_id' if name == 'prescriptions' else 'subject_id'
                print('Reading selected source columns:',name,flush=True)
                con.execute(f"CREATE TABLE {name} AS SELECT {projection} FROM read_csv({m.quote(path.as_posix())},header=true,all_varchar=true,delim=',') WHERE CAST({col} AS BIGINT) IN (SELECT {col} FROM adm)")
            query = '''WITH ''' + abx + '''candidates AS (
              SELECT DISTINCT abx.hadm_id,LEAST(abx.abx_time,cx.cx_time) AS soi_time
              FROM abx JOIN cx USING(hadm_id)
              WHERE cx.cx_time BETWEEN abx.abx_time - INTERVAL '72 hours' AND abx.abx_time + INTERVAL '24 hours'
            ), qualifying AS (
              SELECT s.hadm_id,MIN(s.soi_time) AS alternate_onset
              FROM candidates s JOIN adm a USING(hadm_id)
              JOIN microbiologyevents m ON m.subject_id=a.subject_id
                AND COALESCE(m.charttime,CAST(m.chartdate AS TIMESTAMP)) BETWEEN s.soi_time-INTERVAL '24 hours' AND s.soi_time+INTERVAL '24 hours'
              WHERE m.org_name''' + where + '''
                AND date_sub('minute',a.admittime,s.soi_time)>=2880 AND s.soi_time<a.dischtime
              GROUP BY s.hadm_id
            ) SELECT a.*,q.alternate_onset FROM adm a LEFT JOIN qualifying q USING(hadm_id) ORDER BY a.hadm_id'''
            return con.execute(query).fetchdf()
        finally:
            con.close()


def daily(adm, onset_col):
    """Reconstruct original DAYS_SQL and extract_mimic follow-up rule exactly."""
    rows = []
    for r in adm.itertuples(index=False):
        start, discharge, onset = r.admittime, r.dischtime, getattr(r,onset_col)
        require(pd.notna(start) and pd.notna(discharge) and start < discharge, 'Invalid admission times')
        if pd.notna(onset):
            require(start < onset < discharge, 'Onset outside admission')
        end = onset if pd.notna(onset) else discharge
        first = start.normalize() + DAY
        for cutoff in pd.date_range(first, end, freq='D', inclusive='left'):
            if cutoff >= end:
                continue
            y = int(pd.notna(onset) and onset <= cutoff + DAY)
            f = int(cutoff + DAY <= discharge or y == 1)
            rows.append(dict(subject_id=r.subject_id, hadm_id=r.hadm_id,
                             hospital_day=(cutoff-start.normalize()).days,
                             cutoff=cutoff, **{Y:y,F:f}))
    return normalize(pd.DataFrame(rows,columns=K+[Y,F])).sort_values(KEY).reset_index(drop=True)


def read_targets(path):
    t = normalize(pd.read_csv(path,usecols=K+[Y,F]))
    require(t[Y].isin([0,1]).all() and t[F].isin([0,1]).all(), 'Nonbinary targets')
    require((t[Y]<=t[F]).all(), 'Positive with invalid followup')
    return t


def assert_targets(t, other, tag):
    z = strict_join(t,other,K,tag)
    require(z[Y+'_x'].eq(z[Y+'_y']).all() and z[F+'_x'].eq(z[F+'_y']).all(), tag+' values differ')


def eligible(t):
    return t[t[F].eq(1)|t[Y].eq(1)].copy()


def contrasts():
    c=[]
    for tag,ref,alt in [('memory_same_window','window3','assessment_window3'),('memory_today','today','assessment'),('prior_score','today','prior_score'),('periodic_vs_daily','assessment','periodic2'),('cart_vs_daily','assessment','cart'),('cart_vs_periodic','periodic2','cart')]:
        l=[('llama_'+alt,1),('llama_'+ref,-1)]
        g=[('gemma_'+alt,1),('gemma_'+ref,-1)]
        c.extend([(tag+'_llama',l),(tag+'_gemma',g),(tag+'_interaction_gemma_minus_llama',g+[(name,-sign) for name,sign in l])])
    return c


def compare(adm,t,scores,n,seed):
    old=daily(adm,'onset_time')
    assert_targets(t,old,'Reconstructed original targets')
    alt=daily(adm,'alternate_onset')
    z=alt.merge(t[K],on=K,how='left',indicator=True,validate='one_to_one')
    require(z._merge.eq('both').all(),'Alternative cutoffs missing in original predictions; stop and review')
    require(alt.groupby('hadm_id')[Y].sum().le(1).all(),'Multiple positives')
    require(int(alt[Y].sum())==int(adm.alternate_onset.notna().sum()),'Candidate onset lacks a positive cutoff')
    eold,ealt=eligible(old),eligible(alt)
    common=eold[K].merge(ealt[K],on=K,validate='one_to_one')
    panels={'original_all_eligible':eold,'alternative_all_eligible':ealt,
            'original_common_eligible':eold.merge(common,on=K,validate='one_to_one'),
            'alternative_common_eligible':ealt.merge(common,on=K,validate='one_to_one')}
    cols=[f'{model}_{mode}' for model in ['llama','gemma'] for mode in MODES+POLICIES]
    metrics=[]; coverage=[]; alt_panel=None
    for tag, labels in panels.items():
        d=labels.merge(scores[K+cols],on=K,how='left',validate='one_to_one')
        require(d[cols].notna().all().all(),'Missing saved predictions')
        require(d[Y].nunique()==2,'Only one outcome class')
        for col in cols:
            model,mode=col.split('_',1)
            au,ap=rank(d[Y],d[col])
            metrics.append(dict(panel=tag,model=model,mode=mode,auroc=au,ap=ap,
                                days=len(d),positives=int(d[Y].sum()),patients=d.subject_id.nunique(),prevalence=d[Y].mean()))
            coverage.append(dict(panel=tag,model=model,mode=mode,expected=len(d),scored=len(d),positive_scored=int(d[Y].sum())))
        if tag=='alternative_all_eligible': alt_panel=d
    print('Computing alternative-label paired patient-cluster ranking contrasts...',flush=True)
    paired=bootstrap_rank(alt_panel,contrasts(),n,seed)
    summary=dict(retained_admissions=int(adm.hadm_id.nunique()),patients=int(adm.subject_id.nunique()),
                 original_positive_admissions=int(adm.onset_time.notna().sum()),alternative_candidate_admissions=int(adm.alternate_onset.notna().sum()),
                 original_attempted_days=len(old),alternative_attempted_days=len(alt),post_onset_cutoffs_removed=len(old)-len(alt),
                 original_eligible_days=len(eold),alternative_eligible_days=len(ealt),original_positive_days=int(eold[Y].sum()),alternative_positive_days=int(ealt[Y].sum()),
                 common_eligible_days=len(common),original_positive_on_common=int(panels['original_common_eligible'][Y].sum()),alternative_positive_on_common=int(panels['alternative_common_eligible'][Y].sum()),
                 scope='Retained admissions only; saved scores and originally fitted CART policies frozen. Alternative onsets are study-specific candidates, not clinical adjudications.',
                 limitations='No cohort expansion, supervised refits or fresh inference; bootstrap conditional on saved scores, exploratory unadjusted intervals.')
    return alt,metrics,coverage,paired,summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg,default in [('root','data'),('original-script','run_infection_sql.py'),('admissions','infection_cohort_sql/hoi_admissions_mimic4.csv'),('targets','patient_histories/prediction_targets.csv'),('gemma-targets','gemma_verification/prediction_targets.csv'),('llama-root','.'),('gemma-root','.'),('llama-cart','evaluation_cart_extension'),('gemma-cart','evaluation_cart_extension_ice')]:
        p.add_argument('--'+arg,type=Path,default=Path(default))
    p.add_argument('--out',type=Path,required=True); p.add_argument('--bootstrap',type=int,default=2000); p.add_argument('--seed',type=int,default=42); p.add_argument('--memory-limit',default='2GB'); p.add_argument('--threads',type=int,default=2)
    a=p.parse_args(); os.umask(0o077)
    require(not a.out.exists(),'Use a fresh output directory'); require(a.bootstrap>0,'Positive bootstrap count required')
    require(a.out.parent.is_dir(),'Output parent does not exist')
    t=read_targets(a.targets); assert_targets(t,read_targets(a.gemma_targets),'Independent Gemma targets')
    require((len(t),t.hadm_id.nunique(),t.subject_id.nunique(),len(eligible(t)),int(t[Y].sum()))==(7202,1000,990,6254,51),'Unexpected original cohort')
    # Reuse the strict loaders from the completed paired analysis.
    d=t[K].copy(); ids=t.set_index('hadm_id').subject_id.to_dict()
    for model,root in [('llama',a.llama_root),('gemma',a.gemma_root)]:
        q=primary(root,model,t); d=d.merge(q[KEY+[f'{model}_{m}' for m in MODES]],on=KEY,validate='one_to_one')
        q=audit_gate(states(root,model,'cart_memory',ids),t,model); d=d.merge(q,on=KEY,validate='one_to_one')
    for policy in POLICIES:
        require(d[f'llama_{policy}_refresh'].eq(d[f'gemma_{policy}_refresh']).all(),'Refresh policies disagree')
    audit=cart_audit(a.llama_cart,a.gemma_cart)
    require(audit['fold_mismatches']==0 and audit['risk_trigger_mismatches']==0 and audit['max_abs_threshold_difference']==0 and audit['max_abs_cart_score_difference']<1e-10,'CART implementation mismatch')
    adm=candidates(a)
    for c in ['admittime','dischtime','onset_time','alternate_onset']:
        adm[c]=pd.to_datetime(adm[c],errors='raise')
    require(adm.y_confirmed.eq(adm.onset_time.notna().astype(int)).all(),'Original onset/status disagreement')
    pos=adm.onset_time.notna(); altpos=adm.alternate_onset.notna()
    require((int(pos.sum()),int(altpos.sum()),int((~pos & altpos).sum()))==(51,67,16),'Candidate counts differ from prior audit; investigate before relabeling')
    require(adm.loc[pos,'onset_time'].eq(adm.loc[pos,'alternate_onset']).all(),'Original positive onset changed')
    alt,metrics,coverage,paired,summary=compare(adm,t,d,a.bootstrap,a.seed)
    summary.update(independent_target_file_verified=True,cart_policy_audit=audit)
    a.out.mkdir(); restricted=a.out/'restricted'; restricted.mkdir()
    alt.to_csv(restricted/'alternative_prediction_targets.csv',index=False)
    pd.DataFrame(metrics).to_csv(a.out/'ranking_metrics.csv',index=False)
    pd.DataFrame(coverage).to_csv(a.out/'coverage.csv',index=False)
    pd.DataFrame(paired).to_csv(a.out/'alternative_paired_contrasts.csv',index=False)
    (a.out/'label_sensitivity_summary.json').write_text(json.dumps(summary,indent=2,default=lambda x:int(x)),encoding='utf-8')
    print('Finished. Share disclosure-reviewed aggregates only; do not share restricted labels.',flush=True)

if __name__=='__main__': main()
