#!/usr/bin/env python3
"""Read-only audit and exploratory extensions of the completed HOI comparison.
No training, inference, network calls, or patient-level output. Run locally in
an approved MIMIC-IV environment. Review aggregate outputs before sharing.
"""
import argparse, json, os
from pathlib import Path
import numpy as np
import pandas as pd
import logistic_regression_baseline as lr
import predictive_baselines as pb
import compare_predictive_baselines as cb

KEY, ID, Y = lr.KEY, pb.ID, lr.Y
FACTORS = ('age_65_plus','diabetes','ckd','copd','ever_icu')
NONPROB = ('length_of_stay','partial_sofa_lab')


def subgroup_rows(d, scores, masks, sub):
    if sub.hadm_id.duplicated().any() or not sub[list(FACTORS)].isin([0,1]).all().all():
        raise ValueError('Invalid subgroup flags or duplicate admissions')
    g=d[['hadm_id']].merge(sub[['hadm_id',*FACTORS]],on='hadm_id',how='left',validate='many_to_one')
    if g[list(FACTORS)].isna().any().any(): raise ValueError('Missing subgroup flags')
    y=d[Y].to_numpy(int); ids=d.subject_id.to_numpy(); rows=[]
    for cohort,mask in masks.items():
        for factor in FACTORS:
            for level in (0,1):
                m=mask & g[factor].eq(level).to_numpy(); z=y[m]
                for name,v in scores.items():
                    if cohort=='matched_18' and name=='partial_sofa_lab': continue
                    rows.append(dict(cohort=cohort,model=name,subgroup=factor,level=level,n_days=int(m.sum()),n_patients=len(np.unique(ids[m])),positives=int(z.sum()),prevalence=float(z.mean()) if len(z) else np.nan,few_positive_events=int(z.sum())<10,**cb.score_metrics(z,v[m])))
    return rows


def calibration_rows(d,scores,masks):
    y=d[Y].to_numpy(int); rows=[]; bins=[]
    for cohort,mask in masks.items():
        z=y[mask]; prev=float(z.mean()); ref=prev*(1-prev)
        for name,v in scores.items():
            if name in NONPROB: continue
            p=v[mask]
            if not np.isfinite(p).all() or not ((p>=0)&(p<=1)).all(): raise ValueError('Invalid probability-like score')
            brier=float(np.mean((p-z)**2)); clipped=np.clip(p,1e-15,1-1e-15)
            rows.append(dict(cohort=cohort,model=name,n_days=len(z),positives=int(z.sum()),prevalence=prev,mean_score=float(p.mean()),brier=brier,prevalence_reference_brier=ref,brier_skill_vs_descriptive_prevalence=1-brier/ref if ref else np.nan,log_loss=float(-np.mean(z*np.log(clipped)+(1-z)*np.log1p(-clipped)))))
            # Fixed bins, explicitly include probability 1 in the final bin.
            edges=np.array([0,.005,.01,.02,.05,.1,.25,.5,1.])
            group=np.minimum(np.searchsorted(edges,p,side='right')-1,len(edges)-2)
            for j in range(len(edges)-1):
                q=group==j
                if q.any(): bins.append(dict(cohort=cohort,model=name,bin_lower=edges[j],bin_upper=edges[j+1],n_days=int(q.sum()),positives=int(z[q].sum()),mean_score=float(p[q].mean()),observed_rate=float(z[q].mean())))
    return rows,bins


def temporal_rows(d,scores,masks,raw):
    # Use actual daily measurements, not forward-filled features. Only adjacent
    # eligible cutoffs from the same admission; never bridge missing days.
    raw=raw[KEY+list(lr.LABS)].copy(); lr.normalize_keys(raw,'raw labs')
    j=d[KEY].merge(raw,on=KEY,how='left',validate='one_to_one',indicator=True)
    if not j['_merge'].eq('both').all(): raise ValueError('Missing raw laboratory rows')
    labs=j[list(lr.LABS)].apply(pd.to_numeric,errors='raise').to_numpy(float)
    if np.isinf(labs).any() or (labs[np.isfinite(labs)]<0).any(): raise ValueError('Invalid raw labs')
    adjacent=d.hadm_id.eq(d.hadm_id.shift()) & d.subject_id.eq(d.subject_id.shift()) & d.cutoff.diff().eq(pd.Timedelta(days=1)) & d.hospital_day.diff().eq(1)
    cur=np.flatnonzero(adjacent.to_numpy()); prev=cur-1
    a,b=labs[prev],labs[cur]; ma,mb=np.isfinite(a),np.isfinite(b); shared=ma&mb
    comp=(ma==mb).all(axis=1)&(shared.sum(axis=1)>=2)
    scale=np.maximum(abs(a),abs(b)); rel=np.divide(abs(a-b),scale,out=np.zeros_like(a),where=shared&(scale>0)); mx=rel.max(axis=1)
    strata={'all_pairs':np.ones(len(cur),bool),'stable_10pct':comp&(mx<=.1+1e-12),'changed_10pct':comp&(mx>.1+1e-12),'stable_20pct':comp&(mx<=.2+1e-12),'no_current_selected_labs':~mb.any(axis=1),'stable_10pct_both_negative':comp&(mx<=.1+1e-12)&d[Y].to_numpy()[prev].__eq__(0)&d[Y].to_numpy()[cur].__eq__(0)}
    rows=[]
    for cohort,mask in masks.items():
        valid=mask[cur]&mask[prev]
        for stratum,sm in strata.items():
            q=valid&sm; i,k=prev[q],cur[q]
            for name,v in scores.items():
                if name in NONPROB: continue
                delta=abs(v[k]-v[i]); row=dict(cohort=cohort,stratum=stratum,model=name,n_pairs=len(i),n_patients=d.subject_id.iloc[k].nunique(),current_positives=int(d[Y].iloc[k].sum()),mean_absolute_score_change=float(delta.mean()) if len(i) else np.nan,median_absolute_score_change=float(np.median(delta)) if len(i) else np.nan)
                for th in (.01,.02,.05,.5): row['switch_rate_'+str(th)]=float(np.mean((v[i]>=th)!=(v[k]>=th))) if len(i) else np.nan
                rows.append(row)
    return rows


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input-dir',type=Path,default=Path('cleaned_labeled_sql')); ap.add_argument('--targets',type=Path,default=Path('patient_histories/prediction_targets.csv')); ap.add_argument('--logistic-dir',type=Path,default=Path('evaluation_logistic_regression')); ap.add_argument('--baselines-dir',type=Path,default=Path('evaluation_predictive_baselines')); ap.add_argument('--clinical',type=Path,default=Path('evaluation_clinical_score_gemma31b/clinical_score_predictions.csv')); ap.add_argument('--llama-root',type=Path,default=Path('.')); ap.add_argument('--gemma-root',type=Path,default=Path('.')); ap.add_argument('--comparison-dir',type=Path,required=True); ap.add_argument('--out',type=Path,default=Path('evaluation_extended_audit')); a=ap.parse_args()
    os.umask(0o077)
    if a.out.exists() and (not a.out.is_dir() or any(a.out.iterdir())): ap.error('Choose a fresh output directory')
    print('Checking existing cohorts, labels, folds and LLM predictions...',flush=True)
    cfg=json.loads((a.logistic_dir/'logistic_config.json').read_text()); bc=json.loads((a.baselines_dir/'run_config.json').read_text()); d,_=lr.load_data(a.input_dir); folds=pb.make_folds(d,int(cfg['folds']),int(cfg['seed']))
    if bc['input_sha256']!={f:pb.sha(a.input_dir/f) for f in ('patient_daily.csv','infection_labels.csv')} or bc['logistic_predictions_sha256']!=pb.sha(a.logistic_dir/'logistic_predictions.csv'): raise ValueError('New baseline input or LR predictions changed.')
    t=pd.read_csv(a.targets); lr.normalize_keys(t,'targets'); lr.require(t,ID,'targets')
    e=t[t[lr.FOLLOW].eq(1)|t[Y].eq(1)][ID]
    chk=d[ID].merge(e,on=KEY,how='outer',validate='one_to_one',indicator=True,suffixes=('','_t'))
    if not chk['_merge'].eq('both').all() or any(not chk[k].eq(chk[k+'_t']).all() for k in ID if k not in KEY): raise ValueError('Targets differ from baseline cohort.')
    s={'logistic_regression':cb.baseline_series(a.logistic_dir/'logistic_predictions.csv',d,folds,lr.SCORE)}
    for m in pb.MODELS: s[m]=cb.baseline_series(a.baselines_dir/m/'predictions.csv',d,folds,'risk_score' if m=='length_of_stay' else lr.SCORE)
    config_by_llm={}
    for label,root,suffix,model in [('llama',a.llama_root,'3b','llama3.2:3b'),('gemma',a.gemma_root,'gemma31b','google/gemma-4-31B-it')]:
        dirs=[root/f'predictions_{m}_{suffix}' for m in ('baseline','mem0','letta','optmem')]
        found,configs=cb.llm_scores(d,dirs,a.targets,model); s.update({label+'_'+k:v for k,v in found.items()}); config_by_llm[label]=configs
    c=pd.read_csv(a.clinical); lr.normalize_keys(c,'partial SOFA'); lr.require(c,ID+['clinical_score'],'partial SOFA'); cj=t[ID].merge(c[ID+['clinical_score']],on=KEY,how='outer',validate='one_to_one',indicator=True,suffixes=('','_c'))
    if not cj['_merge'].eq('both').all() or any(not cj[k].eq(cj[k+'_c']).all() for k in ID if k not in KEY): raise ValueError('Partial SOFA keys or labels differ.')
    v=pd.to_numeric(cj.clinical_score,errors='raise'); good=v.dropna();
    if not np.isfinite(good).all() or not good.between(0,8).all() or not (good%1==0).all(): raise ValueError('Invalid partial SOFA.')
    s['partial_sofa_lab']=cj.set_index(KEY).clinical_score.reindex(pd.MultiIndex.from_frame(d[KEY])).to_numpy(float)
    masks={'matched_18':np.logical_and.reduce([np.isfinite(v) for k,v in s.items() if k!='partial_sofa_lab']),'matched_19':np.logical_and.reduce([np.isfinite(v) for v in s.values()])}
    y=d[Y].to_numpy(int); ids=d.subject_id.to_numpy(); audit=[]; coverage=[]; fold_rows=[]; checks=[]
    # Verify original source/config fingerprints where recorded. Existing LLM
    # evaluator checks context hashes/settings; exact Gemma weight SHA is unknown.
    for key,path in [('script_sha256',Path(pb.__file__)),('logistic_script_sha256',Path(lr.__file__))]:
        if bc.get(key)!=pb.sha(path): raise ValueError('Baseline source fingerprint changed: '+key)
    if list(bc.get('features',[]))!=list(lr.FEATURES): raise ValueError('Feature allowlist changed')
    if d.assign(fold=folds).groupby('subject_id').fold.nunique().max()!=1: raise ValueError('Patient crosses held-out folds')
    checks += ['Input and source hashes match saved baseline run configuration','Held-out patient folds, target keys and labels agree','LLM original predictions and clinical score keys validated']
    # Verify every saved fold against the combined prediction file.
    for name in pb.MODELS:
        for k in range(1,int(cfg['folds'])+1):
            m=folds==k; test=d.loc[m].reset_index(drop=True); score='risk_score' if name=='length_of_stay' else lr.SCORE
            q=pb.check_predictions(test,pd.read_csv(a.baselines_dir/name/f'fold_{k}.csv'),np.full(m.sum(),k),score)
            v=q.set_index(KEY)[score].reindex(pd.MultiIndex.from_frame(test[KEY])).to_numpy(float)
            if not np.allclose(v,s[name][m],rtol=1e-10,atol=1e-12): raise ValueError('Fold and exported scores differ: '+name)
    checks.append('Every new baseline fold export matches its combined predictions')
    for name,v in s.items():
        good=np.isfinite(v); coverage.append(dict(model=name,eligible_days=len(y),scored_days=int(good.sum()),missing_days=int((~good).sum()),positive_scored=int(y[good].sum()),positive_missing=int(y[~good].sum())))
    for cohort,mask in masks.items():
        for name,v in s.items():
            if cohort=='matched_18' and name=='partial_sofa_lab': continue
            audit.append(dict(cohort=cohort,model=name,n_days=int(mask.sum()),n_patients=len(np.unique(ids[mask])),positives=int(y[mask].sum()),prevalence=float(y[mask].mean()),**cb.score_metrics(y[mask],v[mask])))
    observed=pd.DataFrame(audit); saved=pd.read_csv(a.comparison_dir/'matched_metrics.csv'); keys=['cohort','model']
    cols=['n_days','n_patients','positives','prevalence','auroc','auprc_average_precision']
    q=observed.merge(saved,on=keys,how='outer',validate='one_to_one',indicator=True,suffixes=('_new','_saved'))
    if not q['_merge'].eq('both').all() or any(not np.allclose(q[c+'_new'],q[c+'_saved'],rtol=1e-9,atol=1e-12,equal_nan=True) for c in cols): raise ValueError('Reconstructed matched metrics differ from saved comparison')
    old_cfg=json.loads((a.comparison_dir/'comparison_config.json').read_text())
    for label,configs in config_by_llm.items():
        if any(configs[0].get(k)!=old_cfg['model_identity'][label].get(k) for k in ('llm_model','model_digest','num_ctx','model_identity')): raise ValueError('Comparison model identity changed')
    checks.append('Both matched cohorts and all 37 metric rows reproduced; model identities agree')
    for k in range(1,int(cfg['folds'])+1):
        m=folds==k; z=y[m]
        for name in ('gru','logistic_regression','feedforward_nn'):
            v=s[name][m]; fold_rows.append(dict(model=name,fold=k,n_days=int(m.sum()),n_patients=len(np.unique(ids[m])),positives=int(z.sum()),prevalence=float(z.mean()),mean_score=float(v.mean()),mean_positive_score=float(v[z==1].mean()) if z.sum() else np.nan,mean_negative_score=float(v[z==0].mean()) if (z==0).any() else np.nan,score_sd=float(v.std()),**cb.score_metrics(z,v)))
    print('Audit passed. Computing subgroup, temporal and calibration summaries...',flush=True)
    sub=subgroup_rows(d,s,masks,pd.read_csv(a.input_dir/'subgroups.csv')); cal,bins=calibration_rows(d,s,masks); temp=temporal_rows(d,s,masks,pd.read_csv(a.input_dir/'patient_daily.csv'))
    a.out.mkdir(parents=True,exist_ok=True)
    for name,rows in [('reproduced_matched_metrics',audit),('coverage_audit',coverage),('gru_fold_diagnostics',fold_rows),('subgroup_metrics',sub),('calibration_metrics',cal),('calibration_bins',bins),('temporal_metrics',temp)]: pb.write_csv(pd.DataFrame(rows),a.out/(name+'.csv'))
    pb.write_json(dict(status='PASS',checks=checks,comparison_dir=str(a.comparison_dir),notes=['Audit of artifacts, not proof of absence of upstream timestamp leakage or exact weight identity. Review original extraction and training code separately.','Subgroup metrics descriptive; retrospective ever_icu and diagnosis flags are evaluation strata, not predictors. Few-event strata flagged.','Probability-score calibration descriptive; LOS and partial SOFA are excluded. Prevalence reference uses evaluation prevalence, not a deployable model. No recalibration fitted.','Temporal metrics are uncalibrated probability-score changes, not clinical benefit. LOS and partial SOFA excluded because scales differ. No inference of significance.','GRU fold diagnostics use held-out outputs descriptively. Do not choose hyperparameters from these scores; use inner training folds.','No new bootstrap intervals or multiplicity corrections computed in this script. Review small aggregate counts before sharing.']),a.out/'audit_summary.json')
    print('SUCCESS: audit and exploratory extensions completed:',a.out,flush=True)

if __name__=='__main__': main()
