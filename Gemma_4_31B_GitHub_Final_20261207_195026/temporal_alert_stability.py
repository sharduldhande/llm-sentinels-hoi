"""Temporal alert stability on existing MIMIC predictions, aggregate outputs only.
Requires numpy, pandas, scikit-learn, and evaluate_models.py (V2).
Run only in the approved local research environment. No inference or network calls.
"""
import argparse
import json
from pathlib import Path
import tempfile
import time

import numpy as np
import pandas as pd

MODELS = ('full_history', 'sliding_window', 'mem0', 'letta', 'optmem')
LABS = ('wbc','neutrophils_pct','crp','lactate','creatinine','glucose',
        'platelets','hemoglobin','sodium','bicarbonate')
KEY = ['hadm_id','cutoff']
ID = ['subject_id','hadm_id','cutoff','hospital_day']
Y = 'hoi_next_24h'
FOLLOW = 'full_24h_followup'
THRESHOLDS = (0.01,0.02,0.05,0.5)
TOLERANCES = (0.05,0.10,0.20)
REF = 'sliding_window'


def validate(d, cols, name):
    d = d.copy()
    if d.empty or not set(cols).issubset(d.columns):
        raise ValueError(f'{name}: empty file or missing columns {sorted(set(cols)-set(d.columns))}')
    d = d[cols].copy()
    d['cutoff'] = pd.to_datetime(d.cutoff, errors='raise')
    if d.cutoff.isna().any() or not d.cutoff.eq(d.cutoff.dt.normalize()).all():
        raise ValueError(f'{name}: missing or non-midnight cutoff')
    for c in ('subject_id','hadm_id','hospital_day'):
        v = pd.to_numeric(d[c],errors='raise')
        if v.isna().any() or not np.isfinite(v).all() or (v<1).any() or (v%1 !=0).any():
            raise ValueError(f'{name}: invalid {c}')
        d[c] = v.astype('int64')
    if d.duplicated(KEY).any() or d.groupby('hadm_id').subject_id.nunique().gt(1).any():
        raise ValueError(f'{name}: duplicate keys or inconsistent patient/admission mapping')
    return d


def load(args):
    import evaluate_models as ev
    if not hasattr(ev,'global_cohort'):
        raise ValueError('Use evaluate_models_v2.py renamed to evaluate_models.py')
    d = validate(pd.read_csv(args.input_dir/'patient_daily.csv'),ID+list(LABS),'patient_daily.csv')
    t = validate(pd.read_csv(args.targets),ID+[Y,FOLLOW],'prediction targets')
    if not t[Y].isin([0,1]).all() or not t[FOLLOW].isin([0,1]).all() or ((t[Y]==1)&(t[FOLLOW]!=1)).any():
        raise ValueError('Invalid targets or follow-up flags')
    t = t.sort_values(KEY)
    if t.groupby('hadm_id')[Y].sum().gt(1).any() or (t[Y].eq(1)&t.hadm_id.eq(t.hadm_id.shift(-1))).any():
        raise ValueError('Positive infection target must be the last cutoff of an admission')
    # Check extraction labels as well as the prediction targets.
    lab_labels = pd.read_csv(args.input_dir/'infection_labels.csv')
    if not set(KEY+[Y,FOLLOW]).issubset(lab_labels.columns):
        raise ValueError('Missing extraction label columns')
    lab_labels = lab_labels[KEY+[Y,FOLLOW]].copy()
    lab_labels['cutoff'] = pd.to_datetime(lab_labels.cutoff,errors='raise')
    chk = t.merge(lab_labels,on=KEY,how='outer',validate='one_to_one',indicator=True,suffixes=('','_extract'))
    if not chk['_merge'].eq('both').all() or any(not chk[c].eq(chk[c+'_extract']).all() for c in (Y,FOLLOW)):
        raise ValueError('Extraction labels and targets differ')
    d = d.merge(t,on=KEY,how='outer',validate='one_to_one',indicator=True,suffixes=('','_target'))
    if not d['_merge'].eq('both').all() or any(not d[c].eq(d[c+'_target']).all() for c in ('subject_id','hospital_day')):
        raise ValueError('Daily lab rows and targets differ')
    d = d.drop(columns=['_merge','subject_id_target','hospital_day_target']).sort_values(KEY).reset_index(drop=True)
    for c in LABS:
        d[c] = pd.to_numeric(d[c],errors='raise')
        if not np.isfinite(d[c].dropna()).all() or (d[c].dropna()<0).any():
            raise ValueError(f'Invalid lab values: {c}')
    p, configs, warnings = ev.load_inputs(args.predictions_dir,args.targets,False)
    if warnings:
        raise ValueError('Incomplete prediction runs: '+'; '.join(warnings))
    if configs[0]['llm_model'] != args.llm_model:
        raise ValueError(f'Expected original {args.llm_model} predictions')
    if not p.input_variant.eq('original').all() or not p.repeat_index.eq(1).all() or set(p.memory_model)!=set(MODELS):
        raise ValueError('Use only the four original prediction directories (five architectures)')
    if 'hospital_day' not in p:
        raise ValueError('Predictions lack hospital_day')
    keys = set(d[KEY].itertuples(index=False,name=None))
    idx = pd.MultiIndex.from_frame(d[KEY])
    for model,g in p.groupby('memory_model'):
        if len(g)!=len(d) or set(g[KEY].itertuples(index=False,name=None))!=keys:
            raise ValueError(f'{model}: attempted cohort differs from targets')
        d[model] = g.set_index(KEY).infection_probability.reindex(idx).to_numpy(dtype=float)
    return d,configs[0]


def make_pairs(d):
    """Form actual adjacent cutoffs BEFORE filtering eligibility/coverage."""
    d = d.sort_values(KEY).reset_index(drop=True)
    same = d.hadm_id.eq(d.hadm_id.shift()) & d.subject_id.eq(d.subject_id.shift())
    consecutive = same & d.cutoff.diff().eq(pd.Timedelta(days=1)) & d.hospital_day.diff().eq(1)
    eligible = d[FOLLOW].eq(1) | d[Y].eq(1)
    row = np.flatnonzero(consecutive.to_numpy())
    prev = row-1
    both_eligible = eligible.to_numpy()[row]&eligible.to_numpy()[prev]
    a = d[list(LABS)].to_numpy(dtype=float)[prev]
    b = d[list(LABS)].to_numpy(dtype=float)[row]
    ma,mb = np.isfinite(a),np.isfinite(b)
    shared = ma&mb
    same_panel = (ma==mb).all(axis=1)
    comparable = same_panel & (shared.sum(axis=1)>=2)
    # Symmetric relative difference, 0 for 0 vs 0; missing values are not zeros.
    scale = np.maximum(np.abs(a),np.abs(b))
    rel = np.divide(np.abs(a-b),scale,out=np.zeros_like(a),where=shared&(scale>0))
    max_rel = np.max(rel,axis=1)
    pairs = pd.DataFrame({'subject_id':d.subject_id.to_numpy()[row], 'hadm_id':d.hadm_id.to_numpy()[row],
                          'eligible':both_eligible,'previous_positive':d[Y].to_numpy()[prev],
                          'current_positive':d[Y].to_numpy()[row], 'n_shared_labs':shared.sum(axis=1),
                          'same_panel':same_panel,'comparable':comparable,
                          'no_current_labs':~mb.any(axis=1),'no_previous_labs':~ma.any(axis=1),
                          'max_relative_change':np.where(comparable,max_rel,np.nan)})
    for model in MODELS:
        s=d[model].to_numpy(dtype=float)
        pairs[model+'_previous']=s[prev]
        pairs[model+'_current']=s[row]
        pairs[model+'_success']=np.isfinite(s[prev])&np.isfinite(s[row])
    pairs['matched']=pairs['eligible'] & pairs[[m+'_success' for m in MODELS]].all(axis=1)
    return pairs


def describe(p,mask):
    q=p.loc[mask]
    return {'n_pairs':len(q),'n_patients':q.subject_id.nunique(),'n_admissions':q.hadm_id.nunique(),
            'current_positive_pairs':int(q.current_positive.sum()),'previous_positive_pairs':int(q.previous_positive.sum())}


def strata(p):
    comp=p.comparable.to_numpy()
    no=p.no_current_labs.to_numpy()
    neg=(p.previous_positive.eq(0)&p.current_positive.eq(0)).to_numpy()
    ret={'all_pairs':np.ones(len(p),dtype=bool),'comparable_panels':comp,
         'no_new_selected_labs':no,'no_selected_labs_both_days':no&p.no_previous_labs.to_numpy(),
         'no_current_labs_previous_observed':no&~p.no_previous_labs.to_numpy(),
         'other_not_comparable':~comp&~no}
    for tol in TOLERANCES:
        k=str(round(tol*100))+'pct'
        stable=comp&(p.max_relative_change.to_numpy()<=tol+1e-12)
        changed=comp&~stable
        ret['stable_'+k]=stable
        ret['changed_'+k]=changed
        if tol==0.10:
            ret['stable_10pct_both_negative']=stable&neg
            ret['changed_10pct_both_negative']=changed&neg
    return ret


class ClusterBootstrap:
    """Same patient weights for all strata and architectures."""
    def __init__(self,ids,n,seed):
        patients,self.codes=np.unique(ids,return_inverse=True)
        self.n=n
        self.k=len(patients)
        self.weights=(np.random.default_rng(seed).multinomial(self.k,np.full(self.k,1/self.k),size=n)
                      if self.k else np.zeros((n,0),dtype=int))

    def sums(self,mask,x):
        b=np.bincount(self.codes[mask],weights=np.asarray(x,dtype=float)[mask],minlength=self.k)
        return b.sum(),np.einsum('ij,j->i',self.weights,b,dtype=float)

    def ratio(self,mask,x,den):
        a,ar=self.sums(mask,x)
        b,br=self.sums(mask,den)
        return (float(a/b) if b else np.nan,
                np.divide(ar,br,out=np.full(self.n,np.nan),where=br>0))

    def interval(self,estimate,reps,n_patients):
        valid=np.asarray(reps)[np.isfinite(reps)]
        adequate=n_patients>=10 and len(valid)>=max(20,int(np.ceil(.90*self.n)))
        lo,hi=np.quantile(valid,[.025,.975]) if adequate else (np.nan,np.nan)
        return {'estimate':estimate,'ci_lower':lo,'ci_upper':hi,'bootstrap_valid':len(valid),
                'bootstrap_requested':self.n,'low_patient_count':n_patients<10}


def model_metrics(p,model):
    a=p[model+'_previous'].to_numpy(dtype=float)
    b=p[model+'_current'].to_numpy(dtype=float)
    one=np.ones(len(p))
    yield ('mean_absolute_probability_change',None),np.abs(b-a),one
    yield ('mean_signed_probability_change',None),b-a,one
    yield ('exact_score_agreement',None),a==b,one
    for t in THRESHOLDS:
        before=a>=t; after=b>=t
        yield ('alert_switch_rate',t),before!=after,one
        yield ('alert_onset_rate',t),~before&after,one
        yield ('alert_clearance_rate',t),before&~after,one
        yield ('either_day_alert_rate',t),before|after,one
        yield ('switch_given_either_day_alert',t),before!=after,before|after


def analyze(p,n,seed):
    sm=strata(p)
    eligible=p.eligible.to_numpy(); matched=p.matched.to_numpy()
    if not matched.any():
        raise ValueError('No globally matched eligible consecutive-day pairs')
    # Match the five architectures at both endpoints, not across perturbations.
    pair_coverage=[{'cohort':'all_consecutive',**describe(p,np.ones(len(p),dtype=bool))},
                   {'cohort':'both_endpoints_eligible',**describe(p,eligible)}]
    for model in MODELS:
        pair_coverage.append({'cohort':model+'_both_successful',**describe(p,eligible&p[model+'_success'].to_numpy())})
    pair_coverage.append({'cohort':'all_five_both_successful',**describe(p,matched)})
    stratum_coverage=[]
    for name,mask in sm.items():
        for cohort,base in [('eligible',eligible),('matched',matched)]:
            stratum_coverage.append({'cohort':cohort,'stratum':name,**describe(p,base&mask)})
    p=p.loc[matched].reset_index(drop=True)
    sm=strata(p)
    boot=ClusterBootstrap(p.subject_id.to_numpy(),n,seed)
    rows=[]; paired=[]; differences=[]; estimates={}
    for name,mask in sm.items():
        info=describe(p,mask)
        for model in MODELS:
            for key,num,den in model_metrics(p,model):
                metric,t=key
                pt,reps=boot.ratio(mask,num,den)
                den_patients=p.loc[mask & (np.asarray(den)>0),'subject_id'].nunique()
                result=boot.interval(pt,reps,den_patients)
                rows.append({'stratum':name,'memory_model':model,'metric':metric,'threshold':t,
                             **info,'metric_denominator_pairs':int(np.asarray(den)[mask].sum()),
                             'metric_denominator_patients':den_patients,**result})
                if metric in ('mean_absolute_probability_change','alert_switch_rate'):
                    estimates[(name,model,key)]=(pt,reps)
    for name,mask in sm.items():
        info=describe(p,mask)
        for model in MODELS:
            if model==REF: continue
            for key in [('mean_absolute_probability_change',None)]+[('alert_switch_rate',t) for t in THRESHOLDS]:
                a,ar=estimates[(name,REF,key)]; b,br=estimates[(name,model,key)]
                paired.append({'stratum':name,'reference_model':REF,'comparison_model':model,
                               'metric':key[0],'threshold':key[1],**info,**boot.interval(b-a,br-ar,info['n_patients'])})
    for suffix in ('5pct','10pct','20pct','10pct_both_negative'):
        s,c='stable_'+suffix,'changed_'+suffix
        si,ci=describe(p,sm[s]),describe(p,sm[c])
        for model in MODELS:
            for key in [('mean_absolute_probability_change',None)]+[('alert_switch_rate',t) for t in THRESHOLDS]:
                a,ar=estimates[(s,model,key)]; b,br=estimates[(c,model,key)]
                differences.append({'comparison':suffix,'memory_model':model,'metric':key[0],'threshold':key[1],
                                    'stable_pairs':si['n_pairs'],'changed_pairs':ci['n_pairs'],
                                    'stable_patients':si['n_patients'],'changed_patients':ci['n_patients'],
                                    **boot.interval(b-a,br-ar,min(si['n_patients'],ci['n_patients']))})
    return {'temporal_pair_coverage':pair_coverage,'temporal_strata_coverage':stratum_coverage,
            'temporal_stability_ci':rows,'temporal_paired_differences':paired,
            'temporal_stable_changed_differences':differences}


def self_test():
    # Purely synthetic dates, scores and patients. Test gaps, admissions, missing
    # labs, zeros, changing panels, missing predictions and shared patient weights.
    rows=[]
    for pid,hadm in [(1,10),(1,11),(2,20)]:
        for day in range(1,8):
            r=dict(subject_id=pid,hadm_id=hadm,hospital_day=day,cutoff=pd.Timestamp('2100-01-01')+pd.Timedelta(days=day),hoi_next_24h=0,full_24h_followup=int(day!=7))
            r.update({c:np.nan for c in LABS})
            if day in (1,2,3,5,6,7):
                r.update(wbc={1:10,2:10.5,3:20,5:10,6:10,7:10}[day],creatinine=0)
            if day==5:r['sodium']=140
            for m in MODELS:r[m]=.01 if day%2 else .03
            if hadm==10 and day==3:r['full_history']=np.nan
            if hadm==20 and day==5:continue
            rows.append(r)
    d=pd.DataFrame(rows); p=make_pairs(d); s=strata(p)
    assert len(p)==16 and p.eligible.sum()==13 and p.matched.sum()==11
    assert (s['stable_10pct']&p.eligible).sum()==3
    assert (s['stable_5pct']&p.eligible).sum()==3
    assert (s['changed_10pct']&p.eligible).sum()==3
    assert (s['no_new_selected_labs']&p.eligible).sum()==3
    assert not (s['stable_10pct'] & s['changed_10pct']).any()
    f=analyze(p,100,42)
    a=pd.DataFrame(f['temporal_stability_ci'])
    x=a[(a.stratum=='stable_10pct')&(a.memory_model=='sliding_window')&(a.metric=='alert_switch_rate')&a.threshold.eq(.02)].iloc[0]
    assert x.n_pairs==3 and x.estimate==1 and np.isnan(x.ci_lower)
    b=ClusterBootstrap(np.array([1,1,2]),100,42)
    pt,rep=b.ratio(np.ones(3,dtype=bool),[1,1,0],[1,1,1])
    assert np.isclose(pt,2/3) and np.allclose(rep,2*b.weights[:,0]/(2*b.weights[:,0]+b.weights[:,1]))
    # End-to-end input validation with fabricated prediction files and config.
    with tempfile.TemporaryDirectory() as tmp:
        import evaluate_models as ev
        root=Path(tmp); d[ID+list(LABS)].to_csv(root/'patient_daily.csv',index=False)
        d[ID+[Y,FOLLOW]].to_csv(root/'targets.csv',index=False)
        d[KEY+[Y,FOLLOW]].to_csv(root/'infection_labels.csv',index=False)
        pred=root/'pred';pred.mkdir()
        frames=[]
        for m in MODELS:
            g=d[ID].copy();g['memory_model']=m;g['input_variant']='original';g['repeat_index']=1;g['seed']=42;g['llm_model']='llama3.2:3b'
            g['infection_probability']=d[m];g['status']=np.where(d[m].isna(),'failed','ok');g['error_code']=np.where(d[m].isna(),'context_budget','')
            for cost in ev.COST:g[cost]=0
            g['memory_token_accounting_complete']=True;frames.append(g)
        pd.concat(frames).to_csv(pred/'predictions.csv',index=False)
        cfg=dict(llm_model='llama3.2:3b',model_digest='a'*64,seed=42,temperature=0,num_ctx=8192,num_predict=128,system_prompt='synthetic',schema={},planned_predictions=len(d)*5,context_sha256={m+'__original.jsonl':'b'*64 for m in MODELS})
        (pred/'prediction_config.json').write_text(json.dumps(cfg),encoding='utf-8')
        loaded,_=load(argparse.Namespace(input_dir=root,targets=root/'targets.csv',predictions_dir=[pred],llm_model='llama3.2:3b'))
        assert len(loaded)==len(d) and make_pairs(loaded).matched.sum()==11
    print('Temporal stability self-test passed: exact adjacency, missingness, eligibility, matched endpoints, thresholds, cluster weights and synthetic file loading.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--llm-model',default='google/gemma-4-31B-it')
    parser.add_argument('--input-dir',type=Path,default=Path('cleaned_labeled_sql'))
    parser.add_argument('--targets',type=Path,default=Path('patient_histories/prediction_targets.csv'))
    parser.add_argument('--predictions-dir',type=Path,nargs='+',default=[Path(x) for x in ('predictions_baseline_gemma31b','predictions_mem0_gemma31b','predictions_letta_gemma31b','predictions_optmem_gemma31b')])
    parser.add_argument('--n-bootstrap',type=int,default=2000)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--out',type=Path,default=Path('evaluation_temporal_stability_gemma31b'))
    parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    if args.self_test:self_test();return
    if args.n_bootstrap<100 or args.seed<0:parser.error('Require >=100 bootstrap iterations and nonnegative seed')
    if args.out.exists() and any(args.out.iterdir()):parser.error('Output folder is not empty; use a new --out path')
    start=time.perf_counter()
    d,cfg=load(args);p=make_pairs(d);files=analyze(p,args.n_bootstrap,args.seed)
    args.out.mkdir(parents=True,exist_ok=True)
    for name,rows in files.items():pd.DataFrame(rows).to_csv(args.out/(name+'.csv'),index=False,float_format='%.10g')
    meta={'llm_model':cfg['llm_model'],'model_digest':cfg['model_digest'],'prediction_settings':{k:cfg[k] for k in ('seed','temperature','num_ctx','num_predict')},'prediction_dirs':[str(x) for x in args.predictions_dir], 'input_dir':str(args.input_dir),'targets':str(args.targets),
          'n_bootstrap':args.n_bootstrap,'bootstrap_seed':args.seed,'thresholds':THRESHOLDS,'relative_change_tolerances':TOLERANCES,'primary_tolerance':.10,'labs':LABS,'elapsed_seconds':time.perf_counter()-start,
          'notes':['Original repeat 1 only. Adjacent 24h cutoffs and consecutive hospital_day within the same admission; both endpoints eligible. No bridging missing days or failed predictions. Match successful predictions at both endpoints across all five architectures.',
                   'Comparable panels: same set of freshly available selected labs in both observation intervals, at least two labs. Stable: every measured lab has symmetric relative change abs(b-a)/max(abs(a),abs(b)) <= tolerance (both zero => 0). Changed: comparable panels exceeding tolerance. No imputation. Primary 10%; 5% and 20% sensitivities. Not validated clinical thresholds; even stable measured labs do not establish clinical stability.',
                   'No newly available selected labs is a separate descriptive group, not clinical stability. Other not comparable includes differing panels or fewer than two common measurements with current labs present. Lab availability does not imply specimen freshness; only latest daily values, not worst values or full clinical observations.',
                   'Both-negative sensitivity conditions on retrospective future labels and is descriptive only. Current positive pair count is not an independent infection count across strata.',
                   'Alert if score >= threshold; onset/clearance/switch rates use all pairs as denominator. Switch given either-day alert conditions on at least one alert, so denominators vary by model. No calibrated/clinical thresholds. Absolute change uses probability units; rates are fractions.',
                   'Patient cluster percentile 95% intervals conditional on observed predictions and pair availability; sample patients uniformly with replacement from matched-pair patients and keep all pairs with multiplicity. Same draws across models and strata. Pair-weighted estimand. Suppress CI for fewer than 10 denominator patients or <90% valid draws (minimum 20). Pointwise intervals, no multiple comparison adjustment.',
                   'Paired differences are comparison model minus Sliding Window; positive absolute change or switch difference indicates greater variability. Stable/changed contrast is changed minus stable, descriptive and not causal (different clinical circumstances and testing patterns).',
                   'Risk legitimately changes over time as history, time at risk, and unobserved conditions evolve. Temporal analysis does not isolate inference noise, prove model error, or establish clinical reliability. No model refitting or new inference. Only aggregate output.']}
    (args.out/'temporal_config.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print(pd.DataFrame(files['temporal_pair_coverage']).to_string(index=False))
    sc=pd.DataFrame(files['temporal_strata_coverage']);print(sc[(sc.cohort=='matched')&sc.stratum.isin(['stable_10pct','changed_10pct','no_new_selected_labs'])].to_string(index=False))
    print(f'Finished in {meta["elapsed_seconds"]:.1f}s. Output: {args.out.resolve()}')

if __name__=='__main__':main()