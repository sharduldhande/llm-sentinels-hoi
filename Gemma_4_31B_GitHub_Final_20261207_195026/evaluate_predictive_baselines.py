#!/usr/bin/env python3
"""Compare saved HOI predictions on identical eligible patient-days. Local only.
Eight predictive baselines plus two full-history LLM references; partial SOFA
is compared in a separate complete-case cohort. No fitting or network calls.
"""
import argparse
import itertools
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd

KEY = ['hadm_id', 'cutoff']
ID = ['subject_id', *KEY, 'hospital_day']
Y, FOLLOW, SCORE = 'hoi_next_24h', 'full_24h_followup', 'infection_probability'
METRICS = ['auroc', 'auprc_average_precision']
BASE = {
    'logistic_regression': 'evaluation_logistic_regression/logistic_predictions.csv',
    'random_forest': 'evaluation_traditional_ml/random_forest_predictions.csv',
    'catboost': 'evaluation_traditional_ml/catboost_predictions.csv',
    'tabpfn_35': 'evaluation_tabpfn/tabpfn_35_predictions.csv',
    'tabicl_v2': 'evaluation_tabicl/tabicl_v2_predictions.csv',
    'gru': 'evaluation_gru/gru_predictions.csv',
}
LABELS = {'logistic_regression':'Logistic regression', 'random_forest':'Random forest',
          'catboost':'CatBoost','tabpfn_35':'TabPFN 3.5','tabicl_v2':'TabICLv2','gru':'GRU',
          'gemma4_e2b':'Gemma 4 E2B','gemma4_e4b':'Gemma 4 E4B',
          'llama32_3b':'Llama 3.2 3B','gemma4_31b':'Gemma 4 31B','partial_sofa_lab':'Partial SOFA'}


def require(d, cols, name):
    if d.empty or not set(cols).issubset(d.columns):
        raise ValueError(f'{name}: empty or missing columns {sorted(set(cols)-set(d.columns))}')


def normalize(d, name):
    require(d, ID, name)
    d = d.copy()
    d['cutoff'] = pd.to_datetime(d.cutoff, errors='raise')
    if d.cutoff.isna().any() or not d.cutoff.eq(d.cutoff.dt.normalize()).all():
        raise ValueError(f'{name}: invalid cutoff')
    for c in ['subject_id','hadm_id','hospital_day']:
        x = pd.to_numeric(d[c], errors='raise')
        if not np.isfinite(x).all() or (x%1!=0).any() or (x<1).any():
            raise ValueError(f'{name}: invalid {c}')
        d[c] = x.astype('int64')
    if d.duplicated(KEY).any() or d.groupby('hadm_id').subject_id.nunique().gt(1).any():
        raise ValueError(f'{name}: duplicate keys or invalid mapping')
    return d


def align(target, p, cols, name):
    # Exact keys and matching IDs; optional labels and fold assignments are validated.
    checked = [c for c in ID+[Y,FOLLOW] if c in p and c in target]
    a = target[checked].merge(p[checked+cols], on=checked, how='outer', indicator=True, validate='one_to_one')
    if not a['_merge'].eq('both').all():
        raise ValueError(f'{name}: mismatched cohort, identifiers, or labels')
    return target[KEY].merge(a[KEY+cols], on=KEY, validate='one_to_one')[cols]


def scores(s, name, maxval=1, allow_missing=False):
    s = pd.to_numeric(s, errors='raise')
    if not np.isfinite(s.dropna()).all() or not s.dropna().between(0,maxval).all() or (not allow_missing and s.isna().any()):
        raise ValueError(f'{name}: invalid scores')
    return s


def load(args):
    import evaluate_models as ev
    t = normalize(pd.read_csv(args.targets), 'targets')
    require(t,[Y,FOLLOW],'targets')
    if not t[Y].isin([0,1]).all() or not t[FOLLOW].isin([0,1]).all() or ((t[Y]==1)&(t[FOLLOW]!=1)).any():
        raise ValueError('Invalid targets')
    t = t[ID+[Y,FOLLOW]].sort_values(KEY).reset_index(drop=True)
    e = t[t[FOLLOW].eq(1) | t[Y].eq(1)].reset_index(drop=True)
    info = {'llm_settings':{}, 'context_hashes':{}}
    folds = None
    for name, path in BASE.items():
        p = normalize(pd.read_csv(args.root/path),name)
        require(p,[Y,FOLLOW,'fold',SCORE],name)
        a = align(e,p,['fold',SCORE],name)
        f = pd.to_numeric(a.fold,errors='raise')
        if not np.isfinite(f).all() or (f%1!=0).any() or (f<1).any(): raise ValueError(f'{name}: invalid fold')
        if e.assign(fold=f).groupby('subject_id').fold.nunique().gt(1).any(): raise ValueError(f'{name}: patient fold overlap')
        if folds is None: folds=f.copy()
        elif not folds.eq(f).all(): raise ValueError(f'{name}: differs from logistic folds')
        e[name] = scores(a[SCORE],name)
    llms = [('gemma4_e2b',args.e2b_dir,'google/gemma-4-E2B-it'),
            ('gemma4_e4b',args.e4b_dir,'google/gemma-4-E4B-it'),
            ('llama32_3b',args.llama_dir,'llama3.2:3b'),
            ('gemma4_31b',args.gemma_dir,'google/gemma-4-31B-it')]
    for name, directory, expected in llms:
        # Existing evaluator checks config, seed, context hash, statuses, cost, labels.
        p, configs, warnings = ev.load_inputs([directory],args.targets,False)
        if warnings: raise ValueError(f'{name}: incomplete prediction run; finish it first')
        c=configs[0]
        if c['llm_model']!=expected: raise ValueError(f'{name}: unexpected model identity {c["llm_model"]}')
        p=p[p.memory_model.eq('full_history') & p.input_variant.eq('original') & p.repeat_index.eq(1)]
        p=normalize(p,name)
        a=align(t,p,[SCORE,'status'],name)
        a[SCORE]=scores(a[SCORE],name,allow_missing=True)
        if not a.status.isin(['ok','failed']).all() or not a.status.eq('ok').eq(a[SCORE].notna()).all(): raise ValueError(f'{name}: invalid status/score')
        e[name]=e[KEY].merge(t[KEY].assign(score=a[SCORE]),on=KEY,validate='one_to_one').score
        info['llm_settings'][name]={k:c.get(k) for k in ('llm_model','model_digest','backend','model_identity','seed','temperature','num_ctx','num_predict','thinking','top_p','system_prompt','schema')}
        info['context_hashes'][name]=c['context_sha256'].get('full_history__original.jsonl')
    # Do not require identical context-file hashes across LLMs: metadata may differ.
    # Report them and warn if unequal; this comparison is predictive, not a controlled
    # architecture/size-only ablation.
    p=normalize(pd.read_csv(args.clinical), 'partial_sofa_lab')
    require(p,[Y,FOLLOW,'clinical_score'],'partial_sofa_lab')
    a=align(t,p,['clinical_score'],'partial_sofa_lab')
    s=scores(a.clinical_score,'partial_sofa_lab',8,True)
    if (s.dropna()%1!=0).any(): raise ValueError('Partial SOFA must be integer-valued')
    e['partial_sofa_lab']=e[KEY].merge(t[KEY].assign(score=s),on=KEY,validate='one_to_one').score
    return e, info


class Ranker:
    """Exact weighted AUROC and average precision with grouped score ties."""
    def __init__(self,y,s):
        self.y=np.asarray(y,dtype=bool)
        _,self.g=np.unique(np.asarray(s),return_inverse=True)
        self.n=int(self.g.max())+1
    def calc(self,w):
        p=np.bincount(self.g,weights=w*self.y,minlength=self.n)
        n=np.bincount(self.g,weights=w*(~self.y),minlength=self.n)
        P=p.sum(); N=n.sum()
        if P==0 or N==0: return np.array([np.nan,np.nan])
        auc=np.dot(p,np.cumsum(n)-.5*n)/(P*N)
        tp=np.cumsum(p[::-1]); total=np.cumsum((p+n)[::-1])
        precision=np.divide(tp,total,out=np.zeros_like(tp),where=total>0)
        ap=np.dot(p[::-1],precision)/P
        return np.array([auc,ap])


def summary(d):
    return dict(n_days=len(d),n_admissions=d.hadm_id.nunique(),n_patients=d.subject_id.nunique(),positives=int(d[Y].sum()),prevalence=float(d[Y].mean()) if len(d) else np.nan)


def analyze(d, names, cohort, args):
    m=d.dropna(subset=names).reset_index(drop=True)
    if m[Y].nunique()!=2: raise ValueError(f'{cohort}: no rankable matched cohort')
    meta=summary(m)
    print(f'{cohort}: {meta["n_days"]} days, {meta["n_patients"]} patients, {meta["positives"]} positives',flush=True)
    r=[Ranker(m[Y],m[n]) for n in names]
    point=np.array([x.calc(np.ones(len(m))) for x in r])
    _, inverse=np.unique(m.subject_id,return_inverse=True)
    k=int(inverse.max())+1
    rng=np.random.default_rng(args.seed)
    draws=np.full((args.n_bootstrap,len(names),2),np.nan)
    for b in range(args.n_bootstrap):
        w=np.bincount(rng.integers(0,k,size=k),minlength=k)[inverse].astype(float)
        draws[b]=[x.calc(w) for x in r]
        if (b+1)%500==0: print(f'{cohort}: bootstrap {b+1}/{args.n_bootstrap}',flush=True)
    def interval(x):
        z=x[np.isfinite(x)]
        return (np.quantile(z,.025),np.quantile(z,.975),len(z)) if len(z) else (np.nan,np.nan,0)
    rows=[]; pairs=[]; perf=[]
    for i,name in enumerate(names):
        row={'cohort':cohort,'model':name,**meta}
        for j,metric in enumerate(METRICS):
            lo,hi,valid=interval(draws[:,i,j]); row[metric]=point[i,j]
            rows.append({**row,'metric':metric,'estimate':point[i,j],'ci_lower':lo,'ci_upper':hi,'valid_bootstraps':valid})
        if name!='partial_sofa_lab':
            pred=m[name].ge(.5); y=m[Y].eq(1)
            tp=int((pred&y).sum()); fp=int((pred&~y).sum()); fn=int((~pred&y).sum()); tn=int((~pred&~y).sum())
            row.update(threshold=.5,tp=tp,fp=fp,fn=fn,tn=tn,recall=tp/(tp+fn),precision=tp/(tp+fp) if tp+fp else np.nan, specificity=tn/(tn+fp))
        perf.append(row)
    for i,j in itertools.combinations(range(len(names)),2):
        for a,metric in enumerate(METRICS):
            lo,hi,valid=interval(draws[:,i,a]-draws[:,j,a]); pairs.append(dict(cohort=cohort,model=names[i],reference=names[j],metric=metric,estimate=point[i,a]-point[j,a],ci_lower=lo,ci_upper=hi,valid_bootstraps=valid,**meta))
    return perf,rows,pairs


def figure(ci,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for metric in METRICS:
        q=ci[(ci.cohort=='primary') & (ci.metric==metric)].sort_values('estimate')
        fig,ax=plt.subplots(figsize=(8,5.5))
        for i,row in enumerate(q.itertuples()):
            ax.hlines(i,row.ci_lower,row.ci_upper,color='#61788a',lw=1.7)
            ax.plot(row.estimate,i,'o',color='#174a68',ms=5)
        ax.set_yticks(range(len(q)),[LABELS[x] for x in q.model]); ax.set_xlabel('AUROC' if metric=='auroc' else 'AUPRC (average precision)')
        ax.axvline(.5 if metric=='auroc' else q.prevalence.iloc[0],ls='--',color='#888888',label='No-skill reference')
        ax.legend(loc='lower right'); ax.set_title('Matched patient-days • 95% patient-cluster bootstrap intervals')
        ax.spines[['top','right']].set_visible(False); fig.tight_layout()
        fig.savefig(out/f'{metric}_comparison.png',dpi=220); plt.close(fig)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path('.'))
    ap.add_argument('--targets',type=Path,default=Path('patient_histories/prediction_targets.csv'))
    ap.add_argument('--llama-dir',type=Path,default=Path('predictions_baseline_3b'))
    ap.add_argument('--gemma-dir',type=Path,default=Path('predictions_baseline_gemma31b'))
    ap.add_argument('--e2b-dir',type=Path,default=Path('predictions_gemma4_e2b'))
    ap.add_argument('--e4b-dir',type=Path,default=Path('predictions_gemma4_e4b'))
    ap.add_argument('--clinical',type=Path,default=Path('evaluation_clinical_score_gemma31b/clinical_score_predictions.csv'))
    ap.add_argument('--out',type=Path,default=Path('evaluation_predictive_baselines'))
    ap.add_argument('--n-bootstrap',type=int,default=2000)
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--self-test',action='store_true')
    args=ap.parse_args()
    if args.self_test:
        from sklearn.metrics import roc_auc_score,average_precision_score
        rng=np.random.default_rng(17)
        for _ in range(30):
            y=rng.integers(0,2,100); s=rng.integers(0,5,100); w=rng.integers(0,4,100)
            got=Ranker(y,s).calc(w); expected=[roc_auc_score(y,s,sample_weight=w),average_precision_score(y,s,sample_weight=w)]
            np.testing.assert_allclose(got,expected,atol=1e-12)
        print('Weighted rank metrics self-test passed.'); return
    if args.n_bootstrap<1 or args.seed<0: ap.error('Invalid bootstrap count or seed')
    if args.out.exists(): ap.error('Output exists; use a fresh output directory')
    for k in ['targets','llama_dir','gemma_dir','e2b_dir','e4b_dir','clinical']:
        setattr(args,k,args.root/getattr(args,k))
    os.umask(0o077)
    e,info=load(args)
    names=list(BASE)+['gemma4_e2b','gemma4_e4b','llama32_3b','gemma4_31b']
    cov=[]
    for name in names+['partial_sofa_lab']:
        s=e[name].notna(); cov.append(dict(model=name,eligible_days=len(e),eligible_positives=int(e[Y].sum()),scored_days=int(s.sum()),scored_positives=int(e.loc[s,Y].sum()),coverage=float(s.mean()),positive_coverage=float(e.loc[s,Y].sum()/e[Y].sum()) if e[Y].sum() else np.nan))
    perf,ci,pairs=analyze(e,names,'primary',args)
    p2,c2,d2=analyze(e,names+['partial_sofa_lab'],'clinical_complete_case',args)
    perf+=p2; ci+=c2; pairs+=d2
    args.out.mkdir(parents=True,mode=0o700)
    pd.DataFrame(perf).to_csv(args.out/'model_comparison.csv',index=False)
    pd.DataFrame(ci).to_csv(args.out/'performance_ci.csv',index=False)
    pd.DataFrame(pairs).to_csv(args.out/'paired_performance_differences.csv',index=False)
    pd.DataFrame(cov).to_csv(args.out/'prediction_coverage.csv',index=False)
    info.update(seed=args.seed,n_bootstrap=args.n_bootstrap,primary_models=names,eligible=summary(e),
        notes=['Primary cohort excludes partial SOFA because missing labs can restrict its coverage.', 'Secondary cohort matches every model including partial SOFA.', 'Intervals resample patients with replacement and keep all their matched days; conditional on existing trained models, no refitting.', 'Pairwise intervals are unadjusted, exploratory and not multiplicity-corrected.', 'LLM reference condition is original full-history repeat 1; comparisons are not controlled size-only ablations.', 'Check model settings and context hashes before making controlled model-size claims.'])
    (args.out/'comparison_config.json').write_text(json.dumps(info,indent=2,default=str))
    figure(pd.DataFrame(ci),args.out)
    print(pd.DataFrame(perf).query('cohort == "primary"')[['model','auroc','auprc_average_precision']].to_string(index=False))
    print(f'Done: {args.out}',flush=True)

if __name__=='__main__': main()
