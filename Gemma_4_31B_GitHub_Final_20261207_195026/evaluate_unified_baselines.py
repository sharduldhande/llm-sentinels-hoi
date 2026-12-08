#!/usr/bin/env python3
"""Compare saved HOI predictions on identical eligible patient-days. Local only.
Six paper-inspired baselines plus the ten previously compared predictors; partial SOFA
is compared in a separate complete-case cohort. No fitting or network calls.
"""
import argparse
import itertools
import hashlib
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
PAPER = ('length_of_stay','decision_tree','naive_bayes','xgboost','feedforward_nn','autoencoder_knn')
RANK_ONLY = {'length_of_stay', 'partial_sofa_lab'}
LABELS = {'logistic_regression':'Logistic regression', 'random_forest':'Random forest',
          'catboost':'CatBoost','tabpfn_35':'TabPFN 3.5','tabicl_v2':'TabICLv2','gru':'GRU',
          'gemma4_e2b':'Gemma 4 E2B','gemma4_e4b':'Gemma 4 E4B',
          'llama32_3b':'Llama 3.2 3B','gemma4_31b':'Gemma 4 31B','partial_sofa_lab':'Partial SOFA', 'length_of_stay':'Elapsed length of stay',
          'decision_tree':'Decision tree','naive_bayes':'Naive Bayes','xgboost':'XGBoost',
          'feedforward_nn':'Feedforward NN','autoencoder_knn':'Autoencoder + KNN'}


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



def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def paper_predictions(e, folds, args, info):
    """Verify actual source data fingerprint, held-out labels/folds and fold exports."""
    import logistic_regression_baseline as lr
    folder = args.paper_dir
    config = json.loads((folder/'run_config.json').read_text())
    lrconf = json.loads((args.root/'evaluation_logistic_regression/logistic_config.json').read_text())
    expected = {f:sha(args.input_dir/f) for f in ('patient_daily.csv','infection_labels.csv')}
    if config.get('input_sha256') != expected:
        raise ValueError('Paper-inspired baselines: source data fingerprint differs')
    if config.get('logistic_predictions_sha256') != sha(args.root/BASE['logistic_regression']):
        raise ValueError('Paper-inspired baselines: saved logistic prediction fingerprint differs')
    if config.get('features') != lrconf.get('features') or config.get('features') != list(lr.FEATURES):
        raise ValueError('Paper-inspired baselines: feature definitions differ')
    if int(lrconf['folds']) != folds.nunique() or int(config['folds']) != folds.nunique():
        raise ValueError('Paper-inspired baselines: fold count differs')
    audit = {'input_hashes_verified':True,'logistic_predictions_hash_verified':True,
             'feature_allowlist_verified':True,'fold_exports_verified':[], 'source_hashes':{}}
    for key, filename in [('script_sha256','predictive_baselines.py'),('logistic_script_sha256','logistic_regression_baseline.py')]:
        path=args.root/filename
        audit['source_hashes'][filename] = ('verified' if path.is_file() and config.get(key) == sha(path) else 'not verified (missing, changed, or not recorded)')
    for name in PAPER:
        score = 'risk_score' if name=='length_of_stay' else SCORE
        p=normalize(pd.read_csv(folder/name/'predictions.csv'),name)
        require(p,[Y,FOLLOW,'fold',score],name)
        a=align(e,p,['fold',score],name)
        if not pd.to_numeric(a.fold,errors='raise').eq(folds).all():
            raise ValueError(f'{name}: held-out folds differ from logistic')
        if name=='length_of_stay':
            v=pd.to_numeric(a[score],errors='raise')
            if not np.isfinite(v).all() or not v.eq(e.hospital_day).all():
                raise ValueError('Length of stay must equal elapsed hospital_day, never eventual stay')
        else:
            v=scores(a[score],name)
        for k in sorted(folds.unique()):
            mask=folds.eq(k)
            test=e.loc[mask].reset_index(drop=True)
            q=normalize(pd.read_csv(folder/name/f'fold_{int(k)}.csv'),f'{name} fold {k}')
            require(q,[Y,FOLLOW,'fold',score],f'{name} fold {k}')
            z=align(test,q,['fold',score],f'{name} fold {k}')
            if not pd.to_numeric(z.fold,errors='raise').eq(k).all() or not np.allclose(pd.to_numeric(z[score],errors='raise'),v.loc[mask],rtol=1e-10,atol=1e-12):
                raise ValueError(f'{name}: fold {k} disagrees with exported predictions')
        e[name]=v
        audit['fold_exports_verified'].append(name)
        print(f'Validated {name}: {len(v)} patient-days; exact original folds',flush=True)
    info['paper_baseline_validation']=audit
    info['paper_baseline_config']=config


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
    paper_predictions(e, folds, args, info)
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
        if name not in RANK_ONLY:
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
        fig,ax=plt.subplots(figsize=(9,max(5.5,len(q)*.36+1.6)))
        for i,row in enumerate(q.itertuples()):
            ax.hlines(i,row.ci_lower,row.ci_upper,color='#61788a',lw=1.7)
            ax.plot(row.estimate,i,'o',color='#174a68',ms=5)
        ax.set_yticks(range(len(q)),[LABELS[x] for x in q.model]); ax.set_xlabel('AUROC' if metric=='auroc' else 'AUPRC (average precision)')
        ax.axvline(.5 if metric=='auroc' else q.prevalence.iloc[0],ls='--',color='#888888',label='No-skill reference')
        ax.legend(loc='lower right'); ax.set_title('Matched patient-days • 95% patient-cluster bootstrap intervals')
        ax.spines[['top','right']].set_visible(False); fig.tight_layout()
        fig.savefig(out/f'{metric}_comparison.png',dpi=220); plt.close(fig)


def screening_and_curves(e,names,out):
    from sklearn.metrics import roc_curve,precision_recall_curve
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=[]
    for cohort, models in [('primary',names),('clinical_complete_case',names+['partial_sofa_lab'])]:
        m=e.dropna(subset=models); y=m[Y].to_numpy(int); P=y.sum(); N=len(y)
        for name in models:
            values=m[name].to_numpy(float)
            order=np.argsort(-values,kind='stable'); v=values[order]; z=y[order]
            for fraction in (.01,.05,.10,.20):
                k=max(1,int(np.ceil(N*fraction))); cutoff=v[k-1]
                above=v>cutoff; tied=v==cutoff
                # Expected positives if ties at the budget boundary are broken uniformly.
                captured=float(z[above].sum()+(k-above.sum())*z[tied].mean())
                rows.append(dict(cohort=cohort,model=name,n_days=N,positives=int(P),budget_fraction=fraction,
                                 screened_days=k,expected_positives=captured,expected_recall=captured/P,
                                 expected_precision=captured/k,cutoff_tie_count=int(tied.sum())))
    pd.DataFrame(rows).to_csv(out/'screening_budget.csv',index=False)
    m=e.dropna(subset=names); y=m[Y]
    for kind in ('roc','pr'):
        fig,ax=plt.subplots(figsize=(9,6))
        for name in names:
            if kind=='roc':
                x,z,_=roc_curve(y,m[name]); ax.plot(x,z,label=LABELS[name],lw=1.1)
            else:
                z,x,_=precision_recall_curve(y,m[name]); ax.step(x,z,where='post',label=LABELS[name],lw=1.1)
        if kind=='roc':
            ax.plot([0,1],[0,1],'--',color='gray'); ax.set(xlabel='False positive rate',ylabel='True positive rate')
        else:
            ax.axhline(y.mean(),ls='--',color='gray'); ax.set(xlabel='Recall',ylabel='Precision')
        ax.set_title(f'Primary matched cohort ({len(m):,} patient-days)')
        ax.legend(fontsize=7,loc='upper left',bbox_to_anchor=(1.01,1)); fig.tight_layout()
        fig.savefig(out/f'{kind}_curves.png',dpi=220,bbox_inches='tight'); plt.close(fig)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path('.'))
    ap.add_argument('--paper-dir',type=Path,default=Path('evaluation_predictive_baselines'))
    ap.add_argument('--input-dir',type=Path,default=Path('cleaned_labeled_sql'))
    ap.add_argument('--targets',type=Path,default=Path('patient_histories/prediction_targets.csv'))
    ap.add_argument('--llama-dir',type=Path,default=Path('predictions_baseline_3b'))
    ap.add_argument('--gemma-dir',type=Path,default=Path('predictions_baseline_gemma31b'))
    ap.add_argument('--e2b-dir',type=Path,default=Path('predictions_gemma4_e2b'))
    ap.add_argument('--e4b-dir',type=Path,default=Path('predictions_gemma4_e4b'))
    ap.add_argument('--clinical',type=Path,default=Path('evaluation_clinical_score_gemma31b/clinical_score_predictions.csv'))
    ap.add_argument('--out',type=Path,default=Path('evaluation_unified_17'))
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
    for k in ['targets','llama_dir','gemma_dir','e2b_dir','e4b_dir','clinical','paper_dir','input_dir']:
        setattr(args,k,args.root/getattr(args,k))
    os.umask(0o077)
    e,info=load(args)
    names=list(BASE)+list(PAPER)+['gemma4_e2b','gemma4_e4b','llama32_3b','gemma4_31b']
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
        notes=['Primary cohort excludes partial SOFA because missing labs can restrict its coverage.', 'Secondary cohort matches every model including partial SOFA.', 'Intervals resample patients with replacement and keep all their matched days; conditional on existing trained models, no refitting.', 'Pairwise intervals are unadjusted, exploratory and not multiplicity-corrected.', 'LLM reference condition is original full-history repeat 1; comparisons are not controlled size-only ablations.', 'Check model settings and context hashes before making controlled model-size claims.', 'Elapsed length of stay and partial SOFA are rank scores, not probabilities; no 0.5 threshold metrics are computed for them.', 'New GRU retained; earlier GRU not counted separately.', 'Saved folds and source fingerprints validate consistency but cannot independently prove absence of training leakage. No SIS/SILI agent-based models are included.'])
    (args.out/'comparison_config.json').write_text(json.dumps(info,indent=2,default=str))
    figure(pd.DataFrame(ci),args.out)
    screening_and_curves(e,names,args.out)
    print(pd.DataFrame(perf).query('cohort == "primary"')[['model','auroc','auprc_average_precision']].to_string(index=False))
    print(f'Done: {args.out}',flush=True)

if __name__=='__main__': main()
