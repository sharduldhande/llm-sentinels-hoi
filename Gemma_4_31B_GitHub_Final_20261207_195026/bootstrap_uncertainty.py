"""Patient-cluster paired bootstrap for the local MIMIC infection experiments.
Requires evaluate_models.py (V2) and numpy, pandas, scikit-learn. No LLM calls.
Outputs aggregate estimates only. Run within the approved research environment.
"""
import argparse
import itertools
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

MODELS = ('full_history', 'sliding_window', 'mem0', 'letta', 'optmem')
CONDITIONS = (('original', 1), ('reformatted', 1), ('repeated', 1), ('original', 2))
FACTORS = ('age_65_plus', 'diabetes', 'ckd', 'copd', 'ever_icu')
KEY = ['hadm_id', 'cutoff']
ID = ['subject_id', 'hadm_id', 'cutoff', 'hospital_day']
Y = 'hoi_next_24h'
FOLLOW = 'full_24h_followup'
GROUP = ['memory_model', 'input_variant', 'repeat_index']
SCORE = 'infection_probability'
LR = ('logistic_regression', 'not_applicable', 0)
SOFA = ('partial_sofa_lab', 'not_applicable', 0)
RANK_METRICS = ('auroc', 'auprc_average_precision')


def require(d, cols, name):
    if d.empty or not set(cols).issubset(d.columns):
        raise ValueError(f'{name}: empty or missing columns {sorted(set(cols)-set(d.columns))}')


def normalize(d, name):
    d = d.copy()
    d['cutoff'] = pd.to_datetime(d.cutoff, errors='raise')
    for c in ('subject_id', 'hadm_id', 'hospital_day'):
        v = pd.to_numeric(d[c], errors='raise')
        if v.isna().any() or not np.isfinite(v).all() or (v % 1 != 0).any() or (v < 1).any():
            raise ValueError(f'{name}: invalid {c}')
        d[c] = v.astype('int64')
    if d.cutoff.isna().any() or d.duplicated(KEY).any():
        raise ValueError(f'{name}: missing/duplicate cutoff keys')
    return d


def read_baseline(path, targets, score, clinical=False):
    d = pd.read_csv(path)
    require(d, ID + [Y, FOLLOW, score], str(path))
    d = normalize(d[ID + [Y, FOLLOW, score]], str(path))
    expected = targets if clinical else targets[targets[FOLLOW].eq(1) | targets[Y].eq(1)]
    m = expected.merge(d, on=KEY, how='outer', validate='one_to_one', indicator=True, suffixes=('', '_baseline'))
    if not m['_merge'].eq('both').all() or any(not m[c].eq(m[c+'_baseline']).all() for c in ('subject_id','hospital_day',Y,FOLLOW)):
        raise ValueError(f'{path}: cohort, labels or patient IDs differ from targets')
    s = pd.to_numeric(m[score], errors='raise')
    if not np.isfinite(s.dropna()).all() or not s.dropna().between(0, 8 if clinical else 1).all():
        raise ValueError(f'{path}: invalid score')
    if clinical and (s.dropna() % 1 != 0).any():
        raise ValueError('Partial SOFA scores must be integers')
    if not clinical and s.isna().any():
        raise ValueError('Missing logistic score')
    return pd.Series(s.to_numpy(), index=pd.MultiIndex.from_frame(m[KEY]))


def load(args):
    # Reuse the existing evaluator to verify prediction configurations, seeds,
    # hashes, statuses, target labels and prediction keys.
    import evaluate_models as ev
    if not hasattr(ev, "noise_reference") or not hasattr(ev, "global_cohort"):
        raise ValueError("Requires evaluate_models_v2.py renamed to evaluate_models.py")
    t = pd.read_csv(args.targets)
    require(t, ID + [Y,FOLLOW], 'targets')
    t = normalize(t[ID + [Y,FOLLOW]], 'targets')
    if not t[Y].isin([0,1]).all() or not t[FOLLOW].isin([0,1]).all():
        raise ValueError('Nonbinary target/follow-up')
    if t.groupby('hadm_id').subject_id.nunique().gt(1).any():
        raise ValueError('Invalid admission/patient mapping')
    p, configs, warnings = ev.load_inputs(args.predictions_dir, args.targets, False)
    if warnings:
        raise ValueError('Incomplete prediction runs: ' + '; '.join(warnings))
    if configs[0]['llm_model'] != args.llm_model:
        raise ValueError(f'Expected {args.llm_model}')
    expected = {(m,v,r) for m in MODELS for v,r in CONDITIONS}
    groups = dict(tuple(p.groupby(GROUP)))
    if set(groups) != expected:
        raise ValueError('Expected exactly 20 stability configurations')
    keys = set(t[KEY].itertuples(index=False, name=None))
    for k,g in groups.items():
        if len(g) != len(t) or set(g[KEY].itertuples(index=False, name=None)) != keys:
            raise ValueError(f'{k}: incomplete or different target cohort')
        if not g.seed.eq(configs[0]['seed']).all():
            raise ValueError(f'{k}: different inference seed')
    s = pd.read_csv(args.subgroups)
    require(s, ['subject_id','hadm_id',*FACTORS], 'subgroups')
    if s.hadm_id.duplicated().any() or not s[list(FACTORS)].isin([0,1]).all().all():
        raise ValueError('Invalid subgroup data')
    t = t.merge(s[['subject_id','hadm_id',*FACTORS]], on=['subject_id','hadm_id'], how='left', validate='many_to_one')
    if t[list(FACTORS)].isna().any().any():
        raise ValueError('Missing subgroup flags')
    lr = read_baseline(args.logistic_predictions,t,SCORE)
    clinical = read_baseline(args.clinical_predictions,t,'clinical_score',clinical=True)
    t = t[t[FOLLOW].eq(1) | t[Y].eq(1)].sort_values(KEY).reset_index(drop=True)
    idx = pd.MultiIndex.from_frame(t[KEY])
    scores = {k: g.set_index(KEY)[SCORE].reindex(idx).to_numpy(dtype=float) for k,g in groups.items()}
    scores[LR] = lr.reindex(idx).to_numpy(dtype=float)
    scores[SOFA] = clinical.reindex(idx).to_numpy(dtype=float)
    return t, scores, configs[0]


class Bootstrap:
    """One common set of patient multiplicities for all metrics on a cohort."""
    def __init__(self, ids, y, n, rng, chunk=64):
        self.y = np.asarray(y, dtype=np.int8)
        _, self.codes = np.unique(ids, return_inverse=True)
        self.patients = len(np.unique(ids))
        self.n = n
        self.chunk = chunk
        self.days = len(y)
        self.pos = int(self.y.sum())
        self.pos_patients = len(np.unique(self.codes[self.y == 1]))
        self.weights = (rng.multinomial(self.patients, np.full(self.patients, 1/self.patients), size=n).astype(np.int32)
                        if self.patients else np.zeros((n,0), dtype=np.int32))
        self.day_counts = np.bincount(self.codes,minlength=self.patients)
        self.den = self.weights @ self.day_counts

    def mean(self, x):
        x = np.asarray(x, dtype=float)
        if not self.days:
            return np.nan, np.full(self.n,np.nan)
        sums = np.bincount(self.codes,weights=x,minlength=self.patients)
        # einsum avoids starting a BLAS thread pool for small matrices.
        num = np.einsum('ij,j->i',self.weights,sums,dtype=float)
        return float(x.mean()), np.divide(num,self.den,out=np.full(self.n,np.nan),where=self.den>0)

    def rank(self, score):
        score = np.asarray(score, dtype=float)
        result = np.full((self.n,2),np.nan)
        if not 0 < self.pos < self.days:
            return np.full(2,np.nan), result
        if not np.isfinite(score).all():
            raise ValueError('Rank input must be finite')
        order = np.argsort(-score, kind='stable')
        s, y, c = score[order], self.y[order], self.codes[order]
        starts = np.r_[0,np.flatnonzero(s[1:] != s[:-1])+1]
        # Weighted counts at each distinct score; ties receive half credit in ROC.
        for a in range(0,self.n,self.chunk):
            b = min(a+self.chunk,self.n)
            w = self.weights[a:b,c]
            p = np.add.reduceat(w*y,starts,axis=1,dtype=np.int64)
            total = np.add.reduceat(w,starts,axis=1,dtype=np.int64)
            neg = total-p
            cp, ct = p.cumsum(axis=1), total.cumsum(axis=1)
            P,N = cp[:,-1], ct[:,-1]-cp[:,-1]
            valid = (P>0)&(N>0)
            if valid.any():
                precision = np.divide(cp,ct,out=np.zeros_like(cp,dtype=float),where=ct>0)
                # AP is the sum of precision times positive recall increments.
                result[a:b,0][valid] = (neg*(cp-.5*p)).sum(axis=1)[valid]/(P[valid]*N[valid])
                result[a:b,1][valid] = (p*precision).sum(axis=1)[valid]/P[valid]
        point = np.array([roc_auc_score(self.y,score),average_precision_score(self.y,score)])
        return point,result

    def info(self):
        return dict(n_days=self.days,n_patients=self.patients,positives=self.pos,positive_patients=self.pos_patients,
                    prevalence=self.pos/self.days if self.days else np.nan)


def interval(point, reps, n):
    vals = np.asarray(reps)[np.isfinite(reps)]
    # Avoid publishing quantiles based on too few valid draws.
    adequate = len(vals) >= max(20, int(np.ceil(.90*n)))
    lo,hi = np.quantile(vals,[.025,.975]) if adequate else (np.nan,np.nan)
    return dict(estimate=float(point),ci_lower=float(lo),ci_upper=float(hi),bootstrap_valid=len(vals),bootstrap_requested=n)


def label(k, suffix=''):
    return {f'model{suffix}':k[0],f'input_variant{suffix}':k[1],f'repeat_index{suffix}':k[2]}


def rank_rows(boot, scores, keys, base):
    rows, results = [], {}
    for k in keys:
        point,reps = boot.rank(scores[k])
        results[k]=(point,reps)
        for i,m in enumerate(RANK_METRICS):
            rows.append({**base,**boot.info(),**label(k),'metric':m,**interval(point[i],reps[:,i],boot.n)})
    return rows,results


def differences(boot, results, pairs, base):
    rows=[]
    for a,b in pairs:
        pa,ra=results[a]; pb,rb=results[b]
        for i,m in enumerate(RANK_METRICS):
            rows.append({**base,**boot.info(),**label(a,'_a'),**label(b,'_b'),'metric':m,
                         **interval(pb[i]-pa[i],rb[:,i]-ra[:,i],boot.n)})
    return rows


def stability_rows(boot, scores, results, thresholds, base):
    rows,excess,between=[],[],[]
    saved={}
    for m in MODELS:
        a=(m,'original',1); x=scores[a]
        for condition,v,r in [('identical_input','original',2),('reformatted','reformatted',1),('repeated','repeated',1)]:
            b=(m,v,r); z=scores[b]
            metrics={'mean_absolute_score_change':boot.mean(np.abs(z-x)), 'exact_score_agreement':boot.mean(z==x)}
            pa,ra=results[a]; pb,rb=results[b]
            for i,name in enumerate(RANK_METRICS):
                metrics[name+'_change']=(pb[i]-pa[i],rb[:,i]-ra[:,i])
            for name,(point,reps) in metrics.items():
                saved[m,condition,name,None]=(point,reps)
                rows.append({**base,**boot.info(),'memory_model':m,'condition':condition,'metric':name,'threshold':np.nan,**interval(point,reps,boot.n)})
            for threshold in thresholds:
                name='alert_switch_rate'; point,reps=boot.mean((x>=threshold)!=(z>=threshold))
                saved[m,condition,name,threshold]=(point,reps)
                rows.append({**base,**boot.info(),'memory_model':m,'condition':condition,'metric':name,'threshold':threshold,**interval(point,reps,boot.n)})
    for (m,condition,name,threshold),(point,reps) in saved.items():
        if condition=='identical_input' or name not in ('mean_absolute_score_change','alert_switch_rate'):
            continue
        p,r=saved[m,'identical_input',name,threshold]
        excess.append({**base,**boot.info(),'memory_model':m,'condition':condition,'metric':'excess_'+name,'threshold':threshold,**interval(point-p,reps-r,boot.n)})
        if m!='sliding_window':
            p,r=saved['sliding_window',condition,name,threshold]
            between.append({**base,**boot.info(),'model_a':'sliding_window','model_b':m,'condition':condition,'metric':name,'threshold':threshold,**interval(point-p,reps-r,boot.n)})
    return rows,excess,between


def analyze(t,scores,args):
    rng=np.random.default_rng(args.seed)
    originals=[(m,'original',1) for m in MODELS]+[LR]
    global_keys=[(m,v,r) for m in MODELS for v,r in CONDITIONS]+[LR]
    scopes={'original':originals,'global_stability':global_keys,'clinical_original':originals+[SOFA], 'clinical_global_stability':global_keys+[SOFA]}
    files={k:[] for k in ['performance_ci','paired_performance_differences','subgroup_performance_ci','stability_ci','stability_excess_ci','paired_stability_differences','bootstrap_cohorts']}
    for scope,keys in scopes.items():
        mask=np.logical_and.reduce([np.isfinite(scores[k]) for k in keys])
        d=t.loc[mask].reset_index(drop=True)
        q={k:scores[k][mask] for k in keys}
        boot=Bootstrap(d.subject_id,d[Y],args.n_bootstrap,rng,args.chunk_size)
        base={'cohort':scope}
        print(f'{scope}: {boot.days} days, {boot.patients} patients, {boot.pos} positive days; starting bootstrap',flush=True)
        if not 0<boot.pos<boot.days:
            raise ValueError(f'{scope}: cohort missing one outcome class')
        files['bootstrap_cohorts'].append({**base,**boot.info(),'n_admissions':d.hadm_id.nunique(),'eligible_days_before_matching':len(t),'eligible_positives_before_matching':int(t[Y].sum())})
        rows,res=rank_rows(boot,q,keys,base); files['performance_ci']+=rows
        # All original-model pairs; on global cohorts also compare each perturbation to its own original.
        pairkeys=[k for k in keys if k[1:] in [('original',1),('not_applicable',0)]]
        pairs=list(itertools.combinations(pairkeys,2))
        if 'global' in scope:
            pairs += [((m,'original',1),(m,v,r)) for m in MODELS for v,r in CONDITIONS if (v,r)!=('original',1)]
        files['paired_performance_differences']+=differences(boot,res,pairs,base)
        if scope=='global_stability':
            a,b,c=stability_rows(boot,q,res,args.thresholds,base)
            files['stability_ci']+=a; files['stability_excess_ci']+=b; files['paired_stability_differences']+=c
        # Original and globally matched stability subgroups; clinical subgroups on original cohort.
        if not args.skip_subgroups and scope!='clinical_global_stability':
            for factor in FACTORS:
                print(f'  {scope}: subgroup {factor}',flush=True)
                for level in (0,1):
                    sm=d[factor].eq(level).to_numpy(); sd=d.loc[sm]
                    sb=Bootstrap(sd.subject_id,sd[Y],args.n_bootstrap,rng,args.chunk_size)
                    sr,_=rank_rows(sb,{k:v[sm] for k,v in q.items()},keys,{**base,'subgroup':factor,'level':level})
                    for row in sr:
                        row['few_positive_patients']=sb.pos_patients<10
                    files['subgroup_performance_ci']+=sr
    return files


def self_test():
    y=np.array([0,1,0,0,1,0,1,0]); ids=np.array([1,1,2,2,3,3,4,4]); s=np.array([.1,.3,.3,.1,.6,.6,.1,.2])
    b=Bootstrap(ids,y,100,np.random.default_rng(42),13)
    point,reps=b.rank(s)
    for i,w in enumerate(b.weights):
        w=w[b.codes]
        if not (w[y==1].sum() and w[y==0].sum()):
            assert np.isnan(reps[i]).all(); continue
        expected=[roc_auc_score(y,s,sample_weight=w),average_precision_score(y,s,sample_weight=w)]
        np.testing.assert_allclose(reps[i],expected,atol=1e-12)
    p,r=b.mean(s); np.testing.assert_allclose(r,np.average(np.broadcast_to(s,(b.n,len(s))),weights=b.weights[:,b.codes],axis=1))
    np.testing.assert_allclose(b.rank(s)[1],reps,equal_nan=True)
    assert interval(0,np.zeros(100),100)['ci_upper']==0
    assert np.isnan(interval(0,np.full(100,np.nan),100)['ci_lower'])
    empty=Bootstrap([],[],100,np.random.default_rng(1)); assert np.isnan(empty.rank([])[1]).all()
    # Full synthetic analysis (all scopes and 20 configurations, with missingness).
    t=pd.DataFrame({'subject_id':ids,'hadm_id':ids,Y:y,**{f:ids%2 for f in FACTORS}})
    sc={(m,v,r):np.clip(s+(i+j)*.001,0,1) for i,m in enumerate(MODELS) for j,(v,r) in enumerate(CONDITIONS)}
    sc[LR]=s.copy(); sc[SOFA]=np.array([1,2,3,4,5,6,7,np.nan]); sc[MODELS[0],'repeated',1][0]=np.nan
    args=argparse.Namespace(seed=42,n_bootstrap=100,chunk_size=13,thresholds=[.01,.02,.05,.5],skip_subgroups=False)
    f=analyze(t,sc,args)
    assert [x['n_days'] for x in f['bootstrap_cohorts']]==[8,7,7,6]
    assert len(f['stability_ci'])==5*3*8 and len(f['stability_excess_ci'])==5*2*5
    assert len(f['paired_stability_differences'])==4*2*5
    assert all(x['ci_lower']<=x['ci_upper'] for x in f['performance_ci'] if np.isfinite(x['ci_lower']))
    print('Self-test passed: weighted AUROC/AP against scikit-learn, ties, missing classes, patient clustering, paired draws, 20 configurations, four matched cohorts and subgroup/stability outputs.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--llm-model',default='google/gemma-4-31B-it')
    p.add_argument('--self-test',action='store_true')
    p.add_argument('--predictions-dir',nargs='+',type=Path,default=[Path(x) for x in ('predictions_baseline_gemma31b','predictions_mem0_gemma31b','predictions_letta_gemma31b','predictions_optmem_gemma31b','predictions_stability_variants_gemma31b','predictions_stability_identical_gemma31b')])
    p.add_argument('--targets',type=Path,default=Path('patient_histories/prediction_targets.csv'))
    p.add_argument('--subgroups',type=Path,default=Path('cleaned_labeled_sql/subgroups.csv'))
    p.add_argument('--logistic-predictions',type=Path,default=Path('evaluation_logistic_regression/logistic_predictions.csv'))
    p.add_argument('--clinical-predictions',type=Path,default=Path('evaluation_clinical_score/clinical_score_predictions.csv'))
    p.add_argument('--out',type=Path,default=Path('evaluation_bootstrap_gemma31b'))
    p.add_argument('--n-bootstrap',type=int,default=2000)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--chunk-size',type=int,default=64)
    p.add_argument('--thresholds',type=float,nargs='+',default=[.01,.02,.05,.5])
    p.add_argument('--skip-subgroups',action='store_true')
    args=p.parse_args()
    if args.self_test:
        self_test(); return
    if args.n_bootstrap<100 or args.chunk_size<1 or args.seed<0 or any(not 0<=x<=1 for x in args.thresholds):
        p.error('Require at least 100 iterations, positive chunk size, nonnegative seed and thresholds in [0,1].')
    args.thresholds=sorted(set(args.thresholds))
    if args.out.exists() and any(args.out.iterdir()):
        p.error('Output directory is not empty; use a new --out path.')
    start=time.perf_counter()
    t,scores,config=load(args)
    files=analyze(t,scores,args)
    args.out.mkdir(parents=True,exist_ok=True)
    for name,rows in files.items():
        if rows:
            pd.DataFrame(rows).to_csv(args.out/(name+'.csv'),index=False,float_format='%.10g')
    metadata={'method':'nonparametric patient-cluster bootstrap, percentile 95% CI','n_bootstrap':args.n_bootstrap,'seed':args.seed,'thresholds':args.thresholds,'llm_model':config['llm_model'],'model_digest':config['model_digest'],'elapsed_seconds':time.perf_counter()-start,'prediction_dirs':[str(x) for x in args.predictions_dir], 'targets':str(args.targets),'subgroups':str(args.subgroups),'logistic_predictions':str(args.logistic_predictions),'clinical_predictions':str(args.clinical_predictions),'notes':[
        'Sample unique subject IDs uniformly with replacement within each matched cohort or subgroup; retain all their patient-days and admissions with multiplicity. The estimand is patient-day weighted, not patient weighted.',
        'Paired differences are B minus A using identical bootstrap draws. Stability perturbations compare to original repeat 1; excess is perturbation minus identical-input variability, not causal adjustment.',
        'Intervals are pointwise and descriptive; no multiple-comparison adjustment. Subgroups with fewer than 10 positive patients are flagged. No formal tests of subgroup interactions.',
        'AUROC and AP undefined for draws lacking either class; omit those draws and suppress intervals with fewer than 90% valid draws (minimum 20).',
        'Inference and model training are not repeated: intervals condition on observed predictions, fixed cross-validated logistic scores, eligibility and successful score availability. No full training or external generalization uncertainty.',
        'Clinical comparator is a partial SOFA-derived lab score, not full SOFA. Clinical cohorts require both labs and valid prediction scores. Missing values never become zero.',
        'Only aggregate files are written. Alert thresholds are exploratory, not clinically validated.' ]}
    (args.out/'bootstrap_config.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    print(pd.DataFrame(files['bootstrap_cohorts']).to_string(index=False))
    print(f'Finished in {metadata["elapsed_seconds"]:.1f}s. Output: {args.out.resolve()}')

if __name__=='__main__':
    main()