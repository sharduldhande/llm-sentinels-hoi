#!/usr/bin/env python3
"""Cross-LLM memory comparison on common patient-days; local CPU only.
Requires the project's existing evaluate_models.py. No patient-level exports.
"""
import argparse
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd

MODELS = ('full_history','sliding_window','mem0','letta','optmem')
LLMS = ('llama','gemma')
EXPECTED = {'llama':'llama3.2:3b','gemma':'google/gemma-4-31B-it'}
CONDITIONS = {'original':('original',1),'identical':('original',2),'reformatted':('reformatted',1),'repeated':('repeated',1)}
KEY = ['hadm_id','cutoff']
ID = ['subject_id',*KEY,'hospital_day']
Y,FOLLOW,SCORE = 'hoi_next_24h','full_24h_followup','infection_probability'
FACTORS = ['age_65_plus','diabetes','ckd','copd','ever_icu']
LABS = ['wbc','neutrophils_pct','crp','lactate','creatinine','glucose','platelets','hemoglobin','sodium','bicarbonate']
THRESHOLDS = (.01,.02,.05,.5)

class Ranker:
    def __init__(self,y,s):
        self.y=np.asarray(y,dtype=bool)
        _,self.g=np.unique(s,return_inverse=True)
        self.n=int(self.g.max())+1
    def calc(self,w):
        p=np.bincount(self.g,weights=w*self.y,minlength=self.n)
        n=np.bincount(self.g,weights=w*(~self.y),minlength=self.n)
        P,N=p.sum(),n.sum()
        if P==0 or N==0: return np.array([np.nan,np.nan])
        tp=np.cumsum(p[::-1]); total=np.cumsum((p+n)[::-1])
        return np.array([np.dot(p,np.cumsum(n)-.5*n)/(P*N),np.dot(p[::-1],np.divide(tp,total,out=np.zeros_like(tp),where=total>0))/P])

class Boot:
    def __init__(self,ids,n,seed):
        _,self.codes=np.unique(ids,return_inverse=True); self.k=len(np.unique(ids)); self.n=n
        self.w=np.random.default_rng(seed).multinomial(self.k,np.full(self.k,1/self.k),size=n) if self.k else np.empty((n,0))
    def mean(self,x):
        x=np.asarray(x,dtype=float)
        if not len(x) or not np.isfinite(x).all(): return np.nan,np.full(self.n,np.nan)
        counts=np.bincount(self.codes,minlength=self.k); sums=np.bincount(self.codes,weights=x,minlength=self.k)
        return x.mean(),np.einsum("ij,j->i",self.w,sums,dtype=float)/np.einsum("ij,j->i",self.w,counts,dtype=float)
    def ranks(self,y,s):
        r=Ranker(y,s); return r.calc(np.ones(len(y))),np.array([r.calc(w[self.codes]) for w in self.w])
    def ci(self,point,draws):
        valid=np.asarray(draws)[np.isfinite(draws)]
        lo,hi=np.quantile(valid,[.025,.975]) if self.k>=10 and len(valid)>=max(20,.9*self.n) else (np.nan,np.nan)
        return dict(estimate=float(point),ci_lower=float(lo),ci_upper=float(hi),valid_bootstraps=len(valid))

def delta(a,b): return a[0]-b[0],a[1]-b[1]
def meta(d):
    return dict(n_days=len(d),n_patients=d.subject_id.nunique(),n_admissions=d.hadm_id.nunique(),positives=int(d[Y].sum()),prevalence=d[Y].mean())
def key(l,m,c): return f'{l}__{m}__{c}'
def read_json(p): return json.loads(p.read_text())

def load(a):
    import evaluate_models as ev
    t=pd.read_csv(a.targets); ev.require(t,ID+[Y,FOLLOW],'targets'); ev.normalize_keys(t,'targets')
    if t.duplicated(KEY).any() or not t[Y].isin([0,1]).all() or not t[FOLLOW].isin([0,1]).all() or ((t[Y]==1)&(t[FOLLOW]!=1)).any(): raise ValueError('Invalid target keys/labels')
    t=t[ID+[Y,FOLLOW]].sort_values(KEY).reset_index(drop=True)
    eligible=t[FOLLOW].eq(1)|t[Y].eq(1); idx=pd.MultiIndex.from_frame(t[KEY]); allkeys=set(idx)
    frames={}; coverage=[]; info={}; hashes={}
    for l in LLMS:
        cfg=read_json(getattr(a,l+'_config')); dirs=[a.root/Path(str(x).replace('\\','/')) for x in cfg['prediction_dirs']]
        p,cs,warnings=ev.load_inputs(dirs,a.targets,False)
        if warnings: raise ValueError(f'{l}: incomplete prediction runs: {warnings}')
        if cs[0]['llm_model']!=EXPECTED[l] or cfg['llm_model']!=EXPECTED[l] or cs[0]['model_digest']!=cfg['model_digest']: raise ValueError(f'{l}: model identity differs from saved evaluation')
        expected={(m,*vr) for m in MODELS for vr in CONDITIONS.values()}
        if set(p[ev.GROUP].itertuples(index=False,name=None))!=expected: raise ValueError(f'{l}: missing or extra experimental conditions')
        info[l]={'settings':{k:cs[0].get(k) for k in ev.SETTINGS+['backend','model_identity','thinking','top_p','context_budget_method']},'prediction_dirs':[str(x) for x in dirs]}
        hashes[l]={k:v for c in cs for k,v in c.get('context_sha256',{}).items()}
        for m in MODELS:
            for cond,(v,r) in CONDITIONS.items():
                g=p.loc[p.memory_model.eq(m)&p.input_variant.eq(v)&p.repeat_index.eq(r)].copy()
                if len(g)!=len(t) or set(g[KEY].itertuples(index=False,name=None))!=allkeys: raise ValueError(f'{l}/{m}/{cond}: attempted cohort differs')
                g=g.set_index(KEY).reindex(idx).reset_index()
                for col in ['subject_id','hospital_day',Y,FOLLOW]:
                    if col not in g or not g[col].eq(t[col]).all(): raise ValueError(f'{l}/{m}/{cond}: {col} mismatch')
                if cond!='original' and not g.seed.eq(frames[key(l,m,'original')].seed).all(): raise ValueError(f'{l}/{m}/{cond}: seeds differ from original')
                frames[key(l,m,cond)]=g
                t[key(l,m,cond)]=g[SCORE]
                scored=eligible&g.status.eq('ok')
                coverage.append(dict(llm=l,memory_model=m,condition=cond,eligible_days=int(eligible.sum()),successful_days=int(scored.sum()),eligible_positives=int(t.loc[eligible,Y].sum()),successful_positives=int(t.loc[scored,Y].sum()),coverage=scored.sum()/eligible.sum()))
        print(f'Validated {l}: {len(p):,} attempts, all 20 conditions',flush=True)
    matches={f'{m}__{v}':hashes['llama'].get(f'{m}__{v}.jsonl')==hashes['gemma'].get(f'{m}__{v}.jsonl') and bool(hashes['llama'].get(f'{m}__{v}.jsonl')) for m in MODELS for v in ('original','reformatted','repeated')}
    info['context_hash_matches']=matches; info['context_hashes']=hashes
    info['shared_settings_match']={k:info['llama']['settings'][k]==info['gemma']['settings'][k] for k in ('seed','temperature','num_ctx','num_predict','system_prompt','schema')}
    return t,frames,pd.DataFrame(coverage),info

def rank_analysis(d,names,scope,a):
    b=Boot(d.subject_id,a.n_bootstrap,a.seed); rows=[]; pairs=[]; cache={}
    if d[Y].nunique()!=2: raise ValueError(f'{scope}: no rankable cohort')
    for l,m,c in names:
        z=key(l,m,c); p,r=b.ranks(d[Y],d[z]); cache[(l,m,c)]=(p,r)
        for i,metric in enumerate(('auroc','auprc_average_precision')):
            rows.append(dict(cohort=scope,llm=l,memory_model=m,condition=c,metric=metric,**meta(d),**b.ci(p[i],r[:,i])))
    if all(c=='original' for _,_,c in names):
        for m in MODELS:
            for i,metric in enumerate(('auroc','auprc_average_precision')):
                def get(l,m):
                    p,r=cache[l,m,'original']; return p[i],r[:,i]
                contrasts=[('gemma_minus_llama',delta(get('gemma',m),get('llama',m)))]
                if m!='full_history':
                    g=delta(get('gemma',m),get('gemma','full_history')); l=delta(get('llama',m),get('llama','full_history'))
                    contrasts += [('gemma_vs_full_history',g),('llama_vs_full_history',l),('difference_of_memory_effects_gemma_minus_llama',delta(g,l))]
                for name,(p,r) in contrasts: pairs.append(dict(cohort=scope,memory_model=m,contrast=name,metric=metric,**meta(d),**b.ci(p,r)))
    return rows,pairs

def stability(d,a):
    b=Boot(d.subject_id,a.n_bootstrap,a.seed); rows=[]; pairs=[]; cache={}
    for l in LLMS:
        for m in MODELS:
            x=d[key(l,m,'original')].to_numpy()
            for cond in ('identical','reformatted','repeated'):
                z=d[key(l,m,cond)].to_numpy()
                vals={('mae',None):np.abs(z-x),('exact_agreement',None):z==x}
                vals.update({('alert_switch_rate',th):(z>=th)!=(x>=th) for th in THRESHOLDS})
                for (metric,th),v in vals.items():
                    est=b.mean(v); cache[l,m,cond,metric,th]=est
                    rows.append(dict(llm=l,memory_model=m,condition=cond,metric=metric,threshold=th,**meta(d),**b.ci(*est)))
                if cond!='identical':
                    for metric,th in [('mae',None),*[('alert_switch_rate',th) for th in THRESHOLDS]]:
                        est=delta(cache[l,m,cond,metric,th],cache[l,m,'identical',metric,th]); cache[l,m,cond,'excess_'+metric,th]=est
                        rows.append(dict(llm=l,memory_model=m,condition=cond,metric='excess_'+metric,threshold=th,**meta(d),**b.ci(*est)))
    for l,m,c,metric,th in list(cache):
        if l!='gemma': continue
        est=delta(cache[l,m,c,metric,th],cache['llama',m,c,metric,th]); pairs.append(dict(memory_model=m,condition=c,metric=metric,threshold=th,contrast='gemma_minus_llama',**meta(d),**b.ci(*est)))
    return rows,pairs

def temporal(t,a):
    import evaluate_models as ev
    labs=pd.read_csv(a.input_dir/'patient_daily.csv'); ev.require(labs,ID+LABS,'daily labs'); ev.normalize_keys(labs,'daily labs')
    lab=t[ID].merge(labs[ID+LABS],on=ID,how='outer',validate='one_to_one',indicator=True)
    if not lab['_merge'].eq('both').all(): raise ValueError('Daily labs and target rows differ')
    v=lab[LABS].apply(pd.to_numeric,errors='raise').to_numpy(float)
    if np.isinf(v).any() or (v[np.isfinite(v)]<0).any(): raise ValueError('Invalid daily labs')
    columns=[key(l,m,'original') for l in LLMS for m in MODELS]; allgood=t[columns].notna().all(axis=1)&(t[FOLLOW].eq(1)|t[Y].eq(1))
    adj=t.hadm_id.eq(t.hadm_id.shift())&t.subject_id.eq(t.subject_id.shift())&t.cutoff.diff().eq(pd.Timedelta(days=1))&t.hospital_day.diff().eq(1)
    r=np.flatnonzero((adj&allgood&allgood.shift(fill_value=False)).to_numpy()); prev=r-1
    p,q=v[prev],v[r]; shared=np.isfinite(p)&np.isfinite(q); comp=(np.isfinite(p)==np.isfinite(q)).all(axis=1)&(shared.sum(axis=1)>=2)
    scale=np.maximum(np.abs(p),np.abs(q)); rel=np.divide(np.abs(p-q),scale,out=np.zeros_like(p),where=shared&(scale>0)); stable=comp&(rel.max(axis=1)<=.1+1e-12)
    strata={'all_pairs':np.ones(len(r),bool),'comparable_panels':comp,'stable_10pct':stable,'changed_10pct':comp&~stable,'no_current_selected_labs':~np.isfinite(q).any(axis=1)}
    rows=[]; pairs=[]
    for stratum,mask in strata.items():
        rr,pp=r[mask],prev[mask]
        if not len(rr): continue
        ids=t.subject_id.to_numpy()[rr]; b=Boot(ids,a.n_bootstrap,a.seed); info=dict(stratum=stratum,n_pairs=len(rr),n_patients=len(np.unique(ids)),current_positive_pairs=int(t[Y].to_numpy()[rr].sum())); cache={}
        for l in LLMS:
            for m in MODELS:
                s=t[key(l,m,'original')].to_numpy(); x,z=s[pp],s[rr]
                metrics={('mae',None):np.abs(z-x),**{('alert_switch_rate',th):(z>=th)!=(x>=th) for th in THRESHOLDS}}
                for (metric,th),v in metrics.items():
                    est=b.mean(v); cache[l,m,metric,th]=est; rows.append(dict(llm=l,memory_model=m,metric=metric,threshold=th,**info,**b.ci(*est)))
        for l,m,metric,th in cache:
            if l=='gemma': pairs.append(dict(memory_model=m,metric=metric,threshold=th,contrast='gemma_minus_llama',**info,**b.ci(*delta(cache[l,m,metric,th],cache['llama',m,metric,th]))))
    return rows,pairs

def efficiency(d,frames):
    import evaluate_models as ev
    rows=[]
    for l in LLMS:
        for m in MODELS:
            g=frames[key(l,m,'original')].loc[d.index]
            row=dict(llm=l,memory_model=m,**ev.metrics(g,.5)); rows.append(row)
    for row in rows:
        ref=next(r for r in rows if r['llm']==row['llm'] and r['memory_model']=='full_history')
        for col in ('avg_prediction_input_tokens','avg_total_llm_tokens','avg_prediction_seconds'):
            row[col+'_reduction_pct']=100*(1-row[col]/ref[col]) if ref[col]>0 else np.nan
    return rows

def subgroups(d,a):
    import evaluate_models as ev
    s=pd.read_csv(a.subgroups); ev.require(s,['subject_id','hadm_id']+FACTORS,'subgroups')
    if s.hadm_id.duplicated().any() or not s[FACTORS].isin([0,1]).all().all(): raise ValueError('Invalid subgroup data')
    j=d.merge(s[['subject_id','hadm_id']+FACTORS],on=['subject_id','hadm_id'],how='left',validate='many_to_one')
    if j[FACTORS].isna().any().any(): raise ValueError('Missing subgroup assignments')
    rows=[]
    for f in FACTORS:
        for level in (0,1):
            g=j[j[f].eq(level)]; pp=g.loc[g[Y].eq(1),'subject_id'].nunique()
            for l in LLMS:
                for m in MODELS:
                    # Small groups are omitted from score reporting; counts stay local.
                    auc,ap=Ranker(g[Y],g[key(l,m,'original')]).calc(np.ones(len(g))) if pp>=10 and g[Y].nunique()==2 else (np.nan,np.nan)
                    rows.append(dict(subgroup=f,level=level,llm=l,memory_model=m,**meta(g),positive_patients=pp,few_positive_patients=pp<10,auroc=auc,auprc_average_precision=ap))
    return rows

def figures(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names=['Full history','Sliding window','Mem0','Letta','OptMem']; colors={'llama':'#376b91','gemma':'#bf7041'}
    def forest(df,metric,filename,xlabel,ref=None):
        fig,ax=plt.subplots(figsize=(8,4.5))
        for l,off in [('llama',-.13),('gemma',.13)]:
            s=df[df.llm.eq(l)].set_index('memory_model').reindex(MODELS)
            y=np.arange(5)+off
            ax.hlines(y,s.ci_lower,s.ci_upper,color=colors[l],lw=1.8); ax.scatter(s.estimate,y,color=colors[l],label='Llama 3.2 3B' if l=='llama' else 'Gemma 4 31B',s=35)
        if ref is not None: ax.axvline(ref,color='gray',ls='--',lw=1)
        ax.set_yticks(range(5),names); ax.invert_yaxis(); ax.set_xlabel(xlabel); ax.legend(); fig.tight_layout(); fig.savefig(out/filename,dpi=220); plt.close(fig)
    p=pd.read_csv(out/'performance_ci.csv'); p=p[(p.cohort=='original_common')&(p.condition=='original')]
    for metric,ref in [('auroc',.5),('auprc_average_precision',p.prevalence.iloc[0])]: forest(p[p.metric.eq(metric)],metric,metric+'_cross_llm.png',metric.replace('_',' ').upper(),ref)
    s=pd.read_csv(out/'stability_ci.csv')
    for c in ('identical','reformatted','repeated'):
        forest(s[s.metric.eq('mae')&s.condition.eq(c)],'mae',c+'_cross_llm.png','Mean absolute probability change')
    t=pd.read_csv(out/'temporal_ci.csv')
    forest(t[t.metric.eq('mae')&t.stratum.eq('all_pairs')],'mae','temporal_cross_llm.png','Consecutive-day mean absolute change')
    e=pd.read_csv(out/'efficiency_comparison.csv'); fig,ax=plt.subplots(figsize=(8,4.5))
    for l,off in [('llama',-.18),('gemma',.18)]:
        q=e[e.llm.eq(l)].set_index('memory_model').reindex(MODELS)
        ax.bar(np.arange(5)+off,q.avg_prediction_input_tokens_reduction_pct,width=.36,color=colors[l],label=l)
    ax.set_xticks(range(5),names,rotation=15); ax.set_ylabel('Input token reduction vs own Full History (%)'); ax.legend(); fig.tight_layout(); fig.savefig(out/'input_token_reduction.png',dpi=220); plt.close(fig)

def self_test():
    from sklearn.metrics import roc_auc_score,average_precision_score
    rng=np.random.default_rng(2)
    for _ in range(25):
        y=rng.integers(0,2,100); s=rng.integers(0,8,100); w=rng.integers(0,4,100)
        np.testing.assert_allclose(Ranker(y,s).calc(w),[roc_auc_score(y,s,sample_weight=w),average_precision_score(y,s,sample_weight=w)],atol=1e-12)
    b=Boot(np.repeat(np.arange(20),3),100,42); x=np.arange(60)/60
    p,r=delta(b.mean(x+.25),b.mean(x)); np.testing.assert_allclose(p,.25); np.testing.assert_allclose(r,.25)
    print('Weighted rank and patient-cluster paired bootstrap tests passed.')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('.')); p.add_argument('--targets',type=Path,default=Path('patient_histories/prediction_targets.csv')); p.add_argument('--input-dir',type=Path,default=Path('cleaned_labeled_sql')); p.add_argument('--subgroups',type=Path,default=Path('cleaned_labeled_sql/subgroups.csv'))
    p.add_argument('--llama-config',type=Path,default=Path('evaluation_stability_3b/evaluation_config.json')); p.add_argument('--gemma-config',type=Path,default=Path('evaluation_stability_gemma31b/evaluation_config.json')); p.add_argument('--out',type=Path,default=Path('evaluation_cross_llm_memory')); p.add_argument('--n-bootstrap',type=int,default=2000); p.add_argument('--seed',type=int,default=42); p.add_argument('--self-test',action='store_true'); a=p.parse_args()
    if a.self_test: self_test(); return
    if a.n_bootstrap<20 or a.seed<0: p.error('Use at least 20 bootstrap draws and a nonnegative seed')
    if a.out.exists(): p.error('Output exists; choose a fresh directory')
    for field in ('targets','input_dir','subgroups','llama_config','gemma_config'): setattr(a,field,a.root/getattr(a,field))
    os.umask(0o077)
    t,frames,cov,info=load(a); eligible=t[FOLLOW].eq(1)|t[Y].eq(1)
    original=[(l,m,'original') for l in LLMS for m in MODELS]; all_conditions=[(l,m,c) for l in LLMS for m in MODELS for c in CONDITIONS]
    d=t.loc[eligible&t[[key(*z) for z in original]].notna().all(axis=1)]; g=t.loc[eligible&t[[key(*z) for z in all_conditions]].notna().all(axis=1)]
    print('Original common cohort:',meta(d),flush=True); print('Global stability cohort:',meta(g),flush=True)
    r1,p1=rank_analysis(d,original,'original_common',a); r2,p2=rank_analysis(g,original,'stability_common',a)
    print('Performance bootstrap complete',flush=True)
    st,sp=stability(g,a); print('Perturbation bootstrap complete',flush=True)
    te,tp=temporal(t,a); print('Temporal bootstrap complete',flush=True)
    ef=efficiency(d,frames); sub=subgroups(d,a)
    a.out.mkdir(parents=True,mode=0o700)
    tables={'performance_ci':r1+r2,'paired_performance_differences':p1+p2,'stability_ci':st,'paired_stability_differences':sp,'temporal_ci':te,'paired_temporal_differences':tp,'efficiency_comparison':ef,'subgroup_metrics':sub,'prediction_coverage':cov,'cohorts':[dict(cohort='eligible',**meta(t.loc[eligible])),dict(cohort='original_common',**meta(d)),dict(cohort='stability_common',**meta(g))]}
    for name,rows in tables.items(): pd.DataFrame(rows).to_csv(a.out/(name+'.csv'),index=False)
    info.update(n_bootstrap=a.n_bootstrap,seed=a.seed,notes=['Same patient-day keys and same bootstrap patient weights within each cohort. All 10 original configurations matched; all 40 configurations matched for stability. Temporal pairs are adjacent eligible days within the same admission, matched across all 10 original configurations.','Paired intervals conditional on saved predictions; no refitting, exploratory, unadjusted for multiple testing.','Context hashes and settings reported, not proof of controlled size-only comparison; different tokenizers/backends and memory construction provenance may differ.','Efficiency includes recorded memory construction costs when complete, not necessarily new work; runtime depends on hardware.','Temporal variation may be legitimate; stable measured labs are not proof of clinical stability. Alert thresholds exploratory, not validated.','Subgroup scores descriptive only, omitted below ten positive patients. No causal or clinical deployment claims. Aggregate output only; review data-use and small cell restrictions before export.'])
    (a.out/'comparison_config.json').write_text(json.dumps(info,indent=2,default=str)); figures(a.out); print(f'Done: {a.out}',flush=True)

if __name__=='__main__': main()
