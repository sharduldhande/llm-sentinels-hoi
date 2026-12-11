#!/usr/bin/env python3
"""CPU-only paired patient-cluster inference on saved MIMIC-IV outputs.
Run inside an approved research environment with both models' checkpoints.
Writes only aggregate results. No model inference, networking, or patient rows exported.
"""
import argparse, json, os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
KEY=['subject_id','hadm_id','hospital_day']; Y='hoi_next_24h'; F='full_24h_followup'; S='infection_probability'
MODES=['today','window3','prior_score','assessment','assessment_window3']
POLICIES=['periodic2','cart']
def require(ok,msg):
    if not ok: raise ValueError(msg)
def normalize(d,cols=KEY):
    d=d.copy()
    for c in cols:
        z=pd.to_numeric(d[c],errors='raise'); require(z.notna().all() and z.gt(0).all() and (z%1==0).all(),'Invalid identity or day'); d[c]=z.astype('int64')
    if 'cutoff' in d: d['cutoff']=pd.to_datetime(d.cutoff,errors='raise')
    require(not d.duplicated(cols).any(),'Duplicate keys'); return d

def strict_join(a,b,keys,tag):
    q=a.merge(b,on=keys,how='outer',indicator=True,validate='one_to_one'); require(q._merge.eq('both').all(),f'Key coverage mismatch: {tag}'); return q.drop(columns='_merge')

def checked_scores(x):
    x=pd.to_numeric(x,errors='raise'); require(x.notna().all() and x.between(0,1).all(),'Invalid risk probability'); return x

def primary(root,model,targets):
    d=targets.copy()
    for mode in MODES:
        p=root/f'patient_memory_{model}'/'restricted'/f'{mode}_predictions.csv'
        z=normalize(pd.read_csv(p,usecols=KEY+['cutoff','status',S])); require(z.status.eq('ok').all(),'Non-successful primary predictions'); z[S]=checked_scores(z[S]); z=strict_join(targets[KEY+['cutoff']],z[KEY+['cutoff',S]],KEY+['cutoff'],f'{model}/{mode}'); d=d.merge(z[KEY+[S]].rename(columns={S:f'{model}_{mode}'}),on=KEY,validate='one_to_one')
    return d

def states(root,model,kind,admissions):
    folder=root/f'evaluation_{model}_{kind}'/'restricted'; require(folder.is_dir(),f'Missing {model} {kind} restricted checkpoint folder')
    rows=[]; files=list(folder.glob('*.json')); require(bool(files),f'No {model}/{kind} checkpoints')
    for path in files:
        hadm=int(path.stem); require(hadm in admissions,'Unknown admission'); obj=json.loads(path.read_text(encoding='utf-8')); require(isinstance(obj,dict),'Unexpected checkpoint format')
        for r in obj.values():
            # Explicit field allowlist; never retain or write assessment text.
            q={k:r[k] for k in ['hospital_day',S]}; q.update(subject_id=admissions[hadm],hadm_id=hadm)
            fields={'cart_memory':['policy','cutoff','refresh'],'consistency':['mode','variant','saved_score'],'propagation':['branch','step','saved_score']}[kind]
            q.update({k:r[k] for k in fields}); rows.append(q)
    d=pd.DataFrame(rows); d[S]=checked_scores(d[S]); return d

def audit_gate(d,targets,model):
    result=targets[KEY+['cutoff']].copy()
    for policy in POLICIES:
        z=normalize(d[d.policy.eq(policy)][KEY+['cutoff',S,'refresh']]); require(z.refresh.isin([True,False]).all(),'Invalid refresh flag'); z=strict_join(targets[KEY+['cutoff']],z,KEY+['cutoff'],f'{model}/{policy}'); result=result.merge(z[KEY+[S,'refresh']].rename(columns={S:f'{model}_{policy}','refresh':f'{model}_{policy}_refresh'}),on=KEY,validate='one_to_one')
    return result.drop(columns='cutoff')

def rank(y,s,w=None): return np.array([roc_auc_score(y,s,sample_weight=w),average_precision_score(y,s,sample_weight=w)])
def bootstrap_rank(d,contrasts,n,seed):
    y=d[Y].to_numpy(); _,ix=np.unique(d.subject_id,return_inverse=True); k=ix.max()+1; rng=np.random.default_rng(seed); cols=sorted(set(c for _,terms in contrasts for c,_ in terms)); scores={c:d[c].to_numpy() for c in cols}; point={c:rank(y,s) for c,s in scores.items()}; reps={name:[] for name,_ in contrasts}
    for _ in range(n):
        w=np.bincount(rng.integers(0,k,k),minlength=k)[ix];
        if w[y==1].sum()==0 or w[y==0].sum()==0: continue
        v={c:rank(y,s,w) for c,s in scores.items()}
        for name,terms in contrasts: reps[name].append(sum(sign*v[c] for c,sign in terms))
    out=[]
    for name,terms in contrasts:
        pt=sum(sign*point[c] for c,sign in terms); arr=np.asarray(reps[name]); require(len(arr)>0,'No valid bootstrap samples'); low,high=np.quantile(arr,[.025,.975],axis=0)
        for j,metric in enumerate(['auroc','ap']): out.append(dict(contrast=name,metric=metric,estimate=pt[j],ci_low=low[j],ci_high=high[j],n_days=len(d),positives=int(y.sum()),n_patients=k,valid_bootstraps=len(arr)))
    return out

def mean_boot(d,col,n,seed):
    a=d.groupby('subject_id')[col].agg(['sum','count']); s=a['sum'].to_numpy(); c=a['count'].to_numpy(); rng=np.random.default_rng(seed); k=len(a); vals=[]
    for _ in range(n):
        ix=rng.integers(0,k,k); vals.append(s[ix].sum()/c[ix].sum())
    lo,hi=np.quantile(vals,[.025,.975]); return dict(estimate=d[col].mean(),ci_low=lo,ci_high=hi,n_rows=len(d),n_patients=k,valid_bootstraps=n)

def cons(d):
    d=d.copy(); d['abs']=(d[S]-checked_scores(d.saved_score)).abs(); q=d.pivot(index=KEY+['mode'],columns='variant',values='abs').reset_index(); require(q[['identical','reformatted','duplicated']].notna().all().all(),'Incomplete consistency sample'); z=[]
    for v in ['reformatted','duplicated']:
        q['excess']=q[v]-q.identical; p=q.pivot(index=KEY,columns='mode',values='excess').reset_index(); require(p[['assessment_window3','window3']].notna().all().all(),'Incomplete consistency contrast'); p['effect']=p.assessment_window3-p.window3; p['variant']=v; z.append(p[KEY+['variant','effect']])
    return pd.concat(z,ignore_index=True)

def prop(d):
    q=d.pivot(index=KEY+['step'],columns='branch',values=S).reset_index(); require(q[['control','risk_low','risk_high']].notna().all().all(),'Incomplete propagation sample'); out=[]
    for b in ['risk_low','risk_high']:
        z=q[KEY+['step']].copy(); z['branch']=b; z['signed']=q[b]-q.control; z['absolute']=z.signed.abs(); out.append(z)
    return pd.concat(out,ignore_index=True)

def cart_audit(left,right):
    def load(p):
        q=pd.read_csv(p/'restricted/cart_predictions.csv',usecols=['subject_id','hadm_id','cutoff','fold','cumulative']); q['cutoff']=pd.to_datetime(q.cutoff,errors='raise'); require(not q.duplicated(['subject_id','hadm_id','cutoff']).any(),'Duplicate CART days'); q['cumulative']=checked_scores(q.cumulative); t=json.loads((p/'restricted/tuning.json').read_text()); th={int(x['fold']):float(x['gate_threshold']) for x in t if x['model']=='cumulative'}; require(len(th)==5,'Missing thresholds'); q['threshold']=q.fold.map(th); require(q.threshold.notna().all(),'Missing fold threshold'); return q
    q=strict_join(load(left),load(right),['subject_id','hadm_id','cutoff'],'CART inputs'); return dict(cart_days=len(q),fold_mismatches=int((q.fold_x!=q.fold_y).sum()),max_abs_cart_score_difference=float((q.cumulative_x-q.cumulative_y).abs().max()),max_abs_threshold_difference=float((q.threshold_x-q.threshold_y).abs().max()),risk_trigger_mismatches=int(((q.cumulative_x>=q.threshold_x)!=(q.cumulative_y>=q.threshold_y)).sum()))

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--llama-root',type=Path,default=Path('.')); p.add_argument('--gemma-root',type=Path,default=Path('.')); p.add_argument('--targets',type=Path,default=Path('patient_histories/prediction_targets.csv')); p.add_argument('--gemma-targets',type=Path,default=None,help='Optional independently retained Gemma target file for identity check'); p.add_argument('--llama-cart',type=Path); p.add_argument('--gemma-cart',type=Path); p.add_argument('--out',type=Path,required=True); p.add_argument('--bootstrap',type=int,default=2000); p.add_argument('--seed',type=int,default=42); a=p.parse_args(); os.umask(0o077); require(a.bootstrap>0,'Positive bootstrap count required'); require(not a.out.exists(),'Use a new output folder'); require(bool(a.llama_cart)==bool(a.gemma_cart),'Supply both CART directories or neither')
    t=normalize(pd.read_csv(a.targets,usecols=KEY+['cutoff',Y,F])); require(t[Y].isin([0,1]).all() and t[F].isin([0,1]).all(),'Nonbinary outcome/followup'); require(t.groupby('hadm_id').subject_id.nunique().eq(1).all(),'Admission identity inconsistent'); require(t.groupby('hadm_id')[Y].sum().le(1).all(),'Multiple positive days');
    if a.gemma_targets:
        other=normalize(pd.read_csv(a.gemma_targets,usecols=KEY+['cutoff',Y,F])); q=strict_join(t,other,KEY+['cutoff'],'independent target files'); require(q[Y+'_x'].eq(q[Y+'_y']).all() and q[F+'_x'].eq(q[F+'_y']).all(),'Target values differ')
    roots={'llama':a.llama_root,'gemma':a.gemma_root}; admissions=t.set_index('hadm_id').subject_id.to_dict(); audit={'attempted_days':len(t),'admissions':t.hadm_id.nunique(),'patients':t.subject_id.nunique(),'eligible_days':int((t[F].eq(1)|t[Y].eq(1)).sum()),'positives':int(t[Y].sum()),'independent_target_file_verified':bool(a.gemma_targets)}
    require((audit['attempted_days'],audit['admissions'],audit['patients'],audit['eligible_days'],audit['positives'])==(7202,1000,990,6254,51),'Unexpected study cohort; do not mix results')
    d=t.copy()
    for model,root in roots.items():
        q=primary(root,model,t); d=d.merge(q[KEY+[f'{model}_{m}' for m in MODES]],on=KEY,validate='one_to_one'); q=audit_gate(states(root,model,'cart_memory',admissions),t,model); d=d.merge(q,on=KEY,validate='one_to_one')
    for policy in POLICIES:
        audit[policy+'_refresh_mask_mismatches']=int((d[f'llama_{policy}_refresh']!=d[f'gemma_{policy}_refresh']).sum())
    if a.llama_cart: audit.update(cart_audit(a.llama_cart,a.gemma_cart))
    d=d[d[F].eq(1)|d[Y].eq(1)].sort_values(KEY).reset_index(drop=True); contrasts=[]
    for tag,ref,alt in [('memory_same_window','window3','assessment_window3'),('memory_today','today','assessment'),('prior_score','today','prior_score'),('periodic_vs_daily','assessment','periodic2'),('cart_vs_daily','assessment','cart'),('cart_vs_periodic','periodic2','cart')]:
        l=[('llama_'+alt,1),('llama_'+ref,-1)]; g=[('gemma_'+alt,1),('gemma_'+ref,-1)]; contrasts.extend([(tag+'_llama',l),(tag+'_gemma',g),(tag+'_interaction_gemma_minus_llama',g+[(c,-s) for c,s in l])])
    print('Computing paired ranking contrasts on CPU...',flush=True); results=bootstrap_rank(d,contrasts,a.bootstrap,a.seed); aux=[]
    # Same adjacent observations for both model configurations.
    prev=d.groupby('hadm_id').hospital_day.shift(); z=d.loc[d.hospital_day.sub(prev).eq(1),KEY].copy()
    for m in roots:
        for mode in ('window3','assessment_window3','today','assessment','prior_score'):
            z[m+'_'+mode]=d.groupby('hadm_id')[m+'_'+mode].diff().abs().loc[z.index]
    for tag,ref,alt in [('temporal_memory_same_window','window3','assessment_window3'),('temporal_memory_today','today','assessment'),('temporal_prior_score','today','prior_score')]:
        z['effect']=(z['gemma_'+alt]-z['gemma_'+ref])-(z['llama_'+alt]-z['llama_'+ref]); aux.append(dict(contrast=tag,**mean_boot(z,'effect',a.bootstrap,a.seed)))
    l=cons(states(a.llama_root,'llama','consistency',admissions)); g=cons(states(a.gemma_root,'gemma','consistency',admissions)); q=strict_join(l,g,KEY+['variant'],'consistency anchors'); q['effect']=q.effect_y-q.effect_x
    for v,h in q.groupby('variant'): aux.append(dict(contrast='consistency_interaction_'+v,**mean_boot(h,'effect',a.bootstrap,a.seed)))
    l=prop(states(a.llama_root,'llama','propagation',admissions)); g=prop(states(a.gemma_root,'gemma','propagation',admissions)); q=strict_join(l,g,KEY+['step','branch'],'propagation anchors')
    for (step,branch),h in q.groupby(['step','branch']):
        for metric in ['signed','absolute']:
            h=h.copy(); h['effect']=h[metric+'_y']-h[metric+'_x']; aux.append(dict(contrast=f'propagation_{branch}_day{step}_{metric}_gemma_minus_llama',**mean_boot(h,'effect',a.bootstrap,a.seed)))
    a.out.mkdir(parents=True); pd.DataFrame(results).to_csv(a.out/'paired_ranking_contrasts.csv',index=False); pd.DataFrame(aux).to_csv(a.out/'paired_stability_contrasts.csv',index=False); (a.out/'cohort_and_policy_audit.json').write_text(json.dumps(audit,indent=2,default=lambda x:int(x))); print('Finished. Aggregate outputs only; review before sharing.')
if __name__=='__main__': main()
