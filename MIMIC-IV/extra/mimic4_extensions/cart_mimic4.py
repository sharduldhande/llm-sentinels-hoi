#!/usr/bin/env python3
"""MIMIC-IV only: longitudinal CART and retrospective selective-refresh replay.
Run in approved environment. Patient-level predictions and trees stay restricted.
"""
import argparse, json, os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedKFold
KEY=['hadm_id','cutoff']; Y='hoi_next_24h'; F='full_24h_followup'; S='infection_probability'
LABS=['wbc','neutrophils_pct','crp','lactate','creatinine','glucose','platelets','hemoglobin','sodium','bicarbonate']
BASE=['age','hospital_day']+LABS+['gender']

def keys(d):
    d=d.copy(); d['cutoff']=pd.to_datetime(d.cutoff,errors='raise');
    for c in ['hadm_id','subject_id','hospital_day']:
        if c in d:
            z=pd.to_numeric(d[c],errors='raise'); assert z.notna().all() and (z%1==0).all() and (z>0).all(); d[c]=z.astype('int64')
    if d.duplicated(KEY).any() or d.cutoff.isna().any(): raise ValueError('Duplicate or missing daily keys')
    return d

def load_data(a):
    raw=keys(pd.read_csv(a.input_dir/'patient_daily.csv'))[KEY+['subject_id']+BASE]
    labels=keys(pd.read_csv(a.input_dir/'infection_labels.csv'))[KEY+[Y,F]]
    d=raw.merge(labels,on=KEY,how='outer',indicator=True,validate='one_to_one')
    if not d._merge.eq('both').all() or not d[Y].isin([0,1]).all() or not d[F].isin([0,1]).all(): raise ValueError('Invalid daily/label match')
    d=d.drop(columns='_merge').sort_values(KEY).reset_index(drop=True)
    if d.groupby('hadm_id').subject_id.nunique().gt(1).any(): raise ValueError('Admission belongs to multiple patients')
    for _, g in d.groupby('hadm_id'):
        if g.hospital_day.iloc[0]!=1 or not g.hospital_day.diff().iloc[1:].eq(1).all() or not g.cutoff.diff().iloc[1:].eq(pd.Timedelta(days=1)).all() or g[Y].sum()>1 or g[Y].iloc[:-1].any(): raise ValueError('Unexpected chronology or target')
    for col in BASE[:-1]: d[col]=pd.to_numeric(d[col],errors='raise').replace([np.inf,-np.inf],np.nan)
    d.gender=d.gender.fillna('Unknown').astype(str)
    # Work with observed data before forward filling. Only past/current observations.
    rawlab=d[LABS].copy(); history=[]; recent=[]
    for c in LABS:
        g=rawlab[c].groupby(d.hadm_id,sort=False)
        d[c+'_observed']=rawlab[c].notna().astype(int)
        d[c+'_last']=g.ffill(); d[c+'_lag1']=g.shift(1); d[c+'_lag2']=g.shift(2)
        d[c+'_delta']=rawlab[c]-d[c+'_lag1']
        d[c+'_mean3']=g.transform(lambda v:v.rolling(3,min_periods=1).mean())
        d[c+'_mean_to_date']=g.transform(lambda v:v.expanding(min_periods=1).mean())
        d[c+'_max_to_date']=g.cummax().groupby(d.hadm_id).ffill()
        d[c+'_count_to_date']=rawlab[c].notna().groupby(d.hadm_id).cumsum()
        recent.extend([c+'_observed',c+'_lag1',c+'_lag2',c+'_delta',c+'_mean3'])
        history.extend([c+'_last',c+'_mean_to_date',c+'_max_to_date',c+'_count_to_date'])
    d=d.loc[d[F].eq(1)|d[Y].eq(1)].copy()
    folds=keys(pd.read_csv(a.folds)); req=KEY+['subject_id','hospital_day',Y,F,'fold']; folds=folds[req]
    m=d.merge(folds,on=KEY,how='outer',suffixes=('','_old'),indicator=True,validate='one_to_one')
    if not m._merge.eq('both').all() or any(not m[c].eq(m[c+'_old']).all() for c in ['subject_id','hospital_day',Y,F]): raise ValueError('Original fold keys or labels differ; do not mix cohorts')
    if m.groupby('subject_id').fold.nunique().gt(1).any() or sorted(m.fold.unique())!=list(range(1,6)): raise ValueError('Expected five patient-disjoint original folds')
    d=m.drop(columns=['_merge']+[c+'_old' for c in ['subject_id','hospital_day',Y,F]]).sort_values(KEY).reset_index(drop=True)
    return d, {'today':BASE,'window3':BASE+recent,'cumulative':BASE+recent+history}

def model(cols, params, seed):
    num=[c for c in cols if c!='gender']
    prep=ColumnTransformer([('num',SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),num),('gender',OneHotEncoder(handle_unknown='ignore'),['gender'])])
    return Pipeline([('prep',prep),('tree',DecisionTreeClassifier(random_state=seed,criterion='gini',**params))])

def scores(m,x): return m.predict_proba(x)[:,list(m.classes_).index(1)]

def rank(y,s):
    return {'auroc':float(roc_auc_score(y,s)), 'ap':float(average_precision_score(y,s))} if len(np.unique(y))==2 else {'auroc':np.nan,'ap':np.nan}

def choose(tr,cols,seed):
    # inner patient-disjoint tuning; fixed grid, pooled held-out AP selection.
    pts=tr.groupby('subject_id')[Y].max(); n=min(3,int(pts.value_counts().min()))
    if n<2: raise ValueError('Too few positive patients for inner CV')
    splits=list(StratifiedKFold(n_splits=n,shuffle=True,random_state=seed).split(pts.index,pts.values))
    grid=[dict(max_depth=depth,min_samples_leaf=leaf,class_weight=w,ccp_alpha=alpha) for depth,leaf in [(3,40),(5,20),(6,30)] for w in [None,'balanced'] for alpha in [0.,.0005]]
    best=None
    for p in grid:
        pred=np.empty(len(tr))
        for _,v in splits:
            mask=tr.subject_id.isin(pts.index[v]).to_numpy(); fit=model(cols,p,seed).fit(tr.loc[~mask,cols],tr.loc[~mask,Y]); pred[mask]=scores(fit,tr.loc[mask,cols])
        ap=average_precision_score(tr[Y],pred)
        if best is None or ap>best[0]: best=(ap,p,pred)
    return best

def read_llm(path, memory):
    p=pd.read_csv(path); p=p[(p.memory_model==memory)&(p.input_variant=='original')&(p.repeat_index==1)].copy(); p=keys(p)
    if p.empty or not p.status.isin(['ok','failed']).all(): raise ValueError('Unexpected prediction file')
    p[S]=pd.to_numeric(p[S],errors='coerce'); ok=p.status.eq('ok')
    if not ok.eq(p[S].notna()).all() or not p.loc[ok,S].between(0,1).all(): raise ValueError('Invalid prediction statuses/scores')
    p['tokens']=p[['prediction_input_tokens','prediction_output_tokens']].apply(pd.to_numeric,errors='coerce').sum(axis=1,min_count=2)
    # For full history and sliding only, memory construction consumes no LLM tokens.
    if memory not in ['full_history','sliding_window']: raise ValueError('Replay is restricted to full/sliding memory')
    if p.loc[ok,'tokens'].isna().any() or (p.loc[ok,'tokens']<0).any(): raise ValueError('Missing token accounting')
    return p[KEY+['subject_id','hospital_day',S,'tokens']]

def replay(g,policy,q,max_age=3):
    out=[]; refresh=[]; last=None; last_t=None; prev_day=None
    for r in g.itertuples(index=False):
        gap=prev_day is None or r.hospital_day!=prev_day+1
        age=999 if last_t is None else r.hospital_day-last_t
        use=gap or age>=max_age or (policy=='cart' and r.cart_score>=r.gate_threshold) or (policy=='daily')
        if use: last=r.reference_score; last_t=r.hospital_day
        out.append(last); refresh.append(use); prev_day=r.hospital_day
    return np.asarray(out),np.asarray(refresh)

def metric_row(d,col,**extra):
    return dict(**extra,n_days=len(d),positives=int(d[Y].sum()),prevalence=float(d[Y].mean()),**rank(d[Y],d[col]))

def boot(d,ref,alt,n,seed):
    if not n: return {}
    rng=np.random.default_rng(seed); groups=list(d.groupby('subject_id').indices.values()); y=d[Y].to_numpy(); r=d[ref].to_numpy(); a=d[alt].to_numpy(); dif=[]
    for _ in range(n):
        ix=np.concatenate([groups[i] for i in rng.integers(0,len(groups),len(groups))]);
        if np.unique(y[ix]).size!=2: continue
        x=rank(y[ix],r[ix]); z=rank(y[ix],a[ix]); dif.append([z['auroc']-x['auroc'],z['ap']-x['ap']])
    if not dif:return {'valid_bootstraps':0}
    ci=np.quantile(dif,[.025,.975],axis=0)
    return dict(valid_bootstraps=len(dif),delta_auroc_low=ci[0,0],delta_auroc_high=ci[1,0],delta_ap_low=ci[0,1],delta_ap_high=ci[1,1])

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--input-dir',type=Path,default=Path('cleaned_labeled_sql')); p.add_argument('--folds',type=Path,default=Path('evaluation_logistic_regression/logistic_predictions.csv')); p.add_argument('--out',type=Path,default=Path('evaluation_cart_extension')); p.add_argument('--llm',action='append',nargs=2,metavar=('NAME','CSV'),default=[]); p.add_argument('--memory',choices=['full_history','sliding_window'],default='full_history'); p.add_argument('--bootstrap',type=int,default=2000); p.add_argument('--seed',type=int,default=42); a=p.parse_args(); os.umask(0o077)
    if a.out.exists(): raise SystemExit('Choose a new --out; original results are never overwritten.')
    a.out.mkdir(parents=True); private=a.out/'restricted'; private.mkdir(); d,fs=load_data(a); metrics=[]; settings=[]
    for name,cols in fs.items():
        d[name]=np.nan; d[name+'_threshold']=np.nan
        for k in sorted(d.fold.unique()):
            tr=d.loc[d.fold!=k].reset_index(drop=True); te=d.loc[d.fold==k]; ap,params,inner=choose(tr,cols,a.seed+int(k)); fit=model(cols,params,a.seed+int(k)).fit(tr[cols],tr[Y]); d.loc[te.index,name]=scores(fit,te[cols]); threshold=float(np.quantile(inner,.5)); d.loc[te.index,name+'_threshold']=threshold
            settings.append(dict(model=name,fold=int(k),inner_ap=ap,gate_threshold=threshold,**params)); (private/f'{name}_fold{k}_rules.txt').write_text(export_text(fit['tree'],feature_names=list(fit['prep'].get_feature_names_out())),encoding='utf-8')
        metrics.append(metric_row(d,name,model='CART_'+name,cohort='eligible'))
        print('Finished CART',name,flush=True)
    # Use intersection of successful reference scores for fair LLM comparisons.
    common=d.copy(); references=[]
    for name,path in a.llm:
        if not name.isidentifier() or name in common or name+'_tokens' in common: raise ValueError('Use unique simple model names')
        z=read_llm(path,a.memory); m=d[KEY+['subject_id','hospital_day']].merge(z,on=KEY,how='left',suffixes=('','_llm'),validate='one_to_one',indicator=True)
        if not m._merge.eq('both').all() or not m.subject_id.eq(m.subject_id_llm).all() or not m.hospital_day.eq(m.hospital_day_llm).all(): raise ValueError('Reference coverage/identity mismatch')
        common=common.merge(z[KEY+[S,'tokens']].rename(columns={S:name,'tokens':name+'_tokens'}),on=KEY,validate='one_to_one'); references.append(name)
    if references:
        common=common.dropna(subset=references).sort_values(KEY).reset_index(drop=True)
        if common.empty: raise ValueError('No common reference scores')
        for c in fs: metrics.append(metric_row(common,c,model='CART_'+c,cohort='matched'))
        for name in references:
            common['reference_score']=common[name]; common['cart_score']=common['cumulative']; common['gate_threshold']=common['cumulative_threshold']; token=common[name+'_tokens'].to_numpy(); baseline=float(token.sum());
            for policy,age in [('daily',1),('periodic2',2),('periodic3',3),('cart',3)]:
                col=name+'_'+policy; result=[]; flags=[]
                for _,g in common.groupby('hadm_id',sort=False):
                    s,f=replay(g,policy,.5,age); result.extend(s); flags.extend(f)
                common[col]=result; flags=np.array(flags); common[col+'_refresh']=flags; paid=float(token[flags].sum()); row=metric_row(common,col,model=col,cohort='matched'); row.update(refresh_calls=int(flags.sum()),call_savings=1-flags.mean(),token_savings=(1-paid/baseline) if baseline else np.nan,mean_tokens=paid/len(common)); row.update(delta_auroc=row['auroc']-rank(common[Y],common[name])['auroc'],delta_ap=row['ap']-rank(common[Y],common[name])['ap']);
                # Fixed exploratory comparisons, same patient bootstrap draws.
                if policy!='daily': row.update(boot(common,name,col,a.bootstrap,a.seed))
                metrics.append(row)
            print('Finished replay',name,flush=True)
        common.to_csv(private/'matched_replay.csv',index=False)
    d[KEY+['subject_id',Y,'fold']+list(fs)].to_csv(private/'cart_predictions.csv',index=False)
    pd.DataFrame(metrics).to_csv(a.out/'metrics.csv',index=False); (private/'tuning.json').write_text(json.dumps(settings,indent=2)); (a.out/'config.json').write_text(json.dumps({'memory':a.memory,'bootstrap':a.bootstrap,'seed':a.seed,'eligible_days':len(d),'matched_days':len(common) if references else None,'references':references,'gate':'CART outcome-risk score >= median inner-OOF score OR first/gap OR 3 days elapsed. Replay conditional on available baseline scores.'},indent=2)); print(pd.DataFrame(metrics).to_string(index=False))
if __name__=='__main__': main()
