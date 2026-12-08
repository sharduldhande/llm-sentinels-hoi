#!/usr/bin/env python3
"""Matched patient-day comparison for 8 predictive baselines, 2 LLMs x 5
memory architectures and partial SOFA. No new inference. Research only; use
only in an approved local environment. All outputs are aggregate but review
before release. Run predictive_baselines.py first.
"""
import argparse,json,os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score,roc_curve,precision_recall_curve
import logistic_regression_baseline as lr
import predictive_baselines as pb
import evaluate_models as ev

MEM=('full_history','sliding_window','mem0','letta','optmem')
ID=pb.ID
Y=lr.Y
KEY=lr.KEY

def baseline_series(path,d,folds,score):
    p=pb.check_predictions(d,pd.read_csv(path),folds,score)
    return p.set_index(KEY)[score].reindex(pd.MultiIndex.from_frame(d[KEY])).to_numpy(float)

def llm_scores(d,dirs,targets,model_id):
    p,c,w=ev.load_inputs([Path(x) for x in dirs],targets,False)
    if w or any(x['llm_model']!=model_id for x in c): raise ValueError('Incomplete or mismatched LLM run: '+model_id)
    p=p[p.input_variant.eq('original') & p.repeat_index.eq(1)]
    if set(p.memory_model)!=set(MEM): raise ValueError('Expected all five original memory architectures for '+model_id)
    target=pd.read_csv(targets); lr.normalize_keys(target,'targets'); allkeys=set(target[KEY].itertuples(index=False,name=None))
    idx=pd.MultiIndex.from_frame(d[KEY]); result={}
    for m,g in p.groupby('memory_model'):
        if set(g[KEY].itertuples(index=False,name=None))!=allkeys or g.duplicated(KEY).any(): raise ValueError('Incomplete original predictions: '+m)
        result[m]=g.set_index(KEY)[lr.SCORE].reindex(idx).to_numpy(float)
    return result,c

def score_metrics(y,s):
    if len(y)==0 or len(np.unique(y))<2: return dict(auroc=np.nan,auprc_average_precision=np.nan)
    return dict(auroc=roc_auc_score(y,s),auprc_average_precision=average_precision_score(y,s))

def budget_recall(y,s,fraction):
    # Tie-aware expected case capture when selecting uniformly within the boundary tie.
    k=min(len(y),max(1,int(np.ceil(fraction*len(y)))))
    cutoff=np.partition(s,len(s)-k)[len(s)-k]; above=s>cutoff; tie=s==cutoff
    hits=y[above].sum()+(k-above.sum())/tie.sum()*y[tie].sum()
    return k,float(hits),float(hits/y.sum())

def rank_bootstrap(y,ids,score_map,n,seed):
    # Common patient-cluster draws; vectorized weighted rank statistics with tie handling.
    _,code=np.unique(ids,return_inverse=True); N=int(code.max())+1
    rng=np.random.default_rng(seed); weights=rng.multinomial(N,np.full(N,1/N),size=n).astype(np.int32)
    result={}
    for name,s in score_map.items():
        order=np.argsort(-s,kind='stable'); v=s[order]; yy=y[order]; cc=code[order]
        starts=np.r_[0,np.flatnonzero(v[1:]!=v[:-1])+1]; chunks=[]
        for j in range(0,n,64):
            w=weights[j:j+64,cc]; p=np.add.reduceat(w*yy,starts,axis=1); q=np.add.reduceat(w*(1-yy),starts,axis=1)
            cp=np.cumsum(p,axis=1); cq=np.cumsum(q,axis=1); P=cp[:,-1]; Q=cq[:,-1]
            with np.errstate(invalid='ignore',divide='ignore'):
                auc=(p*(Q[:,None]-cq+q/2)).sum(axis=1)/(P*Q)
                pr=np.divide(cp,cp+cq,out=np.zeros_like(cp,dtype=float),where=(cp+cq)>0)
                ap=(p*pr).sum(axis=1)/P
            auc[(P==0)|(Q==0)]=np.nan; ap[(P==0)|(Q==0)]=np.nan
            chunks.append(np.column_stack([auc,ap]))
        result[name]=np.concatenate(chunks,axis=0)
    return result

def ci(x):
    x=x[np.isfinite(x)]
    return dict(valid_bootstrap=len(x),ci_low=float(np.quantile(x,.025)) if len(x) else np.nan,ci_high=float(np.quantile(x,.975)) if len(x) else np.nan)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input-dir',type=Path,default=Path('cleaned_labeled_sql')); ap.add_argument('--targets',type=Path,default=Path('patient_histories/prediction_targets.csv')); ap.add_argument('--logistic-dir',type=Path,default=Path('evaluation_logistic_regression')); ap.add_argument('--baselines-dir',type=Path,default=Path('evaluation_predictive_baselines')); ap.add_argument('--clinical',type=Path,default=Path('evaluation_clinical_score_gemma31b/clinical_score_predictions.csv'))
    ap.add_argument('--llama-root',type=Path,default=Path('.')); ap.add_argument('--gemma-root',type=Path,default=Path('.')); ap.add_argument('--out',type=Path,default=Path('evaluation_combined_baselines')); ap.add_argument('--bootstrap',type=int,default=0); ap.add_argument('--seed',type=int,default=42); a=ap.parse_args()
    if a.bootstrap<0: ap.error('Bootstrap count cannot be negative.')
    os.umask(0o077)
    if a.out.exists() and (not a.out.is_dir() or any(a.out.iterdir())): ap.error('Choose a fresh output directory.')
    cfg=json.loads((a.logistic_dir/'logistic_config.json').read_text()); bc=json.loads((a.baselines_dir/'run_config.json').read_text()); d,_=lr.load_data(a.input_dir); folds=pb.make_folds(d,int(cfg['folds']),int(cfg['seed']))
    if bc['input_sha256']!={f:pb.sha(a.input_dir/f) for f in ('patient_daily.csv','infection_labels.csv')} or bc['logistic_predictions_sha256']!=pb.sha(a.logistic_dir/'logistic_predictions.csv'): raise ValueError('New baseline input or LR predictions changed.')
    t=pd.read_csv(a.targets); lr.normalize_keys(t,'targets'); lr.require(t,ID,'targets')
    e=t[t[lr.FOLLOW].eq(1)|t[Y].eq(1)][ID]
    chk=d[ID].merge(e,on=KEY,how='outer',validate='one_to_one',indicator=True,suffixes=('','_t'))
    if not chk['_merge'].eq('both').all() or any(not chk[k].eq(chk[k+'_t']).all() for k in ID if k not in KEY): raise ValueError('Targets differ from baseline cohort.')
    s={'logistic_regression':baseline_series(a.logistic_dir/'logistic_predictions.csv',d,folds,lr.SCORE)}
    for m in pb.MODELS: s[m]=baseline_series(a.baselines_dir/m/'predictions.csv',d,folds,'risk_score' if m=='length_of_stay' else lr.SCORE)
    config_by_llm={}
    for label,root,suffix,model in [('llama',a.llama_root,'3b','llama3.2:3b'),('gemma',a.gemma_root,'gemma31b','google/gemma-4-31B-it')]:
        dirs=[root/f'predictions_{m}_{suffix}' for m in ('baseline','mem0','letta','optmem')]
        found,configs=llm_scores(d,dirs,a.targets,model); s.update({label+'_'+k:v for k,v in found.items()}); config_by_llm[label]=configs
    c=pd.read_csv(a.clinical); lr.normalize_keys(c,'partial SOFA'); lr.require(c,ID+['clinical_score'],'partial SOFA'); cj=t[ID].merge(c[ID+['clinical_score']],on=KEY,how='outer',validate='one_to_one',indicator=True,suffixes=('','_c'))
    if not cj['_merge'].eq('both').all() or any(not cj[k].eq(cj[k+'_c']).all() for k in ID if k not in KEY): raise ValueError('Partial SOFA keys or labels differ.')
    v=pd.to_numeric(cj.clinical_score,errors='raise'); good=v.dropna();
    if not np.isfinite(good).all() or not good.between(0,8).all() or not (good%1==0).all(): raise ValueError('Invalid partial SOFA.')
    s['partial_sofa_lab']=cj.set_index(KEY).clinical_score.reindex(pd.MultiIndex.from_frame(d[KEY])).to_numpy(float)
    masks={'matched_18':np.logical_and.reduce([np.isfinite(v) for k,v in s.items() if k!='partial_sofa_lab']),'matched_19':np.logical_and.reduce([np.isfinite(v) for v in s.values()])}
    y=d[Y].to_numpy(int); ids=d.subject_id.to_numpy(); a.out.mkdir(parents=True,exist_ok=True)
    coverage=[dict(model=k,eligible_days=len(y),scored_days=int(np.isfinite(v).sum()),positive_scored=int(y[np.isfinite(v)].sum()),eligible_positives=int(y.sum()),**score_metrics(y[np.isfinite(v)],v[np.isfinite(v)])) for k,v in s.items()]
    pb.write_csv(pd.DataFrame(coverage),a.out/'available_case_metrics.csv')
    metrics=[]; budget=[]; fixed=[]; npvs=[]; cis=[]; paired=[]
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for scope,mask in masks.items():
        z=y[mask]; models={k:v[mask] for k,v in s.items() if scope=='matched_19' or k!='partial_sofa_lab'}
        if len(np.unique(z))<2: raise ValueError('Matched cohort contains fewer than two outcome classes: '+scope)
        figs=[plt.subplots(figsize=(9,6)) for _ in range(3)]
        for k,v in models.items():
            m=score_metrics(z,v); metrics.append(dict(cohort=scope,model=k,n_days=len(z),n_patients=len(np.unique(ids[mask])),positives=int(z.sum()),prevalence=float(z.mean()),**m))
            pr,re,thr=precision_recall_curve(z,v); fpr,tpr,_=roc_curve(z,v)
            figs[0][1].plot(re,pr,label=k); figs[1][1].plot(fpr,tpr,label=k)
            for p in (.01,.02,.05,.10,.25,.5,.75):
                eligible=np.flatnonzero(pr[:-1]>=p)
                if len(eligible):
                    j=eligible[np.argmax(re[eligible])]; cutoff=thr[j]; pred=v>=cutoff; tp=int(z[pred].sum()); fp=int(pred.sum()-tp); tn=int((z==0).sum()-fp); fn=int(z.sum()-tp)
                    fixed.append(dict(cohort=scope,model=k,target_precision=p,achieved=True,precision=float(pr[j]),recall=float(re[j]),threshold=float(cutoff),f1=2*tp/(2*tp+fp+fn),false_positive_rate=fp/(fp+tn),npv=tn/(tn+fn) if tn+fn else np.nan))
                else: fixed.append(dict(cohort=scope,model=k,target_precision=p,achieved=False))
            captures=[]
            for frac in (.01,.02,.05,.10,.20,.30,.50,.75,1.):
                n,hits,r=budget_recall(z,v,frac); captures.append(r); budget.append(dict(cohort=scope,model=k,budget_fraction=frac,screened_days=n,expected_positive_days_captured=hits,recall=r))
            figs[2][1].plot([1,2,5,10,20,30,50,75,100],np.asarray(captures)*100,label=k)
            if k not in ('length_of_stay','partial_sofa_lab'):
                for th in np.linspace(0,1,101):
                    neg=v<th; nn=int(neg.sum()); npvs.append(dict(cohort=scope,model=k,threshold=th,npv=float((z[neg]==0).mean()) if nn else np.nan,n_predicted_negative=nn))
        for (fig,ax),name,xlabel,ylabel in zip(figs,['pr','roc','screening'],['Recall','False positive rate','Eligible patient-days screened (%)'],['Precision','True positive rate','Positive days captured (%)']):
            if name=='pr': ax.axhline(z.mean(),ls='--',color='gray',label='Prevalence')
            if name=='roc': ax.plot([0,1],[0,1],ls='--',color='gray')
            ax.set(xlabel=xlabel,ylabel=ylabel,title=f'{scope}: {len(z)} days, {int(z.sum())} positives'); ax.legend(fontsize=7,ncol=2,loc='best'); fig.tight_layout(); fig.savefig(a.out/f'{scope}_{name}.png',dpi=160); plt.close(fig)
        if a.bootstrap:
            b=rank_bootstrap(z,ids[mask],models,a.bootstrap,a.seed)
            for k,v in b.items():
                point=score_metrics(z,models[k])
                for j,metric in enumerate(('auroc','auprc_average_precision')):
                    cis.append(dict(cohort=scope,model=k,metric=metric,estimate=point[metric],**ci(v[:,j])))
                    ref='logistic_regression'
                    if k!=ref: paired.append(dict(cohort=scope,model=k,reference=ref,metric=metric,estimate=point[metric]-score_metrics(z,models[ref])[metric],**ci(v[:,j]-b[ref][:,j])))
                    if k.startswith('gemma_'):
                        ref='llama_'+k[6:]; paired.append(dict(cohort=scope,model=k,reference=ref,metric=metric,estimate=point[metric]-score_metrics(z,models[ref])[metric],**ci(v[:,j]-b[ref][:,j])))
    for name,rows in [('matched_metrics',metrics),('recall_at_precision',fixed),('screening_budget',budget),('npv_threshold',npvs),('bootstrap_ci',cis),('paired_differences',paired)]:
        if rows: pb.write_csv(pd.DataFrame(rows),a.out/(name+'.csv'))
    pb.write_json(dict(bootstrap=a.bootstrap,seed=a.seed,notes=['Matched_18 excludes partial SOFA; matched_19 additionally requires its score.','Thresholds chosen descriptively on evaluated scores, not externally validated; unattained precision targets blank.','Screening is patient-day ranking, not an intervention trial; ties randomly allocated in expectation.','Length of stay and partial SOFA scores are not probabilities.','Bootstrap conditional on fixed held-out predictions; not refitting models. Paired intervals are unadjusted for multiplicity.','LLMs evaluated without task-specific supervised fitting; baseline training uses patient-disjoint folds. No claim of independent external validation.'],model_identity={k:{'llm_model':v[0]['llm_model'],'model_digest':v[0]['model_digest'],'num_ctx':v[0]['num_ctx'],'model_identity':v[0].get('model_identity')} for k,v in config_by_llm.items()}),a.out/'comparison_config.json')
    print(pd.DataFrame(metrics).to_string(index=False)); print('Finished combined comparison:',a.out)
if __name__=='__main__': main()
