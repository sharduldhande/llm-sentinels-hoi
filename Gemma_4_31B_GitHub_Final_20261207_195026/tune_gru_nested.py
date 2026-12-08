#!/usr/bin/env python3
"""Exploratory nested-CV GRU sensitivity study. Local approved MIMIC environment only.
No external services, no LLM inference. Original baseline files are read only.
Patient-level fold predictions remain restricted. Resume completed outer folds.
"""
import argparse, json, os, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import average_precision_score, roc_auc_score
import logistic_regression_baseline as lr
import predictive_baselines as pb

# Fixed before running this sensitivity study; not selected on outer test scores.
CANDIDATES = [
 dict(name='original_settings',hidden=24,epochs=20,lr=.001,weight='none'),
 dict(name='sqrt_weight',hidden=24,epochs=20,lr=.001,weight='sqrt'),
 dict(name='full_weight',hidden=24,epochs=20,lr=.001,weight='full'),
 dict(name='small_weighted',hidden=12,epochs=20,lr=.001,weight='sqrt'),
 dict(name='longer_weighted',hidden=24,epochs=40,lr=.001,weight='sqrt'),
 dict(name='slower_weighted',hidden=24,epochs=40,lr=.0003,weight='sqrt'),
]

def fit_predict(train,test,c,seed,threads):
    if set(train.subject_id)&set(test.subject_id): raise ValueError('Patient overlap')
    torch.set_num_threads(threads); torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    prep=lr.build_model().named_steps['preprocess']
    def dense(a): return np.asarray(a.toarray() if hasattr(a,'toarray') else a,dtype=np.float32)
    x=dense(prep.fit_transform(train[lr.FEATURES])); tx=dense(prep.transform(test[lr.FEATURES])); y=train[lr.Y].to_numpy(dtype=np.float32)
    if not 0<y.sum()<len(y): raise ValueError('Training split has only one class')
    dim=x.shape[1]
    class Net(nn.Module):
        def __init__(self):
            super().__init__(); self.gru=nn.GRU(dim,c['hidden'],batch_first=True); self.head=nn.Linear(c['hidden'],1)
        def forward(self,z): return self.head(self.gru(z)[0]).squeeze(-1)
    def groups(f):
        f=f.reset_index(drop=True)
        g=[np.asarray(ix,dtype=int) for ix in f.groupby('hadm_id',sort=False).indices.values()]
        if any(not f.iloc[ix].cutoff.is_monotonic_increasing for ix in g): raise ValueError('Nonchronological sequence')
        return g
    def pad(a,gs,labels=None):
        w=max(map(len,gs)); z=np.zeros((len(gs),w,dim),np.float32); mask=np.zeros((len(gs),w),bool); t=np.zeros((len(gs),w),np.float32)
        for i,ix in enumerate(gs):
            z[i,:len(ix)]=a[ix]; mask[i,:len(ix)]=True
            if labels is not None: t[i,:len(ix)]=labels[ix]
        return torch.from_numpy(z),torch.from_numpy(mask),torch.from_numpy(t)
    net=Net(); opt=torch.optim.Adam(net.parameters(),lr=c['lr'])
    odds=float((len(y)-y.sum())/y.sum()); weight={'none':1.,'sqrt':odds**.5,'full':odds}[c['weight']]
    loss_fn=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight,dtype=torch.float32))
    g=groups(train); loss_hist=[]
    for ep in range(c['epochs']):
        order=sorted(rng.permutation(len(g)),key=lambda i:len(g[i])); batches=[order[i:i+32] for i in range(0,len(order),32)]
        total=0.; count=0
        net.train()
        for j in rng.permutation(len(batches)):
            z,mask,t=pad(x,[g[i] for i in batches[j]],y); opt.zero_grad(); loss=loss_fn(net(z)[mask],t[mask]); loss.backward(); opt.step()
            total+=float(loss.detach())*int(mask.sum()); count+=int(mask.sum())
        loss_hist.append(total/count)
    net.eval(); result=np.full(len(tx),np.nan); tg=sorted(groups(test),key=len)
    with torch.no_grad():
        for i in range(0,len(tg),32):
            gs=tg[i:i+32]; z,_,_=pad(tx,gs); s=net(z).sigmoid().numpy()
            for j,ix in enumerate(gs): result[ix]=s[j,:len(ix)]
    if not np.isfinite(result).all() or not np.isfinite(loss_hist).all(): raise ValueError('Nonfinite training loss or scores')
    return result,dict(pos_weight=weight,first_epoch_loss=loss_hist[0],last_epoch_loss=loss_hist[-1])

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input-dir',type=Path,default=Path('cleaned_labeled_sql')); ap.add_argument('--logistic-dir',type=Path,default=Path('evaluation_logistic_regression')); ap.add_argument('--baselines-dir',type=Path,default=Path('evaluation_predictive_baselines')); ap.add_argument('--audit-dir',type=Path,default=Path('evaluation_extended_audit')); ap.add_argument('--out',type=Path,default=Path('evaluation_gru_nested')); ap.add_argument('--threads',type=int,default=4); ap.add_argument('--inner-folds',type=int,default=3); ap.add_argument('--bootstrap',type=int,default=2000); a=ap.parse_args()
    if a.threads<1 or a.inner_folds<2 or a.bootstrap<0: ap.error('Invalid threads, folds or bootstrap')
    os.umask(0o077)
    if json.loads((a.audit_dir/'audit_summary.json').read_text()).get('status')!='PASS': raise ValueError('Complete the local audit first')
    lcfg=json.loads((a.logistic_dir/'logistic_config.json').read_text()); bcfg=json.loads((a.baselines_dir/'run_config.json').read_text())
    d,_=lr.load_data(a.input_dir); n=int(lcfg['folds']); seed=int(lcfg['seed']); folds=pb.make_folds(d,n,seed)
    files={f:pb.sha(a.input_dir/f) for f in ('patient_daily.csv','infection_labels.csv')}
    if files!=bcfg['input_sha256'] or pb.sha(a.logistic_dir/'logistic_predictions.csv')!=bcfg['logistic_predictions_sha256'] or pb.sha(Path(pb.__file__))!=bcfg['script_sha256'] or pb.sha(Path(lr.__file__))!=bcfg['logistic_script_sha256']: raise ValueError('Original data or program fingerprints changed')
    pb.check_predictions(d,pd.read_csv(a.logistic_dir/'logistic_predictions.csv'),folds)
    oldfile=a.baselines_dir/'gru/predictions.csv'; old=pb.check_predictions(d,pd.read_csv(oldfile),folds)
    cfg=dict(script_sha256=pb.sha(Path(__file__)),input_sha256=files,logistic_sha256=pb.sha(a.logistic_dir/'logistic_predictions.csv'),original_gru_sha256=pb.sha(oldfile),original_baseline_config_sha256=pb.sha(a.baselines_dir/'run_config.json'),seed=seed,outer_folds=n,inner_folds=a.inner_folds,threads=a.threads,bootstrap=a.bootstrap,candidates=CANDIDATES,torch_version=str(torch.__version__),notes=['Exploratory post-hoc sensitivity study, not an independent confirmatory test.','Inner mean average precision selects the candidate; tie favors original order.','Original outer patient folds remain unchanged; all preprocessing and class weights fitted on the current training split.','Weighted sigmoid outputs are risk scores, not calibrated probabilities.','Bootstrap conditional on fixed predictions; no model refits.'])
    a.out.mkdir(parents=True,exist_ok=True); config=a.out/'tuning_config.json'
    if config.exists():
        if json.loads(config.read_text())!=cfg: raise ValueError('Configuration changed; choose fresh output directory')
    elif any(a.out.iterdir()): raise ValueError('Output directory nonempty without config')
    else: pb.write_json(cfg,config)
    chunks=[]; selection=[]; trials=[]
    for k in range(1,n+1):
        train=d.loc[folds!=k].reset_index(drop=True); test=d.loc[folds==k].reset_index(drop=True); path=a.out/f'fold_{k}.csv'; meta=a.out/f'fold_{k}_selection.json'
        if path.exists() and meta.exists():
            info=json.loads(meta.read_text()); p=pb.check_predictions(test,pd.read_csv(path),np.full(len(test),k)); print(f'Outer fold {k}/{n}: checkpoint reused',flush=True)
        else:
            inner=pb.make_folds(train,a.inner_folds,seed+100*k); reports=[]; ranking=[]
            for c in CANDIDATES:
                aps=[]
                for j in range(1,a.inner_folds+1):
                    tr=train.loc[inner!=j].reset_index(drop=True); va=train.loc[inner==j].reset_index(drop=True)
                    s,loss=fit_predict(tr,va,c,seed+100*k+j,a.threads); y=va[lr.Y].to_numpy(); apv=float(average_precision_score(y,s)); auc=float(roc_auc_score(y,s)); aps.append(apv)
                    reports.append(dict(outer_fold=k,inner_fold=j,candidate=c['name'],average_precision=apv,auroc=auc,**loss))
                ranking.append(float(np.mean(aps))); print(f'Outer {k}/{n} | {c["name"]} | inner mean AP={ranking[-1]:.6f}',flush=True)
            best=CANDIDATES[int(np.argmax(ranking))]; s,loss=fit_predict(train,test,best,seed+k,a.threads); p=test[pb.ID].copy(); p[lr.SCORE]=s; p['fold']=k; p=pb.check_predictions(test,p,np.full(len(test),k))
            info=dict(selection=dict(outer_fold=k,candidate=best['name'],inner_mean_ap=max(ranking),**loss,**pb.rank_metrics(p,lr.SCORE)),trials=reports)
            pb.write_csv(p,path); pb.write_json(info,meta); print(f'Outer fold {k}/{n}: selected {best["name"]}; checkpoint saved',flush=True)
        chunks.append(p); selection.append(info['selection']); trials.extend(info['trials'])
    new=pb.check_predictions(d,pd.concat(chunks,ignore_index=True),folds); pb.write_csv(new,a.out/'predictions.csv')
    pb.write_csv(pd.DataFrame(selection),a.out/'selected_settings.csv'); pb.write_csv(pd.DataFrame(trials),a.out/'inner_cv_metrics.csv')
    report=[dict(model='gru_original',**pb.rank_metrics(old,lr.SCORE)),dict(model='gru_nested',**pb.rank_metrics(new,lr.SCORE))]; pb.write_csv(pd.DataFrame(report),a.out/'metrics.csv')
    if a.bootstrap:
        import compare_predictive_baselines as cb
        y=new[lr.Y].to_numpy(int); ids=new.subject_id.to_numpy(); b=cb.rank_bootstrap(y,ids,{'original':old[lr.SCORE].to_numpy(),'nested':new[lr.SCORE].to_numpy()},a.bootstrap,seed)
        rows=[]
        for i,m in enumerate(('auroc','auprc_average_precision')):
            diff=report[1][m]-report[0][m]; rows.append(dict(metric=m,delta_nested_minus_original=diff,**cb.ci(b['nested'][:,i]-b['original'][:,i])))
        pb.write_csv(pd.DataFrame(rows),a.out/'paired_gru_differences.csv')
    pb.write_json(dict(status='PASS',outer_folds=n,elapsed_note='Original results preserved; exploratory sensitivity analysis only.'),a.out/'completion.json')
    print(pd.DataFrame(report).to_string(index=False),flush=True); print('SUCCESS: nested GRU evaluation complete',flush=True)

if __name__=='__main__': main()
