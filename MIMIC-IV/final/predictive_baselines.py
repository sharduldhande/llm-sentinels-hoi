#!/usr/bin/env python3
"""Seven paper-inspired baselines + reuse of existing logistic regression.
Research only. Run locally in an approved MIMIC-IV environment. Patient-level
outputs must remain there. Requires existing logistic_regression_baseline.py.
No model downloads, LLM calls or external services. CPU execution by default.
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
import logistic_regression_baseline as lr

MODELS = ('length_of_stay','decision_tree','naive_bayes','xgboost','feedforward_nn','autoencoder_knn','gru')
ID = ['subject_id',*lr.KEY,'hospital_day',lr.Y,lr.FOLLOW]
SCORE = lr.SCORE


def sha(path):
    return hashlib.file_digest(path.open('rb'), 'sha256').hexdigest()


def write_csv(frame, path):
    tmp = path.with_suffix('.tmp')
    frame.to_csv(tmp,index=False)
    tmp.replace(path)


def write_json(obj,path):
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2)); tmp.replace(path)


def check_predictions(d, p, expected_folds, score=SCORE):
    p=p.copy(); lr.require(p, ID+[score,'fold'],'baseline predictions'); lr.normalize_keys(p,'baseline predictions')
    m=d[ID].assign(expected_fold=expected_folds).merge(p[ID+[score,'fold']],on=lr.KEY,how='outer',validate='one_to_one',indicator=True,suffixes=('','_p'))
    if not m['_merge'].eq('both').all() or any(not m[k].eq(m[k+'_p']).all() for k in ID if k not in lr.KEY) or not m.expected_fold.eq(m.fold).all():
        raise ValueError('Baseline labels, patient-days or held-out folds differ from the original cohort.')
    if not np.isfinite(m[score]).all() or (score==SCORE and not m[score].between(0,1).all()):
        raise ValueError('Invalid prediction scores.')
    return m[ID+[score,'fold']].sort_values(lr.KEY).reset_index(drop=True)


def make_folds(d, n, seed):
    pts=d.groupby('subject_id',sort=True)[lr.Y].max().reset_index()
    if len(pts[lr.Y].value_counts())!=2 or pts[lr.Y].value_counts().min()<n:
        raise ValueError('Too few positive/negative patients for the existing folds.')
    fold_ids=np.zeros(len(d),dtype=int)
    for i, (_,te) in enumerate(StratifiedKFold(n_splits=n,shuffle=True,random_state=seed).split(pts.subject_id,pts[lr.Y]),1):
        fold_ids[d.subject_id.isin(pts.iloc[te].subject_id)]=i
    assert (fold_ids>0).all()
    return fold_ids


def torch_arrays(x, y, tx, model, train, test, seed, epochs, device, threads):
    import torch
    from torch import nn
    torch.manual_seed(seed); torch.set_num_threads(threads)
    if device=='cuda': torch.cuda.manual_seed_all(seed)
    rng=np.random.default_rng(seed)
    dim=x.shape[1]
    def tensor(a): return torch.as_tensor(a,dtype=torch.float32,device=device)
    if model=='autoencoder_knn':
        class AE(nn.Module):
            def __init__(self):
                super().__init__(); self.enc=nn.Sequential(nn.Linear(dim,32),nn.ReLU(),nn.Linear(32,8)); self.dec=nn.Sequential(nn.Linear(8,32),nn.ReLU(),nn.Linear(32,dim))
            def forward(self,z): return self.dec(self.enc(z))
        net=AE().to(device); opt=torch.optim.Adam(net.parameters(),lr=0.001)
        for _ in range(epochs):
            for batch in np.array_split(rng.permutation(len(x)),max(1,int(np.ceil(len(x)/128)))):
                z=tensor(x[batch]); opt.zero_grad(); loss=nn.functional.mse_loss(net(z),z); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad(): a=net.enc(tensor(x)).cpu().numpy(); b=net.enc(tensor(tx)).cpu().numpy()
        clf=KNeighborsClassifier(n_neighbors=min(25,len(x)),weights='uniform',n_jobs=1).fit(a,y)
        return clf.predict_proba(b)[:,list(clf.classes_).index(1)]
    if model=='feedforward_nn':
        net=nn.Sequential(nn.Linear(dim,32),nn.ReLU(),nn.Linear(32,16),nn.ReLU(),nn.Linear(16,1)).to(device)
        opt=torch.optim.Adam(net.parameters(),lr=0.001)
        for _ in range(epochs):
            for batch in np.array_split(rng.permutation(len(x)),max(1,int(np.ceil(len(x)/128)))):
                opt.zero_grad(); loss=nn.functional.binary_cross_entropy_with_logits(net(tensor(x[batch])).flatten(),tensor(y[batch])); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad(): return net(tensor(tx)).flatten().sigmoid().cpu().numpy()
    # The unidirectional GRU uses the chronological prefix through each cutoff.
    # Group by admission; never carry hidden state between admissions or folds.
    class GRU(nn.Module):
        def __init__(self):
            super().__init__(); self.gru=nn.GRU(dim,24,batch_first=True); self.head=nn.Linear(24,1)
        def forward(self,z): return self.head(self.gru(z)[0]).squeeze(-1)
    def groups(frame):
        return [np.asarray(ix,dtype=int) for ix in frame.reset_index(drop=True).groupby('hadm_id',sort=False).indices.values()]
    def pad(arr, gs, yy=None):
        width=max(map(len,gs)); z=np.zeros((len(gs),width,dim),dtype=np.float32); mask=np.zeros((len(gs),width),dtype=bool); target=np.zeros((len(gs),width),dtype=np.float32)
        for j,ix in enumerate(gs):
            z[j,:len(ix)]=arr[ix]; mask[j,:len(ix)]=True
            if yy is not None: target[j,:len(ix)]=yy[ix]
        return tensor(z),torch.as_tensor(mask,device=device),tensor(target)
    g=groups(train); tg=groups(test); net=GRU().to(device); opt=torch.optim.Adam(net.parameters(),lr=0.001)
    for _ in range(epochs):
        # Length bucketing reduces padding; shuffle batches, not within-admission time.
        order=sorted(rng.permutation(len(g)),key=lambda i:len(g[i])); batches=[order[i:i+32] for i in range(0,len(order),32)]
        for j in rng.permutation(len(batches)):
            gs=[g[i] for i in batches[j]]; z,mask,t=pad(x,gs,y); opt.zero_grad(); loss=nn.functional.binary_cross_entropy_with_logits(net(z)[mask],t[mask]); loss.backward(); opt.step()
    result=np.empty(len(tx)); net.eval()
    with torch.no_grad():
        tg.sort(key=len)
        for i in range(0,len(tg),32):
            gs=tg[i:i+32]; z,_,_=pad(tx,gs); s=net(z).sigmoid().cpu().numpy()
            for j,ix in enumerate(gs): result[ix]=s[j,:len(ix)]
    return result


def fit_fold(model,train,test,args,seed):
    if model=='length_of_stay': return test.hospital_day.to_numpy(dtype=float)
    # Reuse the original LR preprocessing; fit on the training fold only.
    prep=lr.build_model().named_steps['preprocess']
    x=prep.fit_transform(train[lr.FEATURES]); tx=prep.transform(test[lr.FEATURES]); y=train[lr.Y].to_numpy(dtype=int)
    x=np.asarray(x.toarray() if hasattr(x,'toarray') else x,dtype=np.float32); tx=np.asarray(tx.toarray() if hasattr(tx,'toarray') else tx,dtype=np.float32)
    if model in ('feedforward_nn','autoencoder_knn','gru'):
        return torch_arrays(x,y,tx,model,train,test,seed,args.epochs,args.device,args.threads)
    if model=='decision_tree': clf=DecisionTreeClassifier(max_depth=5,min_samples_leaf=20,random_state=seed)
    elif model=='naive_bayes': clf=GaussianNB()
    elif model=='xgboost':
        from xgboost import XGBClassifier
        clf=XGBClassifier(n_estimators=200,max_depth=3,learning_rate=.05,subsample=.8,colsample_bytree=.8,tree_method='hist',n_jobs=args.threads,random_state=seed,eval_metric='logloss')
    else: raise ValueError('Unknown model')
    clf.fit(x,y); return clf.predict_proba(tx)[:,list(clf.classes_).index(1)]


def rank_metrics(p,score):
    y=p[lr.Y]; s=p[score]; valid=y.nunique()==2
    return dict(n_days=len(p),n_patients=p.subject_id.nunique(),positives=int(y.sum()),prevalence=float(y.mean()),auroc=roc_auc_score(y,s) if valid else np.nan,auprc_average_precision=average_precision_score(y,s) if valid else np.nan)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input-dir',type=Path,default=Path('cleaned_labeled_sql')); ap.add_argument('--logistic-dir',type=Path,default=Path('evaluation_logistic_regression')); ap.add_argument('--out',type=Path,default=Path('evaluation_predictive_baselines'))
    ap.add_argument('--models',nargs='+',choices=MODELS,default=list(MODELS)); ap.add_argument('--epochs',type=int,default=20); ap.add_argument('--threads',type=int,default=4); ap.add_argument('--device',choices=['cpu','cuda'],default='cpu'); a=ap.parse_args()
    if a.epochs<1 or a.threads<1: ap.error('Positive epochs and threads required.')
    os.umask(0o077)
    cfg=json.loads((a.logistic_dir/'logistic_config.json').read_text()); d,excluded=lr.load_data(a.input_dir); n=int(cfg['folds']); seed=int(cfg['seed']); folds=make_folds(d,n,seed)
    old=check_predictions(d,pd.read_csv(a.logistic_dir/'logistic_predictions.csv'),folds)
    a.out.mkdir(parents=True,exist_ok=True)
    base=dict(schema_version=1,script_sha256=sha(Path(__file__)),logistic_script_sha256=sha(Path(lr.__file__)),input_sha256={f:sha(a.input_dir/f) for f in ('patient_daily.csv','infection_labels.csv')},logistic_predictions_sha256=sha(a.logistic_dir/'logistic_predictions.csv'),folds=n,seed=seed,epochs=a.epochs,device=a.device,threads=a.threads,excluded_short_followup=excluded,features=lr.FEATURES,notes=['Same held-out patients and folds verified against the existing LR predictions.','No hyperparameter search; fixed settings. Neural nets use unweighted binary cross entropy, autoencoder uses reconstruction loss.','GRU sees only chronological eligible prefixes, never future data.','Length of stay uses elapsed hospital-day index; its risk score is not an infection probability.','No external validation or calibration. Keep patient-level outputs restricted.'])
    path=a.out/'run_config.json'
    if path.exists():
        if json.loads(path.read_text())!=base: raise ValueError('Output configuration changed; choose a fresh --out folder.')
    elif any(a.out.iterdir()): raise ValueError('Existing output folder has no run config; choose a fresh --out.')
    else: write_json(base,path)
    print(f'Verified original LR folds: {n} folds, {len(d)} eligible days, {int(d[lr.Y].sum())} positives.',flush=True)
    metrics=[dict(model='logistic_regression',**rank_metrics(old,SCORE))]
    for model in dict.fromkeys(a.models):
        folder=a.out/model; folder.mkdir(exist_ok=True); score='risk_score' if model=='length_of_stay' else SCORE; started=time.monotonic()
        chunks=[]
        for k in range(1,n+1):
            train=d.loc[folds!=k].reset_index(drop=True); test=d.loc[folds==k].reset_index(drop=True); f=folder/f'fold_{k}.csv'
            if f.exists():
                p=check_predictions(test,pd.read_csv(f),np.full(len(test),k),score); print(f'{model}: fold {k}/{n} already saved',flush=True)
            else:
                p=test[ID].copy(); p[score]=fit_fold(model,train,test,a,(seed+k)%(2**32)); p['fold']=k
                p=check_predictions(test,p,np.full(len(test),k),score); write_csv(p,f); print(f'{model}: fold {k}/{n} saved',flush=True)
            chunks.append(p)
        p=check_predictions(d,pd.concat(chunks,ignore_index=True),folds,score); write_csv(p,folder/'predictions.csv'); row=dict(model=model,**rank_metrics(p,score)); write_csv(pd.DataFrame([row]),folder/'metrics.csv'); metrics.append(row); print(f'{model}: completed in {time.monotonic()-started:.1f}s | AUROC {row["auroc"]:.4f} | AP {row["auprc_average_precision"]:.5f}',flush=True)
    # Include previously completed models, even if a subset was requested this invocation.
    for model in MODELS:
        if model not in a.models and (a.out/model/'predictions.csv').exists():
            p=check_predictions(d,pd.read_csv(a.out/model/'predictions.csv'),folds,'risk_score' if model=='length_of_stay' else SCORE); metrics.append(dict(model=model,**rank_metrics(p,'risk_score' if model=='length_of_stay' else SCORE)))
    write_csv(pd.DataFrame(metrics),a.out/'baseline_metrics.csv'); print(pd.DataFrame(metrics).to_string(index=False),flush=True)
    print(f'Finished {len(metrics)}/8 predictive baselines. Results: {a.out}',flush=True)

if __name__=='__main__': main()
