#!/usr/bin/env python3
"""Exploratory nested CV for six existing baselines. No external services.
Run only in approved MIMIC environment. Fold prediction files are restricted.
Original predictions are never modified. Resume with the identical command.
"""
import argparse, json, os, time, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
import sklearn
import logistic_regression_baseline as lr
import predictive_baselines as pb

# Fixed search grid, original-like candidate first. No outer-test selection.
GRID={
 'logistic_regression':[dict(C=1.,class_weight=None),dict(C=.1,class_weight=None),dict(C=1.,class_weight='balanced'),dict(C=.1,class_weight='balanced')],
 'decision_tree':[dict(max_depth=5,min_samples_leaf=20,class_weight=None),dict(max_depth=3,min_samples_leaf=40,class_weight=None),dict(max_depth=5,min_samples_leaf=20,class_weight='balanced'),dict(max_depth=3,min_samples_leaf=40,class_weight='balanced')],
 'naive_bayes':[dict(var_smoothing=x) for x in (1e-9,1e-6,1e-3,.1)],
 'xgboost':[dict(max_depth=3,learning_rate=.05,n_estimators=200,weight='none'),dict(max_depth=2,learning_rate=.05,n_estimators=150,weight='sqrt'),dict(max_depth=3,learning_rate=.05,n_estimators=200,weight='full'),dict(max_depth=2,learning_rate=.03,n_estimators=250,weight='none')],
 'feedforward_nn':[dict(hidden=32,epochs=20,lr=.001,weight='none'),dict(hidden=32,epochs=20,lr=.001,weight='sqrt'),dict(hidden=16,epochs=20,lr=.001,weight='full'),dict(hidden=32,epochs=40,lr=.0003,weight='sqrt')],
 'autoencoder_knn':[dict(latent=8,neighbors=25,weights='uniform',epochs=20),dict(latent=4,neighbors=15,weights='distance',epochs=20),dict(latent=8,neighbors=50,weights='distance',epochs=20),dict(latent=16,neighbors=50,weights='uniform',epochs=20)]
}

def fit_predict(model,tr,va,c,seed,threads):
    if set(tr.subject_id)&set(va.subject_id): raise ValueError('Patient overlap')
    y=tr[lr.Y].to_numpy(int)
    if np.unique(y).size!=2: raise ValueError('Single-class training set')
    prep=lr.build_model().named_steps['preprocess']
    def dense(x): return np.asarray(x.toarray() if hasattr(x,'toarray') else x,dtype=np.float32)
    x=dense(prep.fit_transform(tr[lr.FEATURES])); v=dense(prep.transform(va[lr.FEATURES]))
    ratio=(len(y)-y.sum())/y.sum()
    def weight(mode): return {'none':1.,'sqrt':float(np.sqrt(ratio)),'full':float(ratio)}[mode]
    if model=='logistic_regression': clf=LogisticRegression(**c,max_iter=2000,solver='lbfgs')
    elif model=='decision_tree': clf=DecisionTreeClassifier(**c,random_state=seed)
    elif model=='naive_bayes': clf=GaussianNB(**c)
    elif model=='xgboost':
        from xgboost import XGBClassifier
        clf=XGBClassifier(**{k:z for k,z in c.items() if k!='weight'},scale_pos_weight=weight(c['weight']),subsample=.8,colsample_bytree=.8,tree_method='hist',n_jobs=threads,random_state=seed,eval_metric='logloss')
    else:
        import torch
        from torch import nn
        torch.manual_seed(seed); torch.set_num_threads(threads)
        rng=np.random.default_rng(seed); dim=x.shape[1]
        def t(z): return torch.as_tensor(z,dtype=torch.float32)
        if model=='feedforward_nn':
            h=c['hidden']; net=nn.Sequential(nn.Linear(dim,h),nn.ReLU(),nn.Linear(h,max(8,h//2)),nn.ReLU(),nn.Linear(max(8,h//2),1))
            loss_fn=nn.BCEWithLogitsLoss(pos_weight=t(weight(c['weight'])))
            opt=torch.optim.Adam(net.parameters(),lr=c['lr'])
            for _ in range(c['epochs']):
                for b in np.array_split(rng.permutation(len(x)),max(1,int(np.ceil(len(x)/128)))):
                    opt.zero_grad(); loss=loss_fn(net(t(x[b])).flatten(),t(y[b])); loss.backward(); opt.step()
            net.eval()
            with torch.no_grad(): return net(t(v)).flatten().sigmoid().numpy()
        if model!='autoencoder_knn': raise ValueError(model)
        enc=nn.Sequential(nn.Linear(dim,32),nn.ReLU(),nn.Linear(32,c['latent']))
        net=nn.Sequential(enc,nn.Linear(c['latent'],32),nn.ReLU(),nn.Linear(32,dim)); opt=torch.optim.Adam(net.parameters(),lr=.001)
        for _ in range(c['epochs']):
            for b in np.array_split(rng.permutation(len(x)),max(1,int(np.ceil(len(x)/128)))):
                opt.zero_grad(); z=t(x[b]); loss=nn.functional.mse_loss(net(z),z); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad(): a=enc(t(x)).numpy(); b=enc(t(v)).numpy()
        clf=KNeighborsClassifier(n_neighbors=min(c['neighbors'],len(x)),weights=c['weights'],n_jobs=1); clf.fit(a,y)
        return clf.predict_proba(b)[:,list(clf.classes_).index(1)]
    clf.fit(x,y); return clf.predict_proba(v)[:,list(clf.classes_).index(1)]

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=Path('evaluation_baselines_nested'))
    ap.add_argument('--input-dir',type=Path,default=Path('cleaned_labeled_sql'))
    ap.add_argument('--logistic-dir',type=Path,default=Path('evaluation_logistic_regression'))
    ap.add_argument('--baselines-dir',type=Path,default=Path('evaluation_predictive_baselines'))
    ap.add_argument('--audit-dir',type=Path,default=Path('evaluation_extended_audit'))
    ap.add_argument('--threads',type=int,default=4); ap.add_argument('--inner-folds',type=int,default=3)
    ap.add_argument('--minutes',type=float,default=55)
    a=ap.parse_args(); start=time.monotonic(); deadline=start+a.minutes*60
    if a.threads<1 or a.inner_folds<2 or a.minutes<=0: ap.error('Invalid limits')
    os.umask(0o077)
    print('Checking original cohort and fold fingerprints...',flush=True)
    if json.loads((a.audit_dir/'audit_summary.json').read_text()).get('status')!='PASS': raise ValueError('Audit must pass')
    lc=json.loads((a.logistic_dir/'logistic_config.json').read_text()); bc=json.loads((a.baselines_dir/'run_config.json').read_text())
    d,_=lr.load_data(a.input_dir); n=int(lc['folds']); seed=int(lc['seed']); folds=pb.make_folds(d,n,seed)
    hashes={f:pb.sha(a.input_dir/f) for f in ('patient_daily.csv','infection_labels.csv')}
    lpath=a.logistic_dir/'logistic_predictions.csv'
    if hashes!=bc['input_sha256'] or pb.sha(lpath)!=bc['logistic_predictions_sha256'] or pb.sha(Path(pb.__file__))!=bc['script_sha256'] or pb.sha(Path(lr.__file__))!=bc['logistic_script_sha256']: raise ValueError('Original data or scripts changed')
    paths={m:lpath if m=='logistic_regression' else a.baselines_dir/m/'predictions.csv' for m in GRID}
    originals={m:pb.check_predictions(d,pd.read_csv(p),folds) for m,p in paths.items()}
    import torch,xgboost
    cfg=dict(script=pb.sha(Path(__file__)),input_sha256=hashes,original_predictions={m:pb.sha(p) for m,p in paths.items()},original_config=pb.sha(a.baselines_dir/'run_config.json'),grid=GRID,seed=seed,folds=n,inner_folds=a.inner_folds,threads=a.threads,versions=dict(torch=str(torch.__version__),sklearn=sklearn.__version__,xgboost=xgboost.__version__),notes=['Exploratory sensitivity study; original results preserved. Inner mean AP selects hyperparameters, first candidate wins ties. Patient-disjoint original outer folds. Training-only preprocessing and weights. Weighted scores are not calibrated probabilities.'])
    a.out.mkdir(parents=True,exist_ok=True); cp=a.out/'tuning_config.json'
    if cp.exists():
        if json.loads(cp.read_text())!=cfg: raise ValueError('Config changed: use fresh output folder')
    elif any(a.out.iterdir()): raise ValueError('Nonempty output without config')
    else: pb.write_json(cfg,cp)
    metrics=[]; complete=[]
    def status():
        pb.write_json(dict(status='PASS' if len(complete)==len(GRID) else 'PARTIAL',completed_models=complete,pending_models=[m for m in GRID if m not in complete]),a.out/'completion.json')
        if metrics: pb.write_csv(pd.DataFrame(metrics),a.out/'metrics.csv')
    def check_time():
        if time.monotonic()>=deadline:
            status(); print('Soft time limit reached; checkpoints saved. Rerun same command to resume.',flush=True); raise SystemExit(0)
    for model,grid in GRID.items():
        folder=a.out/model; folder.mkdir(exist_ok=True); chunks=[]; selected=[]; reports=[]
        print(f'\nMODEL {model}',flush=True)
        for k in range(1,n+1):
            tr=d.loc[folds!=k].reset_index(drop=True); te=d.loc[folds==k].reset_index(drop=True)
            pred=folder/f'fold_{k}.csv'; meta=folder/f'fold_{k}_selection.json'
            inner=pb.make_folds(tr,a.inner_folds,seed+100*k); trials=[]; means=[]
            if pred.exists() and meta.exists():
                info=json.loads(meta.read_text()); p=pb.check_predictions(te,pd.read_csv(pred),np.full(len(te),k)); trials=info['trials']; sel=info['selection']
                print(f'  Outer {k}/{n}: checkpoint reused',flush=True)
            else:
                for i,c in enumerate(grid):
                    aps=[]
                    for j in range(1,a.inner_folds+1):
                        path=folder/f'inner_{k}_{i}_{j}.json'
                        if path.exists(): row=json.loads(path.read_text())
                        else:
                            check_time(); print(f'  Outer {k}/{n} | candidate {i+1}/{len(grid)} | inner {j}/{a.inner_folds}',flush=True)
                            it=tr.loc[inner!=j].reset_index(drop=True); iv=tr.loc[inner==j].reset_index(drop=True)
                            s=fit_predict(model,it,iv,c,seed+100*k+j,a.threads); y=iv[lr.Y].to_numpy(int)
                            if np.unique(y).size!=2 or not np.isfinite(s).all() or not ((s>=0)&(s<=1)).all(): raise ValueError('Invalid inner predictions')
                            row=dict(outer_fold=k,candidate=i+1,inner_fold=j,average_precision=float(average_precision_score(y,s)),auroc=float(roc_auc_score(y,s)))
                            pb.write_json(row,path)
                        aps.append(row['average_precision']); trials.append(row)
                    means.append(float(np.mean(aps)))
                best=int(np.argmax(means)); check_time()
                s=fit_predict(model,tr,te,grid[best],seed+k,a.threads); p=te[pb.ID].copy(); p[lr.SCORE]=s; p['fold']=k
                p=pb.check_predictions(te,p,np.full(len(te),k)); sel=dict(outer_fold=k,candidate=best+1,settings=json.dumps(grid[best],sort_keys=True),inner_mean_ap=means[best],**pb.rank_metrics(p,lr.SCORE))
                pb.write_csv(p,pred); pb.write_json(dict(selection=sel,trials=trials),meta)
                print(f'  Outer {k}/{n}: selected {best+1}; saved',flush=True)
            chunks.append(p); selected.append(sel); reports.extend(trials)
        p=pb.check_predictions(d,pd.concat(chunks,ignore_index=True),folds)
        pb.write_csv(p,folder/'predictions.csv'); pb.write_csv(pd.DataFrame(selected),folder/'selected_settings.csv'); pb.write_csv(pd.DataFrame(reports),folder/'inner_cv_metrics.csv')
        old=pb.rank_metrics(originals[model],lr.SCORE); new=pb.rank_metrics(p,lr.SCORE)
        metrics.extend([dict(model=model,condition='original',**old),dict(model=model,condition='nested',**new)])
        complete.append(model); status(); print(f'DONE {model}: AUROC {new["auroc"]:.4f}; AP {new["auprc_average_precision"]:.6f}',flush=True)
    status(); print('SUCCESS: all six nested baseline evaluations completed.',flush=True)
if __name__=='__main__': main()
