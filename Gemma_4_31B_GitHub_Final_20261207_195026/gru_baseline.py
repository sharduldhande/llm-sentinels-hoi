"""Causal GRU baseline for local HOI research. Reuses saved logistic patient folds.
Requires torch, numpy, pandas, scikit-learn and the existing traditional_ml_baselines.py
and logistic_regression_baseline.py. No network calls. Keep outputs in approved storage.
"""
import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence
import logistic_regression_baseline as base
from traditional_ml_baselines import load_reference, ID

class GRU(nn.Module):
    def __init__(self, n_features, hidden):
        super().__init__()
        self.gru = nn.GRU(n_features, hidden, batch_first=True, bidirectional=False)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        h, _ = self.gru(x)
        return self.head(h).squeeze(-1)


def sequences(d, x):
    # Rows are sorted by admission and chronological cutoff. A missing eligible
    # intermediate day would silently shorten history: fail rather than do that.
    d = d.reset_index(drop=True)
    out = []
    for _, g in d.groupby('hadm_id', sort=False):
        g = g.sort_values('cutoff')
        days = g.hospital_day.to_numpy()
        if days[0] != 1 or not np.all(np.diff(days) == 1):
            raise ValueError('Nonconsecutive eligible history; inspect follow-up before training.')
        idx = g.index.to_numpy()
        out.append((torch.tensor(x[idx], dtype=torch.float32),
                    torch.tensor(g[base.Y].to_numpy(), dtype=torch.float32),
                    torch.tensor(idx, dtype=torch.long)))
    return out


def collate(rows):
    x, y, idx = zip(*rows)
    # Right padding cannot change earlier outputs of a unidirectional GRU.
    return (pad_sequence(x, batch_first=True), pad_sequence(y, batch_first=True),
            pad_sequence(idx, batch_first=True, padding_value=-1))


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def fit_fold(train, test, args, seed, device):
    seed_all(seed)
    prep = base.build_model().named_steps['preprocess']
    prep.set_params(sparse_threshold=0.0)
    xtr = np.asarray(prep.fit_transform(train[base.FEATURES]), dtype=np.float32)
    xte = np.asarray(prep.transform(test[base.FEATURES]), dtype=np.float32)
    if not np.isfinite(xtr).all() or not np.isfinite(xte).all():
        raise ValueError('Nonfinite transformed features')
    tr = sequences(train, xtr); te = sequences(test, xte)
    loader = DataLoader(tr, batch_size=args.batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed), collate_fn=collate)
    testloader = DataLoader(te, batch_size=args.batch_size, collate_fn=collate)
    model = GRU(xtr.shape[1], args.hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss(reduction='none')
    # Fixed epochs and unweighted BCE; no held-out labels used in model selection.
    for epoch in range(1, args.epochs + 1):
        model.train(); total = 0.; count = 0
        for x, y, idx in loader:
            x, y, mask = x.to(device), y.to(device), idx.ge(0).to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)[mask].mean()
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite training loss')
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            n = int(mask.sum()); total += loss.item()*n; count += n
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(f'  epoch {epoch}/{args.epochs} | train BCE={total/count:.6f}', flush=True)
    model.eval(); scores = np.full(len(test), np.nan)
    with torch.inference_mode():
        for x, _, idx in testloader:
            p = model(x.to(device)).sigmoid().cpu().numpy()
            ii = idx.numpy(); mask = ii >= 0
            scores[ii[mask]] = p[mask]
    if not np.isfinite(scores).all() or not np.all((scores>=0)&(scores<=1)):
        raise ValueError('Invalid or missing held-out scores')
    return scores


def main():
    os.umask(0o077)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input-dir', type=Path, default=Path('cleaned_labeled_sql'))
    ap.add_argument('--logistic-dir', type=Path, default=Path('evaluation_logistic_regression'))
    ap.add_argument('--out', type=Path, default=Path('evaluation_gru'))
    ap.add_argument('--device', choices=['auto','cuda','cpu'], default='auto')
    ap.add_argument('--workers', type=int, default=8, help='CPU threads, not GPU count')
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--hidden', type=int, default=32)
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--lr', type=float, default=.001)
    args=ap.parse_args()
    if min(args.workers,args.epochs,args.hidden,args.batch_size)<1 or not 0<args.lr<1:
        ap.error('Invalid hyperparameters')
    if args.out.exists(): ap.error('Output exists; use a fresh output directory')
    torch.set_num_threads(args.workers)
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device)
    if device.type=='cuda' and not torch.cuda.is_available(): ap.error('CUDA unavailable')
    conf=json.loads((args.logistic_dir/'logistic_config.json').read_text())
    seed, threshold=int(conf['seed']),float(conf['threshold'])
    d, excluded=base.load_data(args.input_dir)
    d=load_reference(args.logistic_dir/'logistic_predictions.csv',d)
    if conf['features']!=base.FEATURES or int(conf['folds'])!=d.fold.nunique():
        raise ValueError('Reference features/folds differ')
    print(f'Device: {device}; {len(d)} eligible days; {d.subject_id.nunique()} patients; {int(d[base.Y].sum())} positives',flush=True)
    parts=[]; reports=[]
    for fold in sorted(d.fold.unique()):
        train=d[d.fold.ne(fold)].copy(); test=d[d.fold.eq(fold)].copy()
        if set(train.subject_id)&set(test.subject_id) or train[base.Y].nunique()!=2:
            raise ValueError('Invalid patient split or training class')
        print(f'GRU fold {fold}/{d.fold.nunique()}',flush=True)
        p=test[ID+['fold']].copy(); p[base.SCORE]=fit_fold(train,test,args,seed,device)
        row={'model':'gru','fold':int(fold),'train_patients':train.subject_id.nunique(),
             'train_days':len(train),'train_positives':int(train[base.Y].sum()),**base.metrics(p,threshold)}
        print(f'  AUROC={row["auroc"]:.4f} | AP={row["auprc_average_precision"]:.5f}',flush=True)
        parts.append(p); reports.append(row)
    p=pd.concat(parts,ignore_index=True).sort_values(base.KEY)
    if len(p)!=len(d) or p.duplicated(base.KEY).any() or p.groupby('subject_id').fold.nunique().gt(1).any():
        raise ValueError('Invalid out-of-fold coverage')
    results=pd.DataFrame([{'model':'logistic_regression',**base.metrics(d,threshold)},
                          {'model':'gru',**base.metrics(p,threshold)}])
    args.out.mkdir(parents=True,mode=0o700)
    p.to_csv(args.out/'gru_predictions.csv',index=False)
    results.to_csv(args.out/'model_comparison.csv',index=False)
    pd.DataFrame(reports).to_csv(args.out/'fold_metrics.csv',index=False)
    if (args.input_dir/'subgroups.csv').is_file():
        base.subgroup_metrics(p,args.input_dir/'subgroups.csv',threshold).assign(model='gru').to_csv(args.out/'subgroup_metrics.csv',index=False)
    config={'model':'gru','seed':seed,'threshold':threshold,'folds':int(d.fold.nunique()),'features':base.FEATURES,
            'reference':str(args.logistic_dir),'excluded_short_followup_days':excluded,'device':str(device),
            'torch_version':str(torch.__version__),'epochs':args.epochs,'hidden':args.hidden,'batch_size':args.batch_size,
            'learning_rate':args.lr,'optimizer':'AdamW, weight_decay=0.0001','loss':'unweighted BCE with logits',
            'architecture':'one-layer unidirectional GRU, linear output, no cross-admission state',
            'preprocessing':'same train-fold-fitted preprocessing as logistic; right padding masked in loss',
            'notes':['Fixed hyperparameters; no test-fold tuning.','Patient-level output is restricted.','Out-of-fold results are not external validation.']}
    (args.out/'baseline_config.json').write_text(json.dumps(config,indent=2))
    print(results[['model','n_days','positives','auroc','auprc_average_precision']].to_string(index=False))
    print(f'Finished: {args.out}',flush=True)

if __name__=='__main__': main()
