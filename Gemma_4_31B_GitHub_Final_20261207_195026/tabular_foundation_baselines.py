"""TabPFN 3.5 and TabICLv2 HOI research baselines; approved local data only.
Reuse the exact patient-level out-of-fold assignments from logistic regression.
Local inference only; model weights may be downloaded by the official libraries.
"""
import argparse
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
import gc
import time
import importlib.metadata
import torch
from sklearn import __version__ as sklearn_version
import logistic_regression_baseline as base

ID = ['subject_id', *base.KEY, 'hospital_day', base.Y, base.FOLLOW]


def load_reference(path, data):
    ref = pd.read_csv(path)
    base.require(ref, ID + ['fold', base.SCORE], 'logistic predictions')
    base.normalize_keys(ref, 'logistic predictions')
    ref = ref[ID + ['fold', base.SCORE]].copy()
    ref['fold'] = pd.to_numeric(ref['fold'], errors='raise')
    if (not np.isfinite(ref.fold).all() or (ref.fold % 1 != 0).any()
            or (ref.fold < 1).any() or ref.duplicated(base.KEY).any()
            or ref.groupby('subject_id').fold.nunique().gt(1).any()
            or not ref[base.SCORE].between(0, 1).all()):
        raise ValueError('Invalid logistic fold assignments or probabilities.')
    ref['fold'] = ref.fold.astype(int)
    if sorted(ref.fold.unique()) != list(range(1, ref.fold.nunique()+1)) or ref.fold.nunique() < 2:
        raise ValueError('Expected at least two consecutive folds.')
    d = data.merge(ref, on=ID, how='outer', validate='one_to_one', indicator=True)
    if not d['_merge'].eq('both').all():
        raise ValueError('Logistic prediction cohort/labels differ from extracted data.')
    return d.drop(columns='_merge').sort_values(base.KEY).reset_index(drop=True)


def make_model(name, seed, workers):
    # Reuse precisely the logistic preprocessing, fitted separately in each training fold.
    model = base.build_model()
    model.set_params(preprocess__sparse_threshold=0.0)
    if name == 'tabpfn_35':
        from tabpfn import TabPFNClassifier
        from tabpfn.constants import ModelVersion
        estimator = TabPFNClassifier.create_default_for_version(
            ModelVersion.V3_5, device='cuda', random_state=seed)
    elif name == 'tabicl_v2':
        from tabicl import TabICLClassifier
        estimator = TabICLClassifier(checkpoint_version='tabicl-classifier-v2-20260212.ckpt',
                                    device='cuda', random_state=seed, n_estimators=8,
                                    batch_size=2, n_jobs=workers)
    else:
        raise ValueError(name)
    return model.named_steps['preprocess'], estimator


def fit_oof(d, name, seed, workers, threshold):
    parts, reports = [], []
    for fold in sorted(d.fold.unique()):
        train, test = d[d.fold.ne(fold)], d[d.fold.eq(fold)]
        if set(train.subject_id) & set(test.subject_id) or train[base.Y].nunique() != 2:
            raise ValueError('Invalid fold: patient overlap or missing training class.')
        preprocess, model = make_model(name, seed, workers)
        print(f'{name}: starting fold {fold}/{d.fold.nunique()} ({len(train)} train, {len(test)} test days)', flush=True)
        start = time.perf_counter()
        model.fit(preprocess.fit_transform(train[base.FEATURES]), train[base.Y])
        p = test[ID + ['fold']].copy()
        proba = model.predict_proba(preprocess.transform(test[base.FEATURES]))
        idx = list(model.classes_).index(1)
        p[base.SCORE] = proba[:, idx]
        elapsed = time.perf_counter() - start
        del model, preprocess, proba
        gc.collect()
        torch.cuda.empty_cache()
        if not p[base.SCORE].between(0, 1).all():
            raise ValueError('Invalid predicted score.')
        report = {'model': name, 'fold': int(fold), 'train_patients': train.subject_id.nunique(),
                  'elapsed_seconds': elapsed, 'train_days': len(train), 'train_positives': int(train[base.Y].sum()),
                  **base.metrics(p, threshold)}
        print(f'{name} fold {fold}/{d.fold.nunique()} | AUROC={report["auroc"]:.4f} | AP={report["auprc_average_precision"]:.5f}', flush=True)
        parts.append(p); reports.append(report)
    p = pd.concat(parts, ignore_index=True).sort_values(base.KEY)
    if len(p) != len(d) or p.duplicated(base.KEY).any() or p.groupby('subject_id').fold.nunique().gt(1).any():
        raise ValueError('Invalid out-of-fold coverage.')
    return p, reports


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input-dir', type=Path, default=Path('cleaned_labeled_sql'))
    ap.add_argument('--logistic-dir', type=Path, default=Path('evaluation_logistic_regression'))
    ap.add_argument('--out', type=Path, default=Path('evaluation_tabular_foundation'))
    ap.add_argument('--models', nargs='+', choices=['tabpfn_35','tabicl_v2'], default=['tabpfn_35','tabicl_v2'])
    ap.add_argument('--workers', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', '8')))
    args = ap.parse_args()
    if args.workers < 1 or len(set(args.models)) != len(args.models):
        ap.error('Use positive workers and distinct models.')
    if args.out.exists():
        ap.error('Output already exists; select a fresh directory to avoid overwriting results.')
    if not torch.cuda.is_available():
        ap.error('CUDA GPU required; launch a GPU session first.')
    torch.set_num_threads(args.workers)
    conf = json.loads((args.logistic_dir/'logistic_config.json').read_text())
    seed, threshold = int(conf['seed']), float(conf['threshold'])
    d, excluded = base.load_data(args.input_dir)
    d = load_reference(args.logistic_dir/'logistic_predictions.csv', d)
    if int(conf['folds']) != d.fold.nunique() or conf['features'] != base.FEATURES:
        raise ValueError('Logistic fold count or feature definitions differ.')
    print(f'{len(d)} eligible days, {d.subject_id.nunique()} patients, {int(d[base.Y].sum())} positives', flush=True)
    results, folds, subgroups = [], [], []
    results.append({'model':'logistic_regression', **base.metrics(d, threshold)})
    predictions = {}
    for name in args.models:
        p, report = fit_oof(d, name, seed, args.workers, threshold)
        predictions[name] = p
        results.append({'model':name, **base.metrics(p, threshold)})
        folds.extend(report)
        if (args.input_dir/'subgroups.csv').is_file():
            subgroups.append(base.subgroup_metrics(p, args.input_dir/'subgroups.csv', threshold).assign(model=name))
    args.out.mkdir(parents=True, mode=0o700)
    for name, p in predictions.items():
        p.to_csv(args.out/f'{name}_predictions.csv', index=False)
    pd.DataFrame(results).to_csv(args.out/'model_comparison.csv', index=False)
    pd.DataFrame(folds).to_csv(args.out/'fold_metrics.csv', index=False)
    if subgroups:
        pd.concat(subgroups, ignore_index=True).to_csv(args.out/'subgroup_metrics.csv', index=False)
    config = {'models':args.models, 'seed':seed, 'threshold':threshold, 'folds':int(d.fold.nunique()),
              'workers':args.workers,'features':base.FEATURES,'excluded_short_followup_days':excluded,
              'reference':str(args.logistic_dir),'split':'Exact saved logistic patient folds',
              'preprocessing':'Same fold-fitted imputation, missingness indicators, scaling and one-hot encoding as logistic',
              'hyperparameters':{'tabpfn_35':{'version':'V3_5','ensemble':'checkpoint default'},
                                 'tabicl_v2':{'checkpoint':'tabicl-classifier-v2-20260212.ckpt','n_estimators':8,'batch_size':2}},
              'sklearn_version':sklearn_version, 'torch_version':str(torch.__version__),
              'gpu':torch.cuda.get_device_name(0),
              'notes':['Fixed settings, no test-fold tuning.',
              'Descriptive out-of-fold metrics, not independent external validation.',
              'Patient-level prediction CSVs are restricted; do not upload or share.']}
    for name, package in [('tabpfn_35','tabpfn'),('tabicl_v2','tabicl')]:
        if name in args.models:
            config[package+'_version'] = importlib.metadata.version(package)
    (args.out/'baseline_config.json').write_text(json.dumps(config,indent=2))
    print(pd.DataFrame(results)[['model','n_days','positives','auroc','auprc_average_precision']].to_string(index=False))
    print(f'Finished: {args.out}')


if __name__ == '__main__':
    os.umask(0o077)
    main()
