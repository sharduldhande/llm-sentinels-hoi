#!/usr/bin/env python3
"""Fixed-cohort supervised HOI label sensitivity, CPU only; no network or LLM calls.
Run in the approved MIMIC-IV workspace. Never share restricted output files.
Reuses the saved patient folds and original fixed hyperparameters; refits both
label definitions. Does not train a new sentinel gate or claim clinical labels.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.tree import DecisionTreeClassifier

MODELS = ('logistic_regression', 'decision_tree', 'random_forest', 'xgboost', 'catboost')
KEY = ['hadm_id', 'cutoff']
ID = ['subject_id', *KEY, 'hospital_day']
Y = 'hoi_next_24h'
F = 'full_24h_followup'
S = 'infection_probability'


def require(ok, message):
    if not bool(ok):
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
        return h.hexdigest()


def write_json(path, obj):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def write_csv(path, df):
    tmp = path.with_suffix(path.suffix + '.tmp')
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def targets(path, lr):
    d = pd.read_csv(path, usecols=ID + [Y, F])
    lr.normalize_keys(d, 'target input')
    require(not d.duplicated(KEY).any(), 'Duplicate target keys')
    require(d[Y].isin([0, 1]).all() and d[F].isin([0, 1]).all(), 'Nonbinary targets')
    require(d[Y].le(d[F]).all(), 'Positive without full followup flag')
    require(d.groupby('hadm_id').subject_id.nunique().le(1).all(), 'Inconsistent subject mapping')
    d = d.sort_values(KEY).reset_index(drop=True)
    for _, g in d.groupby('hadm_id', sort=False):
        require(g.hospital_day.iloc[0] == 1 and g.hospital_day.diff().iloc[1:].eq(1).all()
                and g.cutoff.diff().iloc[1:].eq(pd.Timedelta(days=1)).all(), 'Nonconsecutive daily cutoffs')
        require(g[Y].sum() <= 1 and not g[Y].iloc[:-1].any(), 'Positive target is not final day')
    return d


def eligible(d):
    return d.loc[d[F].eq(1) | d[Y].eq(1)].copy().reset_index(drop=True)


def exact_join(left, right, cols, tag):
    z = left.merge(right, on=cols, how='outer', validate='one_to_one', indicator=True)
    require(z['_merge'].eq('both').all(), tag + ': key mismatch')
    return z.drop(columns='_merge')


def read_saved(path, d, lr, fold_map=None):
    p = pd.read_csv(path, usecols=ID + [Y, F, 'fold', S])
    lr.normalize_keys(p, 'saved predictions')
    require(not p.duplicated(KEY).any(), 'Duplicate saved prediction keys')
    require(np.isfinite(p[S]).all() and p[S].between(0, 1).all(), 'Invalid saved scores')
    p['fold'] = pd.to_numeric(p['fold'], errors='raise')
    require(np.isfinite(p.fold).all() and p.fold.mod(1).eq(0).all() and p.fold.ge(1).all(), 'Invalid saved fold')
    p['fold'] = p.fold.astype(int)
    require(p.groupby('subject_id').fold.nunique().eq(1).all(), 'Patient split across folds')
    z = exact_join(d[ID + [Y, F]], p, ID + [Y, F], 'Original predictions')
    if fold_map is not None:
        require(z.subject_id.map(fold_map).eq(z.fold).all(), 'Original baseline fold mismatch')
    return z.sort_values(KEY).reset_index(drop=True)


def prepare_data(a, lr, expected=True):
    t = targets(a.original_targets, lr)
    alt = targets(a.alternative_targets, lr)
    eo, ea = eligible(t), eligible(alt)
    if expected:
        require((len(t), t.hadm_id.nunique(), t.subject_id.nunique(), len(eo), int(eo[Y].sum()),
                 len(alt), len(ea), int(ea[Y].sum())) == (7202, 1000, 990, 6254, 51, 6885, 5953, 67),
                'Unexpected cohort counts; do not silently change the study')
    # New at-risk timeline must be a prefix of the original timeline per admission.
    z = alt[ID].merge(t[ID], on=ID, how='left', validate='one_to_one', indicator=True)
    require(z['_merge'].eq('both').all(), 'Alternative timeline has previously unprocessed cutoffs')
    require(set(alt.hadm_id) == set(t.hadm_id), 'Alternative cohort lost admissions')
    oldpos = t.loc[t[Y].eq(1), ID]
    z = oldpos.merge(alt.loc[alt[Y].eq(1), ID], on=ID, how='left', indicator=True, validate='one_to_one')
    require(z['_merge'].eq('both').all(), 'An original positive day changed or disappeared')
    # Original loader verifies feature/label joins and past-only forward filling,
    # then drops incomplete negative followup days. All revised eligible days
    # must already exist in this feature set (confirmed by the preceding audit).
    d, _ = lr.load_data(a.input_dir)
    d = exact_join(d, eo[ID + [Y, F]], ID + [Y, F], 'Original features and targets')
    d = d.sort_values(KEY).reset_index(drop=True)
    ref = read_saved(a.logistic_dir/'logistic_predictions.csv', d, lr)
    fmap = ref.groupby('subject_id').fold.first()
    conf = json.loads((a.logistic_dir/'logistic_config.json').read_text(encoding='utf-8'))
    n, seed = int(conf['folds']), int(conf['seed'])
    require(conf['features'] == lr.FEATURES, 'Feature definition differs from original LR configuration')
    require(sorted(fmap.unique()) == list(range(1, n+1)), 'Fold count mismatch')
    d['fold'] = d.subject_id.map(fmap).astype(int)
    fcols = ID + [x for x in lr.FEATURES if x not in ID] + ['fold']
    revised = ea.merge(d[fcols], on=ID, how='left', validate='one_to_one', indicator=True)
    require(revised['_merge'].eq('both').all(), 'Alternative eligible day lacks original eligible features')
    revised = revised.drop(columns='_merge').sort_values(KEY).reset_index(drop=True)
    require(revised.subject_id.map(fmap).eq(revised.fold).all(), 'Alternative fold mapping mismatch')
    return d, revised, fmap, seed, n


def fit_predict(model, train, test, lr, seed, fold, workers):
    require(not set(train.subject_id) & set(test.subject_id), 'Training and test patients overlap')
    require(train[Y].nunique() == 2, 'Training fold has a missing outcome class')
    if model == 'logistic_regression':
        pipe = lr.build_model()
        pipe.fit(train[lr.FEATURES], train[Y])
        return pipe.predict_proba(test[lr.FEATURES])[:, 1]
    pipe = lr.build_model()
    if model in ('random_forest', 'catboost'):
        # Match traditional_ml_baselines.py: dense preprocessing and same seed
        # for all outer folds, rather than incrementing seed by fold.
        pipe.set_params(preprocess__sparse_threshold=0.0)
    prep = pipe.named_steps['preprocess']
    x = prep.fit_transform(train[lr.FEATURES]); tx = prep.transform(test[lr.FEATURES])
    if model in ('decision_tree', 'xgboost'):
        x = np.asarray(x.toarray() if hasattr(x, 'toarray') else x, dtype=np.float32)
        tx = np.asarray(tx.toarray() if hasattr(tx, 'toarray') else tx, dtype=np.float32)
    if model == 'decision_tree':
        clf = DecisionTreeClassifier(max_depth=5, min_samples_leaf=20, random_state=(seed+fold) % 2**32)
    elif model == 'xgboost':
        from xgboost import XGBClassifier
        clf = XGBClassifier(n_estimators=200, max_depth=3, learning_rate=.05,
                            subsample=.8, colsample_bytree=.8, tree_method='hist',
                            n_jobs=workers, random_state=(seed+fold) % 2**32, eval_metric='logloss')
    elif model == 'random_forest':
        clf = RandomForestClassifier(n_estimators=500, min_samples_leaf=5, random_state=seed, n_jobs=workers)
    elif model == 'catboost':
        from catboost import CatBoostClassifier
        clf = CatBoostClassifier(iterations=500, depth=5, learning_rate=.03,
                                 loss_function='Logloss', random_seed=seed, thread_count=workers,
                                 task_type='CPU', verbose=False, allow_writing_files=False)
    else:
        raise ValueError('Unsupported model')
    clf.fit(x, train[Y].to_numpy(dtype=int))
    return clf.predict_proba(tx)[:, list(clf.classes_).index(1)]


def oof(model, d, lr, seed, n, workers, label_name, fold_reports):
    parts = []
    for fold in range(1, n+1):
        train = d.loc[d.fold.ne(fold)]; test = d.loc[d.fold.eq(fold)]
        require(len(test)>0, 'Empty held-out fold')
        st = time.monotonic()
        score = fit_predict(model, train, test, lr, seed, fold, workers)
        require(np.isfinite(score).all() and ((score>=0)&(score<=1)).all(), 'Invalid refitted score')
        p = test[ID + [Y, F, 'fold']].copy(); p[S] = score; parts.append(p)
        fold_reports.append(dict(model=model, training_labels=label_name, fold=fold,
                                 train_days=len(train), train_positives=int(train[Y].sum()),
                                 test_days=len(test), test_positives=int(test[Y].sum())))
        print(f'{model} | {label_name} | fold {fold}/{n} | {time.monotonic()-st:.1f}s', flush=True)
    result = pd.concat(parts, ignore_index=True).sort_values(KEY).reset_index(drop=True)
    require(len(result)==len(d) and not result.duplicated(KEY).any(), 'OOF coverage mismatch')
    return result


def rank(y, s, w=None):
    return np.array([roc_auc_score(y,s,sample_weight=w), average_precision_score(y,s,sample_weight=w)])


def metric_row(model, fit, panel, y, s, subjects):
    auc, ap = rank(y,s)
    return dict(model=model, score_source=fit, evaluation_panel=panel, days=len(y),
                patients=int(pd.Series(subjects).nunique()), positives=int(np.sum(y)),
                prevalence=float(np.mean(y)), auroc=float(auc), ap=float(ap))


def paired_bootstrap(model, common, n, seed):
    """Same resampled patients for both sides of a contrast; conditional on OOF scores."""
    subjects, inverse = np.unique(common.subject_id.to_numpy(), return_inverse=True)
    oldy = common['old_y'].to_numpy(int); newy = common[Y].to_numpy(int)
    saved = common.saved.to_numpy(float); original = common.original_refit.to_numpy(float); revised = common.alternative_refit.to_numpy(float)
    definitions = [('relabel_saved_on_common_days', newy,saved,oldy,saved),
                   ('refit_vs_frozen_original_refit_on_alternative',newy,revised,newy,original),
                   ('refit_vs_frozen_saved_on_alternative',newy,revised,newy,saved)]
    rng = np.random.default_rng(seed)
    estimates = [rank(y1,s1)-rank(y0,s0) for _,y1,s1,y0,s0 in definitions]
    vals = [[] for _ in definitions]
    for _ in range(n):
        w = np.bincount(rng.integers(0,len(subjects),len(subjects)),minlength=len(subjects))[inverse]
        if not (0 < w@oldy < w.sum() and 0 < w@newy < w.sum()):
            continue
        for i,(_,y1,s1,y0,s0) in enumerate(definitions):
            vals[i].append(rank(y1,s1,w)-rank(y0,s0,w))
    rows = []
    for i,(tag,*_) in enumerate(definitions):
        require(len(vals[i]) >= max(1, int(.95*n)), 'Too few valid patient bootstrap draws')
        ci = np.percentile(np.asarray(vals[i]),[2.5,97.5],axis=0)
        for j,metric in enumerate(('auroc','ap')):
            rows.append(dict(model=model, contrast=tag, metric=metric, estimate=float(estimates[i][j]),
                             ci_low=float(ci[0,j]), ci_high=float(ci[1,j]), days=len(common),
                             patients=len(subjects), valid_bootstraps=len(vals[i])))
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-root', type=Path, default=Path('.'))
    p.add_argument('--input-dir',type=Path,default=Path('cleaned_labeled_sql'))
    p.add_argument('--original-targets',type=Path,default=Path('patient_histories/prediction_targets.csv'))
    p.add_argument('--alternative-targets',type=Path,default=Path('evaluation_label_sensitivity/restricted/alternative_prediction_targets.csv'))
    p.add_argument('--logistic-dir',type=Path,default=Path('evaluation_logistic_regression'))
    p.add_argument('--baselines-dir',type=Path,default=Path('evaluation_predictive_baselines'))
    p.add_argument('--traditional-dir',type=Path,default=Path('evaluation_traditional_ml'))
    p.add_argument('--out',type=Path,default=Path('evaluation_supervised_label_sensitivity'))
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--bootstrap',type=int,default=2000)
    p.add_argument('--bootstrap-seed',type=int,default=42)
    a=p.parse_args()
    require(a.workers>0 and a.bootstrap>0, 'Positive workers and bootstrap count required')
    os.umask(0o077)
    sys.path.insert(0,str(a.project_root.resolve()))
    import logistic_regression_baseline as lr
    paths = {'logistic_regression':a.logistic_dir/'logistic_predictions.csv',
             'decision_tree':a.baselines_dir/'decision_tree'/'predictions.csv',
             'xgboost':a.baselines_dir/'xgboost'/'predictions.csv',
             'random_forest':a.traditional_dir/'random_forest_predictions.csv',
             'catboost':a.traditional_dir/'catboost_predictions.csv'}
    # Preflight before creating output or fitting anything.
    for f in paths.values():
        require(f.is_file(),f'Missing original predictions: {f}')
    versions = {m:importlib.metadata.version(m) for m in ('numpy','pandas','scikit-learn','xgboost','catboost')}
    original, alt, fmap, seed, n = prepare_data(a,lr)
    saved = {m:read_saved(paths[m],original,lr,fmap) for m in MODELS}
    cfg = dict(scope='fixed retained cohort; original fixed hyperparameters; same saved patient-disjoint outer folds; no new LLM inference or sentinel gate training',
               original_days=len(original), original_positives=int(original[Y].sum()), alternative_days=len(alt), alternative_positives=int(alt[Y].sum()),
               folds=n, model_seed=seed, bootstrap=a.bootstrap, bootstrap_seed=a.bootstrap_seed, workers=a.workers,
               versions=versions, script_sha256=sha(__file__), logistic_script_sha256=sha(lr.__file__),
               inputs={str(f):sha(f) for f in [a.original_targets,a.alternative_targets,a.input_dir/'patient_daily.csv',a.input_dir/'infection_labels.csv',a.logistic_dir/'logistic_config.json',*paths.values()]},
               hyperparameters={'logistic_regression':'original LR pipeline, C=1, L2, lbfgs',
                                'decision_tree':'depth=5, min_samples_leaf=20, seed+fold',
                                'random_forest':'500 trees, min_samples_leaf=5, same original seed per fold',
                                'xgboost':'200 trees, depth=3, lr=.05, subsample=.8, colsample_bytree=.8, hist, seed+fold',
                                'catboost':'500 iterations, depth=5, lr=.03, CPU, same original seed per fold'},
               limitations=['Exploratory unadjusted intervals conditional on scores, not refitting inside bootstrap.',
                            'Alternative candidate infections are not independently adjudicated.',
                            'No excluded-admission recovery or alternative gate training; not a full replacement study.',
                            'Exact agreement of original refits with saved scores is audited, not assumed.'])
    if a.out.exists():
        require((a.out/'config.json').is_file() and json.loads((a.out/'config.json').read_text())==cfg,
                'Output configuration mismatch; use a fresh directory, do not edit saved configuration')
    else:
        a.out.mkdir(parents=True); write_json(a.out/'config.json',cfg)
    restricted=a.out/'restricted'; restricted.mkdir(exist_ok=True)
    rows=[]; contrasts=[]; audits=[]; folds=[]
    for model in MODELS:
        print(f'\n[{time.strftime("%H:%M:%S")}] Starting {model}',flush=True)
        # Per-model atomic checkpoints. Validated against original and alternative targets on resume.
        refit={}
        for label,d in [('original',original),('alternative',alt)]:
            path=restricted/f'{model}_{label}_oof.csv'
            if path.is_file():
                refit[label]=read_saved(path,d,lr,fmap)
                print(f'{model}: {label} OOF checkpoint reused',flush=True)
                for fold in range(1,n+1):
                    train=d.loc[d.fold.ne(fold)]; test=d.loc[d.fold.eq(fold)]
                    folds.append(dict(model=model,training_labels=label,fold=fold,train_days=len(train),train_positives=int(train[Y].sum()),test_days=len(test),test_positives=int(test[Y].sum())))
            else:
                refit[label]=oof(model,d,lr,seed,n,a.workers,label,folds)
                write_csv(path,refit[label])
        old=exact_join(saved[model][ID+[Y,'fold',S]].rename(columns={S:'saved'}),
                       refit['original'][ID+[Y,'fold',S]].rename(columns={S:'original_refit'}),
                       ID+[Y,'fold'],'Saved vs original refit')
        diff=np.abs(old.saved-old.original_refit)
        audits.append(dict(model=model,max_absolute_score_difference=float(diff.max()),mean_absolute_score_difference=float(diff.mean()),
                           all_close_atol_1e_8=bool(np.allclose(old.saved,old.original_refit,rtol=0,atol=1e-8))))
        for src in ('saved','original_refit'):
            rows.append(metric_row(model,src,'original_all_eligible',old[Y],old[src],old.subject_id))
        common=exact_join(alt[ID+[Y,'fold']],refit['alternative'][ID+[Y,'fold',S]].rename(columns={S:'alternative_refit'}),ID+[Y,'fold'],'Alternative refit')
        common=common.merge(old.rename(columns={Y:'old_y'}),on=ID+['fold'],how='left',validate='one_to_one',indicator=True)
        require(common['_merge'].eq('both').all(),'Missing original score on common days')
        for src in ('saved','original_refit'):
            rows.append(metric_row(model,src,'original_common_eligible',common.old_y,common[src],common.subject_id))
            rows.append(metric_row(model,src,'alternative_all_eligible',common[Y],common[src],common.subject_id))
        rows.append(metric_row(model,'alternative_refit','alternative_all_eligible',common[Y],common.alternative_refit,common.subject_id))
        contrasts.extend(paired_bootstrap(model,common,a.bootstrap,a.bootstrap_seed))
        write_csv(a.out/'ranking_metrics.csv',pd.DataFrame(rows))
        write_csv(a.out/'paired_contrasts.csv',pd.DataFrame(contrasts))
        write_csv(a.out/'reproduction_audit.csv',pd.DataFrame(audits))
        write_csv(a.out/'fold_metrics.csv',pd.DataFrame(folds))
        print(f'{model}: alternative refit AUROC={rows[-1]["auroc"]:.5f}, AP={rows[-1]["ap"]:.5f}; saved-original reproduction max difference={diff.max():.3g}',flush=True)
    write_json(a.out/'completion.json',dict(status='PASS',models=list(MODELS),original_eligible_days=len(original),alternative_eligible_days=len(alt),original_positives=int(original[Y].sum()),alternative_positives=int(alt[Y].sum()),all_models_reproduced_atol_1e_8=all(x['all_close_atol_1e_8'] for x in audits)))
    print('Finished. Review aggregate outputs; keep restricted OOF predictions private.',flush=True)

if __name__=='__main__':
    main()
