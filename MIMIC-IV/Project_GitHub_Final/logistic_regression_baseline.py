"""Simple MIMIC-IV logistic regression baseline (no Ollama required).

Fit on patient-disjoint training folds and predict held-out patients only.
Features: age, recorded gender, hospital day, latest observed value of each
of the ten extracted labs (forward-filled within admission, never backwards).
Remaining missing values are imputed using training-fold medians; missingness
indicators and scaling are fitted on the training fold only.
Optional comparison against saved LLM predictions on identical eligible days.
Keep all patient-level files within an approved MIMIC research environment.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

KEY = ['hadm_id', 'cutoff']
LABS = ['wbc', 'neutrophils_pct', 'crp', 'lactate', 'creatinine',
        'glucose', 'platelets', 'hemoglobin', 'sodium', 'bicarbonate']
NUM = ['age', 'hospital_day'] + LABS
FEATURES = NUM + ['gender']
Y = 'hoi_next_24h'
FOLLOW = 'full_24h_followup'
SCORE = 'infection_probability'


def require(df, columns, name):
    missing = set(columns) - set(df.columns)
    if missing or df.empty:
        raise ValueError(f'{name}: empty input or missing columns {sorted(missing)}')


def normalize_keys(df, name):
    df['cutoff'] = pd.to_datetime(df['cutoff'], errors='raise')
    for c in ['hadm_id', 'subject_id', 'hospital_day']:
        if c in df:
            x = pd.to_numeric(df[c], errors='raise')
            if x.isna().any() or not np.isfinite(x).all() or (x <= 0).any() or (x % 1 != 0).any():
                raise ValueError(f'{name}: invalid {c}')
            df[c] = x.astype('int64')
    if df[KEY].isna().any().any() or not df.cutoff.eq(df.cutoff.dt.normalize()).all():
        raise ValueError(f'{name}: invalid midnight cutoff or admission key')


def load_data(directory):
    d = pd.read_csv(directory / 'patient_daily.csv')
    t = pd.read_csv(directory / 'infection_labels.csv')
    require(d, KEY + ['subject_id'] + FEATURES, 'patient_daily.csv')
    require(t, KEY + [Y, FOLLOW], 'infection_labels.csv')
    d = d[KEY + ['subject_id'] + FEATURES].copy()
    t = t[KEY + [Y, FOLLOW]].copy()
    for name, frame in [('daily', d), ('labels', t)]:
        normalize_keys(frame, name)
        if frame.duplicated(KEY).any():
            raise ValueError(f'{name}: duplicate patient-day keys')
    if not t[Y].isin([0, 1]).all() or not t[FOLLOW].isin([0, 1]).all():
        raise ValueError('Targets and follow-up flags must be binary.')
    if ((t[Y] == 1) & (t[FOLLOW] != 1)).any():
        raise ValueError('Positive outcome has invalid follow-up flag.')
    if d.groupby('hadm_id').subject_id.nunique().gt(1).any():
        raise ValueError('Inconsistent patient/admission mapping.')
    for c in NUM:
        d[c] = pd.to_numeric(d[c], errors='raise').astype(float)
        if not np.isfinite(d[c].dropna()).all():
            raise ValueError(f'Invalid numeric feature: {c}')
    d['gender'] = d['gender'].fillna('Unknown').astype(str)
    # Explicit allowlist above prevents labels, IDs, discharge, and retrospective
    # diagnosis/ICU subgroup flags from entering the feature matrix.
    d = d.merge(t, on=KEY, how='outer', validate='one_to_one', indicator=True)
    if not d['_merge'].eq('both').all():
        raise ValueError('Daily records and target keys do not match.')
    d = d.drop(columns='_merge').sort_values(KEY).reset_index(drop=True)
    for _, a in d.groupby('hadm_id', sort=False):
        if (a.hospital_day.iloc[0] != 1 or not a.hospital_day.diff().iloc[1:].eq(1).all()
                or not a.cutoff.diff().iloc[1:].eq(pd.Timedelta(days=1)).all()):
            raise ValueError('Expected consecutive hospital-day cutoffs starting at day 1.')
        if a[Y].sum() > 1 or a[Y].iloc[:-1].any():
            raise ValueError('Positive outcome must be the final prediction day.')
    # Past-only feature construction BEFORE dropping incomplete evaluation windows.
    # Never use backward filling, centered windows, or full-admission statistics.
    d[LABS] = d.groupby('hadm_id', sort=False)[LABS].ffill()
    eligible = d[FOLLOW].eq(1) | d[Y].eq(1)
    return d.loc[eligible].reset_index(drop=True), int((~eligible).sum())


def build_model():
    numeric = Pipeline([
        ('impute', SimpleImputer(strategy='median', add_indicator=True, keep_empty_features=True)),
        ('scale', StandardScaler()),
    ])
    preprocess = ColumnTransformer([
        ('numeric', numeric, NUM),
        ('gender', OneHotEncoder(handle_unknown='ignore'), ['gender']),
    ])
    return Pipeline([
        ('preprocess', preprocess),
        ('classifier', LogisticRegression(C=1.0, max_iter=2000, solver='lbfgs')),
    ])


def ratio(a, b):
    return float(a / b) if b else np.nan


def metrics(d, threshold):
    y = d[Y].astype(int)
    s = d[SCORE]
    pos = int(y.sum())
    n = len(d)
    tn, fp, fn, tp = confusion_matrix(y, s.ge(threshold), labels=[0, 1]).ravel() if n else (0, 0, 0, 0)
    rankable = 0 < pos < n
    return dict(n_days=n, n_admissions=d.hadm_id.nunique(), n_patients=d.subject_id.nunique(),
                positives=pos, negatives=n-pos, prevalence=ratio(pos, n),
                auroc=roc_auc_score(y, s) if rankable else np.nan,
                auprc_average_precision=average_precision_score(y, s) if rankable else np.nan,
                threshold=threshold, tp=int(tp), fp=int(fp), tn=int(tn), fn=int(fn),
                precision=ratio(tp, tp+fp), recall=ratio(tp, tp+fn),
                specificity=ratio(tn, tn+fp), false_negative_rate=ratio(fn, fn+tp),
                f1=ratio(2*tp, 2*tp+fp+fn), accuracy=ratio(tp+tn, n))


def cross_validate(d, folds, seed, threshold):
    # Stratify patients by whether they have any positive prediction day.
    # Split patient IDs (not rows or admissions), so all their stays stay together.
    patients = d.groupby('subject_id', sort=True)[Y].max().reset_index()
    counts = patients[Y].value_counts()
    if len(counts) != 2 or counts.min() < folds:
        raise ValueError(f'Need at least {folds} patients in each infection stratum; use fewer folds or more data.')
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    out, reports = [], []
    for fold, (train_i, test_i) in enumerate(splitter.split(patients.subject_id, patients[Y]), 1):
        train_ids = set(patients.iloc[train_i].subject_id)
        test_ids = set(patients.iloc[test_i].subject_id)
        assert not train_ids & test_ids
        train = d[d.subject_id.isin(train_ids)]
        test = d[d.subject_id.isin(test_ids)]
        model = build_model()
        model.fit(train[FEATURES], train[Y])
        p = test[['subject_id', *KEY, 'hospital_day', Y, FOLLOW]].copy()
        p[SCORE] = model.predict_proba(test[FEATURES])[:, 1]
        p['fold'] = fold
        if not p[SCORE].between(0, 1).all():
            raise RuntimeError('Invalid logistic regression score.')
        row = {'fold': fold, 'train_patients': len(train_ids), 'train_days': len(train),
               'train_positives': int(train[Y].sum()), **metrics(p, threshold)}
        print(f'Fold {fold}/{folds}: {len(train_ids)} train patients, {len(test_ids)} test patients, '
              f'{row["positives"]} positive test days | AUROC={row["auroc"]:.4f} | AP={row["auprc_average_precision"]:.5f}', flush=True)
        out.append(p)
        reports.append(row)
    p = pd.concat(out, ignore_index=True).sort_values(KEY)
    if len(p) != len(d) or p.duplicated(KEY).any() or p.groupby('subject_id').fold.nunique().gt(1).any():
        raise RuntimeError('Out-of-fold coverage or patient isolation check failed.')
    return p, pd.DataFrame(reports)


def compare_llm(p, directory, threshold):
    llm = pd.read_csv(directory / 'predictions.csv')
    require(llm, KEY + ['subject_id', 'memory_model', 'input_variant', 'repeat_index', 'llm_model', 'status', SCORE], 'LLM predictions')
    normalize_keys(llm, 'LLM predictions')
    llm = llm[llm.input_variant.eq('original') & llm.repeat_index.eq(1)].copy()
    if llm.empty or llm.llm_model.nunique() != 1 or llm.duplicated(KEY + ['memory_model']).any():
        raise ValueError('Expected unique original/repeat-1 predictions from one LLM run.')
    if not llm.status.isin(['ok', 'failed']).all():
        raise ValueError('Unexpected LLM prediction status.')
    llm[SCORE] = pd.to_numeric(llm[SCORE], errors='raise')
    good = llm.status.eq('ok')
    if not llm.loc[good, SCORE].between(0, 1).all() or llm.loc[~good, SCORE].notna().any():
        raise ValueError('Invalid LLM prediction scores.')
    if llm.groupby('hadm_id').subject_id.nunique().gt(1).any():
        raise ValueError('LLM patient/admission mapping is inconsistent.')
    # Intersect successful prediction keys across ALL supplied original models.
    keys = set(p[KEY].itertuples(index=False, name=None))
    by_model = {name: g[g.status.eq('ok')] for name, g in llm.groupby('memory_model')}
    for g in by_model.values():
        keys &= set(g[KEY].itertuples(index=False, name=None))
    if not keys:
        raise ValueError('No common eligible, successful patient-days for comparison.')
    matched = p[pd.MultiIndex.from_frame(p[KEY]).isin(keys)].copy()
    rows = [{'model': 'logistic_regression', 'llm_model': '', **metrics(matched, threshold)}]
    for name, g in by_model.items():
        m = matched.drop(columns=SCORE).merge(g[KEY + ['subject_id', SCORE]], on=KEY,
                                             validate='one_to_one', suffixes=('', '_llm'))
        if len(m) != len(matched) or not m.subject_id.eq(m.subject_id_llm).all():
            raise ValueError('LLM patient identifiers do not match cleaned data.')
        rows.append({'model': name, 'llm_model': str(g.llm_model.iloc[0]), **metrics(m, threshold)})
    return pd.DataFrame(rows)


def subgroup_metrics(p, path, threshold):
    s = pd.read_csv(path)
    groups = ['age_65_plus', 'diabetes', 'ckd', 'copd', 'ever_icu']
    require(s, ['hadm_id', 'subject_id'] + groups, 'subgroups.csv')
    if s.hadm_id.duplicated().any() or any(not s[c].isin([0, 1]).all() for c in groups):
        raise ValueError('Subgroup flags must be binary and unique by admission.')
    # Subgroups are used ONLY for evaluation, never for training or prediction.
    m = p.merge(s[['hadm_id', 'subject_id'] + groups], on=['hadm_id', 'subject_id'],
                how='left', validate='many_to_one')
    if m[groups].isna().any().any():
        raise ValueError('Missing subgroup record for some evaluated admissions.')
    rows = []
    for c in groups:
        for level in (0, 1):
            a = m[m[c].eq(level)]
            row = metrics(a, threshold)
            rows.append({'subgroup': c, 'level': level, **row, 'few_positive_events': row['positives'] < 10})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input-dir', type=Path, default=Path('cleaned_labeled_sql'))
    ap.add_argument('--out', type=Path, default=Path('evaluation_logistic_regression'))
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--threshold', type=float, default=0.5)
    ap.add_argument('--llm-predictions-dir', type=Path, help='Optional run_predictions.py output directory for a matched comparison.')
    args = ap.parse_args()
    if args.folds < 2 or not 0 <= args.threshold <= 1 or not 0 <= args.seed < 2**32:
        ap.error('Use at least two folds, threshold in [0,1], and a valid seed.')
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        ap.error('Output directory not empty. Choose a fresh --out directory.')
    d, excluded = load_data(args.input_dir)
    print(f'{len(d)} eligible patient-days, {d.subject_id.nunique()} patients, {int(d[Y].sum())} positive days; excluded {excluded} incomplete negative follow-up days.', flush=True)
    p, folds = cross_validate(d, args.folds, args.seed, args.threshold)
    overall = {'model': 'logistic_regression', **metrics(p, args.threshold)}
    comparison = compare_llm(p, args.llm_predictions_dir, args.threshold) if args.llm_predictions_dir else None
    sg_path = args.input_dir / 'subgroups.csv'
    sg = subgroup_metrics(p, sg_path, args.threshold) if sg_path.is_file() else None
    config = dict(model='logistic_regression', folds=args.folds, seed=args.seed, threshold=args.threshold,
                  features=FEATURES, laboratory_history='latest available value through cutoff; forward-fill within admission only',
                  missing_values='training-fold median imputation with missingness indicators',
                  split='StratifiedKFold on unique patient IDs, stratified by any positive eligible day',
                  regularization='L2, C=1.0 (scikit-learn default)', class_weight=None,
                  excluded_short_followup_days=excluded, llm_predictions_dir=str(args.llm_predictions_dir) if args.llm_predictions_dir else None,
                  notes=['Out-of-fold scores are held out per patient, not an independent external test.',
                         'Average precision is used for AUPRC; prevalence is the no-skill reference.',
                         'Threshold is fixed, not fitted to evaluation labels.',
                         'No future diagnoses, subgroup flags, timestamps, or identifiers used as features.',
                         'No raw timestamps revalidated here; assumes extraction was leakage-safe.',
                         'Patient-days are correlated; results are descriptive, with no significance tests.',
                         'If LLM choice used this cohort, matched LLM comparisons remain exploratory.'])
    args.out.mkdir(parents=True, exist_ok=True)
    p.to_csv(args.out / 'logistic_predictions.csv', index=False)
    folds.to_csv(args.out / 'fold_metrics.csv', index=False)
    pd.DataFrame([overall]).to_csv(args.out / 'logistic_metrics.csv', index=False)
    if comparison is not None:
        comparison.to_csv(args.out / 'llm_comparison.csv', index=False)
    if sg is not None:
        sg.to_csv(args.out / 'subgroup_metrics.csv', index=False)
    (args.out / 'logistic_config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    print('\nOverall out-of-fold metrics:')
    print(pd.DataFrame([overall])[['n_days', 'positives', 'prevalence', 'auroc', 'auprc_average_precision', 'recall', 'f1']].to_string(index=False))
    if comparison is not None:
        print('\nMatched comparison:')
        print(comparison[['model', 'llm_model', 'n_days', 'positives', 'auroc', 'auprc_average_precision']].to_string(index=False))
    print(f'Finished. Output: {args.out.resolve()}')


if __name__ == '__main__':
    main()