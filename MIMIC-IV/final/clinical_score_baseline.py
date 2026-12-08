"""SOFA-derived laboratory comparator for the MIMIC-IV HOI study.

Research only: NOT full SOFA, NOT a validated ward score or infection probability.
Uses latest available creatinine and platelets through each midnight cutoff.
No Ollama, Docker, new raw data extraction, or model fitting. Keep patient-level
inputs and clinical_score_predictions.csv in the approved research environment.
Requires pandas, numpy, scikit-learn (already used by the project).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

KEY = ['hadm_id', 'cutoff']
ID = ['subject_id', *KEY, 'hospital_day']
Y, FOLLOW = 'hoi_next_24h', 'full_24h_followup'
LABS = ['creatinine', 'platelets']
MODELS = {'full_history', 'sliding_window', 'mem0', 'letta', 'optmem'}
GROUP = ['memory_model', 'input_variant', 'repeat_index']
SCORE = 'clinical_score'
FACTORS = ['age_65_plus', 'diabetes', 'ckd', 'copd', 'ever_icu']


def require(d, cols, name):
    missing = set(cols) - set(d.columns)
    if missing or d.empty:
        raise ValueError(f'{name}: empty input or missing columns {sorted(missing)}')


def keys(d, name):
    d = d.copy()
    d['cutoff'] = pd.to_datetime(d.cutoff, errors='raise')
    if d.cutoff.isna().any() or not d.cutoff.eq(d.cutoff.dt.normalize()).all():
        raise ValueError(f'{name}: invalid midnight cutoffs')
    for c in ['subject_id', 'hadm_id', 'hospital_day', 'repeat_index']:
        if c in d:
            x = pd.to_numeric(d[c], errors='raise')
            if x.isna().any() or not np.isfinite(x).all() or (x < 1).any() or (x % 1 != 0).any():
                raise ValueError(f'{name}: invalid {c}')
            d[c] = x.astype('int64')
    return d


def unique(d, cols, name):
    if d.duplicated(cols).any():
        raise ValueError(f'{name}: duplicate keys {cols}')


def score_components(cr, plt):
    # Published SOFA-1 component cut points; >=5.0 follows MIMIC-IV SOFA SQL.
    # Platelets in K/uL (= 10^3/uL); creatinine in mg/dL.
    renal = pd.Series(np.select([cr >= 5, cr >= 3.5, cr >= 2, cr >= 1.2],
                               [4, 3, 2, 1], default=0), index=cr.index, dtype=float).where(cr.notna())
    coag = pd.Series(np.select([plt < 20, plt < 50, plt < 100, plt < 150],
                              [4, 3, 2, 1], default=0), index=plt.index, dtype=float).where(plt.notna())
    return renal, coag


def load_days(directory):
    d = pd.read_csv(directory / 'patient_daily.csv')
    t = pd.read_csv(directory / 'infection_labels.csv')
    require(d, ID + LABS, 'patient_daily.csv')
    require(t, KEY + [Y, FOLLOW], 'infection_labels.csv')
    d = keys(d[ID + LABS], 'daily'); t = keys(t[KEY + [Y, FOLLOW]], 'labels')
    unique(d, KEY, 'daily'); unique(t, KEY, 'labels')
    if not t[Y].isin([0, 1]).all() or not t[FOLLOW].isin([0, 1]).all() or ((t[Y] == 1) & (t[FOLLOW] != 1)).any():
        raise ValueError('Invalid labels or follow-up flags')
    d = d.merge(t, on=KEY, how='outer', validate='one_to_one', indicator=True)
    if not d['_merge'].eq('both').all():
        raise ValueError('Daily data and labels must have identical keys')
    d = d.drop(columns='_merge').sort_values(KEY).reset_index(drop=True)
    for _, g in d.groupby('hadm_id'):
        if (g.subject_id.nunique() != 1 or g.hospital_day.iloc[0] != 1
                or not g.hospital_day.diff().iloc[1:].eq(1).all()
                or not g.cutoff.diff().iloc[1:].eq(pd.Timedelta(days=1)).all()
                or g[Y].sum() > 1 or g[Y].iloc[:-1].any()):
            raise ValueError('Invalid admission history or target sequence')
    for c in LABS:
        d[c] = pd.to_numeric(d[c], errors='raise')
        if not np.isfinite(d[c].dropna()).all() or d[c].dropna().lt(0).any():
            raise ValueError(f'Invalid lab: {c}')
    return d


def make_scores(d):
    p = d[ID + [Y, FOLLOW]].copy()
    for c in LABS:
        p[c + '_latest'] = d.groupby('hadm_id')[c].ffill()
        last = d.cutoff.where(d[c].notna()).groupby(d.hadm_id).ffill()
        # Age in daily observation intervals, not actual specimen age.
        p[c + '_interval_age_days'] = (d.cutoff - last).dt.days
    p['renal_points'], p['coagulation_points'] = score_components(p.creatinine_latest, p.platelets_latest)
    p[SCORE] = p.renal_points + p.coagulation_points  # NaN if either component absent
    a, b = score_components(d.creatinine, d.platelets)
    p['same_interval_score'] = a + b
    p['eligible'] = p[FOLLOW].eq(1) | p[Y].eq(1)
    return p


def rank_metrics(d, score):
    n = len(d); pos = int(d[Y].sum()); ok = d[score].notna(); g = d.loc[ok]
    m = len(g); mp = int(g[Y].sum()); rankable = 0 < mp < m
    return dict(eligible_days=n, eligible_positives=pos, scored_days=m,
                scored_positives=mp, scored_negatives=m-mp,
                scored_admissions=g.hadm_id.nunique(), scored_patients=g.subject_id.nunique(),
                coverage=m/n if n else np.nan,
                positive_coverage=mp/pos if pos else np.nan,
                prevalence=mp/m if m else np.nan,
                auroc=roc_auc_score(g[Y], g[score]) if rankable else np.nan,
                auprc_average_precision=average_precision_score(g[Y], g[score]) if rankable else np.nan)


def read_predictions(dirs, p, llm_model, stability):
    frames = []
    for path in dirs:
        a = pd.read_csv(path / 'predictions.csv')
        require(a, ID + GROUP + ['llm_model', 'status', 'infection_probability'], str(path))
        a = keys(a[ID + GROUP + ['llm_model', 'status', 'infection_probability']], str(path))
        if not a.llm_model.eq(llm_model).all():
            raise ValueError(f'{path}: expected {llm_model}')
        a.infection_probability = pd.to_numeric(a.infection_probability, errors='raise')
        ok = a.status.eq('ok')
        if not a.status.isin(['ok', 'failed']).all() or not a.loc[ok, 'infection_probability'].between(0, 1).all() or a.loc[~ok, 'infection_probability'].notna().any():
            raise ValueError(f'{path}: invalid prediction status or score')
        frames.append(a)
    a = pd.concat(frames, ignore_index=True)
    unique(a, KEY + GROUP, 'predictions')
    expected = {(m, v, r) for m in MODELS for v, r in ([('original', 1), ('original', 2), ('reformatted', 1), ('repeated', 1)] if stability else [('original', 1)])}
    actual = set(a[GROUP].itertuples(index=False, name=None))
    if actual != expected:
        raise ValueError(f'Expected exactly {len(expected)} configurations; got {len(actual)}. Check prediction directories.')
    pkeys = pd.MultiIndex.from_frame(p[KEY])
    a = a.merge(p[ID + [Y, FOLLOW, 'eligible']], on=KEY, how='left', validate='many_to_one', suffixes=('', '_target'))
    for c in ['subject_id', 'hospital_day']:
        if not a[c].eq(a[c+'_target']).all():
            raise ValueError(f'Prediction {c} mismatch')
    for name, g in a.groupby(GROUP):
        if len(g) != len(p) or not pd.MultiIndex.from_frame(g[KEY]).isin(pkeys).all():
            raise ValueError(f'{name}: prediction attempts do not cover the original cohort')
    return a


def read_logistic(path, p):
    a = pd.read_csv(path)
    require(a, ID + [Y, FOLLOW, 'infection_probability'], 'logistic predictions')
    a = keys(a[ID + [Y, FOLLOW, 'infection_probability']], 'logistic predictions')
    unique(a, KEY, 'logistic predictions')
    a.infection_probability = pd.to_numeric(a.infection_probability, errors='raise')
    if not a.infection_probability.between(0, 1).all():
        raise ValueError('Invalid logistic probabilities')
    q = p[p.eligible][ID + [Y, FOLLOW]].merge(a, on=KEY, how='outer', validate='one_to_one', suffixes=('', '_lr'), indicator=True)
    if not q['_merge'].eq('both').all() or any(not q[c].eq(q[c+'_lr']).all() for c in ['subject_id','hospital_day',Y,FOLLOW]):
        raise ValueError('Logistic cohort/labels mismatch')
    return a


def matched_comparison(p, llm, lr, scope):
    # Every displayed model uses exactly the same successful and scoreable days.
    if scope == 'original':
        llm = llm[llm.input_variant.eq('original') & llm.repeat_index.eq(1)]
    eligible = p[p.eligible].copy()
    common = set(eligible[KEY].itertuples(index=False, name=None))
    for _, g in llm.groupby(GROUP):
        common &= set(g.loc[g.status.eq('ok') & g.eligible, KEY].itertuples(index=False, name=None))
    if lr is not None:
        common &= set(lr[KEY].itertuples(index=False, name=None))
    before = eligible[pd.MultiIndex.from_frame(eligible[KEY]).isin(common)]
    rows, coverage = [], []
    for variant, col in [('latest_available', SCORE), ('same_interval_only', 'same_interval_score')]:
        coverage.append({'scope': scope, 'clinical_variant': variant, **rank_metrics(before, col)})
        q = before[before[col].notna()].copy()
        if q.empty:
            continue
        rows.append({'scope':scope, 'clinical_variant':variant,'model':'partial_sofa_lab', 'input_variant':'not_applicable','repeat_index':0, **rank_metrics(q,col)})
        for (model, v, r), g in llm.groupby(GROUP):
            z = q[ID + [Y]].merge(g[KEY + ['infection_probability']], on=KEY, validate='one_to_one')
            rows.append({'scope':scope, 'clinical_variant':variant,'model':model,'input_variant':v,'repeat_index':r, **rank_metrics(z,'infection_probability')})
        if lr is not None:
            z = q[ID + [Y]].merge(lr[KEY + ['infection_probability']], on=KEY, validate='one_to_one')
            rows.append({'scope':scope, 'clinical_variant':variant,'model':'logistic_regression','input_variant':'not_applicable','repeat_index':0, **rank_metrics(z,'infection_probability')})
    return rows, coverage


def subgroup_metrics(p, path):
    s = pd.read_csv(path)
    require(s, ['subject_id','hadm_id'] + FACTORS, 'subgroups')
    unique(s, ['hadm_id'], 'subgroups')
    if not s[FACTORS].isin([0,1]).all().all():
        raise ValueError('Invalid subgroup flags')
    a = p.merge(s[['subject_id','hadm_id'] + FACTORS], on=['subject_id','hadm_id'], validate='many_to_one', how='left')
    if a[FACTORS].isna().any().any():
        raise ValueError('Missing subgroup flags')
    rows = []
    for c in FACTORS:
        for level in [0, 1]:
            for variant, col in [('latest_available', SCORE), ('same_interval_only', 'same_interval_score')]:
                row = rank_metrics(a[a[c].eq(level)], col)
                rows.append({'subgroup':c,'level':level,'clinical_variant':variant, **row, 'few_positive_events':row['scored_positives']<10})
    return rows


def self_test():
    cr = pd.Series([0,1.19,1.2,1.99,2,3.49,3.5,4.99,5,np.nan])
    plt = pd.Series([150,149,100,99,50,49,20,19,0,np.nan])
    a,b = score_components(cr,plt)
    assert a.iloc[:-1].tolist() == [0,0,1,1,2,2,3,3,4] and pd.isna(a.iloc[-1])
    assert b.iloc[:-1].tolist() == [0,1,1,2,2,3,3,4,4] and pd.isna(b.iloc[-1])
    d = pd.DataFrame({'subject_id':[1,1,1,2], 'hadm_id':[1,1,1,2], 'hospital_day':[1,2,3,1], 'cutoff':pd.to_datetime(['2020-01-02','2020-01-03','2020-01-04','2020-01-02']), 'creatinine':[np.nan,2,np.nan,np.nan], 'platelets':[150,np.nan,49,10],Y:[0,0,1,0],FOLLOW:[1,1,1,1]})
    p = make_scores(d)
    assert pd.isna(p[SCORE].iloc[0]) and p[SCORE].iloc[1:3].tolist()==[2,5] and pd.isna(p[SCORE].iloc[3])
    assert p.same_interval_score.isna().all()
    assert p.creatinine_interval_age_days.iloc[2]==1
    assert rank_metrics(p,SCORE)['scored_days']==2
    print('Self-test passed: exact thresholds, missing values, no future fill, admission isolation, stale values and coverage.')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input-dir', type=Path, default=Path('cleaned_labeled_sql'))
    ap.add_argument('--out', type=Path, default=Path('evaluation_clinical_score'))
    ap.add_argument('--llm-predictions-dir', type=Path, nargs='+')
    ap.add_argument('--logistic-predictions', type=Path)
    ap.add_argument('--include-stability', action='store_true', help='Expect all 20 configurations in supplied LLM directories.')
    ap.add_argument('--llm-model', default='google/gemma-4-31B-it')
    ap.add_argument('--self-test', action='store_true')
    args = ap.parse_args()
    if args.self_test:
        self_test(); return
    if args.include_stability and not args.llm_predictions_dir:
        ap.error('--include-stability requires LLM prediction directories')
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        ap.error('Choose an empty output directory; existing results are not overwritten.')
    p = make_scores(load_days(args.input_dir)); e = p[p.eligible]
    overall = [{'clinical_variant':v, **rank_metrics(e,c)} for v,c in [('latest_available',SCORE),('same_interval_only','same_interval_score')]]
    lr = read_logistic(args.logistic_predictions,p) if args.logistic_predictions else None
    matched, coverage = [], []
    if args.llm_predictions_dir:
        a = read_predictions(args.llm_predictions_dir,p,args.llm_model,args.include_stability)
        for scope in ['original'] + (['global_stability'] if args.include_stability else []):
            m,c = matched_comparison(p,a,lr,scope); matched.extend(m); coverage.extend(c)
    elif lr is not None:
        for v,c in [('latest_available',SCORE),('same_interval_only','same_interval_score')]:
            q = e[e[c].notna()]; z=q.merge(lr[KEY+['infection_probability']],on=KEY,validate='one_to_one')
            matched.extend([{'scope':'logistic_only','clinical_variant':v,'model':'partial_sofa_lab',**rank_metrics(z,c)}, {'scope':'logistic_only','clinical_variant':v,'model':'logistic_regression',**rank_metrics(z,'infection_probability')}])
    sg = subgroup_metrics(e,args.input_dir/'subgroups.csv') if (args.input_dir/'subgroups.csv').is_file() else []
    config = dict(model='partial_sofa_lab', score_range=[0,8], units={'creatinine':'mg/dL','platelets':'K/uL'},
                  references=['Vincent et al. (1996), doi:10.1007/BF01709751','Singer et al. (2016), doi:10.1001/jama.2016.0287','https://github.com/MIT-LCP/mimic-code/blob/main/mimic-iv/concepts_duckdb/score/sofa.sql'],
                  input_dir=str(args.input_dir), llm_prediction_dirs=[str(x) for x in args.llm_predictions_dir or []],
                  logistic_predictions=str(args.logistic_predictions) if args.logistic_predictions else None,
                  include_stability=args.include_stability, llm_model=args.llm_model, total_days=len(p), excluded_short_followup=int((~p.eligible).sum()),
                  notes=['Not full SOFA, not a validated ward score, not an infection probability. No calibrated threshold or fitted model.', 'SOFA-1 renal component uses creatinine only; urine output unavailable. Four other organ systems unavailable. Uses latest available daily results, not worst 24h results.', 'Forward fill within admission only; missing component makes entire score missing. Same-interval analysis is a sensitivity check.', 'Daily extraction availability and units assumed valid; interval age is not specimen age. No raw timestamps revalidated.', 'Matched results condition on score availability and successful predictions; not directly comparable with prior larger cohorts.', 'Subgroup flags used only for evaluation. Repeated patient-days correlated; no significance claims.'])
    args.out.mkdir(parents=True,exist_ok=True)
    p.to_csv(args.out/'clinical_score_predictions.csv',index=False)
    pd.DataFrame(overall).to_csv(args.out/'clinical_score_metrics.csv',index=False)
    if sg: pd.DataFrame(sg).to_csv(args.out/'clinical_score_subgroup_metrics.csv',index=False)
    if matched: pd.DataFrame(matched).to_csv(args.out/'matched_model_comparison.csv',index=False)
    if coverage: pd.DataFrame(coverage).to_csv(args.out/'matched_cohort_coverage.csv',index=False)
    (args.out/'clinical_score_config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    print(pd.DataFrame(overall).to_string(index=False))
    if matched:
        print('\nMatched comparisons:')
        print(pd.DataFrame(matched)[['scope','clinical_variant','model','scored_days','scored_positives','auroc','auprc_average_precision']].to_string(index=False))
    print(f'Finished. Output: {args.out.resolve()}')


if __name__=='__main__':
    main()