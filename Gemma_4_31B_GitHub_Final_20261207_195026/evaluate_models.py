"""Evaluate local MIMIC infection predictions. No LLM or Ollama required.

Inputs: run_predictions.py output and build_patient_histories.py targets.
Primary comparison: same successfully predicted patient-days across models,
with incomplete negative follow-up excluded. Outputs are aggregate only.
Run in an approved MIMIC research environment.
"""
import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, confusion_matrix

KEY = ['hadm_id', 'cutoff']
GROUP = ['memory_model', 'input_variant', 'repeat_index']
SCORE = 'infection_probability'
TARGET = 'hoi_next_24h'
FOLLOW = 'full_24h_followup'
COST = ['prediction_input_tokens', 'prediction_output_tokens', 'prediction_seconds',
        'memory_seconds', 'memory_llm_calls', 'memory_input_tokens', 'memory_output_tokens']
SETTINGS = ['llm_model', 'model_digest', 'seed', 'temperature', 'num_ctx',
            'num_predict', 'system_prompt', 'schema']


def require(frame, cols, name):
    missing = set(cols) - set(frame.columns)
    if missing or frame.empty:
        raise ValueError(f'{name}: empty file or missing columns {sorted(missing)}')


def normalize_keys(frame, name):
    frame['cutoff'] = pd.to_datetime(frame['cutoff'], errors='raise')
    for col in ['hadm_id', 'subject_id', 'hospital_day', 'repeat_index', 'seed']:
        if col in frame:
            v = pd.to_numeric(frame[col], errors='raise')
            if v.isna().any() or not np.isfinite(v).all() or (v % 1 != 0).any() or (v < (0 if col == 'seed' else 1)).any():
                raise ValueError(f'{name}: invalid {col}')
            frame[col] = v.astype('int64')
    if frame[KEY].isna().any().any():
        raise ValueError(f'{name}: missing admission/cutoff key')


def load_inputs(dirs, target_path, include_short):
    t = pd.read_csv(target_path)
    require(t, KEY + [TARGET, FOLLOW], 'targets')
    normalize_keys(t, 'targets')
    if t.duplicated(KEY).any() or not t[TARGET].isin([0, 1]).all() or not t[FOLLOW].isin([0, 1]).all():
        raise ValueError('Targets must have unique keys and binary labels/follow-up flags.')
    if ((t[TARGET] == 1) & (t[FOLLOW] != 1)).any():
        raise ValueError('Positive target with invalid follow-up flag.')
    frames, configs, warnings = [], [], []
    context_hashes = {}
    for directory in dirs:
        p = pd.read_csv(directory / 'predictions.csv')
        require(p, KEY + GROUP + ['subject_id', 'seed', 'llm_model', SCORE, 'status', 'error_code'] + COST + ['memory_token_accounting_complete'], str(directory))
        normalize_keys(p, str(directory))
        c = json.loads((directory / 'prediction_config.json').read_text(encoding='utf-8'))
        if any(k not in c for k in SETTINGS):
            raise ValueError(f'{directory}: incomplete prediction configuration')
        if not p.llm_model.eq(c['llm_model']).all():
            raise ValueError(f'{directory}: LLM name differs from configuration')
        mode = c.get('repeat_seed_mode', 'increment')
        if mode not in ('fixed', 'increment'):
            raise ValueError(f'{directory}: invalid repeat seed mode')
        expected_seed = c['seed'] if mode == 'fixed' else (c['seed'] + p.repeat_index - 1) % (2**31)
        if not p.seed.eq(expected_seed).all():
            raise ValueError(f'{directory}: unexpected prediction seeds')
        first = c.get('repeat_start', 1)
        if not p.repeat_index.between(first, first + c.get('repeats', 1) - 1).all():
            raise ValueError(f'{directory}: repeat indices outside declared range')
        for model, variant in p[['memory_model','input_variant']].drop_duplicates().itertuples(index=False, name=None):
            name = f'{model}__{variant}.jsonl'
            digest = c.get('context_sha256', {}).get(name)
            if not isinstance(digest, str) or len(digest) != 64:
                raise ValueError(f'{directory}: missing context hash for {name}')
            previous = context_hashes.setdefault(name, digest)
            if digest != previous:
                raise ValueError(f'{directory}: context hash differs for {name}; identical-input comparison invalid')
        if configs and (any(c[k] != configs[0][k] for k in SETTINGS) or
                        any(c.get(k) != configs[0].get(k) for k in ('backend','model_identity','thinking','top_p','context_budget_method'))):
            raise ValueError('Prediction runs use different LLMs/digests/settings. Evaluate them separately.')
        if len(p) != c.get('planned_predictions', len(p)):
            warnings.append(f'{directory}: only {len(p)} of {c.get("planned_predictions")} planned attempts are present; results may be partial.')
        frames.append(p)
        configs.append(c)
    p = pd.concat(frames, ignore_index=True)
    if p[GROUP].isna().any().any() or p.duplicated(KEY + GROUP).any():
        raise ValueError('Missing configuration fields or overlapping prediction keys. Do not combine overlapping runs.')
    if not p.status.isin(['ok', 'failed']).all():
        raise ValueError('Unexpected prediction status.')
    p[SCORE] = pd.to_numeric(p[SCORE], errors='raise')
    good = p.status.eq('ok')
    if not p.loc[good, SCORE].between(0, 1).all() or p.loc[~good, SCORE].notna().any():
        raise ValueError('Successful scores must be in [0,1]; failed scores must be blank.')
    for col in COST:
        p[col] = pd.to_numeric(p[col], errors='raise')
        if (p[col].dropna() < 0).any() or not np.isfinite(p[col].dropna()).all():
            raise ValueError(f'Invalid cost value: {col}')
    if p.groupby('hadm_id').subject_id.nunique().gt(1).any():
        raise ValueError('Inconsistent patient/admission mapping.')
    # Check patient and day fields too, if the target file contains them.
    tcols = KEY + [TARGET, FOLLOW] + [c for c in ['subject_id', 'hospital_day'] if c in t and c in p]
    merged = p.merge(t[tcols], on=KEY, how='left', validate='many_to_one', indicator=True, suffixes=('', '_target'))
    if not merged['_merge'].eq('both').all():
        raise ValueError('Some prediction keys have no matching target.')
    for col in ['subject_id', 'hospital_day']:
        if col + '_target' in merged and not merged[col].eq(merged[col + '_target']).all():
            raise ValueError(f'Mismatch between predictions and targets: {col}')
    merged = merged.drop(columns=['_merge'] + [c for c in ['subject_id_target', 'hospital_day_target'] if c in merged])
    merged['eligible'] = True if include_short else (merged[FOLLOW].eq(1) | merged[TARGET].eq(1))
    return merged, configs, warnings


def divide(a, b):
    return float(a / b) if b else np.nan


def mean(g, col):
    # Never silently treat unreported costs as zero.
    return float(g[col].mean()) if len(g) and g[col].notna().all() else np.nan


def metrics(g, threshold):
    n = len(g)
    y = g[TARGET].astype(int)
    s = g[SCORE]
    pos = int(y.sum())
    neg = n - pos
    tn, fp, fn, tp = confusion_matrix(y, s.ge(threshold), labels=[0, 1]).ravel() if n else (0, 0, 0, 0)
    rankable = pos > 0 and neg > 0
    complete = g['memory_token_accounting_complete'].astype(str).str.lower().isin(['true', '1'])
    total_complete = bool(n and complete.all() and g[['memory_input_tokens', 'memory_output_tokens', 'prediction_input_tokens', 'prediction_output_tokens']].notna().all().all())
    counts = s.value_counts()
    return dict(n_days=n, n_admissions=g.hadm_id.nunique(), n_patients=g.subject_id.nunique(),
                positives=pos, negatives=neg, prevalence=divide(pos, n),
                auroc=roc_auc_score(y, s) if rankable else np.nan,
                auprc_average_precision=average_precision_score(y, s) if rankable else np.nan,
                threshold=threshold, tp=tp, fp=fp, tn=tn, fn=fn,
                precision=divide(tp, tp + fp), recall=divide(tp, tp + fn),
                specificity=divide(tn, tn + fp), false_negative_rate=divide(fn, tp + fn),
                f1=divide(2 * tp, 2 * tp + fp + fn), accuracy=divide(tp + tn, n),
                n_unique_scores=s.nunique(), most_common_score=float(counts.index[0]) if n else np.nan,
                most_common_score_fraction=divide(int(counts.iloc[0]), n) if n else np.nan,
                avg_prediction_input_tokens=mean(g, 'prediction_input_tokens'),
                avg_prediction_output_tokens=mean(g, 'prediction_output_tokens'),
                avg_prediction_seconds=mean(g, 'prediction_seconds'),
                avg_memory_seconds=mean(g, 'memory_seconds'), avg_memory_llm_calls=mean(g, 'memory_llm_calls'),
                memory_token_accounting_fraction=divide(int(complete.sum()), n),
                avg_memory_input_tokens=mean(g, 'memory_input_tokens') if total_complete else np.nan,
                avg_memory_output_tokens=mean(g, 'memory_output_tokens') if total_complete else np.nan,
                avg_total_llm_tokens=float(g[['prediction_input_tokens', 'prediction_output_tokens', 'memory_input_tokens', 'memory_output_tokens']].sum(axis=1).mean()) if total_complete else np.nan)


def coverage(g):
    e = g[g.eligible]
    ok = e.status.eq('ok')
    pos = e[TARGET].eq(1)
    return dict(attempted=len(g), successful=int(g.status.eq('ok').sum()), failed=int(g.status.eq('failed').sum()),
                failure_rate=divide(int(g.status.eq('failed').sum()), len(g)),
                excluded_short_followup=int((~g.eligible).sum()), eligible_attempted=len(e),
                eligible_successful=int(ok.sum()), eligible_failed=int((~ok).sum()),
                eligible_positives=int(pos.sum()), positive_successful=int((pos & ok).sum()),
                positive_failed=int((pos & ~ok).sum()))


def keyset(g):
    return set(g[KEY].itertuples(index=False, name=None))


def select_keys(g, keys):
    return g[pd.MultiIndex.from_frame(g[KEY]).isin(keys)]


def compare(g, threshold):
    available, matched, reliability, errors, distributions, savings = [], [], [], [], [], []
    for k, a in g.groupby(GROUP, sort=True):
        base = dict(zip(GROUP, k))
        reliability.append({**base, **coverage(a)})
        good = a[a.eligible & a.status.eq('ok')]
        available.append({**base, **metrics(good, threshold)})
        for error, x in a[a.status.eq('failed')].groupby('error_code', dropna=False):
            errors.append({**base, 'error_code': error, 'count': len(x), 'eligible_count': int(x.eligible.sum()), 'eligible_positives': int((x.eligible & x[TARGET].eq(1)).sum())})
        for score, count in good[SCORE].value_counts().items():
            distributions.append({**base, 'score': score, 'count': count, 'fraction': count / len(good)})
    matched_frames = []
    for (variant, rep), a in g.groupby(['input_variant', 'repeat_index'], sort=True):
        by_model = {m: x[x.eligible & x.status.eq('ok')] for m, x in a.groupby('memory_model')}
        common = set.intersection(*(keyset(x) for x in by_model.values()))
        rows = []
        for model, x in by_model.items():
            xx = select_keys(x, common)
            row = {'memory_model': model, 'input_variant': variant, 'repeat_index': rep,
                   'models_compared': len(by_model), **metrics(xx, threshold)}
            rows.append(row)
            matched_frames.append(xx)
        matched.extend(rows)
        ref = next((r for r in rows if r['memory_model'] == 'full_history'), None)
        if ref:
            for row in rows:
                savings.append({k: row[k] for k in GROUP} | {'matched_days': row['n_days'],
                    'auroc_difference_vs_full': row['auroc'] - ref['auroc'],
                    'auprc_difference_vs_full': row['auprc_average_precision'] - ref['auprc_average_precision'],
                    **{name: 100 * (1 - divide(row[col], ref[col])) for name, col in [
                        ('input_token_reduction_pct', 'avg_prediction_input_tokens'),
                        ('prediction_time_reduction_pct', 'avg_prediction_seconds'),
                        ('total_llm_token_reduction_pct', 'avg_total_llm_tokens')]}})
    return available, matched, reliability, errors, distributions, savings, pd.concat(matched_frames, ignore_index=True)


def stability(g, thresholds, common=None):
    """Compare scores on paired successful eligible days, or one global cohort."""
    out = []
    eligible = g[g.eligible]
    if common is not None:
        eligible = select_keys(eligible, common)
    def pair(a, b, model, kind, v1, v2, r1, r2):
        cols = KEY + [SCORE, 'status', 'seed', 'prediction_input_tokens']
        j = a[cols + [TARGET]].merge(b[cols], on=KEY, suffixes=('_a', '_b'), validate='one_to_one')
        paired = j[j.status_a.eq('ok') & j.status_b.eq('ok')]
        x, y = paired[SCORE + '_a'], paired[SCORE + '_b']
        z = paired[TARGET]
        delta = (x-y).abs()
        pos, neg = z.eq(1), z.eq(0)
        rankable = bool(pos.any() and neg.any())
        auc_a = roc_auc_score(z, x) if rankable else np.nan
        auc_b = roc_auc_score(z, y) if rankable else np.nan
        ap_a = average_precision_score(z, x) if rankable else np.nan
        ap_b = average_precision_score(z, y) if rankable else np.nan
        rho = x.rank().corr(y.rank()) if x.nunique() > 1 and y.nunique() > 1 else np.nan
        same_seed = bool(len(j) and j.seed_a.eq(j.seed_b).all())
        if kind == 'identical_input':
            kind += '_same_seed' if same_seed else '_different_seed'
        for threshold in thresholds:
            aa, ab = x.ge(threshold), y.ge(threshold)
            switches = aa.ne(ab)
            out.append(dict(memory_model=model, comparison=kind, variant_a=v1, variant_b=v2, repeat_a=r1, repeat_b=r2,
                same_seed=same_seed, threshold=threshold, overlapping_attempts=len(j), successful_pairs=len(paired),
                positive_pairs=int(pos.sum()), negative_pairs=int(neg.sum()), paired_success_rate=divide(len(paired),len(j)),
                mean_absolute_score_change=float(delta.mean()), median_absolute_score_change=float(delta.median()),
                p95_absolute_score_change=float(delta.quantile(.95)), mean_signed_score_change=float((y-x).mean()),
                exact_score_agreement=divide(int(delta.eq(0).sum()),len(paired)), spearman_rho=rho,
                alert_switch_rate=divide(int(switches.sum()),len(paired)), positive_alert_switch_rate=divide(int((switches&pos).sum()),int(pos.sum())),
                negative_alert_switch_rate=divide(int((switches&neg).sum()),int(neg.sum())),
                alerts_a=int(aa.sum()), alerts_b=int(ab.sum()), alert_on_switches=int((~aa&ab).sum()), alert_off_switches=int((aa&~ab).sum()),
                auroc_a=auc_a, auroc_b=auc_b, auroc_change=auc_b-auc_a,
                auprc_a=ap_a, auprc_b=ap_b, auprc_change=ap_b-ap_a,
                avg_prediction_input_tokens_a=mean(paired,'prediction_input_tokens_a'), avg_prediction_input_tokens_b=mean(paired,'prediction_input_tokens_b')))
    for (model, rep), a in eligible.groupby(['memory_model', 'repeat_index']):
        variants = dict(tuple(a.groupby('input_variant')))
        if 'original' in variants:
            for v in sorted(set(variants) - {'original'}):
                pair(variants['original'], variants[v], model, 'equivalent_input', 'original', v, rep, rep)
    for (model, v), a in eligible.groupby(['memory_model', 'input_variant']):
        reps = dict(tuple(a.groupby('repeat_index')))
        for r1, r2 in combinations(sorted(reps), 2):
            pair(reps[r1], reps[r2], model, 'identical_input', v, v, r1, r2)
    return out


def global_cohort(g):
    return set.intersection(*(keyset(a[a.eligible & a.status.eq('ok')]) for _, a in g.groupby(GROUP)))


def noise_reference(rows):
    """Descriptive excess over the same-seed repeat, not a causal adjustment."""
    references = {}
    for r in rows:
        if r['comparison']=='identical_input_same_seed' and r['variant_a']=='original' and r['repeat_a']==1 and r['repeat_b']==2:
            references[(r['memory_model'],r['threshold'])] = r
    out = []
    for r in rows:
        if r['comparison'] != 'equivalent_input' or r['repeat_a'] != 1 or not r['same_seed']:
            continue
        ref = references.get((r['memory_model'],r['threshold']))
        if ref is None:
            continue
        out.append(dict(memory_model=r['memory_model'],variant=r['variant_b'],threshold=r['threshold'],
            n_days=r['successful_pairs'],positives=r['positive_pairs'],
            perturbation_mae=r['mean_absolute_score_change'],identical_input_mae=ref['mean_absolute_score_change'],
            excess_mae=r['mean_absolute_score_change']-ref['mean_absolute_score_change'],
            perturbation_alert_switch_rate=r['alert_switch_rate'],identical_input_alert_switch_rate=ref['alert_switch_rate'],
            excess_alert_switch_rate=r['alert_switch_rate']-ref['alert_switch_rate']))
    return out


def subgroup_metrics(g, path, threshold):
    sub = pd.read_csv(path)
    factors = ['age_65_plus', 'diabetes', 'ckd', 'copd', 'ever_icu']
    require(sub, ['hadm_id'] + factors, 'subgroups')
    if sub.hadm_id.isna().any() or sub.hadm_id.duplicated().any() or not sub[factors].isin([0, 1]).all().all():
        raise ValueError('Invalid subgroup data; expected one row per admission and binary flags.')
    merged = g.merge(sub[['hadm_id'] + factors], on='hadm_id', how='left', validate='many_to_one')
    if merged[factors].isna().any().any():
        raise ValueError('Matched prediction admissions missing from subgroup file.')
    out = []
    for k, a in merged.groupby(GROUP):
        for factor in factors:
            for level in [0, 1]:
                m = metrics(a[a[factor].eq(level)], threshold)
                out.append({**dict(zip(GROUP, k)), 'subgroup': factor, 'level': level, 'few_positive_events': m['positives'] < 10, **m})
    return out


def write_csv(out, name, rows, columns=None):
    pd.DataFrame(rows, columns=columns if not rows else None).to_csv(out / name, index=False, float_format='%.8g')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions-dir', type=Path, nargs='+', default=[Path('predictions_baseline_gemma31b')], help='One or more nonoverlapping runs with identical LLM settings.')
    parser.add_argument('--llm-model',help='Optional expected model ID; reject mismatched runs')
    parser.add_argument('--targets', type=Path, default=Path('patient_histories/prediction_targets.csv'))
    parser.add_argument('--out', type=Path, default=Path('evaluation_baseline_gemma31b'))
    parser.add_argument('--threshold', type=float, default=0.5, help='Fixed exploratory alert threshold; not fitted on test labels.')
    parser.add_argument('--stability-thresholds', nargs='+', type=float, default=[0.01,0.02,0.05,0.5], help='Prespecified exploratory thresholds, not fitted to outcome labels.')
    parser.add_argument('--require-stability-design', action='store_true', help='Require all five models, all three variants at repeat 1, and original repeat 2; reject partial or mismatched runs.')
    parser.add_argument('--include-short-followup', action='store_true', help='Sensitivity analysis: include incomplete negative windows.')
    parser.add_argument('--subgroups', type=Path, help='Optional subgroups.csv for matched subgroup results.')
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1 or any(not 0 <= x <= 1 for x in args.stability_thresholds):
        parser.error('Threshold must be in [0,1].')
    if args.out.exists() and any(args.out.iterdir()):
        parser.error('Output directory not empty; use a fresh --out directory.')
    data, configs, warnings = load_inputs(args.predictions_dir, args.targets, args.include_short_followup)
    if args.llm_model and configs[0]['llm_model'] != args.llm_model:
        parser.error('Prediction model differs from --llm-model')
    available, matched, reliability, errors, distributions, savings, matched_data = compare(data, args.threshold)
    if args.require_stability_design:
        models = ('full_history','sliding_window','mem0','letta','optmem')
        required = {(m,v,1) for m in models for v in ('original','reformatted','repeated')} | {(m,'original',2) for m in models}
        groups = dict(tuple(data.groupby(GROUP)))
        missing = required - set(groups)
        if missing:
            raise ValueError(f'Missing stability configurations: {sorted(missing)}')
        target_keys = keyset(pd.read_csv(args.targets, parse_dates=['cutoff']))
        for k,a in groups.items():
            if keyset(a) != target_keys:
                raise ValueError(f'{k}: attempts do not cover the same complete target cohort')
        if any(not groups[k].seed.eq(configs[0]['seed']).all() for k in required):
            raise ValueError('Required stability configurations must use the same base seed.')
        if warnings:
            raise ValueError('Incomplete prediction runs: ' + '; '.join(warnings))
    thresholds = sorted(set(args.stability_thresholds + [args.threshold]))
    stable = stability(data, thresholds)
    common = global_cohort(data)
    common_data = select_keys(data[data.eligible & data.status.eq('ok')], common)
    if args.require_stability_design and not common:
        raise ValueError('No successful eligible days shared across all configurations.')
    stable_common = stability(data, thresholds, common) if common else []
    global_metrics = [{**dict(zip(GROUP,k)), **metrics(a,args.threshold)} for k,a in common_data.groupby(GROUP)]
    if args.require_stability_design and len(global_metrics) and not global_metrics[0]['positives']:
        warnings.append('No positive events on the global common cohort; discrimination undefined.')
    subgroup = subgroup_metrics(matched_data, args.subgroups, args.threshold) if args.subgroups else None
    for r in matched:
        if r['models_compared'] < 2:
            warnings.append(f"Only one model for {r['input_variant']}, repeat {r['repeat_index']}; not a cross-model comparison.")
        if not r['positives'] or not r['negatives']:
            warnings.append(f"AUROC/AP undefined for {r['memory_model']}/{r['input_variant']}/repeat {r['repeat_index']} (missing a class).")
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out, 'model_comparison.csv', matched)
    write_csv(args.out, 'available_case_metrics.csv', available)
    write_csv(args.out, 'prediction_coverage.csv', reliability)
    write_csv(args.out, 'failure_breakdown.csv', errors, GROUP + ['error_code','count','eligible_count','eligible_positives'])
    write_csv(args.out, 'score_distribution.csv', distributions, GROUP + ['score','count','fraction'])
    write_csv(args.out, 'efficiency_comparison.csv', savings, GROUP + ['matched_days','auroc_difference_vs_full','auprc_difference_vs_full','input_token_reduction_pct','prediction_time_reduction_pct','total_llm_token_reduction_pct'])
    if stable:
        write_csv(args.out, 'stability_comparison.csv', stable)
    if stable_common:
        write_csv(args.out, 'stability_common_comparison.csv', stable_common)
        write_csv(args.out, 'stability_noise_reference.csv', noise_reference(stable_common))
    if global_metrics:
        write_csv(args.out, 'global_matched_model_comparison.csv', global_metrics)
        if args.subgroups:
            write_csv(args.out, 'global_matched_subgroup_metrics.csv', subgroup_metrics(common_data,args.subgroups,args.threshold))
    if subgroup is not None:
        write_csv(args.out, 'subgroup_metrics.csv', subgroup)
    config = dict(llm_model=configs[0]['llm_model'], model_digest=configs[0]['model_digest'],
                  settings={k: configs[0][k] for k in SETTINGS}, backend=configs[0].get('backend','ollama'), model_identity=configs[0].get('model_identity'), prediction_dirs=[str(p) for p in args.predictions_dir],
                  targets=str(args.targets), include_short_followup=args.include_short_followup, threshold=args.threshold,
                  total_attempts=len(data), stability_thresholds=thresholds, global_matched_days=len(common), global_matched_positives=int(common_data[TARGET].sum() // len(global_metrics)) if global_metrics else 0, warnings=list(dict.fromkeys(warnings)),
                  notes=['Primary comparison uses the intersection of successful eligible patient-days for each variant/repeat.',
                         'Average precision (AP) is used as the AUPRC summary; prevalence is its no-skill reference.',
                         'A missing score is never replaced with zero. Coverage is reported separately.',
                         'Threshold metrics are exploratory; no calibration or threshold fitting is performed.',
                         'Memory token totals are omitted when accounting is incomplete; shared/reused memory work is not charged as a new actual run by this evaluator.',
                         'These are descriptive patient-day metrics; repeated days are correlated. No confidence intervals or significance claims.',
                         'Stability comparisons use matched successful predictions; same-seed and different-seed repeats are distinguished; identical-input context hashes are verified.',
                         'Pairwise stability can use different cohorts. Global stability uses the intersection across every configuration and reports descriptive differences from the original same-seed repeat.',
                         'Repeated inference reuses existing memory contexts: memory costs in per-configuration tables are not new memory construction costs. Alert thresholds are exploratory and not clinically validated.'])
    (args.out / 'evaluation_config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    print('\nMatched model comparison (eligible successful patient-days):')
    print(pd.DataFrame(matched)[GROUP + ['n_days','positives','prevalence','auroc','auprc_average_precision','avg_prediction_input_tokens','avg_prediction_seconds']].to_string(index=False, float_format=lambda x: f'{x:.5f}'))
    print('\nPrediction coverage:')
    print(pd.DataFrame(reliability)[GROUP + ['attempted','successful','failed','positive_failed']].to_string(index=False))
    if not stable:
        print('\nNo stability pairs available. Run input perturbations or repeated predictions first.')
    for warning in dict.fromkeys(warnings):
        print('WARNING:', warning)
    print('\nFinished. Output:', args.out.resolve())


if __name__ == '__main__':
    main()