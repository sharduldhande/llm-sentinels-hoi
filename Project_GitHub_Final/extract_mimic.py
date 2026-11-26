"""Minimal MIMIC-IV laboratory-only patient-day extraction for HOI research.
Run locally in an approved MIMIC environment. Requires pandas and numpy.
Uses admission and daily labels from run_infection_sql.py; no relabeling.
See --help. Do not send restricted MIMIC data to external services.
"""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd

# One blood-lab item per feature. Units are normalized to lower case.
# Accept only equivalent units, plus explicit CRP conversion below.
LABS = {
    51301: ('wbc', 'K/uL', {'k/ul', '10^3/ul', '10*3/ul', '10^9/l'}),
    51256: ('neutrophils_pct', '%', {'%'}),
    50889: ('crp', 'mg/L', {'mg/l', 'mg/dl'}),
    50813: ('lactate', 'mmol/L', {'mmol/l'}),
    50912: ('creatinine', 'mg/dL', {'mg/dl'}),
    50931: ('glucose', 'mg/dL', {'mg/dl'}),
    51265: ('platelets', 'K/uL', {'k/ul', '10^3/ul', '10*3/ul', '10^9/l'}),
    51222: ('hemoglobin', 'g/dL', {'g/dl'}),
    50983: ('sodium', 'mEq/L', {'meq/l', 'mmol/l'}),
    50882: ('bicarbonate', 'mEq/L', {'meq/l', 'mmol/l'}),
}
FEATURES = [v[0] for v in LABS.values()]
DAY = pd.Timedelta(days=1)
KEY = ['hadm_id', 'cutoff', 'feature']


def file_at(root, module, name):
    for suffix in ('.csv.gz', '.csv'):
        p = root / module / (name + suffix)
        if p.is_file():
            return p
    raise FileNotFoundError(f'Missing {module}/{name}.csv.gz (or .csv) under {root}')


def read(root, module, name, **kwargs):
    return pd.read_csv(file_at(root, module, name), **kwargs)


def load_cohort(root, labels_dir, n, seed):
    """Use SQL output as the single source of truth for eligibility and outcomes."""
    a = pd.read_csv(labels_dir/'hoi_admissions_mimic4.csv',
                    parse_dates=['admittime','dischtime','onset_time','at_risk_end'])
    # No inferred infection status or subgroup definitions here.
    required = {'subject_id','hadm_id','age','admittime','dischtime','onset_time',
                'at_risk_end','y_confirmed','diabetes','ckd','copd','icu'}
    if not required.issubset(a.columns):
        raise ValueError(f'Missing SQL admission columns: {required-set(a.columns)}')
    for col in ['admittime','dischtime','onset_time','at_risk_end']:
        a[col] = pd.to_datetime(a[col], errors='raise')
    if a.empty or a['hadm_id'].isna().any() or a['hadm_id'].duplicated().any():
        raise ValueError('SQL admission labels must contain unique nonempty hadm_id values.')
    if not a['y_confirmed'].isin([0,1]).all() or not a['y_confirmed'].eq(a['onset_time'].notna().astype(int)).all():
        raise ValueError('Invalid admission-level infection labels.')
    expected_end = a['onset_time'].fillna(a['dischtime'])
    if not a['at_risk_end'].eq(expected_end).all():
        raise ValueError('SQL at-risk end must equal onset or discharge.')
    # Reproducible random admission sample; preserve original prevalence in expectation.
    a = a.sort_values('hadm_id')
    if n and len(a) > n:
        a = a.sample(n=n, random_state=seed)
    a = a.sort_values('hadm_id').reset_index(drop=True)
    # Check local data version/IDs and timing match SQL; only gender comes from patients.
    local = read(root, 'hosp', 'admissions', usecols=['subject_id','hadm_id','admittime','dischtime'],
                 parse_dates=['admittime','dischtime'])
    local = local[local['hadm_id'].isin(a['hadm_id'])]
    check = a.merge(local, on=['subject_id','hadm_id','admittime','dischtime'], validate='one_to_one')
    if len(check) != len(a):
        raise ValueError('SQL admission labels do not match local MIMIC admissions. Check version.')
    p = read(root, 'hosp','patients',usecols=['subject_id','gender'])
    a = a.merge(p, on='subject_id', how='left', validate='many_to_one')
    return a.rename(columns={'onset_time':'infection_onset'})


def subgroups(a):
    g = a[['subject_id','hadm_id','age','diabetes','ckd','copd','icu']].copy()
    g['age_65_plus'] = (g['age'] >= 65).astype(int)
    return g.rename(columns={'icu':'ever_icu'})


def latest(frame):
    # Keep the most recent specimen time among results available in that day.
    # Storetime and unique event ID resolve ties deterministically.
    return frame.sort_values(['charttime','available','labevent_id']).drop_duplicates(KEY, keep='last')


def extract_labs(root, a, chunksize):
    dictionary = read(root, 'hosp', 'd_labitems', usecols=['itemid','label','fluid'])
    selected = dictionary[dictionary['itemid'].isin(LABS)].copy()
    if set(selected['itemid']) != set(LABS) or not selected['fluid'].str.lower().eq('blood').all():
        raise ValueError('Lab dictionary does not match expected blood item IDs. Check MIMIC version.')
    print(selected.sort_values('itemid').to_string(index=False))
    cols = ['labevent_id','subject_id','hadm_id','itemid','charttime','storetime','valuenum','valueuom']
    limits = a[['subject_id','hadm_id','admittime','dischtime','infection_onset']]
    best = None
    stats = {'matching_rows':0,'discarded_rows':0,'kept_rows_before_daily_aggregation':0}
    for k, chunk in enumerate(read(root, 'hosp', 'labevents', usecols=cols, chunksize=chunksize), 1):
        x = chunk.loc[chunk['hadm_id'].isin(a['hadm_id']) & chunk['itemid'].isin(LABS)].copy()
        x = x.merge(limits, on=['subject_id','hadm_id'], how='inner', validate='many_to_one')
        count = len(x)
        stats['matching_rows'] += count
        if count:
            for f in ['charttime','storetime']:
                x[f] = pd.to_datetime(x[f], errors='coerce')
            x['valuenum'] = pd.to_numeric(x['valuenum'], errors='coerce')
            # Missing availability is excluded rather than guessed from charttime.
            x = x.dropna(subset=['charttime','storetime','valuenum'])
            x['available'] = x[['charttime','storetime']].max(axis=1)
            # SQL requires information strictly BEFORE midnight, not at midnight.
            x['cutoff'] = x['available'].dt.floor('D') + DAY
            # Include events exactly at admission midnight in the first daily interval.
            first = x['admittime'].dt.normalize() + DAY
            x['cutoff'] = x['cutoff'].where(x['cutoff'] >= first, first)
            x = x.loc[(x['charttime'] >= x['admittime']) & (x['cutoff'] < x['dischtime']) &
                      (x['infection_onset'].isna() | (x['cutoff'] < x['infection_onset'])) &
                      np.isfinite(x['valuenum']) & (x['valuenum'] >= 0)].copy()
            x['unit'] = x['valueuom'].astype('string').str.lower().str.strip().str.replace('µ','u').str.replace('μ','u')
            accepted = {i:u for i,(_,_,u) in LABS.items()}
            good = pd.Series(False, index=x.index)
            for item, units in accepted.items():
                good |= x['itemid'].eq(item) & x['unit'].isin(units)
            x = x[good].copy()
            x.loc[x['itemid'].eq(50889) & x['unit'].eq('mg/dl'), 'valuenum'] *= 10
            x = x[~(x['itemid'].eq(51256) & (x['valuenum'] > 100))].copy()
            x['feature'] = x['itemid'].map({i:v[0] for i,v in LABS.items()})
            stats['discarded_rows'] += count - len(x)
            stats['kept_rows_before_daily_aggregation'] += len(x)
            if not x.empty:
                reduced = latest(x[KEY+['charttime','available','labevent_id','valuenum']])
                best = reduced if best is None else latest(pd.concat([best,reduced], ignore_index=True))
        if k == 1 or k % 10 == 0:
            print(f'Processed {k:,} chunks; {stats["matching_rows"]:,} matching lab rows.', flush=True)
    if best is None:
        print('WARNING: No usable labs in sample; all lab features will be missing.', flush=True)
        best = pd.DataFrame(columns=KEY+['charttime','available','labevent_id','valuenum'])
        best['cutoff'] = pd.to_datetime(best['cutoff'])
    print('Lab extraction complete:', stats)
    return best, stats


def make_days(a, labels_dir):
    """Keep all original SQL prediction cutoffs, including partial discharge days."""
    d = pd.read_csv(labels_dir/'hoi_days_mimic4.csv', parse_dates=['cutoff_time'])
    d = d[d['hadm_id'].isin(a['hadm_id'])].copy()
    d = d.rename(columns={'cutoff_time':'cutoff','day_index':'hospital_day','y':'hoi_next_24h'})
    d['cutoff'] = pd.to_datetime(d['cutoff'], errors='raise')
    if d.empty or d[['hadm_id','cutoff']].duplicated().any() or not d['hoi_next_24h'].isin([0,1]).all():
        raise ValueError('Missing, duplicated or invalid SQL daily labels.')
    joined = d.merge(a[['subject_id','hadm_id','admittime','dischtime','at_risk_end','infection_onset','age','gender']],
                     on=['subject_id','hadm_id'], validate='many_to_one')
    if len(joined) != len(d) or set(joined['hadm_id']) != set(a['hadm_id']):
        raise ValueError('SQL daily and admission label files do not match.')
    first = joined['admittime'].dt.normalize() + DAY
    actual_index = (joined['cutoff'] - joined['admittime'].dt.normalize()).dt.days
    valid = (joined['cutoff'].eq(joined['cutoff'].dt.normalize()) &
             (joined['cutoff'] >= first) & (joined['cutoff'] < joined['at_risk_end']) &
             joined['hospital_day'].eq(actual_index))
    # Audit the SQL labels, never regenerate or replace them.
    expected_y = (joined['infection_onset'].notna() &
                  (joined['infection_onset'] <= joined['cutoff'] + DAY)).astype(int)
    if not valid.all() or not joined['hoi_next_24h'].eq(expected_y).all():
        raise ValueError('SQL daily labels inconsistent with admission times or infection onset.')
    end = a['at_risk_end']
    expected_counts = ((end.dt.ceil('D') - a['admittime'].dt.normalize()).dt.days - 1)
    actual_counts = joined.groupby('hadm_id').size().reindex(a['hadm_id']).to_numpy()
    if not np.array_equal(expected_counts.to_numpy(), actual_counts):
        raise ValueError('SQL daily labels have missing or extra midnight cutoffs.')
    days = joined[['subject_id','hadm_id','cutoff','hospital_day','age','gender']].copy()
    labels = joined[['hadm_id','cutoff','hoi_next_24h']].copy()
    # Flag short negative follow-up for optional sensitivity analyses. Do not use as a predictor.
    labels['full_24h_followup'] = ((joined['cutoff'] + DAY <= joined['dischtime']) |
                                   joined['hoi_next_24h'].eq(1)).astype(int)
    return days, labels


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=Path('data'), help='MIMIC-IV directory containing hosp/')
    ap.add_argument('--labels-dir', type=Path, default=Path('infection_cohort_sql'), help='Folder containing both SQL output tables')
    ap.add_argument('--out', type=Path, default=Path('cleaned_labeled_sql'))
    ap.add_argument('--max-admissions', type=int, default=300, help='Randomly sample admissions; 0 means all')
    ap.add_argument('--chunksize', type=int, default=500000)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    if args.max_admissions < 0 or args.chunksize < 1:
        ap.error('max-admissions must be >=0 and chunksize >=1')
    # A fresh output directory prevents old labels from mixing with unlabeled runs.
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        raise ValueError('Output directory is not empty; choose a fresh --out directory.')
    a = load_cohort(args.root, args.labels_dir, args.max_admissions, args.seed)
    print(f'Selected {len(a):,} admissions from {a.subject_id.nunique():,} patients.', flush=True)
    g = subgroups(a)
    days, labels = make_days(a, args.labels_dir)
    print(f'Validated {len(labels):,} SQL daily labels; {labels.hoi_next_24h.sum():,} positive. Scanning labs...', flush=True)
    labs, stats = extract_labs(args.root, a, args.chunksize)
    if days.empty:
        raise ValueError('No daily histories generated.')
    if labs.empty:
        daily = days.assign(**{f:np.nan for f in FEATURES})
    else:
        wide = labs.pivot(index=['hadm_id','cutoff'], columns='feature', values='valuenum').reindex(columns=FEATURES).reset_index()
        daily = days.merge(wide, on=['hadm_id','cutoff'], how='left', validate='one_to_one')
    daily = daily.sort_values(['hadm_id','cutoff'])
    daily.to_csv(args.out/'patient_daily.csv', index=False)
    g.to_csv(args.out/'subgroups.csv', index=False)
    a[['subject_id','hadm_id','admittime','dischtime','infection_onset']].to_csv(args.out/'cohort_audit.csv', index=False)
    labels.sort_values(['hadm_id','cutoff']).to_csv(args.out/'infection_labels.csv', index=False)
    if labels['hoi_next_24h'].nunique() < 2:
        print('WARNING: No usable positive/negative mix in daily labels. Increase sample or review eligibility.')
    # A simple audit to help decide which labs are worth retaining.
    pd.DataFrame({'feature':FEATURES,'itemid':list(LABS),'unit':[v[1] for v in LABS.values()],
                  'nonmissing_rows':[int(daily[f].notna().sum()) for f in FEATURES],
                  'missing_fraction':[float(daily[f].isna().mean()) for f in FEATURES]}).to_csv(args.out/'feature_summary.csv', index=False)
    stats.update({'admissions':len(a),'patients':int(a.subject_id.nunique()),'history_rows':len(daily),
                  'label_source':'partner SQL','prediction_rows':len(labels),
                  'negative_short_followup_rows':int((labels.full_24h_followup == 0).sum()),
                  'positive_prediction_rows':int(labels['hoi_next_24h'].sum()) if len(labels) else 0})
    (args.out/'extraction_summary.json').write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    print(f'Finished. Output: {args.out.resolve()}')

if __name__ == '__main__':
    main()