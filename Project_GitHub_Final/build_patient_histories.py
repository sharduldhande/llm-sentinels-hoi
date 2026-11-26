"""Build chronological, label-free MIMIC-IV histories from extract_mimic.py output.
Run only in an approved MIMIC research environment. Requires pandas.
Each admission has one JSONL record with demographics and incremental daily text.
Never give an entire admission record to a model for an earlier prediction cutoff.
"""
import argparse
import json
from pathlib import Path
import pandas as pd
import math

# Match the updated extract_mimic.py feature names and normalized units.
LABS = {
    'wbc': ('White blood cell count', 'K/uL'),
    'neutrophils_pct': ('Neutrophils', '%'),
    'crp': ('C-reactive protein', 'mg/L'),
    'lactate': ('Lactate', 'mmol/L'),
    'creatinine': ('Creatinine', 'mg/dL'),
    'glucose': ('Glucose', 'mg/dL'),
    'platelets': ('Platelet count', 'K/uL'),
    'hemoglobin': ('Hemoglobin', 'g/dL'),
    'sodium': ('Sodium', 'mEq/L'),
    'bicarbonate': ('Bicarbonate', 'mEq/L'),
}
KEY = ['hadm_id', 'cutoff']
DAY = pd.Timedelta(days=1)


def require(df, cols, name):
    missing = set(cols) - set(df.columns)
    if missing:
        raise ValueError(f'{name}: missing columns {sorted(missing)}')
    if df.empty:
        raise ValueError(f'{name}: empty file')


def read_inputs(input_dir):
    daily = pd.read_csv(input_dir / 'patient_daily.csv')
    targets = pd.read_csv(input_dir / 'infection_labels.csv')
    require(daily, ['subject_id', 'hadm_id', 'cutoff', 'hospital_day', 'age', 'gender', *LABS], 'patient_daily.csv')
    require(targets, [*KEY, 'hoi_next_24h', 'full_24h_followup'], 'infection_labels.csv')
    # Explicit allowlists: no diagnoses, outcome, discharge, or subgroup columns in prompts.
    daily = daily[['subject_id', 'hadm_id', 'cutoff', 'hospital_day', 'age', 'gender', *LABS]].copy()
    targets = targets[[*KEY, 'hoi_next_24h', 'full_24h_followup']].copy()
    for frame in (daily, targets):
        frame['cutoff'] = pd.to_datetime(frame['cutoff'], errors='raise')
        if frame[KEY].isna().any().any() or frame.duplicated(KEY).any():
            raise ValueError('Missing or duplicate admission/cutoff keys.')
        if not frame['cutoff'].eq(frame['cutoff'].dt.normalize()).all():
            raise ValueError('Expected midnight prediction cutoffs.')
    for col in ['subject_id', 'hadm_id', 'hospital_day']:
        v = pd.to_numeric(daily[col], errors='raise')
        if v.isna().any() or not (v > 0).all() or not (v % 1 == 0).all():
            raise ValueError(f'Invalid {col}.')
        daily[col] = v.astype('int64')
    for col in ['hoi_next_24h', 'full_24h_followup']:
        if not targets[col].isin([0, 1]).all():
            raise ValueError(f'{col} must be binary.')
    if ((targets.hoi_next_24h == 1) & (targets.full_24h_followup != 1)).any():
        raise ValueError('Positive target has an invalid follow-up flag.')
    matched = daily[['subject_id', 'hadm_id', 'cutoff', 'hospital_day']].merge(
        targets, on=KEY, how='outer', validate='one_to_one', indicator=True)
    if not matched['_merge'].eq('both').all():
        raise ValueError('Daily rows and target keys do not match exactly.')
    targets = matched.drop(columns='_merge').sort_values(KEY)
    # The SQL pipeline stops at first onset. Verify no later prediction rows follow a positive.
    for _, g in targets.groupby('hadm_id', sort=False):
        if g.hoi_next_24h.sum() > 1 or g.hoi_next_24h.iloc[:-1].any():
            raise ValueError('Unexpected label sequence: positive must be the last cutoff.')
    daily['age'] = pd.to_numeric(daily['age'], errors='raise')
    for col in LABS:
        daily[col] = pd.to_numeric(daily[col], errors='raise')
        if daily[col].dropna().map(lambda x: not math.isfinite(x) or x < 0).any():
            raise ValueError(f'Invalid laboratory value in {col}.')
    return daily.sort_values(KEY), targets


def number(x):
    return str(int(x)) if float(x).is_integer() else str(float(x))


def build_history(g):
    """One admission, one header, one update per completed observation interval."""
    if g.subject_id.nunique() != 1 or g.age.nunique(dropna=False) != 1 or g.gender.nunique(dropna=False) != 1:
        raise ValueError('Patient demographics must be constant within an admission.')
    if g.hospital_day.iloc[0] != 1 or not g.hospital_day.diff().iloc[1:].eq(1).all() or not g.cutoff.diff().iloc[1:].eq(DAY).all():
        raise ValueError('Expected consecutive daily cutoffs starting at hospital day 1.')
    first = g.iloc[0]
    age = 'Unknown' if pd.isna(first.age) else number(first.age)
    gender = {'M': 'Male', 'F': 'Female'}.get(str(first.gender).upper(), 'Unknown')
    header = f'Age: {age} years; recorded gender: {gender}' if age != 'Unknown' else f'Age: Unknown; recorded gender: {gender}'
    days = []
    for row in g.itertuples(index=False):
        measurements = []
        for col, (name, unit) in LABS.items():
            value = getattr(row, col)
            if pd.notna(value):
                measurements.append(f'{name}: {number(value)} {unit}')
        body = '\n'.join(measurements) if measurements else 'No selected laboratory results available for this interval.'
        day = int(row.hospital_day)
        days.append({'hospital_day': day, 'cutoff': row.cutoff.isoformat(sep=' '),
                     'text': f'Hospital day {day} (observations available before this cutoff):\n{body}',
                     'n_observed_labs': len(measurements)})
    return {'subject_id': int(first.subject_id), 'hadm_id': int(first.hadm_id),
            'patient_info': header, 'days': days}


def iter_histories(path):
    """Read one admission at a time; reset model memory for every admission."""
    with Path(path).open(encoding='utf-8') as f:
        for line in f:
            yield json.loads(line)


def iter_prediction_contexts(history, window=None):
    """Yield metadata and only the history visible at each cutoff (Full/Sliding).
    window=None uses full history; positive integer uses that many daily blocks.
    The metadata is for joining predictions, NOT part of the LLM input.
    For agent memories, iterate history['days'] chronologically instead, updating
    memory with only the current block before predicting and then moving on.
    """
    if window is not None and (not isinstance(window, int) or window < 1):
        raise ValueError('window must be a positive integer or None')
    prefix = []
    for day in history['days']:
        prefix.append(day['text'])
        selected = prefix if window is None else prefix[-window:]
        yield {'hadm_id': history['hadm_id'], 'subject_id': history['subject_id'],
               'cutoff': day['cutoff'], 'hospital_day': day['hospital_day'],
               'context': history['patient_info'] + '\n\n' + '\n\n'.join(selected)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input-dir', type=Path, default=Path('cleaned_labeled_sql'))
    ap.add_argument('--out', type=Path, default=Path('patient_histories'))
    args = ap.parse_args()
    daily, targets = read_inputs(args.input_dir)
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError('Output folder is not empty. Choose a new --out folder.')
    # Validate every admission and build texts before writing files.
    histories = [build_history(g) for _, g in daily.groupby('hadm_id', sort=False)]
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / 'patient_histories.jsonl').open('w', encoding='utf-8') as f:
        for history in histories:
            f.write(json.dumps(history, allow_nan=False, ensure_ascii=False) + '\n')
    targets.to_csv(args.out / 'prediction_targets.csv', index=False)
    summary = {
        'admissions': len(histories), 'patients': int(daily.subject_id.nunique()),
        'daily_records': len(daily), 'positive_targets': int(targets.hoi_next_24h.sum()),
        'full_followup_targets': int(targets.full_24h_followup.sum()),
        'short_followup_targets': int((targets.full_24h_followup == 0).sum()),
        'days_without_selected_labs': int(daily[list(LABS)].isna().all(axis=1).sum()),
    }
    (args.out / 'history_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))
    print(f'Finished. Output: {args.out.resolve()}')


if __name__ == '__main__':
    main()