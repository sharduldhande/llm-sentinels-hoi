#!/usr/bin/env python3
"""Build a separate, review-first GitHub snapshot of the HOI project.

Python 3.9+; standard library only. Run in the approved local research environment.
Does not run Git, access the network, change the source, or upload anything.
"""
import argparse
import csv
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path, PurePosixPath

FOLDERS = {
    'cleaned_labeled_sql': 'Cleaned patient-day features, laboratory measurements, infection labels and subgroup data.',
    'data': 'Original MIMIC-IV data (hosp/ and icu/). Obtain your own authorized copy from PhysioNet.',
    'evaluation_all_memory_3b': 'Combined evaluation of 3B LLM memory configurations.',
    'evaluation_baseline_3b': 'Evaluation of 3B full-history and sliding-window baselines.',
    'evaluation_logistic_regression': 'Logistic regression cross-validation and optional matched LLM comparison.',
    'evaluation_memory_3b': 'Evaluation of agent memory experiments using the 3B LLM.',
    'evaluation_memory_letta_3b': 'Letta-specific 3B model evaluation.',
    'infection_cohort_sql': 'SQL-derived admission cohort and daily hospital-onset infection labels.',
    'memory_contexts': 'Generated full-history and sliding-window prediction contexts.',
    'memory_letta_v6': 'Letta memory contexts from the v6 experiment.',
    'memory_mem0': 'Mem0 memory contexts.',
    'memory_optmem_v8': 'OptMem memory contexts from the v8 experiment.',
    'optmem': 'Third-party OptMem implementation; review license and attribution before redistribution.',
    'optmem_benchmark_4workers': 'OptMem prediction benchmark with four workers; consult run configuration.',
    'patient_histories': 'Chronological patient histories and separate prediction targets.',
    'predictions_baseline': 'Earlier baseline predictions; consult the run configuration for exact settings.',
    'predictions_baseline_3b': 'Full-history and sliding-window predictions using the 3B model.',
    'predictions_letta_3b': 'Letta predictions using the 3B model.',
    'predictions_mem0_3b': 'Mem0 predictions using the 3B model.',
    'predictions_optmem_3b': 'OptMem predictions using the 3B model.',
    'stability_memory_baseline': 'Baseline stability experiment artifacts.',
    'stability_memory_letta_reformatted': 'Letta stability experiment with reformatted observations.',
    'stability_memory_mem0_reformatted': 'Mem0 stability experiment with reformatted observations.',
    'stability_memory_mem0_repeated': 'Mem0 experiment with repeated inputs; consult settings for the repeat design.',
}
ROOT_FILES = ('README.md', 'build_patient_histories.py', 'commands.txt', 'evaluate_models.py',
              'extract_mimic.py', 'hoi_labels_table_mimic3.sql', 'hoi_labels_table_mimic4.sql',
              'logistic_regression_baseline.py', 'memory_models.py', 'run_infection_sql.py',
              'run_predictions.py', 'requirements.txt')
EVAL = {'model_comparison.csv', 'available_case_metrics.csv', 'efficiency_comparison.csv',
        'stability_comparison.csv', 'subgroup_metrics.csv', 'prediction_coverage.csv',
        'failure_breakdown.csv', 'score_distribution.csv', 'logistic_metrics.csv',
        'fold_metrics.csv', 'llm_comparison.csv', 'evaluation_config.json', 'evaluation_summary.json',
        'logistic_config.json'}
PRED = {'prediction_summary.csv', 'prediction_config.json'}
MEM = {'memory_summary.csv', 'memory_summary.json', 'memory_config.json', 'context_summary.csv', 'context_summary.json'}
SPECIAL = {'cleaned_labeled_sql': {'feature_summary.csv', 'extraction_summary.json'},
           'infection_cohort_sql': {'label_summary.json'}, 'patient_histories': {'history_summary.json'}}
# Only names in these allowlists can be selected, regardless of extension.
# A matching name is NOT a determination that its contents are safe.
CODE_EXT = {'.py', '.md', '.rst', '.txt', '.toml', '.cfg', '.ini', '.yaml', '.yml', '.sh', '.ps1'}
CODE_NAMES = {'license', 'license.md', 'license.txt', 'copying', 'notice', 'makefile', 'dockerfile', 'pyproject.toml'}
SKIP_DIRS = {'.git', '.venv', 'venv', '__pycache__', 'node_modules', 'data', 'cache', 'caches', 'logs', 'checkpoints', 'outputs', 'results', 'tests_data', 'datasets', 'memory_store'}
SENSITIVE_KEYS = {'subject_id', 'hadm_id', 'stay_id', 'patient_id', 'admission_id', 'labevent_id', 'charttime', 'storetime', 'cutoff', 'cutoff_time', 'admittime', 'dischtime', 'onset_time', 'infection_onset', 'patient_info', 'context', 'prompt', 'response', 'raw_response', 'api_key', 'password', 'access_token', 'refresh_token', 'private_key', 'secret', 'authorization'}
SECRET_RE = re.compile(r'-----BEGIN [A-Z ]*PRIVATE KEY-----|\b(?:ghp_|github_pat_|sk-[A-Za-z0-9_-]{12})[A-Za-z0-9_-]{8,}|(?im:^[ \t]*(?:export\s+)?(?:[A-Z0-9_]*(?:API_KEY|PASSWORD|SECRET_KEY|ACCESS_TOKEN|PRIVATE_KEY))[ \t]*[:=][ \t]*[\'\"]?[^\s\'\"#]{8,})')
MAX_BYTES = 10 * 1024 * 1024


def norm_key(key):
    return re.sub(r'[^a-z0-9]+', '_', str(key).strip().lower()).strip('_')


def relative_ok(value):
    p = PurePosixPath(value)
    if (p.is_absolute() or not p.parts or any(x in ('..', '.') or x.startswith('.') for x in p.parts)
            or '\\' in value or ':' in value or any(c in value for c in '\n\r\t*?[]!#')
            or p.as_posix() != value):
        raise ValueError('Use exact, ordinary project-relative paths with forward slashes.')
    return p


def is_link(path):
    # Junctions are relevant on Windows as well as ordinary symbolic links.
    return path.is_symlink() or (hasattr(path, 'is_junction') and path.is_junction())


def ordinary_file(root, rel):
    p = root
    for part in relative_ok(rel).parts:
        p = p / part
        if is_link(p):
            return None
    if not p.is_file() or not p.resolve().is_relative_to(root):
        return None
    return p


def category(rel):
    p = relative_ok(rel)
    if len(p.parts) < 2 or p.parts[0] not in FOLDERS:
        return None
    folder, name = p.parts[0], p.name.lower()
    if folder == 'optmem':
        if any(x.lower() in SKIP_DIRS for x in p.parts[1:-1]):
            return None
        if (p.suffix.lower() in CODE_EXT or name in CODE_NAMES) and not any(x in name for x in ('secret', 'credential', 'password', 'token', 'log', 'patient', 'sample_data', 'checkpoint')):
            return 'third-party source/license'
        return None
    if folder == 'data':
        return None
    allowed = SPECIAL.get(folder, set())
    if folder.startswith('evaluation_'):
        allowed = EVAL
    elif folder.startswith('predictions_'):
        allowed = PRED
    elif folder.startswith('memory_'):
        allowed = MEM
    elif folder.startswith('stability_') or folder == 'optmem_benchmark_4workers':
        allowed = EVAL | PRED | MEM
    return 'candidate aggregate/config' if name in allowed else None


def json_keys(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield norm_key(k)
            yield from json_keys(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from json_keys(v)


def screen(p, kind):
    """Conservative preliminary checks only. Does not certify safe disclosure."""
    try:
        if p.stat().st_size > MAX_BYTES:
            return 'BLOCKED: exceeds size limit'
        raw = p.read_text(encoding='utf-8-sig')
        if '\x00' in raw or SECRET_RE.search(raw):
            return 'BLOCKED: possible secret or binary content'
        if kind == 'candidate aggregate/config':
            if p.suffix.lower() == '.csv':
                import io
                reader = csv.reader(io.StringIO(raw))
                header = next(reader, [])
                if not header or len(set(header)) != len(header):
                    return 'BLOCKED: invalid CSV header'
                if SENSITIVE_KEYS.intersection(map(norm_key, header)):
                    return 'BLOCKED: possible patient-level or secret columns'
                if any(len(row) != len(header) for row in reader):
                    return 'BLOCKED: inconsistent CSV rows'
            elif p.suffix.lower() == '.json':
                obj = json.loads(raw)
                if SENSITIVE_KEYS.intersection(json_keys(obj)):
                    return 'BLOCKED: possible patient-level or secret JSON keys'
        return 'REVIEW REQUIRED'
    except (OSError, UnicodeError, ValueError, csv.Error, RecursionError):
        return 'BLOCKED: cannot validate text format'


def inventory(root):
    records = {}
    for name in FOLDERS:
        top = root / name
        if name == 'data' or not top.is_dir() or is_link(top):
            continue
        for current, dirs, files in os.walk(top, followlinks=False):
            base = Path(current)
            dirs[:] = sorted(d for d in dirs if not d.startswith('.') and d.lower() not in SKIP_DIRS and not is_link(base / d))
            for f in sorted(files):
                rel = (base / f).relative_to(root).as_posix()
                try:
                    kind = category(rel)
                    p = ordinary_file(root, rel) if kind else None
                except ValueError:
                    continue
                if p is not None:
                    records[rel] = (kind, screen(p, kind))
    return records


def approvals(file):
    if file is None:
        return set()
    return {relative_ok(line.strip()).as_posix() for line in file.read_text(encoding='utf-8-sig').splitlines()
            if line.strip() and not line.lstrip().startswith('#')}


def gitignore(paths):
    lines = ['# Default deny: only explicitly staged source, documentation and approved artifacts.', '/*', '!/.gitignore']
    allowed_dirs = set(FOLDERS)
    for rel in paths:
        p = PurePosixPath(rel)
        allowed_dirs.update(parent.as_posix() for parent in p.parents if parent.as_posix() != '.')
    for folder in sorted(allowed_dirs, key=lambda s: (s.count('/'), s)):
        lines += [f'!/{folder}/', f'/{folder}/*']
    lines.extend(f'!/{p}' for p in sorted(paths))
    return '\n'.join(lines) + '\n'


def folder_readme(name, exists, approved):
    state = 'Directory present in the source workspace.' if exists else 'Directory not found in the source workspace when this snapshot was prepared.'
    lines = [f'# `{name}/`', '', FOLDERS[name], '', state, '',
             'This is a collaboration snapshot. Patient-level records, raw MIMIC data, memory contexts, checkpoints and unreviewed results are deliberately omitted.', '']
    if name == 'data':
        lines += ['Dataset: https://physionet.org/content/mimiciv/3.1/ — use an independently authorized local copy.', '']
    if name == 'patient_histories':
        lines += ['Illustrative format (entirely invented, not a MIMIC record):', '', '```json',
                  '{"subject_id": 1, "hadm_id": 1, "patient_info": "Age: 55 years; recorded gender: Unknown", "days": [{"hospital_day": 1, "cutoff": "2000-01-02 00:00:00", "text": "Hospital day 1: White blood cell count: 8 K/uL", "n_observed_labs": 1}]}', '```', '',
                  'This example is documentation only, not an input or actual experiment result.', '']
    if name == 'optmem':
        lines += ['Only explicitly reviewed source/license files may be included. A license permitting redistribution and any required notices must be verified independently.', '']
    if approved:
        lines += ['## Included reviewed files', ''] + [f'- `{p}`' + (' (copied as `optmem/README_UPSTREAM.md`)' if p == 'optmem/README.md' else '') for p in sorted(approved)] + ['']
    else:
        lines += ['No result files were approved for this folder in this snapshot.', '']
    lines += ['See the root README and `commands.txt` for workflow and reproduction instructions. Generate restricted outputs in an approved environment, not in this repository.', '']
    return '\n'.join(lines)


def prepare(source, out, review, reviewed_list):
    if not source.is_dir():
        raise ValueError('Source must be your existing project directory.')
    for dest in (out, review):
        if dest == source or dest.is_relative_to(source) or source.is_relative_to(dest):
            raise ValueError('Output and review directories must be outside and separate from the source tree.')
        if dest.exists() or is_link(dest):
            raise ValueError(f'Destination already exists: {dest}. Choose a fresh directory; nothing was overwritten.')
    if out == review or out.is_relative_to(review) or review.is_relative_to(out):
        raise ValueError('The review directory must be outside the GitHub snapshot.')
    candidates = inventory(source)
    approved = approvals(reviewed_list)
    for rel in sorted(approved):
        if rel not in candidates or candidates[rel][1] != 'REVIEW REQUIRED':
            raise ValueError(f'Approval rejected (not allowlisted, missing or blocked): {rel}')
    out.parent.mkdir(parents=True, exist_ok=True)
    review.parent.mkdir(parents=True, exist_ok=True)
    notes = []
    included = set()
    with tempfile.TemporaryDirectory(prefix='github_snapshot_', dir=out.parent) as tmp:
        stage = Path(tmp) / 'snapshot'
        stage.mkdir()
        for name in FOLDERS:
            (stage / name).mkdir()
            selected = [p for p in approved if p.startswith(name + '/')]
            (stage / name / 'README.md').write_text(folder_readme(name, (source / name).is_dir() and not is_link(source / name), selected), encoding='utf-8')
            included.add(name + '/README.md')
        for name in ROOT_FILES:
            p = ordinary_file(source, name)
            if p is None:
                notes.append(f'Missing/skipped root file: {name}')
                continue
            status = screen(p, 'root source')
            if status != 'REVIEW REQUIRED':
                notes.append(f'Root file not copied: {name} ({status})')
                continue
            shutil.copyfile(p, stage / name)
            included.add(name)
        if 'README.md' not in included:
            (stage / 'README.md').write_text('# Hospital-onset infection surveillance\n\nSee the folder READMEs and SHARING_NOTES.md for the collaboration snapshot.\n', encoding='utf-8')
            included.add('README.md')
        for rel in sorted(approved):
            p = ordinary_file(source, rel)
            if p is None or screen(p, candidates[rel][0]) != 'REVIEW REQUIRED':
                raise ValueError(f'Approved file no longer passes screening or became unavailable: {rel}')
            dest_rel = 'optmem/README_UPSTREAM.md' if rel == 'optmem/README.md' else rel
            if dest_rel in included or (stage / dest_rel).exists():
                raise ValueError(f'Conflicting output path: {dest_rel}')
            dest = stage / dest_rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, dest)
            included.add(dest_rel)
        shutil.copyfile(Path(__file__).resolve(), stage / 'prepare_github.py')
        included.add('prepare_github.py')
        (stage / 'SHARING_NOTES.md').write_text(
            '# Collaboration snapshot\n\n'
            'This is a research progress snapshot, not the full local dataset or a clinical tool. '
            'All 24 original folder names are retained, but restricted artifacts are intentionally omitted.\n\n'
            'Source and configuration files must still be reviewed for embedded records, credentials, local paths and third-party licensing. '
            'Approved aggregate outputs must be checked for disclosure risks, including small groups. '
            'File names and automated checks do not establish permission to distribute data.\n\n'
            f'Explicitly selected result/source artifacts: {len(approved)}.\n\n'
            'Run the analysis in an authorized research environment using independently obtained MIMIC-IV data. '
            'Do not place real patient-level records in this repository, even if private.\n', encoding='utf-8')
        included.add('SHARING_NOTES.md')
        (stage / '.gitignore').write_text(gitignore(included), encoding='utf-8')
        stage.rename(out)
    review.mkdir()
    with (review / 'review_candidates.tsv').open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f, delimiter='\t')
        w.writerow(['relative_path', 'category', 'screening_status', 'included'])
        for rel, (kind, status) in sorted(candidates.items()):
            w.writerow([rel, kind, status, 'yes' if rel in approved else 'no'])
    (review / 'approved_files.txt').write_text(
        '# Inspect the original files locally. Add one approved relative path per line.\n'
        '# Use only permitted aggregate results or licensed third-party source.\n'
        '# Example (only if reviewed): evaluation_all_memory_3b/model_comparison.csv\n'
        + ''.join(p + '\n' for p in sorted(approved)), encoding='utf-8')
    (review / 'root_file_review.txt').write_text(
        'Review every copied source/documentation file before committing.\n'
        'Check commands.txt and configuration files for credentials and local paths.\n'
        + '\n'.join(notes) + '\n', encoding='utf-8')
    print(f'Created: {out}')
    print(f'Review report (keep local): {review}')
    print(f'Folders: {len(FOLDERS)} | Candidate artifacts: {len(candidates)} | Explicitly selected: {len(approved)}')
    if notes:
        print('See root_file_review.txt for missing/skipped source files.')
    print('Nothing uploaded. Review the snapshot and inspect staged Git changes before committing.')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', type=Path, default=Path.cwd(), help='Existing local project root')
    ap.add_argument('--out', type=Path, help='Fresh snapshot directory (default: sibling Project_GitHub)')
    ap.add_argument('--review-dir', type=Path, help='Fresh local-only review directory (default: <out>_review)')
    ap.add_argument('--reviewed-list', type=Path, help='Text file of manually approved candidate relative paths')
    a = ap.parse_args()
    source = a.source.resolve()
    out = (a.out or source.parent / 'Project_GitHub').resolve()
    review = (a.review_dir or out.with_name(out.name + '_review')).resolve()
    try:
        prepare(source, out, review, a.reviewed_list)
    except (ValueError, OSError) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())