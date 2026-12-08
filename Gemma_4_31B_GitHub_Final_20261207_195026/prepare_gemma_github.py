#!/usr/bin/env python3
"""Build a separate, review-first GitHub snapshot of the Gemma/Llama HOI project.

Python 3.12+; standard library only. Run in the approved local research environment.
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
    'cleaned_labeled_sql': 'Extracted patient-day features; only aggregate extraction summaries are eligible for review.',
    'data': 'Raw MIMIC-IV tables; placeholder only. Obtain authorized data separately.',
    'evaluation_all_memory_3b': 'Evaluation outputs for all memory 3b. Only aggregate metrics/configurations and reviewed plots.',
    'evaluation_all_memory_gemma31b': 'Evaluation outputs for all memory gemma31b. Only aggregate metrics/configurations and reviewed plots.',
    'evaluation_baselines_nested': 'Evaluation outputs for baselines nested. Only aggregate metrics/configurations and reviewed plots.',
    'evaluation_baseline_3b': 'Evaluation outputs for baseline 3b. Only aggregate metrics/configurations and reviewed plots.',
    'evaluation_bootstrap_3b': 'Evaluation outputs for bootstrap 3b. Only aggregate metrics/configurations and reviewed plots.',
    'evaluation_bootstrap_gemma31b': 'Evaluation outputs for bootstrap gemma31b. Only aggregate metrics/configurations and reviewed plots.',
    'evaluation_clinical_score': 'Evaluation outputs for clinical score. Only aggregate metrics/configurations and reviewed plots.',
    'evaluation_clinical_score_gemma31b': 'Evaluation outputs for clinical score gemma31b. Only aggregate metrics/configurations and reviewed plots.',
    'evaluation_combined_20261205_025701': 'Evaluation outputs for combined 20261205 025701. Only aggregate metrics/configurations and reviewed plots.',
    'evaluation_combined_baselines': 'Evaluation outputs for combined baselines. Only aggregate metrics/configurations and reviewed plots.',
    'evaluation_combined_baselines_20261205_002403': 'Evaluation outputs for combined baselines 20261205 002403. Only aggregate metrics/configurations and reviewed plots.',
    'evaluation_combined_baselines_20261205_002550': 'Evaluation outputs for combined baselines 20261205 002550. Only aggregate metrics/configurations and reviewed plots.',
    'evaluation_cross_llm_local_20261206_174734': 'Matched Llama/Gemma memory comparison; performance, stability, efficiency and temporal metrics.',
    'evaluation_cross_llm_memory_20261205_033318': 'Matched Llama/Gemma memory comparison; performance, stability, efficiency and temporal metrics.',
    'evaluation_extended_audit': 'Evaluation outputs for extended audit. Only aggregate metrics/configurations and reviewed plots.',
    'evaluation_gru': 'Evaluation outputs for gru. Only aggregate metrics/configurations and reviewed plots.',
    'evaluation_gru_nested': 'Evaluation outputs for gru nested. Only aggregate metrics/configurations and reviewed plots.',
    'evaluation_logistic_regression': 'Evaluation outputs for logistic regression. Only aggregate metrics/configurations and reviewed plots.',
    'evaluation_memory_3b': 'Evaluation outputs for memory 3b. Only aggregate metrics/configurations and reviewed plots.',
    'evaluation_memory_letta_3b': 'Evaluation outputs for memory letta 3b. Only aggregate metrics/configurations and reviewed plots.',
    'evaluation_predictive_baselines': 'Evaluation outputs for predictive baselines. Only aggregate metrics/configurations and reviewed plots.',
    'evaluation_stability_3b': 'Evaluation outputs for stability 3b. Only aggregate metrics/configurations and reviewed plots.',
    'evaluation_stability_gemma31b': 'Evaluation outputs for stability gemma31b. Only aggregate metrics/configurations and reviewed plots.',
    'evaluation_tabicl': 'Evaluation outputs for tabicl. Only aggregate metrics/configurations and reviewed plots.',
    'evaluation_tabpfn': 'Evaluation outputs for tabpfn. Only aggregate metrics/configurations and reviewed plots.',
    'evaluation_temporal_stability_3b': 'Evaluation outputs for temporal stability 3b. Only aggregate metrics/configurations and reviewed plots.',
    'evaluation_temporal_stability_gemma31b': 'Evaluation outputs for temporal stability gemma31b. Only aggregate metrics/configurations and reviewed plots.',
    'evaluation_traditional_ml': 'Evaluation outputs for traditional ml. Only aggregate metrics/configurations and reviewed plots.',
    'evaluation_unified_17_20261205_031516': 'Unified 17-model predictive comparison; matched cohorts and bootstrap intervals.',
    'evaluation_unified_local_20261206_174707': 'Unified 17-model predictive comparison; matched cohorts and bootstrap intervals.',
    'figures': 'Aggregate research figures and figure metadata.',
    'figures_gemma31b': 'Aggregate research figures and figure metadata.',
    'infection_cohort_sql': 'SQL-derived cohort and outcome labels; only aggregate label summaries are eligible.',
    'memory_contexts': 'Memory, context or benchmark artifacts for memory contexts. Only aggregate summaries and reviewed configurations.',
    'memory_contexts_stability': 'Memory, context or benchmark artifacts for memory contexts stability. Only aggregate summaries and reviewed configurations.',
    'memory_letta_v6': 'Memory, context or benchmark artifacts for memory letta v6. Only aggregate summaries and reviewed configurations.',
    'memory_mem0': 'Memory, context or benchmark artifacts for memory mem0. Only aggregate summaries and reviewed configurations.',
    'memory_optmem_v8': 'Memory, context or benchmark artifacts for memory optmem v8. Only aggregate summaries and reviewed configurations.',
    'optmem': 'Third-party OptMem; source and license require explicit redistribution review.',
    'optmem_benchmark_4workers': 'Memory, context or benchmark artifacts for optmem benchmark 4workers. Only aggregate summaries and reviewed configurations.',
    'patient_histories': 'Chronological patient histories; only aggregate history summaries are eligible.',
    'predictions_baseline_3b': 'Prediction outputs for predictions baseline 3b. Only aggregate summaries and reviewed configurations.',
    'predictions_baseline_gemma31b': 'Prediction outputs for predictions baseline gemma31b. Only aggregate summaries and reviewed configurations.',
    'predictions_baseline_identical_gemma31b': 'Prediction outputs for predictions baseline identical gemma31b. Only aggregate summaries and reviewed configurations.',
    'predictions_baseline_variants_gemma31b': 'Prediction outputs for predictions baseline variants gemma31b. Only aggregate summaries and reviewed configurations.',
    'predictions_gemma4_e2b': 'Prediction outputs for predictions gemma4 e2b. Only aggregate summaries and reviewed configurations.',
    'predictions_gemma4_e4b': 'Prediction outputs for predictions gemma4 e4b. Only aggregate summaries and reviewed configurations.',
    'predictions_letta_3b': 'Prediction outputs for predictions letta 3b. Only aggregate summaries and reviewed configurations.',
    'predictions_letta_gemma31b': 'Prediction outputs for predictions letta gemma31b. Only aggregate summaries and reviewed configurations.',
    'predictions_letta_identical_gemma31b': 'Prediction outputs for predictions letta identical gemma31b. Only aggregate summaries and reviewed configurations.',
    'predictions_letta_reformatted_gemma31b': 'Prediction outputs for predictions letta reformatted gemma31b. Only aggregate summaries and reviewed configurations.',
    'predictions_letta_repeated_gemma31b': 'Prediction outputs for predictions letta repeated gemma31b. Only aggregate summaries and reviewed configurations.',
    'predictions_mem0_3b': 'Prediction outputs for predictions mem0 3b. Only aggregate summaries and reviewed configurations.',
    'predictions_mem0_gemma31b': 'Prediction outputs for predictions mem0 gemma31b. Only aggregate summaries and reviewed configurations.',
    'predictions_mem0_identical_gemma31b': 'Prediction outputs for predictions mem0 identical gemma31b. Only aggregate summaries and reviewed configurations.',
    'predictions_mem0_reformatted_gemma31b': 'Prediction outputs for predictions mem0 reformatted gemma31b. Only aggregate summaries and reviewed configurations.',
    'predictions_mem0_repeated_gemma31b': 'Prediction outputs for predictions mem0 repeated gemma31b. Only aggregate summaries and reviewed configurations.',
    'predictions_optmem_3b': 'Prediction outputs for predictions optmem 3b. Only aggregate summaries and reviewed configurations.',
    'predictions_optmem_gemma31b': 'Prediction outputs for predictions optmem gemma31b. Only aggregate summaries and reviewed configurations.',
    'predictions_optmem_identical_gemma31b': 'Prediction outputs for predictions optmem identical gemma31b. Only aggregate summaries and reviewed configurations.',
    'predictions_optmem_reformatted_gemma31b': 'Prediction outputs for predictions optmem reformatted gemma31b. Only aggregate summaries and reviewed configurations.',
    'predictions_optmem_repeated_gemma31b': 'Prediction outputs for predictions optmem repeated gemma31b. Only aggregate summaries and reviewed configurations.',
    'predictions_stability_identical_3b': 'Prediction outputs for predictions stability identical 3b. Only aggregate summaries and reviewed configurations.',
    'predictions_stability_variants_3b': 'Prediction outputs for predictions stability variants 3b. Only aggregate summaries and reviewed configurations.',
    'publication_figures_and_tables': 'Publication-ready figures, tables, captions and provenance; review before sharing.',
    'publication_results_local_20261206_175203': 'Publication-ready figures, tables, captions and provenance; review before sharing.',
    'stability_contexts': 'Memory, context or benchmark artifacts for stability contexts. Only aggregate summaries and reviewed configurations.',
    'stability_memory_baseline': 'Memory, context or benchmark artifacts for stability memory baseline. Only aggregate summaries and reviewed configurations.',
    'stability_memory_letta_reformatted': 'Memory, context or benchmark artifacts for stability memory letta reformatted. Only aggregate summaries and reviewed configurations.',
    'stability_memory_letta_repeated': 'Memory, context or benchmark artifacts for stability memory letta repeated. Only aggregate summaries and reviewed configurations.',
    'stability_memory_mem0_reformatted': 'Memory, context or benchmark artifacts for stability memory mem0 reformatted. Only aggregate summaries and reviewed configurations.',
    'stability_memory_mem0_repeated': 'Memory, context or benchmark artifacts for stability memory mem0 repeated. Only aggregate summaries and reviewed configurations.',
    'stability_memory_optmem_reformatted': 'Memory, context or benchmark artifacts for stability memory optmem reformatted. Only aggregate summaries and reviewed configurations.',
    'stability_memory_optmem_repeated': 'Memory, context or benchmark artifacts for stability memory optmem repeated. Only aggregate summaries and reviewed configurations.',
    'synthetic_contexts_gemma31b': 'Memory, context or benchmark artifacts for synthetic contexts gemma31b. Only aggregate summaries and reviewed configurations.',
    'synthetic_histories_gemma31b': 'Memory, context or benchmark artifacts for synthetic histories gemma31b. Only aggregate summaries and reviewed configurations.',
    'synthetic_predictions_gemma31b': 'Prediction outputs for synthetic predictions gemma31b. Only aggregate summaries and reviewed configurations.',
}
ROOT_FILES = (
    'audit_context_equivalence.py',
    'bootstrap_uncertainty.py',
    'build_patient_histories.py',
    'clinical_score_baseline.py',
    'compare_predictive_baselines.py',
    'evaluate_cross_llm_memory.py',
    'evaluate_models.py',
    'evaluate_predictive_baselines.py',
    'evaluate_unified_baselines.py',
    'extend_research_evaluation.py',
    'extract_mimic.py',
    'generate_figures.py',
    'generate_publication_figures.py',
    'gru_baseline.py',
    'hoi_labels_table_mimic4.sql',
    'local_vllm.py',
    'logistic_regression_baseline.py',
    'memory_models.py',
    'predictive_baselines.py',
    'README_GEMMA31B.md',
    'run_gemma_overnight_v2.sh',
    'run_infection_sql.py',
    'run_one_hour_tuning.sh',
    'run_predictions.py',
    'run_remaining_pipeline.sh',
    'tabular_foundation_baselines.py',
    'temporal_alert_stability.py',
    'test_local_vllm.py',
    'traditional_ml_baselines.py',
    'tune_gru_nested.py',
    'tune_predictive_baselines.py',
    'README.md',
    'requirements.txt',
)
EVAL = ['aggregate_metrics.csv', 'available_case_metrics.csv', 'baseline_config.json', 'baseline_metrics.csv', 'bootstrap_ci.csv', 'bootstrap_cohorts.csv', 'bootstrap_config.json', 'clinical_score_config.json', 'clinical_score_metrics.csv', 'clinical_score_subgroup_metrics.csv', 'cohorts.csv', 'comparison_config.json', 'efficiency_comparison.csv', 'evaluation_config.json', 'evaluation_summary.json', 'failure_breakdown.csv', 'figure_manifest.json', 'fold_metrics.csv', 'global_matched_model_comparison.csv', 'global_matched_subgroup_metrics.csv', 'llm_comparison.csv', 'logistic_config.json', 'logistic_metrics.csv', 'matched_cohort_coverage.csv', 'matched_metrics.csv', 'matched_model_comparison.csv', 'metrics.csv', 'model_comparison.csv', 'nested_fold_metrics.csv', 'nested_metrics.csv', 'npv_threshold.csv', 'paired_differences.csv', 'paired_performance_differences.csv', 'paired_stability_differences.csv', 'performance_ci.csv', 'prediction_coverage.csv', 'recall_at_precision.csv', 'run_config.json', 'score_distribution.csv', 'screening_budget.csv', 'stability_ci.csv', 'stability_common_comparison.csv', 'stability_comparison.csv', 'stability_excess_ci.csv', 'stability_noise_reference.csv', 'subgroup_metrics.csv', 'subgroup_performance_ci.csv', 'temporal_ci.csv', 'temporal_config.json', 'temporal_pair_coverage.csv', 'temporal_paired_differences.csv', 'temporal_stability_ci.csv', 'temporal_stable_changed_differences.csv', 'temporal_strata_coverage.csv', 'tuning_config.json', 'tuning_metrics.csv', 'tuning_summary.csv']
EVAL = set(EVAL)
PUB = set(['fig01_framework.png', 'fig01_framework.svg', 'fig02_cohorts.png', 'fig02_cohorts.svg', 'fig03_predictive_baselines.png', 'fig03_predictive_baselines.svg', 'fig04_roc_pr.png', 'fig04_roc_pr.svg', 'fig05_memory_performance.png', 'fig05_memory_performance.svg', 'fig06_token_efficiency.png', 'fig06_token_efficiency.svg', 'fig07_tradeoff.png', 'fig07_tradeoff.svg', 'fig08_perturbation_stability.png', 'fig08_perturbation_stability.svg', 'fig09_temporal_stability.png', 'fig09_temporal_stability.svg', 'fig10_subgroup_performance.png', 'fig10_subgroup_performance.svg', 'fig11_screening_budget.png', 'fig11_screening_budget.svg', 'fig12_memory_interaction.png', 'fig12_memory_interaction.svg', 'figure_captions.md', 'provenance.json', 'supplement_baseline_paired_performance_differences.csv', 'supplement_paired_stability_differences.csv', 'supplement_paired_temporal_differences.csv', 'table01_cohorts.csv', 'table02_predictive_performance.csv', 'table03_predictive_intervals.csv', 'table04_memory_performance.csv', 'table05_memory_efficiency.csv', 'table06_stability.csv', 'table07_temporal.csv', 'table08_subgroups.csv', 'table09_screening.csv', 'table10_memory_contrasts.csv', 'table11_prediction_coverage.csv'])
PLOT_STEMS = set(['auprc_average_precision_comparison', 'auprc_average_precision_cross_llm', 'auroc_comparison', 'auroc_cross_llm', 'figure_01_pipeline', 'figure_02_performance', 'figure_03_token_efficiency', 'figure_04_perturbation_stability', 'figure_05_excess_variability', 'figure_06_temporal_stability', 'figure_07_subgroup_auroc', 'figure_08_performance_efficiency', 'figure_s01_clinical_comparison', 'figure_s02_paired_performance', 'figure_s03_variant_performance', 'figure_s04_prediction_failures', 'identical_cross_llm', 'input_token_reduction', 'pr_curves', 'reformatted_cross_llm', 'repeated_cross_llm', 'roc_curves', 'temporal_cross_llm'])
PRED = {'prediction_summary.csv', 'prediction_config.json', 'prediction_summary.json'}
MEM = {'memory_summary.csv', 'memory_summary.json', 'memory_config.json', 'context_summary.csv', 'context_summary.json'}
SPECIAL = {'cleaned_labeled_sql': {'feature_summary.csv', 'extraction_summary.json'},
           'infection_cohort_sql': {'label_summary.json'}, 'patient_histories': {'history_summary.json'}, 'synthetic_histories_gemma31b': {'history_summary.json'}}
# Only names in these allowlists can be selected, regardless of extension.
# A matching name is NOT a determination that its contents are safe.
CODE_EXT = {'.py', '.md', '.rst', '.txt', '.toml', '.cfg', '.ini', '.yaml', '.yml', '.sh', '.ps1'}
CODE_NAMES = {'license', 'license.md', 'license.txt', 'copying', 'notice', 'makefile', 'dockerfile', 'pyproject.toml'}
SKIP_DIRS = {'.git', '.venv', 'venv', '__pycache__', 'node_modules', 'data', 'cache', 'caches', 'logs', 'overnight_logs', 'checkpoints', 'outputs', 'results', 'tests_data', 'datasets', 'memory_store'}
SENSITIVE_KEYS = {'subject_id', 'hadm_id', 'stay_id', 'patient_id', 'admission_id', 'labevent_id', 'charttime', 'storetime', 'cutoff', 'cutoff_time', 'admittime', 'dischtime', 'onset_time', 'infection_onset', 'patient_info', 'context', 'prompt', 'response', 'raw_response', 'api_key', 'password', 'access_token', 'refresh_token', 'private_key', 'secret', 'authorization', 'patient_name', 'mrn', 'dob', 'date_of_birth', 'note_text', 'clinical_note'}
SECRET_RE = re.compile(r'-----BEGIN [A-Z ]*PRIVATE KEY-----|\b(?:ghp_|github_pat_|sk-[A-Za-z0-9_-]{12})[A-Za-z0-9_-]{8,}|(?im:^[ \t]*(?:export\s+)?(?:[A-Z0-9_]*(?:API_KEY|PASSWORD|SECRET_KEY|ACCESS_TOKEN|PRIVATE_KEY))[ \t]*[:=][ \t]*[\'\"]?[^\s\'\"#]{8,})')
MAX_BYTES = 25 * 1024 * 1024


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


def plot_allowed(p):
    return p.suffix.lower() in {'.png', '.svg', '.pdf'} and (p.stem in PLOT_STEMS or re.fullmatch(r'matched_\d+_(?:pr|roc|screening)', p.stem))


def category(rel):
    p = relative_ok(rel)
    if len(p.parts) == 1:
        return 'candidate aggregate/config' if p.name == 'context_equivalence_audit.csv' else None
    if p.parts[0] not in FOLDERS:
        return None
    folder, name = p.parts[0], p.name.lower()
    if folder == 'data':
        return None
    if folder == 'optmem':
        if any(x.lower() in SKIP_DIRS for x in p.parts[1:-1]):
            return None
        if (p.suffix.lower() in CODE_EXT or name in CODE_NAMES) and not any(x in name for x in ('secret', 'credential', 'password', 'token', 'log', 'patient', 'sample_data', 'checkpoint')):
            return 'third-party source/license'
        return None
    if folder.startswith('publication_'):
        # Exact known publication output names, at known shallow locations.
        if name not in PUB or len(p.parts) > 4:
            return None
        if p.suffix.lower() in {'.png', '.svg', '.pdf'}:
            return 'candidate figure'
        return 'candidate aggregate/config' if p.suffix.lower() in {'.csv', '.json'} else 'candidate documentation'
    if folder.startswith(('evaluation_', 'figures')) and plot_allowed(p):
        return 'candidate figure'
    allowed = SPECIAL.get(folder, set())
    if folder.startswith(('evaluation_', 'figures')):
        allowed = EVAL
    elif folder.startswith('predictions_') or folder == 'synthetic_predictions_gemma31b':
        allowed = PRED
    elif folder.startswith('memory_') or folder == 'synthetic_contexts_gemma31b':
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
        if kind == 'candidate figure':
            with p.open('rb') as f:
                sig = f.read(8)
            if p.suffix.lower() == '.png':
                return 'REVIEW REQUIRED' if sig == b'\x89PNG\r\n\x1a\n' else 'BLOCKED: invalid PNG signature'
            if p.suffix.lower() == '.pdf':
                return 'REVIEW REQUIRED' if sig.startswith(b'%PDF-') else 'BLOCKED: invalid PDF signature'
            # SVG is text; also inspect for secrets. Manual visual review is required.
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
    audit = ordinary_file(root, 'context_equivalence_audit.csv')
    if audit is not None:
        kind = 'candidate aggregate/config'
        records[audit.name] = (kind, screen(audit, kind))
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
    lines += ['See the root README and `README_GEMMA31B.md` for workflow and reproduction instructions. Generate restricted outputs in an approved environment, not in this repository.', '']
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
            (stage / 'README.md').write_text('# Hospital-onset infection surveillance: Gemma and Llama\n\nSee README_GEMMA31B.md, the folder READMEs and SHARING_NOTES.md for the collaboration snapshot.\n\nFinal results: evaluation_unified_17_20261205_031516, evaluation_cross_llm_memory_20261205_033318 and publication_results_local_20261206_175203. The local reruns are retained separately for provenance.\n', encoding='utf-8')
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
        shutil.copyfile(Path(__file__).resolve(), stage / 'prepare_gemma_github.py')
        included.add('prepare_gemma_github.py')
        (stage / 'SHARING_NOTES.md').write_text(
            '# Collaboration snapshot\n\n'
            'This is a research progress snapshot, not the full local dataset or a clinical tool. '
            f'All {len(FOLDERS)} selected folder names are retained, but restricted artifacts are intentionally omitted.\n\n'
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
    (review / 'eligible_for_review.txt').write_text(
        '# Candidate paths, NOT approvals. Inspect original files and copy only permitted paths into approved_files.txt.\n'
        + ''.join(rel + '\n' for rel, (_, status) in sorted(candidates.items()) if status == 'REVIEW REQUIRED'), encoding='utf-8')
    (review / 'excluded_folders.txt').write_text(
        'overnight_logs: execution logs may contain sensitive data.\n__pycache__: generated bytecode.\npublication_results_local_20261206_175035: earlier incomplete publication run.\n'
        'All other unlisted folders and archives are excluded by default.\n', encoding='utf-8')
    (review / 'root_file_review.txt').write_text(
        'Review every copied source/documentation file before committing.\n'
        'Check source, shell scripts and configurations for credentials, personal paths and embedded records.\n'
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
    ap.add_argument('--out', type=Path, help='Fresh snapshot directory (default: sibling Gemma_4_31B_GitHub)')
    ap.add_argument('--review-dir', type=Path, help='Fresh local-only review directory (default: <out>_review)')
    ap.add_argument('--reviewed-list', type=Path, help='Text file of manually approved candidate relative paths')
    a = ap.parse_args()
    source = a.source.resolve()
    out = (a.out or source.parent / 'Gemma_4_31B_GitHub').resolve()
    review = (a.review_dir or out.with_name(out.name + '_review')).resolve()
    try:
        prepare(source, out, review, a.reviewed_list)
    except (ValueError, OSError) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())