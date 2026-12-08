#!/usr/bin/env python3
"""Local audit of exact saved context text; aggregate output only."""
import argparse, csv, hashlib, json, os
from pathlib import Path


def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def load(p):
    rows = {}
    with p.open(encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            k = (str(r['subject_id']), str(r['hadm_id']), str(r['cutoff']), str(r['hospital_day']))
            if k in rows or not isinstance(r['context'], str):
                raise ValueError('Duplicate key or invalid context')
            rows[k] = r['context']
    if not rows:
        raise ValueError('Empty context file')
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--root', type=Path, default=Path('.'))
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    os.umask(0o077)
    cfg = json.loads(a.config.read_text())['context_hashes']
    results = []
    for name in sorted(set(cfg['llama']) | set(cfg['gemma'])):
        lh, gh = cfg['llama'].get(name), cfg['gemma'].get(name)
        if lh and lh == gh:
            continue
        row = dict(context_file=name, llama_file_found=False, gemma_file_found=False,
                   llama_rows=None, gemma_rows=None, shared_rows=None,
                   identical_contexts=None, different_contexts=None,
                   llama_only=None, gemma_only=None, status='missing_original_artifact')
        found = {}
        for path in a.root.rglob(name):
            if path.is_file():
                h = digest(path)
                if h in (lh, gh): found[h] = path
        row.update(llama_file_found=bool(lh and lh in found), gemma_file_found=bool(gh and gh in found))
        if row['llama_file_found'] and row['gemma_file_found']:
            x, y = load(found[lh]), load(found[gh])
            both = x.keys() & y.keys()
            same = sum(x[k] == y[k] for k in both)
            row.update(llama_rows=len(x), gemma_rows=len(y), shared_rows=len(both), identical_contexts=same,
                       different_contexts=len(both)-same, llama_only=len(x.keys()-y.keys()), gemma_only=len(y.keys()-x.keys()),
                       status='exact_context_match' if same == len(both) == len(x) == len(y) else 'context_or_key_difference')
        results.append(row)
        print(name, row['status'], 'identical:', row['identical_contexts'], 'different:', row['different_contexts'])
    if not results:
        print('No differing context hashes in configuration.')
        return
    with a.out.open('x', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(results[0])); w.writeheader(); w.writerows(results)
    print('Saved aggregate audit:', a.out)


if __name__ == '__main__':
    main()
