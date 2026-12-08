"""Nori and TabPFN on the tabular comparison, one GPU. Prints aggregates only.

Inputs (same features and folds as the whole-cohort XGBoost; see the top-level README):
    runs/v2-tabular-compare/inputs/features_full.parquet   whole cohort, with ``fold`` (0-4)
    runs/v2-tabular-compare/inputs/small_rows.parquet      the 200 memory admissions, ``fold_small``
    runs/v2-tabular-compare/inputs/feature_sets.json       {"current": [...], "history": [...]}

Regimes, for each model and feature set:
    small  trained only on the 200 admissions (718 days), 5 patient-grouped folds inside them
    whole  trained on the whole cohort (128,209 days), 5 patient-grouped folds, every day predicted

Each fold's predictions are saved as soon as they exist (``parts/``) and skipped on a rerun; a
(model, regime, feature set) is combined into ``scores/<condition>__<variant>.parquet`` once all five
folds are there. Neither model takes sample weights, so both are unweighted.

Models
    nori15   synthefy-nori NoriRegressor(model="nori-1-5") on the 0/1 outcome (its predicted mean is
             the score). Default memory policy: if the full training fold does not fit on the card,
             Nori falls back step by step and, only as a last resort, drops context rows; the
             ``memory_report_`` of every fold is saved to ``memory_reports/``.
    tabpfn35 tabpfn TabPFNClassifier, TabPFN-3.5 weights (the package default in 10.3.0), random_state
             0, probability of class 1, ignore_pretraining_limits=True in the whole regime. Needs
             TABPFN_TOKEN for the one-time weight download.

Exit codes: 0 all requested work done, 3 stopped at --max-hours (rerun to continue), 1 setup or check failed.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
import traceback

import numpy as np
import pandas as pd

from memstudy.storage import Store

ROOT = "runs/v2-tabular-compare"
MODELS = ("nori15", "tabpfn35")


def _fmt(df: pd.DataFrame, cond: str, variant: str) -> pd.DataFrame:
    d = df[["hadm_id", "day_index", "score"]].copy()
    d["condition"], d["variant"], d["budget"] = cond, variant, np.int64(-1)
    d["prompt_tokens"], d["truncated"] = np.int64(0), False
    return d


# Nori's default memory policy: exact bf16 cache when it fits, then offload, int8, row-chunked prefill,
# and only as the last rung a plain loop that may drop context rows (allow_subsample=True), which
# memory_report_ states. "max_context" would start from an int8 cache, trading accuracy up front.
NORI_WHOLE_POLICY = os.environ.get("NORI_WHOLE_POLICY", "")  # "" = package default
# nori-1-5 resolves to the cache-free path, subsampled the 102,891-row context
# to its default element budget (3,706,034 elements = 40% of a 48 GB card) and still ran out of
# memory predicting 25K query rows in one call. So: NORI_ELEM_FRAC sets the element budget as a
# share of the card (same bytes per element as that default), and queries go in chunks.
NORI_ELEM_FRAC = float(os.environ.get("NORI_ELEM_FRAC", "0"))  # 0 = package default budget
NORI_BYTES_PER_ELEMENT = 0.4 * 47_751_888_896 / 3_706_034
PREDICT_CHUNK = int(os.environ.get("NORI_PREDICT_CHUNK", str(10**9)))


def _nori_policy():
    if NORI_ELEM_FRAC > 0:
        import torch
        total = torch.cuda.get_device_properties(0).total_memory
        return {"elements_budget": int(NORI_ELEM_FRAC * total / NORI_BYTES_PER_ELEMENT), "allow_subsample": True}
    return NORI_WHOLE_POLICY or None


def make_model(name: str, regime: str):
    if name == "nori15":
        from synthefy_nori import NoriRegressor
        pol = _nori_policy() if regime == "whole" else None
        kw = {"memory_policy": pol} if pol else {}
        return NoriRegressor(model="nori-1-5", device="cuda", **kw)
    if name == "tabpfn35":
        from tabpfn import TabPFNClassifier
        kw = {"ignore_pretraining_limits": True} if regime == "whole" else {}
        return TabPFNClassifier(device="cuda", random_state=0, **kw)
    raise ValueError(name)


def fit_predict(name: str, regime: str, x_tr, y_tr, x_te) -> tuple[np.ndarray, str]:
    import gc
    import torch
    est = make_model(name, regime)
    try:
        if name == "nori15":
            est.fit(x_tr, y_tr.astype(float))
            chunks = []
            for i in range(0, len(x_te), PREDICT_CHUNK):
                chunks.append(np.asarray(est.predict(x_te[i:i + PREDICT_CHUNK]), dtype=float).reshape(-1))
                torch.cuda.empty_cache()
            p = np.concatenate(chunks)
            rep = getattr(est, "memory_report_", None)
            return p, (str(rep)[:600] if rep is not None else "")
        est.fit(x_tr, y_tr.astype(int))
        return np.asarray(est.predict_proba(x_te)[:, 1], dtype=float), ""
    finally:
        del est
        gc.collect()
        torch.cuda.empty_cache()


def synthetic_check(name: str) -> None:
    """The model must learn a made-up task, with the settings of both regimes, before it sees patient data."""
    from sklearn.datasets import make_classification
    from sklearn.metrics import roc_auc_score
    x, y = make_classification(n_samples=1500, n_features=30, n_informative=8, weights=[0.9], random_state=0)
    x[np.random.default_rng(0).random(x.shape) < 0.1] = np.nan
    for regime in ("small", "whole"):
        t = time.time()
        p, rep = fit_predict(name, regime, x[:1000], y[:1000], x[1000:])
        auc = roc_auc_score(y[1000:], p)
        print(f"[check] {name} {regime} settings: synthetic AUROC {auc:.3f} in {time.time() - t:.0f}s, "
              f"finite {np.isfinite(p).all()}" + (f" | memory: {rep}" if rep else ""), flush=True)
        if not (auc > 0.75 and np.isfinite(p).all() and len(p) == 500):
            raise RuntimeError(f"{name} failed the synthetic check (AUROC {auc:.3f})")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("EPI_ROOT", "."), help="folder holding runs/ (local or gs://)")
    ap.add_argument("--models", default="nori15,tabpfn35")
    ap.add_argument("--regimes", default="small,whole")
    ap.add_argument("--variants", default="current,history")
    ap.add_argument("--max-hours", type=float, default=2.5)
    args = ap.parse_args(argv)
    t0 = time.time()
    store = Store(f"{args.root}/{ROOT}")
    models = [m for m in args.models.split(",") if m]
    for m in models:
        if m not in MODELS:
            raise SystemExit(f"unknown model {m}")
    if "tabpfn35" in models and not os.environ.get("TABPFN_TOKEN"):
        print("TABPFN_NOT_READY: no TABPFN_TOKEN, skipping TabPFN", flush=True)
        models = [m for m in models if m != "tabpfn35"]
    import torch
    print(f"torch {torch.__version__}, GPU {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}", flush=True)
    if not torch.cuda.is_available():
        return 1
    for m in models:
        synthetic_check(m)

    feats = store.read_parquet("inputs/features_full.parquet")
    small = store.read_parquet("inputs/small_rows.parquet")
    sets = json.loads(store.read_bytes("inputs/feature_sets.json"))
    xs = feats.drop(columns=["fold"]).merge(small[["hadm_id", "day_index", "fold_small"]], on=["hadm_id", "day_index"])
    xs = xs.rename(columns={"fold_small": "fold"})
    assert len(xs) == len(small), "small rows missing from the cohort features"
    data = {"whole": feats, "small": xs}
    done = set(store.list("parts")) | set(store.list("scores"))
    print(f"inputs: whole {len(feats)} days, small {len(xs)} days; {len(done)} saved files; {time.time() - t0:.0f}s", flush=True)

    status = 0
    last_fold_sec: dict[tuple[str, str], float] = {}
    for regime in [r for r in ("small", "whole") if r in args.regimes.split(",")]:
        df = data[regime]
        y = df["y_v2"].to_numpy(int)
        fold = df["fold"].to_numpy()
        for m in models:
            for variant in [v for v in ("current", "history") if v in args.variants.split(",")]:
                cond = f"{m}_{regime}"
                final = f"scores/{cond}__{variant}.parquet"
                if final in done:
                    continue
                x = df[sets[variant]].to_numpy(float)
                for k in range(5):
                    part = f"parts/{cond}__{variant}__fold{k}.parquet"
                    if part in done:
                        continue
                    remaining = args.max_hours * 3600 - (time.time() - t0)
                    if remaining < max(300.0, 1.5 * last_fold_sec.get((cond, variant), 0.0)):
                        print(f"PAUSED at the time limit before {cond} {variant} fold {k} "
                              f"({remaining / 60:.0f} min left)", flush=True)
                        return 3
                    te = fold == k
                    tf = time.time()
                    try:
                        p, rep = fit_predict(m, regime, x[~te], y[~te], x[te])
                    except Exception as e:  # keep going with the other models; no message text (may echo data)
                        where = " <- ".join(f"{os.path.basename(f.filename)}:{f.lineno}"
                                            for f in reversed(traceback.extract_tb(e.__traceback__)[-4:]))
                        print(f"FAILED {cond} {variant} fold {k}: {type(e).__name__} at {where}", flush=True)
                        status = 1
                        break
                    last_fold_sec[(cond, variant)] = time.time() - tf
                    if len(p) != int(te.sum()) or not np.isfinite(p).all():
                        print(f"FAILED {cond} {variant} fold {k}: {len(p)} predictions for {int(te.sum())} rows, "
                              f"{int((~np.isfinite(p)).sum())} not finite; not saved", flush=True)
                        status = 1
                        break
                    if rep:
                        store.write_json(f"memory_reports/{cond}__{variant}__fold{k}.json", {"memory_report": rep})
                    out = df.loc[te, ["hadm_id", "day_index"]].assign(score=p)
                    store.write_parquet(part, out)
                    done.add(part)
                    print(f"{cond} {variant} fold {k}: train {int((~te).sum())}, test {int(te.sum())}, "
                          f"{time.time() - tf:.0f}s, scores {np.nanmin(p):.4f} to {np.nanmax(p):.4f}, "
                          f"finite {np.isfinite(p).all()}" + (f" | memory: {rep}" if rep else ""), flush=True)
                parts = [f"parts/{cond}__{variant}__fold{k}.parquet" for k in range(5)]
                if all(p in done for p in parts):
                    sc = pd.concat([store.read_parquet(p) for p in parts], ignore_index=True)
                    assert len(sc) == len(df) and not sc.duplicated(["hadm_id", "day_index"]).any()
                    assert np.isfinite(sc["score"].to_numpy(float)).all()
                    store.write_parquet(final, _fmt(sc, cond, variant))
                    done.add(final)
                    print(f"SAVED {final}: {len(sc)} rows", flush=True)
    print(f"TABULAR_GPU_DONE status {status} in {(time.time() - t0) / 60:.1f} min", flush=True)
    return status


if __name__ == "__main__":
    sys.exit(main())
