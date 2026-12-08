"""Inputs for the whole-cohort tabular comparison (CPU). Prints aggregates only.

Run from memory_study/ after run_llama8b.sh (it reads the 8B run's Mem0 rows). Recovered verbatim from
the Dec 2, 2026 run that wrote runs/v2-tabular-compare/; only the setup lines and paths changed.

1. Builds the full-cohort features and folds (memstudy.full_features) and saves them, with the
   200-admission row list and its own folds, to runs/v2-tabular-compare/inputs/ for the GPU models.
2. XGBoost, same settings as the stored full-cohort scores (250 trees, depth 4, lr 0.05,
   subsample 0.8, colsample 0.8, unweighted):
   - whole: 5-fold out-of-fold over all 128,209 cohort days (patient-grouped folds).
   - small: trained only on the 200-admission rows (718 days), 5 patient-grouped folds inside
     them, with and without the sampling weights.
3. If runs/v2-baselines exists, checks the whole-cohort rerun against its stored scores on the
   sampled rows (in the original run: Spearman 1.00000, max |diff| 0 for both feature sets).
"""
import os, sys, time, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # memory_study/
import numpy as np, pandas as pd
from xgboost import XGBClassifier
from memstudy.storage import Store
from memstudy.full_features import build_full_features, full_folds
from memstudy.baselines import make_folds
from memstudy.evaluate import select_stage_rows

B = os.environ.get("EPI_ROOT", ".")  # folder holding data/ and runs/ (run from memory_study/)
full = Store(f"{B}/data/v2_full")
out = Store(f"{B}/runs/v2-tabular-compare")
t0 = time.time()
adm = full.read_parquet("ms_v2_full_adm")
abl = full.read_parquet("ms_v2_ablation_days")
ev = full.read_parquet("ms_v2_full_events")
days_b = abl[abl["in_v2_workup_naive"].astype(bool)].reset_index(drop=True)
feats, sets = build_full_features(adm, days_b, ev)
del ev, abl
feats["fold"] = full_folds(feats)
cx = full.read_parquet("ms_v2_ablation_cx72h")[["hadm_id", "day_index", "cx_72h"]]
feats = feats.merge(cx, on=["hadm_id", "day_index"], how="left")
print(f"cohort days {len(feats)}, events {int(feats['y_v2'].sum())}, primary days {int((~feats['cx_72h'].astype(bool)).sum())}, "
      f"primary events {int(feats.loc[~feats['cx_72h'].astype(bool), 'y_v2'].sum())}, cx_72h missing {int(feats['cx_72h'].isna().sum())}; "
      f"features current {len(sets['current'])}, history {len(sets['history'])}; fold sizes {np.bincount(feats['fold']).tolist()}; {time.time()-t0:.0f}s")

# 200-admission rows (the memory-product set): every stage-0 row the 8B scored with Mem0
days_s = Store(f"{B}/data/v2").read_parquet("ms_days")
sel = select_stage_rows(days_s, "s0")
mem = Store(f"{B}/runs/s0-llama31-8b-v2").read_parquet("scores")
mk = mem.loc[mem["condition"] == "mem0", ["hadm_id", "day_index"]].drop_duplicates()
small = sel.merge(mk, on=["hadm_id", "day_index"]).reset_index(drop=True)
small["fold_small"] = make_folds(small, n_folds=5, seed=0)
chk = small.merge(feats[["hadm_id", "day_index", "y_v2"]], on=["hadm_id", "day_index"], how="left")
print(f"200-admission rows {len(small)}, admissions {small['hadm_id'].nunique()}, events {int(small['y'].sum())}, "
      f"primary {int((~small['cx_72h'].astype(bool)).sum())}; missing from cohort features {int(chk['y_v2'].isna().sum())}; "
      f"label mismatches {int((chk['y_v2'] != chk['y']).sum())}; fold sizes {np.bincount(small['fold_small']).tolist()}")

out.write_parquet("inputs/features_full.parquet", feats)
out.write_parquet("inputs/small_rows.parquet", small[["hadm_id", "subject_id", "day_index", "y", "w", "cx_72h", "fold_small"]])
out.write_bytes("inputs/feature_sets.json", json.dumps(sets).encode())


def xgb(seed=0):
    return XGBClassifier(n_estimators=250, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                         eval_metric="logloss", n_jobs=-1, random_state=seed)


def fmt(df, cond, variant):
    d = df[["hadm_id", "day_index", "score"]].copy()
    d["condition"], d["variant"], d["budget"] = cond, variant, np.int64(-1)
    d["prompt_tokens"], d["truncated"] = np.int64(0), False
    return d


stored_dir = os.path.join(B, "runs", "v2-baselines", "scores", "baselines")
stored = Store(f"{B}/runs/v2-baselines").read_parquet("scores/baselines") if os.path.isdir(stored_dir) else None
xs = feats.merge(small[["hadm_id", "day_index", "w", "fold_small"]], on=["hadm_id", "day_index"], how="inner")
assert len(xs) == len(small)
y_all = feats["y_v2"].to_numpy(int)
for variant, cols in sets.items():
    tm = time.time()
    X = feats[cols].to_numpy(float)
    oof = np.full(len(feats), np.nan)
    for k in range(5):
        te = feats["fold"].to_numpy() == k
        oof[te] = xgb().fit(X[~te], y_all[~te]).predict_proba(X[te])[:, 1]
    sc = fmt(feats.assign(score=oof), "xgb_whole", variant)
    out.write_parquet(f"scores/xgb_whole__{variant}.parquet", sc)
    if stored is None:
        print(f"xgb whole {variant}: {len(sc)} rows in {time.time()-tm:.0f}s")
    else:
      m = sc.merge(stored[(stored["condition"] == "baseline_xgb") & (stored["variant"] == variant)][["hadm_id", "day_index", "score"]],
                 on=["hadm_id", "day_index"], suffixes=("", "_stored"))
      print(f"xgb whole {variant}: {len(sc)} rows in {time.time()-tm:.0f}s; vs stored scores on {len(m)} sampled rows: "
          f"Spearman {m['score'].rank().corr(m['score_stored'].rank()):.5f}, max |diff| {np.abs(m['score']-m['score_stored']).max():.2e}")
    Xs, ys, ws, fs = xs[cols].to_numpy(float), xs["y_v2"].to_numpy(int), xs["w"].to_numpy(float), xs["fold_small"].to_numpy()
    for tag, use_w in (("xgb_small_w", True), ("xgb_small", False)):
        p = np.full(len(xs), np.nan)
        for k in range(5):
            te = fs == k
            kw = {"sample_weight": ws[~te] / ws[~te].mean()} if use_w else {}
            p[te] = xgb().fit(Xs[~te], ys[~te], **kw).predict_proba(Xs[te])[:, 1]
        out.write_parquet(f"scores/{tag}__{variant}.parquet", fmt(xs.assign(score=p), tag, variant))
        print(f"{tag} {variant}: {len(xs)} rows, score range {np.nanmin(p):.3f} to {np.nanmax(p):.3f}")
print(f"PHASE_A_DONE in {time.time()-t0:.0f}s")
