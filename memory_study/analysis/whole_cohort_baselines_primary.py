"""Full-cohort B_v2_workup_naive primary-row (NOT cx_72h) XGBoost & LR history-lift check.

Writes ONLY aggregate CSVs to:
    runs/v2-baselines/results_primary/
and evaluates the existing full-cohort OOF baseline scores (runs/v2-baselines/scores/baselines/)
on updated data/v2/ms_days (which now has cx_72h) using updated memstudy.evaluate, writing to:
    runs/v2-baselines/results_with_cx72h/{s0,s1}/

Two full-cohort checks on the exact 81,202 primary rows (in_v2_workup_naive AND NOT cx_72h):
  1. refit_primary: 5-fold subject-grouped OOF XGBoost & LR trained ONLY on the 81,202 primary rows
     (guarantees the inverted-culture artifact cannot be used in training or evaluation).
  2. full_model_on_primary: 5-fold OOF XGBoost & LR trained on all 128,209 B_v2_workup_naive rows,
     evaluated on the 81,202 primary rows (and compared with all 128,209 rows).

All CIs use 500 paired subject-cluster bootstrap draws via memstudy.evaluate.ClusterBootstrap.
Prints aggregates only; never prints patient rows or IDs.

Recovered verbatim from the Nov 28, 2026 run that wrote runs/v2-baselines/ (originally run on
a Colab CPU against the project bucket). Only the storage helpers, paths and setup lines changed;
features, folds, models and evaluation are as run. Run from memory_study/.
"""

from __future__ import annotations

import io
import os
import pathlib
import sys
import tempfile
import time

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

VITALS = ["heart_rate", "resp_rate", "spo2", "temp_c", "sbp", "map"]
LABS = [
    "wbc", "neutrophils_pct", "bands_pct", "hemoglobin", "platelets", "creatinine",
    "bun", "sodium", "potassium", "bicarbonate", "glucose", "lactate", "bilirubin",
    "inr", "albumin", "crp",
]
DEVICES = ["central_line", "mech_vent", "urinary_catheter"]


ROOT = os.environ.get("EPI_ROOT", ".")  # folder holding data/ and runs/ (run from memory_study/)


def read_gcs_parquet(client, prefix: str) -> pd.DataFrame:
    """Every Parquet file under ROOT/<prefix> (local stand-in for the original bucket reader)."""
    paths = sorted(pathlib.Path(ROOT, prefix).rglob("*.parquet"))
    if not paths:
        raise FileNotFoundError(f"no parquet files under {prefix}")
    return pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)


def write_gcs_parquet(client, blob_name: str, df: pd.DataFrame) -> None:
    path = pathlib.Path(ROOT, blob_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def write_gcs_bytes(client, blob_name: str, data: bytes) -> None:
    path = pathlib.Path(ROOT, blob_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def build_full_features(
    adm: pd.DataFrame, days_b: pd.DataFrame, events: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    t0 = time.time()
    last_day = days_b.groupby("hadm_id")["day_index"].max()
    grid_h = np.repeat(last_day.index.to_numpy(), last_day.to_numpy())
    grid_d = np.concatenate([np.arange(1, int(m) + 1) for m in last_day.to_numpy()])
    grid = pd.DataFrame({"hadm_id": grid_h, "hosp_day": grid_d})

    ev = events[events["hadm_id"].isin(last_day.index)].copy()
    ev = ev.merge(last_day.rename("max_d"), on="hadm_id", how="inner")
    ev = ev[ev["hosp_day"] <= ev["max_d"]].drop(columns="max_d")

    cols = []
    num = ev[ev["kind"].isin(["vital", "lab"])]
    for stat in ("v_min", "v_max", "v_last"):
        w = num.pivot_table(index=["hadm_id", "hosp_day"], columns="name", values=stat, aggfunc="last")
        w.columns = [f"{c}_{stat[2:]}" for c in w.columns]
        cols.append(w)
    dev = ev[ev["kind"] == "device"].assign(v=1.0)
    w = dev.pivot_table(index=["hadm_id", "hosp_day"], columns="name", values="v", aggfunc="max")
    w.columns = [f"dev_{c}" for c in w.columns]
    cols.append(w)
    abx = ev[ev["kind"] == "abx"].groupby(["hadm_id", "hosp_day"]).size().rename("abx_starts")
    abx_act = ev[ev["kind"] == "abx_active"].groupby(["hadm_id", "hosp_day"]).size().rename("abx_active")
    cult = ev[ev["kind"] == "culture"].groupby(["hadm_id", "hosp_day"]).size().rename("cultures")
    cols += [abx.to_frame(), abx_act.to_frame(), cult.to_frame()]

    wide = pd.concat(cols, axis=1).reset_index()
    out = grid.merge(wide, on=["hadm_id", "hosp_day"], how="left")
    zero_cols = [f"dev_{d}" for d in DEVICES] + ["abx_starts", "abx_active", "cultures"]
    for c in zero_cols:
        if c not in out:
            out[c] = 0.0
        out[c] = out[c].fillna(0.0)
    out = out.sort_values(["hadm_id", "hosp_day"]).reset_index(drop=True)

    value_cols = [c for c in out.columns if c.endswith(("_min", "_max", "_last"))]
    g = out.groupby("hadm_id", sort=False)
    hcols = {}
    for n in VITALS + LABS:
        if f"{n}_max" in out:
            hcols[f"h_{n}_max"] = g[f"{n}_max"].cummax()
            hcols[f"h_{n}_min"] = g[f"{n}_min"].cummin()
        if f"{n}_last" in out:
            s = out[f"{n}_last"]
            valid = s.notna().astype(float)
            csum = s.fillna(0.0).groupby(out["hadm_id"], sort=False).cumsum()
            ccnt = valid.groupby(out["hadm_id"], sort=False).cumsum()
            hcols[f"h_{n}_mean"] = np.where(ccnt > 0, csum / np.maximum(ccnt, 1.0), np.nan)
            first_obs = s.groupby(out["hadm_id"], sort=False).transform("first")
            hcols[f"h_{n}_change"] = s - first_obs
    for d in DEVICES:
        hcols[f"h_dev_{d}_days"] = g[f"dev_{d}"].cumsum()
        v = out[f"dev_{d}"].to_numpy()
        is_new_adm = np.concatenate([[True], out["hadm_id"].to_numpy()[1:] != out["hadm_id"].to_numpy()[:-1]])
        consec = np.zeros(len(v), dtype=float)
        run = 0.0
        for idx in range(len(v)):
            if is_new_adm[idx]:
                run = 0.0
            run = (run + 1.0) if v[idx] > 0 else 0.0
            consec[idx] = run
        hcols[f"h_dev_{d}_consecutive"] = consec
    hcols["h_abx_starts"] = g["abx_starts"].cumsum()
    hcols["h_abx_active_days"] = (out["abx_active"] > 0).astype(float).groupby(out["hadm_id"], sort=False).cumsum()
    hcols["h_cultures"] = g["cultures"].cumsum()

    hist_df = pd.DataFrame(hcols, index=out.index)
    full = pd.concat([out, hist_df], axis=1)

    feats = days_b[["hadm_id", "subject_id", "day_index", "y_v2", "cx_72h"]].merge(
        full.rename(columns={"hosp_day": "day_index"}), on=["hadm_id", "day_index"], how="left"
    )
    a = adm[["hadm_id", "age", "gender"]].copy()
    a["male"] = (a["gender"] == "M").astype(float)
    feats = feats.merge(a[["hadm_id", "age", "male"]], on="hadm_id", how="left")
    feats["hospital_day"] = feats["day_index"].astype(float)

    base = ["hospital_day", "age", "male"]
    current = [c for c in base + value_cols + zero_cols if c in feats]
    history = [c for c in current + list(hcols.keys()) if c in feats]
    print(
        f"features built in {time.time() - t0:.1f}s: all_rows={len(feats)} "
        f"prim_rows={int((~feats['cx_72h']).sum())} prim_pos={int(feats.loc[~feats['cx_72h'], 'y_v2'].sum())} "
        f"current={len(current)} history={len(history)}",
        flush=True,
    )
    return feats, {"current": current, "history": history}


def fit_oof(
    feats: pd.DataFrame, cols: list[str], model: str, fold: np.ndarray, seed: int = 0
) -> np.ndarray:
    x = feats[cols].to_numpy(dtype=float)
    y = feats["y_v2"].to_numpy(np.int64)
    oof = np.full(len(feats), np.nan, dtype=float)
    for k in range(5):
        te = fold == k
        tr = ~te
        if model == "lr":
            est = Pipeline([
                ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                ("scale", StandardScaler()),
                ("clf", LogisticRegression(max_iter=500, C=1.0)),
            ])
        else:
            est = XGBClassifier(
                n_estimators=250,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                eval_metric="logloss",
                n_jobs=-1,
                random_state=seed,
            )
        est.fit(x[tr], y[tr])
        oof[te] = est.predict_proba(x[te])[:, 1]
    return oof


def summarize_full_cohort(
    df: pd.DataFrame,
    scores_by_key: dict[tuple[str, str], np.ndarray],
    regime: str,
    n_boot: int = 500,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    from memstudy.evaluate import (
        GROUPS,
        ClusterBootstrap,
        day_groups,
        weighted_auprc,
        weighted_auroc,
    )

    y = df["y_v2"].to_numpy(np.int8)
    w = np.ones(len(df), dtype=float)
    grp = day_groups(df["day_index"].to_numpy())
    boot = ClusterBootstrap(df["subject_id"].to_numpy(), n_boot=n_boot, seed=seed)

    draws_cache: dict[tuple[str, str, str], np.ndarray] = {}
    metrics_rows = []
    for (model, variant), s in scores_by_key.items():
        for g in GROUPS:
            rid = np.arange(len(df)) if g == "all" else np.flatnonzero(grp == g)
            d = boot.auroc(rid, y[rid], s[rid], w[rid])
            draws_cache[(model, variant, g)] = d
            fin = d[np.isfinite(d)]
            lo, hi = (np.percentile(fin, [2.5, 97.5]) if len(fin) else (np.nan, np.nan))
            metrics_rows.append({
                "regime": regime,
                "model": model,
                "variant": variant,
                "group": g,
                "n_rows": int(len(rid)),
                "n_pos": int(y[rid].sum()),
                "auroc": weighted_auroc(y[rid], s[rid], w[rid]),
                "auroc_lo": float(lo),
                "auroc_hi": float(hi),
                "auprc": weighted_auprc(y[rid], s[rid], w[rid]),
                "n_boot_valid": int(len(fin)),
            })

    paired_rows = []
    for model in ("xgb", "lr"):
        s_h = scores_by_key[(model, "history")]
        s_c = scores_by_key[(model, "current")]
        for g in GROUPS:
            rid = np.arange(len(df)) if g == "all" else np.flatnonzero(grp == g)
            a_h = weighted_auroc(y[rid], s_h[rid], w[rid])
            a_c = weighted_auroc(y[rid], s_c[rid], w[rid])
            dd = draws_cache[(model, "history", g)] - draws_cache[(model, "current", g)]
            fin = dd[np.isfinite(dd)]
            lo, hi = (np.percentile(fin, [2.5, 97.5]) if len(fin) else (np.nan, np.nan))
            paired_rows.append({
                "regime": regime,
                "model": model,
                "group": g,
                "n_rows": int(len(rid)),
                "n_pos": int(y[rid].sum()),
                "auroc_history": a_h,
                "auroc_current": a_c,
                "diff": a_h - a_c,
                "diff_lo": float(lo),
                "diff_hi": float(hi),
                "share_boot_gt0": float((fin > 0).mean()) if len(fin) else np.nan,
                "n_boot_valid": int(len(fin)),
            })

    return pd.DataFrame(metrics_rows), pd.DataFrame(paired_rows)


def main() -> None:
    t0 = time.time()
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # memory_study/

    from memstudy.evaluate import evaluate, write_outputs

    client = None  # local files (see read_gcs_parquet)
    adm = read_gcs_parquet(client, "data/v2_full/ms_v2_full_adm/")
    abl = read_gcs_parquet(client, "data/v2_full/ms_v2_ablation_days/")
    cx = read_gcs_parquet(client, "data/v2_full/ms_v2_ablation_cx72h/")
    ev = read_gcs_parquet(client, "data/v2_full/ms_v2_full_events/")

    days_b = abl[abl["in_v2_workup_naive"].astype(bool)].merge(
        cx[["hadm_id", "day_index", "cx_72h"]], on=["hadm_id", "day_index"], how="left"
    )
    if days_b["cx_72h"].isna().any():
        raise RuntimeError(f"missing cx_72h rows: {int(days_b['cx_72h'].isna().sum())}")
    days_b["cx_72h"] = days_b["cx_72h"].astype(bool)
    days_b = days_b.reset_index(drop=True)

    feats, sets = build_full_features(adm, days_b, ev)
    del ev, abl, cx

    # --- Regime 1: Train & evaluate 5-fold OOF strictly on the 81,202 primary rows (NOT cx_72h) ---
    prim = feats.loc[~feats["cx_72h"]].reset_index(drop=True)
    sgkf_p = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    fold_p = np.full(len(prim), -1, dtype=np.int64)
    for k, (_, te) in enumerate(sgkf_p.split(np.zeros(len(prim)), prim["y_v2"], prim["subject_id"])):
        fold_p[te] = k

    prim_scores = {}
    for variant, cols in sets.items():
        for model in ("lr", "xgb"):
            tm = time.time()
            prim_scores[(model, variant)] = fit_oof(prim, cols, model, fold_p, seed=0)
            print(f"fit refit_primary {model}/{variant} in {time.time() - tm:.1f}s", flush=True)

    m_refit, p_refit = summarize_full_cohort(prim, prim_scores, regime="refit_primary", n_boot=500, seed=0)

    # --- Regime 2: Train on all 128,209 B_v2_workup_naive rows, evaluate on the 81,202 primary rows ---
    sgkf_all = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    fold_all = np.full(len(feats), -1, dtype=np.int64)
    for k, (_, te) in enumerate(sgkf_all.split(np.zeros(len(feats)), feats["y_v2"], feats["subject_id"])):
        fold_all[te] = k

    all_scores_on_prim = {}
    prim_mask = ~feats["cx_72h"].to_numpy(bool)
    for variant, cols in sets.items():
        for model in ("lr", "xgb"):
            tm = time.time()
            oof = fit_oof(feats, cols, model, fold_all, seed=0)
            all_scores_on_prim[(model, variant)] = oof[prim_mask]
            print(f"fit full_model_on_primary {model}/{variant} in {time.time() - tm:.1f}s", flush=True)

    m_full_on_p, p_full_on_p = summarize_full_cohort(
        prim, all_scores_on_prim, regime="full_model_on_primary", n_boot=500, seed=0
    )

    m_all = pd.concat([m_refit, m_full_on_p], ignore_index=True)
    p_all = pd.concat([p_refit, p_full_on_p], ignore_index=True)

    write_gcs_bytes(
        client,
        "runs/v2-baselines/results_primary/full_cohort_primary_metrics.csv",
        m_all.to_csv(index=False).encode(),
    )
    write_gcs_bytes(
        client,
        "runs/v2-baselines/results_primary/full_cohort_primary_paired.csv",
        p_all.to_csv(index=False).encode(),
    )

    print("\n=== FULL-COHORT PRIMARY ROWS (81,202 rows, 1,621 pos) PAIRED LIFTS ===", flush=True)
    print(
        p_all[["regime", "model", "group", "n_rows", "n_pos", "auroc_current", "auroc_history", "diff", "diff_lo", "diff_hi", "share_boot_gt0"]]
        .to_string(index=False, float_format=lambda x: f"{x:.4f}"),
        flush=True,
    )

    # --- Also re-evaluate runs/v2-baselines scores on updated data/v2/ms_days (with cx_72h) ---
    v2_days = read_gcs_parquet(client, "data/v2/ms_days/")
    scores = read_gcs_parquet(client, "runs/v2-baselines/scores/baselines/")
    refs = [("baseline_xgb", "current", -1), ("baseline_lr", "current", -1)]
    for stage in ("s0", "s1"):
        res = evaluate(v2_days, scores, stage=stage, n_boot=500, seed=0, ref_conditions=refs)
        with tempfile.TemporaryDirectory() as tmp:
            paths = write_outputs(res, tmp)
            for p in paths:
                with open(p, "rb") as f:
                    write_gcs_bytes(client, f"runs/v2-baselines/results_cx72h/{stage}/{p.name}", f.read())
        p = res["paired"]
        p_same = p[
            (p["subset"] == "primary")
            & (
                ((p["condition"] == "baseline_xgb") & (p["ref_condition"] == "baseline_xgb") & (p["variant"] == "history"))
                | ((p["condition"] == "baseline_lr") & (p["ref_condition"] == "baseline_lr") & (p["variant"] == "history"))
            )
        ]
        print(f"\n=== STAGE {stage} PRIMARY (data/v2/ms_days cx_72h=False, full-cohort OOF) ===", flush=True)
        print(
            p_same[["subset", "condition", "group", "n_rows", "n_pos", "auroc_ref", "auroc", "diff", "diff_lo", "diff_hi", "share_boot_gt0"]]
            .to_string(index=False, float_format=lambda x: f"{x:.4f}"),
            flush=True,
        )

    print(f"\nALL_PRIMARY_DONE in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
