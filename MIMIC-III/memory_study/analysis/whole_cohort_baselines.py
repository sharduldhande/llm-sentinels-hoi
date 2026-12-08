"""Full-cohort B_v2_workup_naive 5-fold OOF XGBoost/LR baselines evaluated on data/v2 S0 & S1.

Writes full-cohort OOF
baseline scores in memstudy.evaluate format to:
    runs/v2-baselines/scores/baselines/part-0.parquet
and writes aggregate evaluation tables for stage s0 and s1 to:
    runs/v2-baselines/results/{s0,s1}/
Prints aggregates only.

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
            # Vectorized expanding mean and first non-null
            valid = s.notna().astype(float)
            csum = s.fillna(0.0).groupby(out["hadm_id"], sort=False).cumsum()
            ccnt = valid.groupby(out["hadm_id"], sort=False).cumsum()
            hcols[f"h_{n}_mean"] = np.where(ccnt > 0, csum / np.maximum(ccnt, 1.0), np.nan)
            first_obs = s.groupby(out["hadm_id"], sort=False).transform("first")
            hcols[f"h_{n}_change"] = s - first_obs
    for d in DEVICES:
        hcols[f"h_dev_{d}_days"] = g[f"dev_{d}"].cumsum()
        v = out[f"dev_{d}"].to_numpy()
        # Vectorized consecutive device days within each admission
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

    feats = days_b[["hadm_id", "subject_id", "day_index", "y_v2"]].merge(
        full.rename(columns={"hosp_day": "day_index"}), on=["hadm_id", "day_index"], how="left"
    )
    a = adm[["hadm_id", "age", "gender"]].copy()
    a["male"] = (a["gender"] == "M").astype(float)
    feats = feats.merge(a[["hadm_id", "age", "male"]], on="hadm_id", how="left")
    feats["hospital_day"] = feats["day_index"].astype(float)

    base = ["hospital_day", "age", "male"]
    current = base + value_cols + zero_cols
    history = current + list(hcols.keys())
    current = [c for c in current if c in feats]
    history = [c for c in history if c in feats]
    print(
        f"features built in {time.time() - t0:.1f}s: rows={len(feats)} pos={int(feats['y_v2'].sum())} "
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


def main() -> None:
    t0 = time.time()
    client = None  # local files (see read_gcs_parquet)
    adm = read_gcs_parquet(client, "data/v2_full/ms_v2_full_adm/")
    abl = read_gcs_parquet(client, "data/v2_full/ms_v2_ablation_days/")
    ev = read_gcs_parquet(client, "data/v2_full/ms_v2_full_events/")
    days_b = abl[abl["in_v2_workup_naive"].astype(bool)].reset_index(drop=True)
    print(f"loaded B_v2_workup_naive: days={len(days_b)} pos={int(days_b['y_v2'].sum())}", flush=True)

    feats, sets = build_full_features(adm, days_b, ev)
    del ev, abl

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    fold = np.full(len(feats), -1, dtype=np.int64)
    for k, (_, te) in enumerate(sgkf.split(np.zeros(len(feats)), feats["y_v2"], feats["subject_id"])):
        fold[te] = k

    # Load data/v2 sampled days so we save OOF scores for all scored Stage 1 (and nested Stage 0) rows
    v2_days = read_gcs_parquet(client, "data/v2/ms_days/")
    scored_keys = v2_days.loc[v2_days["scored"].astype(bool), ["hadm_id", "day_index"]].drop_duplicates()

    score_parts = []
    for variant, cols in sets.items():
        for model in ("lr", "xgb"):
            tm = time.time()
            oof = fit_oof(feats, cols, model, fold, seed=0)
            df_all = feats[["hadm_id", "day_index"]].copy()
            df_all["score"] = oof
            sub = scored_keys.merge(df_all, on=["hadm_id", "day_index"], how="left")
            if sub["score"].isna().any():
                raise RuntimeError(f"missing OOF scores for {model}/{variant}: {int(sub['score'].isna().sum())}")
            sub["condition"] = f"baseline_{model}"
            sub["variant"] = variant
            sub["budget"] = np.int64(-1)
            sub["prompt_tokens"] = np.int64(0)
            sub["truncated"] = False
            score_parts.append(sub)
            print(f"fit full-cohort {model}/{variant} in {time.time() - tm:.1f}s", flush=True)

    scores = pd.concat(score_parts, ignore_index=True)[
        ["hadm_id", "day_index", "condition", "variant", "budget", "score", "prompt_tokens", "truncated"]
    ]
    write_gcs_parquet(client, "runs/v2-baselines/scores/baselines/part-0.parquet", scores)
    print(f"wrote {len(scores)} full-cohort OOF baseline score rows to GCS", flush=True)

    # Evaluate using our updated memstudy.evaluate on both s0 and s1
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # memory_study/
    from memstudy.evaluate import evaluate, write_outputs

    refs = [("baseline_xgb", "current", -1), ("baseline_lr", "current", -1)]
    for stage in ("s0", "s1"):
        res = evaluate(v2_days, scores, stage=stage, n_boot=500, seed=0, ref_conditions=refs)
        with tempfile.TemporaryDirectory() as tmp:
            paths = write_outputs(res, tmp)
            for p in paths:
                with open(p, "rb") as f:
                    write_gcs_bytes(client, f"runs/v2-baselines/results/{stage}/{p.name}", f.read())
        print(f"\n=== STAGE {stage} METRICS (full-cohort OOF baselines on data/v2) ===", flush=True)
        m = res["metrics"]
        print(
            m[["condition", "variant", "group", "n_rows", "n_pos", "auroc", "auroc_lo", "auroc_hi", "auprc"]]
            .to_string(index=False, float_format=lambda x: f"{x:.4f}"),
            flush=True,
        )
        print(f"\n=== STAGE {stage} PAIRED (history vs current, full-cohort OOF) ===", flush=True)
        p = res["paired"]
        p_same = p[
            ((p["condition"] == "baseline_xgb") & (p["ref_condition"] == "baseline_xgb") & (p["variant"] == "history"))
            | ((p["condition"] == "baseline_lr") & (p["ref_condition"] == "baseline_lr") & (p["variant"] == "history"))
        ]
        print(
            p_same[["condition", "group", "n_rows", "n_pos", "auroc", "auroc_ref", "diff", "diff_lo", "diff_hi", "share_boot_gt0"]]
            .to_string(index=False, float_format=lambda x: f"{x:.4f}"),
            flush=True,
        )
        print(f"\n=== STAGE {stage} DIAGNOSTICS ===", flush=True)
        d = res["diagnostics"]
        print(
            d[["condition", "variant", "n_rows", "n_distinct_scores", "share_at_mode", "brier_w"]]
            .to_string(index=False, float_format=lambda x: f"{x:.4f}"),
            flush=True,
        )
    print(f"\nALL_DONE in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
