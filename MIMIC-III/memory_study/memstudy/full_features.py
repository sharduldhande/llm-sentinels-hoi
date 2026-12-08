"""Full-cohort patient-day features for the tabular models (XGBoost, Nori, TabPFN).

``build_full_features`` and the column lists are copied unchanged from the script that produced
the stored full-cohort XGBoost/LR scores (``runs/v2-baselines/scores/baselines``, Nov 28, 2026),
so every tabular model in the comparison sees the same features. ``full_folds`` reproduces that
script's patient-grouped folds (StratifiedGroupKFold, 5 splits, shuffle, seed 0, on y_v2).
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

VITALS = ["heart_rate", "resp_rate", "spo2", "temp_c", "sbp", "map"]
LABS = [
    "wbc", "neutrophils_pct", "bands_pct", "hemoglobin", "platelets", "creatinine",
    "bun", "sodium", "potassium", "bicarbonate", "glucose", "lactate", "bilirubin",
    "inr", "albumin", "crp",
]
DEVICES = ["central_line", "mech_vent", "urinary_catheter"]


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


def full_folds(feats: pd.DataFrame, n_folds: int = 5, seed: int = 0) -> np.ndarray:
    """Fold index per row of ``feats`` (same split as the stored full-cohort baselines)."""
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold = np.full(len(feats), -1, dtype=np.int64)
    for k, (_, te) in enumerate(sgkf.split(np.zeros(len(feats)), feats["y_v2"], feats["subject_id"])):
        fold[te] = k
    return fold
