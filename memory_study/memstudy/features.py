"""Tabular features for the trained baselines, from ``ms_events`` and ``ms_sample_adm``.

Two feature sets, matching stage 0 (see README.md):

* ``current``: the most recent day only (block ``n``) plus hospital day, age and sex.
* ``history``: ``current`` plus summaries of blocks ``1..n`` (max/min/mean, change since the
  first value, days with each device, antibiotic and culture counts).

Only blocks with ``hosp_day <= day_index`` are used, the same visibility rule as the prompts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .render import LABS, VITALS

DEVICE_NAMES = ["central_line", "mech_vent", "urinary_catheter"]


def _consecutive(s: pd.Series) -> pd.Series:
    """Length of the current run of days with the device present, per day."""
    out, run = [], 0
    for v in s:
        run = run + 1 if v > 0 else 0
        out.append(float(run))
    return pd.Series(out, index=s.index)


def daily_wide(events: pd.DataFrame, days: pd.DataFrame) -> pd.DataFrame:
    """One row per (hadm_id, hosp_day) for hosp_day 1..max cutoff day of each admission."""
    last_day = days.groupby("hadm_id")["day_index"].max()
    grid = pd.DataFrame([(h, d) for h, m in last_day.items() for d in range(1, int(m) + 1)],
                        columns=["hadm_id", "hosp_day"])
    ev = events[events["hadm_id"].isin(last_day.index)]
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
    cult = ev[ev["kind"] == "culture"].groupby(["hadm_id", "hosp_day"]).size().rename("cultures")
    cols += [abx.to_frame(), cult.to_frame()]
    wide = pd.concat(cols, axis=1).reset_index()
    out = grid.merge(wide, on=["hadm_id", "hosp_day"], how="left")
    for c in [f"dev_{d}" for d in DEVICE_NAMES] + ["abx_starts", "cultures"]:
        if c not in out:
            out[c] = np.nan
        out[c] = out[c].fillna(0.0)
    return out.sort_values(["hadm_id", "hosp_day"]).reset_index(drop=True)


def build_features(events: pd.DataFrame, days: pd.DataFrame, adm: pd.DataFrame
                   ) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Features for every row of ``days``; returns (features, feature_sets)."""
    wide = daily_wide(events, days)
    value_cols = [c for c in wide.columns if c.endswith(("_min", "_max", "_last"))]
    g = wide.groupby("hadm_id", sort=False)
    hist = pd.DataFrame({"hadm_id": wide["hadm_id"], "hosp_day": wide["hosp_day"]})
    names = [n for n, *_ in VITALS] + [n for n, *_ in LABS]
    for n in names:
        if f"{n}_max" in wide:
            hist[f"h_{n}_max"] = g[f"{n}_max"].cummax()
            hist[f"h_{n}_min"] = g[f"{n}_min"].cummin()
        if f"{n}_last" in wide:
            first = g[f"{n}_last"].transform(lambda s: s.ffill().bfill().iloc[0] if s.notna().any() else np.nan)
            hist[f"h_{n}_change"] = wide[f"{n}_last"] - first
            hist[f"h_{n}_mean"] = g[f"{n}_last"].transform(lambda s: s.expanding().mean())
    for d in DEVICE_NAMES:
        hist[f"h_dev_{d}_days"] = g[f"dev_{d}"].cumsum()
        hist[f"h_dev_{d}_consecutive"] = g[f"dev_{d}"].transform(_consecutive)
    hist["h_abx_starts"] = g["abx_starts"].cumsum()
    hist["h_cultures"] = g["cultures"].cumsum()
    feats = days[["hadm_id", "subject_id", "day_index"]].merge(
        wide.rename(columns={"hosp_day": "day_index"}), on=["hadm_id", "day_index"], how="left"
    ).merge(hist.rename(columns={"hosp_day": "day_index"}), on=["hadm_id", "day_index"], how="left")
    a = adm[["hadm_id", "age", "gender"]].copy()
    a["male"] = (a["gender"] == "M").astype(float)
    feats = feats.merge(a[["hadm_id", "age", "male"]], on="hadm_id", how="left")
    feats["hospital_day"] = feats["day_index"].astype(float)
    base = ["hospital_day", "age", "male"]
    current = base + value_cols + [f"dev_{d}" for d in DEVICE_NAMES] + ["abx_starts", "cultures"]
    history = current + [c for c in hist.columns if c.startswith("h_")]
    current = [c for c in current if c in feats]
    history = [c for c in history if c in feats]
    return feats, {"current": current, "history": history}
