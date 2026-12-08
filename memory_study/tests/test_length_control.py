"""Tests for memstudy.length_control on synthetic data only."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from memstudy.evaluate import ID_COLUMNS
from memstudy.length_control import length_control, residualize


def make_data(seed: int = 0, n_adm: int = 300):
    rng = np.random.default_rng(seed)
    rows = []
    for h in range(n_adm):
        for d in range(2, 2 + int(rng.integers(1, 5))):
            rows.append({"hadm_id": 1000 + h, "subject_id": 500 + h // 2, "day_index": d,
                         "y": int(rng.random() < 0.25), "scored": True, "in_stage0": True,
                         "w_s0": float(rng.uniform(0.5, 3.0)), "cx_72h": bool(rng.random() < 0.3)})
    rows = pd.DataFrame(rows)
    n = len(rows)
    y = rows["y"].to_numpy()
    base = y * 1.0 + rng.normal(size=n)
    tok0 = rng.integers(200, 2000, size=n)
    added = rng.integers(100, 8000, size=n)          # independent of y
    conds = {
        ("no_memory", -1): (base, tok0),
        # adds text that only pushes the score up with length
        ("pure_length", 4000): (base + 1.5 * np.log(tok0 + added) + rng.normal(scale=0.2, size=n), tok0 + added),
        # adds text that carries real information about the outcome
        ("informative", 4000): (base + 1.5 * y + rng.normal(scale=0.2, size=n), tok0 + added),
    }
    sc = []
    for (c, b), (s, t) in conds.items():
        df = rows[["hadm_id", "day_index"]].copy()
        df["condition"], df["variant"], df["budget"] = c, "both", b
        df["score"], df["prompt_tokens"], df["truncated"] = s, t, False
        sc.append(df)
    return rows, pd.concat(sc, ignore_index=True)


def test_residualize_removes_the_linear_length_relation():
    rng = np.random.default_rng(1)
    t = rng.integers(50, 9000, size=500).astype(float)
    w = rng.uniform(0.1, 4.0, size=500)
    s = 2.0 * np.log(t) + rng.normal(size=500)
    r = residualize(s, t, w)
    x = np.log(t)
    cov = (w * (x - (w * x).sum() / w.sum()) * r).sum()
    assert abs(cov) < 1e-6
    assert abs((w * r).sum()) < 1e-6


def test_length_only_text_is_separated_from_informative_text():
    rows, sc = make_data()
    out = length_control(rows, sc, n_boot=200, seed=0)
    assert not (ID_COLUMNS & set(out.columns))
    assert set(out["subset"]) == {"primary", "all"}
    a = out[out["subset"] == "all"].set_index("condition")
    # length-only text: lower AUROC than the reference, recovered once length is removed
    assert a.loc["pure_length", "auroc"] < a.loc["no_memory", "auroc"] - 0.02
    assert a.loc["pure_length", "resid_diff"] == pytest.approx(0.0, abs=0.03)
    assert a.loc["pure_length", "auroc_shift"] == pytest.approx(0.5, abs=0.06)
    assert a.loc["pure_length", "shift_gap_lo"] < 0 < a.loc["pure_length", "shift_gap_hi"]
    assert a.loc["pure_length", "spearman_shift_added_tokens"] > 0.7
    assert a.loc["pure_length", "share_shorter_than_ref"] == 0.0
    assert a.loc["pure_length", "resid_gain"] == pytest.approx(
        a.loc["pure_length", "auroc_resid"] - a.loc["pure_length", "auroc"], abs=1e-12)
    assert a.loc["pure_length", "resid_gain_lo"] > 0
    # informative text: the shift itself predicts the outcome
    assert a.loc["informative", "auroc_shift"] > 0.95
    assert a.loc["informative", "shift_gap_lo"] > 1.0
    assert a.loc["informative", "resid_diff_lo"] > 0
    # prompt length is unrelated to the outcome by construction
    assert a.loc["no_memory", "auroc_tokens"] == pytest.approx(0.5, abs=0.07)
    # the reference has no shift columns and the primary subset is smaller
    assert np.isnan(a.loc["no_memory", "auroc_shift"])
    p = out[out["subset"] == "primary"].set_index("condition")
    assert p.loc["no_memory", "n_rows"] < a.loc["no_memory", "n_rows"]


def test_missing_reference_is_an_error():
    rows, sc = make_data(n_adm=30)
    with pytest.raises(ValueError):
        length_control(rows, sc[sc["condition"] != "no_memory"], n_boot=0)
