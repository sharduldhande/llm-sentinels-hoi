"""Tests for the CART surrogate trees (synthetic data only)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from memstudy import cart_surrogate as C
from memstudy import prompt as P


def _prompt(history: list[str], today: str, day: int = 4) -> str:
    return P.assemble("Patient: 70-year-old man, emergency admission.", history,
                      P.EARLIER_LABEL if history else None, today, day)


def test_split_prompt_separates_history_and_today():
    text = _prompt(["=== Hospital day 1 ===\nFebrile overnight, pus at line site."],
                   "=== Hospital day 4 ===\nAfebrile. Sepsis ruled out.")
    hist, today = C.split_prompt(text)
    assert "Febrile overnight" in hist and P.EARLIER_LABEL in hist
    assert today.startswith("=== Hospital day 4") and P.QUESTION not in today
    assert "Hospital day 4" not in hist


def test_split_prompt_no_history_is_empty():
    hist, today = C.split_prompt(_prompt([], "Stable."))
    assert hist == "" and today == "Stable."


def test_keyword_flags_by_section():
    df = pd.DataFrame({
        "hadm_id": [1, 2], "day_index": [3, 3], "prompt_tokens": [100, 200],
        "user_text": [_prompt(["Fever to 39, new infiltrate."], "Afebrile, comfortable."),
                      _prompt([], "Spiked a fever; pan-cultured. Purulent drainage.")],
    })
    f = C.prompt_features(df)
    assert f.loc[0, "hist_kw_fever"] == 1 and f.loc[0, "today_kw_fever"] == 0  # 'afebrile' is not fever
    assert f.loc[0, "hist_kw_pneumonia"] == 1
    assert f.loc[1, "today_kw_fever"] == 1 and f.loc[1, "today_kw_culture_word"] == 1
    assert f.loc[1, "today_kw_wound"] == 1 and f.loc[1, "history_words"] == 0
    assert list(f["prompt_tokens"]) == [100.0, 200.0]


def _synthetic(n_subj=150, seed=0):
    rng = np.random.default_rng(seed)
    subj = np.repeat(np.arange(n_subj), 4)
    n = len(subj)
    X = pd.DataFrame({"wbc_max": rng.normal(10, 3, n), "prompt_tokens": rng.uniform(500, 8000, n),
                      "noise": rng.normal(size=n)})
    X.loc[rng.random(n) < 0.1, "wbc_max"] = np.nan
    y = (rng.random(n) < 1 / (1 + np.exp(-(np.nan_to_num(X["wbc_max"], nan=10) - 14)))).astype(int)
    score = 0.0004 * X["prompt_tokens"].to_numpy() + 0.1 * rng.normal(size=n)  # driven by length only
    w = rng.uniform(1, 20, n)
    return X, score, y, w, subj


def test_surrogate_finds_the_driver_and_is_faithful():
    X, score, y, w, subj = _synthetic()
    s = C.fit_surrogate("llm", X, score, y, w, subj, depth=3, min_leaf=20)
    assert s.importance.iloc[0]["feature"] == "prompt_tokens"
    assert s.fidelity["cv_r2"] > 0.8 and s.fidelity["cv_spearman"] > 0.9
    assert s.nodes.iloc[0]["split"].startswith("prompt_tokens <=")
    C.check_min_leaf(s.nodes, 20)
    leaves = s.nodes[s.nodes["is_leaf"]]
    assert leaves["n_rows"].sum() == len(y)


def test_outcome_tree_uses_the_real_signal():
    X, _, y, w, subj = _synthetic(n_subj=400)
    s = C.fit_surrogate("outcome", X, y.astype(float), y, w, subj, depth=2, min_leaf=20)
    assert s.importance.iloc[0]["feature"] == "wbc_max"


def test_folds_keep_patients_together():
    _, _, y, _, subj = _synthetic()
    f = C.folds(y, subj)
    assert (pd.Series(f).groupby(subj).nunique() == 1).all()
    assert set(f) == set(range(5))


def test_held_out_prediction_differs_from_in_sample_fit():
    X, score, y, w, subj = _synthetic()
    s = C.fit_surrogate("llm", X, score, y, w, subj, depth=5, min_leaf=20)
    assert s.fidelity["cv_r2"] <= s.fidelity["insample_r2"] + 1e-9


def test_non_finite_target_is_rejected():
    X, score, y, w, subj = _synthetic()
    score = score.copy()
    score[0] = np.nan
    with pytest.raises(ValueError):
        C.fit_surrogate("bad", X, score, y, w, subj)


def test_depth_sweep_shape():
    X, score, y, w, subj = _synthetic()
    d = C.depth_sweep("llm", X, score, y, w, subj, depths=(1, 3))
    assert list(d["depth"]) == [1, 3] and d["cv_r2"].iloc[1] >= d["cv_r2"].iloc[0] - 0.05


def test_missing_values_split_and_leaf_size_hold():
    rng = np.random.default_rng(1)
    n = 600
    subj = np.repeat(np.arange(150), 4)
    lab = rng.normal(size=n)
    lab[rng.random(n) < 0.3] = np.nan
    score = np.where(np.isnan(lab), 2.0, 0.0) + 0.05 * rng.normal(size=n)  # driven by "not measured"
    X = pd.DataFrame({"lab": lab, "noise": rng.normal(size=n)})
    y = (rng.random(n) < 0.1).astype(int)
    s = C.fit_surrogate("llm", X, score, y, rng.uniform(1, 30, n), subj, depth=3, min_leaf=20)
    assert s.nodes.iloc[0]["split"] == "lab not measured"
    assert (s.nodes.loc[s.nodes["is_leaf"], "n_rows"] >= 20).all()


def test_split_stability_finds_a_stable_driver():
    X, score, y, w, subj = _synthetic()
    st = C.split_stability("llm", X, score, w, subj, n_boot=30)
    assert st.iloc[0]["feature"] == "prompt_tokens" and st.iloc[0]["share_first_split"] > 0.9
    assert (st["share_used"] >= st["share_first_split"]).all()
