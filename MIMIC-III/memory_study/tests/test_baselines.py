"""Tests for memstudy.baselines on synthetic data only."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from memstudy.baselines import cross_fit, make_folds, run_all
from memstudy.evaluate import SCORE_COLUMNS, evaluate, select_stage_rows, weighted_auroc

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
FEATURE_SETS = {"informative": ["f_inf", "f_noise1"], "noise": ["f_noise1", "f_noise2"]}


def make_features(rows: pd.DataFrame, latent: pd.Series, seed: int = 0) -> pd.DataFrame:
    """One informative feature (latent + noise) and two noise features, with NaNs."""
    rng = np.random.default_rng(seed)
    n = len(rows)
    f = rows[["hadm_id", "subject_id", "day_index"]].copy()
    f["f_inf"] = latent.to_numpy() + 0.3 * rng.normal(size=n)
    f["f_noise1"] = rng.normal(size=n)
    f["f_noise2"] = rng.exponential(size=n)
    for col in ("f_inf", "f_noise1", "f_noise2"):
        f.loc[rng.random(n) < 0.1, col] = np.nan
    return f


@pytest.fixture(scope="module")
def data(population):
    rows, latent = population
    return rows, make_features(rows, latent)


def _auroc(scores: pd.DataFrame, rows: pd.DataFrame, stage: str = "s1") -> float:
    sel = select_stage_rows(rows, stage)
    j = sel.merge(scores, on=["hadm_id", "day_index"], how="inner")
    assert len(j) == len(sel)
    return weighted_auroc(j["y"], j["score"], j["w"])


@pytest.mark.parametrize("model", ["lr", "xgb"])
def test_cross_fit_one_oof_score_per_scored_row(data, model):
    rows, feats = data
    out = cross_fit(feats, rows, FEATURE_SETS["informative"], model=model, variant="informative")
    sel = select_stage_rows(rows, "s1")
    assert list(out.columns) == SCORE_COLUMNS
    assert len(out) == len(sel)
    assert not out.duplicated(["hadm_id", "day_index"]).any()
    keys = set(map(tuple, out[["hadm_id", "day_index"]].to_numpy()))
    assert keys == set(map(tuple, sel[["hadm_id", "day_index"]].to_numpy()))
    assert out["score"].between(0, 1).all() and out["score"].notna().all()
    assert (out["condition"] == f"baseline_{model}").all()
    assert (out["variant"] == "informative").all()
    assert (out["budget"] == -1).all() and (out["prompt_tokens"] == 0).all()
    assert not out["truncated"].any()


@pytest.mark.parametrize("model", ["lr", "xgb"])
def test_informative_feature_gives_high_auroc(data, model):
    rows, feats = data
    out = cross_fit(feats, rows, FEATURE_SETS["informative"], model=model)
    assert _auroc(out, rows) > 0.7


@pytest.mark.parametrize("stage", ["s0", "s1"])
def test_folds_group_subjects(data, stage):
    rows, _ = data
    sel = select_stage_rows(rows, stage)
    fold = make_folds(sel, n_folds=5, seed=0)
    assert set(fold) == set(range(5))
    assert (sel.groupby(fold)["y"].sum() > 0).all()
    folds_per_subject = pd.Series(fold).groupby(sel["subject_id"].to_numpy()).nunique()
    assert (folds_per_subject == 1).all()
    for k in range(5):
        test_subj = set(sel.loc[fold == k, "subject_id"])
        train_subj = set(sel.loc[fold != k, "subject_id"])
        assert not test_subj & train_subj
    np.testing.assert_array_equal(fold, make_folds(sel, n_folds=5, seed=0))


def test_predictions_are_out_of_fold(make_pop):
    """Row-unique noise features let XGBoost memorise y; OOF scores must stay near 0.5."""
    rows, _ = make_pop(n_subjects=200, seed=3)
    rng = np.random.default_rng(0)
    feats = rows[["hadm_id", "subject_id", "day_index"]].copy()
    for i in range(5):
        feats[f"z{i}"] = rng.normal(size=len(rows))
    cols = [f"z{i}" for i in range(5)]
    out = cross_fit(feats, rows, cols, model="xgb")
    assert abs(_auroc(out, rows) - 0.5) < 0.08


def test_stage0_and_missing_feature_rows(data):
    rows, feats = data
    sel0 = select_stage_rows(rows, "s0")
    # Drop feature records for some stage-0 rows: they must still be scored.
    dropped = feats.merge(sel0[["hadm_id", "day_index"]].head(20), how="left", indicator=True)
    feats_partial = feats[(dropped["_merge"] == "left_only").to_numpy()]
    out = cross_fit(feats_partial, rows, FEATURE_SETS["informative"], model="lr", stage="s0")
    assert len(out) == len(sel0)
    assert out["score"].notna().all()


def test_cross_fit_is_deterministic(data):
    rows, feats = data
    a = cross_fit(feats, rows, FEATURE_SETS["noise"], model="xgb", seed=1)
    b = cross_fit(feats, rows, FEATURE_SETS["noise"], model="xgb", seed=1)
    pd.testing.assert_frame_equal(a, b)


def test_cross_fit_rejects_bad_columns(data):
    rows, feats = data
    with pytest.raises(ValueError):
        cross_fit(feats, rows, ["subject_id"])
    with pytest.raises(ValueError):
        cross_fit(feats, rows, ["not_a_column"])
    with pytest.raises(ValueError):
        cross_fit(feats, rows, ["f_inf"], model="rf")


def test_run_all_and_evaluate(data):
    rows, feats = data
    out = run_all(feats, rows, FEATURE_SETS, stage="s1")
    n = len(select_stage_rows(rows, "s1"))
    assert len(out) == 4 * n
    combos = set(map(tuple, out[["condition", "variant"]].drop_duplicates().to_numpy()))
    assert combos == {
        ("baseline_lr", "informative"), ("baseline_lr", "noise"),
        ("baseline_xgb", "informative"), ("baseline_xgb", "noise"),
    }
    m = evaluate(rows, out, n_boot=50)["metrics"].query("group == 'all'").set_index(
        ["condition", "variant"]
    )
    assert m.loc[("baseline_lr", "informative"), "auroc"] > 0.7
    assert abs(m.loc[("baseline_lr", "noise"), "auroc"] - 0.5) < 0.1


def test_cli_end_to_end(tmp_path, data):
    rows, feats = data
    rows.to_parquet(tmp_path / "rows.parquet")
    feats.to_parquet(tmp_path / "features.parquet")
    (tmp_path / "sets.json").write_text(json.dumps({"informative": FEATURE_SETS["informative"]}))
    out = tmp_path / "scores_baselines.parquet"
    proc = subprocess.run(
        [sys.executable, "-m", "memstudy.baselines",
         "--features", str(tmp_path / "features.parquet"),
         "--rows", str(tmp_path / "rows.parquet"), "--stage", "s0",
         "--feature-sets", str(tmp_path / "sets.json"), "--out", str(out)],
        cwd=PACKAGE_ROOT, capture_output=True, text=True, timeout=600,
    )
    assert proc.returncode == 0, proc.stderr
    scores = pd.read_parquet(out)
    assert len(scores) == 2 * len(select_stage_rows(rows, "s0"))
    assert proc.stdout.count("fold ") == 5
    assert "baseline_xgb variant=informative" in proc.stdout
    for hid in rows["hadm_id"].unique():
        assert str(hid) not in proc.stdout


def test_nori_model_is_cross_fitted_like_the_others(data, monkeypatch):
    """The optional Nori model uses the same folds and row set; a stand-in replaces the package."""
    import types

    calls = []

    class FakeNori:
        def __init__(self, model=None):
            self.model = model

        def fit(self, x, y):
            assert y.dtype == float and set(np.unique(y)) <= {0.0, 1.0}
            self.x, self.y = x, y
            calls.append(len(y))
            return self

        def predict(self, x):
            # nearest-mean stand-in on the first column; NaN rows get the base rate
            col = np.nan_to_num(x[:, 0], nan=float(np.nanmean(self.x[:, 0])))
            return 1.0 / (1.0 + np.exp(-col))

    monkeypatch.setitem(sys.modules, "synthefy_nori", types.SimpleNamespace(NoriRegressor=FakeNori))
    rows, feats = data
    cols = ["f_inf", "f_noise1", "f_noise2"]
    out = cross_fit(feats, rows, cols, model="nori-6m", stage="s1", variant="history")
    ref = cross_fit(feats, rows, cols, model="xgb", stage="s1", variant="history")
    assert list(out.columns) == SCORE_COLUMNS
    assert set(out["condition"]) == {"baseline_nori_6m"} and set(out["variant"]) == {"history"}
    assert (out[["hadm_id", "day_index"]].to_numpy() == ref[["hadm_id", "day_index"]].to_numpy()).all()
    assert out["score"].notna().all() and len(calls) == 5
    assert _auroc(out, rows) > 0.75
    with pytest.raises(ValueError):
        cross_fit(feats, rows, cols, model="nori", stage="s1")
