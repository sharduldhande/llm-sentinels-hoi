"""Tests for memstudy.evaluate on synthetic data only."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from memstudy.evaluate import (
    GROUPS,
    ClusterBootstrap,
    day_group,
    day_groups,
    evaluate,
    load_scores,
    select_stage_rows,
    weighted_auprc,
    weighted_auroc,
    write_outputs,
)

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
NM = ("no_memory", "both", -1)
FH = ("full_history", "both", -1)
RW4K = ("recent_window", "both", 4000)
NOISE1K = ("recent_window", "both", 1000)
CONST = ("constant", "both", 2000)


def brute_force_auroc(y, s, w) -> float:
    y, s, w = map(np.asarray, (y, s, w))
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    num = 0.0
    for i in pos:
        for j in neg:
            num += w[i] * w[j] * ((s[i] > s[j]) + 0.5 * (s[i] == s[j]))
    den = w[pos].sum() * w[neg].sum()
    return num / den if den > 0 else float("nan")


# ---------------------------------------------------------------------------
# weighted_auroc / weighted_auprc / day_group
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(5))
def test_weighted_auroc_matches_sklearn_with_ties(seed):
    rng = np.random.default_rng(seed)
    n = 2000
    y = (rng.random(n) < 0.2).astype(int)
    s = np.round(rng.normal(size=n) + y, 1)  # heavy ties
    w = rng.uniform(0.1, 5.0, size=n)
    assert weighted_auroc(y, s, w) == pytest.approx(
        roc_auc_score(y, s, sample_weight=w), abs=1e-12
    )


@pytest.mark.parametrize("seed", range(5))
def test_unweighted_auroc_equals_sklearn(seed):
    rng = np.random.default_rng(100 + seed)
    y = (rng.random(1500) < 0.3).astype(int)
    s = rng.integers(0, 20, size=1500).astype(float) + y
    expected = roc_auc_score(y, s)
    assert weighted_auroc(y, s) == pytest.approx(expected, abs=1e-15)
    assert weighted_auroc(y, s, np.ones(len(y))) == pytest.approx(expected, abs=1e-15)


def test_weighted_auroc_matches_brute_force_small():
    rng = np.random.default_rng(7)
    checked = 0
    for _ in range(300):
        n = int(rng.integers(2, 13))
        y = rng.integers(0, 2, size=n)
        s = rng.integers(0, 4, size=n).astype(float)
        w = rng.choice([0.0, 0.5, 1.0, 3.0], size=n)
        expected = brute_force_auroc(y, s, w)
        got = weighted_auroc(y, s, w)
        if np.isnan(expected):
            assert np.isnan(got)
        else:
            assert got == pytest.approx(expected, abs=1e-12)
            checked += 1
    assert checked > 100


def test_weighted_auroc_empty_class_is_nan():
    assert np.isnan(weighted_auroc([1, 1, 1], [0.1, 0.2, 0.3], [1, 2, 3]))
    assert np.isnan(weighted_auroc([0, 0], [0.1, 0.2], [1, 1]))
    assert np.isnan(weighted_auroc([], [], []))
    assert np.isnan(weighted_auroc([1, 0, 0], [0.9, 0.1, 0.2], [0.0, 1, 1]))  # zero pos weight


def test_weighted_auroc_rejects_bad_input():
    with pytest.raises(ValueError):
        weighted_auroc([0, 1], [0.1, np.nan], [1, 1])
    with pytest.raises(ValueError):
        weighted_auroc([0, 2], [0.1, 0.2], [1, 1])
    with pytest.raises(ValueError):
        weighted_auroc([0, 1], [0.1, 0.2], [1, -1])
    with pytest.raises(ValueError):
        weighted_auroc([0, 1, 1], [0.1, 0.2], [1, 1])


def test_reweighted_negative_subsample_recovers_full_auroc():
    """Sampling negatives at p and weighting them 1/p recovers population metrics."""
    rng = np.random.default_rng(11)
    n = 200_000
    y = (rng.random(n) < 0.05).astype(int)
    s = np.round(0.9 * y + rng.normal(size=n), 2)
    full_auc = weighted_auroc(y, s)
    full_ap = weighted_auprc(y, s)

    p_neg, p_pos = 0.08, 0.6
    p = np.where(y == 1, p_pos, p_neg)
    keep = rng.random(n) < p
    w = 1.0 / p[keep]
    sub_auc = weighted_auroc(y[keep], s[keep], w)
    sub_ap = weighted_auprc(y[keep], s[keep], w)
    naive_ap = weighted_auprc(y[keep], s[keep])

    assert abs(sub_auc - full_auc) < 0.015
    assert abs(sub_ap - full_ap) < 0.02
    assert naive_ap - full_ap > 0.1  # unweighted AP is badly inflated; weighting fixes it


def test_weighted_auprc_matches_sklearn_and_nan_without_positives():
    rng = np.random.default_rng(3)
    y = (rng.random(500) < 0.2).astype(int)
    s = np.round(rng.normal(size=500) + y, 1)
    w = rng.uniform(0.5, 3.0, size=500)
    assert weighted_auprc(y, s, w) == pytest.approx(
        average_precision_score(y, s, sample_weight=w), abs=1e-12
    )
    assert np.isnan(weighted_auprc([0, 0, 0], [0.1, 0.2, 0.3], [1, 1, 1]))


@pytest.mark.parametrize(
    "day,label",
    [(1, "1"), (2, "2-3"), (3, "2-3"), (4, "4-7"), (7, "4-7"), (8, "8-14"),
     (14, "8-14"), (15, "15+"), (90, "15+")],
)
def test_day_group(day, label):
    assert day_group(day) == label
    assert day_groups([day])[0] == label


def test_day_group_rejects_day_zero():
    with pytest.raises(ValueError):
        day_group(0)
    with pytest.raises(ValueError):
        day_groups([3, 0])


# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------


def test_cluster_bootstrap_equals_explicit_resampling():
    rng = np.random.default_rng(5)
    n = 400
    subj = rng.integers(0, 60, size=n)
    y = (rng.random(n) < 0.3).astype(int)
    s = np.round(rng.normal(size=n) + y, 1)
    w = rng.uniform(0.5, 2.0, size=n)
    boot = ClusterBootstrap(subj, n_boot=25, seed=1, chunk=7)
    draws = boot.auroc(np.arange(n), y, s, w)
    uniq = np.unique(subj)
    for b in range(25):
        # Rebuild the resampled dataset by literally duplicating each drawn subject's rows.
        idx = np.concatenate(
            [np.repeat(np.flatnonzero(subj == u), int(c)) for u, c in zip(uniq, boot.counts[b])]
        )
        assert draws[b] == pytest.approx(weighted_auroc(y[idx], s[idx], w[idx]), abs=1e-12)
    assert boot.counts.sum(axis=1) == pytest.approx(np.full(25, len(uniq)))


# ---------------------------------------------------------------------------
# evaluate()
# ---------------------------------------------------------------------------


def make_scores(rows: pd.DataFrame, latent: pd.Series, seed: int = 0) -> pd.DataFrame:
    """Five keys: noise floor, informative ceiling, partial, noise and constant.

    Scores are also produced for some unscored rows (they must be ignored) and one key
    has a few NaN scores.
    """
    rng = np.random.default_rng(seed)
    keep = rows["scored"].to_numpy() | (rng.random(len(rows)) < 0.05)
    r = rows.loc[keep, ["hadm_id", "day_index"]].reset_index(drop=True)
    lat = latent.to_numpy()[keep]
    n = len(r)
    spec = {
        NM: rng.normal(size=n),
        FH: lat + 0.5 * rng.normal(size=n),
        RW4K: 0.5 * lat + rng.normal(size=n),
        NOISE1K: rng.normal(size=n),
        CONST: np.full(n, 0.5),
    }
    is_scored = rows["scored"].to_numpy()[keep]
    parts = []
    for (cond, var, budget), score in spec.items():
        part = r.copy()
        part["_scored"] = is_scored
        part["condition"], part["variant"], part["budget"] = cond, var, budget
        part["score"] = score
        part["prompt_tokens"] = 1000 if budget == 2000 else rng.integers(100, 5000, size=n)
        part["truncated"] = budget == 1000
        parts.append(part)
    out = pd.concat(parts, ignore_index=True)
    rw = out.index[(out["condition"] == "recent_window") & (out["budget"] == 4000) & out["_scored"]]
    out.loc[rw[:10], "score"] = np.nan
    return out.drop(columns="_scored")


@pytest.fixture(scope="module")
def synthetic(population):
    rows, latent = population
    scores = make_scores(rows, latent)
    result = evaluate(rows, scores, stage="s1", n_boot=300, seed=0)
    return rows, scores, result


def _row(df: pd.DataFrame, key, **extra) -> pd.Series:
    m = (df["condition"] == key[0]) & (df["variant"] == key[1]) & (df["budget"] == key[2])
    for col, val in extra.items():
        m &= df[col] == val
    assert m.sum() == 1, (key, extra)
    return df.loc[m].iloc[0]


def test_evaluate_shapes(synthetic):
    rows, _, res = synthetic
    assert set(res) == {"metrics", "paired", "efficiency", "diagnostics", "length_tertiles"}
    n_keys = 5
    m = res["metrics"]
    assert len(m) == n_keys * len(GROUPS)
    assert set(m["group"]) == set(GROUPS)
    n_scored = int(rows["scored"].sum())
    assert (m.query("group == 'all' and budget != 4000")["n_rows"] == n_scored).all()
    assert _row(m, RW4K, group="all")["n_rows"] == n_scored - 10  # NaN scores excluded
    # Day groups partition the non-day-1 rows.
    per_key = m.query("group != 'all' and condition == 'no_memory'")["n_rows"].sum()
    n_day1 = int((rows["scored"] & (rows["day_index"] == 1)).sum())
    assert per_key == n_scored - n_day1
    # Each of the 2 references against the 4 other keys, across all GROUPS.
    assert len(res["paired"]) == 2 * (n_keys - 1) * len(GROUPS)
    assert set(res["paired"]["group"]) == set(GROUPS)
    assert len(res["efficiency"]) == 3  # budgets 4000, 1000, 2000
    assert len(res["diagnostics"]) == n_keys
    assert len(res["length_tertiles"]) == 3 * n_keys
    for name, df in res.items():
        assert not ({"hadm_id", "subject_id", "day_index"} & set(df.columns)), name


def test_evaluate_metric_values(synthetic):
    rows, scores, res = synthetic
    m = res["metrics"]
    fh, nm = _row(m, FH, group="all"), _row(m, NM, group="all")
    assert fh["auroc"] > 0.75
    assert abs(nm["auroc"] - 0.5) < 0.07
    assert fh["auroc_lo"] < fh["auroc"] < fh["auroc_hi"]
    assert fh["auroc_lo"] > nm["auroc_hi"]
    assert _row(m, CONST, group="all")["auroc"] == pytest.approx(0.5)
    # Pooled point estimate is the plain weighted AUROC on the scored rows.
    base = select_stage_rows(rows, "s1")
    j = base.merge(scores[(scores["condition"] == "full_history")], on=["hadm_id", "day_index"])
    assert fh["auroc"] == pytest.approx(weighted_auroc(j["y"], j["score"], j["w"]), abs=1e-12)
    assert fh["sum_w"] == pytest.approx(base["w"].sum())
    assert fh["n_pos"] == base["y"].sum()


def test_paired_comparisons(synthetic):
    _, _, res = synthetic
    p = res["paired"]
    fh_vs_nm = _row(p, FH, ref_condition="no_memory", group="all")
    assert fh_vs_nm["diff"] > 0.2
    assert fh_vs_nm["diff_lo"] > 0
    assert fh_vs_nm["share_boot_gt0"] > 0.99
    noise = _row(p, NOISE1K, ref_condition="no_memory", group="all")
    assert noise["diff_lo"] < 0 < noise["diff_hi"]
    assert 0.02 < noise["share_boot_gt0"] < 0.98
    nm_vs_fh = _row(p, NM, ref_condition="full_history", group="all")
    assert nm_vs_fh["diff"] == pytest.approx(-fh_vs_nm["diff"])
    # Paired comparisons use only shared rows (RW4K has 10 NaN scores).
    assert _row(p, RW4K, ref_condition="no_memory", group="all")["n_rows"] == fh_vs_nm["n_rows"] - 10
    # Within-day-group paired rows are consistent and positive for informative full_history.
    for g in ("2-3", "4-7", "8-14", "15+"):
        row_g = _row(p, FH, ref_condition="no_memory", group=g)
        assert row_g["diff"] == pytest.approx(row_g["auroc"] - row_g["auroc_ref"])
        assert row_g["diff"] > 0.1


def test_length_tertiles(synthetic):
    rows, _, res = synthetic
    lt = res["length_tertiles"]
    assert list(lt["tertile"].unique()) == ["T1_short", "T2_mid", "T3_long"]
    n_scored = int(rows["scored"].sum())
    fh_rows = lt[lt["condition"] == "full_history"]
    assert fh_rows["n_rows"].sum() == n_scored
    assert (fh_rows["fh_tokens_min"] <= fh_rows["fh_tokens_max"]).all()
    assert fh_rows.iloc[0]["fh_tokens_max"] <= fh_rows.iloc[1]["fh_tokens_min"]
    assert fh_rows.iloc[1]["fh_tokens_max"] <= fh_rows.iloc[2]["fh_tokens_min"]
    for t in ("T1_short", "T2_mid", "T3_long"):
        r = _row(lt, FH, tertile=t)
        assert r["ref_condition"] == "no_memory"
        assert r["diff_vs_ref"] == pytest.approx(r["auroc"] - r["auroc_ref"])
        assert r["diff_lo"] > 0
        nm_r = _row(lt, NM, tertile=t)
        assert np.isnan(nm_r["diff_vs_ref"])


def test_efficiency(synthetic):
    _, _, res = synthetic
    e = res["efficiency"]
    rw = _row(e, RW4K)
    assert rw["efficiency"] == pytest.approx(
        (rw["auroc"] - rw["auroc_floor"]) / (rw["auroc_ceiling"] - rw["auroc_floor"])
    )
    assert 0.2 < rw["efficiency"] < 1.0
    assert rw["efficiency_lo"] < rw["efficiency"] < rw["efficiency_hi"]
    noise = _row(e, NOISE1K)
    assert abs(noise["efficiency"]) < 0.3
    const = _row(e, CONST)
    assert const["auroc"] == pytest.approx(0.5)


def test_efficiency_nan_when_floor_equals_ceiling(population):
    rows, latent = population
    scores = make_scores(rows, latent)
    nm = scores[scores["condition"] == "no_memory"]
    scores = pd.concat(
        [scores[scores["condition"] != "full_history"], nm.assign(condition="full_history")],
        ignore_index=True,
    )
    e = evaluate(rows, scores, n_boot=20)["efficiency"]
    assert len(e) == 3
    assert e["efficiency"].isna().all()
    assert (e["gap"].abs() < 1e-9).all()


def test_efficiency_nan_when_ceiling_below_floor(population):
    rows, latent = population
    scores = make_scores(rows, latent)
    # Invert full_history so ceiling < floor (gap < 0)
    inv = scores.copy()
    m = inv["condition"] == "full_history"
    inv.loc[m, "score"] = -inv.loc[m, "score"]
    e = evaluate(rows, inv, n_boot=20)["efficiency"]
    assert len(e) == 3
    assert (e["gap"] < 0).all()
    assert e["efficiency"].isna().all()
    assert e["efficiency_lo"].isna().all() and e["efficiency_hi"].isna().all()


def test_missing_references_give_empty_tables(population):
    rows, latent = population
    scores = make_scores(rows, latent)
    scores = scores[scores["condition"] == "recent_window"]
    res = evaluate(rows, scores, n_boot=10)
    assert res["paired"].empty and res["efficiency"].empty and res["length_tertiles"].empty
    assert len(res["metrics"]) == 2 * len(GROUPS)


def test_diagnostics(synthetic):
    rows, _, res = synthetic
    d = res["diagnostics"]
    n_scored = int(rows["scored"].sum())
    const = _row(d, CONST)
    assert const["n_distinct_scores"] == 1
    assert const["share_at_mode"] == 1.0
    assert const["prompt_tokens_mean"] == const["prompt_tokens_max"] == 1000
    assert const["share_truncated"] == 0.0
    assert const["score_hist"].endswith(f": {n_scored}" + " 0" * 9)
    assert np.isnan(const["spearman_score_tokens"])
    assert 0.0 <= const["brier_w"] <= 1.0
    assert np.isnan(const["prob_mass_mean"])
    noise = _row(d, NOISE1K)
    assert noise["share_truncated"] == 1.0
    assert noise["n_distinct_scores"] == n_scored
    assert noise["share_at_mode"] == pytest.approx(1 / n_scored)
    hist_counts = [int(c) for c in noise["score_hist"].split(": ")[1].split()]
    assert len(hist_counts) == 10 and sum(hist_counts) == n_scored
    assert np.isfinite(noise["spearman_score_tokens"])
    rw = _row(d, RW4K)
    assert rw["n_rows"] == n_scored and rw["n_nan_score"] == 10
    assert 100 <= rw["prompt_tokens_median"] <= rw["prompt_tokens_p90"] <= rw["prompt_tokens_max"]


def test_diagnostics_prob_mass_and_length_bias(population):
    rows, latent = population
    scores = make_scores(rows, latent)
    scores["lp_yes"] = np.log(0.75)
    scores["lp_no"] = np.log(0.24)
    # Make full_history score strictly monotone with prompt_tokens to verify spearman == 1.0
    m = scores["condition"] == "full_history"
    scores.loc[m, "score"] = scores.loc[m, "prompt_tokens"].astype(float) / 1000.0
    d = evaluate(rows, scores, n_boot=0)["diagnostics"]
    fh = _row(d, FH)
    assert fh["prob_mass_mean"] == pytest.approx(0.99, abs=1e-6)
    assert fh["prob_mass_p05"] == pytest.approx(0.99, abs=1e-6)
    assert fh["spearman_score_tokens"] == pytest.approx(1.0, abs=1e-6)


def test_stage0_restricts_rows_and_uses_w_s0(population):
    rows, latent = population
    scores = make_scores(rows, latent)
    res = evaluate(rows, scores, stage="s0", n_boot=20)
    m = _row(res["metrics"], NM, group="all")
    s0 = rows[rows["scored"] & rows["in_stage0"]]
    assert m["n_rows"] == len(s0)
    assert m["sum_w"] == pytest.approx(s0["w_s0"].sum())


def test_duplicate_scores_rejected(population):
    rows, latent = population
    scores = make_scores(rows, latent)
    with pytest.raises(ValueError, match="duplicate"):
        evaluate(rows, pd.concat([scores, scores.head(3)]), n_boot=0)


def test_null_weight_on_scored_row_rejected(population):
    rows, _ = population
    bad = rows.copy()
    bad.loc[bad.index[bad["scored"]][0], "w_s1"] = np.nan
    with pytest.raises(ValueError, match="null"):
        select_stage_rows(bad, "s1")


def test_bootstrap_is_reproducible(population):
    rows, latent = population
    scores = make_scores(rows, latent)
    a = evaluate(rows, scores, n_boot=30, seed=4)["paired"]
    b = evaluate(rows, scores, n_boot=30, seed=4)["paired"]
    pd.testing.assert_frame_equal(a, b)


def test_write_outputs_refuses_id_columns(tmp_path, synthetic):
    _, _, res = synthetic
    paths = write_outputs(res, tmp_path / "out")
    assert sorted(p.name for p in paths) == [
        "diagnostics.csv", "efficiency.csv", "length_tertiles.csv", "metrics.csv", "paired.csv",
    ]
    with pytest.raises(ValueError, match="id columns"):
        write_outputs({"bad": pd.DataFrame({"hadm_id": [1]})}, tmp_path / "bad")


# ---------------------------------------------------------------------------
# I/O and CLI
# ---------------------------------------------------------------------------


def test_load_scores_directory_keeps_last(tmp_path, population):
    rows, latent = population
    scores = make_scores(rows, latent)
    d = tmp_path / "scores"
    d.mkdir()
    half = len(scores) // 2
    scores.iloc[:half].to_parquet(d / "part-000.parquet")
    redo = scores.iloc[:5].assign(score=99.0)
    pd.concat([scores.iloc[half:], redo]).to_parquet(d / "part-001.parquet")
    loaded, n_dup = load_scores(d)
    assert n_dup == 5
    assert len(loaded) == len(scores)
    key = ["hadm_id", "day_index", "condition", "variant", "budget"]
    merged = scores.iloc[:5][key].merge(loaded, on=key)
    assert (merged["score"] == 99.0).all()


def test_cli_end_to_end(tmp_path, population):
    rows, latent = population
    scores = make_scores(rows, latent)
    rows_path = tmp_path / "rows.parquet"
    rows.to_parquet(rows_path)
    sdir = tmp_path / "scores"
    sdir.mkdir()
    for i, (_, part) in enumerate(scores.groupby("condition")):
        part.to_parquet(sdir / f"part-{i:03d}.parquet")
    out = tmp_path / "out"
    proc = subprocess.run(
        [sys.executable, "-m", "memstudy.evaluate", "--rows", str(rows_path),
         "--scores", str(sdir), "--stage", "s0", "--out", str(out), "--n-boot", "50"],
        cwd=PACKAGE_ROOT, capture_output=True, text=True, timeout=300,
    )
    assert proc.returncode == 0, proc.stderr
    for name in ("metrics", "paired", "efficiency", "diagnostics", "length_tertiles"):
        df = pd.read_csv(out / f"{name}.csv")
        assert len(df) > 0
        assert not ({"hadm_id", "subject_id", "day_index"} & set(df.columns))
    assert "full_history" in proc.stdout and "stage=s0" in proc.stdout
    # No row ids in the printed output.
    for hid in rows["hadm_id"].unique():
        assert str(hid) not in proc.stdout
    for sid in rows["subject_id"].unique():
        assert str(sid) not in proc.stdout


def test_cx_72h_reports_primary_and_all_in_every_table(population):
    rows, latent = population
    rng = np.random.default_rng(42)
    rows_cx = rows.copy()
    rows_cx["cx_72h"] = rng.random(len(rows_cx)) < 0.35
    scores = make_scores(rows_cx, latent)
    res = evaluate(rows_cx, scores, stage="s1", n_boot=50, seed=0)

    n_keys = 5
    base = select_stage_rows(rows_cx, "s1")
    n_all = len(base)
    n_prim = int((~base["cx_72h"]).sum())
    assert 0 < n_prim < n_all

    for name, df in res.items():
        assert list(df.columns)[0] == "subset", name
        assert list(df["subset"].unique()) == ["primary", "all"], name
        assert not ({"hadm_id", "subject_id", "day_index"} & set(df.columns)), name

    m = res["metrics"]
    assert len(m) == 2 * n_keys * len(GROUPS)
    assert _row(m, NM, subset="all", group="all")["n_rows"] == n_all
    assert _row(m, NM, subset="primary", group="all")["n_rows"] == n_prim
    assert _row(m, FH, subset="primary", group="all")["n_pos"] == int(base.loc[~base["cx_72h"], "y"].sum())

    # Exact weighted AUROC on primary subset matches manual filter.
    j = base.loc[~base["cx_72h"]].merge(
        scores[scores["condition"] == "full_history"], on=["hadm_id", "day_index"]
    )
    assert _row(m, FH, subset="primary", group="all")["auroc"] == pytest.approx(
        weighted_auroc(j["y"], j["score"], j["w"]), abs=1e-12
    )

    p = res["paired"]
    assert len(p) == 2 * 2 * (n_keys - 1) * len(GROUPS)
    assert _row(p, FH, subset="primary", ref_condition="no_memory", group="all")["n_rows"] == n_prim

    e = res["efficiency"]
    assert len(e) == 2 * 3
    assert _row(e, CONST, subset="primary")["n_rows"] == n_prim

    d = res["diagnostics"]
    assert len(d) == 2 * n_keys
    assert _row(d, NM, subset="primary")["n_rows"] == n_prim
    assert _row(d, NM, subset="all")["n_rows"] == n_all

    lt = res["length_tertiles"]
    assert len(lt) == 2 * 3 * n_keys
    fh_prim_lt = lt[(lt["subset"] == "primary") & (lt["condition"] == "full_history")]
    assert fh_prim_lt["n_rows"].sum() == n_prim


def test_null_cx_72h_on_scored_row_rejected(population):
    rows, _ = population
    bad = rows.copy()
    bad["cx_72h"] = pd.array([False] * len(bad), dtype="boolean")
    bad.loc[bad.index[bad["scored"]][0], "cx_72h"] = pd.NA
    with pytest.raises(ValueError, match="cx_72h"):
        select_stage_rows(bad, "s1")
