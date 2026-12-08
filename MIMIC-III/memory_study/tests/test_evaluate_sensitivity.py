"""Tests for memstudy.evaluate_sensitivity on synthetic data only."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from memstudy.evaluate import evaluate, select_stage_rows, weighted_auroc
from memstudy.evaluate_sensitivity import (
    ANALYSES,
    evaluate_sensitivity,
    main,
    merge_sensitivity_flags,
)
from memstudy.memory_io import write_admission_memories
from memstudy.storage import Store
from memstudy.synth import make_dataset, write_dataset


def _make_synthetic_bundle(seed: int = 31):
    """Build synthetic ms_days (with cx_72h), sensitivity flags, and multi-condition scores."""
    data = make_dataset(n_pos=40, n_neg=60, seed=seed)
    days = data["ms_days"].copy()
    rng = np.random.default_rng(seed)

    # Add causal cx_72h flag (~25% TRUE on scored rows, realistic mix on both classes).
    days["cx_72h"] = rng.random(len(days)) < 0.25

    # Designate ~30% of y_adm=0 admissions as having an unconfirmed workup on their last day.
    adm = data["ms_sample_adm"]
    neg_adms = sorted(adm.loc[adm["y_adm"] == 0, "hadm_id"].astype(int).tolist())
    unconf_adms = set(neg_adms[: max(6, len(neg_adms) // 3)])

    max_day = days.groupby("hadm_id")["day_index"].transform("max")
    adm_unconf = days["hadm_id"].astype(int).isin(unconf_adms)
    # Ensure at least several unconfirmed last-day rows are scored in Stage 0 (both primary & cx_72h).
    last_unconf = adm_unconf & (days["day_index"] == max_day) & (days["day_index"] >= 2)
    s0_last_unconf_idx = days.index[last_unconf & days["in_stage0"]]
    assert len(s0_last_unconf_idx) >= 4
    days.loc[s0_last_unconf_idx, "scored"] = True
    days.loc[s0_last_unconf_idx, "w_s0"] = days.loc[s0_last_unconf_idx, "w_s0"].fillna(3.5)
    days.loc[s0_last_unconf_idx, "w_s1"] = days.loc[s0_last_unconf_idx, "w_s1"].fillna(2.5)
    # Guarantee a clean split of cx_72h=False (primary) and cx_72h=True on those last-day rows.
    days.loc[s0_last_unconf_idx[::2], "cx_72h"] = False
    days.loc[s0_last_unconf_idx[1::2], "cx_72h"] = True

    flags = pd.DataFrame(
        {
            "hadm_id": days["hadm_id"].astype(int),
            "day_index": days["day_index"].astype(int),
            "adm_unconfirmed_workup": adm_unconf.to_numpy(bool),
            "last_day_before_unconfirmed_workup": last_unconf.to_numpy(bool),
            "y_any_workup": np.where((days["y"] == 1) | last_unconf, 1, 0).astype(np.int64),
        }
    )

    # Synthetic scores: no_memory (weak), full_history (strong on both y and unconfirmed workups),
    # and mem0 (strong, scored ONLY on a strict 50% subset of Stage 0 admissions).
    scored_s0 = days[days["scored"] & days["in_stage0"]].copy()
    latent = (
        1.4 * scored_s0["y"].to_numpy(float)
        + 1.0 * last_unconf.loc[scored_s0.index].to_numpy(float)
        + rng.normal(0.0, 1.0, size=len(scored_s0))
    )
    key_df = scored_s0[["hadm_id", "day_index"]].reset_index(drop=True)
    n = len(key_df)

    def _make_part(cond: str, var: str, budget: int, sc: np.ndarray, mask=None) -> pd.DataFrame:
        p = key_df.copy()
        p["condition"] = cond
        p["variant"] = var
        p["budget"] = budget
        p["score"] = sc
        p["prompt_tokens"] = 1200
        p["truncated"] = False
        if mask is not None:
            p = p.loc[mask].reset_index(drop=True)
        return p

    s0_adms = sorted(scored_s0["hadm_id"].astype(int).unique().tolist())
    # Pick half of Stage 0 admissions including both confirmed and unconfirmed-workup admissions.
    sub_adms = set(s0_adms[::2]) | set(
        scored_s0.loc[last_unconf.loc[scored_s0.index], "hadm_id"].astype(int).unique().tolist()[:4]
    )
    sub_mask = key_df["hadm_id"].astype(int).isin(sub_adms).to_numpy()

    scores = pd.concat(
        [
            _make_part("no_memory", "both", -1, 0.25 * latent + rng.normal(size=n)),
            _make_part("full_history", "both", -1, 1.0 * latent + 0.4 * rng.normal(size=n)),
            _make_part("mem0", "both", 4000, 0.85 * latent + 0.5 * rng.normal(size=n), mask=sub_mask),
        ],
        ignore_index=True,
    )
    return data, days, flags, scores, sub_adms


def _pick(df: pd.DataFrame, **conds) -> pd.Series:
    m = pd.Series(True, index=df.index)
    for col, val in conds.items():
        m &= df[col] == val
    assert int(m.sum()) == 1, f"expected 1 row for {conds}, got {int(m.sum())}"
    return df.loc[m].iloc[0]


def test_sensitivity_exact_counts_auroc_and_paired_diffs():
    _, days, flags, scores, _ = _make_synthetic_bundle(seed=31)
    res = evaluate_sensitivity(days, scores, flags, stage="s0", n_boot=120, seed=7)

    assert set(res) == {"sensitivity_metrics", "sensitivity_paired", "sensitivity_summary"}
    for name, df in res.items():
        assert not ({"hadm_id", "subject_id", "day_index"} & set(df.columns)), name

    m = res["sensitivity_metrics"]
    p = res["sensitivity_paired"]
    s = res["sensitivity_summary"]

    assert set(m["analysis"]) == set(ANALYSES)
    assert set(m["subset"]) == {"primary", "all"}

    # Exact verification against direct evaluate() / weighted_auroc() on base, S1, S1b, S2.
    base_eval = evaluate(days, scores, stage="s0", n_boot=120, seed=7)
    base_pool = base_eval["metrics"].query("group == 'all'")

    merged = merge_sensitivity_flags(days, flags, stage="s0")
    s0_all = select_stage_rows(days, "s0").merge(flags, on=["hadm_id", "day_index"], how="left")
    fh_sc = scores[scores["condition"] == "full_history"]
    nm_sc = scores[scores["condition"] == "no_memory"]

    for subset in ("primary", "all"):
        sub_mask = ~s0_all["cx_72h"] if subset == "primary" else pd.Series(True, index=s0_all.index)
        sub = s0_all.loc[sub_mask].copy()
        n_total = len(sub)
        n_last = int(sub["last_day_before_unconfirmed_workup"].sum())
        n_adm_unconf = int(sub["adm_unconfirmed_workup"].sum())
        n_pos_base = int(sub["y"].sum())
        assert n_last > 0 and n_adm_unconf >= n_last

        # base matches evaluate() identically
        r_base = _pick(m, analysis="base", subset=subset, condition="full_history")
        r_eval = _pick(base_pool, subset=subset, condition="full_history")
        assert r_base["auroc"] == pytest.approx(r_eval["auroc"], abs=1e-12)
        assert r_base["auroc_lo"] == pytest.approx(r_eval["auroc_lo"], abs=1e-12)
        assert r_base["auroc_hi"] == pytest.approx(r_eval["auroc_hi"], abs=1e-12)
        assert int(r_base["n_rows"]) == n_total
        assert int(r_base["n_pos"]) == n_pos_base

        # S1: drops exactly last_day_before_unconfirmed_workup rows
        r_s1 = _pick(m, analysis="S1", subset=subset, condition="full_history")
        s1_df = sub.loc[~sub["last_day_before_unconfirmed_workup"]].merge(fh_sc, on=["hadm_id", "day_index"])
        assert int(r_s1["n_rows"]) == n_total - n_last
        assert int(r_s1["n_pos"]) == n_pos_base
        assert r_s1["auroc"] == pytest.approx(weighted_auroc(s1_df["y"], s1_df["score"], s1_df["w"]), abs=1e-12)

        # S1b: drops all rows of adm_unconfirmed_workup admissions
        r_s1b = _pick(m, analysis="S1b", subset=subset, condition="full_history")
        s1b_df = sub.loc[~sub["adm_unconfirmed_workup"]].merge(fh_sc, on=["hadm_id", "day_index"])
        assert int(r_s1b["n_rows"]) == n_total - n_adm_unconf
        assert int(r_s1b["n_pos"]) == n_pos_base
        assert r_s1b["auroc"] == pytest.approx(weighted_auroc(s1b_df["y"], s1b_df["score"], s1b_df["w"]), abs=1e-12)

        # S2: keeps all rows, outcome = y_any_workup, preserves IPW weights w_s0
        r_s2 = _pick(m, analysis="S2", subset=subset, condition="full_history")
        s2_df = sub.merge(fh_sc, on=["hadm_id", "day_index"])
        assert int(r_s2["n_rows"]) == n_total
        assert int(r_s2["n_pos"]) == n_pos_base + n_last
        assert r_s2["auroc"] == pytest.approx(
            weighted_auroc(s2_df["y_any_workup"], s2_df["score"], s2_df["w"]), abs=1e-12
        )

        # Paired diff vs no_memory in S2 matches exact difference on shared rows
        p_s2 = _pick(p, analysis="S2", subset=subset, condition="full_history", ref_condition="no_memory")
        s2_nm = sub.merge(nm_sc, on=["hadm_id", "day_index"])
        exp_nm = weighted_auroc(s2_nm["y_any_workup"], s2_nm["score"], s2_nm["w"])
        assert p_s2["auroc_ref"] == pytest.approx(exp_nm, abs=1e-12)
        assert p_s2["diff"] == pytest.approx(r_s2["auroc"] - exp_nm, abs=1e-12)
        assert p_s2["diff_lo"] < p_s2["diff"] < p_s2["diff_hi"]

        # Summary table carries pooled AUROC and paired diff side by side
        sum_s2 = _pick(s, analysis="S2", subset=subset, condition="full_history")
        assert sum_s2["diff_vs_no_memory"] == pytest.approx(p_s2["diff"], abs=1e-12)

    # mem0 (subset of admissions): paired comparison vs no_memory automatically intersects on mem0's rows
    m_mem0 = _pick(m, analysis="base", subset="all", condition="mem0")
    m_nm = _pick(m, analysis="base", subset="all", condition="no_memory")
    p_mem0 = _pick(p, analysis="base", subset="all", condition="mem0", ref_condition="no_memory")
    assert int(m_mem0["n_rows"]) < int(m_nm["n_rows"])
    assert int(p_mem0["n_rows"]) == int(m_mem0["n_rows"])
    assert merged["y_any_workup"].dtype == np.int8


def test_sensitivity_row_subset_and_cli_with_restrict_to_memory(tmp_path, capsys):
    data, days, flags, scores, sub_adms = _make_synthetic_bundle(seed=41)
    data["ms_days"] = days
    data_dir = str(tmp_path / "data")
    write_dataset(data, Store(data_dir))

    # Write flags and nested scores/<slug>/part-0.parquet layout
    flags_dir = str(tmp_path / "v2_sens" / "ms_sens_flags")
    Store(flags_dir).write_parquet("part-0.parquet", flags)

    scores_dir = str(tmp_path / "run" / "scores")
    sc_store = Store(scores_dir)
    for (cond, var, budget), g in scores.groupby(["condition", "variant", "budget"]):
        sc_store.write_parquet(f"{cond}__{var}__{budget}/part-0.parquet", g)

    # Write fake Phase A memory stats for mem0 covering ONLY sub_adms (just like 100+100 vs 400+400)
    mem_dir = str(tmp_path / "run" / "memories")
    mem_store = Store(mem_dir)
    s0_sub = days[days["scored"] & days["in_stage0"] & days["hadm_id"].astype(int).isin(sub_adms)]
    for h, g in s0_sub.groupby("hadm_id"):
        stats_df = pd.DataFrame(
            {
                "hadm_id": int(h),
                "day_index": g["day_index"].astype(int).to_numpy(),
                "n_llm_calls": 1,
                "n_failures": 0,
                "seconds": 0.1,
                "n_items": 2,
                "prompt_tokens": 100,
                "completion_tokens": 20,
                "n_adds": 1,
                "n_empty_adds": 0,
                "n_memories_created": 2,
            }
        )
        write_admission_memories(
            mem_store,
            "mem0",
            int(h),
            pd.DataFrame(columns=["hadm_id", "day_index", "rank", "text"]),
            stats_df,
        )

    out_mem = tmp_path / "out_mem"
    rc = main(
        [
            "--rows", f"{data_dir}/ms_days",
            "--scores", scores_dir,
            "--flags", flags_dir,
            "--stage", "s0",
            "--restrict-to-memory", "mem0",
            "--memory-dir", mem_dir,
            "--n-boot", "80",
            "--seed", "3",
            "--out", str(out_mem),
        ]
    )
    assert rc == 0
    captured = capsys.readouterr().out
    # Zero patient IDs leaked to stdout
    for col in ("hadm_id", "subject_id"):
        for v in data["ms_sample_adm"][col].unique():
            assert str(v) not in captured

    met = pd.read_csv(out_mem / "sensitivity_metrics.csv")
    prd = pd.read_csv(out_mem / "sensitivity_paired.csv")
    summ = pd.read_csv(out_mem / "sensitivity_summary.csv")
    for df in (met, prd, summ):
        assert not ({"hadm_id", "subject_id", "day_index"} & set(df.columns))

    # Every condition (no_memory, full_history, mem0) must now share the exact restricted row count!
    for analysis in ANALYSES:
        for subset in ("primary", "all"):
            sub_m = met[(met["analysis"] == analysis) & (met["subset"] == subset)]
            assert sub_m["n_rows"].nunique() == 1
            assert int(sub_m["n_rows"].iloc[0]) > 0

    # --restrict-to-common without --restrict-to-memory must yield the exact same row counts
    out_common = tmp_path / "out_common"
    rc2 = main(
        [
            "--rows", f"{data_dir}/ms_days",
            "--scores", scores_dir,
            "--flags", flags_dir,
            "--stage", "s0",
            "--restrict-to-common",
            "--n-boot", "80",
            "--seed", "3",
            "--out", str(out_common),
        ]
    )
    assert rc2 == 0
    met_common = pd.read_csv(out_common / "sensitivity_metrics.csv")
    assert met["n_rows"].tolist() == met_common["n_rows"].tolist()
    assert np.allclose(met["auroc"].to_numpy(), met_common["auroc"].to_numpy(), atol=1e-12)


def test_sensitivity_flag_validation_catches_bad_inputs():
    _, days, flags, scores, _ = _make_synthetic_bundle(seed=51)

    # 1. Missing stage rows in flags
    s0_row = days.loc[days["scored"] & days["in_stage0"], ["hadm_id", "day_index"]].iloc[0]
    missing_flags = flags[
        ~(
            (flags["hadm_id"] == int(s0_row["hadm_id"]))
            & (flags["day_index"] == int(s0_row["day_index"]))
        )
    ]
    with pytest.raises(ValueError, match="missing flag column"):
        evaluate_sensitivity(days, scores, missing_flags, stage="s0", n_boot=0)

    # 2. Duplicate (hadm_id, day_index) in flags
    with pytest.raises(ValueError, match="not unique"):
        evaluate_sensitivity(days, scores, pd.concat([flags, flags.iloc[:1]]), stage="s0", n_boot=0)

    # 3. Overlap between y=1 and last_day_before_unconfirmed_workup=True
    bad_overlap = flags.copy()
    pos_row = days.loc[days["scored"] & days["in_stage0"] & (days["y"] == 1), ["hadm_id", "day_index"]].iloc[0]
    m = (bad_overlap["hadm_id"] == int(pos_row["hadm_id"])) & (bad_overlap["day_index"] == int(pos_row["day_index"]))
    bad_overlap.loc[m, "adm_unconfirmed_workup"] = True
    bad_overlap.loc[m, "last_day_before_unconfirmed_workup"] = True
    with pytest.raises(ValueError, match="must not overlap"):
        evaluate_sensitivity(days, scores, bad_overlap, stage="s0", n_boot=0)

    # 4. Inconsistent y_any_workup
    bad_y = flags.copy()
    bad_y["y_any_workup"] = 0
    with pytest.raises(ValueError, match="y_any_workup must equal"):
        evaluate_sensitivity(days, scores, bad_y, stage="s0", n_boot=0)
