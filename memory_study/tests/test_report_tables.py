"""Tests for memstudy.report_tables on synthetic aggregate inputs only."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from memstudy.evaluate import evaluate, write_outputs
from memstudy.report_tables import build_report_tables, main
from memstudy.synth import make_dataset


def _make_eval_outputs(seed: int = 73) -> dict[str, pd.DataFrame]:
    data = make_dataset(n_pos=30, n_neg=40, seed=seed)
    days = data["ms_days"].copy()
    rng = np.random.default_rng(seed)
    days["cx_72h"] = rng.random(len(days)) < 0.25

    scored = days[days["scored"] & days["in_stage0"]].copy()
    latent = 1.3 * scored["y"].to_numpy(float) + rng.normal(0.0, 1.0, size=len(scored))
    base_keys = scored[["hadm_id", "day_index"]].reset_index(drop=True)
    n = len(base_keys)

    specs = [
        ("no_memory", "both", -1, 0.2 * latent + rng.normal(size=n), 600, False),
        ("full_history", "both", -1, 1.0 * latent + 0.4 * rng.normal(size=n), 4200, False),
        ("recent_window", "both", 1000, 0.5 * latent + 0.8 * rng.normal(size=n), 950, True),
        ("recent_window", "both", 4000, 0.8 * latent + 0.6 * rng.normal(size=n), 3100, False),
        ("mem0", "both", 4000, 0.7 * latent + 0.7 * rng.normal(size=n), 1500, False),
    ]
    parts = []
    for cond, var, budget, sc, ptok, trunc in specs:
        p = base_keys.copy()
        p["condition"] = cond
        p["variant"] = var
        p["budget"] = budget
        p["score"] = sc
        p["prompt_tokens"] = ptok
        p["truncated"] = trunc
        parts.append(p)
    scores = pd.concat(parts, ignore_index=True)
    return evaluate(days, scores, stage="s0", n_boot=80, seed=seed)


def _make_memory_statuses() -> dict[str, dict]:
    """Synthetic status.json dicts reflecting Mem0, Letta, and Cognee schemas."""
    return {
        "cognee": {
            "system": "cognee",
            "days_added_now": 67,
            "calls_per_day": 3.2,
            "prompt_tokens_per_day": 7290.0,
            "completion_tokens_per_day": 3600.0,
            "share_empty_adds": 0.09,
            "failure_rate": 0.024,
            "quality": {
                "n_scored_rows": 45,
                "share_empty_memory": 0.044,
                "tokens_per_row_median": 810.0,
                "tokens_per_row_mean": 920.5,
                "tokens_per_row_p90": 1540.0,
                "llm_calls_per_day_added": 3.2,
                "share_empty_adds": 0.09,
                "failure_rate_per_call": 0.024,
                "grounding_mean": 0.912,
                "grounding_p10": 0.810,
                "event_audit": {"admissions_processed": 10, "adds_logged": 67, "violations": 0},
            },
        },
        "mem0": {
            "system": "mem0",
            "admissions_done_before": 0,
            "admissions_done_now": 20,
            "days_added_now": 217,
            "prompt_tokens_now": 2_039_800,
            "completion_tokens_now": 173_600,
            "calls_per_day": 1.0,
            "share_empty_adds": 0.006,
            "failure_rate": 0.0,
            "quality": {
                "n_scored_rows": 87,
                "share_empty_memory": 0.011,
                "tokens_per_row_median": 976.0,
                "tokens_per_row_mean": 1020.0,
                "tokens_per_row_p90": 1422.0,
                "llm_calls_per_day_added": 1.0,
                "share_empty_adds": 0.006,
                "failure_rate_per_call": 0.0,
                "grounding_mean": 0.881,
                "grounding_p10": 0.725,
                "event_audit": {"admissions_processed": 20, "adds_logged": 217, "violations": 0},
            },
        },
        "letta": {
            "system": "letta",
            "admissions_done_before": 0,
            "admissions_done_now": 20,
            "days_sent_now": 217,
            "prompt_tokens_now": 9_982_000,
            "completion_tokens_now": 184_450,
            "calls_per_day": 3.03,
            "share_empty_adds": 0.097,
            "failure_rate": 0.0,
            "quality": {
                "n_scored_rows": 87,
                "share_empty_memory": 0.126,
                "tokens_per_row_median": 250.0,
                "tokens_per_row_mean": 1424.0,
                "tokens_per_row_p90": 6418.0,
                "llm_calls_per_day_added": 3.03,
                "share_empty_adds": 0.097,
                "failure_rate_per_call": 0.0,
                "grounding_mean": 0.949,
                "grounding_p10": 0.912,
                "event_audit": {"admissions_processed": 20, "adds_logged": 217, "violations": 0},
            },
        },
    }


def test_build_report_tables_writes_all_csv_and_markdown_tables(tmp_path):
    ev = _make_eval_outputs(seed=73)
    statuses = _make_memory_statuses()
    out_dir = tmp_path / "tables"

    res = build_report_tables(
        ev["metrics"],
        ev["paired"],
        ev["diagnostics"],
        statuses,
        out_dir=out_dir,
    )

    expected_names = {
        "table1_auroc",
        "table2_paired_vs_no_memory",
        "table3_by_day_group",
        "table4_memory_write_cost",
    }
    assert set(res) == expected_names
    for name in expected_names:
        assert (out_dir / f"{name}.csv").is_file()
        assert (out_dir / f"{name}.md").is_file()
        df = res[name]
        assert not ({"hadm_id", "subject_id", "day_index"} & set(df.columns))
    combined = (out_dir / "report_tables.md").read_text(encoding="utf-8")
    assert "Table 1." in combined and "Table 4." in combined

    # Table 1: canonical ordering & exact match to evaluate() metrics on primary and all
    t1 = res["table1_auroc"]
    assert list(zip(t1["condition"], t1["budget"])) == [
        ("no_memory", -1),
        ("full_history", -1),
        ("recent_window", 1000),
        ("recent_window", 4000),
        ("mem0", 4000),
    ]
    m_fh_prim = ev["metrics"].query("subset == 'primary' and group == 'all' and condition == 'full_history'").iloc[0]
    t1_fh = t1[t1["condition"] == "full_history"].iloc[0]
    assert t1_fh["primary_auroc"] == pytest.approx(m_fh_prim["auroc"], abs=1e-12)
    assert t1_fh["prompt_tokens_median"] == pytest.approx(4200.0)
    t1_md = (out_dir / "table1_auroc.md").read_text(encoding="utf-8")
    assert "unbounded" in t1_md and "4K" in t1_md and "1K" in t1_md

    # Table 2: paired differences vs no_memory match evaluate()["paired"]
    t2 = res["table2_paired_vs_no_memory"]
    assert len(t2) == 4  # all non-reference keys
    p_fh_all = ev["paired"].query(
        "subset == 'all' and group == 'all' and condition == 'full_history' and ref_condition == 'no_memory'"
    ).iloc[0]
    t2_fh = t2[t2["condition"] == "full_history"].iloc[0]
    assert t2_fh["all_diff"] == pytest.approx(p_fh_all["diff"], abs=1e-12)

    # Table 3: primary and all rows across all 4 day groups
    t3 = res["table3_by_day_group"]
    assert set(t3["subset"]) == {"primary", "all"}
    for slug in ("d2_3", "d4_7", "d8_14", "d15plus"):
        assert f"{slug}_auroc" in t3.columns
        assert f"{slug}_diff" in t3.columns

    # Table 4: canonical product order (mem0, letta, cognee) & exact per-day token math
    t4 = res["table4_memory_write_cost"]
    assert t4["product"].tolist() == ["mem0", "letta", "cognee"]
    r_mem0 = t4[t4["product"] == "mem0"].iloc[0]
    assert r_mem0["prompt_tokens_per_day"] == pytest.approx(2_039_800 / 217, rel=1e-6)
    assert r_mem0["completion_tokens_per_day"] == pytest.approx(173_600 / 217, rel=1e-6)
    r_letta = t4[t4["product"] == "letta"].iloc[0]
    assert r_letta["prompt_tokens_per_day"] == pytest.approx(9_982_000 / 217, rel=1e-6)
    assert r_letta["grounding_mean"] == pytest.approx(0.949)
    r_cog = t4[t4["product"] == "cognee"].iloc[0]
    assert r_cog["prompt_tokens_per_day"] == pytest.approx(7290.0)
    assert r_cog["llm_calls_per_day"] == pytest.approx(3.2)


def test_report_tables_cli_and_id_guard(tmp_path):
    ev = _make_eval_outputs(seed=79)
    eval_dir = tmp_path / "eval"
    write_outputs(ev, eval_dir)

    statuses = _make_memory_statuses()
    st_paths = []
    for name, obj in statuses.items():
        p = tmp_path / f"{name}_status.json"
        p.write_text(json.dumps(obj), encoding="utf-8")
        st_paths.append(p)

    out_dir = tmp_path / "cli_out"
    rc = main(
        [
            "--eval-dir", str(eval_dir),
            "--status", f"mem0={st_paths[1]}",
            "--status", str(st_paths[2]),  # infers product name from JSON "system"
            "--out", str(out_dir),
        ]
    )
    assert rc == 0
    assert (out_dir / "report_tables.md").is_file()
    t4 = pd.read_csv(out_dir / "table4_memory_write_cost.csv")
    assert set(t4["product"]) == {"mem0", "letta"}

    # Privacy guard: refuses any input containing an ID column
    bad_metrics = ev["metrics"].copy()
    bad_metrics["hadm_id"] = 12345
    with pytest.raises(ValueError, match="forbidden id columns"):
        build_report_tables(bad_metrics, ev["paired"])
