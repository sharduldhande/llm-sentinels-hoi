"""Tests for memstudy.sanity_check on synthetic scores only."""

from __future__ import annotations

import numpy as np
import pandas as pd

from memstudy import sanity_check as SC
from memstudy.storage import Store


def _good(n=200, seed=0):
    rng = np.random.default_rng(seed)
    p_yes = rng.uniform(0.01, 0.6, n)
    lp_yes, lp_no = np.log(p_yes * 0.999), np.log((1 - p_yes) * 0.999)
    return pd.DataFrame({"hadm_id": np.arange(n) // 4, "day_index": np.arange(n) % 4 + 2, "score": lp_yes - lp_no,
                         "lp_yes": lp_yes, "lp_no": lp_no, "forced": 0})


def test_healthy_readout_passes_and_each_failure_is_caught():
    args = (50, 0.80, 0.20, 0.50)
    assert SC.verdict(SC.summarize(_good()), *args) == (0, "pass")
    low = _good(); low["lp_yes"] -= 3.0; low["lp_no"] -= 3.0          # first token is something else
    assert SC.verdict(SC.summarize(low), *args)[0] == 2
    forced = _good(); forced.loc[:99, "forced"] = 1
    assert SC.verdict(SC.summarize(forced), *args)[0] == 2
    nan = _good(); nan.loc[0, "score"] = np.nan
    assert SC.verdict(SC.summarize(nan), *args)[0] == 2
    flat = _good(); flat[["score", "lp_yes", "lp_no"]] = [-2.0, np.log(0.119), np.log(0.880)]
    assert SC.verdict(SC.summarize(flat), *args)[0] == 2
    assert SC.verdict(SC.summarize(_good(10)), *args)[0] == 3
    assert SC.verdict(SC.summarize(pd.DataFrame()), *args)[0] == 3


def test_cli_prints_aggregates_only(tmp_path, capsys):
    s = Store(str(tmp_path / "run"))
    s.write_parquet("scores/no_memory__both__nolimit/part-1.parquet",
                    _good().assign(condition="no_memory", variant="both", budget=-1))
    rc = SC.main(["--run", str(tmp_path / "run"), "--config", "no_memory:both:-1"])
    out = capsys.readouterr().out
    assert rc == 0 and "SANITY_GATE: PASS" in out and "hadm" not in out
    assert SC.main(["--run", str(tmp_path / "none"), "--config", "no_memory:both:-1"]) == 3


def test_mass_above_one_fails():
    from memstudy.sanity_check import verdict
    s = {"n_rows": 445, "share_not_finite": 0.0, "yes_no_mass_mean": 1.6, "share_forced": 0.7,
         "share_distinct_scores": 0.95}
    code, why = verdict(s, min_rows=200, min_mass=0.80, max_forced=1.00, min_distinct=0.5)
    assert code == 2 and "above 1" in why
    s["yes_no_mass_mean"] = 0.976
    assert verdict(s, min_rows=200, min_mass=0.80, max_forced=1.00, min_distinct=0.5)[0] == 0
