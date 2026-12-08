"""Tests for memstudy.replicate_check on synthetic scores only."""

from __future__ import annotations

import numpy as np
import pandas as pd

from memstudy import replicate_check as RC
from memstudy.storage import Store


def _scores(n=200, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"hadm_id": np.arange(n) // 4 + 100, "day_index": np.arange(n) % 4 + 2,
                         "score": rng.normal(-2.0, 1.5, n), "model_tokens": rng.integers(200, 4000, n)})


def test_small_float_noise_passes_and_real_changes_fail():
    ref = _scores()
    rng = np.random.default_rng(1)
    near = ref.assign(score=ref["score"] + rng.normal(0, 0.01, len(ref)))
    code, why = RC.verdict(RC.compare(near, ref), 50, 0.99, 0.10)
    assert code == 0 and why == "pass"
    # a different model or template: scores unrelated
    other = ref.assign(score=rng.normal(-2.0, 1.5, len(ref)))
    assert RC.verdict(RC.compare(other, ref), 50, 0.99, 0.10)[0] == 2
    # same ranking but shifted scores: fails on the typical difference
    shifted = ref.assign(score=ref["score"] + 0.5)
    assert RC.verdict(RC.compare(shifted, ref), 50, 0.99, 0.10)[0] == 2
    # one token more on one row: the tokenizer or template differs
    tok = near.copy(); tok.loc[0, "model_tokens"] += 1
    code, why = RC.verdict(RC.compare(tok, ref), 50, 0.99, 0.10)
    assert code == 2 and "token" in why
    # too few shared rows
    assert RC.verdict(RC.compare(near.head(10), ref), 50, 0.99, 0.10)[0] == 3


def test_cli_reads_two_run_folders(tmp_path, capsys):
    ref = _scores()
    for name, df in (("ref", ref), ("new", ref.assign(score=ref["score"] + 0.001))):
        s = Store(str(tmp_path / name))
        full = df.assign(condition="no_memory", variant="both", budget=-1)
        s.write_parquet("scores/no_memory__both__nolimit/part-1.parquet", full.iloc[:120])
        s.write_parquet("scores/no_memory__both__nolimit/part-2.parquet", full.iloc[100:])  # overlap
    rc = RC.main(["--new", str(tmp_path / "new"), "--ref", str(tmp_path / "ref"), "--config", "no_memory:both:-1"])
    out = capsys.readouterr().out
    assert rc == 0 and "REPLICATION_GATE: PASS" in out and "hadm" not in out
    rc = RC.main(["--new", str(tmp_path / "empty"), "--ref", str(tmp_path / "ref"), "--config", "no_memory:both:-1"])
    assert rc == 3
