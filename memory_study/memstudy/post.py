"""After scoring: trained baselines and evaluation, run where the data lives.

Builds features, cross-fits the baselines, evaluates every scored configuration, and writes
the aggregate tables to ``<out>/results/``. Baseline scores are patient-level and go to
``<out>/scores/baselines/`` next to the LLM scores. Prints aggregates only.

    python -m memstudy.post --data gs://.../data/v1 --out gs://.../runs/<run> --stage s0
"""

from __future__ import annotations

import argparse
import io
import os
import tempfile

from .baselines import run_all
from .evaluate import evaluate, write_outputs
from .features import build_features
from .runner import KEY
from .storage import Store


def post(data_path: str, out_path: str, stage: str = "s0", n_boot: int = 1000, seed: int = 0,
         log=print) -> dict:
    data, out = Store(data_path), Store(out_path)
    adm = data.read_parquet("ms_sample_adm")
    days = data.read_parquet("ms_days")
    events = data.read_parquet("ms_events")
    feats, sets = build_features(events, days, adm)
    log(f"features: {len(feats)} rows, current {len(sets['current'])} cols, history {len(sets['history'])} cols")
    base = run_all(feats, days, sets, stage=stage, seed=seed)
    out.write_parquet("scores/baselines/part-0.parquet", base)
    scores = out.read_parquet("scores")
    n0 = len(scores)
    scores = scores.drop_duplicates(KEY, keep="last")
    log(f"score rows: {len(scores)} (dropped {n0 - len(scores)} duplicates)")
    res = evaluate(days, scores, stage=stage, n_boot=n_boot, seed=seed)
    with tempfile.TemporaryDirectory() as tmp:
        paths = write_outputs(res, tmp)
        for p in paths:
            with open(p, "rb") as f:
                out.write_bytes(f"results/{os.path.basename(str(p))}", f.read())
    m = res["metrics"]
    pooled = m[m["group"] == "all"][["condition", "variant", "budget", "n_rows", "n_pos", "auroc",
                                     "auroc_lo", "auroc_hi", "auprc"]]
    log(pooled.sort_values("auroc", ascending=False).round(4).to_string(index=False))
    return res


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--stage", default="s0", choices=["s0", "s1"])
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    post(a.data, a.out, a.stage, a.n_boot, a.seed)


if __name__ == "__main__":
    main()
