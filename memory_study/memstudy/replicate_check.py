"""Gate for a run on new hardware: do its scores reproduce an earlier run's on the rows both have?

Compares one configuration between two run folders. Same model and same saved prompts must give
nearly the same score for every row; only floating-point differences between GPU types and batch
composition are expected. A wrong tokenizer, chat template, checkpoint or truncated prompt shows up
as a low rank correlation or a large typical difference.

Prints aggregates only. Exit code 0 = pass, 2 = fail, 3 = not enough shared rows.

    python -m memstudy.replicate_check --new gs://.../runs/<new> --ref gs://.../runs/<old> \\
        --config no_memory:both:-1
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from .storage import Store

ROW = ["hadm_id", "day_index"]


def _load(store: Store, slug: str) -> pd.DataFrame:
    files = [p for p in store.list(f"scores/{slug}") if p.endswith(".parquet")]
    if not files:
        return pd.DataFrame(columns=ROW + ["score", "model_tokens"])
    df = pd.concat([store.read_parquet(p) for p in files], ignore_index=True)
    return df.drop_duplicates(ROW, keep="last")[ROW + ["score", "model_tokens"]]


def compare(new: pd.DataFrame, ref: pd.DataFrame) -> dict:
    if new.empty or ref.empty:
        return {"n_shared": 0}
    j = new.merge(ref, on=ROW, suffixes=("_new", "_ref"))
    j = j[np.isfinite(j["score_new"].astype(float)) & np.isfinite(j["score_ref"].astype(float))]
    n = int(len(j))
    if n < 3:
        return {"n_shared": n}
    d = (j["score_new"] - j["score_ref"]).abs().to_numpy()
    return {
        "n_shared": n,
        "spearman": float(j["score_new"].rank().corr(j["score_ref"].rank())),
        "pearson": float(j["score_new"].corr(j["score_ref"])),
        "abs_diff_median": float(np.median(d)),
        "abs_diff_p95": float(np.quantile(d, 0.95)),
        "abs_diff_max": float(d.max()),
        "share_same_token_count": float((j["model_tokens_new"] == j["model_tokens_ref"]).mean()),
    }


def verdict(stats: dict, min_rows: int, min_spearman: float, max_median_diff: float) -> tuple[int, str]:
    if stats["n_shared"] < min_rows:
        return 3, f"only {stats['n_shared']} shared rows (need {min_rows})"
    if stats["share_same_token_count"] < 1.0:
        return 2, "prompt token counts differ: tokenizer or template is not the same"
    if stats["spearman"] < min_spearman:
        return 2, f"rank correlation {stats['spearman']:.4f} below {min_spearman}"
    if stats["abs_diff_median"] > max_median_diff:
        return 2, f"median absolute difference {stats['abs_diff_median']:.4f} above {max_median_diff}"
    return 0, "pass"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--new", required=True, help="run folder just scored")
    ap.add_argument("--ref", required=True, help="earlier run folder with the same model and prompts")
    ap.add_argument("--config", required=True, help="condition:variant:budget, e.g. no_memory:both:-1")
    ap.add_argument("--min-rows", type=int, default=50)
    ap.add_argument("--min-spearman", type=float, default=0.99)
    ap.add_argument("--max-median-diff", type=float, default=0.10)
    a = ap.parse_args(argv)
    from .runner import Config

    slug = Config.parse(a.config).slug
    stats = compare(_load(Store(a.new), slug), _load(Store(a.ref), slug))
    print("replicate_check", slug, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in stats.items()})
    if stats["n_shared"] < 3:
        print("REPLICATION_GATE: not enough shared rows")
        return 3
    code, why = verdict(stats, a.min_rows, a.min_spearman, a.max_median_diff)
    print("REPLICATION_GATE:", "PASS" if code == 0 else f"FAIL ({why})")
    return code


if __name__ == "__main__":
    sys.exit(main())
