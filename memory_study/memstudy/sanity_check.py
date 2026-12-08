"""Gate for a model scored for the first time: is its Yes/No readout usable?

There is no earlier run to compare with, so this checks one scored configuration for the three
ways a new model or chat template usually goes wrong: the first answer token is not Yes or No
(low probability mass on the two words, many forced look-ups), scores are not finite, or every
row gets the same score. Prints aggregates only. Exit code 0 = pass, 2 = fail, 3 = too few rows.

    python -m memstudy.sanity_check --run gs://.../runs/<run> --config no_memory:both:-1
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from .storage import Store


def summarize(df: pd.DataFrame) -> dict:
    n = int(len(df))
    if n == 0:
        return {"n_rows": 0}
    score = df["score"].to_numpy(float)
    finite = np.isfinite(score) & np.isfinite(df["lp_yes"].to_numpy(float)) & np.isfinite(df["lp_no"].to_numpy(float))
    mass = np.exp(df["lp_yes"].to_numpy(float)[finite]) + np.exp(df["lp_no"].to_numpy(float)[finite])
    return {
        "n_rows": n,
        "share_not_finite": float(1.0 - finite.mean()),
        "share_forced": float((df["forced"].to_numpy() > 0).mean()),
        "yes_no_mass_mean": float(mass.mean()) if len(mass) else float("nan"),
        "yes_no_mass_p05": float(np.percentile(mass, 5)) if len(mass) else float("nan"),
        "share_distinct_scores": float(pd.Series(score[finite]).round(6).nunique() / max(int(finite.sum()), 1)),
        "share_predicting_yes": float((score[finite] > 0).mean()) if finite.any() else float("nan"),
        "score_sd": float(np.std(score[finite])) if finite.any() else float("nan"),
    }


def verdict(s: dict, min_rows: int, min_mass: float, max_forced: float, min_distinct: float) -> tuple[int, str]:
    if s["n_rows"] < min_rows:
        return 3, f"only {s['n_rows']} rows (need {min_rows})"
    if s["share_not_finite"] > 0:
        return 2, f"{100 * s['share_not_finite']:.1f}% of scores are not finite"
    if s["yes_no_mass_mean"] < min_mass:
        return 2, f"mean probability on Yes or No is {s['yes_no_mass_mean']:.3f}, below {min_mass}"
    if s["yes_no_mass_mean"] > 1.01:
        # P(Yes) + P(No) cannot exceed 1: a forced look-up returned a masked value (log 1 = 0)
        # instead of the model's raw log-probability.
        return 2, f"mean probability on Yes or No is {s['yes_no_mass_mean']:.3f}, above 1: forced look-ups are not raw"
    if s["share_forced"] > max_forced:
        return 2, f"{100 * s['share_forced']:.1f}% of rows needed a forced look-up, above {100 * max_forced:.0f}%"
    if s["share_distinct_scores"] < min_distinct:
        return 2, f"only {100 * s['share_distinct_scores']:.1f}% of scores are distinct"
    return 0, "pass"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True, help="run folder just scored")
    ap.add_argument("--config", required=True, help="condition:variant:budget")
    ap.add_argument("--min-rows", type=int, default=50)
    ap.add_argument("--min-mass", type=float, default=0.80)
    ap.add_argument("--max-forced", type=float, default=0.20)
    ap.add_argument("--min-distinct", type=float, default=0.50)
    a = ap.parse_args(argv)
    from .runner import Config

    slug = Config.parse(a.config).slug
    store = Store(a.run)
    files = [p for p in store.list(f"scores/{slug}") if p.endswith(".parquet")]
    df = (pd.concat([store.read_parquet(p) for p in files], ignore_index=True)
          .drop_duplicates(["hadm_id", "day_index"], keep="last") if files else pd.DataFrame())
    s = summarize(df)
    print("sanity_check", slug, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()})
    code, why = verdict(s, a.min_rows, a.min_mass, a.max_forced, a.min_distinct)
    print("SANITY_GATE:", "PASS" if code == 0 else f"FAIL ({why})")
    return code


if __name__ == "__main__":
    sys.exit(main())
