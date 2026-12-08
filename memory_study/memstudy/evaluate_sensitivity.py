"""Sensitivity evaluation for unconfirmed infection workups on B_v2_workup_naive.

Evaluates existing patient-day scores (no GPU) under four label/sample definitions
using ``epi_project.ms_v2_sens_flags`` (exported as ``ms_sens_flags``):

- ``base``: primary analysis (original ``y``, all stage rows) for direct comparison.
- ``S1``:   drop rows with ``last_day_before_unconfirmed_workup == True``.
- ``S1b``:  drop all rows from admissions with ``adm_unconfirmed_workup == True``.
- ``S2``:   keep all rows and replace ``y`` with ``y_any_workup`` (confirmed HOI OR
            unconfirmed workup starting in the next 24 h window).

IPW note for ``S2``: rows reclassified from ``y = 0`` to ``y_any_workup = 1`` were still
sampled under the ``ms_v2_days`` inclusion probabilities (``p_adm * p_day_g``), so their
exact Horvitz-Thompson weights ``w_s0`` / ``w_s1`` remain unchanged.

Supports row subsets transparently:
- Within each analysis, paired differences vs ``no_memory`` automatically intersect on
  shared scored rows (via :func:`memstudy.evaluate.evaluate`).
- Optional ``--restrict-to-memory <sys1,sys2>`` (matching ``memstudy.runner``) and
  ``--restrict-to-common`` restrict the base row frame before evaluation so pooled
  AUROCs and paired differences cover the exact same admission/row subset.

Outputs aggregates only (no ``hadm_id``, ``subject_id``, or ``day_index`` columns).

CLI::

    python -m memstudy.evaluate_sensitivity \\
        --rows gs://.../data/v2/ms_days \\
        --scores gs://.../runs/s0-llama31-8b-v2/scores \\
        --flags gs://.../data/v2_sens/ms_sens_flags \\
        --stage s0 --out results/s0-sensitivity
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from .evaluate import (
    ID_COLUMNS,
    ROW_KEY,
    SCORE_KEY,
    STAGE_WEIGHT,
    evaluate,
    select_stage_rows,
    write_outputs,
)
from .runner import restrict_rows_to_memory
from .storage import Store

__all__ = [
    "ANALYSES",
    "DEFAULT_SENS_REFS",
    "FLAG_COLUMNS",
    "evaluate_sensitivity",
    "main",
    "merge_sensitivity_flags",
    "restrict_rows_to_common_scores",
]

ANALYSES: tuple[str, ...] = ("base", "S1", "S1b", "S2")
FLAG_COLUMNS: tuple[str, ...] = (
    "hadm_id",
    "day_index",
    "adm_unconfirmed_workup",
    "last_day_before_unconfirmed_workup",
    "y_any_workup",
)
DEFAULT_SENS_REFS: tuple[tuple[str, str, int], ...] = (("no_memory", "both", -1),)

_SENS_METRICS_COLS = [
    "analysis", "subset", "condition", "variant", "budget",
    "n_rows", "n_pos", "sum_w", "prev_w", "auroc", "auroc_lo", "auroc_hi",
    "auprc", "n_boot_valid",
]
_SENS_PAIRED_COLS = [
    "analysis", "subset", "condition", "variant", "budget",
    "ref_condition", "ref_variant", "ref_budget",
    "n_rows", "n_pos", "auroc", "auroc_ref", "diff", "diff_lo", "diff_hi",
    "share_boot_gt0", "n_boot_valid",
]
_SENS_SUMMARY_COLS = [
    "analysis", "subset", "condition", "variant", "budget",
    "n_rows", "n_pos", "auroc", "auroc_lo", "auroc_hi", "auprc",
    "paired_n_rows", "auroc_ref", "diff_vs_no_memory", "diff_lo", "diff_hi",
    "share_boot_gt0",
]


def _read_parquet_any(path: str | Path) -> pd.DataFrame:
    """Read a single parquet file or a directory/GCS prefix of parquet parts."""
    s = str(path).rstrip("/")
    if s.endswith(".parquet"):
        parent, _, name = s.rpartition("/")
        if not parent:
            parent = "."
        return Store(parent).read_parquet(name)
    return Store(s).read_parquet("")


def _load_scores_any(path: str | Path) -> tuple[pd.DataFrame, int]:
    """Load score parquet(s) from a local file/dir or gs:// prefix and deduplicate."""
    df = _read_parquet_any(path)
    n0 = len(df)
    df = df.drop_duplicates(ROW_KEY + SCORE_KEY, keep="last").reset_index(drop=True)
    return df, n0 - len(df)


def merge_sensitivity_flags(rows: pd.DataFrame, flags: pd.DataFrame, stage: str) -> pd.DataFrame:
    """Validate and left-join ``flags`` onto ``rows``, asserting full coverage on stage rows."""
    missing = set(FLAG_COLUMNS) - set(flags.columns)
    if missing:
        raise ValueError(f"flags is missing columns: {sorted(missing)}")
    fl = flags[list(FLAG_COLUMNS)].copy()
    if fl.duplicated(ROW_KEY).any():
        raise ValueError("(hadm_id, day_index) is not unique in flags")

    # Validate stage rows first so bad weights/labels fail loudly with evaluate.py's rules.
    stage_sel = select_stage_rows(rows, stage)
    stage_keys = set(zip(stage_sel["hadm_id"].astype(int), stage_sel["day_index"].astype(int)))

    # Drop any pre-existing flag columns on rows before joining.
    flag_vals = [c for c in FLAG_COLUMNS if c not in ROW_KEY]
    base_cols = [c for c in rows.columns if c not in flag_vals]
    merged = rows[base_cols].merge(fl, on=ROW_KEY, how="left")

    in_stage = np.array(
        [(int(h), int(d)) in stage_keys for h, d in zip(merged["hadm_id"], merged["day_index"])],
        dtype=bool,
    )
    st = merged.loc[in_stage]
    for col in flag_vals:
        if st[col].isna().any():
            raise ValueError(
                f"{int(st[col].isna().sum())} stage-{stage} rows are missing flag column {col!r}"
            )
    if not st["y_any_workup"].isin([0, 1]).all():
        raise ValueError("y_any_workup must be 0/1 on all stage rows")

    last_unconf = st["last_day_before_unconfirmed_workup"].astype(bool)
    adm_unconf = st["adm_unconfirmed_workup"].astype(bool)
    y_orig = st["y"].astype(int)
    y_any = st["y_any_workup"].astype(int)

    if (last_unconf & ~adm_unconf).any():
        raise ValueError("last_day_before_unconfirmed_workup=True requires adm_unconfirmed_workup=True")
    if ((y_orig == 1) & last_unconf).any():
        raise ValueError("y=1 and last_day_before_unconfirmed_workup=True must not overlap")
    expected_y_any = np.where((y_orig == 1) | last_unconf, 1, 0)
    if not np.array_equal(y_any.to_numpy(), expected_y_any):
        raise ValueError("y_any_workup must equal 1 iff (y == 1 or last_day_before_unconfirmed_workup)")

    # Normalise dtypes on the full frame (fill non-stage rows safely to avoid object dtype).
    merged["adm_unconfirmed_workup"] = merged["adm_unconfirmed_workup"].fillna(False).astype(bool)
    merged["last_day_before_unconfirmed_workup"] = (
        merged["last_day_before_unconfirmed_workup"].fillna(False).astype(bool)
    )
    merged["y_any_workup"] = merged["y_any_workup"].fillna(0).astype(np.int8)
    return merged


def restrict_rows_to_common_scores(rows: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    """Keep only rows with a finite score in every (condition, variant, budget) key."""
    if scores.empty:
        return rows.iloc[0:0].copy()
    fin = scores[np.isfinite(scores["score"].to_numpy(float))]
    keys: set[tuple[int, int]] | None = None
    for _, g in fin.groupby(SCORE_KEY, sort=False):
        kset = set(zip(g["hadm_id"].astype(int), g["day_index"].astype(int)))
        keys = kset if keys is None else keys & kset
    if not keys:
        return rows.iloc[0:0].copy()
    mask = np.array(
        [(int(h), int(d)) in keys for h, d in zip(rows["hadm_id"], rows["day_index"])],
        dtype=bool,
    )
    return rows.loc[mask].reset_index(drop=True)


def _apply_analysis(merged_rows: pd.DataFrame, analysis: str) -> pd.DataFrame:
    if analysis == "base":
        return merged_rows.copy()
    if analysis == "S1":
        return merged_rows.loc[~merged_rows["last_day_before_unconfirmed_workup"]].reset_index(drop=True)
    if analysis == "S1b":
        return merged_rows.loc[~merged_rows["adm_unconfirmed_workup"]].reset_index(drop=True)
    if analysis == "S2":
        out = merged_rows.copy()
        out["y"] = out["y_any_workup"].astype(np.int8)
        return out
    raise ValueError(f"unknown sensitivity analysis {analysis!r}; expected one of {ANALYSES}")


def evaluate_sensitivity(
    rows: pd.DataFrame,
    scores: pd.DataFrame,
    flags: pd.DataFrame,
    *,
    stage: str = "s0",
    n_boot: int = 1000,
    seed: int = 0,
    ref_conditions: Iterable[Sequence] = DEFAULT_SENS_REFS,
    analyses: Sequence[str] = ANALYSES,
    restrict_keys: set[tuple[int, int]] | None = None,
    restrict_hadm_ids: Iterable[int] | None = None,
    restrict_to_common: bool = False,
) -> dict[str, pd.DataFrame]:
    """Run ``base``, ``S1``, ``S1b``, and ``S2`` sensitivity analyses on scored rows.

    Returns aggregate-only DataFrames:
    - ``sensitivity_metrics``: pooled AUROC/AUPRC + 95% cluster-bootstrap CI
    - ``sensitivity_paired``:  pooled paired AUROC difference vs reference (default ``no_memory``)
    - ``sensitivity_summary``: compact joined view of pooled AUROC and Δ vs ``no_memory``
    """
    work_rows = rows.copy()
    if restrict_hadm_ids is not None:
        keep_h = {int(h) for h in restrict_hadm_ids}
        work_rows = work_rows[work_rows["hadm_id"].astype(int).isin(keep_h)].reset_index(drop=True)
    if restrict_keys is not None:
        mask = np.array(
            [(int(h), int(d)) in restrict_keys for h, d in zip(work_rows["hadm_id"], work_rows["day_index"])],
            dtype=bool,
        )
        work_rows = work_rows.loc[mask].reset_index(drop=True)
    if restrict_to_common:
        work_rows = restrict_rows_to_common_scores(work_rows, scores)
    if work_rows.empty:
        raise ValueError("no rows left after applying row restrictions")

    merged = merge_sensitivity_flags(work_rows, flags, stage)
    refs = tuple(ref_conditions)

    metric_parts: list[pd.DataFrame] = []
    paired_parts: list[pd.DataFrame] = []

    for analysis in analyses:
        df_a = _apply_analysis(merged, analysis)
        res = evaluate(df_a, scores, stage=stage, n_boot=n_boot, seed=seed, ref_conditions=refs)

        m = res["metrics"]
        m_pool = m.loc[m["group"] == "all"].drop(columns=["group"]).copy()
        m_pool.insert(0, "analysis", analysis)
        metric_parts.append(m_pool[_SENS_METRICS_COLS])

        p = res["paired"]
        p_pool = p.loc[p["group"] == "all"].drop(columns=["group"]).copy()
        p_pool.insert(0, "analysis", analysis)
        paired_parts.append(p_pool[_SENS_PAIRED_COLS])

    sens_metrics = (
        pd.concat(metric_parts, ignore_index=True)
        if metric_parts
        else pd.DataFrame(columns=_SENS_METRICS_COLS)
    )
    sens_paired = (
        pd.concat(paired_parts, ignore_index=True)
        if paired_parts
        else pd.DataFrame(columns=_SENS_PAIRED_COLS)
    )

    # Compact summary: pooled AUROC + paired diff vs no_memory:both:-1
    nm_paired = sens_paired[
        (sens_paired["ref_condition"] == "no_memory")
        & (sens_paired["ref_variant"] == "both")
        & (sens_paired["ref_budget"] == -1)
    ][
        [
            "analysis", "subset", "condition", "variant", "budget",
            "n_rows", "auroc_ref", "diff", "diff_lo", "diff_hi", "share_boot_gt0",
        ]
    ].rename(columns={"n_rows": "paired_n_rows", "diff": "diff_vs_no_memory"})

    summary = sens_metrics[
        [
            "analysis", "subset", "condition", "variant", "budget",
            "n_rows", "n_pos", "auroc", "auroc_lo", "auroc_hi", "auprc",
        ]
    ].merge(
        nm_paired,
        on=["analysis", "subset", "condition", "variant", "budget"],
        how="left",
    )[_SENS_SUMMARY_COLS]

    out = {
        "sensitivity_metrics": sens_metrics,
        "sensitivity_paired": sens_paired,
        "sensitivity_summary": summary,
    }
    for name, df in out.items():
        leaked = ID_COLUMNS & set(df.columns)
        if leaked:
            raise ValueError(f"table {name!r} contains id columns {sorted(leaked)}")
    return out


def _write_outputs_any(result: dict[str, pd.DataFrame], out_dir: str | Path) -> list[str]:
    """Write aggregate CSVs to a local directory or gs:// prefix (guarded against ID columns)."""
    out_str = str(out_dir)
    if out_str.startswith("gs://"):
        store = Store(out_str)
        written: list[str] = []
        with tempfile.TemporaryDirectory() as tmp:
            paths = write_outputs(result, tmp)
            for p in paths:
                with open(p, "rb") as f:
                    store.write_bytes(p.name, f.read())
                written.append(store.url(p.name))
        return written
    return [str(p) for p in write_outputs(result, out_str)]


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m memstudy.evaluate_sensitivity",
        description="Unconfirmed-workup sensitivity evaluation (base, S1, S1b, S2; aggregates only).",
    )
    ap.add_argument("--rows", required=True, help="ms_days parquet file, dir, or gs:// prefix")
    ap.add_argument("--scores", required=True, help="scores parquet file, dir, or gs:// prefix")
    ap.add_argument("--flags", required=True, help="ms_sens_flags parquet file, dir, or gs:// prefix")
    ap.add_argument("--stage", choices=sorted(STAGE_WEIGHT), default="s0")
    ap.add_argument("--out", required=True, help="output directory or gs:// prefix for aggregate CSVs")
    ap.add_argument("--restrict-to-memory", default=None,
                    help="comma-separated memory systems (e.g. mem0,letta,cognee); restrict rows "
                         "to the exact (hadm_id, day_index) intersection processed in phase A")
    ap.add_argument("--memory-dir", default=None,
                    help="override MS_MEMORY_DIR when --restrict-to-memory is passed")
    ap.add_argument("--restrict-to-common", action="store_true", default=False,
                    help="restrict rows to the intersection of finite scored rows across all keys")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    rows = _read_parquet_any(args.rows)
    scores, n_dup = _load_scores_any(args.scores)
    flags = _read_parquet_any(args.flags)

    if args.restrict_to_memory:
        rows = restrict_rows_to_memory(rows, args.restrict_to_memory, memory_dir=args.memory_dir)

    result = evaluate_sensitivity(
        rows,
        scores,
        flags,
        stage=args.stage,
        n_boot=args.n_boot,
        seed=args.seed,
        restrict_to_common=bool(args.restrict_to_common),
    )

    print(
        f"[evaluate_sensitivity] stage={args.stage} score_rows={len(scores)} "
        f"duplicates_dropped={n_dup} restrict_to_memory={args.restrict_to_memory} "
        f"restrict_to_common={bool(args.restrict_to_common)}"
    )
    summary = result["sensitivity_summary"]
    with pd.option_context("display.width", 220, "display.max_rows", 500):
        print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    written = _write_outputs_any(result, args.out)
    print(f"wrote {len(written)} tables: " + ", ".join(os.path.basename(p) for p in written))
    return 0


if __name__ == "__main__":
    sys.exit(main())
