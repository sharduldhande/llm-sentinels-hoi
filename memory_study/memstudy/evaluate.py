"""Weighted evaluation of patient-day scores for next-day hospital-onset infection.

Every scored patient-day is identified by ``(hadm_id, day_index)`` and carries an
inverse-probability weight from the sampling design. Each scoring *key*
``(condition, variant, budget)`` gives one score per row. This module computes:

- ``metrics``: weighted AUROC / AUPRC pooled and within day groups, with a
  subject-cluster bootstrap CI for AUROC;
- ``paired``: AUROC differences against reference keys on shared rows, with a paired
  subject-cluster bootstrap;
- ``efficiency``: (cond - floor) / (ceiling - floor) for budgeted keys;
- ``diagnostics``: score degeneracy and prompt-token summaries.

Only aggregates are returned or written; nothing here prints or writes row ids.

Bootstrap design: subjects are drawn with replacement once per draw, giving a
``(n_boot, n_subjects)`` matrix of multiplicities. A bootstrap AUROC for any subset of
rows is the weighted AUROC with row weights ``w * multiplicity(subject)``, so the same
draws are reused for every key, group and comparison (which also makes comparisons
paired). Each AUROC over all draws is computed with one sort plus vectorised
segment sums, chunked over draws.

CLI::

    python -m memstudy.evaluate --rows rows.parquet --scores scores_dir_or_file \
        --stage s0 --out out_dir
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.metrics import average_precision_score

__all__ = [
    "GROUPS",
    "ClusterBootstrap",
    "day_group",
    "day_groups",
    "evaluate",
    "load_scores",
    "main",
    "select_stage_rows",
    "weighted_auprc",
    "weighted_auroc",
    "write_outputs",
]

ROW_KEY = ["hadm_id", "day_index"]
SCORE_KEY = ["condition", "variant", "budget"]
SCORE_COLUMNS = ROW_KEY + SCORE_KEY + ["score", "prompt_tokens", "truncated"]
GROUPS: tuple[str, ...] = ("all", "2-3", "4-7", "8-14", "15+")
STAGE_WEIGHT = {"s0": "w_s0", "s1": "w_s1"}
ID_COLUMNS = frozenset({"hadm_id", "subject_id", "day_index"})
DEFAULT_REFS: tuple[tuple[str, str, int], ...] = (
    ("no_memory", "both", -1),
    ("full_history", "both", -1),
)
EFFICIENCY_EPS = 1e-9

Key = tuple[str, str, int]


# ---------------------------------------------------------------------------
# Core metrics
# ---------------------------------------------------------------------------


def _validate_inputs(
    y: ArrayLike, score: ArrayLike, w: ArrayLike | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(y_bool, score_float, w_float)`` after shape and value checks."""
    y_arr = np.asarray(y)
    s_arr = np.asarray(score, dtype=float)
    w_arr = np.ones(s_arr.shape, dtype=float) if w is None else np.asarray(w, dtype=float)
    if not (y_arr.ndim == s_arr.ndim == w_arr.ndim == 1):
        raise ValueError("y, score and w must be 1-D")
    if not (len(y_arr) == len(s_arr) == len(w_arr)):
        raise ValueError("y, score and w must have the same length")
    if len(y_arr) and not np.isin(y_arr, (0, 1)).all():
        raise ValueError("y must contain only 0/1")
    if not np.isfinite(s_arr).all():
        raise ValueError("score contains NaN or inf")
    if not np.isfinite(w_arr).all() or (w_arr < 0).any():
        raise ValueError("weights must be finite and non-negative")
    return y_arr.astype(bool), s_arr, w_arr


def _tie_starts(sorted_scores: np.ndarray) -> np.ndarray:
    """Start index of each run of equal values in an ascending-sorted array."""
    if len(sorted_scores) == 0:
        return np.zeros(0, dtype=np.intp)
    change = np.empty(len(sorted_scores), dtype=bool)
    change[0] = True
    np.not_equal(sorted_scores[1:], sorted_scores[:-1], out=change[1:])
    return np.flatnonzero(change)


def _auroc_sorted(wp: np.ndarray, wn: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """Weighted AUROC for each row of ``wp``/``wn``.

    ``wp`` and ``wn`` are ``(k, n)`` positive / negative weights with columns sorted by
    ascending score; ``starts`` marks the tie blocks. For each block v with positive
    weight P_v and negative weight N_v, the numerator is
    ``P_v * (negative weight strictly below v + 0.5 * N_v)``.
    """
    k = wp.shape[0]
    if wp.shape[1] == 0:
        return np.full(k, np.nan)
    pos = np.add.reduceat(wp, starts, axis=1)
    neg = np.add.reduceat(wn, starts, axis=1)
    cum_neg = np.cumsum(neg, axis=1)
    below = np.zeros_like(neg)
    below[:, 1:] = cum_neg[:, :-1]
    num = (pos * (below + 0.5 * neg)).sum(axis=1)
    den = pos.sum(axis=1) * cum_neg[:, -1]
    out = np.full(k, np.nan)
    ok = den > 0
    out[ok] = num[ok] / den[ok]
    return out


def weighted_auroc(y: ArrayLike, score: ArrayLike, w: ArrayLike | None = None) -> float:
    """Exact weighted AUROC with ties counted as one half.

    AUROC = sum_{i pos, j neg} w_i w_j ([s_i > s_j] + 0.5 [s_i == s_j])
            / (sum_{pos} w_i * sum_{neg} w_j).

    Runs in O(n log n) (one sort, then per-tie-block sums). ``w=None`` means unit
    weights. Returns NaN when either class has zero total weight.
    """
    yb, s, wt = _validate_inputs(y, score, w)
    order = np.argsort(s, kind="mergesort")
    starts = _tie_starts(s[order])
    wp = np.where(yb, wt, 0.0)[order]
    wn = np.where(yb, 0.0, wt)[order]
    return float(_auroc_sorted(wp[None, :], wn[None, :], starts)[0])


def weighted_auprc(y: ArrayLike, score: ArrayLike, w: ArrayLike | None = None) -> float:
    """Weighted average precision (step-wise, as sklearn's ``average_precision_score``).

    Returns NaN when the positive class has zero total weight.
    """
    yb, s, wt = _validate_inputs(y, score, w)
    if wt[yb].sum() <= 0:
        return float("nan")
    return float(average_precision_score(yb.astype(int), s, sample_weight=wt))


_GROUP_LABELS = np.array(["1", "2-3", "4-7", "8-14", "15+"], dtype=object)
_GROUP_UPPER = np.array([1, 3, 7, 14])


def day_group(day_index: int) -> str:
    """Map a hospital day (>= 1) to "1", "2-3", "4-7", "8-14" or "15+"."""
    d = int(day_index)
    if d < 1:
        raise ValueError(f"day_index must be >= 1, got {d}")
    return str(_GROUP_LABELS[np.searchsorted(_GROUP_UPPER, d, side="left")])


def day_groups(day_index: ArrayLike) -> np.ndarray:
    """Vectorised :func:`day_group`; returns an object array of labels."""
    d = np.asarray(day_index, dtype=np.int64)
    if (d < 1).any():
        raise ValueError("day_index must be >= 1")
    return _GROUP_LABELS[np.searchsorted(_GROUP_UPPER, d, side="left")]


# ---------------------------------------------------------------------------
# Row selection and bootstrap
# ---------------------------------------------------------------------------


def select_stage_rows(rows: pd.DataFrame, stage: str) -> pd.DataFrame:
    """Scored rows for a stage, with columns hadm_id, subject_id, day_index, y, w.

    ``stage="s1"`` keeps ``scored`` rows weighted by ``w_s1``; ``stage="s0"`` also
    requires ``in_stage0`` and uses ``w_s0``. Raises if a kept row has a missing or
    negative weight, if y is not 0/1, or if (hadm_id, day_index) is not unique.
    """
    if stage not in STAGE_WEIGHT:
        raise ValueError(f"stage must be one of {sorted(STAGE_WEIGHT)}, got {stage!r}")
    wcol = STAGE_WEIGHT[stage]
    needed = {"hadm_id", "subject_id", "day_index", "y", "scored", wcol}
    if stage == "s0":
        needed.add("in_stage0")
    missing = needed - set(rows.columns)
    if missing:
        raise ValueError(f"rows is missing columns: {sorted(missing)}")
    mask = rows["scored"].fillna(False).astype(bool)
    if stage == "s0":
        mask &= rows["in_stage0"].fillna(False).astype(bool)
    sel_cols = ["hadm_id", "subject_id", "day_index", "y", wcol]
    has_cx72h = "cx_72h" in rows.columns
    if has_cx72h:
        sel_cols.append("cx_72h")
    sel = rows.loc[mask, sel_cols]
    sel = sel.rename(columns={wcol: "w"}).reset_index(drop=True)
    if sel["w"].isna().any():
        raise ValueError(f"{int(sel['w'].isna().sum())} selected rows have a null {wcol}")
    if (sel["w"] < 0).any() or not np.isfinite(sel["w"].to_numpy(float)).all():
        raise ValueError(f"{wcol} must be finite and non-negative")
    if not sel["y"].isin([0, 1]).all():
        raise ValueError("y must be 0/1 on selected rows")
    if has_cx72h:
        if sel["cx_72h"].isna().any():
            raise ValueError(f"{int(sel['cx_72h'].isna().sum())} selected rows have a null cx_72h")
        sel["cx_72h"] = sel["cx_72h"].astype(bool)
    if sel.duplicated(ROW_KEY).any():
        raise ValueError("(hadm_id, day_index) is not unique in rows")
    sel["y"] = sel["y"].astype(np.int8)
    sel["w"] = sel["w"].astype(float)
    return sel


class ClusterBootstrap:
    """Subject-cluster bootstrap shared across keys, groups and comparisons.

    Parameters
    ----------
    subject_ids:
        Subject id of every row in the analysis frame (positionally aligned).
    n_boot, seed:
        Number of draws and RNG seed. ``n_boot=0`` disables the bootstrap.
    chunk:
        Draws processed per vectorised block (bounds memory to ``chunk * n_rows``).

    Attributes
    ----------
    counts:
        ``(n_boot, n_subjects)`` multiplicity of each subject in each draw.
    row_subject:
        Index into the subject axis of ``counts`` for every row.
    """

    def __init__(
        self, subject_ids: ArrayLike, n_boot: int, seed: int = 0, chunk: int = 200
    ) -> None:
        uniq, inv = np.unique(np.asarray(subject_ids), return_inverse=True)
        self.row_subject = inv.astype(np.intp)
        self.n_subjects = len(uniq)
        self.n_boot = int(n_boot)
        self.chunk = int(chunk)
        rng = np.random.default_rng(seed)
        if self.n_boot > 0 and self.n_subjects > 0:
            draws = rng.integers(0, self.n_subjects, size=(self.n_boot, self.n_subjects))
            flat = draws + np.arange(self.n_boot)[:, None] * self.n_subjects
            self.counts = (
                np.bincount(flat.ravel(), minlength=self.n_boot * self.n_subjects)
                .reshape(self.n_boot, self.n_subjects)
                .astype(np.float64)
            )
        else:
            self.counts = np.zeros((self.n_boot, self.n_subjects))

    def auroc(
        self, rid: np.ndarray, y: np.ndarray, score: np.ndarray, w: np.ndarray
    ) -> np.ndarray:
        """Bootstrap weighted AUROC for rows ``rid`` (positions in the analysis frame).

        ``y``, ``score`` and ``w`` are aligned with ``rid``. Returns ``(n_boot,)``,
        NaN for draws in which a class has no weight.
        """
        if self.n_boot == 0:
            return np.zeros(0)
        order = np.argsort(score, kind="mergesort")
        starts = _tie_starts(score[order])
        subj = self.row_subject[rid[order]]
        yb = y[order].astype(bool)
        wp = np.where(yb, w[order], 0.0)
        wn = np.where(yb, 0.0, w[order])
        out = np.empty(self.n_boot)
        for lo in range(0, self.n_boot, self.chunk):
            c = self.counts[lo : lo + self.chunk][:, subj]
            out[lo : lo + self.chunk] = _auroc_sorted(c * wp, c * wn, starts)
        return out


def _percentile_ci(draws: np.ndarray) -> tuple[float, float, int]:
    """95% percentile interval over finite draws, plus the number of finite draws."""
    finite = draws[np.isfinite(draws)]
    if len(finite) == 0:
        return float("nan"), float("nan"), 0
    lo, hi = np.percentile(finite, [2.5, 97.5])
    return float(lo), float(hi), int(len(finite))


# ---------------------------------------------------------------------------
# evaluate()
# ---------------------------------------------------------------------------


def _check_scores(scores: pd.DataFrame) -> pd.DataFrame:
    missing = set(SCORE_COLUMNS) - set(scores.columns)
    if missing:
        raise ValueError(f"scores is missing columns: {sorted(missing)}")
    opt = [c for c in ("lp_yes", "lp_no") if c in scores.columns]
    sc = scores[SCORE_COLUMNS + opt].copy()
    sc["condition"] = sc["condition"].astype(str)
    sc["variant"] = sc["variant"].astype(str)
    sc["budget"] = sc["budget"].astype(np.int64)
    sc["score"] = sc["score"].astype(float)
    for c in opt:
        sc[c] = sc[c].astype(float)
    dup = sc.duplicated(ROW_KEY + SCORE_KEY)
    if dup.any():
        raise ValueError(
            f"scores has {int(dup.sum())} duplicate (row, condition, variant, budget) "
            "entries; deduplicate first (load_scores keeps the last)"
        )
    return sc


def _normalise_key(key: Sequence) -> Key:
    condition, variant, budget = key
    return (str(condition), str(variant), int(budget))


def _histogram_string(score: np.ndarray, bins: int = 10) -> str:
    """Coarse equal-width histogram over [min, max] as ``"[lo, hi]: c1 c2 ..."``."""
    if len(score) == 0:
        return ""
    lo, hi = float(score.min()), float(score.max())
    if hi > lo:
        counts, _ = np.histogram(score, bins=bins, range=(lo, hi))
    else:
        counts = np.zeros(bins, dtype=int)
        counts[0] = len(score)
    return f"[{lo:.4g}, {hi:.4g}]: " + " ".join(str(int(c)) for c in counts)


class _Evaluator:
    """Holds the analysis frame, per-key score vectors and a bootstrap cache."""

    def __init__(self, base: pd.DataFrame, sc: pd.DataFrame, n_boot: int, seed: int):
        self.n_base = len(base)
        self.y = base["y"].to_numpy(np.int8)
        self.w = base["w"].to_numpy(float)
        self.group = day_groups(base["day_index"].to_numpy())
        self.cx_72h = base["cx_72h"].to_numpy(bool) if "cx_72h" in base.columns else None
        self.boot = ClusterBootstrap(base["subject_id"].to_numpy(), n_boot, seed)
        rid_frame = base[ROW_KEY].assign(_rid=np.arange(len(base)))
        merged = sc.merge(rid_frame, on=ROW_KEY, how="inner")
        merged = merged.sort_values(SCORE_KEY + ["_rid"], kind="mergesort")
        self.keys: list[Key] = []
        self.rid: dict[Key, np.ndarray] = {}  # rows with a finite score
        self.score: dict[Key, np.ndarray] = {}  # length n_base, NaN where absent
        self.frames: dict[Key, pd.DataFrame] = {}  # all joined rows (for diagnostics)
        for raw_key, g in merged.groupby(SCORE_KEY, sort=True):
            key = _normalise_key(raw_key)
            full = np.full(len(base), np.nan)
            full[g["_rid"].to_numpy()] = g["score"].to_numpy(float)
            self.keys.append(key)
            self.score[key] = full
            self.rid[key] = np.flatnonzero(np.isfinite(full))
            self.frames[key] = g
        self._cache: dict[tuple[Key, bytes], np.ndarray] = {}

    def subset_rids(self, subset: str) -> np.ndarray:
        if subset == "all":
            return np.arange(self.n_base, dtype=np.intp)
        if subset == "primary":
            if self.cx_72h is None:
                return np.arange(self.n_base, dtype=np.intp)
            return np.flatnonzero(~self.cx_72h)
        raise ValueError(f"unknown subset {subset!r}")

    def point(self, key: Key, rid: np.ndarray) -> float:
        return weighted_auroc(self.y[rid], self.score[key][rid], self.w[rid])

    def draws(self, key: Key, rid: np.ndarray) -> np.ndarray:
        cache_key = (key, rid.tobytes())
        if cache_key not in self._cache:
            self._cache[cache_key] = self.boot.auroc(
                rid, self.y[rid], self.score[key][rid], self.w[rid]
            )
        return self._cache[cache_key]

    def common(self, *keys: Key) -> np.ndarray:
        rid = self.rid[keys[0]]
        for k in keys[1:]:
            rid = np.intersect1d(rid, self.rid[k], assume_unique=True)
        return rid


_METRICS_COLUMNS = [
    "subset", "condition", "variant", "budget", "group",
    "n_rows", "n_pos", "sum_w", "prev_w", "auroc", "auroc_lo", "auroc_hi",
    "auprc", "n_boot_valid",
]
_PAIRED_COLUMNS = [
    "subset", "condition", "variant", "budget", "ref_condition", "ref_variant", "ref_budget",
    "group", "n_rows", "n_pos", "auroc", "auroc_ref", "diff", "diff_lo", "diff_hi",
    "share_boot_gt0", "n_boot_valid",
]
_EFFICIENCY_COLUMNS = [
    "subset", "condition", "variant", "budget", "n_rows", "n_pos", "auroc", "auroc_floor",
    "auroc_ceiling", "gap", "efficiency", "efficiency_lo", "efficiency_hi", "n_boot_valid",
]
_DIAGNOSTICS_COLUMNS = [
    "subset", "condition", "variant", "budget", "n_rows", "n_nan_score",
    "n_distinct_scores", "share_at_mode", "prob_mass_mean", "prob_mass_p05",
    "brier_w", "spearman_score_tokens", "prompt_tokens_mean", "prompt_tokens_median",
    "prompt_tokens_p90", "prompt_tokens_max", "share_truncated", "score_hist",
]
_LENGTH_TERTILE_COLUMNS = [
    "subset", "tertile", "fh_tokens_min", "fh_tokens_max", "condition", "variant", "budget",
    "n_rows", "n_pos", "auroc", "auroc_lo", "auroc_hi", "auprc",
    "ref_condition", "ref_variant", "ref_budget", "auroc_ref",
    "diff_vs_ref", "diff_lo", "diff_hi", "share_boot_gt0", "n_boot_valid",
]
TERTILE_LABELS: tuple[str, ...] = ("T1_short", "T2_mid", "T3_long")


def _metrics_table(ev: _Evaluator, subset: str, sub_rid: np.ndarray) -> pd.DataFrame:
    out = []
    for key in ev.keys:
        rid_key = np.intersect1d(ev.rid[key], sub_rid, assume_unique=True)
        for g in GROUPS:
            rid = rid_key if g == "all" else rid_key[ev.group[rid_key] == g]
            y, w, s = ev.y[rid], ev.w[rid], ev.score[key][rid]
            sum_w = float(w.sum())
            lo, hi, nb = _percentile_ci(ev.draws(key, rid))
            out.append(
                {
                    "subset": subset,
                    "condition": key[0],
                    "variant": key[1],
                    "budget": key[2],
                    "group": g,
                    "n_rows": int(len(rid)),
                    "n_pos": int(y.sum()),
                    "sum_w": sum_w,
                    "prev_w": float(w[y == 1].sum() / sum_w) if sum_w > 0 else np.nan,
                    "auroc": weighted_auroc(y, s, w),
                    "auroc_lo": lo,
                    "auroc_hi": hi,
                    "auprc": weighted_auprc(y, s, w),
                    "n_boot_valid": nb,
                }
            )
    return pd.DataFrame(out, columns=_METRICS_COLUMNS)


def _paired_table(
    ev: _Evaluator, refs: list[Key], subset: str, sub_rid: np.ndarray
) -> pd.DataFrame:
    out = []
    for ref in refs:
        for key in ev.keys:
            if key == ref:
                continue
            rid_all = np.intersect1d(ev.common(key, ref), sub_rid, assume_unique=True)
            for g in GROUPS:
                rid = rid_all if g == "all" else rid_all[ev.group[rid_all] == g]
                a, b = ev.point(key, rid), ev.point(ref, rid)
                diff_draws = ev.draws(key, rid) - ev.draws(ref, rid)
                lo, hi, nb = _percentile_ci(diff_draws)
                finite = diff_draws[np.isfinite(diff_draws)]
                out.append(
                    {
                        "subset": subset,
                        "condition": key[0],
                        "variant": key[1],
                        "budget": key[2],
                        "ref_condition": ref[0],
                        "ref_variant": ref[1],
                        "ref_budget": ref[2],
                        "group": g,
                        "n_rows": int(len(rid)),
                        "n_pos": int(ev.y[rid].sum()),
                        "auroc": a,
                        "auroc_ref": b,
                        "diff": a - b,
                        "diff_lo": lo,
                        "diff_hi": hi,
                        "share_boot_gt0": float((finite > 0).mean()) if len(finite) else np.nan,
                        "n_boot_valid": nb,
                    }
                )
    return pd.DataFrame(out, columns=_PAIRED_COLUMNS)


def _efficiency_table(
    ev: _Evaluator, floor: Key | None, ceiling: Key | None, subset: str, sub_rid: np.ndarray
) -> pd.DataFrame:
    out = []
    if floor is None or ceiling is None:
        return pd.DataFrame(columns=_EFFICIENCY_COLUMNS)
    for key in ev.keys:
        if key[2] == -1:
            continue
        rid = np.intersect1d(ev.common(key, floor, ceiling), sub_rid, assume_unique=True)
        a_c, a_f, a_h = ev.point(key, rid), ev.point(floor, rid), ev.point(ceiling, rid)
        gap = a_h - a_f
        if not np.isfinite(gap) or gap <= EFFICIENCY_EPS:
            eff, lo, hi, nb = np.nan, np.nan, np.nan, 0
        else:
            eff = (a_c - a_f) / gap
            bf = ev.draws(floor, rid)
            denom = ev.draws(ceiling, rid) - bf
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = np.where(denom > EFFICIENCY_EPS, (ev.draws(key, rid) - bf) / denom, np.nan)
            lo, hi, nb = _percentile_ci(ratio)
        out.append(
            {
                "subset": subset,
                "condition": key[0],
                "variant": key[1],
                "budget": key[2],
                "n_rows": int(len(rid)),
                "n_pos": int(ev.y[rid].sum()),
                "auroc": a_c,
                "auroc_floor": a_f,
                "auroc_ceiling": a_h,
                "gap": gap,
                "efficiency": eff,
                "efficiency_lo": lo,
                "efficiency_hi": hi,
                "n_boot_valid": nb,
            }
        )
    return pd.DataFrame(out, columns=_EFFICIENCY_COLUMNS)


def _spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 2:
        return float("nan")
    sx = pd.Series(x[mask])
    sy = pd.Series(y[mask])
    if sx.nunique() < 2 or sy.nunique() < 2:
        return float("nan")
    return float(sx.corr(sy, method="spearman"))


def _weighted_brier(y: np.ndarray, score: np.ndarray, w: np.ndarray, is_log_odds: bool) -> float:
    sw = float(w.sum())
    if len(y) == 0 or sw <= 0:
        return float("nan")
    if is_log_odds or (score.min() < 0.0 or score.max() > 1.0):
        p = 1.0 / (1.0 + np.exp(-np.clip(score, -50.0, 50.0)))
    else:
        p = score
    return float(np.sum(w * (p - y) ** 2) / sw)


def _diagnostics_table(ev: _Evaluator, subset: str, sub_rid: np.ndarray) -> pd.DataFrame:
    out = []
    sub_mask = np.zeros(ev.n_base, dtype=bool)
    sub_mask[sub_rid] = True
    for key in ev.keys:
        g_all = ev.frames[key]
        g = g_all.loc[sub_mask[g_all["_rid"].to_numpy()]]
        s = g["score"].to_numpy(float)
        finite = s[np.isfinite(s)]
        tokens = g["prompt_tokens"].to_numpy(float)
        if len(finite):
            _, counts = np.unique(finite, return_counts=True)
            n_distinct, share_mode = int(len(counts)), float(counts.max() / len(finite))
        else:
            n_distinct, share_mode = 0, np.nan
        has_tok = np.isfinite(tokens).any()
        has_lp = "lp_yes" in g.columns and "lp_no" in g.columns
        if has_lp:
            ly = g["lp_yes"].to_numpy(float)
            ln = g["lp_no"].to_numpy(float)
            ok_lp = np.isfinite(ly) & np.isfinite(ln)
            if ok_lp.any():
                mass = np.exp(ly[ok_lp]) + np.exp(ln[ok_lp])
                prob_mass_mean = float(np.mean(mass))
                prob_mass_p05 = float(np.percentile(mass, 5))
            else:
                prob_mass_mean, prob_mass_p05 = np.nan, np.nan
        else:
            ok_lp = np.zeros(0, dtype=bool)
            prob_mass_mean, prob_mass_p05 = np.nan, np.nan
        rid = np.intersect1d(ev.rid[key], sub_rid, assume_unique=True)
        out.append(
            {
                "subset": subset,
                "condition": key[0],
                "variant": key[1],
                "budget": key[2],
                "n_rows": int(len(g)),
                "n_nan_score": int(len(s) - len(finite)),
                "n_distinct_scores": n_distinct,
                "share_at_mode": share_mode,
                "prob_mass_mean": prob_mass_mean,
                "prob_mass_p05": prob_mass_p05,
                "brier_w": _weighted_brier(
                    ev.y[rid], ev.score[key][rid], ev.w[rid], is_log_odds=bool(ok_lp.any())
                ),
                "spearman_score_tokens": _spearman_corr(s, tokens),
                "prompt_tokens_mean": float(np.nanmean(tokens)) if has_tok else np.nan,
                "prompt_tokens_median": float(np.nanmedian(tokens)) if has_tok else np.nan,
                "prompt_tokens_p90": float(np.nanpercentile(tokens, 90)) if has_tok else np.nan,
                "prompt_tokens_max": float(np.nanmax(tokens)) if has_tok else np.nan,
                "share_truncated": (
                    float(g["truncated"].fillna(False).astype(bool).mean()) if len(g) else np.nan
                ),
                "score_hist": _histogram_string(finite),
            }
        )
    return pd.DataFrame(out, columns=_DIAGNOSTICS_COLUMNS)


def _length_tertiles_table(
    ev: _Evaluator, floor: Key | None, ceiling: Key | None, subset: str, sub_rid: np.ndarray
) -> pd.DataFrame:
    """AUROC and paired lift vs floor within tertiles of full_history prompt length."""
    if ceiling is None or ceiling not in ev.frames:
        return pd.DataFrame(columns=_LENGTH_TERTILE_COLUMNS)
    sub_mask = np.zeros(ev.n_base, dtype=bool)
    sub_mask[sub_rid] = True
    fh_all = ev.frames[ceiling]
    fh_df = fh_all.loc[sub_mask[fh_all["_rid"].to_numpy()]]
    tok = fh_df["prompt_tokens"].to_numpy(float)
    rids_fh = fh_df["_rid"].to_numpy(np.intp)
    ok = np.isfinite(tok)
    if ok.sum() < 3:
        return pd.DataFrame(columns=_LENGTH_TERTILE_COLUMNS)
    rids_ok = rids_fh[ok]
    tok_ok = tok[ok]
    ranks = pd.Series(tok_ok).rank(method="first").to_numpy()
    tertile_codes = pd.cut(ranks, bins=3, labels=list(TERTILE_LABELS))
    tertile_rids: dict[str, np.ndarray] = {}
    tertile_bounds: dict[str, tuple[float, float]] = {}
    for lbl in TERTILE_LABELS:
        m = np.asarray(tertile_codes == lbl)
        tertile_rids[lbl] = np.sort(rids_ok[m])
        tertile_bounds[lbl] = (
            float(tok_ok[m].min()) if m.any() else np.nan,
            float(tok_ok[m].max()) if m.any() else np.nan,
        )
    out = []
    for lbl in TERTILE_LABELS:
        t_rid = tertile_rids[lbl]
        tmin, tmax = tertile_bounds[lbl]
        for key in ev.keys:
            rid = np.intersect1d(ev.rid[key], t_rid, assume_unique=True)
            y, w, s = ev.y[rid], ev.w[rid], ev.score[key][rid]
            lo, hi, nb_m = _percentile_ci(ev.draws(key, rid))
            auroc = weighted_auroc(y, s, w)
            auprc = weighted_auprc(y, s, w)
            if floor is not None and key != floor:
                rid_p = np.intersect1d(ev.common(key, floor), t_rid, assume_unique=True)
                a_p, b_p = ev.point(key, rid_p), ev.point(floor, rid_p)
                diff_draws = ev.draws(key, rid_p) - ev.draws(floor, rid_p)
                dlo, dhi, nb = _percentile_ci(diff_draws)
                finite = diff_draws[np.isfinite(diff_draws)]
                share_gt0 = float((finite > 0).mean()) if len(finite) else np.nan
                diff = a_p - b_p
                ref_c, ref_v, ref_b, auroc_ref = floor[0], floor[1], floor[2], b_p
            else:
                ref_c = floor[0] if floor is not None else ""
                ref_v = floor[1] if floor is not None else ""
                ref_b = floor[2] if floor is not None else -1
                auroc_ref = np.nan
                diff, dlo, dhi, share_gt0, nb = np.nan, np.nan, np.nan, np.nan, nb_m
            out.append(
                {
                    "subset": subset,
                    "tertile": lbl,
                    "fh_tokens_min": tmin,
                    "fh_tokens_max": tmax,
                    "condition": key[0],
                    "variant": key[1],
                    "budget": key[2],
                    "n_rows": int(len(rid)),
                    "n_pos": int(y.sum()),
                    "auroc": auroc,
                    "auroc_lo": lo,
                    "auroc_hi": hi,
                    "auprc": auprc,
                    "ref_condition": ref_c,
                    "ref_variant": ref_v,
                    "ref_budget": ref_b,
                    "auroc_ref": auroc_ref,
                    "diff_vs_ref": diff,
                    "diff_lo": dlo,
                    "diff_hi": dhi,
                    "share_boot_gt0": share_gt0,
                    "n_boot_valid": nb,
                }
            )
    return pd.DataFrame(out, columns=_LENGTH_TERTILE_COLUMNS)


def evaluate(
    rows: pd.DataFrame,
    scores: pd.DataFrame,
    stage: str = "s1",
    n_boot: int = 1000,
    seed: int = 0,
    ref_conditions: Iterable[Sequence] = DEFAULT_REFS,
) -> dict[str, pd.DataFrame]:
    """Evaluate every (condition, variant, budget) in ``scores`` on the stage's rows.

    Parameters
    ----------
    rows:
        Patient-day table (see module docstring); only ``scored`` rows of the stage are
        used (``select_stage_rows``). When ``cx_72h`` is present, every output table
        reports both ``subset="primary"`` (``cx_72h`` false) and ``subset="all"``; when
        absent, ``subset="all"`` only.
    scores:
        One row per (hadm_id, day_index, condition, variant, budget); must be free of
        duplicates. Scores for rows outside the stage are ignored. NaN scores are
        excluded from metrics and counted in ``diagnostics.n_nan_score``.
    stage:
        "s0" (``in_stage0`` subset, weight ``w_s0``) or "s1" (weight ``w_s1``).
    n_boot, seed:
        Subject-cluster bootstrap draws (shared by every table) and RNG seed.
    ref_conditions:
        Reference keys for ``paired``. For ``efficiency`` and ``length_tertiles`` the first
        is the floor (no memory) and the second the ceiling (full history).

    Returns
    -------
    dict with DataFrames ``metrics``, ``paired``, ``efficiency``, ``diagnostics``,
    ``length_tertiles``.
    All CIs are 95% percentile intervals over draws in which the metric is defined.
    Paired comparisons and efficiency use only the rows that all involved keys share.
    """
    base = select_stage_rows(rows, stage)
    sc = _check_scores(scores)
    ev = _Evaluator(base, sc, n_boot=n_boot, seed=seed)
    refs = [_normalise_key(r) for r in ref_conditions]
    present = [r for r in refs if r in ev.rid]
    floor = refs[0] if len(refs) >= 1 and refs[0] in ev.rid else None
    ceiling = refs[1] if len(refs) >= 2 and refs[1] in ev.rid else None
    subsets = (
        (("primary", ev.subset_rids("primary")), ("all", ev.subset_rids("all")))
        if ev.cx_72h is not None
        else (("all", ev.subset_rids("all")),)
    )
    return {
        "metrics": pd.concat(
            [_metrics_table(ev, name, rids) for name, rids in subsets], ignore_index=True
        ),
        "paired": pd.concat(
            [_paired_table(ev, present, name, rids) for name, rids in subsets], ignore_index=True
        ),
        "efficiency": pd.concat(
            [_efficiency_table(ev, floor, ceiling, name, rids) for name, rids in subsets],
            ignore_index=True,
        ),
        "diagnostics": pd.concat(
            [_diagnostics_table(ev, name, rids) for name, rids in subsets], ignore_index=True
        ),
        "length_tertiles": pd.concat(
            [_length_tertiles_table(ev, floor, ceiling, name, rids) for name, rids in subsets],
            ignore_index=True,
        ),
    }


# ---------------------------------------------------------------------------
# I/O and CLI
# ---------------------------------------------------------------------------


def write_outputs(result: dict[str, pd.DataFrame], out_dir: str | Path) -> list[Path]:
    """Write each result table to ``out_dir/<name>.csv``; returns the written paths.

    Refuses to write any table that contains a row-id column (hadm_id, subject_id,
    day_index), so only aggregates leave the process.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, df in result.items():
        leaked = ID_COLUMNS & set(df.columns)
        if leaked:
            raise ValueError(f"table {name!r} contains id columns {sorted(leaked)}")
        path = out / f"{name}.csv"
        df.to_csv(path, index=False)
        paths.append(path)
    return paths


def load_scores(path: str | Path) -> tuple[pd.DataFrame, int]:
    """Read a parquet file or a directory of ``*.parquet`` parts.

    Parts are read in sorted filename order and concatenated; duplicate
    (hadm_id, day_index, condition, variant, budget) entries keep the last one.
    Returns ``(scores, n_duplicates_dropped)``.
    """
    p = Path(path)
    if p.is_dir():
        files = sorted(p.glob("*.parquet"))
        if not files:
            raise FileNotFoundError(f"no *.parquet files in {p}")
        df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    else:
        df = pd.read_parquet(p)
    n_before = len(df)
    df = df.drop_duplicates(ROW_KEY + SCORE_KEY, keep="last").reset_index(drop=True)
    return df, n_before - len(df)


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        prog="python -m memstudy.evaluate",
        description="Weighted AUROC/AUPRC, paired bootstrap, efficiency and diagnostics.",
    )
    ap.add_argument("--rows", required=True, help="rows parquet file")
    ap.add_argument("--scores", required=True, help="scores parquet file or directory")
    ap.add_argument("--stage", choices=sorted(STAGE_WEIGHT), default="s1")
    ap.add_argument("--out", required=True, help="output directory for CSVs")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point. Prints aggregate lines only (counts and pooled AUROC)."""
    args = _parse_args(argv)
    rows = pd.read_parquet(args.rows)
    scores, n_dup = load_scores(args.scores)
    base = select_stage_rows(rows, args.stage)
    extra = ""
    if "cx_72h" in base.columns:
        prim = ~base["cx_72h"]
        extra = f" primary_rows={int(prim.sum())} primary_pos={int(base.loc[prim, 'y'].sum())}"
    print(
        f"stage={args.stage} rows={len(base)} positives={int(base['y'].sum())}{extra} "
        f"subjects={base['subject_id'].nunique()} "
        f"weighted_prevalence={base.loc[base['y'] == 1, 'w'].sum() / base['w'].sum():.4f}"
    )
    print(f"score rows loaded={len(scores)} duplicates_dropped={n_dup}")
    result = evaluate(rows, scores, stage=args.stage, n_boot=args.n_boot, seed=args.seed)
    pooled = result["metrics"].query("group == 'all'")[
        ["subset", "condition", "variant", "budget", "n_rows", "n_pos", "auroc", "auroc_lo",
         "auroc_hi", "auprc"]
    ]
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        print(pooled.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    paths = write_outputs(result, args.out)
    print(f"wrote {len(paths)} tables: " + ", ".join(p.name for p in paths))
    return 0


if __name__ == "__main__":
    sys.exit(main())
