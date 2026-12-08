"""Is a condition's effect on AUROC a prompt-length effect? Aggregates only, no GPU.

For every scored configuration on a fixed set of rows this reports, per subset
(``primary`` = no culture in the previous 72 h, ``all``):

- ``auroc``: weighted AUROC of the model's score.
- ``auroc_tokens``: weighted AUROC when the prompt's token count is used as the score. This is
  how well prompt length alone predicts the outcome under that configuration.
- ``auroc_resid``: weighted AUROC of the score after removing its linear relation with
  log(prompt tokens), fitted by weighted least squares inside the configuration. Length is partly
  a real signal (sicker patients have more data), so this is a lower bound on the model's skill
  beyond length, not a bias-free estimate.
- ``resid_gain``: ``auroc_resid`` minus ``auroc`` inside the configuration (how much of its own
  AUROC goes away with length).
- ``resid_diff``: ``auroc_resid`` minus the reference's ``auroc_resid`` on the same rows.

And for every configuration other than the reference (default ``no_memory``), on shared rows:

- ``shift_mean_pos`` / ``shift_mean_neg``: weighted mean of (score - reference score) on rows
  with and without the outcome. Equal shifts mean the added text moves every score the same way.
- ``auroc_shift``: weighted AUROC of that shift. 0.5 means the change the added text makes to a
  score carries no information about the outcome.
- ``spearman_shift_added_tokens``: rank correlation of the shift with the number of tokens added
  on top of the reference prompt.

Reading cautions. (1) The length fit is not symmetric across
configurations: the reference prompt is unbounded, so its length carries real severity signal, while
a 1K prompt is clipped to nearly one length. ``resid_diff`` therefore flatters heavily truncated
configurations; read it at 4K and 16K. (2) A shift that only weakens the reference score (score =
a * reference + noise with a < 1) also gives ``auroc_shift`` below 0.5 and a negative ``shift_gap``,
so these two show that the added text reduces separation, not that it adds misleading content.
(3) When the budget cuts today's block the prompt is shorter than the reference
(``share_shorter_than_ref``), and the shift then mixes added memory with removed data.
``prompt_tokens_mean``, ``added_tokens_mean`` and the rank correlation are unweighted.

Intervals are 95% percentile intervals from a subject-cluster bootstrap. The length fit is redone
inside every draw.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from .evaluate import ID_COLUMNS, ROW_KEY, SCORE_KEY, select_stage_rows, weighted_auroc

COLUMNS = [
    "subset", "condition", "variant", "budget", "n_rows", "n_pos",
    "prompt_tokens_mean", "auroc", "auroc_tokens", "auroc_resid", "auroc_resid_lo", "auroc_resid_hi",
    "resid_gain", "resid_gain_lo", "resid_gain_hi",
    "resid_diff", "resid_diff_lo", "resid_diff_hi",
    "added_tokens_mean", "share_shorter_than_ref", "shift_mean_pos", "shift_mean_neg", "shift_gap", "shift_gap_lo", "shift_gap_hi",
    "auroc_shift", "auroc_shift_lo", "auroc_shift_hi", "spearman_shift_added_tokens",
]


def residualize(score: np.ndarray, tokens: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Score minus its weighted least-squares fit on log(tokens). Rows with w == 0 do not fit."""
    x = np.log(np.maximum(tokens.astype(float), 1.0))
    sw = float(w.sum())
    if sw <= 0:
        return np.full_like(score, np.nan, dtype=float)
    mx, my = float((w * x).sum() / sw), float((w * score).sum() / sw)
    vx = float((w * (x - mx) ** 2).sum())
    slope = float((w * (x - mx) * (score - my)).sum() / vx) if vx > 0 else 0.0
    return score - (my + slope * (x - mx))


def _wmean(v: np.ndarray, w: np.ndarray) -> float:
    s = float(w.sum())
    return float((w * v).sum() / s) if s > 0 else float("nan")


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    ra, rb = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
    return float(np.corrcoef(ra, rb)[0, 1])


def _ci(draws: list[float]) -> tuple[float, float]:
    d = np.asarray(draws, dtype=float)
    d = d[np.isfinite(d)]
    if len(d) < 20:
        return float("nan"), float("nan")
    lo, hi = np.percentile(d, [2.5, 97.5])
    return float(lo), float(hi)


def _stats(y: np.ndarray, w: np.ndarray, s: np.ndarray, t: np.ndarray,
           s_ref: np.ndarray, t_ref: np.ndarray, is_ref: bool) -> dict[str, float]:
    out = {"auroc_resid": weighted_auroc(y, residualize(s, t, w), w)}
    out["resid_gain"] = out["auroc_resid"] - weighted_auroc(y, s, w)
    out["resid_diff"] = out["auroc_resid"] - weighted_auroc(y, residualize(s_ref, t_ref, w), w)
    if not is_ref:
        shift = s - s_ref
        pos, neg = y == 1, y == 0
        out["shift_mean_pos"] = _wmean(shift[pos], w[pos])
        out["shift_mean_neg"] = _wmean(shift[neg], w[neg])
        out["shift_gap"] = out["shift_mean_pos"] - out["shift_mean_neg"]
        out["auroc_shift"] = weighted_auroc(y, shift, w)
    return out


def length_control(rows: pd.DataFrame, scores: pd.DataFrame, *, stage: str = "s0",
                   ref: Sequence = ("no_memory", "both", -1), n_boot: int = 1000,
                   seed: int = 0) -> pd.DataFrame:
    """One row per (subset, configuration). ``rows`` is ms_days; ``scores`` has SCORE_COLUMNS."""
    base = select_stage_rows(rows, stage)
    if "cx_72h" not in base.columns:
        raise ValueError("rows needs cx_72h to form the primary subset")
    sc = scores[ROW_KEY + SCORE_KEY + ["score", "prompt_tokens"]].copy()
    if sc.duplicated(ROW_KEY + SCORE_KEY).any():
        raise ValueError("scores has duplicate (row, configuration) entries")
    sc = sc.merge(base, on=ROW_KEY, how="inner")
    ref_key = (str(ref[0]), str(ref[1]), int(ref[2]))
    r = sc[(sc["condition"] == ref_key[0]) & (sc["variant"] == ref_key[1]) & (sc["budget"] == ref_key[2])]
    if r.empty:
        raise ValueError(f"reference {ref_key} has no scores")
    r = r[ROW_KEY + ["score", "prompt_tokens"]].rename(columns={"score": "s_ref", "prompt_tokens": "t_ref"})
    rng = np.random.default_rng(seed)
    out = []
    for subset in ("primary", "all"):
        for (cond, var, bud), g in sc.groupby(SCORE_KEY, sort=True):
            g = g.merge(r, on=ROW_KEY, how="inner")
            if subset == "primary":
                g = g[~g["cx_72h"].astype(bool)]
            g = g[np.isfinite(g["score"]) & np.isfinite(g["s_ref"]) & (g["prompt_tokens"] > 0) & (g["t_ref"] > 0)]
            if g.empty or g["y"].nunique() < 2:
                continue
            y = g["y"].to_numpy(int)
            w = g["w"].to_numpy(float)
            s, t = g["score"].to_numpy(float), g["prompt_tokens"].to_numpy(float)
            s_ref, t_ref = g["s_ref"].to_numpy(float), g["t_ref"].to_numpy(float)
            is_ref = (str(cond), str(var), int(bud)) == ref_key
            rec = {"subset": subset, "condition": cond, "variant": var, "budget": int(bud),
                   "n_rows": int(len(g)), "n_pos": int(y.sum()),
                   "prompt_tokens_mean": float(t.mean()),
                   "auroc": weighted_auroc(y, s, w), "auroc_tokens": weighted_auroc(y, t, w)}
            rec.update(_stats(y, w, s, t, s_ref, t_ref, is_ref))
            if not is_ref:
                rec["added_tokens_mean"] = float((t - t_ref).mean())
                rec["share_shorter_than_ref"] = float((t < t_ref).mean())
                rec["spearman_shift_added_tokens"] = _spearman(s - s_ref, t - t_ref)
            subj, inv = np.unique(g["subject_id"].to_numpy(), return_inverse=True)
            draws: dict[str, list[float]] = {}
            for _ in range(n_boot):
                wb = w * rng.multinomial(len(subj), np.full(len(subj), 1.0 / len(subj)))[inv]
                if wb[y == 1].sum() <= 0 or wb[y == 0].sum() <= 0:
                    continue
                for k, v in _stats(y, wb, s, t, s_ref, t_ref, is_ref).items():
                    draws.setdefault(k, []).append(v)
            for k in ("auroc_resid", "resid_gain", "resid_diff", "shift_gap", "auroc_shift"):
                if k in draws and not (is_ref and k == "resid_diff"):
                    rec[f"{k}_lo"], rec[f"{k}_hi"] = _ci(draws[k])
            out.append(rec)
    df = pd.DataFrame(out).reindex(columns=COLUMNS)
    if ID_COLUMNS & set(df.columns):
        raise ValueError("output contains id columns")
    return df
