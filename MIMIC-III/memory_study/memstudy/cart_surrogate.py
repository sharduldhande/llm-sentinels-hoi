"""CART surrogate trees: which named inputs explain an LLM's risk scores?

A small regression tree (CART) is fit to an LLM setup's score (log P(Yes) - log P(No)) from
inputs a reader can name: the structured features of ``features.build_features``, the length of
each part of the prompt, and whether a few fixed word groups appear in today's record or in the
history shown. The same tree is fit to the real outcome and to a trained model's score, so the
splits can be compared: does the LLM rank days on the same things that predict infection?

Fidelity is measured out of sample: 5 folds with all days of a patient in one fold. Reported:
weighted R^2 and Spearman correlation between the held-out tree prediction and the LLM score, and
the weighted AUROC of the held-out tree prediction for the real outcome.

Every fit uses the sampling weights, so splits describe the cohort, not the enriched sample.
Leaves hold at least ``min_leaf`` days. Only aggregates leave this module.

The word groups were fixed before any tree was fit (Dec 10, 2026). Matching ignores negation
("no fever" counts as fever), which is a known limitation of the flags.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.tree import DecisionTreeRegressor

from . import prompt as P
from .evaluate import weighted_auroc

KEYWORDS: dict[str, str] = {
    "fever": r"\bfever|\bfebrile|\bspiked?\b",
    "sepsis": r"\bsepsis|\bseptic",
    "pneumonia": r"pneumonia|infiltrate|consolidation|\bvap\b",
    "wound": r"erythema|purulen|\bpus\b|drainage|cellulitis|abscess",
    "infection_word": r"infect",
    "uti_bacteremia": r"\buti\b|urinary tract infection|bacteremia|line infection",
    "culture_word": r"cultur",
}
_KW = {k: re.compile(v, re.IGNORECASE) for k, v in KEYWORDS.items()}
MISSING = -1e6  # "not measured" is coded below every real value, so the tree can split on it
_TODAY = re.compile(r"Most recent day \(hospital day \d+, just ended at midnight\):")


def split_prompt(user_text: str) -> tuple[str, str]:
    """(history shown, today's record) from a saved prompt's user text."""
    m = _TODAY.search(user_text)
    if m is None:
        raise ValueError("prompt has no 'Most recent day' label")
    before, after = user_text[: m.start()], user_text[m.end():]
    today = after.split(P.QUESTION)[0]
    parts = before.split(P.SEP, 1)  # header, then everything shown from earlier days
    history = parts[1] if len(parts) > 1 else ""
    if history.strip() == P.NO_EARLIER:
        history = ""
    return history.strip(), today.strip()


def prompt_features(prompts: pd.DataFrame) -> pd.DataFrame:
    """Per row: prompt length, words in today's record and in the history, word-group flags."""
    rows = []
    for text in prompts["user_text"]:
        hist, today = split_prompt(text)
        r = {"today_words": float(len(today.split())), "history_words": float(len(hist.split()))}
        for k, rx in _KW.items():
            r[f"today_kw_{k}"] = float(bool(rx.search(today)))
            r[f"hist_kw_{k}"] = float(bool(rx.search(hist)))
        rows.append(r)
    out = pd.DataFrame(rows, index=prompts.index)
    out.insert(0, "prompt_tokens", prompts["prompt_tokens"].astype(float).to_numpy())
    return pd.concat([prompts[["hadm_id", "day_index"]], out], axis=1)


def prepare(X: pd.DataFrame) -> pd.DataFrame:
    """Missing values as an explicit lowest value. sklearn's native missing-value handling can
    leave leaves under ``min_samples_leaf``; with a fixed code the leaf size is guaranteed."""
    X = X.astype(float)
    if (X.to_numpy() <= MISSING / 10).any():
        raise ValueError("a feature already has values at the missing code")
    return X.fillna(MISSING)


def _rule(f: str, thr: float, left: bool) -> str:
    if thr <= MISSING / 10:
        return f"{f} {'not measured' if left else 'measured'}"
    return f"{f} {'<=' if left else '>'} {thr:.4g}"


def _wr2(target: np.ndarray, pred: np.ndarray, w: np.ndarray) -> float:
    mu = np.average(target, weights=w)
    ss_tot = np.sum(w * (target - mu) ** 2)
    return float(1.0 - np.sum(w * (target - pred) ** 2) / ss_tot) if ss_tot > 0 else float("nan")


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def make_tree(depth: int, min_leaf: int, seed: int = 0) -> DecisionTreeRegressor:
    return DecisionTreeRegressor(max_depth=depth, min_samples_leaf=min_leaf, random_state=seed)


def folds(y: np.ndarray, groups: np.ndarray, n_folds: int = 5, seed: int = 0) -> np.ndarray:
    """Fold per row; all rows of a group in one fold, positives spread across folds."""
    f = np.full(len(y), -1, dtype=int)
    split = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for k, (_, test) in enumerate(split.split(np.zeros(len(y)), y, groups)):
        f[test] = k
    return f


def cv_predict(X: pd.DataFrame, target: np.ndarray, w: np.ndarray, fold: np.ndarray,
               depth: int, min_leaf: int, seed: int = 0) -> np.ndarray:
    """Held-out tree predictions of ``target``: each fold predicted by a tree fit on the others."""
    pred = np.full(len(target), np.nan)
    for k in np.unique(fold):
        tr, te = fold != k, fold == k
        t = make_tree(depth, min_leaf, seed).fit(X[tr], target[tr], sample_weight=w[tr])
        pred[te] = t.predict(X[te])
    return pred


@dataclass
class Surrogate:
    name: str
    tree: DecisionTreeRegressor
    features: list[str]
    fidelity: dict
    nodes: pd.DataFrame
    importance: pd.DataFrame


def fit_surrogate(name: str, X: pd.DataFrame, target: np.ndarray, y: np.ndarray, w: np.ndarray,
                  groups: np.ndarray, depth: int = 3, min_leaf: int = 20, n_folds: int = 5,
                  seed: int = 0) -> Surrogate:
    """Fit the depth-``depth`` tree to ``target`` on all rows, plus held-out fidelity."""
    target, y, w = np.asarray(target, float), np.asarray(y, int), np.asarray(w, float)
    if not np.isfinite(target).all():
        raise ValueError(f"{name}: target has non-finite values")
    w = w / w.mean()
    X = prepare(X)
    fold = folds(y, groups, n_folds, seed)
    pred = cv_predict(X, target, w, fold, depth, min_leaf, seed)
    tree = make_tree(depth, min_leaf, seed).fit(X, target, sample_weight=w)
    fid = {
        "setup": name, "n_rows": int(len(y)), "n_pos": int(y.sum()), "depth": depth,
        "cv_r2": _wr2(target, pred, w), "cv_spearman": _spearman(target, pred),
        "insample_r2": _wr2(target, tree.predict(X), w),
        "auroc_target": weighted_auroc(y, target, w), "auroc_tree_cv": weighted_auroc(y, pred, w),
        "n_leaves": int(tree.get_n_leaves()),
    }
    imp = pd.DataFrame({"feature": X.columns, "importance": tree.feature_importances_})
    imp = imp[imp["importance"] > 0].sort_values("importance", ascending=False).reset_index(drop=True)
    imp.insert(0, "setup", name)
    nodes = tree_nodes(tree, X, target, y, w, name)
    check_min_leaf(nodes, min_leaf)
    return Surrogate(name, tree, list(X.columns), fid, nodes, imp)


def depth_sweep(name: str, X: pd.DataFrame, target: np.ndarray, y: np.ndarray, w: np.ndarray,
                groups: np.ndarray, depths=(1, 2, 3, 4, 5), min_leaf: int = 20, seed: int = 0
                ) -> pd.DataFrame:
    target, w = np.asarray(target, float), np.asarray(w, float) / np.mean(w)
    X = prepare(X)
    fold = folds(np.asarray(y, int), groups, seed=seed)
    out = []
    for d in depths:
        pred = cv_predict(X, target, w, fold, d, min_leaf, seed)
        out.append({"setup": name, "depth": d, "cv_r2": _wr2(target, pred, w),
                    "cv_spearman": _spearman(target, pred)})
    return pd.DataFrame(out)


def tree_nodes(tree: DecisionTreeRegressor, X: pd.DataFrame, target: np.ndarray, y: np.ndarray,
               w: np.ndarray, name: str = "") -> pd.DataFrame:
    """One row per node: its rule path, days, weighted mean target, weighted infection rate."""
    t = tree.tree_
    leaf_of = tree.decision_path(X)
    rows = []

    def walk(node: int, depth: int, path: str):
        mask = leaf_of[:, node].toarray().ravel().astype(bool)
        is_leaf = t.children_left[node] == t.children_right[node]
        rule = ""
        if not is_leaf:
            f, thr = X.columns[t.feature[node]], float(t.threshold[node])
            rule = _rule(f, thr, True)
        rows.append({
            "setup": name, "node": node, "depth": depth, "path": path or "(all)", "split": rule,
            "is_leaf": bool(is_leaf), "n_rows": int(mask.sum()),
            "mean_target": float(np.average(target[mask], weights=w[mask])),
            "infection_rate": float(np.average(y[mask], weights=w[mask])),
        })
        if not is_leaf:
            f, thr = X.columns[t.feature[node]], float(t.threshold[node])
            sep = " & " if path else ""
            walk(t.children_left[node], depth + 1, f"{path}{sep}{_rule(f, thr, True)}")
            walk(t.children_right[node], depth + 1, f"{path}{sep}{_rule(f, thr, False)}")

    walk(0, 0, "")
    return pd.DataFrame(rows)


def check_min_leaf(nodes: pd.DataFrame, min_leaf: int) -> None:
    small = nodes[nodes["is_leaf"] & (nodes["n_rows"] < min_leaf)]
    if len(small):
        raise AssertionError(f"leaves under {min_leaf} days: {len(small)}")


def format_tree(nodes: pd.DataFrame, target_label: str = "score") -> str:
    lines = []
    for r in nodes.itertuples():
        pad = "    " * r.depth
        head = f"{pad}{'LEAF' if r.is_leaf else 'NODE'} n={r.n_rows} {target_label}={r.mean_target:+.3f} " \
               f"infection_rate={r.infection_rate:.4f}"
        lines.append(head + ("" if r.is_leaf else f"  split: {r.split}"))
    return "\n".join(lines)


def split_stability(name: str, X: pd.DataFrame, target: np.ndarray, w: np.ndarray, groups: np.ndarray,
                    n_boot: int = 200, depth: int = 3, min_leaf: int = 20, seed: int = 0) -> pd.DataFrame:
    """How often each feature is the first split, or used anywhere, over patient-bootstrap refits.

    Each draw resamples patients with replacement (all their days come along) and refits the tree.
    """
    X = prepare(X)
    target, w = np.asarray(target, float), np.asarray(w, float) / np.mean(w)
    uniq, inv = np.unique(np.asarray(groups), return_inverse=True)
    rng = np.random.default_rng(seed)
    root, used = {}, {}
    for _ in range(n_boot):
        mult = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))[inv]
        keep = mult > 0
        t = make_tree(depth, min_leaf, seed).fit(X[keep], target[keep], sample_weight=(w * mult)[keep])
        feats = t.tree_.feature
        if feats[0] >= 0:
            f0 = X.columns[feats[0]]
            root[f0] = root.get(f0, 0) + 1
        for f in {X.columns[i] for i in feats if i >= 0}:
            used[f] = used.get(f, 0) + 1
    out = pd.DataFrame({"feature": sorted(used)})
    out["share_first_split"] = [root.get(f, 0) / n_boot for f in out["feature"]]
    out["share_used"] = [used[f] / n_boot for f in out["feature"]]
    out.insert(0, "setup", name)
    return out.sort_values(["share_first_split", "share_used"], ascending=False).reset_index(drop=True)
