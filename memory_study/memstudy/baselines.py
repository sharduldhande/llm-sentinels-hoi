"""Cross-fitted trained baselines (logistic regression, XGBoost) for patient-day scoring.

Every scored row of a stage gets an out-of-fold (OOF) probability from a model trained
on the other folds, with folds grouped by ``subject_id`` so no patient is in both the
training and test side of any split. The output uses the ``scores`` table format of
:mod:`memstudy.evaluate`, so baselines are evaluated on exactly the same rows and
bootstrap draws as the LLM conditions.

Folds come from :func:`make_folds` (``StratifiedGroupKFold`` with seeded shuffling), and
depend only on the stage's rows, ``n_folds`` and ``seed``. Every model and feature set
therefore uses the same folds.

CLI::

    python -m memstudy.baselines --features features.parquet --rows rows.parquet \
        --stage s0 --feature-sets feature_sets.json --out scores_baselines.parquet
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from memstudy.evaluate import ROW_KEY, SCORE_COLUMNS, select_stage_rows, weighted_auroc

__all__ = ["MODELS", "cross_fit", "main", "make_folds", "run_all"]

MODELS: tuple[str, ...] = ("lr", "xgb")
# Optional tabular foundation model (Synthefy Nori, Apache-2.0, local inference). Not part of the
# default set: it needs ``pip install synthefy-nori`` and is run on request with ``model=``.
NORI_MODELS: tuple[str, ...] = ("nori-6m", "nori-30m", "nori-100m", "nori-1-5")


def make_folds(sel: pd.DataFrame, n_folds: int = 5, seed: int = 0) -> np.ndarray:
    """Fold index (0..n_folds-1) for each row of ``sel`` (from ``select_stage_rows``).

    Uses ``StratifiedGroupKFold(shuffle=True, random_state=seed)``: groups are
    ``subject_id`` and stratification is on ``y``, so positives are spread evenly.
    """
    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold = np.full(len(sel), -1, dtype=np.int64)
    split = splitter.split(np.zeros(len(sel)), sel["y"].to_numpy(), sel["subject_id"].to_numpy())
    for k, (_, test) in enumerate(split):
        fold[test] = k
    return fold


def _build_model(model: str, seed: int):
    if model == "lr":
        return Pipeline(
            [
                ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                ("scale", StandardScaler()),
                ("clf", LogisticRegression(max_iter=2000, C=1.0)),
            ]
        )
    if model == "xgb":
        return XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            n_jobs=-1,
            random_state=seed,
        )
    raise ValueError(f"model must be one of {MODELS}, got {model!r}")


def _fit_predict(
    model: str, seed: int, x_tr: np.ndarray, y_tr: np.ndarray, w_tr: np.ndarray, x_te: np.ndarray
) -> np.ndarray:
    if model in NORI_MODELS:
        # In-context learner: "fit" stores the training rows as context; no gradient step. The
        # released estimator is a regressor, so the 0/1 outcome is the target and the predicted
        # mean is the score. It takes no sample weights, so the sampling weights are not used here
        # (they are still used when the scores are evaluated).
        from synthefy_nori import NoriRegressor

        est = NoriRegressor(model=model)
        est.fit(x_tr, y_tr.astype(float))
        return np.asarray(est.predict(x_te), dtype=float).reshape(-1)
    est = _build_model(model, seed)
    w_tr = w_tr / w_tr.mean()  # unit mean keeps regularisation strength weight-scale free
    if model == "lr":
        est.fit(x_tr, y_tr, clf__sample_weight=w_tr)
    else:
        est.fit(x_tr, y_tr, sample_weight=w_tr)
    return est.predict_proba(x_te)[:, 1]


def _design(
    features: pd.DataFrame, rows: pd.DataFrame, feature_cols: Sequence[str], stage: str
) -> tuple[pd.DataFrame, np.ndarray]:
    """Stage rows (``select_stage_rows``) and their feature matrix (left join)."""
    cols = list(feature_cols)
    if not cols:
        raise ValueError("feature_cols is empty")
    bad = {"hadm_id", "subject_id", "day_index", "y"} & set(cols)
    if bad:
        raise ValueError(f"feature_cols must not include id/label columns: {sorted(bad)}")
    missing = (set(cols) | set(ROW_KEY)) - set(features.columns)
    if missing:
        raise ValueError(f"features is missing columns: {sorted(missing)}")
    if features.duplicated(ROW_KEY).any():
        raise ValueError("features has duplicate (hadm_id, day_index) rows")
    sel = select_stage_rows(rows, stage)
    joined = sel[ROW_KEY].merge(features[ROW_KEY + cols], on=ROW_KEY, how="left")
    x = joined[cols].to_numpy(dtype=float)
    return sel, x


def cross_fit(
    features: pd.DataFrame,
    rows: pd.DataFrame,
    feature_cols: Sequence[str],
    model: str = "lr",
    stage: str = "s1",
    n_folds: int = 5,
    seed: int = 0,
    variant: str = "features",
) -> pd.DataFrame:
    """Out-of-fold probabilities for every scored row of ``stage``.

    Rows are the stage's scored rows (see ``evaluate.select_stage_rows``); features are
    left-joined on (hadm_id, day_index), so a row without a feature record still gets a
    score (all features missing). Each fold's model is fit with the stage weight column
    as ``sample_weight`` (rescaled to mean 1 within the training folds).

    Models: ``"lr"`` = median imputation + missing indicators + standard scaling +
    ``LogisticRegression(max_iter=2000, C=1.0)``; ``"xgb"`` = ``XGBClassifier`` with
    native NaN handling.

    Returns a DataFrame in the ``scores`` format: condition ``"baseline_<model>"``,
    variant ``variant`` (the feature-set name), budget -1, prompt_tokens 0,
    truncated False.
    """
    if model not in MODELS and model not in NORI_MODELS:
        raise ValueError(f"model must be one of {MODELS + NORI_MODELS}, got {model!r}")
    sel, x = _design(features, rows, feature_cols, stage)
    y = sel["y"].to_numpy(np.int64)
    w = sel["w"].to_numpy(float)
    fold = make_folds(sel, n_folds=n_folds, seed=seed)
    oof = np.full(len(sel), np.nan)
    for k in range(n_folds):
        test = fold == k
        train = ~test
        if len(np.unique(y[train])) < 2:
            raise ValueError(f"fold {k}: training folds contain a single class")
        oof[test] = _fit_predict(model, seed, x[train], y[train], w[train], x[test])
    out = sel[ROW_KEY].copy()
    out["condition"] = f"baseline_{model.replace('-', '_')}"
    out["variant"] = variant
    out["budget"] = np.int64(-1)
    out["score"] = oof
    out["prompt_tokens"] = np.int64(0)
    out["truncated"] = False
    return out[SCORE_COLUMNS]


def run_all(
    features: pd.DataFrame,
    rows: pd.DataFrame,
    feature_sets: dict[str, list[str]],
    stage: str = "s1",
    n_folds: int = 5,
    seed: int = 0,
) -> pd.DataFrame:
    """Run every model in :data:`MODELS` on every named feature set and concatenate."""
    parts = [
        cross_fit(features, rows, cols, model=m, stage=stage, n_folds=n_folds, seed=seed,
                  variant=name)
        for name, cols in feature_sets.items()
        for m in MODELS
    ]
    return pd.concat(parts, ignore_index=True)


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        prog="python -m memstudy.baselines",
        description="Cross-fitted LR and XGBoost baselines in the scores format.",
    )
    ap.add_argument("--features", required=True, help="features parquet file")
    ap.add_argument("--rows", required=True, help="rows parquet file")
    ap.add_argument("--stage", choices=["s0", "s1"], default="s1")
    ap.add_argument("--feature-sets", required=True,
                    help='JSON file: {"set_name": ["col", ...], ...}')
    ap.add_argument("--out", required=True, help="output scores parquet file")
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point. Prints aggregate lines only (fold counts and pooled AUROC)."""
    args = _parse_args(argv)
    features = pd.read_parquet(args.features)
    rows = pd.read_parquet(args.rows)
    feature_sets = json.loads(Path(args.feature_sets).read_text())
    if not isinstance(feature_sets, dict) or not all(
        isinstance(v, list) for v in feature_sets.values()
    ):
        raise ValueError("--feature-sets must be a JSON object of name -> list of columns")

    sel = select_stage_rows(rows, args.stage)
    fold = make_folds(sel, n_folds=args.n_folds, seed=args.seed)
    y = sel["y"].to_numpy()
    print(f"stage={args.stage} rows={len(sel)} positives={int(y.sum())} folds={args.n_folds}")
    for k in range(args.n_folds):
        m = fold == k
        print(f"fold {k}: rows={int(m.sum())} positives={int(y[m].sum())}")

    scores = run_all(features, rows, feature_sets, stage=args.stage,
                     n_folds=args.n_folds, seed=args.seed)
    lookup = sel[ROW_KEY + ["y", "w"]]
    for (cond, var), g in scores.groupby(["condition", "variant"], sort=True):
        j = g.merge(lookup, on=ROW_KEY, how="inner")
        auc = weighted_auroc(j["y"], j["score"], j["w"])
        print(f"{cond} variant={var} rows={len(j)} weighted_auroc={auc:.4f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    scores.to_parquet(out, index=False)
    print(f"wrote {len(scores)} score rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
