"""Shared synthetic data for the evaluate and baselines tests (no real data)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))


def make_population(
    n_subjects: int = 300, seed: int = 0, neg_rate: float = 0.3, intercept: float = -3.2
) -> tuple[pd.DataFrame, pd.Series]:
    """Synthetic patient-days in the ``rows`` format plus a latent risk per row.

    Each subject has 1-3 admissions of 2-25 days. Risk = subject effect + day noise.
    All positives and a ``neg_rate`` share of negatives are scored, with
    ``w_s1 = 1 / sampling probability``. Half the admissions form stage 0, where
    ``w_s0 = 2 * w_s1``. Ids are 8-digit (hadm) and 7-digit (subject) numbers.
    """
    rng = np.random.default_rng(seed)
    parts = []
    hadm = 20_000_000
    for s in range(n_subjects):
        subject = 3_000_000 + s
        u = rng.normal()
        for _ in range(rng.integers(1, 4)):
            hadm += 1
            length = int(rng.integers(2, 26))
            day = np.arange(1, length + 1)
            latent = u + 0.7 * rng.normal(size=length)
            p = 1.0 / (1.0 + np.exp(-(intercept + 1.5 * latent)))
            parts.append(
                pd.DataFrame(
                    {
                        "hadm_id": hadm,
                        "subject_id": subject,
                        "day_index": day,
                        "y": (rng.random(length) < p).astype(int),
                        "in_stage0": bool(rng.random() < 0.5),
                        "latent": latent,
                    }
                )
            )
    df = pd.concat(parts, ignore_index=True)
    scored = (df["y"] == 1) | (rng.random(len(df)) < neg_rate)
    w1 = np.where(df["y"] == 1, 1.0, 1.0 / neg_rate)
    df["scored"] = scored
    df["w_s1"] = np.where(scored, w1, np.nan)
    df["w_s0"] = np.where(scored & df["in_stage0"], 2.0 * w1, np.nan)
    latent = df.pop("latent")
    return df, latent


@pytest.fixture(scope="session")
def population() -> tuple[pd.DataFrame, pd.Series]:
    """Default 300-subject population (rows, latent risk)."""
    return make_population()


@pytest.fixture(scope="session")
def make_pop():
    """Factory for custom populations: ``make_pop(n_subjects=..., seed=...)``."""
    return make_population
