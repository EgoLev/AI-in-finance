"""Fold training-bound z-scores, never fitted on validation or test observations."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Normalizer:
    mean: pd.Series[float]
    std: pd.Series[float]
    clip: float

    @classmethod
    def fit(cls, features: pd.DataFrame, train_end: pd.Timestamp, clip: float) -> Normalizer:
        """Fit statistics from complete daily rows <= train_end, with sample standard deviation."""
        raise NotImplementedError

    def transform(self, features: pd.DataFrame) -> pd.DataFrame:
        """Apply frozen training statistics and clipping; warmup NaNs remain missing."""
        raise NotImplementedError
