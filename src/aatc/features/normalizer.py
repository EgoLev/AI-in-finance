"""Fold training-bound z-scores, never fitted on validation or test observations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Normalizer:
    mean: pd.Series[float]
    std: pd.Series[float]
    clip: float

    @classmethod
    def fit(cls, features: pd.DataFrame, train_end: pd.Timestamp, clip: float) -> Normalizer:
        """Fit statistics from complete daily rows <= train_end, with sample standard deviation."""
        training = features.loc[:train_end].dropna()
        if len(training) < 2 or not np.isfinite(training.to_numpy()).all() or clip <= 0:
            raise ValueError(
                "normalizer requires finite complete training rows and positive clipping"
            )
        mean = training.mean()
        std = training.std(ddof=1)
        # Constant training features use scale 1, estimated without future observations.
        std = std.where(std > 0, 1.0)
        return cls(mean.copy(), std.copy(), clip)

    def transform(self, features: pd.DataFrame) -> pd.DataFrame:
        """Apply frozen training statistics and clipping; warmup NaNs remain missing."""
        if not features.columns.equals(self.mean.index):
            raise ValueError("feature order differs from fitted normalizer")
        return ((features - self.mean) / self.std).clip(-self.clip, self.clip)
