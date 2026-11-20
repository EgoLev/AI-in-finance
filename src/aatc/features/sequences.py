"""Complete causal decision windows and explicit computed sample availability."""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd


@dataclass(frozen=True)
class FeatureInputs:
    decisions: pd.DatetimeIndex
    sequences: npt.NDArray[np.float64]
    last_day: npt.NDArray[np.float64]


def build_inputs(
    features: pd.DataFrame, decisions: pd.DatetimeIndex, lookback: int
) -> FeatureInputs:
    """Select only complete daily windows ending at each decision close, without future fills."""
    raise NotImplementedError
