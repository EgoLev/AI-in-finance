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
    if lookback <= 0:
        raise ValueError("lookback must be positive")
    positions = features.index.get_indexer(decisions)
    if (positions < 0).any():
        raise ValueError("decisions must be feature observation dates")
    values = features.to_numpy(dtype=np.float64)
    selected, windows = [], []
    for decision, position in zip(decisions, positions, strict=True):
        if position + 1 < lookback:
            continue
        window = values[position + 1 - lookback : position + 1]
        if np.isfinite(window).all():
            selected.append(decision)
            windows.append(window.copy())
    array = (
        np.stack(windows)
        if windows
        else np.empty((0, lookback, len(features.columns)), dtype=np.float64)
    )
    return FeatureInputs(pd.DatetimeIndex(selected), array, array[:, -1].copy())
