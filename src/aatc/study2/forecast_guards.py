"""Non-training causal window/fallback contracts for the draft pooled forecaster."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pandas as pd

from aatc.study2.risk import validate_index


def settled_windows(
    returns: pd.Series[float],
    until: pd.Timestamp,
    *,
    lookback: int,
    horizon: int,
    floor: float,
    windows: tuple[int, ...] = (5, 22),
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], pd.DatetimeIndex]:
    """Discard post-cutoff data first; return causal inputs and fully settled log targets.

    Missing values invalidate the entire predictor/target span; never join across a gap.
    Returns here are already log total returns. No fit, normalizer or observation I/O occurs.
    """
    validate_index(returns.index)
    if lookback < 1 or horizon < 1 or floor <= 0 or not windows or min(windows) < 1:
        raise ValueError("positive lookback, horizon, rolling windows and variance floor required")
    past = returns.loc[:until].astype(np.float64)
    squared = past**2
    features = np.column_stack(
        [past, past.abs(), squared, *[squared.rolling(w).mean() for w in windows]]
    )
    inputs, targets, decisions = [], [], []
    values = past.to_numpy(dtype=np.float64)
    for t in range(lookback - 1, len(past) - horizon):
        x = features[t - lookback + 1 : t + 1]
        future = values[t + 1 : t + horizon + 1]
        if not (np.isfinite(x).all() and np.isfinite(future).all()):
            continue
        inputs.append(x)
        targets.append(np.log(max(float(np.sum(future**2)), floor)))
        decisions.append(past.index[t])
    if not inputs:
        return (
            np.empty((0, lookback, 3 + len(windows)), dtype=np.float64),
            np.empty(0, dtype=np.float64),
            pd.DatetimeIndex([]),
        )
    return np.asarray(inputs), np.asarray(targets), pd.DatetimeIndex(decisions)


def forecaster_choice(*, synthetic_passed: bool, frozen: bool) -> str:
    """Only the pre-freeze synthetic decision selects the forecast family, never real losses."""
    if frozen:
        raise PermissionError("fallback cannot be reselected after freeze")
    return "LSTM" if synthetic_passed else "HAR-RV"
