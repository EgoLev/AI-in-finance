"""Causal daily feature API, with test-first specifications frozen before implementation."""

import numpy as np
import numpy.typing as npt
import pandas as pd

from aatc.config import Protocol
from aatc.data.view import MarketData


def shadow_returns(
    daily_simple_returns: pd.DataFrame, decisions: pd.DatetimeIndex, Q: npt.NDArray[np.float64]
) -> pd.DataFrame:
    """Day t shadow simple return uses the latest decision strictly before t."""
    raise NotImplementedError


def daily_features(
    market: MarketData, config: Protocol, weekday: int | None = None
) -> pd.DataFrame:
    """Return 35 daily columns using observations <= each row date, retaining warmup NaNs."""
    raise NotImplementedError
