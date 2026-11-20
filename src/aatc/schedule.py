"""Weekly decision-close / next-open schedules and realized holding outcomes."""

import numpy as np
import numpy.typing as npt
import pandas as pd

from aatc.data.view import MarketData


def build_schedule(calendar: pd.DatetimeIndex, weekday: int) -> pd.DataFrame:
    """Decide on each ISO week's last trading day <= weekday; execute next observed open."""
    raise NotImplementedError


def holding_period_returns(market: MarketData, schedule: pd.DataFrame) -> npt.NDArray[np.float64]:
    """Return [evaluable periods, assets] realized next-open to next-execution-open TR."""
    raise NotImplementedError
