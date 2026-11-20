"""Weekly decision-close / next-open schedules and realized holding outcomes."""

import numpy as np
import numpy.typing as npt
import pandas as pd

from aatc import ASSETS
from aatc.data.returns import open_to_open
from aatc.data.view import MarketData


def build_schedule(calendar: pd.DatetimeIndex, weekday: int) -> pd.DataFrame:
    """Decide on each ISO week's last trading day <= weekday; execute next observed open."""
    if weekday not in range(5):
        raise ValueError("weekday must be between Monday (0) and Friday (4)")
    if calendar.tz is not None or not calendar.is_unique or not calendar.is_monotonic_increasing:
        raise ValueError("calendar must be sorted, unique and tz-naive")
    eligible = calendar[calendar.day_of_week <= weekday]
    weeks = eligible.to_period("W-SUN")
    decisions = eligible[~weeks.duplicated(keep="last")]
    positions = calendar.searchsorted(decisions, side="right")
    execution = np.full(len(decisions), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
    known = positions < len(calendar)
    execution[known] = calendar.to_numpy()[positions[known]]
    exits = np.full(len(decisions), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
    exits[:-1] = execution[1:]
    return pd.DataFrame(
        {
            "decision": decisions,
            "execution": execution,
            "exit": exits,
            "evaluable": ~np.isnat(execution) & ~np.isnat(exits),
        }
    )


def holding_period_returns(market: MarketData, schedule: pd.DataFrame) -> npt.NDArray[np.float64]:
    """Return [evaluable periods, assets] realized next-open to next-execution-open TR."""
    valid = schedule.loc[schedule["evaluable"]]
    starts, ends = pd.DatetimeIndex(valid["execution"]), pd.DatetimeIndex(valid["exit"])
    return np.column_stack(
        [
            open_to_open(market.frame(ticker), starts, ends).to_numpy(dtype=np.float64)
            for ticker in ASSETS
        ]
    )
