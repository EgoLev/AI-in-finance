"""Raw-price total returns with explicit ex-dividend timing and float64 arithmetic."""

from __future__ import annotations

import numpy as np
import pandas as pd


def close_to_close(frame: pd.DataFrame, *, log: bool = False) -> pd.Series[float]:
    """Return day t's (Close[t] + Div[t]) / Close[t-1] - 1, using only dates <= t.

    The first observation is NaN because the previous close is unavailable. Cash dividends
    are credited exactly on the ex-date. No adjusted vendor price is used.
    """
    close = frame["Close"].astype("float64")
    simple = (close + frame["Dividends"].astype("float64")) / close.shift(1) - 1.0
    return np.log1p(simple) if log else simple


def open_to_open(
    frame: pd.DataFrame,
    starts: pd.DatetimeIndex,
    ends: pd.DatetimeIndex,
    *,
    log: bool = False,
) -> pd.Series[float]:
    """Return Open[start] -> Open[end], crediting dividends strictly in (start, end].

    This is a realized holding-period outcome available only at end's open. A portfolio
    chosen at decision close must start at the following trading open. In particular,
    a dividend at start belongs to the previous holding period, never to the new one.
    """
    if len(starts) != len(ends):
        raise ValueError("start and end arrays must have equal lengths")
    if (ends <= starts).any():
        raise ValueError("each holding period must end strictly after it starts")
    positions_start = frame.index.get_indexer(starts)
    positions_end = frame.index.get_indexer(ends)
    if (positions_start < 0).any() or (positions_end < 0).any():
        raise ValueError("holding endpoints must be snapshot trading dates")
    opening = frame["Open"].to_numpy(dtype=np.float64)
    cumulative_dividends = frame["Dividends"].to_numpy(dtype=np.float64).cumsum()
    dividends = cumulative_dividends[positions_end] - cumulative_dividends[positions_start]
    simple = (opening[positions_end] + dividends) / opening[positions_start] - 1.0
    return pd.Series(np.log1p(simple) if log else simple, index=starts, dtype="float64")
