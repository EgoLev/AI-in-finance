"""Daily market snapshots and views bounded by the inclusive decision close.

Use ``market.view(until=d)[ticker]`` for guarded row, loc, iloc, and slice access.
Pandas results are detached historical copies, never references to the full snapshot.
Private attributes are implementation details, not an adversarial security boundary.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from types import MappingProxyType
from typing import cast

import pandas as pd

from aatc import ASSETS

type DateLike = str | date | pd.Timestamp
type DateRows = DateLike | slice | list[DateLike]
type PositionRows = int | slice | list[int]
type RowsResult = pd.DataFrame | pd.Series[float]


class LookAheadError(ValueError):
    """A request explicitly includes observations after the view's decision close."""


def _day(value: DateLike) -> pd.Timestamp:
    """Accept only tz-naive calendar dates; never silently shift a decision boundary."""
    stamp = pd.Timestamp(value)
    if pd.isna(stamp) or stamp.tzinfo is not None or stamp != stamp.normalize():
        raise ValueError("Expected a tz-naive calendar date at midnight")
    return stamp


def _check_date(value: DateLike, until: pd.Timestamp) -> pd.Timestamp:
    """Raise even for absent future labels; the inclusive upper bound is `until`."""
    stamp = _day(value)
    if stamp > until:
        raise LookAheadError(f"Requested {stamp.date()} after decision close {until.date()}")
    return stamp


def _validate_index(frame: pd.DataFrame) -> pd.DatetimeIndex:
    """Require sorted, unique daily timestamps; does not consume future price values."""
    index = frame.index
    if not isinstance(index, pd.DatetimeIndex):
        raise ValueError("Market index must be a DatetimeIndex")
    if (
        index.hasnans
        or index.tz is not None
        or not index.is_monotonic_increasing
        or not index.is_unique
        or not index.equals(index.normalize())
    ):
        raise ValueError("Market dates must be sorted, unique, tz-naive calendar dates")
    return index


class MarketData:
    """Own an offline snapshot; ETF calendars must agree before any decision is made.

    Auxiliary tickers such as IRX may have their own calendar. Alignment and staleness
    checks belong to M1. Input and exported frames are copied to prevent mutation.
    """

    def __init__(self, frames: Mapping[str, pd.DataFrame]) -> None:
        """Validate daily calendars without making any historical decision."""
        if not set(ASSETS).issubset(frames):
            raise ValueError("MarketData requires every ticker in ASSETS")
        indices = {ticker: _validate_index(frame) for ticker, frame in frames.items()}
        calendar = indices[ASSETS[0]]
        if any(not indices[ticker].equals(calendar) for ticker in ASSETS):
            raise ValueError("ETF trading calendars must be identical")
        self._frames = {ticker: frame.copy(deep=True) for ticker, frame in frames.items()}
        self._calendar = calendar.copy(deep=True)

    @property
    def frames(self) -> dict[str, pd.DataFrame]:
        """Return full snapshot copies for I/O and vectorized causal code, not decisions."""
        return {ticker: frame.copy(deep=True) for ticker, frame in self._frames.items()}

    @property
    def calendar(self) -> pd.DatetimeIndex:
        """Return the full ETF date index; decision code uses DataView.calendar instead."""
        return self._calendar.copy(deep=True)

    def view(self, *, until: DateLike) -> DataView:
        """Expose only observations up to and including the close of `until`."""
        boundary = _day(until)
        frames = {
            ticker: frame.loc[:boundary].copy(deep=True) for ticker, frame in self._frames.items()
        }
        return DataView(
            boundary,
            MappingProxyType(frames),
            self._calendar[self._calendar <= boundary].copy(deep=True),
        )


@dataclass(frozen=True)
class _DateIndexer:
    """Pandas-style loc on historical rows; explicit date bounds cannot exceed `until`."""

    _frame: pd.DataFrame
    _until: pd.Timestamp

    def __getitem__(self, key: DateRows) -> RowsResult:
        """Select labels or an inclusive date slice, always within the decision close."""
        if isinstance(key, slice):
            start = None if key.start is None else _check_date(key.start, self._until)
            stop = None if key.stop is None else _check_date(key.stop, self._until)
            return self._frame.loc[start : stop : key.step].copy(deep=True)
        if isinstance(key, list):
            labels = [_check_date(value, self._until) for value in key]
            return self._frame.loc[labels].copy(deep=True)
        return cast("pd.Series[float]", self._frame.loc[_check_date(key, self._until)]).copy(
            deep=True
        )


@dataclass(frozen=True)
class _PositionIndexer:
    """Pandas-style iloc relative to visible history; negative positions stay historical."""

    _frame: pd.DataFrame

    def __getitem__(self, key: PositionRows) -> RowsResult:
        """Reject future positions and slice bounds before indexing historical data."""
        size = len(self._frame)
        if isinstance(key, slice):
            if (key.start is not None and key.start >= size) or (
                key.stop is not None and key.stop > size
            ):
                raise LookAheadError("Positional slice extends after the decision close")
            return self._frame.iloc[key].copy(deep=True)
        positions = key if isinstance(key, list) else [key]
        if any(position >= size for position in positions):
            raise LookAheadError("Position is after the decision close")
        if isinstance(key, list):
            return self._frame.iloc[key].copy(deep=True)
        return cast("pd.Series[float]", self._frame.iloc[key]).copy(deep=True)


@dataclass(frozen=True)
class TickerView:
    """Historical rows for one ticker, inclusive of the decision close `until`."""

    _frame: pd.DataFrame
    until: pd.Timestamp

    @property
    def loc(self) -> _DateIndexer:
        """Guard date labels and inclusive slices against `until`."""
        return _DateIndexer(self._frame, self.until)

    @property
    def iloc(self) -> _PositionIndexer:
        """Guard positions relative to rows available at the decision close."""
        return _PositionIndexer(self._frame)

    @property
    def index(self) -> pd.DatetimeIndex:
        """Return only date labels no later than `until`."""
        return cast(pd.DatetimeIndex, self._frame.index.copy(deep=True))

    @property
    def columns(self) -> pd.Index[str]:
        """Return field names of the historical snapshot."""
        return self._frame.columns.copy(deep=True)

    def row(self, at: DateLike) -> pd.Series[float]:
        """Read a trading-day row only if `at` is at or before `until`."""
        return cast("pd.Series[float]", self.loc[at])

    def __getitem__(self, key: slice) -> pd.DataFrame:
        """Read an inclusive historical date slice, rejecting explicit future bounds."""
        return cast(pd.DataFrame, self.loc[key])

    def to_pandas(self) -> pd.DataFrame:
        """Export a detached copy containing only data timestamped at or before `until`."""
        return self._frame.copy(deep=True)


@dataclass(frozen=True)
class DataView:
    """Read-only decision boundary with historical data and no public future-data handle."""

    until: pd.Timestamp
    _frames: Mapping[str, pd.DataFrame]
    _calendar: pd.DatetimeIndex

    @property
    def tickers(self) -> tuple[str, ...]:
        """Return the available ticker names, without any observation values."""
        return tuple(self._frames)

    @property
    def calendar(self) -> pd.DatetimeIndex:
        """Return ETF dates only up to and including `until`."""
        return self._calendar.copy(deep=True)

    def __getitem__(self, ticker: str) -> TickerView:
        """Expose one ticker's observations timestamped at or before `until`."""
        return TickerView(self._frames[ticker], self.until)

    def window(self, ticker: str, field: str, n: int) -> pd.Series[float]:
        """Return exactly the last `n` available rows ending at or before `until`.

        Non-trading boundaries use the most recent trading day. Insufficient history
        raises instead of padding from future observations or returning a short window.
        """
        if n <= 0:
            raise ValueError("Window length must be positive")
        series = self._frames[ticker][field]
        if len(series) < n:
            raise ValueError(f"Insufficient history for {n} rows at {self.until.date()}")
        return cast("pd.Series[float]", series.tail(n).copy(deep=True))
