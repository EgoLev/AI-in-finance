"""Decision-time access to copied market data with explicit future-access errors."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date
from typing import Any, Literal

import pandas as pd

from aatc import ASSETS
from aatc.data.returns import close_to_close


class LookAheadError(ValueError):
    """A decision attempted to access an observation after its information cutoff."""


class _GuardedIndexer:
    def __init__(self, frame: pd.DataFrame, until: pd.Timestamp, kind: Literal["loc", "iloc"]):
        self._frame = frame
        self._until = until
        self._kind = kind

    def __getitem__(self, key: Any) -> Any:
        """Resolve row selection only within the visible history (then copy the result)."""
        rows = key[0] if isinstance(key, tuple) else key
        if self._kind == "loc":
            values = (
                [rows.start, rows.stop]
                if isinstance(rows, slice)
                else list(rows)
                if isinstance(rows, (list, pd.DatetimeIndex))
                else [rows]
            )
            for value in values:
                if value is not None and pd.Timestamp(value) > self._until:
                    raise LookAheadError(f"requested {value} after {self._until.date()}")
            result = self._frame.loc[key]
        else:
            length = len(self._frame)
            if isinstance(rows, slice):
                if (rows.start is not None and rows.start >= length) or (
                    rows.stop is not None and rows.stop > length
                ):
                    raise LookAheadError("positional slice extends after visible history")
            else:
                positions = rows if isinstance(rows, (list, tuple)) else [rows]
                if any(pos >= length or pos < -length for pos in positions):
                    raise LookAheadError("position outside visible history")
            result = self._frame.iloc[key]
        return result.copy(deep=True) if isinstance(result, (pd.DataFrame, pd.Series)) else result


class GuardedFrame:
    """Small frame facade: loc/iloc reject future endpoints instead of silently truncating."""

    def __init__(self, frame: pd.DataFrame, until: pd.Timestamp):
        self._frame = frame.copy(deep=True)
        self.loc = _GuardedIndexer(self._frame, until, "loc")
        self.iloc = _GuardedIndexer(self._frame, until, "iloc")

    @property
    def index(self) -> pd.DatetimeIndex:
        """Return only observation dates at or before the view cutoff."""
        return pd.DatetimeIndex(self._frame.index.copy())

    def __getitem__(self, field: str) -> pd.Series[float]:
        """Return a copied column containing only visible history."""
        return self._frame[field].copy(deep=True)

    def __len__(self) -> int:
        return len(self._frame)


class MarketData:
    """Snapshot owner; full frames are for snapshot I/O and causal vectorized operations only."""

    def __init__(self, frames: Mapping[str, pd.DataFrame]):
        for ticker in ASSETS:
            if ticker not in frames:
                raise ValueError(f"missing asset {ticker}")
        self._frames: dict[str, pd.DataFrame] = {}
        for ticker, frame in frames.items():
            if not isinstance(frame.index, pd.DatetimeIndex):
                raise ValueError("market index must be a DatetimeIndex")
            if frame.index.tz is not None or not frame.index.is_unique:
                raise ValueError("market dates must be tz-naive and unique")
            if not frame.index.is_monotonic_increasing or frame.empty:
                raise ValueError("market dates must be sorted and nonempty")
            if not frame.index.equals(frame.index.normalize()):
                raise ValueError("market observations must be calendar dates")
            self._frames[ticker] = frame.copy(deep=True)
        calendar = self._frames[ASSETS[0]].index
        if any(not self._frames[ticker].index.equals(calendar) for ticker in ASSETS):
            raise ValueError("ETF calendars must be identical")
        self._calendar = pd.DatetimeIndex(calendar.copy())
        self._close_returns = {ticker: close_to_close(self._frames[ticker]) for ticker in ASSETS}

    @property
    def calendar(self) -> pd.DatetimeIndex:
        """Return the full snapshot calendar; decision code must use a DataView."""
        return self._calendar.copy()

    @property
    def tickers(self) -> tuple[str, ...]:
        return tuple(self._frames)

    def frame(self, ticker: str) -> pd.DataFrame:
        """Copy a full frame for causal vectorized processing, never per-decision access."""
        return self._frames[ticker].copy(deep=True)

    def view(self, until: date | str | pd.Timestamp) -> DataView:
        """Create a view whose latest accessible observation is decision close `until`."""
        return DataView(self, pd.Timestamp(until))


class DataView:
    """Bounded history through a decision close; public accessors always return copies."""

    def __init__(self, market: MarketData, until: pd.Timestamp):
        if until.tz is not None:
            raise ValueError("view cutoff must be tz-naive")
        self.until = until
        # MarketData owns its frames and never exposes mutable aliases. Slice once, copy at access.
        self._frames = {ticker: frame.loc[:until] for ticker, frame in market._frames.items()}
        self._returns = {
            ticker: series.loc[:until] for ticker, series in market._close_returns.items()
        }

    def close_returns(self, ticker: str, n: int) -> pd.Series[float]:
        """Copy the last n causal daily simple total returns at or before decision close."""
        if n <= 0:
            raise ValueError("return window length must be positive")
        return self._returns[ticker].iloc[-n:].copy(deep=True)

    @property
    def calendar(self) -> pd.DatetimeIndex:
        """Return only trading dates at or before the decision close."""
        return pd.DatetimeIndex(self._frames[ASSETS[0]].index.copy())

    def _check(self, when: date | str | pd.Timestamp) -> pd.Timestamp:
        timestamp = pd.Timestamp(when)
        if timestamp > self.until:
            raise LookAheadError(f"requested {timestamp.date()} after {self.until.date()}")
        return timestamp

    def frame(self, ticker: str) -> GuardedFrame:
        """Expose guarded row selection and copied columns through the decision close."""
        return GuardedFrame(self._frames[ticker], self.until)

    def row(self, ticker: str, when: date | str | pd.Timestamp) -> pd.Series[float]:
        """Return the row at `when` only if it is at or before the decision close."""
        result = self._frames[ticker].loc[self._check(when)]
        assert isinstance(result, pd.Series)
        return result.copy(deep=True)

    def history(
        self,
        ticker: str,
        *,
        start: date | str | pd.Timestamp | None = None,
        end: date | str | pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        """Copy an inclusive interval; explicitly requested future endpoints raise."""
        left = None if start is None else self._check(start)
        right = self.until if end is None else self._check(end)
        return self._frames[ticker].loc[left:right].copy(deep=True)

    def window(self, ticker: str, field: str, n: int) -> pd.Series[float]:
        """Copy the last n observations ending at or before the decision close."""
        if n <= 0:
            raise ValueError("window length must be positive")
        return self._frames[ticker][field].iloc[-n:].copy(deep=True)
