"""Offline, fail-closed snapshot integrity and vendor total-return cross-checks."""

from __future__ import annotations

import numpy as np
import pandas as pd

from aatc.config import (
    ADJCLOSE_ANNUAL_TOLERANCE,
    BOND_DAILY_RETURN_LIMIT,
    CALENDAR_DAYS_PER_YEAR,
    OTHER_DAILY_RETURN_LIMIT,
    Protocol,
)
from aatc.data.calendar import required_closures, trading_calendar
from aatc.data.returns import close_to_close
from aatc.data.snapshot import ETF_COLUMNS
from aatc.data.view import MarketData


def align_irx(market: MarketData, config: Protocol) -> pd.Series[float]:
    """Align the last known IRX close causally; reject leading gaps or > configured stale days."""
    source = market.frame(config.data.risk_free_ticker)["Close"]
    calendar = market.calendar
    union = source.index.union(calendar).sort_values()
    known = source.reindex(union).ffill().reindex(calendar)
    # Count trading days strictly since the last nonmissing observation, including off-calendar quotes.
    valid_source = source.dropna().index
    positions = valid_source.searchsorted(calendar, side="right") - 1
    if (positions < 0).any() or known.isna().any():
        raise ValueError("IRX has no known past observation at snapshot start")
    last_dates = valid_source[positions]
    stale = np.arange(len(calendar)) - calendar.searchsorted(last_dates, side="right") + 1
    if (stale > config.data.max_irx_stale_days).any():
        raise ValueError("IRX forward-fill stretch exceeds configured stale limit")
    if not np.isfinite(known.to_numpy()).all():
        raise ValueError("IRX contains non-finite values")
    return known.astype("float64")


def validate_schema(market: MarketData, config: Protocol) -> None:
    """Check raw snapshot schema and economic bounds using full realized observations."""
    frames = {ticker: market.frame(ticker) for ticker in config.data.tickers}
    trading_calendar(frames)
    for ticker, frame in frames.items():
        if tuple(frame.columns) != ETF_COLUMNS:
            raise ValueError(f"invalid columns: {ticker}")
        if any(not pd.api.types.is_numeric_dtype(dtype) for dtype in frame.dtypes):
            raise ValueError(f"nonnumeric columns: {ticker}")
        if not np.isfinite(frame.to_numpy(dtype=np.float64)).all():
            raise ValueError(f"non-finite values: {ticker}")
        prices = frame[["Open", "High", "Low", "Close", "Adj Close"]]
        if (
            (prices <= 0).any().any()
            or (frame["Dividends"] < 0).any()
            or (frame["Volume"] < 0).any()
        ):
            raise ValueError(f"invalid prices/dividends/volume: {ticker}")
        if (frame["Low"] > frame[["Open", "Close"]].min(axis=1)).any() or (
            frame["High"] < frame[["Open", "Close"]].max(axis=1)
        ).any():
            raise ValueError(f"OHLC bounds violated: {ticker}")
        if (frame["Stock Splits"] != 0).any():
            raise ValueError(f"unexpected stock split: {ticker}")
        if ticker == "GLD" and (frame["Dividends"] != 0).any():
            raise ValueError("GLD must have no dividends")
        if (
            frame.index.min().date() < config.data.start
            or frame.index.max().date() > config.data.cutoff
        ):
            raise ValueError(f"dates outside configured range: {ticker}")
    irx = market.frame(config.data.risk_free_ticker)
    if tuple(irx.columns) != ("Close",):
        raise ValueError("IRX must contain only Close")
    align_irx(market, config)


def annualized_crosscheck(frame: pd.DataFrame) -> float:
    """Compare realized annualized raw-price TR and vendor adjusted-close growth over all rows."""
    years = (frame.index[-1] - frame.index[0]).days / CALENDAR_DAYS_PER_YEAR
    ours = float(np.prod(1 + close_to_close(frame).iloc[1:].to_numpy(dtype=np.float64)))
    vendor = float(frame["Adj Close"].iloc[-1] / frame["Adj Close"].iloc[0])
    return float(abs(ours ** (1 / years) - vendor ** (1 / years)))


def verify_market(market: MarketData, config: Protocol) -> dict[str, float]:
    """Validate the entire realized snapshot; this is integrity checking, never model selection."""
    validate_schema(market, config)
    for closure in required_closures(config.data.start, config.data.cutoff):
        if closure in market.calendar:
            raise ValueError(f"market closure present in calendar: {closure.date()}")
    differences = {}
    for ticker in config.data.tickers:
        frame = market.frame(ticker)
        limit = BOND_DAILY_RETURN_LIMIT if ticker in ("IEF", "SHY") else OTHER_DAILY_RETURN_LIMIT
        extreme = close_to_close(frame).abs() > limit
        if extreme.any():
            raise ValueError(
                f"extreme daily total returns for {ticker}: {list(frame.index[extreme])}"
            )
        difference = annualized_crosscheck(frame)
        if difference >= ADJCLOSE_ANNUAL_TOLERANCE:
            raise ValueError(f"adjusted-close cross-check failed: {ticker}: {difference}")
        differences[ticker] = difference
    return differences
