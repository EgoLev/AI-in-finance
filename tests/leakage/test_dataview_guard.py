"""Any explicit future request through the view fails before pandas selection."""

from collections.abc import Callable
from dataclasses import FrozenInstanceError

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal

from aatc import ASSETS
from aatc.data.view import LookAheadError, MarketData

pytestmark = pytest.mark.leakage


@pytest.mark.parametrize("ticker", [*ASSETS, "^IRX"])
def test_dataview_guard(synthetic_market: Callable[[int], MarketData], ticker: str) -> None:
    market = synthetic_market(0)
    boundary, future = market.calendar[100:102]
    view = market.view(until=boundary)
    frame = view[ticker]
    with pytest.raises(LookAheadError):
        frame.row(future)
    with pytest.raises(LookAheadError):
        frame.loc[future]
    with pytest.raises(LookAheadError):
        frame.loc[[boundary, future]]
    with pytest.raises(LookAheadError):
        frame.loc[:future]
    with pytest.raises(LookAheadError):
        frame.loc[future:]
    with pytest.raises(LookAheadError):
        frame[boundary:future]
    with pytest.raises(LookAheadError):
        frame.iloc[101]
    with pytest.raises(LookAheadError):
        frame.iloc[[0, 101]]
    with pytest.raises(LookAheadError):
        frame.iloc[:102]
    with pytest.raises(LookAheadError):
        frame.iloc[101:]
    # Absent future labels and out-of-range bounds must not silently truncate.
    with pytest.raises(LookAheadError):
        frame.loc[market.calendar[-1] + pd.Timedelta(days=1)]


def test_historical_rows_slices_windows_and_copies(
    synthetic_market: Callable[[int], MarketData],
) -> None:
    market = synthetic_market(0)
    boundary = market.calendar[100]
    view = market.view(until=boundary.date())
    expected = market.frames["SPY"].iloc[:101]
    frame = view["SPY"]
    assert_frame_equal(frame.to_pandas(), expected)
    assert_frame_equal(frame.loc[:], expected)
    assert_frame_equal(frame.iloc[:], expected)
    assert_frame_equal(frame.iloc[:101], expected)
    assert_frame_equal(frame.loc[[boundary]], expected.tail(1))
    assert_frame_equal(frame.iloc[[0, -1]], expected.iloc[[0, -1]])
    assert_series_equal(frame.row(str(boundary.date())), expected.iloc[-1])
    assert_series_equal(frame.loc[boundary], expected.iloc[-1])
    assert_series_equal(frame.iloc[-1], expected.iloc[-1])
    assert_series_equal(view.window("SPY", "Close", 3), expected["Close"].tail(3))
    assert_series_equal(view.window("SPY", "Close", 101), expected["Close"])
    assert_frame_equal(frame[market.calendar[98] : boundary], expected.tail(3))
    assert frame.index.equals(expected.index)
    assert frame.columns.equals(expected.columns)
    assert view.calendar.equals(expected.index)
    assert view.tickers == (*ASSETS, "^IRX")
    copy = frame.to_pandas()
    copy.iloc[-1, 0] = -999
    assert_frame_equal(frame.to_pandas(), expected)
    window = view.window("SPY", "Close", 3)
    window.iloc[-1] = -999
    assert_series_equal(view.window("SPY", "Close", 3), expected["Close"].tail(3))
    with pytest.raises(FrozenInstanceError):
        view.until = market.calendar[-1]


def test_input_and_export_mutations_cannot_change_market(
    synthetic_market: Callable[[int], MarketData],
) -> None:
    original = synthetic_market(0)
    frames = original.frames
    market = MarketData(frames)
    expected = frames["SPY"].copy()
    frames["SPY"].iloc[0, 0] = -999
    exported = market.frames
    exported["SPY"].iloc[0, 0] = -998
    assert_frame_equal(market.frames["SPY"], expected)
    calendar = market.calendar
    calendar.name = "changed"
    assert market.calendar.name is None


@pytest.mark.parametrize("n", [0, -1, 102])
def test_invalid_windows_raise(synthetic_market: Callable[[int], MarketData], n: int) -> None:
    view = synthetic_market(0).view(until="2008-01-02")
    with pytest.raises(ValueError):
        view.window("SPY", "Close", n)


@pytest.mark.parametrize("boundary_index", [0, 57, 127, 500])
def test_truncation_and_future_poisoning(
    synthetic_market: Callable[[int], MarketData],
    poison_after: Callable[[MarketData, pd.Timestamp, int], MarketData],
    boundary_index: int,
) -> None:
    market = synthetic_market(0)
    boundary = market.calendar[boundary_index]
    clean = market.view(until=boundary)
    poisoned = poison_after(market, boundary, 5).view(until=boundary)
    truncated = MarketData(
        {ticker: frame.loc[:boundary] for ticker, frame in market.frames.items()}
    ).view(until=boundary)
    for ticker in clean.tickers:
        assert_frame_equal(clean[ticker].to_pandas(), poisoned[ticker].to_pandas())
        assert_frame_equal(clean[ticker].to_pandas(), truncated[ticker].to_pandas())


def test_empty_history_and_invalid_requests(
    synthetic_market: Callable[[int], MarketData],
) -> None:
    market = synthetic_market(0)
    view = market.view(until="2007-12-31")
    assert len(view["SPY"].to_pandas()) == 0
    assert len(view.calendar) == 0
    with pytest.raises(LookAheadError):
        view["SPY"].iloc[0]
    with pytest.raises(ValueError, match="history"):
        view.window("SPY", "Close", 1)
    with pytest.raises(KeyError):
        view["UNKNOWN"]
    with pytest.raises(KeyError):
        market.view(until="2008-01-02").window("SPY", "unknown", 1)
    with pytest.raises(ValueError, match="date"):
        market.view(until=pd.NaT)
    with pytest.raises(ValueError, match="date"):
        market.view(until="2008-01-02T12:00:00")
    with pytest.raises(ValueError, match="date"):
        market.view(until="2008-01-02T00:00:00Z")


def test_nontrading_boundary_uses_latest_historical_day(
    synthetic_market: Callable[[int], MarketData],
) -> None:
    market = synthetic_market(0)
    view = market.view(until="2008-03-23")
    assert view.calendar[-1] == pd.Timestamp("2008-03-20")
    assert view.window("SPY", "Close", 1).index[-1] == pd.Timestamp("2008-03-20")
    assert view["SPY"].iloc[-1].name == pd.Timestamp("2008-03-20")
    with pytest.raises(LookAheadError):
        view["SPY"].loc["2008-03-24"]


def test_auxiliary_calendar_can_differ(synthetic_market: Callable[[int], MarketData]) -> None:
    frames = synthetic_market(0).frames
    frames["^IRX"] = frames["^IRX"].iloc[::2]
    market = MarketData(frames)
    boundary = market.calendar[5]
    view = market.view(until=boundary)
    assert view["^IRX"].index[-1] == market.calendar[4]
    with pytest.raises(LookAheadError):
        view["^IRX"].iloc[3]


@pytest.mark.parametrize("kind", ["missing", "mismatch", "unsorted", "duplicate", "tz", "time"])
def test_market_rejects_invalid_calendars(
    synthetic_market: Callable[[int], MarketData], kind: str
) -> None:
    frames = synthetic_market(0).frames
    if kind == "missing":
        del frames["SPY"]
    elif kind == "mismatch":
        frames["IEF"] = frames["IEF"].iloc[1:]
    elif kind == "unsorted":
        frames["SPY"] = frames["SPY"].iloc[::-1]
    elif kind == "duplicate":
        frames["SPY"] = pd.concat([frames["SPY"].iloc[:1], frames["SPY"]])
    elif kind == "tz":
        frames["SPY"].index = frames["SPY"].index.tz_localize("UTC")
    else:
        frames["SPY"].index += pd.Timedelta(hours=1)
    with pytest.raises(ValueError):
        MarketData(frames)


def test_market_rejects_nondatetime_index(
    synthetic_market: Callable[[int], MarketData],
) -> None:
    frames = synthetic_market(0).frames
    frames["SPY"] = frames["SPY"].reset_index(drop=True)
    with pytest.raises(ValueError, match="DatetimeIndex"):
        MarketData(frames)


def test_fixture_is_reproducible_and_contains_holidays(
    synthetic_market: Callable[[int], MarketData],
) -> None:
    one, two = synthetic_market(3), synthetic_market(3)
    for ticker in one.frames:
        assert_frame_equal(one.frames[ticker], two.frames[ticker])
    assert pd.Timestamp("2008-03-21") not in one.calendar
    assert pd.Timestamp("2008-05-26") not in one.calendar
    assert (one.frames["SPY"]["Dividends"] > 0).sum() == 48
    assert (one.frames["GLD"]["Dividends"] == 0).all()
