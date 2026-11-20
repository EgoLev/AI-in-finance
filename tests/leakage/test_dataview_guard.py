"""Decision-time guards must reject explicit future access, including slices."""

import numpy as np
import pandas as pd
import pytest
from conftest import poison_after

from aatc.data.view import LookAheadError, MarketData

pytestmark = pytest.mark.leakage


def test_dataview_guard(synthetic_market):
    market = synthetic_market(12)
    cutoff, future = market.calendar[100:102]
    view = market.view(cutoff)
    frame = view.frame("SPY")
    for access in [
        lambda: view.row("SPY", future),
        lambda: view.history("SPY", end=future),
        lambda: view.history("SPY", start=future),
        lambda: frame.loc[future],
        lambda: frame.loc[:future],
        lambda: frame.loc[[cutoff, future], "Close"],
        lambda: frame.iloc[101],
        lambda: frame.iloc[:102],
        lambda: frame.iloc[[0, 101]],
    ]:
        with pytest.raises(LookAheadError):
            access()
    pd.testing.assert_series_equal(view.row("SPY", cutoff), market.frame("SPY").loc[cutoff])
    pd.testing.assert_series_equal(frame.loc[cutoff], view.row("SPY", cutoff))
    pd.testing.assert_series_equal(frame.iloc[-1], view.row("SPY", cutoff))
    pd.testing.assert_series_equal(
        view.window("SPY", "Close", 3), market.frame("SPY")["Close"].iloc[98:101]
    )
    assert frame.index.max() == cutoff
    assert view.calendar.max() == cutoff
    assert view.history("SPY").index.max() == cutoff
    assert frame["Close"].index.max() == cutoff
    assert len(frame) == 101
    with pytest.raises(ValueError):
        view.window("SPY", "Close", 0)


def test_copies_and_poisoning(synthetic_market):
    market = synthetic_market(0)
    cutoff = market.calendar[500]
    poisoned = poison_after(market, cutoff, 22)
    for ticker in market.tickers:
        pd.testing.assert_frame_equal(
            market.view(cutoff).history(ticker), poisoned.view(cutoff).history(ticker)
        )
        assert not market.frame(ticker).equals(poisoned.frame(ticker))
    frame = market.frame("SPY")
    frame.iloc[0, 0] = -1
    assert market.frame("SPY").iloc[0, 0] > 0
    view = market.view(cutoff)
    copy = view.history("SPY")
    copy.iloc[-1, 0] = -1
    assert view.row("SPY", cutoff)["Open"] > 0
    pd.testing.assert_frame_equal(synthetic_market(0).frame("SPY"), market.frame("SPY"))
    assert (market.frame("SPY")["Open"] != market.frame("SPY")["Close"]).all()
    assert market.frame("SPY")["Dividends"].sum() > 0
    assert np.isfinite(market.frame("SPY").to_numpy()).all()


@pytest.mark.parametrize(
    "failure", ["missing", "timezone", "duplicate", "sort", "calendar", "intraday", "index"]
)
def test_invalid_market_rejected(synthetic_market, failure):
    market = synthetic_market(0)
    frames = {ticker: market.frame(ticker) for ticker in market.tickers}
    if failure == "missing":
        frames.pop("SPY")
    elif failure == "timezone":
        frames["SPY"].index = frames["SPY"].index.tz_localize("UTC")
    elif failure == "duplicate":
        frames["SPY"] = pd.concat([frames["SPY"], frames["SPY"].iloc[-1:]])
    elif failure == "sort":
        frames["SPY"] = frames["SPY"].iloc[::-1]
    elif failure == "calendar":
        frames["SPY"] = frames["SPY"].iloc[:-1]
    elif failure == "intraday":
        frames["SPY"].index += pd.Timedelta(hours=1)
    else:
        frames["SPY"] = frames["SPY"].reset_index(drop=True)
    with pytest.raises(ValueError):
        MarketData(frames)
