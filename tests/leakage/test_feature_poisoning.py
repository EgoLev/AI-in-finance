"""Frozen poisoning/truncation judge and deliberately leaky canary that validates the judge."""

import pandas as pd
import pytest
from conftest import poison_after

from aatc.config import load_protocol
from aatc.data.view import MarketData
from aatc.features.daily import daily_features
from aatc.features.normalizer import Normalizer

pytestmark = pytest.mark.leakage


def assert_past_equal(clean, changed, cutoff):
    pd.testing.assert_frame_equal(clean.loc[:cutoff], changed.loc[:cutoff], check_exact=True)


@pytest.mark.parametrize("cutoff", ["2010-01-04", "2010-04-02", "2011-04-22"])
def test_future_poisoning_features(synthetic_market, cutoff):
    market, config = synthetic_market(17), load_protocol()
    clean = daily_features(market, config)
    changed = daily_features(poison_after(market, cutoff, 81), config)
    assert_past_equal(clean, changed, cutoff)
    view = market.view(cutoff)
    truncated = MarketData({ticker: view.history(ticker) for ticker in market.tickers})
    assert_past_equal(clean, daily_features(truncated, config), cutoff)


def test_future_poisoning_normalizer(synthetic_market):
    market, config = synthetic_market(22), load_protocol()
    train_end = pd.Timestamp("2010-12-31")
    clean = Normalizer.fit(daily_features(market, config), train_end, config.features.zscore_clip)
    changed = Normalizer.fit(
        daily_features(poison_after(market, train_end, 8), config),
        train_end,
        config.features.zscore_clip,
    )
    pd.testing.assert_series_equal(clean.mean, changed.mean, check_exact=True)
    pd.testing.assert_series_equal(clean.std, changed.std, check_exact=True)


def test_canary_leak_is_detected(synthetic_market):
    market = synthetic_market(0)
    cutoff = market.calendar[500]
    changed = poison_after(market, cutoff, 3)
    # The sole intentional negative shift in the repository is this deliberately leaky canary.
    clean = market.frame("SPY")[["Close"]].shift(-1)
    leaky = changed.frame("SPY")[["Close"]].shift(-1)
    with pytest.raises(AssertionError):
        assert_past_equal(clean, leaky, cutoff)
