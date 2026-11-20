"""Derived cached returns retain the same bounded/copying contract as raw market history."""

import pandas as pd
import pytest
from conftest import poison_after

from aatc.data.returns import close_to_close

pytestmark = pytest.mark.leakage


def test_cached_returns_are_causal_copies(synthetic_market):
    market = synthetic_market(4)
    cutoff = market.calendar[500]
    view = market.view(cutoff)
    expected = close_to_close(market.frame("SPY")).loc[:cutoff].iloc[-10:]
    pd.testing.assert_series_equal(view.close_returns("SPY", 10), expected)
    changed = poison_after(market, cutoff, 3)
    pd.testing.assert_series_equal(
        changed.view(cutoff).close_returns("SPY", 10), expected, check_exact=True
    )
    retrieved = view.close_returns("SPY", 10)
    retrieved.iloc[-1] = -100.0
    pd.testing.assert_series_equal(view.close_returns("SPY", 10), expected)
    raw = view.history("SPY")
    raw.iloc[-1, 0] = -100.0
    assert market.frame("SPY").iloc[500, 0] > 0
    assert view.history("SPY").iloc[-1, 0] > 0
    with pytest.raises(ValueError, match="positive"):
        view.close_returns("SPY", 0)
