"""Hand-computed reference pattern for raw-price dividend accounting and timing."""

import numpy as np
import pandas as pd
import pytest

from aatc.data.returns import close_to_close, open_to_open

pytestmark = pytest.mark.unit


@pytest.fixture
def prices():
    """Day 0 dividend is outside every interval; day 2 has a deliberately large dividend."""
    return pd.DataFrame(
        {
            "Open": [100.0, 110.0, 105.0, 120.0, 125.0],
            "Close": [100.0, 108.0, 104.0, 121.0, 126.0],
            "Dividends": [7.0, 2.0, 3.0, 0.0, 5.0],
        },
        index=pd.bdate_range("2020-01-06", periods=5),
    )


def test_close_to_close_tr_handcrafted(prices):
    # Each ex-date cash flow enters exactly once: (108+2)/100-1, (104+3)/108-1, etc.
    expected = [np.nan, 110 / 100 - 1, 107 / 108 - 1, 121 / 104 - 1, 131 / 121 - 1]
    np.testing.assert_allclose(close_to_close(prices), expected, atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        close_to_close(prices, log=True), np.log1p(expected), atol=1e-12, rtol=0
    )
    assert close_to_close(prices).dtype == np.float64


def test_open_to_open_tr_handcrafted(prices):
    dates = prices.index
    starts, ends = dates[[0, 1, 2, 0]], dates[[1, 2, 4, 4]]
    # (0,1]: 2; (1,2]: 3; (2,4]: 5; (0,4]: 2+3+0+5. Never include Div[start].
    expected = [(110 + 2) / 100 - 1, (105 + 3) / 110 - 1, (125 + 5) / 105 - 1, (125 + 10) / 100 - 1]
    np.testing.assert_allclose(open_to_open(prices, starts, ends), expected, atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        open_to_open(prices, starts, ends, log=True), np.log1p(expected), atol=1e-12, rtol=0
    )
    assert open_to_open(prices, starts, ends).dtype == np.float64
    # Dividend cash in adjacent intervals adds to cash for their union (no reinvestment assumed).
    assert prices.loc[dates[1] :, "Dividends"].sum() == 10.0


def test_open_return_invalid_endpoints(prices):
    dates = prices.index
    for starts, ends in [
        (dates[:1], dates[:2]),
        (dates[:1], dates[:1]),
        (dates[1:2], dates[:1]),
        (pd.DatetimeIndex(["1999-01-01"]), dates[:1]),
    ]:
        with pytest.raises(ValueError):
            open_to_open(prices, starts, ends)
    assert open_to_open(prices, dates[:0], dates[:0]).empty


def test_return_future_invariance(prices):
    cutoff = prices.index[2]
    expected = close_to_close(prices).loc[:cutoff]
    poisoned = prices.copy()
    poisoned.loc[poisoned.index > cutoff] *= 100
    pd.testing.assert_series_equal(expected, close_to_close(poisoned).loc[:cutoff])
    pd.testing.assert_series_equal(expected, close_to_close(prices.loc[:cutoff]))
