"""Trading-close alignment and continuity checks from notebook cells 4 and 9."""

import numpy as np


def test_signal_execution_and_holding(calendar, daily):
    assert (calendar["signal"] < calendar["execution"]).all()
    assert (calendar["execution"] < calendar["first return"]).all()
    assert (calendar["first return"] <= calendar["next execution"]).all()
    dates = daily.index
    for left, right in (("signal", "execution"), ("execution", "first return")):
        np.testing.assert_array_equal(dates[dates.get_indexer(calendar[left]) + 1], calendar[right])
    np.testing.assert_array_equal(calendar["execution"].iloc[1:], calendar["next execution"].iloc[:-1])
    traded_weeks = dates.to_period("W-SUN").unique()
    np.testing.assert_array_equal(calendar.index, traded_weeks[:len(calendar)])
    np.testing.assert_array_equal(calendar.index, calendar["signal"].dt.to_period("W-SUN"))
