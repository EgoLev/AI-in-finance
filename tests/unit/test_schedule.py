"""Frozen schedule timing examples, including skipped weeks and unevaluable endpoints."""

import numpy as np
import pandas as pd
import pytest

from aatc import ASSETS
from aatc.data.view import MarketData
from aatc.schedule import build_schedule, holding_period_returns

pytestmark = pytest.mark.unit


def test_friday_and_monday_holidays():
    calendar = pd.bdate_range("2020-04-06", "2020-04-27").difference(
        pd.to_datetime(["2020-04-10", "2020-04-13"])
    )
    friday = build_schedule(calendar, 4)
    assert friday["decision"].iloc[0] == pd.Timestamp("2020-04-09")
    assert friday["execution"].iloc[0] == pd.Timestamp("2020-04-14")
    monday = build_schedule(calendar, 0)
    assert pd.Timestamp("2020-04-13") not in set(monday["decision"])
    assert monday["decision"].tolist() == list(
        pd.to_datetime(["2020-04-06", "2020-04-20", "2020-04-27"])
    )


def test_evaluability_and_date_order():
    calendar = pd.bdate_range("2021-01-04", "2021-01-29")
    schedule = build_schedule(calendar, 4)
    assert schedule["decision"].tolist() == list(
        pd.to_datetime(["2021-01-08", "2021-01-15", "2021-01-22", "2021-01-29"])
    )
    assert schedule["evaluable"].tolist() == [True, True, False, False]
    valid = schedule.loc[schedule["evaluable"]]
    assert (valid["decision"] < valid["execution"]).all()
    assert (valid["execution"] < valid["exit"]).all()
    assert valid["exit"].iloc[-1] == pd.Timestamp("2021-01-25")
    assert (
        schedule["exit"]
        .iloc[:-1]
        .reset_index(drop=True)
        .equals(schedule["execution"].iloc[1:].reset_index(drop=True))
    )


def test_open_outcomes_not_decision_close():
    calendar = pd.bdate_range("2020-01-03", "2020-01-24")
    frames = {}
    for ticker in ASSETS:
        opening = (
            np.where(calendar >= "2020-01-13", 150.0, 100.0)
            if ticker == "SPY"
            else np.full(len(calendar), 100.0)
        )
        frames[ticker] = pd.DataFrame(
            {"Open": opening, "Close": 100.0, "Dividends": 0.0}, index=calendar
        )
    schedule = build_schedule(calendar, 4)
    returns = holding_period_returns(MarketData(frames), schedule)
    # Old SPY target earns (150/100)-1 from Jan 6 to Jan 13; next target starts at 150.
    assert returns.shape == (2, 4)
    np.testing.assert_allclose(returns[:, 0], [0.5, 0.0], atol=1e-12, rtol=0)
    np.testing.assert_array_equal(returns[:, 1:], np.zeros((2, 3)))


@pytest.mark.parametrize("weekday", [-1, 5])
def test_invalid_weekday(weekday):
    with pytest.raises(ValueError):
        build_schedule(pd.bdate_range("2020-01-01", periods=20), weekday)


def test_empty_calendar():
    schedule = build_schedule(pd.DatetimeIndex([]), 4)
    assert schedule.empty
    assert list(schedule.columns) == ["decision", "execution", "exit", "evaluable"]
