"""Naive independent raw-price arithmetic on the three pre-specified crisis Fridays."""

import math
import statistics

import numpy as np
import pandas as pd
import pytest

from aatc.config import load_protocol
from aatc.data.returns import open_to_open
from aatc.strategies.sleeves import sleeve_targets

pytestmark = pytest.mark.slow


@pytest.mark.parametrize("decision", ["2008-10-10", "2020-03-20", "2022-06-17"])
def test_spot_check_dates(real_snapshot, decision):
    config = load_protocol()
    # Reference code reads raw frames only; no production returns, schedules or sleeve helpers.
    tickers = ("SPY", "IEF", "GLD", "SHY")
    frames = {ticker: real_snapshot.frame(ticker) for ticker in tickers}
    mom, vol = [], []
    for ticker in tickers:
        rows = frames[ticker].loc[:decision].to_dict("records")
        trailing = []
        for i in range(len(rows) - config.sleeves.momentum_window, len(rows)):
            trailing.append((rows[i]["Close"] + rows[i]["Dividends"]) / rows[i - 1]["Close"] - 1)
        mom.append(math.prod(1 + r for r in trailing) - 1)
        vol.append(statistics.stdev(math.log1p(r) for r in trailing[-config.sleeves.vol_window :]))
    active = [i for i in range(3) if mom[i] > mom[3]]
    a = [0.0] * 4
    if active:
        inverse_sum = sum(1 / vol[i] for i in active)
        for i in active:
            a[i] = min((1 / vol[i]) / inverse_sum, config.sleeves.cap)
    a[3] = 1 - sum(a[:3])
    b = [0.0] * 4
    free = [0, 1, 2]
    while free:
        residual = 1 - sum(b)
        raw_sum = sum(1 / vol[i] for i in free)
        proposed = {i: residual / vol[i] / raw_sum for i in free}
        capped = [i for i in free if proposed[i] > config.sleeves.cap]
        if not capped:
            for i in free:
                b[i] = proposed[i]
            break
        for i in capped:
            b[i] = config.sleeves.cap
            free.remove(i)
    actual = sleeve_targets(real_snapshot.view(decision), config)
    np.testing.assert_allclose(actual[:2], [a, b], atol=1e-12, rtol=0)
    calendar = list(frames["SPY"].index)
    execution = next(d for d in calendar if d > pd.Timestamp(decision))
    next_friday = pd.Timestamp(decision) + pd.Timedelta(days=7)
    next_week = [d for d in calendar if d.isocalendar()[:2] == next_friday.isocalendar()[:2]]
    exit_date = next(d for d in calendar if d > next_week[-1])
    for ticker in tickers:
        frame = frames[ticker]
        dividends = sum(
            float(frame.loc[d, "Dividends"]) for d in calendar if execution < d <= exit_date
        )
        expected = (float(frame.loc[exit_date, "Open"]) + dividends) / float(
            frame.loc[execution, "Open"]
        ) - 1
        actual_return = open_to_open(
            frame, pd.DatetimeIndex([execution]), pd.DatetimeIndex([exit_date])
        ).iloc[0]
        assert actual_return == pytest.approx(expected, abs=1e-12)
