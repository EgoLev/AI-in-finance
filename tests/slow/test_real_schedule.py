"""Frozen real-calendar Good Friday schedule and cutoff checks."""

import pandas as pd
import pytest

from aatc.config import load_protocol
from aatc.data.calendar import good_friday
from aatc.schedule import build_schedule

pytestmark = pytest.mark.slow


def test_good_friday_decisions_and_cutoff(real_snapshot):
    config = load_protocol()
    schedule = build_schedule(real_snapshot.calendar, config.schedule.primary_weekday)
    decisions = set(schedule["decision"])
    for year in range(config.data.start.year, config.data.cutoff.year + 1):
        friday = pd.Timestamp(good_friday(year))
        if real_snapshot.calendar[0] < friday < real_snapshot.calendar[-1]:
            assert friday - pd.Timedelta(days=1) in decisions
    valid = schedule.loc[schedule["evaluable"]]
    assert (valid["exit"] <= pd.Timestamp(config.data.cutoff)).all()
    assert valid["exit"].iloc[-1] == pd.Timestamp("2026-11-09")
