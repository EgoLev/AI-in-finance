"""Unchanged inherited validation rejects actions/calendar faults before a confirmation fit."""

import importlib.util

import numpy as np
import pandas as pd
import pytest

from aatc.config import load_protocol
from aatc.data.calendar import required_closures
from aatc.data.snapshot import ETF_COLUMNS

pytestmark = pytest.mark.unit


def test_confirmation_data_checks_are_inherited_not_a_new_return_algorithm():
    spec = importlib.util.spec_from_file_location("study2_K_entry", "scripts/study2_launch_K.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = load_protocol()
    calendar = pd.bdate_range("2010-01-04", "2010-12-31").difference(
        required_closures(config.data.start, config.data.cutoff)
    )
    frame = pd.DataFrame(0.0, index=calendar, columns=ETF_COLUMNS)
    for column in ("Open", "High", "Low", "Close", "Adj Close"):
        frame[column] = 100.0
    frame["Volume"] = 1.0
    frames = {a: frame.copy() for a in config.data.tickers}
    frames["^IRX"] = pd.DataFrame({"Close": np.full(len(calendar), 2.0)}, index=calendar)
    assert all(v == 0 for v in module.verify_frames(frames, frame, config).values())
    with pytest.raises(ValueError, match="calendar differs"):
        module.verify_frames(frames, frame.iloc[1:], config)
    bad = frame.copy()
    bad.loc[calendar[0], "Stock Splits"] = 4.0
    with pytest.raises(ValueError, match="unexpected stock split"):
        module.verify_frames(frames, bad, config)
