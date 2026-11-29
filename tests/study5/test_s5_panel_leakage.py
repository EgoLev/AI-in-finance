"""All three input histories can be poisoned after a decision without changing its inputs."""

import numpy as np
import pandas as pd
import pytest
from test_s5_panel import frames, small_config

from aatc.study5.folds import allowed_rows
from aatc.study5.panel import build_panel_from_frames

pytestmark = pytest.mark.leakage


def test_lag_one_may_observations_first_available_in_june() -> None:
    industry, market, macro = frames()
    clean = build_panel_from_frames(industry, market, macro, small_config())
    macro.loc["2024-05-31", ["tms", "dfy"]] += 100
    changed = build_panel_from_frames(industry, market, macro, small_config())
    before = clean.decision_date <= np.datetime64("2024-05-31")
    assert before.any()
    for field in ("decision_day", "active", "x_asset", "x_market_raw", "x_macro_raw", "har_raw"):
        np.testing.assert_array_equal(
            getattr(clean, field)[before], getattr(changed, field)[before]
        )
    first_june = np.flatnonzero(clean.decision_date >= np.datetime64("2024-06-01"))[0]
    np.testing.assert_array_equal(
        changed.x_macro_raw[first_june, :2] - clean.x_macro_raw[first_june, :2], [100, 100]
    )


@pytest.mark.parametrize("use_nan", [False, True])
def test_holding_window_cannot_change_the_decision_universe(use_nan: bool) -> None:
    industry, market, macro = frames()
    config = small_config()
    clean = build_panel_from_frames(industry, market, macro, config)
    start, end = clean.exec_day[0], clean.exit_day[0]
    replacement = np.random.default_rng(41).uniform(-0.2, 0.2, (end - start, len(industry.columns)))
    industry.iloc[start + 1 : end + 1] = np.nan if use_nan else replacement
    changed = build_panel_from_frames(industry, market, macro, config)
    assert clean.decision_day[0] == changed.decision_day[0]
    np.testing.assert_array_equal(changed.active[0], clean.active[0])
    assert changed.ret[0, 0] != clean.ret[0, 0]


@pytest.mark.parametrize("use_nan", [False, True])
def test_future_poisoning_is_bit_identical(use_nan: bool) -> None:
    inputs = frames()
    config = small_config()
    clean = build_panel_from_frames(*inputs, config)
    cutoff = pd.Timestamp("2024-06-07")
    rng = np.random.default_rng(177)
    for frame in inputs:
        future = frame.index > cutoff
        assert future.any()
        frame.loc[future, :] = (
            np.nan
            if use_nan and frame is not inputs[1]
            else rng.normal(size=(future.sum(), len(frame.columns)))
        )
    poisoned = build_panel_from_frames(*inputs, config)
    before = clean.decision_date <= cutoff.to_datetime64()
    after = poisoned.decision_date <= cutoff.to_datetime64()
    assert before.sum() > 1
    for field in ("decision_day", "active", "x_asset", "x_market_raw", "x_macro_raw", "har_raw"):
        assert getattr(clean, field)[before].tobytes() == getattr(poisoned, field)[after].tobytes()
    row = np.flatnonzero(clean.decision_date == cutoff.to_datetime64()).item()
    np.testing.assert_array_equal(allowed_rows(clean, row, 1), allowed_rows(poisoned, row, 1))
    assert clean.mkt[row] != poisoned.mkt[row]
