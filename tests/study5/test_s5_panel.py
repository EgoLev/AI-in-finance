"""Hand-checked decision weeks, outcomes, ranks, lagged observations and file integrity."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aatc.study5.config import StudyConfig, load_config
from aatc.study5.panel import build_panel_from_frames, load_inputs

pytestmark = pytest.mark.unit


def small_config() -> StudyConfig:
    data = load_config().model_dump()
    data["panel"].update(valid_lookback_days=5, min_active_assets=2)
    data["features"].update(
        return_windows=[1, 2, 3, 4],
        momentum_long={"window": 5, "skip": 2},
        volatility_windows=[2, 3],
        max_lookback_days=5,
        har_windows=[1, 2, 3],
        market={"return_window": 2, "volatility_window": 2},
    )
    return StudyConfig.model_validate(data)


def frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    dates = pd.bdate_range("2024-05-06", "2024-07-05").union(pd.to_datetime(["2024-05-11"]))
    dates = dates.difference(pd.to_datetime(["2024-05-17", "2024-05-27"]))
    industry = pd.DataFrame(0.0, index=dates, columns=["A", "B", "C", "D"])
    industry.iloc[:6, :2] = np.array([0, 0.1, 0.1, 0.1, 0, 0])[:, None] * np.ones((1, 2))
    industry.iloc[:6, 2] = [0, 0, 0, 0, 0.2, 0.2]
    industry.iloc[5, 3] = np.nan
    industry.iloc[6:11, 0] = [0.9, 0.1, np.nan, -0.1, 0.2]
    market = pd.DataFrame({"Mkt-RF": np.arange(len(dates)) * 0.001, "RF": 0.001}, index=dates)
    months = pd.date_range("2024-01-31", periods=7, freq="ME")
    macro = pd.DataFrame(
        {"tms": np.arange(7.0), "dfy": np.arange(10.0, 17.0), "dp": np.arange(20.0, 27.0)},
        index=months,
    )
    return industry, market, macro


def test_saturday_decision_and_holiday_week_accounting() -> None:
    industry, market, macro = frames()
    p = build_panel_from_frames(industry, market, macro, small_config())
    assert p.industries == ("A", "B", "C", "D")
    assert p.decision_date[0] == np.datetime64("2024-05-11")
    np.testing.assert_array_equal(
        p.calendar[[p.exec_day[0], p.exit_day[0]]],
        np.array(["2024-05-13", "2024-05-20"], dtype="datetime64[D]"),
    )
    assert (p.decision_day[0], p.exec_day[0], p.exit_day[0], p.n_days[0]) == (5, 6, 10, 4)
    assert p.ret[0, 0] == pytest.approx(1.1 * 0.9 * 1.2 - 1, abs=1e-12)
    assert p.rv[0, 0] == pytest.approx((0.1**2 + 0.1**2 + 0.2**2) * 5 / 4, abs=1e-12)
    np.testing.assert_array_equal(p.missing_count[0], [1, 0, 0, 0])
    assert p.rf[0] == pytest.approx(1.001**4 - 1, abs=1e-12)
    assert p.mkt[0] == pytest.approx(1.008 * 1.009 * 1.010 * 1.011 - 1, abs=1e-12)
    np.testing.assert_allclose(
        p.x_market_raw[0], [1.005 * 1.006 - 1, 0.001 / np.sqrt(2)], atol=1e-12, rtol=0
    )
    np.testing.assert_array_equal(p.daily_returns, industry.to_numpy())


def test_cross_sectional_ranks_and_momentum_skip() -> None:
    p = build_panel_from_frames(*frames(), small_config())
    assert p.x_asset.shape[1:] == (4, 7)
    # A and B tie. C wins every trailing return and the 3-day volatility;
    # A/B win momentum before the skip. All three tie on 2-day volatility.
    np.testing.assert_array_equal(
        p.x_asset[0],
        [
            [-0.25, -0.25, -0.25, -0.25, 0.25, 0, -0.25],
            [-0.25, -0.25, -0.25, -0.25, 0.25, 0, -0.25],
            [0.5, 0.5, 0.5, 0.5, -0.5, 0, 0.5],
            np.zeros(7),
        ],
    )


def test_active_entry_exit_and_minimum_do_not_extend_holding_window() -> None:
    industry, market, macro = frames()
    industry.iloc[9, [1, 2]] = np.nan
    p = build_panel_from_frames(industry, market, macro, small_config())
    # On the 16th A/B/C have just had gaps; D's five-day window still contains its NaN.
    assert 9 not in p.decision_day
    assert p.exit_day[0] == 10
    np.testing.assert_array_equal(p.active[0], [True, True, True, False])
    assert p.ret[0, 3] == 0
    row = np.flatnonzero(p.decision_date == np.datetime64("2024-05-24")).item()
    assert p.active[row].all()
    base = build_panel_from_frames(*frames(), small_config())
    row = np.flatnonzero(base.decision_day == 9).item()
    np.testing.assert_array_equal(base.active[row], [False, True, True, False])
    assert base.ret[row, 0] == 0


def test_macro_lags_exact_month_without_forward_fill() -> None:
    industry, market, macro = frames()
    p = build_panel_from_frames(industry, market, macro, small_config())
    np.testing.assert_array_equal(p.x_macro_raw[0], [3, 13, 20])
    # Missing lagged dp for May (Jan value NaN) drops May; June uses exact May/Feb values.
    missing_start = macro.copy()
    missing_start.iloc[0, missing_start.columns.get_loc("dp")] = np.nan
    p = build_panel_from_frames(industry, market, missing_start, small_config())
    assert p.decision_date[0] == np.datetime64("2024-06-07")
    np.testing.assert_array_equal(p.x_macro_raw[0], [4, 14, 21])
    # An interior NaN in May dfy must NOT forward-fill April's value (13) into June.
    missing_start.iloc[4, missing_start.columns.get_loc("dfy")] = np.nan
    p_gap = build_panel_from_frames(industry, market, missing_start, small_config())
    assert len(p_gap.decision_day) == 0
    # A missing month row (2024-05-31) must NOT forward-fill April into June.
    dropped_month = macro.drop(index=pd.Timestamp("2024-05-31"))
    p_dropped = build_panel_from_frames(industry, market, dropped_month, small_config())
    assert all(pd.DatetimeIndex(p_dropped.decision_date).month == 5)
    # Decisions past the last macro observation must NOT forward-fill stale values.
    truncated = macro.loc[: pd.Timestamp("2024-04-30")]
    p_trunc = build_panel_from_frames(industry, market, truncated, small_config())
    assert all(pd.DatetimeIndex(p_trunc.decision_date).month == 5)
    # Empty macro frame produces zero decisions rather than failing.
    p_empty = build_panel_from_frames(industry, market, macro.iloc[:0], small_config())
    assert len(p_empty.decision_day) == 0


@pytest.mark.parametrize("broken", ["industries", "market"])
def test_load_inputs_checks_french_bytes_before_decoding(tmp_path: Path, broken: str) -> None:
    from test_s5_panel_hash import _write_all

    cfg = small_config()
    _write_all(tmp_path)
    for loaded, expected in zip(load_inputs(cfg, tmp_path), frames(), strict=True):
        pd.testing.assert_frame_equal(loaded, expected, check_freq=False)
    (tmp_path / getattr(cfg.data, broken)).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="sha256 mismatch"):
        load_inputs(cfg, tmp_path)
