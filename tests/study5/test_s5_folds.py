"""Settlement cutoffs, strict trading-day embargoes and train-only fit statistics."""

from dataclasses import fields, replace

import numpy as np
import pandas as pd
import pytest
import torch
from test_s5_panel import frames, small_config

from aatc.study5.config import StudyConfig
from aatc.study5.folds import (
    active_mask,
    alloc_inputs,
    allowed_rows,
    direction_labels,
    fit_stats,
    forecaster_inputs,
    make_folds,
)
from aatc.study5.panel import Panel, build_panel_from_frames

pytestmark = pytest.mark.unit


def test_embargo_is_strict_in_trading_days_and_size_takes_last_rows() -> None:
    p = build_panel_from_frames(*frames(), small_config())
    limit = p.exit_day[2]
    embargo = int(p.decision_day[5] - limit)
    np.testing.assert_array_equal(allowed_rows(p, 5, embargo), [0, 1])
    np.testing.assert_array_equal(allowed_rows(p, 5, embargo - 1), [0, 1, 2])
    np.testing.assert_array_equal(allowed_rows(p, 5, embargo - 1, 2), [1, 2])
    assert allowed_rows(p, 5, embargo, 0).size == 0


@pytest.fixture(scope="module")
def years() -> tuple[Panel, StudyConfig]:
    cfg = small_config().model_dump()
    cfg["split"] = {
        "first_train_year": 2017,
        "embargo_trading_days": 10,
        "tuning": {
            "inner_train_last_year": 2017,
            "validation_first_year": 2019,
            "validation_last_year": 2021,
        },
        "pretest": {"first_year": 2022, "last_year": 2023, "annual_refits": True},
        "test": {"first_year": 2024, "last_year": 2025},
    }
    config = StudyConfig.model_validate(cfg)
    dates = pd.bdate_range("2016-01-01", "2026-02-01")
    daily = pd.DataFrame(0.0, index=dates, columns=["A", "B"])
    market = pd.DataFrame(0.0, index=dates, columns=["Mkt-RF", "RF"])
    macro = pd.DataFrame(
        0.0,
        index=pd.date_range("2015-01-31", "2026-01-31", freq="ME"),
        columns=["tms", "dfy", "dp"],
    )
    return build_panel_from_frames(daily, market, macro, config), config


@pytest.mark.parametrize("phase", ["tuning", "pretest", "test"])
def test_expanding_folds_and_phase_settlement(years: tuple[Panel, StudyConfig], phase: str) -> None:
    panel, config = years
    folds = make_folds(panel, config, phase)
    expected_years = {"tuning": [2019], "pretest": [2022, 2023], "test": [2024, 2025]}
    assert [fold.year for fold in folds] == expected_years[phase]
    for fold in folds:
        if phase == "tuning":
            permitted = (panel.year >= 2019) & (panel.year <= 2021)
        else:
            permitted = panel.year == fold.year
        exits = panel.calendar[panel.exit_day]
        if phase != "test":
            crosses_end = exits >= np.datetime64(
                "2022-01-01" if phase == "tuning" else "2024-01-01"
            )
            if phase == "tuning" or fold.year == 2023:
                assert (crosses_end & permitted).any()
            permitted &= ~crosses_end
        else:
            assert (exits[fold.eval_rows] >= np.datetime64(f"{fold.year + 1}-01-01")).any()
        np.testing.assert_array_equal(fold.eval_rows, np.flatnonzero(permitted))
        train = (panel.exit_day < panel.decision_day[fold.eval_rows[0]] - 10) & (panel.year >= 2017)
        if phase == "tuning":
            train &= panel.year <= 2017
        np.testing.assert_array_equal(fold.train_rows, np.flatnonzero(train))
        assert fold.train_rows.size > 0
    assert panel.year.max() == 2025


def test_statistics_and_input_layout_are_fixed_by_supplied_rows() -> None:
    panel = build_panel_from_frames(*frames(), small_config())
    # Fit on nonconsecutive rows. There are three active industries in the first and
    # four in the second. All inactive HAR values are missing.
    rows = np.array([0, 2])
    market = np.zeros_like(panel.x_market_raw)
    market[rows] = [[1, 0.1], [3, 0.1]]
    macro = np.zeros_like(panel.x_macro_raw)
    macro[rows] = [[-2, 10, 0.3], [2, 14, 0.3]]
    terms = np.full_like(panel.har_raw, np.nan)
    terms[0, :3] = np.array([0.0, 1.0, 2.0])[:, None]
    terms[2, :] = np.array([3.0, 4.0, 5.0, 6.0])[:, None]
    panel = replace(panel, x_market_raw=market, x_macro_raw=macro, har_raw=terms)
    stats = fit_stats(panel, rows)
    np.testing.assert_allclose(stats.market_mean, [2, 0.1])
    np.testing.assert_allclose(stats.market_sd, [1, 0])
    np.testing.assert_allclose(stats.macro_mean, [0, 12, 0.3])
    np.testing.assert_allclose(stats.macro_sd, [2, 2, 0])
    np.testing.assert_allclose(stats.har_mean, [3, 3, 3])
    np.testing.assert_allclose(stats.har_sd, [2, 2, 2])
    assert (stats.median_tms, stats.median_dfy) == (0, 12)
    outside = ~np.isin(np.arange(len(panel.year)), rows)
    for raw in (market, macro, terms):
        raw[outside] = 999.0
    repeated = fit_stats(panel, rows)
    for field in fields(stats):
        np.testing.assert_array_equal(getattr(stats, field.name), getattr(repeated, field.name))

    inputs = alloc_inputs(panel, rows, stats)
    forecast = forecaster_inputs(panel, rows, stats)
    mask = active_mask(panel, rows)
    assert inputs.shape == (2, 4, 12) and forecast.shape == (2, 4, 15)
    assert mask.shape == (2, 4) and mask.dtype == torch.bool
    np.testing.assert_array_equal(mask, panel.active[rows])
    for tensor in (inputs, forecast):
        assert tensor.dtype == torch.float64 and tensor.device.type == "cpu"
        assert torch.all(tensor[~mask] == 0)
        np.testing.assert_array_equal(tensor[:, :, :7], panel.x_asset[rows])
    np.testing.assert_array_equal(inputs[0, :3, 7:], [[-1, 0, -1, -1, 0]] * 3)
    np.testing.assert_array_equal(forecast[:, :, 10:], inputs[:, :, 7:])
    np.testing.assert_array_equal(forecast[0, 0, 7:10], [-1.5] * 3)
    # Held-out values of constant training columns still standardise to zero.
    unseen = alloc_inputs(panel, np.array([1]), stats)
    assert torch.all(unseen[:, :, [8, 11]] == 0)


def test_regimes_and_strict_direction_labels() -> None:
    panel = build_panel_from_frames(*frames(), small_config())
    macro = panel.x_macro_raw.copy()
    macro[:4] = [[0, 0, 9], [1, 0, 9], [0, 1, 9], [1, 1, 9]]
    macro[4:7] = [[-1, -1, 3], [0, 0, 4], [1, 1, 5]]
    returns = panel.ret.copy()
    returns[0] = [1, 2, 2, 10]  # inactive D cannot change the median; ties are negative
    returns[2] = [3, 1, 4, 2]
    panel = replace(panel, x_macro_raw=macro, ret=returns)
    stats = fit_stats(panel, np.arange(4, 7))
    inputs = alloc_inputs(panel, np.arange(4), stats, regime=True)
    assert inputs.shape == (4, 4, 13)
    for row in range(4):
        np.testing.assert_array_equal(
            inputs[row, panel.active[row], 9:],
            np.tile(np.eye(4)[row], (panel.active[row].sum(), 1)),
        )
    assert torch.all(inputs[~active_mask(panel, np.arange(4))] == 0)
    labels = direction_labels(panel, np.array([0, 2]))
    assert labels.dtype == torch.float64
    np.testing.assert_array_equal(labels, [[0, 0, 0, 0], [1, 0, 1, 0]])
