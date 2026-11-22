"""Risk-control arithmetic, causal OLS equivalence, quote timing; never evaluate gate outcomes."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aatc.config import load_protocol
from aatc.study2.inputs import draft
from aatc.study2.risk import HarSpec, fit_har, forecast_har
from aatc.study2.risk_control import batches, daily_logs, generator, prefix_har

pytestmark = pytest.mark.unit


def test_state_does_not_change_conditional_mean_and_daily_correction_is_exact():
    sigma = np.array([0.004, 0.08])
    logs = daily_logs(sigma, np.zeros((2, 5, 3)), 0.001, 5)
    np.testing.assert_allclose(
        logs[:, 0, 0],
        [np.log1p(0.001) / 5 - 0.004**2 / 10, np.log1p(0.001) / 5 - 0.08**2 / 10],
        atol=1e-12,
    )
    # Integrate Gaussian innovations analytically: drift plus half total variance.
    np.testing.assert_allclose(np.expm1(logs.sum(1) + sigma[:, None] ** 2 / 2), 0.001, atol=1e-12)


def test_prefix_ols_matches_registered_har_and_ignores_future_labels():
    logs = np.random.default_rng(123).normal(0, 0.01, (120, 3))
    dates = pd.bdate_range("1900-01-01", periods=120)
    spec = HarSpec((1, 5, 22), 5, 4)
    values = prefix_har(logs, 80, spec.windows, spec.horizon, spec.min_rows)
    for t in (29, 51, 80, 100):
        for asset in range(3):
            series = pd.Series(logs[:, asset], index=dates)
            fit = fit_har(series, dates[min(t, 80)], spec)
            expected = forecast_har(fit, series, dates[t], spec)
            assert values[t, asset] == pytest.approx(expected, abs=1e-12)
    poisoned = logs.copy()
    poisoned[81:] = np.nan
    other = prefix_har(poisoned, 80, spec.windows, spec.horizon, spec.min_rows)
    assert values[:81].tobytes() == other[:81].tobytes()


def test_known_quote_precedes_next_innovations_and_variants_share_outcomes():
    config = load_protocol()
    spec = {
        **draft(Path.cwd()),
        "annualization": config.evaluation.annualization,
        "lookback": config.features.lookback_days,
    }
    c = spec["risk_control"]
    _, quotes, states = generator(1000, spec)
    for w in (c["warmup_weeks"], c["warmup_weeks"] + c["training_periods"]):
        expected = 100 * np.sqrt(52) * c["risky_weekly_log_volatility"][states[w]]
        assert quotes[w * 5 - 1] == expected
    inputs = batches(1000, spec, family="HAR-RV")
    assert inputs["A1a"][0].shape == (256, 60, 35)
    assert inputs["A1b"][0].shape == (256, 60, 39)
    assert inputs["A1a"][2].numpy().tobytes() == inputs["A1b"][2].numpy().tobytes()
    assert inputs["A1b"][1][0, 3].tolist() == [0, 0, 0, 1]
