"""Hand-computed synthetic checks for post-hoc 2A volatility-managed SPY (no real results read)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.unit

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/study2_posthoc/vol_managed.py"


def load():
    spec = importlib.util.spec_from_file_location("study2_vol_managed", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def variance_for(sigma: float) -> float:
    """Five-session variance F whose annualized volatility sqrt(F*252/5) equals sigma."""
    return sigma**2 * 5 / 252


def test_weight_rule_and_cap():
    vm = load()
    # sigma 0.20 -> 0.10/0.20 = 0.5; sigma 0.25 -> 0.4; sigma 0.05 -> 2 capped at exactly 1.
    forecast = np.array([variance_for(0.20), variance_for(0.25), variance_for(0.05)])
    weights, sigma = vm.managed_weights(forecast)
    assert sigma == pytest.approx([0.20, 0.25, 0.05], abs=1e-15)
    expected = np.array([[0.5, 0, 0, 0.5], [0.4, 0, 0, 0.6], [1.0, 0, 0, 0.0]])
    np.testing.assert_allclose(weights, expected, rtol=0, atol=1e-12)
    assert weights[2, 0] == 1.0 and weights[2, 3] == 0.0  # exact cap, no SHY
    assert weights.dtype == np.float64
    np.testing.assert_allclose(weights.sum(1), 1.0, rtol=0, atol=1e-12)


@pytest.mark.parametrize("bad", [0.0, -1e-4, np.nan, np.inf])
def test_nonpositive_or_nonfinite_forecast_is_refused(bad):
    vm = load()
    with pytest.raises(ValueError, match="sigma_hat undefined"):
        vm.managed_weights(np.array([variance_for(0.2), bad]))


def test_spy_weight_stats():
    vm = load()
    w = np.zeros((4, 4))
    w[:, 0] = [1.0, 0.5, 1.0, 0.4]
    w[:, 3] = 1 - w[:, 0]
    stats = vm.spy_weight_stats(w)
    assert stats["mean_spy_weight"] == pytest.approx(0.725, abs=1e-15)
    assert stats["cap_share"] == 0.5


def unit(dates: list[str], values: list[float]) -> dict[str, np.ndarray]:
    ns = np.array(dates, dtype="datetime64[ns]").astype(np.int64)
    return {"SPY::dates": ns, "SPY::EWMA": np.array(values, dtype=np.float64)}


def test_forecast_lookup_uses_decision_year_unit_exactly():
    vm = load()
    units = {
        2013: unit(["2013-12-26", "2013-12-27", "2013-12-30"], [1.0, 2.0, 3.0]),
        2014: unit(["2014-01-02", "2014-01-03"], [4.0, 5.0]),
    }
    decisions = np.array(["2013-12-27", "2014-01-03"], dtype="datetime64[ns]")
    np.testing.assert_array_equal(vm.forecasts_at(decisions, units, "EWMA"), [2.0, 5.0])


def test_missing_forecast_date_stops_without_fill():
    vm = load()
    units = {2013: unit(["2013-12-26", "2013-12-30"], [1.0, 3.0])}
    decisions = np.array(["2013-12-27", "2014-01-03"], dtype="datetime64[ns]")
    with pytest.raises(LookupError, match=r"2013-12-27.*2014-01-03"):
        vm.forecasts_at(decisions, units, "EWMA")


def test_simulator_two_weeks_hand_computed():
    vm = load()
    weights = np.array([[0.5, 0, 0, 0.5], [0.5, 0, 0, 0.5]])
    returns = np.array([[0.1, 0, 0, 0], [0.0, 0, 0, 0]])
    kappa = 0.0005
    path = vm.run_weights(weights, returns, kappa)
    # Week 1: gross 0.05, no initial trade. Week 2: drifted [0.55, 0.5]/1.05, rebalance
    # turnover 2 * (0.55/1.05 - 0.5) = 0.05/1.05; net = -kappa * turnover.
    turnover = 0.05 / 1.05
    np.testing.assert_allclose(path["turnover"], [0.0, turnover], rtol=0, atol=1e-12)
    np.testing.assert_allclose(path["net"], [0.05, -kappa * turnover], rtol=0, atol=1e-12)
    np.testing.assert_allclose(path["costs"], [0.0, kappa * turnover], rtol=0, atol=1e-12)
