"""Reproducible checks for economic timing and cash accounting."""

import numpy as np
import pandas as pd
import pytest
import torch
from course_economic_models import (
    cash_overlay,
    exposure,
    labels,
    logistic_fit,
    prediction_allocations,
    variance_windows,
)

from aatc.portfolio.simulator import simulate

pytestmark = pytest.mark.unit


def test_volatility_excludes_the_last_incomplete_trade_and_forward_boundary():
    decisions = pd.date_range("2010-01-01", periods=46, freq="7D")
    exits = decisions + pd.Timedelta(days=10)
    schedule = pd.DataFrame({"decision": decisions, "exit": exits})
    returns = np.arange(len(decisions), dtype=np.float64)[:, None] / 1000
    weights = np.ones((1, 1))
    selected = decisions[[35]]
    cutoff = exits[38]
    past, future = variance_windows(weights, selected, schedule, returns, cutoff)
    # Holding 34 will exit on Monday, after decision 35's Friday close.
    poisoned = returns.copy()
    poisoned[34:] = 1000 * poisoned[34:] + 1
    changed, changed_label = variance_windows(weights, selected, schedule, poisoned, cutoff)
    np.testing.assert_array_equal(past, changed)
    assert future[0] != changed_label[0]
    _, unavailable = variance_windows(weights, selected, schedule, returns, exits[37])
    assert np.isnan(unavailable[0])


def test_cash_overlay_charges_etf_turnover_without_charging_the_cash_leg():
    risky = torch.tensor([[1.0, 0, 0, 0], [1.0, 0, 0, 0]], dtype=torch.float64)
    returns = 0.01 * risky
    rf = torch.tensor([0.001, 0.002], dtype=torch.float64)
    kappa = 0.0005
    net, alloc = cash_overlay(risky, returns, rf, np.array([1.0, 0.0]), kappa)
    assert float(net.turnover[-1]) == 1.0
    assert float(net.costs[-1]) == kappa
    assert float(net.net_returns[-1]) == pytest.approx((1 - kappa) * (1 + 0.002) - 1)
    assert float(alloc[-1, -1]) == 1.0
    fully_invested, _ = cash_overlay(risky, returns, rf, np.ones(2), kappa)
    torch.testing.assert_close(
        fully_invested.net_returns, simulate(risky, returns, kappa).net_returns, atol=0, rtol=0
    )
    np.testing.assert_allclose(exposure(np.array([0.0, 0.04 / 52]), 52), [1, 0.5])


def test_prediction_uses_the_next_holding_spread_and_preserves_long_only_weights():
    q = torch.eye(4, dtype=torch.float64)[:3].expand(2, -1, -1)
    r = torch.tensor([[0.05, 0.02, 0.04, 0], [-0.02, 0.03, 0.01, 0]], dtype=torch.float64)
    x = torch.empty(2, 0)
    torch.testing.assert_close(labels((x, q, r)), torch.tensor([0.02, -0.04], dtype=torch.float64))
    allocation = prediction_allocations(np.array([-1.0, 0.0, 1.0]))
    assert (allocation >= 0).all()
    torch.testing.assert_close(allocation.sum(-1), torch.ones(3, dtype=torch.float64))
    assert allocation[0, 0] == pytest.approx(1 / 12)
    assert allocation[-1, 0] == pytest.approx(7 / 12)


def test_completed_classifier_checkpoint_restores_the_same_probabilities(tmp_path):
    generator = torch.Generator().manual_seed(13)
    x = torch.randn(24, 3, generator=generator, dtype=torch.float64)
    y = (x[:, 0] > 0).double()
    checkpoint = tmp_path / "classifier.pt"
    args = (x[:16], y[:16], x[16:], y[16:])
    expected, epoch, history = logistic_fit(*args, hidden=True, seed=0, checkpoint=checkpoint)
    actual, resumed_epoch, resumed_history = logistic_fit(
        *args, hidden=True, seed=0, checkpoint=checkpoint
    )
    np.testing.assert_array_equal(expected, actual)
    assert (epoch, history) == (resumed_epoch, resumed_history)
