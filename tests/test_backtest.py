"""Self-financing arithmetic from notebook cells 6, 9, 27 and 31."""

import numpy as np
import pytest
import torch

from aif.backtest import net_returns_torch, run_backtest
from aif.metrics import cost_share_of_gross_edge, max_drawdown, summary
from aif.models import LinearScore, MLP, masked_softmax, scores_to_weights


def test_worked_example():
    # Week 1: half in each, growth (2,1), portfolio 3/2, drift (2/3,1/3), free entry.
    # Week 2: target (1/3,2/3), trade 2/3, fee 1/100 of trade. Growth (1,2)
    # gives portfolio 5/3 and drift (1/5,4/5). Week 3: equal weight, trade 3/5,
    # growth (1,1), portfolio 1. Apply each cost before earning that week's return.
    targets = np.array([[0.5, 0.5], [1/3, 2/3], [0.5, 0.5]])
    growth = np.array([[2, 1], [1, 2], [1, 1]])
    fee = 0.01
    res = run_backtest(targets, growth, fee=fee)
    np.testing.assert_allclose(res.gross, [1/2, 2/3, 0])
    np.testing.assert_allclose(res.turnover, [0, 2/3, 3/5])
    np.testing.assert_allclose(res.cost, [0, fee * 2/3, fee * 3/5])
    np.testing.assert_allclose(res.net, [1/2, (1 - fee * 2/3) * 5/3 - 1, -fee * 3/5])
    np.testing.assert_array_equal(res.weights, targets)


@pytest.fixture
def portfolio():
    rng = np.random.default_rng(19)
    weights = rng.random((13, 5))
    return weights / weights.sum(axis=1, keepdims=True), rng.uniform(0.85, 1.15, weights.shape)


def test_notebook_reference_and_cost(portfolio):
    weights, growth = portfolio
    fee = 0.0005
    # Independent cell 6 reference: hold each target and shift drift by one week.
    holdings = weights * growth
    pg = holdings.sum(axis=1)
    drift = holdings / pg[:, None]
    prior = np.vstack([weights[0], drift[:-1]])
    turnover = np.abs(weights - prior).sum(axis=1)
    res = run_backtest(weights, growth, fee=fee, k=1)
    for actual, expected in [(res.gross, pg-1), (res.turnover, turnover),
                             (res.cost, fee*turnover), (res.net, (1-fee*turnover)*pg-1)]:
        np.testing.assert_array_equal(actual, expected)
    free = run_backtest(weights, growth, fee=0)
    np.testing.assert_array_equal(free.net, free.gross)
    np.testing.assert_allclose(free.net - res.net, fee * res.turnover * pg, atol=1e-15)
    np.testing.assert_array_equal(run_backtest(weights, growth, fee=fee, alpha=1).net, res.net)
    buy_hold = run_backtest(weights, growth, fee=fee, alpha=0)
    assert not buy_hold.turnover.any() and not buy_hold.cost.any()
    half = run_backtest(weights, growth, fee=fee, alpha=0.5)
    np.testing.assert_allclose(half.weights[1], (drift[0] + weights[1])/2)


@pytest.mark.parametrize("k", [1, 2, 4])
def test_frequency_and_gradients(portfolio, k):
    w, g = portfolio
    fee = 0.003
    ref = run_backtest(w, g, fee=fee, k=k)
    off = np.arange(len(g)) % k != 0
    assert not ref.turnover[off].any() and not ref.cost[off].any()
    scores = torch.tensor(np.log(w), requires_grad=True)
    net = net_returns_torch(torch.softmax(scores, dim=1), torch.tensor(g), fee=fee, k=k)
    np.testing.assert_allclose(net.detach().numpy(), ref.net, atol=1e-12, rtol=0)
    net.mean().backward()
    assert torch.isfinite(scores.grad).all() and scores.grad[::k].abs().sum() > 0
    assert not scores.grad[off].any()


def test_equal_weight_and_mask(portfolio):
    w, g = portfolio
    mask = np.ones_like(w, dtype=bool)
    mask[:, 0] = False
    g[:, 0] = 1
    equal = mask / mask.sum(axis=1, keepdims=True)
    ref = run_backtest(equal, g, mask=mask, fee=0.001)
    X = torch.tensor(w[:, :, None])
    for model in (LinearScore(1), MLP(1, 4, 1, "relu", 0, 42)):
        weights = scores_to_weights(model, X, torch.tensor(mask)).detach().numpy()
        np.testing.assert_array_equal(weights, equal)
        np.testing.assert_array_equal(run_backtest(weights, g, fee=0.001, mask=mask).net, ref.net)
    with pytest.raises(AssertionError):
        run_backtest(w, g, mask=mask, fee=0)
    score = torch.tensor([[1e4, 2e4, 1e4]], dtype=torch.float64)
    np.testing.assert_array_equal(masked_softmax(score, torch.tensor([[True, False, True]])), [[0.5, 0, 0.5]])


def test_metrics(portfolio):
    targets, growth = portfolio
    result = run_backtest(targets, growth, k=4, fee=0.0005)
    report = summary(result, result, gamma=3)
    net = result.net
    assert report["annual_return"] == pytest.approx(52 * net.mean())
    assert report["annual_vol"] == pytest.approx(np.sqrt(52) * net.std(ddof=1))
    assert report["sharpe"] == pytest.approx(report["annual_return"] / report["annual_vol"])
    assert report["net_ce"] == pytest.approx(net.mean() - 1.5 * net.var(ddof=1))
    assert report["annual_ce"] == pytest.approx(52 * report["net_ce"])
    assert report["effective_n"] == pytest.approx(np.mean(1 / (result.weights**2).sum(axis=1)))
    assert report["avg_max_weight"] == pytest.approx(targets.max(axis=1).mean())
    assert report["mean_turnover"] == pytest.approx(result.turnover.mean())
    assert np.isnan(report["cost_share_of_gross_edge"])
    assert cost_share_of_gross_edge([0.04], [0.01], [0.02]) == pytest.approx(0.5)
    assert np.isnan(cost_share_of_gross_edge([0.01], [0.01], [0.02]))
    assert max_drawdown([-0.2, 0.5, -0.1, -0.2]) == pytest.approx(0.28)


def test_forced_liquidation_of_an_industry_that_loses_its_data():
    # k=2: week 1 is a no-trade week, but asset 2 has no data there, so it is sold into the others.
    targets = np.array([[.5, .25, .25], [.5, .5, 0], [.5, .25, .25]])  # week 1 target is ignored (k=2)
    growth = np.array([[1.1, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]])
    mask = np.array([[True, True, True], [True, True, False], [True, True, True]])
    result = run_backtest(targets, growth, fee=0.001, k=2, mask=mask)
    drifted = np.array([.55, .25, .25]) / 1.05
    # week 1: pre-trade weights drifted from week 0; asset 2 removed and the rest rescaled to one
    forced = np.array([drifted[0], drifted[1], 0]) / (drifted[0] + drifted[1])
    np.testing.assert_allclose(result.weights[1], forced)
    assert result.weights[1, 2] == 0 and result.weights.sum(axis=1) == pytest.approx([1, 1, 1])
    assert result.turnover[1] == pytest.approx(np.abs(forced - drifted).sum())
    assert result.cost[1] == pytest.approx(0.001 * result.turnover[1])
    # without the data gap nothing is traded in week 1
    full = np.array([[.5, .25, .25]] * 3)
    assert run_backtest(full, growth, fee=0.001, k=2).turnover[1] == 0
