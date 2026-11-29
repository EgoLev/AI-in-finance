import numpy as np
import pytest
import torch
from reference.loop_simulator import loop_simulate

from aatc.study5.simulator import get_simulator

pytestmark = pytest.mark.unit


def simulate(p, r, cost=0.01):
    return get_simulator(p.shape[1])(
        torch.tensor(p, dtype=torch.float64), torch.tensor(r, dtype=torch.float64), cost
    )


def compare(p, r, cost=0.01):
    actual = simulate(p, r, cost)
    expected = loop_simulate(p, r, cost)
    for field in expected:
        np.testing.assert_allclose(
            getattr(actual, field).numpy(), expected[field], atol=1e-12, rtol=0
        )
    return actual


def test_random_inactive_and_reference():
    rng = np.random.default_rng(4)
    p = rng.random((15, 49))
    p[rng.random(p.shape) < 0.3] = 0
    p /= p.sum(axis=1, keepdims=True)
    r = rng.normal(0, 0.02, p.shape)
    r[p == 0] = 0
    compare(p, r)
    assert get_simulator(49) is get_simulator(49)


def test_hand_computed_and_continuity():
    p = np.array([[0.5, 0.5, 0], [0, 1, 0], [0, 1, 0]])
    r = np.array([[0.2, 0, 0], [0, 0.1, 0], [0, 0, 0]])
    result = compare(p, r, 0.01)
    np.testing.assert_allclose(result.turnover.numpy(), [0, 12 / 11, 0], atol=1e-12)
    np.testing.assert_allclose(result.gross_returns.numpy(), [0.1, 0.1, 0], atol=1e-12)
    np.testing.assert_allclose(
        result.net_returns.numpy(), [0.1, (1 - 0.12 / 11) * 1.1 - 1, 0], atol=1e-12
    )
    # Starting a fresh segment resets its pre-trade holdings and misses the boundary trade.
    assert simulate(p[1:], r[1:]).turnover[0] == 0
    assert result.turnover[1] > 0
    assert result.pre_trade_weights[1, 0] == pytest.approx(6 / 11)


def test_gradients():
    logits = torch.tensor(
        [[0.1, 0.2, 0.3], [0.4, 0.1, -0.2]], dtype=torch.float64, requires_grad=True
    )
    r = torch.tensor([[0.1, 0, 0], [0, 0.2, 0]], dtype=torch.float64)
    get_simulator(3)(logits.softmax(-1), r, 0.01).net_returns.sum().backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    assert torch.count_nonzero(logits.grad) > 0


@pytest.mark.parametrize(
    "p,r",
    [
        ([[-0.1, 1.1, 0]], [[0, 0, 0]]),
        ([[0.2, 0.2, 0.2]], [[0, 0, 0]]),
        ([[1, 0, 0]], [[float("nan"), 0, 0]]),
    ],
)
def test_invalid(p, r):
    with pytest.raises(ValueError):
        simulate(np.array(p), np.array(r))
