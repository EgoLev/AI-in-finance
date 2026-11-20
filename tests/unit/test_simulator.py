"""Frozen hand-computed accounting, gap attribution, smoothing and gradient checks."""

import numpy as np
import pytest
import torch
from reference.share_simulator import share_simulate

from aatc.portfolio.simulator import combine, simulate

pytestmark = pytest.mark.unit
DTYPE = torch.float64


def test_buy_and_hold_equivalence():
    p = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 3, dtype=DTYPE)
    R = torch.tensor(
        [[0.1, 0.0, 0.0, 0.0], [-0.2, 0.0, 0.0, 0.0], [0.3, 0.0, 0.0, 0.0]], dtype=DTYPE
    )
    result = simulate(p, R, 0.0)
    # 1 * 1.1 * 0.8 * 1.3 = 1.144, including the initial wealth at index 0.
    torch.testing.assert_close(
        result.wealth, torch.tensor([1.0, 1.1, 0.88, 1.144], dtype=DTYPE), atol=1e-12, rtol=0
    )


def test_turnover_cases_and_first_week():
    p = torch.tensor(
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=DTYPE
    )
    result = simulate(p, torch.zeros_like(p), 0.001)
    torch.testing.assert_close(
        result.turnover, torch.tensor([0.0, 2.0, 0.0], dtype=DTYPE), atol=1e-12, rtol=0
    )
    torch.testing.assert_close(
        result.costs, torch.tensor([0.0, 0.002, 0.0], dtype=DTYPE), atol=1e-12, rtol=0
    )
    assert result.net_returns[1].item() == pytest.approx(-0.002, abs=1e-12)


def test_drift_and_multiplicative_cost():
    p = torch.tensor([[0.5, 0.5, 0.0, 0.0]] * 2, dtype=DTYPE)
    R = torch.tensor([[0.2, 0.0, 0.0, 0.0], [0.1, 0.1, 0.0, 0.0]], dtype=DTYPE)
    result = simulate(p, R, 0.001)
    # After 20% in asset 0: pretrade=(0.6/1.1, 0.5/1.1); T=1/11.
    expected = torch.tensor([6 / 11, 5 / 11, 0.0, 0.0], dtype=DTYPE)
    torch.testing.assert_close(result.pre_trade_weights[1], expected, atol=1e-12, rtol=0)
    assert result.turnover[1].item() == pytest.approx(1 / 11, abs=1e-12)
    assert result.net_returns[1].item() == pytest.approx((1 - 0.001 / 11) * 1.1 - 1, abs=1e-12)


def test_gap_attribution():
    # The old SPY holdings earn a gap at the exit/next execution open. Switching to IEF
    # at that open earns only IEF's subsequent outcome, never the already-realized SPY gap.
    p = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=DTYPE)
    R = torch.tensor([[0.5, 0.0, 0.0, 0.0], [0.0, 0.02, 0.0, 0.0]], dtype=DTYPE)
    result = simulate(p, R, 0.0)
    torch.testing.assert_close(
        result.net_returns, torch.tensor([0.5, 0.02], dtype=DTYPE), atol=1e-12, rtol=0
    )
    assert result.wealth[-1].item() == pytest.approx(1.5 * 1.02, abs=1e-12)


def test_scale_invariance():
    p = np.array([[0.6, 0.4, 0.0, 0.0], [0.2, 0.8, 0.0, 0.0]])
    R = np.array([[0.1, -0.05, 0.0, 0.0], [-0.03, 0.02, 0.0, 0.0]])
    actual = simulate(torch.tensor(p), torch.tensor(R), 0.0005)
    for scale in [0.1, 1.0, 1000.0]:
        reference = share_simulate(p, R, 0.0005, initial_wealth=scale)
        np.testing.assert_allclose(actual.net_returns, reference["net_returns"], atol=1e-12, rtol=0)
        np.testing.assert_allclose(actual.wealth, reference["wealth"] / scale, atol=1e-12, rtol=0)


def test_smooth_vs_exact():
    p = torch.tensor([[0.6, 0.4, 0.0, 0.0], [0.2, 0.8, 0.0, 0.0]], dtype=DTYPE)
    R = torch.full_like(p, 0.01)
    exact, smooth = simulate(p, R, 0.0005), simulate(p, R, 0.0005, smooth_eps=1e-12)
    assert smooth.turnover[0].item() == 0.0
    torch.testing.assert_close(exact.turnover, smooth.turnover, atol=1e-6, rtol=0)
    coarse = simulate(p, R, 0.0005, smooth_eps=1e-4)
    assert abs(smooth.turnover[1] - exact.turnover[1]) < abs(coarse.turnover[1] - exact.turnover[1])


def test_gradients_flow():
    generator = torch.Generator().manual_seed(7)
    logits = torch.randn((8, 3), generator=generator, dtype=DTYPE, requires_grad=True)
    Q = torch.softmax(torch.randn((8, 3, 4), generator=generator, dtype=DTYPE), -1)
    R = torch.randn((8, 4), generator=generator, dtype=DTYPE) * 0.03
    result = simulate(combine(logits.softmax(-1), Q), R, 0.0005, smooth_eps=1e-12)
    result.net_returns.sum().backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    assert (logits.grad.abs().sum(-1) > 0).all()


def test_stitching_equivalence():
    p = torch.tensor(
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]], dtype=DTYPE
    )
    R = torch.full_like(p, 0.01)
    full = simulate(p, R, 0.001)
    stitched = simulate(torch.cat([p[:1], p[1:]]), torch.cat([R[:1], R[1:]]), 0.001)
    torch.testing.assert_close(full.wealth, stitched.wealth, atol=1e-12, rtol=0)
    # Simulating folds separately would incorrectly reset boundary turnover and omit this fee.
    reset = simulate(p[:1], R[:1], 0.001).wealth[-1] * simulate(p[1:], R[1:], 0.001).wealth[-1]
    assert reset > full.wealth[-1]


def test_invalid_simplex_rejected():
    p = torch.tensor([[1.1, -0.1, 0.0, 0.0]], dtype=DTYPE)
    with pytest.raises(ValueError):
        simulate(p, torch.zeros_like(p), 0.0)
