import math

import pytest
import torch
from torch.nn import functional as F

from aatc.study5.losses import (
    bce_logits_loss,
    ceq,
    mean_variance_loss,
    negative_sharpe_loss,
    qlike_loss,
    turnover_penalised_loss,
)
from aatc.study5.simulator import get_simulator

pytestmark = pytest.mark.unit


def test_return_losses_hand_values_and_gradients():
    net = torch.tensor([0.0, 0.1, 0.2], dtype=torch.float64, requires_grad=True)
    assert mean_variance_loss(net, 2).item() == pytest.approx(-0.08, abs=1e-12)
    assert ceq(net, 2, 10).item() == pytest.approx(0.8, abs=1e-12)
    rf = torch.full_like(net, 0.01)
    loss = negative_sharpe_loss(net, rf, 0.01, 4)
    assert loss.item() == pytest.approx(-2 * 0.09 / math.sqrt(0.02), abs=1e-12)
    (loss + mean_variance_loss(net, 2)).backward()
    assert net.grad is not None and torch.isfinite(net.grad).all()


def test_turnover_penalty():
    p = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float64)
    result = get_simulator(2)(p, torch.zeros_like(p), 0.0)
    assert turnover_penalised_loss(result, 1, 0.2).item() == pytest.approx(0.2)


def test_qlike_floor_mask_and_gradient():
    rv = torch.tensor([0.0, 2.0, 4.0], dtype=torch.float64)
    h = torch.tensor([0.0, 1.0, 4.0], dtype=torch.float64, requires_grad=True)
    mask = torch.tensor([True, True, False])
    loss = qlike_loss(rv, h, 0.1, mask)
    assert loss.item() == pytest.approx((1 - math.log(2)) / 2, abs=1e-12)
    assert qlike_loss(rv, rv, 0.1).item() == pytest.approx(0, abs=1e-12)
    loss.backward()
    assert h.grad is not None and torch.isfinite(h.grad).all()


def test_bce_mask_and_gradient():
    logits = torch.tensor([-100.0, 0.0, 2.0], dtype=torch.float64, requires_grad=True)
    labels = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64)
    mask = torch.tensor([True, False, True])
    loss = bce_logits_loss(logits, labels, mask)
    assert loss.item() == pytest.approx(
        F.binary_cross_entropy_with_logits(logits[mask], labels[mask]).item(), abs=1e-12
    )
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    assert logits.grad[1] == 0
