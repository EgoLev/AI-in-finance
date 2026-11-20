"""Hand values for the shared objective and tests of static/passive policies."""

import math

import numpy as np
import pytest
import torch

from aatc.config import load_protocol
from aatc.models.static import equal_weight, fit_static, passive_weights, risk_matched_spy_weight
from aatc.portfolio.simulator import combine, simulate
from aatc.training.loss import allocation_loss, mean_variance

pytestmark = pytest.mark.unit


def test_hand_computed_mean_variance():
    p = passive_weights(3, "spy")
    R = torch.tensor(
        [[0.01, 0.0, 0.0, 0.0], [0.02, 0.0, 0.0, 0.0], [0.03, 0.0, 0.0, 0.0]], dtype=torch.float64
    )
    result = simulate(p, R, 0.0)
    # Mean=.02; sample variance=((-.01)^2+0+.01^2)/2 = .0001.
    assert float(mean_variance(result, 4.0, 0.0)) == pytest.approx(-0.02 + 4 * 0.0001, abs=1e-12)
    with pytest.raises(ValueError, match="two"):
        mean_variance(simulate(p[:1], R[:1], 0.0), 4.0, 0.0)


def test_static_improves_training_objective():
    config = load_protocol()
    config = config.model_copy(
        update={
            "training": config.training.model_copy(
                update={
                    "static_optimal": config.training.static_optimal.model_copy(
                        update={"steps": 30}
                    )
                }
            )
        }
    )
    Q = torch.eye(4, dtype=torch.float64)[:3].expand(20, -1, -1).clone()
    R = torch.tensor([[0.03, 0.0, -0.02, 0.0]] * 20, dtype=torch.float64)
    before = allocation_loss(equal_weight(20), Q, R, config, 4.0)
    first = fit_static(Q, R, config, 4.0)
    second = fit_static(Q, R, config, 4.0)
    torch.testing.assert_close(first, second, atol=0, rtol=0)
    assert allocation_loss(first.softmax(-1).expand(20, -1), Q, R, config, 4.0) < before
    assert first.softmax(-1)[0] > 0.5
    assert not first.requires_grad
    assert combine(equal_weight(20), Q).shape == (20, 4)


def test_passive_and_risk_matching():
    config = load_protocol()
    torch.testing.assert_close(
        passive_weights(1, "60_40"), torch.tensor([[0.6, 0.4, 0.0, 0.0]], dtype=torch.float64)
    )
    rng = np.random.default_rng(0)
    R = torch.tensor(rng.normal(0.0, [0.03, 0.01, 0.02, 0.001], (30, 4)))
    kappa = config.costs.kappa_bps_primary / 10000
    target = float(
        simulate(passive_weights(30, "risk_matched", 0.4), R, kappa).net_returns.std(correction=1)
    ) * math.sqrt(config.evaluation.annualization)
    assert risk_matched_spy_weight(R, target, config) == pytest.approx(0.4, abs=1e-12)
    with pytest.raises(ValueError, match="endpoints"):
        risk_matched_spy_weight(R, 100.0, config)
    with pytest.raises(ValueError, match="policy"):
        passive_weights(1, "bad")
