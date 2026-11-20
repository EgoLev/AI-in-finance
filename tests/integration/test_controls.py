"""Pre-fixed synthetic controls: no architecture, optimizer or generator tuning after results."""

import json
import math

import numpy as np
import pytest
import torch

from aatc.config import load_protocol
from aatc.models.residual import MODEL_NAMES
from aatc.models.static import fit_static
from aatc.portfolio.simulator import combine, simulate
from aatc.training.loss import allocation_loss
from aatc.training.trainer import predict, train_model

pytestmark = [pytest.mark.integration, pytest.mark.slow]


def control_data(seed, *, signal="last", periods=256):
    """Feature observed today plants next-week alpha; noise outcomes are generated independently."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 0.1, (periods, 60, 35))
    observable = rng.choice([-1.0, 1.0], periods)
    if signal == "sequence":
        x[:, -1] = 0.0
        x[:, -11, 0] = observable
    else:
        x[:, -1, 0] = observable
    returns = rng.normal(0.0, 0.01, (periods, 4))
    if signal != "noise":
        returns[:, 0] += 0.025 * observable
        returns[:, 1] -= 0.025 * observable
    returns += 0.001
    Q = np.broadcast_to(np.eye(4)[:3], (periods, 3, 4)).copy()
    return torch.tensor(x), torch.tensor(Q), torch.tensor(returns)


def sharpe(returns):
    return float(returns.mean() / returns.std(correction=1)) * math.sqrt(
        load_protocol().evaluation.annualization
    )


def control_fit(name, signal, seed=19):
    config = load_protocol()
    x, Q, R = control_data(seed, signal=signal)
    split = 160
    b = fit_static(Q[:split], R[:split], config, 0.5)
    model = train_model(
        name,
        b,
        x[:split],
        Q[:split],
        R[:split],
        config,
        lambda_=0.5,
        epochs=max(config.training.epoch_grid),
        seed=0,
    )
    alloc = predict(model, x[split:])
    kappa = config.costs.kappa_bps_primary / 10000
    learned = simulate(combine(alloc, Q[split:]), R[split:], kappa)
    static = simulate(combine(b.softmax(-1).expand(len(alloc), -1), Q[split:]), R[split:], kappa)
    return sharpe(learned.net_returns) - sharpe(static.net_returns)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_overfit_check(name, tmp_path):
    config = load_protocol()
    x, Q, R = control_data(7, periods=30)
    b = fit_static(Q, R, config, 0.5)
    before = float(allocation_loss(b.softmax(-1).expand(30, -1), Q, R, config, 0.5))
    model = train_model(
        name, b, x, Q, R, config, lambda_=0.5, epochs=max(config.training.epoch_grid), seed=0
    )
    after = float(allocation_loss(predict(model, x), Q, R, config, 0.5))
    (tmp_path / "control.json").write_text(
        json.dumps({"name": name, "static_loss": before, "learned_loss": after}), encoding="utf-8"
    )
    assert after < before - 0.001


@pytest.mark.parametrize("name", ["linear", "mlp"])
def test_positive_last_day(name, tmp_path):
    delta = control_fit(name, "last")
    (tmp_path / "control.json").write_text(
        json.dumps({"model": name, "delta_sharpe": delta}), encoding="utf-8"
    )
    assert delta > 0.5


def test_positive_sequence(tmp_path):
    transformer = control_fit("transformer", "sequence")
    mlp = control_fit("mlp", "sequence")
    (tmp_path / "control.json").write_text(
        json.dumps({"transformer_delta_sharpe": transformer, "mlp_delta_sharpe": mlp}),
        encoding="utf-8",
    )
    assert transformer > mlp


def test_negative_noise(tmp_path):
    deltas = [control_fit("linear", "noise", seed=seed) for seed in range(20)]
    mean = float(np.mean(deltas))
    se = float(np.std(deltas, ddof=1) / math.sqrt(len(deltas)))
    (tmp_path / "control.json").write_text(
        json.dumps({"deltas": deltas, "mean": mean, "se": se}), encoding="utf-8"
    )
    assert abs(mean) <= 2 * se
