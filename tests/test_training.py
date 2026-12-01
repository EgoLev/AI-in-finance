"""Full-batch optimization, checkpoint restoration and equal entry (cells 28, 31, 32)."""

import numpy as np
import pytest
import torch

from aif.backtest import net_returns_torch
from aif.data import Standardizer
from aif.models import LinearScore, MLP, dead_unit_report, scores_to_weights
from aif.train import fit


def _batch(X, growth):
    return torch.tensor(X, dtype=torch.float64), torch.tensor(growth, dtype=torch.float64), torch.ones(
        growth.shape, dtype=torch.bool)


def _ce(model, batch, fee):
    X, growth, mask = batch
    net = net_returns_torch(scores_to_weights(model, X, mask), growth, fee=fee)
    return (net.mean() - 1.5 * net.var(unbiased=True)).item()


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_memorize_100_weeks(seed):
    # Lecture pipeline check: the industry with the payoff is independent of its features.
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(100, 4, 4))
    winner = rng.integers(X.shape[1], size=len(X))
    growth = np.full(X.shape[:2], 0.99)
    growth[np.arange(len(X)), winner] = 1.03
    scaler = Standardizer().fit(X, np.ones(growth.shape, dtype=bool))
    batch = _batch(scaler.transform(X), growth)
    model = MLP(4, 64, 2, "relu", 0, seed)
    fee = 0.0005
    benchmark = _ce(LinearScore(4), batch, fee)
    result = fit(model, batch, batch, lr=0.01, max_updates=400, checkpoint="train", fee=fee)
    assert result.history.train_loss.iloc[0] == -benchmark
    # Measured weekly gains for seeds 0/1/2 were 0.01752, 0.01034 and 0.01310.
    assert _ce(model, batch, fee) - benchmark > 0.005


def _opposite_splits():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(32, 5, 1))
    edge = 0.01 * X[:, :, 0]
    return _batch(X, 1 + edge), _batch(X, 1 - edge)


def test_restores_earliest_best_validation_loss():
    train, val = _opposite_splits()
    model = LinearScore(1)
    result = fit(model, train, val, lr=0.1, max_updates=40, patience=4, fee=0.0005)
    assert result.best_update < result.stopped_update
    assert result.best_update == result.history.val_loss.idxmin()
    assert result.stopped_update - result.best_update == 4
    assert -_ce(model, val, 0.0005) == result.best_val_loss == result.history.val_loss.min()
    assert result.best_val_loss < result.history.val_loss.iloc[-1]
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    assert result.dead_at_init is result.dead_at_best is None and not result.flagged_dead


def test_legacy_train_checkpoint():
    train, val = _opposite_splits()
    model = MLP(1, 4, 1, "relu", 0, 42)
    result = fit(model, train, val, lr=0.01, optimizer="adam", checkpoint="train", max_updates=16, fee=0)
    assert result.best_update == result.history.train_loss.idxmin()
    assert -_ce(model, train, 0) == result.history.train_loss.min()
    assert -_ce(model, val, 0) == result.best_val_loss
    assert result.history.train_loss.iloc[0] == -_ce(LinearScore(1), train, 0)


def test_dead_units_and_ties():
    train, val = _opposite_splits()
    for activation in ("relu", "leaky_relu", "tanh"):
        model = MLP(1, 2, 1, activation, 0, 2)
        with torch.no_grad():
            model.hidden[0].weight.zero_()
            model.hidden[0].bias.fill_(-1)
        report = dead_unit_report(model, train[0], train[2])
        assert report["n_units"] == 2
        # Dead = zero gradient everywhere: only relu qualifies. leaky_relu and tanh report the
        # negative-region share as information and are never flagged.
        assert report["n_dead"] == (2 if activation == "relu" else 0)
        assert report["all_dead"] == (activation == "relu")
        assert report["negative_share"] == 1.0
        if activation != "relu":
            result = fit(model, train, val, lr=0.01, max_updates=4, fee=0)
            assert not result.flagged_dead
            assert result.dead_at_init["negative_share"] == 1.0
        if activation == "relu":
            result = fit(model, train, val, lr=0.01, max_updates=4, fee=0)
            assert result.dead_at_init == result.dead_at_best == report
            assert result.flagged_dead and result.best_update == result.history["update"].iloc[0]


def test_adamw_decay_excludes_bias():
    train, val = _opposite_splits()
    model = MLP(1, 2, 1, "relu", 0, 0)
    with torch.no_grad():
        model.hidden[0].weight.fill_(1)
        model.hidden[0].bias[:] = torch.tensor([-10., 2.])
    # Unit 0 is always inactive: only decoupled decay can move its parameters.
    lr, decay = 0.02, 0.3
    result = fit(model, train, val, lr=lr, weight_decay=decay, max_updates=5, checkpoint="train", fee=0)
    assert result.best_update > 0
    assert model.hidden[0].weight[0].item() == pytest.approx((1 - lr * decay)**result.best_update)
    assert model.hidden[0].bias[0].item() == -10


def test_dropout_repeatable_and_off_for_validation():
    train, val = _opposite_splits()
    histories = []
    for _ in range(2):
        model = MLP(1, 8, 2, "tanh", 0.5, 17)
        result = fit(model, train, val, lr=0.02, max_updates=8, fee=0, seed=5, checkpoint="train")
        assert -_ce(model, val, 0) == result.best_val_loss
        histories.append(result.history)
    np.testing.assert_array_equal(*histories)
