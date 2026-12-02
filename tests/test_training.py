"""Full-batch optimization, checkpoint restoration and equal entry (cells 28, 31, 32)."""

import numpy as np
import pytest
import torch

from aif.backtest import net_returns_torch
from aif.data import Standardizer
from aif.models import LinearScore, MLP, dead_unit_report, scores_to_weights
from aif.train import fit, fit_fixed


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


def _depth2(activation="relu", width=3, n_features=2):
    model = MLP(n_features, width, 2, activation, 0, 7)
    assert isinstance(model.hidden[0], torch.nn.Linear) and isinstance(model.hidden[3], torch.nn.Linear)
    with torch.no_grad():
        model.hidden[0].weight.fill_(1)
        model.hidden[0].bias.fill_(1)       # first layer alive: positive for the positive inputs
        model.hidden[3].weight.fill_(1)
        model.hidden[3].bias.fill_(1)       # second layer alive as well
    return model


def _positive_inputs():
    X = torch.tensor(np.random.default_rng(3).uniform(0.5, 2, (6, 4, 2)))
    return X, torch.ones(X.shape[:2], dtype=torch.bool)


def test_dead_unit_report_checks_every_hidden_layer():
    X, mask = _positive_inputs()
    alive = dead_unit_report(_depth2(), X, mask)
    assert alive["n_units"] == 6 and alive["n_dead"] == 0 and not alive["all_dead"]
    assert alive["negative_share"] == 0.0

    second_dead = _depth2()
    with torch.no_grad():
        second_dead.hidden[3].weight.zero_()
        second_dead.hidden[3].bias.fill_(-1)  # second layer never positive, first layer alive
    assert (second_dead.hidden[0](X[mask]) > 0).all()
    report = dead_unit_report(second_dead, X, mask)
    assert report["n_units"] == 6 and report["n_dead"] == 3 and report["all_dead"]
    assert report["negative_share"] == pytest.approx(0.5)  # layer 1 never negative, layer 2 always

    first_dead = _depth2()
    with torch.no_grad():
        first_dead.hidden[0].weight.zero_()
        first_dead.hidden[0].bias.fill_(-1)   # first layer dead, so the second sees constant zeros (bias 1: alive)
    report = dead_unit_report(first_dead, X, mask)
    assert report["n_units"] == 6 and report["n_dead"] == 3 and report["all_dead"]

    partial = _depth2()
    with torch.no_grad():
        partial.hidden[3].weight.zero_()
        partial.hidden[3].bias[:] = torch.tensor([-1., 1., 1.])  # only one unit of the second layer is dead
    report = dead_unit_report(partial, X, mask)
    assert report["n_units"] == 6 and report["n_dead"] == 1 and not report["all_dead"]

    # only relu units can be dead (tanh and leaky_relu always carry a gradient)
    for activation in ("tanh", "leaky_relu"):
        model = _depth2(activation)
        with torch.no_grad():
            model.hidden[3].weight.zero_()
            model.hidden[3].bias.fill_(-1)
        report = dead_unit_report(model, X, mask)
        assert report["n_units"] == 6 and report["n_dead"] == 0 and not report["all_dead"]


def test_fit_flags_a_dead_second_layer():
    train, val = _opposite_splits()
    model = MLP(1, 2, 2, "relu", 0, 5)
    with torch.no_grad():
        model.hidden[0].weight.fill_(1)
        model.hidden[0].bias.fill_(1)
        model.hidden[3].weight.zero_()
        model.hidden[3].bias.fill_(-1)
    result = fit(model, train, val, lr=0.01, max_updates=3, fee=0)
    assert result.flagged_dead and result.dead_at_init["all_dead"] and result.dead_at_best["n_units"] == 4


def _manual_adamw(model, batch, lr, weight_decay, updates, fee, k=1):
    from aif.train import _loss
    weights = [p for n, p in model.named_parameters() if not n.endswith("bias")]
    biases = [p for n, p in model.named_parameters() if n.endswith("bias")]
    opt = torch.optim.AdamW([{"params": weights, "weight_decay": weight_decay},
                             {"params": biases, "weight_decay": 0.0}], lr=lr)
    losses = []
    model.train()
    for _ in range(updates):
        loss = _loss(model, batch, 3, fee, k)
        losses.append(loss.item())
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    return losses


@pytest.mark.parametrize("make", [lambda: LinearScore(1), lambda: MLP(1, 4, 2, "tanh", 0, 11)])
@pytest.mark.parametrize("updates", [1, 7, 25])
def test_fit_fixed_takes_exactly_the_requested_steps(make, updates):
    train, _ = _opposite_splits()
    model, reference = make(), make()
    history = fit_fixed(model, train, lr=0.05, weight_decay=0.3, updates=updates, fee=0.0005)
    expected = _manual_adamw(reference, train, 0.05, 0.3, updates, 0.0005)
    assert len(history) == updates and list(history.columns) == ["update", "train_loss"]
    assert history["update"].tolist() == list(range(updates))
    np.testing.assert_array_equal(history.train_loss.to_numpy(), expected)
    for a, b in zip(model.parameters(), reference.parameters()):
        np.testing.assert_array_equal(a.detach().numpy(), b.detach().numpy())
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    # the first recorded loss is that of the 1/N initialisation
    assert history.train_loss.iloc[0] == -_ce(make(), train, 0.0005)


def test_fit_fixed_without_updates_is_the_equal_weight_policy():
    train, _ = _opposite_splits()
    for model in (LinearScore(1), MLP(1, 4, 1, "relu", 0, 3)):
        history = fit_fixed(model, train, lr=0.1, weight_decay=0.1, updates=0, fee=0.0005)
        assert len(history) == 0
        weights = scores_to_weights(model, train[0], train[2])
        np.testing.assert_array_equal(weights.numpy(), np.full(weights.shape, 1 / weights.shape[1]))
    with pytest.raises(ValueError, match="updates"):
        fit_fixed(LinearScore(1), train, lr=0.1, weight_decay=0.0, updates=-1, fee=0)


def test_fit_fixed_is_repeatable_with_dropout_and_follows_the_loss_down():
    train, _ = _opposite_splits()
    runs = []
    for _ in range(2):
        model = MLP(1, 8, 2, "tanh", 0.5, 17)
        runs.append((fit_fixed(model, train, lr=0.02, weight_decay=0.0, updates=10, fee=0, seed=5), model))
    np.testing.assert_array_equal(runs[0][0], runs[1][0])
    linear = LinearScore(1)
    history = fit_fixed(linear, train, lr=0.1, weight_decay=0.0, updates=30, fee=0)
    assert history.train_loss.iloc[-1] < history.train_loss.iloc[0]
