"""Recover saved notebook outputs using only the development-period ZIP rows."""

from inspect import signature

import numpy as np
import pytest
import torch

from aif.backtest import run_backtest
from aif.data import build_calendar, build_dataset
from aif.folds import legacy_split
from aif.metrics import annual_ce, avg_max_weight, mean_turnover
from aif.models import LinearScore, MLP
from aif.train import fit, predict_weights


def test_notebook_regression(daily, protocol):
    # Cell 2 used a shorter warm-up than the new protocol.
    archived = daily.loc["1995-06-19":]
    assert len(archived.loc[:"1995-12-31"]) == 136
    assert len(archived.loc["1996-01-01":]) == 6295
    assert archived.notna().all().all()
    cal = build_calendar(archived.index)
    ds = build_dataset(archived, cal, {"momentum": [26], "cross_sectional_norm": "none"})
    fold = legacy_split(cal, protocol)
    train, val = ds.slice(fold.train_idx), ds.slice(fold.val_idx)
    assert train.mask.all() and val.mask.all()
    fee = protocol["objective"]["kappa_bp"] / 10000
    gamma = protocol["objective"]["gamma"]

    def evaluate(model, batch):
        weights = predict_weights(model, batch.X, batch.mask)
        bt = run_backtest(weights, batch.growth, fee=fee)
        return annual_ce(bt.net, gamma), mean_turnover(bt.turnover), avg_max_weight(weights)

    def tensor_batch(batch):
        return tuple(torch.from_numpy(a) for a in (batch.X, batch.growth, batch.mask))

    def close(actual, reference, atol=1e-6):
        assert actual == pytest.approx(reference, rel=0, abs=atol)

    linear = LinearScore(1)
    baseline_train, turn_train, _ = evaluate(linear, train)
    baseline_val, turn_val, _ = evaluate(linear, val)
    # Cells 8, 17, 19 and 40: free entry in both contiguous splits.
    assert (len(train.weeks), len(val.weeks)) == (1043, 260)
    close(turn_train, 0.017086)
    close(turn_val, 0.015587)
    close(baseline_train, 0.053184)
    close(baseline_val, 0.100814)

    # Cells 15 and 29: maximize the same coarse and fine grids using raw momentum.
    def grid_winner(grid):
        ces = []
        for beta in grid:
            with torch.no_grad():
                linear.linear.weight.fill_(beta)
            ces.append(evaluate(linear, train)[0])
        i = np.argmax(ces)
        return grid[i], ces[i]

    coarse, _ = grid_winner(np.arange(-20, 20.5, 0.5))
    beta, grid_ce = grid_winner(np.linspace(coarse - 0.5, coarse + 0.5, 101))
    close(beta, 0.88, 1e-12)
    close(grid_ce, 0.0544398253, 1e-10)

    legacy = dict(optimizer="adam", checkpoint="train", patience=None, max_updates=500, lr=0.01,
                  fee=fee, gamma=gamma)
    defaults = signature(fit).parameters
    assert defaults["optimizer"].default == "adamw" and defaults["checkpoint"].default == "val"
    train_t, val_t = tensor_batch(train), tensor_batch(val)
    linear = LinearScore(1)
    result = fit(linear, train_t, val_t, **legacy)
    assert result.best_update == result.history.train_loss.idxmin()
    train_ce, _, _ = evaluate(linear, train)
    val_ce, turnover, largest = evaluate(linear, val)
    # Cells 29, 35 and 40, including gains in basis points.
    close(linear.linear.weight.item(), 0.87888874)
    close(train_ce, 0.0544398274, 1e-10)
    close(val_ce, 0.106575)
    close(turnover, 0.020128)
    close(largest, 0.029580)
    close((train_ce - baseline_train) * 10000, 12.56, 0.01)
    close((val_ce - baseline_val) * 10000, 57.61, 0.01)

    # Cells 31-35 and 40: identical initialization and earliest training minimum.
    relu = MLP(1, 4, 1, "relu", 0, seed=42)
    result = fit(relu, train_t, val_t, **legacy)
    assert result.best_update == result.history.train_loss.idxmin()
    train_ce, _, _ = evaluate(relu, train)
    val_ce, turnover, largest = evaluate(relu, val)
    close(val_ce, 0.116942)
    close(turnover, 0.163483)
    close(largest, 0.086393)
    close((train_ce - baseline_train) * 10000, 113.59, 0.01)
    close((val_ce - baseline_val) * 10000, 161.28, 0.01)
