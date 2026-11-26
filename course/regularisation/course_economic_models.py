"""Causal allocation rules and small prediction models for the economic experiments."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from course_monitor import Batch
from torch import nn
from torch.nn import functional as F

from aatc.config import Protocol
from aatc.portfolio.simulator import SimResult, simulate
from aatc.study2.accounting import engine
from aatc.training.trainer import seed_everything

_, simulate_with_cash = engine(5, 3)
VOL_TARGET = 0.10
WINDOWS = (8, 26)
FORECAST_HORIZON = 4
VAR_FLOOR = 1e-12
REGIMES = ("down_low", "down_high", "up_low", "up_high")
SLEEVES = ("momentum", "inverse_volatility", "passive")


def labels(batch: Batch) -> torch.Tensor:
    sleeves = (batch[1] * batch[2].unsqueeze(1)).sum(-1)
    return sleeves[:, 0] - sleeves[:, 1:].mean(dim=1)


def logistic_fit(
    x: torch.Tensor,
    y: torch.Tensor,
    vx: torch.Tensor,
    vy: torch.Tensor,
    *,
    hidden: bool,
    seed: int,
    checkpoint: Path,
) -> tuple[np.ndarray, int, list[float]]:
    """Fit one CPU classifier; preserve optimizer, RNG and the earliest best BCE checkpoint."""
    seed_everything(seed)
    torch.set_num_threads(2)
    width = x.shape[1]
    if hidden:
        model = nn.Sequential(nn.Linear(width, 8), nn.Tanh(), nn.Dropout(0.1), nn.Linear(8, 1))
    else:
        model = nn.Linear(width, 1)
        nn.init.zeros_(model.weight)
        nn.init.zeros_(model.bias)
    model.double()
    opt = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.01)

    def score() -> float:
        model.eval()
        with torch.no_grad():
            return float(F.binary_cross_entropy_with_logits(model(vx).squeeze(-1), vy))

    if checkpoint.exists():
        saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["rng"])
        best, best_epoch = saved["best"], saved["best_epoch"]
        history = saved["history"]
    else:
        best, best_epoch = deepcopy(model.state_dict()), 0
        history = [score()]
    for epoch in range(len(history), 81):
        if epoch - 1 - best_epoch >= 20:
            break
        model.train()
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(model(x).squeeze(-1), y)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite classification loss")
        loss.backward()
        opt.step()
        history.append(score())
        if history[-1] < history[best_epoch]:
            best, best_epoch = deepcopy(model.state_dict()), epoch
        stopped = epoch - best_epoch >= 20
        if epoch % 10 == 0 or stopped or epoch == 80:
            temp = checkpoint.with_suffix(".tmp")
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "rng": torch.get_rng_state(),
                    "best": best,
                    "best_epoch": best_epoch,
                    "history": history,
                },
                temp,
            )
            temp.replace(checkpoint)
        if stopped:
            break
    model.load_state_dict(best)
    model.eval()
    if abs(score() - history[best_epoch]) > 1e-14:
        raise ValueError("Classifier did not restore the selected state")
    with torch.no_grad():
        return model(vx).squeeze(-1).sigmoid().numpy(), best_epoch, history


def ridge_predict(x: np.ndarray, y: np.ndarray, vx: np.ndarray) -> np.ndarray:
    """Train-only standardization and a unit ridge penalty on standardized coefficients."""
    mean, std = x.mean(0), x.std(0)
    std = np.where(std > 0, std, 1.0)
    z = torch.tensor((x - mean) / std)
    yc = torch.tensor(y - y.mean())
    coefficients = torch.linalg.solve(
        z.T @ z / len(z) + torch.eye(z.shape[1], dtype=z.dtype), z.T @ yc / len(z)
    )
    return (torch.tensor((vx - mean) / std) @ coefficients).numpy() + y.mean()


def prediction_allocations(signal: np.ndarray) -> torch.Tensor:
    if not np.isfinite(signal).all() or (np.abs(signal) > 1).any():
        raise ValueError("Momentum signal must lie in [-1, 1]")
    delta = 0.25 * torch.tensor(signal, dtype=torch.float64)
    return torch.column_stack((1 / 3 + delta, 1 / 3 - delta / 2, 1 / 3 - delta / 2))


def regime_rule(
    train_indicators: np.ndarray,
    val_indicators: np.ndarray,
    train: Batch,
    train_rf: torch.Tensor,
    anchor: torch.Tensor,
    config: Protocol,
) -> tuple[torch.Tensor, list[dict], np.ndarray]:
    assert config.training.lambda_ is not None
    threshold = np.median(train_indicators[:, 1])

    def classify(x: np.ndarray) -> np.ndarray:
        return 2 * (x[:, 0] > 0).astype(int) + (x[:, 1] > threshold)

    train_state, val_state = classify(train_indicators), classify(val_indicators)
    risk_penalty = config.training.lambda_
    choices = anchor.expand(4, -1).clone()
    summaries = []
    sleeve_paths = [
        simulate(train[1][:, i], train[2], config.costs.kappa_bps_primary / 10000) for i in range(3)
    ]
    for index, state in enumerate(REGIMES):
        mask = train_state == index
        count = int(mask.sum())
        scores = []
        for sleeve, path in zip(SLEEVES, sleeve_paths, strict=True):
            net = path.net_returns.numpy()[mask]
            excess = net - train_rf.numpy()[mask]
            if count > 1:
                mv = float(net.mean() - risk_penalty * net.var(ddof=1))
                sd = excess.std(ddof=1)
                sharpe = float(np.sqrt(52) * excess.mean() / sd) if sd else None
            else:
                mv, sharpe = None, None
            scores.append(mv)
            summaries.append(
                {
                    "regime": state,
                    "sleeve": sleeve,
                    "weeks": count,
                    "annualized_net_mean": float(52 * net.mean()) if count else None,
                    "annualized_mv": None if mv is None else 52 * mv,
                    "sharpe": sharpe,
                    "mean_turnover": float(path.turnover.numpy()[mask].mean()) if count else None,
                    "volatility_threshold": float(threshold),
                }
            )
        chosen = "static_fallback"
        if count >= 20:
            best = int(np.argmax(scores))
            choices[index] *= 0.5
            choices[index, best] += 0.5
            chosen = SLEEVES[best]
        for row in summaries[-3:]:
            row["selected_sleeve"] = chosen
    return choices[val_state], summaries, val_state


def variance_windows(
    weights: np.ndarray,
    dates: pd.DatetimeIndex,
    schedule: pd.DataFrame,
    returns: np.ndarray,
    cutoff: pd.Timestamp,
) -> tuple[np.ndarray, np.ndarray]:
    """Revalue holdings on known ETF returns and bound forward labels separately."""
    exits = pd.DatetimeIndex(schedule["exit"])
    decisions = pd.DatetimeIndex(schedule["decision"])
    known = exits.searchsorted(dates, side="right")
    first = decisions.get_indexer(dates)
    if (first < 0).any() or (known < max(WINDOWS)).any():
        raise ValueError("Portfolio valuation needs aligned decisions and 26 completed weeks.")
    past = np.empty((len(dates), len(WINDOWS)))
    future = np.full(len(dates), np.nan)
    for i, (end, start) in enumerate(zip(known, first, strict=True)):
        for j, length in enumerate(WINDOWS):
            past[i, j] = (returns[end - length : end] @ weights[i]).var(ddof=1)
        stop = start + FORECAST_HORIZON
        if stop <= len(exits) and exits[stop - 1] <= cutoff:
            future[i] = (returns[start:stop] @ weights[i]).var(ddof=1)
    return past, future


def exposure(variance: np.ndarray, annualization: int) -> np.ndarray:
    sigma = np.sqrt(variance * annualization)
    return VOL_TARGET / np.maximum(VOL_TARGET, sigma)


def cash_overlay(
    risky: torch.Tensor,
    returns: torch.Tensor,
    rf: torch.Tensor,
    invested: np.ndarray,
    kappa: float,
) -> tuple[SimResult, torch.Tensor]:
    weights = torch.tensor(invested, dtype=torch.float64)
    target = torch.column_stack((risky * weights[:, None], 1 - weights))
    underlying = simulate_with_cash(target, torch.column_stack((returns, rf)), 0.0)
    turnover = (target[:, :-1] - underlying.pre_trade_weights[:, :-1]).abs().sum(-1)
    costs = kappa * turnover
    net = (1 - costs) * (1 + underlying.gross_returns) - 1
    wealth = torch.cat((net.new_ones(1), (1 + net).cumprod(0)))
    return replace(
        underlying, net_returns=net, turnover=turnover, costs=costs, wealth=wealth
    ), target
