"""Weekly self-financing portfolios with drift, proportional costs and free entry."""

from dataclasses import dataclass

import numpy as np
import torch

from .data import load_protocol


_K = load_protocol()["objective"]["rebalance_weeks"]


@dataclass(frozen=True)
class BacktestResult:
    """Weekly simple returns, turnover, fees, executed weights and policy targets."""

    gross: np.ndarray
    net: np.ndarray
    turnover: np.ndarray
    cost: np.ndarray
    weights: np.ndarray
    target_weights: np.ndarray


def run_backtest(weights: np.ndarray, growth: np.ndarray, *, fee: float, k: int = _K,
                 alpha: float = 1.0, mask: np.ndarray | None = None) -> BacktestResult:
    """Execute targets every k weeks, moving alpha of the distance from drifted weights.

    An industry that turns unavailable while held is liquidated into the others (a charged forced
    trade); `net_returns_torch` implements the identical rule.
    """
    targets = np.asarray(weights, dtype=np.float64)
    growth = np.asarray(growth, dtype=np.float64)
    if targets.ndim != 2 or targets.shape != growth.shape or not len(targets):
        raise ValueError("Expected aligned nonempty week-by-industry matrices")
    if not isinstance(k, (int, np.integer)) or k < 1 or not 0 <= alpha <= 1 or not np.isfinite(fee) or fee < 0:
        raise ValueError("Invalid rebalancing frequency, overlay or fee")
    if not np.isfinite(growth).all() or (growth < 0).any():
        raise ValueError("Growth must be finite and nonnegative")
    if (targets < 0).any() or not np.allclose(targets.sum(axis=1), 1, rtol=0, atol=1e-12):
        raise ValueError("Targets must be nonnegative and sum to one")
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != targets.shape:
            raise ValueError("Mask must match the target shape")
        assert (targets[~mask] == 0).all() and (growth[~mask] == 1).all(), "Invalid masked target or growth"

    executed = np.empty_like(targets)
    portfolio = np.empty(len(targets))
    turnover = np.zeros_like(portfolio)
    pre_trade = targets[0]
    for t, target in enumerate(targets):
        if t == 0 or (t % k == 0 and alpha == 1):
            executed[t] = target
        elif t % k == 0:
            executed[t] = (1 - alpha) * pre_trade + alpha * target
        else:
            executed[t] = pre_trade
        if mask is not None and executed[t][~mask[t]].any():
            # A held industry has no data this week (a gap in the early history): sell it and
            # spread the proceeds over the rest; the trade is charged like any other.
            kept = np.where(mask[t], executed[t], 0.0)
            executed[t] = kept / kept.sum() if kept.sum() > 0 else targets[t]
        turnover[t] = np.abs(executed[t] - pre_trade).sum()
        holdings = executed[t] * growth[t]
        portfolio[t] = holdings.sum()
        if portfolio[t] <= 0:
            raise ValueError("Portfolio exhausted before computing drift")
        pre_trade = holdings / portfolio[t]
    if mask is not None:
        assert (executed[~mask] == 0).all(), "Rebalance schedule retains an unavailable industry"
    cost = fee * turnover
    return BacktestResult(portfolio - 1, (1 - cost) * portfolio - 1, turnover, cost, executed, targets)


def _force_sale(executed: torch.Tensor, available: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Sell holdings in industries without data into the others (all weeks or blocks in the batch).

    Mirrors `run_backtest`: only rows that actually hold an unavailable industry change; if nothing
    available is held the row falls back to the week's target.
    """
    lost = (executed * ~available).sum(dim=-1, keepdim=True) > 0
    kept = executed * available
    total = kept.sum(dim=-1, keepdim=True)
    forced = torch.where(total > 0, kept / torch.where(total > 0, total, torch.ones_like(total)), target)
    return torch.where(lost, forced, executed)


def _net_sequential(weights, growth, fee, k, alpha, mask):
    """Week-by-week mirror of `run_backtest` (needed when alpha < 1: executed weights depend on the past)."""
    pre = weights[0]
    nets = []
    for t in range(len(weights)):
        if t == 0 or (t % k == 0 and alpha == 1):
            executed = weights[t]
        elif t % k == 0:
            executed = (1 - alpha) * pre + alpha * weights[t]
        else:
            executed = pre
        if mask is not None:
            executed = _force_sale(executed, mask[t], weights[t])
        turnover = (executed - pre).abs().sum()
        holdings = executed * growth[t]
        portfolio = holdings.sum()
        pre = holdings / portfolio
        nets.append((1 - fee * turnover) * portfolio - 1)
    return torch.stack(nets)


def net_returns_torch(weights: torch.Tensor, growth: torch.Tensor, *, fee: float, k: int = _K,
                      alpha: float = 1.0, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Differentiable weekly net returns, identical to `run_backtest` (including forced sales).

    alpha = 1 processes all rebalance blocks in parallel; alpha < 1 needs the sequential recursion.
    """
    if weights.ndim != 2 or weights.shape != growth.shape or not len(weights):
        raise ValueError("Expected aligned nonempty week-by-industry matrices")
    if not isinstance(k, (int, np.integer)) or k < 1 or not 0 <= alpha <= 1 or not np.isfinite(fee) or fee < 0:
        raise ValueError("Invalid rebalancing frequency, overlay or fee")
    weights = weights.to(dtype=torch.float64, device="cpu")
    growth = growth.to(dtype=torch.float64, device="cpu")
    if mask is not None:
        mask = mask.to(dtype=torch.bool, device="cpu")
        if mask.shape != weights.shape:
            raise ValueError("Mask must match the weight shape")
    if alpha != 1:
        return _net_sequential(weights, growth, fee, k, alpha, mask)
    if k == 1:  # executed weights equal the targets, which are zero where no data exists
        holdings = weights * growth
        portfolio = holdings.sum(dim=1)
        drifted = holdings / portfolio[:, None]
        traded = (weights[1:] - drifted[:-1]).abs().sum(dim=1)
        turnover = torch.cat((traded.new_zeros(1), traded))
        return (1 - fee * turnover) * portfolio - 1

    # Blocks of k weeks are independent given their target; the last block is padded with neutral weeks.
    weeks, industries = growth.shape
    k = min(k, weeks)
    pad = (0, 0, 0, -weeks % k)
    g = torch.nn.functional.pad(growth, pad, value=1).reshape(-1, k, industries)
    w = torch.nn.functional.pad(weights, pad, value=1 / industries).reshape(-1, k, industries)
    m = None if mask is None else torch.nn.functional.pad(mask, pad, value=True).reshape(-1, k, industries)
    targets = w[:, 0]
    executed = targets
    weekly_growth, trades = [], [None]
    for j in range(k):
        if j:
            executed = pre
            if m is not None:
                executed = _force_sale(pre, m[:, j], w[:, j])
            trades.append((executed - pre).abs().sum(dim=1))
        holdings = executed * g[:, j]
        portfolio = holdings.sum(dim=1)
        pre = holdings / portfolio[:, None]
        weekly_growth.append(portfolio)
    traded = (targets[1:] - pre[:-1]).abs().sum(dim=1)
    trades[0] = torch.cat((traded.new_zeros(1), traded))
    nets = [(1 - fee * trade) * pg - 1 for trade, pg in zip(trades, weekly_growth)]
    return torch.stack(nets, dim=1).flatten()[:weeks]
