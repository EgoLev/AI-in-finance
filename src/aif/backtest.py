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

    An industry that turns unavailable while held is liquidated into the others (forced trade).
    The differentiable engine does not model this edge case, which only exists before 1996.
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


def net_returns_torch(weights: torch.Tensor, growth: torch.Tensor, *, fee: float,
                      k: int = _K) -> torch.Tensor:
    """Differentiable weekly net returns, processing all rebalance blocks in parallel."""
    if weights.ndim != 2 or weights.shape != growth.shape or not len(weights):
        raise ValueError("Expected aligned nonempty week-by-industry matrices")
    if not isinstance(k, (int, np.integer)) or k < 1 or not np.isfinite(fee) or fee < 0:
        raise ValueError("Invalid rebalancing frequency or fee")
    weights = weights.to(dtype=torch.float64, device="cpu")
    growth = growth.to(dtype=torch.float64, device="cpu")
    if k == 1:
        holdings = weights * growth
        portfolio = holdings.sum(dim=1)
        drifted = holdings / portfolio[:, None]
        traded = (weights[1:] - drifted[:-1]).abs().sum(dim=1)
        turnover = torch.cat((traded.new_zeros(1), traded))
        return (1 - fee * turnover) * portfolio - 1

    # Pad the last block with neutral growth so it needs no special drift rule.
    weeks, industries = growth.shape
    k = min(k, weeks)
    padded = torch.nn.functional.pad(growth, (0, 0, 0, -weeks % k), value=1)
    blocks = padded.reshape(-1, k, industries)
    targets = weights[::k]
    executed = targets
    weekly_growth = []
    for j in range(k):
        holdings = executed * blocks[:, j]
        portfolio = holdings.sum(dim=1)
        executed = holdings / portfolio[:, None]
        weekly_growth.append(portfolio)
    traded = (targets[1:] - executed[:-1]).abs().sum(dim=1)
    turnover = torch.cat((traded.new_zeros(1), traded))
    weekly_growth[0] = (1 - fee * turnover) * weekly_growth[0]
    return torch.stack(weekly_growth, dim=1).flatten()[:weeks] - 1
