"""The pre-registered weekly net mean-variance objective."""

import torch

from aatc.config import Protocol
from aatc.portfolio.simulator import SimResult, combine, simulate


def mean_variance(result: SimResult, lambda_: float, gamma: float) -> torch.Tensor:
    """Score a chronological realized weekly path; variance uses sample correction (ddof=1)."""
    if len(result.net_returns) < 2:
        raise ValueError("mean-variance loss needs at least two periods")
    return (
        -result.net_returns.mean()
        + lambda_ * result.net_returns.var(correction=1)
        + gamma * result.turnover.mean()
    )


def allocation_loss(
    alloc: torch.Tensor,
    Q: torch.Tensor,
    R: torch.Tensor,
    config: Protocol,
    lambda_: float,
    *,
    training: bool = True,
) -> torch.Tensor:
    """Score supplied chronological outcomes; smooth turnover only in gradient-based training."""
    result = simulate(
        combine(alloc, Q),
        R,
        config.costs.kappa_bps_primary / 10000,
        smooth_eps=config.training.smooth_abs_eps if training else None,
    )
    return mean_variance(result, lambda_, config.training.gamma)
