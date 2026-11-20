"""Single vectorized portfolio accounting implementation (API frozen in T02)."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class SimResult:
    net_returns: torch.Tensor
    gross_returns: torch.Tensor
    turnover: torch.Tensor
    costs: torch.Tensor
    pre_trade_weights: torch.Tensor
    wealth: torch.Tensor


def combine(alloc: torch.Tensor, Q: torch.Tensor) -> torch.Tensor:
    """Map same-decision sleeve allocations [T,3] and targets [T,3,4] to asset weights."""
    raise NotImplementedError


def simulate(
    p: torch.Tensor, R: torch.Tensor, kappa: float, smooth_eps: float | None = None
) -> SimResult:
    """Hold targets from execution open to exit open; drift the prior period before trading."""
    raise NotImplementedError
