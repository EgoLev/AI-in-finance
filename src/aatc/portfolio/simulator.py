"""Single vectorized portfolio accounting implementation (API frozen in T02)."""

import math
from dataclasses import dataclass

import torch

from aatc import ASSETS, SLEEVES
from aatc.config import ACCOUNTING_ATOL


@dataclass(frozen=True)
class SimResult:
    net_returns: torch.Tensor
    gross_returns: torch.Tensor
    turnover: torch.Tensor
    costs: torch.Tensor
    pre_trade_weights: torch.Tensor
    wealth: torch.Tensor


def _simplex(value: torch.Tensor, width: int) -> None:
    if value.dtype != torch.float64 or value.device.type != "cpu":
        raise ValueError("portfolios must be float64 CPU tensors")
    if value.ndim < 2 or value.shape[-1] != width or not torch.isfinite(value).all():
        raise ValueError("invalid portfolio shape or non-finite weights")
    if (value < 0).any() or not torch.allclose(
        value.sum(-1), torch.ones_like(value.sum(-1)), atol=ACCOUNTING_ATOL, rtol=0
    ):
        raise ValueError("weights must be long-only and sum to one")


def combine(alloc: torch.Tensor, Q: torch.Tensor) -> torch.Tensor:
    """Map same-decision sleeve allocations [T,3] and targets [T,3,4] to asset weights."""
    _simplex(alloc, len(SLEEVES))
    _simplex(Q, len(ASSETS))
    if alloc.ndim != 2 or Q.shape != (len(alloc), len(SLEEVES), len(ASSETS)):
        raise ValueError("allocation and sleeve dimensions disagree")
    p = (alloc.unsqueeze(-1) * Q).sum(1)
    _simplex(p, len(ASSETS))
    return p


def simulate(
    p: torch.Tensor, R: torch.Tensor, kappa: float, smooth_eps: float | None = None
) -> SimResult:
    """Hold targets from execution open to exit open; drift the prior period before trading."""
    _simplex(p, len(ASSETS))
    if p.ndim != 2 or not len(p) or R.shape != p.shape:
        raise ValueError("weights and returns must have matching nonempty [T,assets] shapes")
    if R.dtype != torch.float64 or R.device.type != "cpu" or not torch.isfinite(R).all():
        raise ValueError("returns must be finite float64 CPU tensors")
    if (R <= -1).any() or not math.isfinite(kappa) or kappa < 0:
        raise ValueError("returns must exceed -100% and costs must be finite and nonnegative")
    gross = (p * R).sum(-1)
    drift = p[:-1] * (1 + R[:-1]) / (1 + gross[:-1]).unsqueeze(-1)
    pre_trade = torch.cat([p[:1], drift], dim=0)
    difference = p - pre_trade
    if smooth_eps is None:
        absolute = difference.abs()
    else:
        if not math.isfinite(smooth_eps) or smooth_eps <= 0:
            raise ValueError("smoothing epsilon must be finite and positive")
        absolute = torch.sqrt(difference.square() + smooth_eps**2)
    # Initialization has no transaction even under the smooth training approximation.
    turnover = torch.cat([torch.zeros_like(gross[:1]), absolute[1:].sum(-1)])
    costs = kappa * turnover
    if (costs >= 1).any():
        raise ValueError("transaction costs consume the full portfolio")
    net = (1 - costs) * (1 + gross) - 1
    wealth = torch.cat([torch.ones_like(net[:1]), (1 + net).cumprod(0)])
    return SimResult(net, gross, turnover, costs, pre_trade, wealth)
