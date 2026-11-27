"""Differentiable losses for chronological portfolio returns and forecasts."""

import math

import torch
from torch import Tensor
from torch.nn import functional as F

from aatc.portfolio.simulator import SimResult


def mean_variance_loss(net: Tensor, lam: float) -> Tensor:
    """Score the supplied chronological return path with sample variance."""
    return -net.mean() + lam * net.var(unbiased=True)


def turnover_penalised_loss(result: SimResult, lam: float, gamma: float) -> Tensor:
    """Score a simulated path including its aligned turnover."""
    return mean_variance_loss(result.net_returns, lam) + gamma * result.turnover.mean()


def negative_sharpe_loss(net: Tensor, rf: Tensor, eps: float, annualization: float) -> Tensor:
    """Score aligned chronological returns and risk-free returns."""
    x = net - rf
    return -math.sqrt(annualization) * x.mean() / torch.sqrt(x.var(unbiased=True) + eps)


def qlike_loss(rv: Tensor, h: Tensor, floor: float, mask: Tensor | None = None) -> Tensor:
    """Compute mean QLIKE for aligned realized variances and forecasts."""
    ratio = rv.clamp_min(floor) / h.clamp_min(floor)
    values = ratio - ratio.log() - 1
    return values.mean() if mask is None else values[mask].mean()


def bce_logits_loss(logits: Tensor, labels: Tensor, mask: Tensor | None = None) -> Tensor:
    """Compute stable mean binary cross-entropy for aligned predictions and labels."""
    values = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    return values.mean() if mask is None else values[mask].mean()


def ceq(net: Tensor, lam: float, annualization: float) -> Tensor:
    """Annualize certainty equivalent of a chronological return path."""
    return -annualization * mean_variance_loss(net, lam)
