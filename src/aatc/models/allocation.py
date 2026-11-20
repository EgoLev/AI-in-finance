"""Allocation-space residual map shared by learned controllers and placebo policies."""

from __future__ import annotations

import torch


def project_simplex(values: torch.Tensor) -> torch.Tensor:
    """Project each last-axis vector onto the unit simplex (Duchi et al., 2008).

    Uses sorting and an active-set threshold; differentiable almost everywhere. No time or
    cross-observation information enters the projection.
    """
    if values.ndim == 0 or values.shape[-1] == 0 or not torch.isfinite(values).all():
        raise ValueError("projection requires finite, nonempty vectors")
    ordered = values.sort(dim=-1, descending=True).values
    ranks = torch.arange(1, values.shape[-1] + 1, dtype=values.dtype, device=values.device)
    thresholds = (ordered.cumsum(-1) - 1) / ranks
    support = (ordered > thresholds).sum(-1, keepdim=True) - 1
    theta = thresholds.gather(-1, support)
    projected = (values - theta).clamp_min(0)
    # Preserve feasible values bit-for-bit despite summation roundoff; retain the projection's
    # tangent-space derivative (returning values directly would give the wrong Jacobian).
    roundoff = torch.finfo(values.dtype).eps * values.shape[-1]
    feasible = (values >= 0).all(-1, keepdim=True) & (
        (values.sum(-1, keepdim=True) - 1).abs() <= roundoff
    )
    identity_value = values.detach() + (projected - projected.detach())
    return torch.where(feasible, identity_value, projected)


def residual_allocation(
    a_star: torch.Tensor, innovations: torch.Tensor, epsilon: float
) -> torch.Tensor:
    """Map causal controller logits or placebo innovations around a frozen same-fold allocation."""
    centered = innovations.softmax(-1) - 1 / innovations.shape[-1]
    return project_simplex(a_star + epsilon * centered)


def simplex_vertex_mask(allocation: torch.Tensor) -> torch.Tensor:
    """Identify exact simplex vertices per supplied decision row, without a tuned tolerance."""
    return (allocation == 1).any(-1) & ((allocation == 0).sum(-1) == allocation.shape[-1] - 1)
