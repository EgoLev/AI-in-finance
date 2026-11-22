"""Registered paired stationary bootstrap and allocation-space placebo null."""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt
import torch

from aatc.config import BOOTSTRAP_CI_QUANTILES, Protocol
from aatc.evaluation.metrics import Array, paired_estimands
from aatc.models.allocation import residual_allocation
from aatc.portfolio.simulator import combine, simulate


def stationary_indices(
    periods: int, draws: int, mean_block: float, seed: int
) -> npt.NDArray[np.int64]:
    """Resample circular chronological blocks with independent geometric restart times."""
    if periods < 2 or draws < 1 or mean_block < 1:
        raise ValueError("invalid stationary bootstrap design")
    rng = np.random.default_rng(seed)
    restart = rng.random((draws, periods)) < 1 / mean_block
    starts = rng.integers(0, periods, size=(draws, periods))
    indices = starts.copy()
    for t in range(1, periods):
        indices[:, t] = np.where(restart[:, t], starts[:, t], (indices[:, t - 1] + 1) % periods)
    return indices


def bootstrap_pair(
    model: Array, benchmark: Array, rf: Array, config: Protocol, mean_block: float
) -> tuple[Array, Array]:
    """Resample aligned weekly model, benchmark and decision-known rf using identical indices."""
    if model.shape != benchmark.shape or rf.shape != model.shape or model.ndim != 1:
        raise ValueError("bootstrap paths must align")
    settings = config.evaluation.bootstrap
    idx = stationary_indices(len(model), settings.draws, mean_block, settings.seed)
    lambda_ = config.training.lambda_
    if lambda_ is None:
        raise ValueError("lambda must be frozen")
    delta = paired_estimands(model[idx], rf[idx], config.evaluation.annualization, lambda_)
    delta -= paired_estimands(benchmark[idx], rf[idx], config.evaluation.annualization, lambda_)
    if not np.isfinite(delta).all():
        raise ValueError("bootstrap metric undefined in at least one resample")
    return np.quantile(delta, BOOTSTRAP_CI_QUANTILES, axis=0), delta


def ar1_innovations(periods: int, config: Protocol, rng: np.random.Generator) -> Array:
    """Generate one independent stationary AR(1) path per placebo per fold; no return inputs."""
    p = config.evaluation.placebo
    u = np.empty((p.n, periods, len(config.sleeves_order)), dtype=np.float64)
    u[:, 0] = rng.normal(0, p.stationary_sd, size=u[:, 0].shape)
    sigma = p.stationary_sd * math.sqrt(1 - p.phi**2)
    for t in range(1, periods):
        u[:, t] = p.phi * u[:, t - 1] + rng.normal(0, sigma, size=u[:, t].shape)
    return u


def placebo_null(
    anchors: list[Array], sleeves: list[Array], returns: Array, rf: Array, config: Protocol
) -> Array:
    """Reset the random state process per fold, stitch targets, then simulate each entire path."""
    if len(anchors) != len(sleeves) or not anchors:
        raise ValueError("placebo folds must align")
    rng = np.random.default_rng(config.evaluation.placebo.seed)
    allocations = [
        residual_allocation(
            torch.tensor(a),
            torch.tensor(ar1_innovations(len(q), config, rng)),
            config.models.residual.epsilon,
        ).numpy()
        for a, q in zip(anchors, sleeves, strict=True)
    ]
    Q = torch.tensor(np.concatenate(sleeves))
    R = torch.tensor(returns)
    if len(Q) != len(R) or len(rf) != len(R) or config.training.lambda_ is None:
        raise ValueError("placebo outcomes must align and lambda must be frozen")
    result = []
    for i in range(config.evaluation.placebo.n):
        a = torch.tensor(np.concatenate([fold[i] for fold in allocations]))
        net = simulate(combine(a, Q), R, config.costs.kappa_bps_primary / 10000).net_returns.numpy()
        result.append(
            paired_estimands(net, rf, config.evaluation.annualization, config.training.lambda_)
        )
    return np.asarray(result, dtype=np.float64)
