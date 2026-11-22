"""Post-hoc exploratory (not pre-registered): descriptive saved-path computations only."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import torch

from aatc.config import Protocol
from aatc.evaluation.inference import ar1_innovations
from aatc.evaluation.metrics import Array, paired_estimands
from aatc.models.allocation import residual_allocation
from aatc.portfolio.simulator import combine, simulate


def hac_attribution(y: Array, x: Array, lag: int, annualization: int) -> dict[str, float]:
    """Regress contemporaneous weekly differences on excess returns; descriptive, not predictive."""
    if y.ndim != 1 or y.shape != x.shape or len(y) < 3 or not 0 <= lag < len(y):
        raise ValueError("aligned paths and a valid HAC lag are required")
    design = np.column_stack((np.ones(len(x)), x))
    if np.linalg.matrix_rank(design) != 2:
        raise ValueError("exposure regression is singular")
    bread = np.linalg.inv(design.T @ design)
    beta = bread @ design.T @ y
    scores = design * (y - design @ beta)[:, None]
    meat = scores.T @ scores
    for k in range(1, lag + 1):
        cross = scores[k:].T @ scores[:-k]
        meat += (1 - k / (lag + 1)) * (cross + cross.T)
    se = np.sqrt(np.maximum(np.diag(bread @ meat @ bread), 0))
    return {
        "annualized_intercept": float(beta[0] * annualization),
        "intercept_hac_se": float(se[0] * annualization),
        "slope": float(beta[1]),
        "slope_hac_se": float(se[1]),
    }


def fold_means(allocations: Array, years: npt.NDArray[np.int64]) -> Array:
    """Use each execution-year fold's entire OOS mean: nontradable descriptive counterfactual."""
    if allocations.shape != (len(years), 3):
        raise ValueError("fold labels must align with sleeve allocations")
    output = np.empty_like(allocations)
    for year in np.unique(years):
        mask = years == year
        output[mask] = allocations[mask].mean(axis=0)
    return output


def replay(allocations: Array, sleeves: Array, returns: Array, kappa: float) -> Array:
    """Stitch all saved targets before simulating; preserve drift between execution-year folds."""
    return simulate(
        combine(torch.tensor(allocations), torch.tensor(sleeves)), torch.tensor(returns), kappa
    ).net_returns.numpy()


def decomposition(
    learned: Array, fold_mean: Array, static: Array, rf: Array, annualization: int, lambda_: float
) -> dict[str, float]:
    """Difference full-path metrics; these telescope algebraically, not as causal effects."""
    scores = [paired_estimands(r, rf, annualization, lambda_) for r in (learned, fold_mean, static)]
    return {
        f"{part}_delta_{metric}": float(delta[i])
        for part, delta in (("timing", scores[0] - scores[1]), ("tilt", scores[1] - scores[2]))
        for i, metric in enumerate(("sharpe", "ceq"))
    }


def intensity(allocations: Array, anchors: Array) -> Array:
    """Average L1 sleeve-target distance over the time axis; ignore realized returns."""
    if allocations.shape[-2:] != anchors.shape or anchors.shape[-1] != 3:
        raise ValueError("anchor targets must align")
    return np.asarray(np.abs(allocations - anchors).sum(axis=-1).mean(axis=-1))


def placebo_intensities(anchors: list[Array], lengths: list[int], config: Protocol) -> Array:
    """Regenerate registered innovations in original fold order, then weight weeks equally."""
    if not anchors or len(anchors) != len(lengths) or min(lengths) < 1:
        raise ValueError("positive aligned fold lengths required")
    rng = np.random.default_rng(config.evaluation.placebo.seed)
    total = np.zeros(config.evaluation.placebo.n, dtype=np.float64)
    for anchor, length in zip(anchors, lengths, strict=True):
        a = residual_allocation(
            torch.tensor(anchor),
            torch.tensor(ar1_innovations(length, config, rng)),
            config.models.residual.epsilon,
        ).numpy()
        total += intensity(a, np.broadcast_to(anchor, (length, 3))) * length
    return total / sum(lengths)


def case_moves(allocations: Array) -> dict[str, float | int]:
    """Count simultaneous A increases/C decreases between adjacent weeks within the case year."""
    change = np.diff(allocations, axis=0)
    return {
        "c_to_a_moves": int(((change[:, 0] > 0) & (change[:, 2] < 0)).sum()),
        "mean_A": float(allocations[:, 0].mean()),
        "mean_C": float(allocations[:, 2].mean()),
    }
