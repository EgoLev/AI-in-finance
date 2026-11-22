"""Metrics of fixed, realized weekly paths; no fitting or parameter selection."""

from __future__ import annotations

import logging
import math

import numpy as np
import numpy.typing as npt

from aatc.config import CALENDAR_DAYS_PER_YEAR

Array = npt.NDArray[np.float64]
LOGGER = logging.getLogger(__name__)


def ratio(numerator: float, denominator: float, name: str) -> float:
    """Return NaN, with a warning, when an evaluated metric has zero dispersion."""
    if denominator == 0:
        LOGGER.warning("%s undefined: zero dispersion", name)
        return math.nan
    return numerator / denominator


def paired_estimands(r: Array, rf: Array, annualization: int, lambda_: float) -> Array:
    """Score realized paths on the last axis, including paired bootstrap resamples of rf."""
    excess = r - rf
    std = excess.std(axis=-1, ddof=1)
    sharpe = np.divide(
        excess.mean(axis=-1), std, out=np.full_like(std, np.nan), where=std != 0
    ) * math.sqrt(annualization)
    ceq = annualization * (r.mean(axis=-1) - lambda_ * r.var(axis=-1, ddof=1))
    return np.stack([sharpe, ceq], axis=-1)


def path_metrics(
    r: Array,
    rf: Array,
    turnover: Array,
    costs: Array,
    *,
    annualization: int,
    lambda_: float,
    calendar_days: float,
) -> dict[str, float]:
    """Score a complete execution-to-final-exit path, including initial wealth in drawdown."""
    if r.ndim != 1 or len(r) < 2 or any(a.shape != r.shape for a in (rf, turnover, costs)):
        raise ValueError("metrics require matching one-dimensional paths with at least two periods")
    if not all(np.isfinite(a).all() for a in (r, rf, turnover, costs)) or (r <= -1).any():
        raise ValueError("metrics require finite returns above -100%")
    if calendar_days <= 0:
        raise ValueError("calendar span must be positive")
    excess = r - rf
    wealth = np.concatenate([[1.0], (1 + r).cumprod()])
    downside = float(np.sqrt(np.minimum(excess, 0).dot(np.minimum(excess, 0)) / len(r)))
    estimands = paired_estimands(r, rf, annualization, lambda_)
    if excess.std(ddof=1) == 0:
        LOGGER.warning("Sharpe undefined: zero dispersion")
    return {
        "sharpe": float(estimands[0]),
        "ceq": float(estimands[1]),
        "cagr": float(wealth[-1] ** (CALENDAR_DAYS_PER_YEAR / calendar_days) - 1),
        "volatility": float(r.std(ddof=1) * math.sqrt(annualization)),
        "max_drawdown": float(np.max(1 - wealth / np.maximum.accumulate(wealth))),
        "sortino": ratio(float(excess.mean()) * math.sqrt(annualization), downside, "Sortino"),
        "mean_turnover": float(turnover.mean()),
        "total_costs": float(costs.sum()),
        "final_wealth": float(wealth[-1]),
    }
