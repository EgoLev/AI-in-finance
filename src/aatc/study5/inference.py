"""Paired inference for chronological weekly returns."""

import math
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from aatc.evaluation.inference import stationary_indices
from aatc.study2.forecast_evaluation import dm_test
from aatc.study2.forecast_evaluation import holm as _holm

Array = npt.NDArray[np.float64]


def bootstrap_indices(
    periods: int, draws: int, mean_block: float, seed: int
) -> npt.NDArray[np.int64]:
    """Draw circular blocks from a chronological path."""
    return stationary_indices(periods, draws, mean_block, seed)


def ceq_np(r: Array, lam: float, annualization: float) -> Array:
    """Compute CEQ over the last (chronological) axis."""
    return annualization * (np.mean(r, axis=-1) - lam * np.var(r, axis=-1, ddof=1))


def sharpe_np(r: Array, rf: Array, annualization: float) -> Array:
    """Compute Sharpe over the last axis of aligned returns and risk-free rates."""
    x = r - rf
    return np.mean(x, axis=-1) / np.std(x, axis=-1, ddof=1) * math.sqrt(annualization)


def paired_ceq_delta_draws(
    r_a: Array, r_b: Array, indices: npt.NDArray[np.int64], lam: float, annualization: float
) -> Array:
    """Resample aligned return paths using identical chronological indices."""
    return ceq_np(r_a[indices], lam, annualization) - ceq_np(r_b[indices], lam, annualization)


def _require_finite_draws(draws: Array) -> None:
    if draws.size == 0:
        raise ValueError("bootstrap draws must be non-empty")
    if not np.all(np.isfinite(draws)):
        raise ValueError("bootstrap draws contain non-finite values")


def percentile_p_le(draws: Array) -> float:
    """One-sided percentile bootstrap p-value for draws <= 0."""
    _require_finite_draws(draws)
    return float((1 + np.count_nonzero(draws <= 0)) / (draws.size + 1))


def percentile_p_ge(draws: Array) -> float:
    """One-sided percentile bootstrap p-value for draws >= 0."""
    _require_finite_draws(draws)
    return float((1 + np.count_nonzero(draws >= 0)) / (draws.size + 1))


def yearly_slope(delta: Array, log2_years: Array) -> float:
    """Fit a slope across training sizes for one test year."""
    x = log2_years - log2_years.mean()
    return float(x @ (delta - delta.mean()) / (x @ x))


def learning_curve_statistic(
    year_ids: npt.NDArray[np.int64],
    loss_by_size: Array,
    benchmark_loss: Array,
    years_by_year_size: Array,
    lam: float,
    annualization: float,
) -> float:
    """Average yearly slopes using only returns belonging to each test year."""
    slopes = []
    for i, year in enumerate(np.unique(year_ids)):
        mask = year_ids == year
        delta = -ceq_np(loss_by_size[:, mask], lam, annualization) + ceq_np(
            benchmark_loss[mask], lam, annualization
        )
        slopes.append(yearly_slope(delta, years_by_year_size[i]))
    return float(np.mean(slopes))


def learning_curve_bootstrap(
    year_ids: npt.NDArray[np.int64],
    loss_by_size: Array,
    benchmark_loss: Array,
    years_by_year_size: Array,
    draws: int,
    mean_block: float,
    seed: int,
    lam: float,
    annualization: float,
) -> tuple[float, Array]:
    """Resample paired weeks independently within each test year."""
    statistic = learning_curve_statistic(
        year_ids, loss_by_size, benchmark_loss, years_by_year_size, lam, annualization
    )
    slopes = np.empty((len(np.unique(year_ids)), draws))
    for i, year in enumerate(np.unique(year_ids)):
        mask = year_ids == year
        idx = bootstrap_indices(int(mask.sum()), draws, mean_block, seed + int(year))
        delta = -ceq_np(loss_by_size[:, mask][:, idx], lam, annualization) + ceq_np(
            benchmark_loss[mask][idx], lam, annualization
        )
        x = years_by_year_size[i] - years_by_year_size[i].mean()
        slopes[i] = x @ delta / (x @ x)
    return statistic, slopes.mean(axis=0)


def holm(p_values: Sequence[float]) -> list[float]:
    """Compute Holm step-down adjusted p-values for a sequence of raw p-values."""
    return _holm(list(p_values))


def holm_with_untestable(
    p_values: Sequence[float], testable: Sequence[bool], untestable_p: float = 1.0
) -> list[float]:
    """Apply Holm step-down adjustment assigning p = untestable_p to excluded tests."""
    if len(p_values) != len(testable):
        raise ValueError("p-values and testability must align")
    return holm([p if ok else untestable_p for p, ok in zip(p_values, testable, strict=True)])


def dm_one_sided(d: Array, lag: int, untestable_p: float = 1.0) -> dict[str, float]:
    """Test the mean of chronological loss differences using Bartlett HAC."""
    result = dm_test(d, lag)
    mean, se = result["mean_loss_difference"], result["HAC_SE"]
    t = mean / se if se else math.nan
    return {
        "mean": mean,
        "hac_se": se,
        "t": t,
        "p": math.erfc(t / math.sqrt(2)) / 2 if se else untestable_p,
    }


def r2_oos_log_variance(y: Array, yhat_net: Array, yhat_har: Array) -> float:
    """Compare aligned out-of-sample log-variance forecasts."""
    return float(1 - np.sum((y - yhat_net) ** 2) / np.sum((y - yhat_har) ** 2))
