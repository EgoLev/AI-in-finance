"""Causal HAR and EWMA variance forecasts."""

from dataclasses import dataclass
from typing import cast

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class HarModel:
    """Fitted pooled HAR coefficients, industry intercepts, and Duan smearing factor."""

    beta: NDArray[np.float64]
    industry_intercept: NDArray[np.float64]
    smearing: float
    floor: float


def fit_har(
    log_rv: NDArray[np.float64],
    har_terms: NDArray[np.float64],
    active: NDArray[np.bool_],
    floor: float,
    min_rows_intercept: int,
) -> HarModel:
    """Fit using only the supplied active training weeks."""
    if (
        log_rv.ndim != 2
        or active.shape != log_rv.shape
        or har_terms.shape != (*log_rv.shape, 3)
        or active.dtype != np.bool_
    ):
        raise ValueError("incompatible training arrays")
    if floor <= 0 or not np.isfinite(floor) or min_rows_intercept < 1 or not active.any():
        raise ValueError("invalid fit parameters or empty training set")
    y = log_rv[active]
    x = har_terms[active]
    if not np.isfinite(y).all() or not np.isfinite(x).all():
        raise ValueError("active training entries must be finite")
    design = np.column_stack((np.ones(y.size), x))
    beta = np.linalg.lstsq(design, y, rcond=None)[0]
    residual = y - design @ beta
    industries = np.nonzero(active)[1]
    counts = np.bincount(industries, minlength=log_rv.shape[1])
    sums = np.bincount(industries, weights=residual, minlength=log_rv.shape[1])
    intercept = np.zeros(log_rv.shape[1], dtype=np.float64)
    eligible = counts >= min_rows_intercept
    intercept[eligible] = sums[eligible] / counts[eligible]
    smearing = float(np.exp(residual - intercept[industries]).mean())
    return HarModel(beta, intercept, smearing, floor)


def har_variance(model: HarModel, har_terms: NDArray[np.float64]) -> NDArray[np.float64]:
    """Forecast from terms available at each decision time."""
    if har_terms.ndim != 3 or har_terms.shape[1:] != (model.industry_intercept.size, 3):
        raise ValueError("incompatible HAR terms")
    return cast(
        NDArray[np.float64],
        np.maximum(
            np.exp(model.beta[0] + har_terms @ model.beta[1:] + model.industry_intercept)
            * model.smearing,
            model.floor,
        ),
    )


def ewma_variance(daily_returns: NDArray[np.float64], decay: float) -> NDArray[np.float64]:
    """Use returns through each day; missing returns carry the previous variance."""
    if daily_returns.ndim != 2 or not 0 <= decay <= 1 or np.isinf(daily_returns).any():
        raise ValueError("invalid returns or decay")
    result = np.full(daily_returns.shape, np.nan, dtype=np.float64)
    previous = np.full(daily_returns.shape[1], np.nan)
    for day, row in enumerate(daily_returns):
        valid = ~np.isnan(row)
        initial = valid & np.isnan(previous)
        update = valid & ~initial
        previous[initial] = row[initial] ** 2
        previous[update] = decay * previous[update] + (1 - decay) * row[update] ** 2
        result[day] = previous
    return result


def weekly_ewma_forecast(
    s2: NDArray[np.float64], decision_days: NDArray[np.int_], valid_lookback: int, horizon_days: int
) -> NDArray[np.float64]:
    """Forecast at decision days after the required nonmissing variance history."""
    if s2.ndim != 2 or valid_lookback < 1 or horizon_days < 1:
        raise ValueError("invalid forecast parameters")
    days = _days(decision_days, len(s2))
    counts = np.cumsum(~np.isnan(s2), axis=0)
    return np.where(counts[days] >= valid_lookback, horizon_days * s2[days], np.nan)


def _days(days: NDArray[np.int_], length: int) -> NDArray[np.int_]:
    if (
        days.ndim != 1
        or not np.issubdtype(days.dtype, np.integer)
        or np.any(days < 0)
        or np.any(days >= length)
    ):
        raise ValueError("invalid day indices")
    return days


def realised_variance(
    daily_returns: NDArray[np.float64],
    exec_day: NDArray[np.int_],
    exit_day: NDArray[np.int_],
    horizon_days: int,
    floor: float,
) -> tuple[NDArray[np.float64], NDArray[np.int_]]:
    """Sum squared returns in (execution, exit]; count missing observations."""
    if (
        daily_returns.ndim != 2
        or horizon_days < 1
        or floor <= 0
        or not np.isfinite(floor)
        or np.isinf(daily_returns).any()
    ):
        raise ValueError("invalid returns or parameters")
    starts = _days(exec_day, len(daily_returns))
    ends = _days(exit_day, len(daily_returns))
    if starts.shape != ends.shape or np.any(ends <= starts):
        raise ValueError("invalid holding windows")
    values = np.empty((len(starts), daily_returns.shape[1]), dtype=np.float64)
    missing = np.empty(values.shape, dtype=np.int_)
    for i, (start, end) in enumerate(zip(starts, ends, strict=True)):
        window = daily_returns[start + 1 : end + 1]
        missing[i] = np.isnan(window).sum(axis=0)
        values[i] = np.maximum(np.nansum(window**2, axis=0) * horizon_days / (end - start), floor)
    return values, missing


def har_terms(
    daily_returns: NDArray[np.float64],
    decision_days: NDArray[np.int_],
    windows: tuple[int, ...],
    floor: float,
) -> NDArray[np.float64]:
    """Compute each trailing window using returns through the decision day."""
    if (
        daily_returns.ndim != 2
        or floor <= 0
        or not np.isfinite(floor)
        or any(k < 1 for k in windows)
        or np.isinf(daily_returns).any()
    ):
        raise ValueError("invalid returns or parameters")
    days = _days(decision_days, len(daily_returns))
    result = np.full((len(days), daily_returns.shape[1], len(windows)), np.nan, dtype=np.float64)
    for i, day in enumerate(days):
        for j, window in enumerate(windows):
            if day + 1 >= window:
                squared = daily_returns[day + 1 - window : day + 1] ** 2
                result[i, :, j] = np.log(np.maximum(np.mean(squared, axis=0), floor))
    return result
