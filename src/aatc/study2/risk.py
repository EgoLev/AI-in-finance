"""Draft causal HAR variance-proxy preprocessing; stage 1 uses synthetic inputs only."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

from aatc.features.normalizer import Normalizer

Array = npt.NDArray[np.float64]


@dataclass(frozen=True)
class HarSpec:
    windows: tuple[int, ...]
    horizon: int
    min_rows: int

    def __post_init__(self) -> None:
        if (
            not self.windows
            or min(self.windows) < 1
            or self.horizon < 1
            or self.min_rows < len(self.windows) + 1
        ):
            raise ValueError(
                "HAR needs positive windows/horizon and enough rows for its coefficients"
            )


@dataclass(frozen=True)
class HarFit:
    coefficients: Array
    rows: int
    last_target: pd.Timestamp


def validate_index(index: pd.Index) -> None:
    if (
        not isinstance(index, pd.DatetimeIndex)
        or not index.is_monotonic_increasing
        or not index.is_unique
    ):
        raise ValueError("causal inputs require unique chronological date indices")


def fit_har(log_returns: pd.Series[float], until: pd.Timestamp, spec: HarSpec) -> HarFit:
    """Discard later data first; fit only labels whose entire horizon has settled by until."""
    validate_index(log_returns.index)
    past = log_returns.loc[:until]
    variance = past.to_numpy(dtype=np.float64) ** 2
    if not np.isfinite(variance).all():
        raise ValueError("HAR fitting requires finite historical log returns")
    x, y = [], []
    for t in range(max(spec.windows) - 1, len(past) - spec.horizon):
        x.append([1.0, *[variance[t - w + 1 : t + 1].mean() for w in spec.windows]])
        y.append(variance[t + 1 : t + spec.horizon + 1].sum())
    if len(x) < spec.min_rows:
        raise ValueError("insufficient settled HAR labels")
    coefficients = np.linalg.lstsq(np.asarray(x), np.asarray(y), rcond=None)[0]
    return HarFit(coefficients, len(x), pd.Timestamp(past.index[-1]))


def forecast_har(
    fit: HarFit, log_returns: pd.Series[float], decision: pd.Timestamp, spec: HarSpec
) -> float:
    """Predict from close-known variances only, without future realized targets."""
    if fit.last_target > decision:
        raise ValueError("HAR coefficients include labels settled after this prediction date")
    validate_index(log_returns.index)
    variance = log_returns.loc[:decision].to_numpy(dtype=np.float64) ** 2
    if len(variance) < max(spec.windows):
        raise ValueError("insufficient HAR predictor history")
    predictors = np.array([1.0, *[variance[-w:].mean() for w in spec.windows]])
    return float(np.sqrt(max(float(predictors @ fit.coefficients), 0.0)))


def align_vix(
    quotes: pd.Series[float], calendar: pd.DatetimeIndex, max_stale_sessions: int
) -> pd.Series[float]:
    """Backward align close-known quotes, rejecting ages beyond common-calendar trading sessions."""
    validate_index(quotes.index)
    validate_index(calendar)
    if max_stale_sessions < 0 or quotes.empty:
        raise ValueError("VIX requires a nonempty past quote history")
    positions = quotes.index.searchsorted(calendar, side="right") - 1
    if (positions < 0).any():
        raise ValueError("VIX has no past quote at an input date")
    quote_dates = quotes.index[positions]
    if (quote_dates < calendar[0]).any():
        raise ValueError("provide the full common calendar to bound initial VIX quote age")
    ages = np.arange(len(calendar)) - calendar.searchsorted(quote_dates, side="left")
    if (ages > max_stale_sessions).any():
        raise ValueError("VIX quote too stale")
    values = quotes.to_numpy(dtype=np.float64)[positions]
    if not np.isfinite(values).all():
        raise ValueError("VIX quotes must be finite")
    return pd.Series(values, index=calendar, name="VIX")


@dataclass(frozen=True)
class TrainingInputs:
    fits: dict[str, HarFit]
    normalizer: Normalizer
    features: pd.DataFrame
    normalized: Array


def training_inputs(
    base: pd.DataFrame,
    log_returns: pd.DataFrame,
    vix: pd.Series[float],
    until: pd.Timestamp,
    spec: HarSpec,
    clip: float,
    max_vix_stale_sessions: int,
) -> TrainingInputs:
    """Bound all inputs before fitting; historical training forecasts use settled-prefix OLS."""
    validate_index(base.index)
    validate_index(log_returns.index)
    bounded = log_returns.loc[:until]
    if len(bounded.columns) != 3 or not bounded.index.equals(base.loc[:until].index):
        raise ValueError("base and three risk assets must share the training calendar")
    features = base.loc[:until].copy()
    fits = {}
    first = max(spec.windows) + spec.horizon + spec.min_rows - 2
    for name in bounded.columns:
        series = bounded[name]
        column = "HAR_" + str(name)
        features[column] = np.nan
        for i in range(first, len(bounded)):
            day = pd.Timestamp(bounded.index[i])
            prefix = fit_har(series, day, spec)
            features.loc[day, column] = forecast_har(prefix, series, day, spec)
        fits[str(name)] = fit_har(series, until, spec)
    features["VIX"] = align_vix(
        vix.loc[:until], pd.DatetimeIndex(features.index), max_vix_stale_sessions
    )
    complete = features.dropna()
    normalizer = Normalizer.fit(complete, until, clip)
    normalized = normalizer.transform(complete).to_numpy(dtype=np.float64)
    return TrainingInputs(fits, normalizer, complete, normalized)
