"""Embargoed refits and fold-fixed model inputs for Study 5."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray

from aatc.study5.config import StudyConfig
from aatc.study5.panel import Panel

_Ints = NDArray[np.int_]
_Floats = NDArray[np.float64]


@dataclass(frozen=True)
class Fold:
    """Chronological training and evaluation rows, keyed by the first evaluation year."""

    year: int
    train_rows: _Ints
    eval_rows: _Ints


def allowed_rows(
    panel: Panel, first_eval_row: int, embargo_days: int, size_weeks: int | None = None
) -> _Ints:
    """Select past rows settled strictly before the first decision minus its trading-day embargo."""
    if not 0 <= first_eval_row < len(panel.decision_day) or embargo_days < 0:
        raise ValueError("invalid evaluation row or embargo")
    limit = panel.decision_day[first_eval_row] - embargo_days
    rows = np.flatnonzero(panel.exit_day[:first_eval_row] < limit)
    if size_weeks is None:
        return rows
    if size_weeks < 0:
        raise ValueError("size_weeks must be nonnegative")
    return rows[max(0, len(rows) - size_weeks) :]


def make_folds(panel: Panel, config: StudyConfig, phase: str) -> list[Fold]:
    """Embargo each refit; tuning and pretest outcomes must settle within their phase."""
    split = config.split
    if phase == "tuning":
        tuning = split.tuning
        blocks = [(tuning.validation_first_year, tuning.validation_last_year)]
        settlement_year: int | None = tuning.validation_last_year
    elif phase in ("pretest", "test"):
        period = split.pretest if phase == "pretest" else split.test
        blocks = [(year, year) for year in range(period.first_year, period.last_year + 1)]
        settlement_year = period.last_year if phase == "pretest" else None
    else:
        raise ValueError(f"unknown Study 5 phase: {phase}")

    folds = []
    for first, last in blocks:
        eligible = (panel.year >= first) & (panel.year <= last)
        if settlement_year is not None:
            eligible &= panel.calendar[panel.exit_day] < np.datetime64(
                f"{settlement_year + 1}-01-01"
            )
        evaluation = np.flatnonzero(eligible)
        if not evaluation.size:
            raise ValueError(f"{phase} has no evaluation rows in {first}..{last}")
        start = int(evaluation[0])
        train = allowed_rows(panel, start, split.embargo_trading_days)
        train = train[panel.year[train] >= split.first_train_year]
        if phase == "tuning":
            train = train[panel.year[train] <= split.tuning.inner_train_last_year]
        assert np.all(
            panel.exit_day[train] < panel.decision_day[start] - split.embargo_trading_days
        )
        folds.append(Fold(first, train, evaluation))
    return folds


@dataclass(frozen=True)
class FoldStats:
    """Population moments and regime thresholds fitted once on the allowed training rows."""

    market_mean: _Floats
    market_sd: _Floats
    macro_mean: _Floats
    macro_sd: _Floats
    har_mean: _Floats
    har_sd: _Floats
    median_dfy: float
    median_tms: float


def _moments(values: _Floats) -> tuple[_Floats, _Floats]:
    """Compute training moments around a local origin so constant columns have exactly zero sd."""
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("training statistics need finite, nonempty observations")
    centered = values - values[0]
    return values[0] + centered.mean(axis=0), centered.std(axis=0)


def fit_stats(panel: Panel, rows: _Ints) -> FoldStats:
    """Fit on supplied training decisions only; pool HAR observations over their active assets."""
    macro = panel.x_macro_raw[rows]
    market_mean, market_sd = _moments(panel.x_market_raw[rows])
    macro_mean, macro_sd = _moments(macro)
    har_mean, har_sd = _moments(panel.har_raw[rows][panel.active[rows]])
    return FoldStats(
        market_mean,
        market_sd,
        macro_mean,
        macro_sd,
        har_mean,
        har_sd,
        float(np.median(macro[:, 1])),
        float(np.median(macro[:, 0])),
    )


def _standardize(values: _Floats, mean: _Floats, sd: _Floats) -> _Floats:
    """Apply training moments unchanged to every supplied decision."""
    return np.divide(values - mean, sd, out=np.zeros_like(values), where=sd != 0)


def _inputs(
    panel: Panel, rows: _Ints, stats: FoldStats, *, regime: bool, har: bool
) -> torch.Tensor:
    """Assemble features available at each decision with previously fitted moments."""
    assets = panel.x_asset[rows]
    parts = [assets]
    if har:
        parts.append(_standardize(panel.har_raw[rows], stats.har_mean, stats.har_sd))

    market = _standardize(panel.x_market_raw[rows], stats.market_mean, stats.market_sd)
    macro = panel.x_macro_raw[rows]
    if regime:
        high_dfy = (macro[:, 1] > stats.median_dfy) & (stats.macro_sd[1] != 0)
        high_tms = (macro[:, 0] > stats.median_tms) & (stats.macro_sd[0] != 0)
        state = 2 * high_dfy + high_tms
        macro = np.eye(4)[state]
    else:
        macro = _standardize(macro, stats.macro_mean, stats.macro_sd)
    common = np.column_stack((market, macro))
    parts.append(np.broadcast_to(common[:, None, :], (*assets.shape[:2], common.shape[1])))
    values = np.concatenate(parts, axis=-1)
    values[~panel.active[rows]] = 0
    return torch.from_numpy(values)


def alloc_inputs(panel: Panel, rows: _Ints, stats: FoldStats, regime: bool = False) -> torch.Tensor:
    """Allocator inputs at decision close; optionally use the training-median M3 regimes."""
    return _inputs(panel, rows, stats, regime=regime, har=False)


def forecaster_inputs(panel: Panel, rows: _Ints, stats: FoldStats) -> torch.Tensor:
    """Forecaster inputs at decision close with training-standardised HAR terms."""
    return _inputs(panel, rows, stats, regime=False, har=True)


def active_mask(panel: Panel, rows: _Ints) -> torch.Tensor:
    """Return each decision's active set, determined at its close."""
    return torch.from_numpy(panel.active[rows])


def direction_labels(panel: Panel, rows: _Ints) -> torch.Tensor:
    """M4 training labels observed at exit. These outcomes must never be a decision input."""
    active = panel.active[rows]
    returns = panel.ret[rows]
    median = np.nanmedian(np.where(active, returns, np.nan), axis=1, keepdims=True)
    return torch.from_numpy((active & (returns > median)).astype(np.float64))
