"""Build Study 5 decision-time features and subsequent close-to-close outcomes.

Source ZIPs are certified by the preflight, not by this loader.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from aatc.study5 import har
from aatc.study5.config import StudyConfig, require_frozen

_Floats = NDArray[np.float64]
_Ints = NDArray[np.int_]
_Bools = NDArray[np.bool_]


@dataclass(frozen=True)
class Panel:
    """Rows are ordered by decision close. Outcomes cover (exec_day, exit_day]."""

    decision_day: _Ints
    exec_day: _Ints
    exit_day: _Ints
    decision_date: NDArray[np.datetime64]
    year: _Ints
    n_days: _Ints
    industries: tuple[str, ...]
    active: _Bools
    ret: _Floats
    missing_count: _Ints
    rf: _Floats
    mkt: _Floats
    x_asset: _Floats
    x_market_raw: _Floats
    x_macro_raw: _Floats
    har_raw: _Floats
    rv: _Floats
    daily_returns: _Floats
    calendar: NDArray[np.datetime64]


def load_inputs(
    config: StudyConfig, root: str | Path
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read the historical frames, checking all three files against their manifests first.

    Each file is hashed and compared with the `files` entry of the manifest in its own folder
    (French files and the derived macro file) before any file is decoded.
    """
    require_frozen(config)
    base = Path(root)
    industry, market, macro = (
        base / name for name in (config.data.industries, config.data.market, config.data.macro)
    )
    for path in (industry, market, macro):
        try:
            expected = json.loads((path.parent / "manifest.json").read_bytes())["files"][path.name][
                "sha256"
            ]
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise ValueError(f"missing or invalid manifest entry for {path.name}") from error
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != expected:
            raise ValueError(f"sha256 mismatch: {path.name}")
    return pd.read_parquet(industry), pd.read_parquet(market), pd.read_parquet(macro)


def _dates(frame: pd.DataFrame) -> pd.DatetimeIndex:
    """Require one unambiguous chronological observation per timestamp."""
    index = frame.index
    if (
        not isinstance(index, pd.DatetimeIndex)
        or index.hasnans
        or not index.is_unique
        or not index.is_monotonic_increasing
    ):
        raise ValueError("expected a unique, increasing DatetimeIndex")
    return index


def _macro_at(macro: pd.DataFrame, dates: pd.DatetimeIndex, config: StudyConfig) -> _Floats:
    """Look up each macro variable at exact lagged month M - k_v without forward-fill.

    A decision in calendar month M observes variable v only when the exact month-end
    row for M - k_v exists and is finite; missing months, gaps, and dates beyond the
    last macro observation yield NaN.
    """
    index = _dates(macro)
    months = index.to_period("M")
    if not index.is_month_end.all() or not months.is_unique:
        raise ValueError("macro observations must have unique month-end dates")
    month_ids = months.asi8
    decision_months = dates.to_period("M").asi8
    raw = np.full((len(dates), len(config.macro.variables)), np.nan)
    if len(month_ids) == 0:
        return raw
    lags = config.macro.publication_lag_months.model_dump()
    for col, name in enumerate(config.macro.variables):
        values = macro[name].to_numpy(dtype=np.float64)
        target = decision_months - lags[name]
        pos = np.searchsorted(month_ids, target, side="left")
        in_bounds = pos < len(month_ids)
        matched = np.zeros(len(dates), dtype=np.bool_)
        matched[in_bounds] = month_ids[pos[in_bounds]] == target[in_bounds]
        if matched.any():
            vals = values[pos[matched]]
            raw[matched, col] = np.where(np.isfinite(vals), vals, np.nan)
    return raw


def _trailing(values: _Floats, days: _Ints, window: int, *, volatility: bool = False) -> _Floats:
    """Reduce the trailing window ending on each supplied day, inclusive."""
    if window < 1 or (volatility and window < 2):
        raise ValueError("invalid trailing window length")
    out = np.full((len(days), values.shape[1]), np.nan)
    if window > len(values):
        return out
    windows = np.lib.stride_tricks.sliding_window_view(values, window, axis=0)
    rows = np.flatnonzero(days >= window - 1)
    # Bound temporary memory when gathering overlapping industry windows.
    for batch in np.array_split(rows, max(1, (len(rows) + 127) // 128)):
        sample = windows[days[batch] + 1 - window]
        if volatility:
            out[batch] = sample.std(axis=-1, ddof=1)
        else:
            out[batch] = (1 + sample).prod(axis=-1) - 1
    return out


def _asset_features(
    daily: _Floats, decision: _Ints, active: _Bools, config: StudyConfig
) -> _Floats:
    """Rank each trailing feature within the active universe at its decision close."""
    features = config.features
    momentum = features.momentum_long
    raw = [_trailing(daily, decision, window) for window in features.return_windows]
    raw.append(_trailing(daily, decision - momentum.skip, momentum.window - momentum.skip))
    raw.extend(
        _trailing(daily, decision, window, volatility=True)
        for window in features.volatility_windows
    )
    counts = active.sum(axis=1, keepdims=True)
    ranks = []
    for feature in raw:
        rank = (
            pd.DataFrame(np.where(active, feature, np.nan))
            .rank(axis=1, method="average")
            .to_numpy()
        )
        scaled = (rank - 1) / np.maximum(counts - 1, 1) - 0.5
        ranks.append(np.where(active & (counts > 1), scaled, 0.0))
    return np.stack(ranks, axis=-1)


def build_panel_from_frames(
    industries: pd.DataFrame,
    market: pd.DataFrame,
    macro: pd.DataFrame,
    config: StudyConfig,
    *,
    phase: Literal["tuning", "pretest", "test"] | None = None,
) -> Panel:
    """Use data through each ISO week's last close for inputs; settle labels at the next execution.

    Execution is the first trading close after the decision. Filtering out a decision never
    extends its predecessor's holding period. Daily history stays on the original calendar.
    """
    if phase in ("tuning", "pretest"):
        last_year = (
            config.split.tuning.validation_last_year
            if phase == "tuning"
            else config.split.pretest.last_year
        )
        cutoff = pd.Timestamp(year=last_year, month=12, day=31)
        industries = industries.loc[industries.index <= cutoff]
        market = market.loc[market.index <= cutoff]
        macro = macro.loc[macro.index <= cutoff]
    dates = _dates(industries)
    if not dates.equals(_dates(market)):
        raise ValueError("industries and market must share a trading calendar")
    if not industries.columns.is_unique:
        raise ValueError("duplicate industry names")
    daily = industries.to_numpy(dtype=np.float64)
    rf = market["RF"].to_numpy(dtype=np.float64)
    excess = market["Mkt-RF"].to_numpy(dtype=np.float64)
    for name, values in (("RF", rf), ("Mkt-RF", excess)):
        bad = np.flatnonzero(~np.isfinite(values))
        if bad.size:
            raise ValueError(f"non-finite {name} on {dates[bad[0]].date()}")
    mkt = excess + rf
    weeks = dates.to_period("W-SUN").asi8
    # Each transition identifies both a completed week's decision and the next trading day.
    ends = np.flatnonzero(weeks[1:] != weeks[:-1])
    decision = ends[:-1]
    execution = decision + config.calendar.execution_lag_trading_days
    exit_day = ends[1:] + config.calendar.execution_lag_trading_days

    lookback = config.panel.valid_lookback_days
    missing = np.empty((len(dates) + 1, daily.shape[1]), dtype=np.int_)
    missing[0] = 0
    np.cumsum(np.isnan(daily), axis=0, out=missing[1:])
    starts = decision + 1 - lookback
    active = (starts[:, None] >= 0) & (missing[decision + 1] == missing[np.maximum(starts, 0)])
    raw_macro = _macro_at(macro, dates[decision], config)
    years = dates[decision].year
    if len(industries.columns) == config.data.industry_count:
        for period in (config.split.pretest, config.split.test):
            scheduled = (years >= period.first_year) & (years <= period.last_year) & (starts >= 0)
            if phase == "tuning" or (phase == "pretest" and period is config.split.test):
                continue
            if period is config.split.pretest:
                scheduled &= dates[exit_day].year <= period.last_year
            dropped = scheduled & (active.sum(axis=1) != config.data.industry_count)
            if dropped.any():
                day = dates[decision[np.flatnonzero(dropped)[0]]].date()
                raise ValueError(f"S5-4: scheduled week {day} has too few active industries")
    keep = (
        (active.sum(axis=1) >= config.panel.min_active_assets)
        & ~np.isnan(raw_macro).any(axis=1)
        & (dates[decision].year <= config.split.test.last_year)
    )
    if phase == "tuning":
        keep &= dates[exit_day].year <= config.split.tuning.validation_last_year
    elif phase == "pretest":
        keep &= dates[exit_day].year <= config.split.pretest.last_year
    decision, execution, exit_day = decision[keep], execution[keep], exit_day[keep]
    active = active[keep]
    f = config.features.market
    raw_market = np.column_stack(
        (
            _trailing(mkt[:, None], decision, f.return_window),
            _trailing(mkt[:, None], decision, f.volatility_window, volatility=True),
        )
    )
    floor = config.forecaster.variance_floor
    # HAR validates its complete input, so exclude infinities from its input and preserve
    # their effect on the specific rows whose windows contain them below.
    finite_daily = np.where(np.isinf(daily), np.nan, daily)
    terms = har.har_terms(finite_daily, decision, config.features.har_windows, floor)
    rv, missing_count = har.realised_variance(
        finite_daily, execution, exit_day, config.forecaster.horizon_trading_days, floor
    )
    missing_count = np.empty(active.shape, dtype=np.int_)
    ret = np.empty(active.shape, dtype=np.float64)
    weekly_rf = np.empty(len(decision))
    weekly_mkt = np.empty(len(decision))
    for row, (start, end) in enumerate(zip(execution, exit_day, strict=True)):
        holding = slice(start + 1, end + 1)
        missing_count[row] = np.isnan(daily[holding]).sum(axis=0)
        rv[row, np.isinf(daily[holding]).any(axis=0)] = np.inf
        ret[row] = np.where(active[row], np.nanprod(1 + daily[holding], axis=0) - 1, 0)
        weekly_rf[row] = np.prod(1 + rf[holding]) - 1
        weekly_mkt[row] = np.prod(1 + mkt[holding]) - 1

    for period in (config.split.pretest, config.split.test):
        if phase == "tuning" or (phase == "pretest" and period is config.split.test):
            continue
        scheduled = np.asarray(
            (years[keep] >= period.first_year) & (years[keep] <= period.last_year)
        )
        if period is config.split.pretest:
            scheduled &= dates[exit_day].year <= period.last_year
        bad_missing = (
            scheduled[:, None]
            & active
            & (missing_count > 0)
            & (len(industries.columns) == config.data.industry_count)
        )
        if bad_missing.any():
            row = np.nonzero(bad_missing)[0][0]
            raise ValueError(f"S5-4: missing holding return for {dates[decision[row]].date()}")

    if phase is not None:
        bad = active & (~np.isfinite(ret) | ~np.isfinite(rv))
        if bad.any():
            row = np.nonzero(bad)[0][0]
            raise ValueError(f"non-finite holding outcome for {dates[decision[row]].date()}")

    calendar = dates.to_numpy(dtype="datetime64[ns]")
    return Panel(
        decision_day=decision,
        exec_day=execution,
        exit_day=exit_day,
        decision_date=calendar[decision],
        year=dates[decision].year.to_numpy(dtype=np.int_),
        n_days=exit_day - execution,
        industries=tuple(industries.columns),
        active=active,
        ret=ret,
        missing_count=np.where(active, missing_count, 0),
        rf=weekly_rf,
        mkt=weekly_mkt,
        x_asset=_asset_features(daily, decision, active, config),
        x_market_raw=raw_market,
        x_macro_raw=raw_macro[keep],
        har_raw=terms,
        rv=rv,
        daily_returns=daily,
        calendar=calendar,
    )


def build_panel(
    config: StudyConfig,
    root: str | Path,
    *,
    phase: Literal["tuning", "pretest", "test"] | None = None,
) -> Panel:
    """Build decision-close inputs and subsequent holding outcomes from the frozen snapshot."""
    return build_panel_from_frames(*load_inputs(config, root), config, phase=phase)
