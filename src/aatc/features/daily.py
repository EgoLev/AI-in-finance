"""Causal daily feature API, with test-first specifications frozen before implementation."""

import numpy as np
import numpy.typing as npt
import pandas as pd

from aatc import ASSETS, SLEEVES
from aatc.config import Protocol
from aatc.data.returns import close_to_close
from aatc.data.view import MarketData
from aatc.schedule import build_schedule
from aatc.strategies.sleeves import sleeve_tensor


def shadow_returns(
    daily_simple_returns: pd.DataFrame, decisions: pd.DatetimeIndex, Q: npt.NDArray[np.float64]
) -> pd.DataFrame:
    """Day t shadow simple return uses the latest decision strictly before t."""
    if Q.shape != (len(decisions), len(SLEEVES), len(ASSETS)):
        raise ValueError("shadow targets must match decision and fixed asset/sleeve dimensions")
    dates = pd.DatetimeIndex(daily_simple_returns.index)
    prior = decisions.searchsorted(dates, side="left") - 1
    values = np.full((len(dates), len(SLEEVES)), np.nan, dtype=np.float64)
    valid = prior >= 0
    values[valid] = (
        Q[prior[valid]] * daily_simple_returns.loc[:, list(ASSETS)].to_numpy()[valid, None, :]
    ).sum(-1)
    return pd.DataFrame(values, index=dates, columns=SLEEVES)


def daily_features(
    market: MarketData, config: Protocol, weekday: int | None = None
) -> pd.DataFrame:
    """Return 35 daily columns using observations <= each row date, retaining warmup NaNs."""
    calendar = market.calendar
    simple = pd.DataFrame({ticker: close_to_close(market.frame(ticker)) for ticker in ASSETS})
    logs = pd.DataFrame(np.log1p(simple.to_numpy()), index=calendar, columns=ASSETS)
    columns: dict[str, pd.Series[float]] = {}
    for ticker in ASSETS:
        series = logs[ticker]
        columns[f"{ticker}_r1"] = series
        for window in config.features.mom_windows:
            columns[f"{ticker}_mom{window}"] = series.rolling(window).sum()
        for window in config.features.vol_windows:
            columns[f"{ticker}_vol{window}"] = series.rolling(window).std(ddof=1) * np.sqrt(
                config.features.annualize_daily
            )
    corr_window = config.features.corr_window
    for first, second in (("SPY", "IEF"), ("SPY", "GLD"), ("IEF", "GLD")):
        columns[f"corr{corr_window}_{first}_{second}"] = (
            logs[first].rolling(corr_window).corr(logs[second])
        )
    rel = config.features.rel_window
    for second in ("IEF", "GLD"):
        columns[f"rel{rel}_SPY_{second}"] = (
            logs["SPY"].rolling(rel).sum() - logs[second].rolling(rel).sum()
        )
    selected_weekday = config.schedule.primary_weekday if weekday is None else weekday
    schedule = build_schedule(calendar, selected_weekday)
    needed = max(config.sleeves.momentum_window, config.sleeves.vol_window)
    decisions = pd.DatetimeIndex(schedule["decision"])
    decisions = decisions[calendar.searchsorted(decisions, side="right") > needed]
    # Shadow targets need no realized exit; the last decision can supply later daily rows.
    Q = sleeve_tensor(market, decisions, config)
    shadow = shadow_returns(simple, decisions, Q)
    for sleeve in SLEEVES:
        shadow_log = np.log1p(shadow[sleeve])
        columns[f"smom{config.features.shadow_mom_window}_{sleeve}"] = shadow_log.rolling(
            config.features.shadow_mom_window
        ).sum()
        log_index = shadow_log.cumsum()
        columns[f"sdd{config.features.shadow_dd_window}_{sleeve}"] = np.expm1(
            log_index - log_index.rolling(config.features.shadow_dd_window).max()
        )
    return pd.DataFrame(columns, index=calendar, dtype="float64")
