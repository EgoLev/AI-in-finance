"""Fixed signal-to-weight mappings, reading each decision only through its DataView."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pandas as pd

from aatc import ASSETS, SLEEVES
from aatc.config import ACCOUNTING_ATOL, Protocol
from aatc.data.returns import close_to_close
from aatc.data.view import DataView, MarketData

Array = npt.NDArray[np.float64]


def weights_from_signals(momentum: Array, volatility: Array, config: Protocol) -> Array:
    """Map same-close trailing signals to long-only A/B/C targets; no later data is used."""
    if momentum.shape != (len(ASSETS),) or volatility.shape != (len(ASSETS),):
        raise ValueError("signals must follow ASSETS")
    if (
        not np.isfinite(momentum).all()
        or not np.isfinite(volatility).all()
        or (volatility <= 0).any()
    ):
        raise ValueError("finite momentum and strictly positive volatility are required")
    Q = np.zeros((len(SLEEVES), len(ASSETS)), dtype=np.float64)
    shy = ASSETS.index(config.sleeves.a_excess_to)
    eligible_a = np.array([ASSETS.index(ticker) for ticker in config.sleeves.a_eligible])
    active = eligible_a[momentum[eligible_a] > momentum[shy]]
    if len(active):
        inverse = 1 / volatility[active]
        Q[0, active] = np.minimum(inverse / inverse.sum(), config.sleeves.cap)
    # A normalized floating-point sum can exceed one by one ulp; cash cannot be negative.
    Q[0, shy] = max(0.0, 1 - Q[0].sum())
    eligible_b = np.array([ASSETS.index(ticker) for ticker in config.sleeves.b_eligible])
    raw = 1 / volatility[eligible_b]
    weights = np.zeros_like(raw)
    free = np.ones(len(raw), dtype=bool)
    while free.any():
        proposed = (1 - weights.sum()) * raw[free] / raw[free].sum()
        capped = proposed > config.sleeves.cap
        indices = np.flatnonzero(free)
        if not capped.any():
            weights[free] = proposed
            break
        weights[indices[capped]] = config.sleeves.cap
        free[indices[capped]] = False
    Q[1, eligible_b] = weights
    Q[2, ASSETS.index("SPY")] = 1
    if (Q < 0).any() or not np.allclose(Q.sum(1), 1, atol=ACCOUNTING_ATOL, rtol=0):
        raise ValueError("invalid sleeve weights")
    return Q


def sleeve_targets(view: DataView, config: Protocol) -> Array:
    """Use only raw prices/dividends <= decision close and complete trailing windows."""
    momentum, volatility = [], []
    needed = max(config.sleeves.momentum_window, config.sleeves.vol_window)
    for ticker in ASSETS:
        frame = view.history(ticker).iloc[-(needed + 1) :]
        if len(frame) < needed + 1:
            raise ValueError("insufficient sleeve history")
        simple = close_to_close(frame).iloc[1:]
        momentum.append(
            float(np.prod(1 + simple.iloc[-config.sleeves.momentum_window :].to_numpy()) - 1)
        )
        logs = np.log1p(simple.to_numpy(dtype=np.float64))
        volatility.append(float(logs[-config.sleeves.vol_window :].std(ddof=1)))
    return weights_from_signals(np.array(momentum), np.array(volatility), config)


def ready_schedule(market: MarketData, schedule: pd.DataFrame, config: Protocol) -> pd.DataFrame:
    """Keep evaluable decisions with enough past prices; availability never uses future values."""
    needed = max(config.sleeves.momentum_window, config.sleeves.vol_window)
    positions = market.calendar.searchsorted(pd.DatetimeIndex(schedule["decision"]), side="right")
    return schedule.loc[schedule["evaluable"] & (positions > needed)].reset_index(drop=True)


def sleeve_tensor(market: MarketData, decisions: pd.DatetimeIndex, config: Protocol) -> Array:
    """Assemble Q[T,3,4], computing each row exclusively from market.view(until=decision)."""
    if len(decisions) == 0:
        return np.empty((0, len(SLEEVES), len(ASSETS)), dtype=np.float64)
    return np.stack([sleeve_targets(market.view(until=decision), config) for decision in decisions])


def a_equals_b(Q: Array) -> npt.NDArray[np.bool_]:
    """Flag equal decision-close sleeve A/B targets under the pre-specified tolerance."""
    return np.max(np.abs(Q[:, 0] - Q[:, 1]), axis=1) < ACCOUNTING_ATOL
