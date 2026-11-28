"""Synthetic daily industry panels for the Study 5 controls (PROTOCOL section 10).

Calendar: `days_per_week` (5) days per week, no holidays. Week `w` has days `5w .. 5w+4`; the
decision day is `D_w = 5w+4`, the execution day `E_w = 5w+5` and the holding window the days
`5w+6 .. 5w+10`. Every draw is made in the fixed order of the protocol; the datasets of one
replicate share the draws.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace
from typing import Literal, get_args

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from aatc.study5.config import StudyConfig
from aatc.study5.panel import Panel, build_panel_from_frames

_Floats = NDArray[np.float64]

Kind = Literal["noise", "planted_alloc", "planted_var"]
KINDS: tuple[str, ...] = get_args(Kind)
START_DATE = "2000-01-03"
_NOT_ROW_ALIGNED = frozenset({"industries", "daily_returns", "calendar"})


@dataclass(frozen=True)
class Shocks:
    """The random draws of one replicate, in the order of PROTOCOL section 10."""

    eps: _Floats
    eta: _Floats
    a0: _Floats
    nu: _Floats
    u0: float


@dataclass(frozen=True, eq=False)
class SyntheticData:
    """One synthetic dataset. `u`, `log_variance` and `drift` are indexed by week `w`."""

    kind: str
    replicate: int
    industries: pd.DataFrame
    market: pd.DataFrame
    macro: pd.DataFrame
    u: _Floats
    eps: _Floats
    log_variance: _Floats
    drift: _Floats


def _check(kind: str, replicate: int) -> None:
    if kind not in KINDS:
        raise ValueError(f"unknown synthetic dataset: {kind}")
    if replicate < 0:
        raise ValueError("replicate must be nonnegative")


def n_weeks_and_days(config: StudyConfig) -> tuple[int, int]:
    """Generated weeks `warmup + weeks + 2` and days `5 * (warmup + weeks) + 11`."""
    gen = config.controls.generator
    base = gen.warmup_weeks + config.controls.weeks
    return base + 2, gen.days_per_week * base + 2 * gen.days_per_week + 1


def draw_shocks(replicate: int, config: StudyConfig) -> Shocks:
    """Draw eps, then eta and a0, then nu and u0 from `default_rng(seed_start + replicate)`."""
    if replicate < 0:
        raise ValueError("replicate must be nonnegative")
    n_weeks, n_days = n_weeks_and_days(config)
    assets = config.controls.assets
    rng = np.random.default_rng(config.controls.seed_start + replicate)
    eps = rng.standard_normal((n_days, assets))
    eta = rng.standard_normal((n_weeks, assets))
    a0 = rng.standard_normal(assets)
    nu = rng.standard_normal(n_weeks)
    u0 = float(rng.standard_normal())
    return Shocks(eps, eta, a0, nu, u0)


def planted_drift(prefix: _Floats, config: StudyConfig) -> _Floats:
    """Weekly drift of the next holding window from daily returns timestamped <= D_w.

    `prefix` holds the daily returns up to and including the decision day. The z-score (ddof 0, over
    the industries) of the 21-day cumulative return `prod(1 + r) - 1` (the formula of the panel
    features) scales the drift; it is 0 while the window is undefined or has no dispersion.
    """
    gen = config.controls.generator
    window = config.features.return_windows[1]
    assets = prefix.shape[1]
    if len(prefix) < window:
        return np.zeros(assets)
    cumulative = (1 + prefix[-window:].T).prod(axis=-1) - 1
    sd = float(cumulative.std())
    if sd == 0.0:
        return np.zeros(assets)
    z = (cumulative - cumulative.mean()) / sd
    return gen.planted_ic * gen.daily_vol * math.sqrt(gen.days_per_week) * z


def generate(kind: str, shocks: Shocks, config: StudyConfig, replicate: int = 0) -> SyntheticData:
    """Build one dataset from supplied draws, week by week for the planted allocator drift."""
    _check(kind, replicate)
    gen = config.controls.generator
    dpw = gen.days_per_week
    phi, s, rho, share = (
        gen.vol_persistence,
        gen.vol_innovation_sd,
        gen.macro_driver_persistence,
        gen.planted_variance_share,
    )
    n_weeks, assets = shocks.eta.shape
    n_days = shocks.eps.shape[0]
    a = np.empty((n_weeks, assets))
    a[0] = shocks.a0 * s / math.sqrt(1 - phi**2)
    u = np.empty(n_weeks)
    u[0] = shocks.u0
    for w in range(1, n_weeks):
        a[w] = phi * a[w - 1] + s * shocks.eta[w]
        u[w] = rho * u[w - 1] + math.sqrt(1 - rho**2) * shocks.nu[w]
    gain = math.sqrt(share / (1 - share) * s**2 / (1 - phi**2))
    b = a + gain * u[:, None] if kind == "planted_var" else np.zeros((n_weeks, assets))
    sigma_week = gen.daily_vol * np.exp(b / 2)

    day_week = np.maximum((np.arange(n_days) - dpw - 1) // dpw, 0)
    ret = sigma_week[day_week] * shocks.eps
    drift = np.zeros((n_weeks, assets))
    if kind == "planted_alloc":
        for w in range(n_weeks):
            first = dpw * w + dpw + 1
            if first >= n_days:
                break
            drift[w] = planted_drift(ret[: first - 1], config)
            ret[first : first + dpw] += drift[w] / dpw

    index = pd.bdate_range(START_DATE, periods=n_days)
    industries = pd.DataFrame(ret, index=index, columns=[f"S{i:02d}" for i in range(assets)])
    market = pd.DataFrame({"Mkt-RF": ret.mean(axis=1), "RF": 0.0}, index=index)
    lags = config.macro.publication_lag_months.model_dump()
    first_month = (index[0] - pd.DateOffset(months=max(lags.values()) + 1)) + pd.offsets.MonthEnd(0)
    months = pd.date_range(first_month, index[-1] + pd.offsets.MonthEnd(0), freq="ME")
    macro = pd.DataFrame(0.0, index=months, columns=list(config.macro.variables))
    return SyntheticData(kind, replicate, industries, market, macro, u, shocks.eps, b, drift)


def make_dataset(kind: str, replicate: int, config: StudyConfig) -> SyntheticData:
    """One of the three datasets of replicate `k`, seed `controls.seed_start + k`."""
    _check(kind, replicate)
    return generate(kind, draw_shocks(replicate, config), config, replicate)


def build_synthetic_panel(data: SyntheticData, config: StudyConfig) -> Panel:
    """Run the real panel builder; the `dfy` slot holds u[w] (lag 0) for `planted_var`, else 0.

    The warm-up weeks are dropped; exactly `controls.weeks` decision weeks remain. Frozen files are
    not changed: a copy of the configuration lowers `panel.min_active_assets` to at most the
    industry count and lifts `split.test.last_year` so that no synthetic week is dropped.
    """
    gen = config.controls.generator
    dpw = gen.days_per_week
    panel_cfg = config.panel.model_copy(
        update={"min_active_assets": min(config.panel.min_active_assets, config.controls.assets)}
    )
    last_year = max(config.split.test.last_year, int(data.industries.index[-1].year))
    split_cfg = config.split.model_copy(
        update={"test": config.split.test.model_copy(update={"last_year": last_year})}
    )
    built = build_panel_from_frames(
        data.industries,
        data.market,
        data.macro,
        config.model_copy(update={"panel": panel_cfg, "split": split_cfg}),
    )
    week = (built.decision_day + 1) // dpw - 1
    if not np.array_equal(built.decision_day, dpw * week + dpw - 1):
        raise ValueError("synthetic calendar is inconsistent with the decision weeks")
    keep = np.flatnonzero(
        (week >= gen.warmup_weeks) & (week < gen.warmup_weeks + config.controls.weeks)
    )
    if len(keep) != config.controls.weeks:
        raise ValueError("synthetic panel does not hold the requested decision weeks")
    changes = {
        f.name: getattr(built, f.name)[keep]
        for f in fields(built)
        if f.name not in _NOT_ROW_ALIGNED
    }
    macro = np.zeros((len(keep), len(config.macro.variables)))
    if data.kind == "planted_var":
        macro[:, config.macro.variables.index("dfy")] = data.u[week[keep]]
    changes["x_macro_raw"] = macro
    return replace(built, **changes)
