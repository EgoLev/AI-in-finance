"""Study 5: estimate GBM and Heston simulator parameters from SPY and VIX up to 2012-12-31.

This is parameter estimation on development data only (AGENTS.md R3). No neural network is
trained and no network access is made. Both input series are truncated at CUTOFF inside a single
guarded loader *while they are read from disk* (pyarrow row filter on the ``Date`` index), so no
observation dated after CUTOFF is ever materialized. File-level facts for the audit (row count and
last date in the file) come from parquet metadata and row-group statistics only, never from rows.

Timing contract: every estimate uses only observations dated <= 2012-12-31. Returns are SPY daily
close-to-close total returns (``aatc.data.returns.close_to_close``: (Close[t] + Div[t]) /
Close[t-1] - 1, dividends credited on the ex-date), converted to log returns. The Heston variance
proxy for latent spot variance is the forward implied variance v_t = (VIX_t / 100)^2,
with VIX in percent.

Formulas (dt = 1 / 252 per trading-session step, weekends and holidays ignored):

* GBM physical volatility: sigma_hist = std(x, ddof=1) * sqrt(252), x = daily log total return;
  iid-normal SE = sigma_hist / sqrt(2 (n - 1)). Alternative sigma_VIX = mean(VIX) / 100. The GBM
  simulator uses sigma_hist; sigma_VIX is reported as a sensitivity only.
* Heston (Euler, Gaussian quasi-ML with conditional variance xi^2 v_t dt, equivalent to weighted
  least squares): v_{t+1} - v_t = kappa (theta - v_t) dt + xi sqrt(v_t dt) e_t. Dividing by
  sqrt(v_t): y_t = (v_{t+1} - v_t) / sqrt(v_t) = b1 / sqrt(v_t) + b2 sqrt(v_t) + u_t with
  b1 = kappa theta dt, b2 = -kappa dt, Var(u_t) = xi^2 dt. OLS gives kappa = -b2 / dt,
  theta = -b1 / b2, xi = sqrt(s^2 / dt) with s^2 = RSS / (n - 2). SEs: OLS covariance + delta
  method for kappa and theta, xi / sqrt(2 (n - 2)) for xi.
* rho = Pearson corr(e_t, x_{t+1} / sqrt(v_t)), e_t the standardized variance innovation;
  Fisher SE (1 - rho^2) / sqrt(n - 3).
* v0 point = mean(v_t) over the transition origins in the window.
* Uncertainty for every parameter: stationary bootstrap (Politis-Romano 1994, mean block length
  BOOT_MEAN_BLOCK sessions, seed BOOT_SEED, BOOT_DRAWS draws). Resample returns, all VIX levels,
  and transition rows for their respective statistics. The main kappa and theta intervals are
  conditional on kappa > 0.

Measure assumption (stated simplification): the deep-hedging simulators run under a martingale
measure (zero drift, zero rates, zero dividends) with zero variance risk premium (lambda = 0).
The ratio of mean VIX^2 to realized variance is reported for each window.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import subprocess
import sys
from collections.abc import Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import pyarrow.parquet as pq

from aatc.data.returns import close_to_close

LOGGER = logging.getLogger("estimate_sim_params")
FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

# ---- pre-declared constants (all copied into the output JSON) --------------------------------
CUTOFF = date(2012, 12, 31)
TRADING_DAYS_PER_YEAR = 252
DT = 1.0 / TRADING_DAYS_PER_YEAR
WINDOWS: dict[str, tuple[tuple[str, str], ...]] = {
    "full": (("2005-01-01", "2012-12-31"),),
    "calm": (("2005-01-01", "2007-06-30"), ("2010-01-01", "2012-12-31")),
    "crisis": (("2008-01-01", "2009-12-31"),),
}
REGIMES = ("calm", "crisis")
RANGE_MULTIPLIER = 1.25  # kappa, theta, xi, v0 and GBM sigma: [point / m, point * m]
RHO_HALF_WIDTH = 0.1  # rho: [point - h, point + h] ...
RHO_CLIP = (-0.99, -0.1)  # ... clipped to this interval
BOOT_SEED = 12345
BOOT_DRAWS = 1000
BOOT_MEAN_BLOCK = 20  # sessions, about one trading month
BOOT_PERCENTILES = (2.5, 97.5)
EXTREME_RETURN = 0.10
VIX_PERCENT_BOUNDS = (1.0, 200.0)  # plausible VIX levels in percent; decimals would fail
OPTION_SESSIONS = 30
VIX_CALENDAR_DAYS = 30

SPY_PATH = Path("data/snapshot/SPY.parquet")
SPY_MANIFEST = Path("data/snapshot/manifest.json")
VIX_PATH = Path("data/study2/risk/VIX.parquet")
VIX_MANIFEST = Path("data/study2/risk/manifest.json")
OUTPUT = Path("results/study5/estimation.json")


# ---- guarded loading ----------------------------------------------------------------------
def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assert_within_cutoff(index: pd.DatetimeIndex, name: str) -> None:
    """Raise if any row is dated after CUTOFF or the index is not a strictly increasing calendar."""
    if len(index) == 0:
        raise ValueError(f"{name}: no rows on or before {CUTOFF}")
    if index.max() > pd.Timestamp(CUTOFF):
        raise ValueError(f"{name}: row dated {index.max().date()} is after cutoff {CUTOFF}")
    if not index.is_monotonic_increasing or not index.is_unique:
        raise ValueError(f"{name}: dates are not strictly increasing")


def load_guarded(path: Path, columns: Sequence[str], name: str) -> pd.DataFrame:
    """Read only rows dated <= CUTOFF; this is the only function that reads observations.

    Timing contract: the pyarrow filter drops later rows before they are decoded into the frame;
    the result is re-checked by ``assert_within_cutoff``.
    """
    frame = pd.read_parquet(
        path, columns=list(columns), filters=[("Date", "<=", pd.Timestamp(CUTOFF))]
    )
    frame.index = pd.DatetimeIndex(frame.index).normalize()
    assert_within_cutoff(frame.index, name)
    if frame.isna().any().any():
        raise ValueError(f"{name}: missing values on or before cutoff")
    return frame.astype("float64")


def file_metadata(path: Path) -> dict[str, Any]:
    """Row count and date bounds of the whole file from parquet metadata only (no rows read)."""
    parquet = pq.ParquetFile(path)
    position = parquet.schema_arrow.get_field_index("Date")
    lows, highs = [], []
    for group in range(parquet.metadata.num_row_groups):
        stats = parquet.metadata.row_group(group).column(position).statistics
        if stats is None or not stats.has_min_max:
            return {"rows": parquet.metadata.num_rows, "first_date": None, "last_date": None}
        lows.append(pd.Timestamp(stats.min))
        highs.append(pd.Timestamp(stats.max))
    return {
        "rows": parquet.metadata.num_rows,
        "first_date": min(lows).date().isoformat(),
        "last_date": max(highs).date().isoformat(),
    }


def manifest_sha256(manifest: Path, filename: str) -> str:
    record = json.loads(manifest.read_text(encoding="utf-8"))["files"][filename]
    return str(record["sha256"])


# ---- unit handling ----------------------------------------------------------------------------
def vix_percent_to_variance(vix_percent: FloatArray) -> FloatArray:
    """Convert VIX in percent (e.g. 20.0) to annualized variance (0.04); reject decimal input."""
    values = np.asarray(vix_percent, dtype=np.float64)
    low, high = VIX_PERCENT_BOUNDS
    if not np.all(np.isfinite(values)) or values.min() < low or values.max() > high:
        raise ValueError(f"VIX must be in percent within [{low}, {high}]; got decimal or junk")
    return (values / 100.0) ** 2


def spy_log_returns(spy: pd.DataFrame) -> pd.Series:
    """Daily log total return dated t (uses Close[t-1], Close[t], Div[t]); first row dropped."""
    simple = close_to_close(spy).dropna()
    if (simple.abs() >= 1.0).any():
        raise ValueError("SPY simple returns must be decimals with |R| < 1")
    return np.log1p(simple)


# ---- estimators -------------------------------------------------------------------------------
def gbm_fit(x: FloatArray) -> dict[str, float]:
    n = len(x)
    sigma = float(np.std(x, ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR))
    return {"sigma": sigma, "sigma_se_iid": sigma / math.sqrt(2.0 * (n - 1))}


def heston_fit(v_now: FloatArray, v_next: FloatArray, x_next: FloatArray) -> dict[str, float]:
    """Weighted-LS / Gaussian quasi-ML Euler fit of the CIR variance plus return correlation."""
    root = np.sqrt(v_now)
    y = (v_next - v_now) / root
    design = np.column_stack([1.0 / root, root])
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    b1, b2 = float(beta[0]), float(beta[1])
    resid = y - design @ beta
    n = len(y)
    s2 = float(resid @ resid) / (n - 2)
    cov = s2 * np.linalg.inv(design.T @ design)
    kappa = -b2 / DT
    theta = -b1 / b2 if b2 != 0.0 else float("nan")
    grad = np.array([-1.0 / b2, b1 / b2**2]) if b2 != 0.0 else np.array([np.nan, np.nan])
    xi = math.sqrt(s2 / DT)
    shocks = resid / math.sqrt(s2)
    rho = float(np.corrcoef(shocks, x_next / root)[0, 1])
    return {
        "kappa": kappa,
        "kappa_se": math.sqrt(float(cov[1, 1])) / DT,
        "theta": theta,
        "theta_se": math.sqrt(float(grad @ cov @ grad)),
        "xi": xi,
        "xi_se": xi / math.sqrt(2.0 * (n - 2)),
        "rho": rho,
        "rho_se": (1.0 - rho**2) / math.sqrt(n - 3),
        "v0": float(np.mean(v_now)),
        "v0_se_iid": float(np.std(v_now, ddof=1) / math.sqrt(n)),
        "_s2": s2,
        "_r2": 1.0 - float(resid @ resid) / float(((y - y.mean()) ** 2).sum()),
    }


def heston_residuals(v_now: FloatArray, v_next: FloatArray, fit: dict[str, float]) -> FloatArray:
    root = np.sqrt(v_now)
    mean = fit["kappa"] * (fit["theta"] - v_now) * DT
    return np.asarray((v_next - v_now - mean) / (fit["xi"] * root * math.sqrt(DT)))


def moments(e: FloatArray, segment_lengths: Sequence[int]) -> dict[str, float]:
    """Pool residual moments and correlate only adjacent residuals within each segment."""
    c = e - e.mean()
    sd = float(np.sqrt(np.mean(c**2)))
    skew = float(np.mean(c**3) / sd**3)
    kurt = float(np.mean(c**4) / sd**4 - 3.0)
    n = len(e)
    parts = np.split(e, np.cumsum(segment_lengths)[:-1])
    previous = np.concatenate([part[:-1] for part in parts])
    following = np.concatenate([part[1:] for part in parts])
    return {
        "mean": float(e.mean()),
        "std": float(np.std(e, ddof=1)),
        "skewness": skew,
        "excess_kurtosis": kurt,
        "jarque_bera": n / 6.0 * (skew**2 + kurt**2 / 4.0),
        "lag1_autocorr": float(np.corrcoef(previous, following)[0, 1]),
        "lag1_autocorr_squared": float(np.corrcoef(previous**2, following**2)[0, 1]),
    }


def stationary_indices(n: int, rng: np.random.Generator) -> IntArray:
    """Politis-Romano stationary bootstrap: geometric blocks with mean BOOT_MEAN_BLOCK, circular."""
    starts = rng.integers(0, n, size=n)
    restart = rng.random(n) < 1.0 / BOOT_MEAN_BLOCK
    restart[0] = True
    out = np.empty(n, dtype=np.int64)
    for i in range(n):
        out[i] = starts[i] if restart[i] else (out[i - 1] + 1) % n
    return out


def bootstrap(
    x: FloatArray,
    vix: FloatArray,
    v_now: FloatArray,
    v_next: FloatArray,
    x_next: FloatArray,
    draws: int,
) -> dict[str, Any]:
    """Use separate bootstrap indices for returns, VIX levels and paired transitions."""
    seed = np.random.SeedSequence(BOOT_SEED)
    rng = np.random.default_rng(seed)
    # Preserve the sequence of return and transition draws when resampling VIX levels.
    level_rng = np.random.default_rng(seed.spawn(1)[0])
    names = ("sigma_hist", "sigma_vix", "kappa", "theta", "xi", "rho", "v0", "kappa_unconditional")
    samples: dict[str, list[float]] = {name: [] for name in names}
    invalid = 0
    for _ in range(draws):
        ix = stationary_indices(len(x), rng)
        it = stationary_indices(len(v_now), rng)
        iv = stationary_indices(len(vix), level_rng)
        samples["sigma_hist"].append(gbm_fit(x[ix])["sigma"])
        samples["sigma_vix"].append(float(np.mean(vix[iv]) / 100.0))
        fit = heston_fit(v_now[it], v_next[it], x_next[it])
        samples["kappa_unconditional"].append(fit["kappa"])
        samples["xi"].append(fit["xi"])
        samples["rho"].append(fit["rho"])
        samples["v0"].append(fit["v0"])
        if fit["kappa"] > 0.0:
            samples["kappa"].append(fit["kappa"])
            samples["theta"].append(fit["theta"])
        else:
            invalid += 1
    summary: dict[str, Any] = {
        "seed": BOOT_SEED,
        "draws": draws,
        "mean_block_length": BOOT_MEAN_BLOCK,
        "kappa_theta_interval_condition": "kappa > 0",
        "draws_with_nonpositive_kappa_excluded_for_kappa_theta": invalid,
    }
    for name, values in samples.items():
        arr = np.asarray(values, dtype=np.float64)
        low, high = np.percentile(arr, BOOT_PERCENTILES)
        summary[name] = {"sd": float(np.std(arr, ddof=1)), "p2_5": float(low), "p97_5": float(high)}
    return summary


# ---- windows ----------------------------------------------------------------------------------
def segments(index: pd.DatetimeIndex, window: str) -> list[npt.NDArray[np.bool_]]:
    return [
        np.asarray((index >= pd.Timestamp(lo)) & (index <= pd.Timestamp(hi)))
        for lo, hi in WINDOWS[window]
    ]


def window_data(
    x: pd.Series, vix: pd.Series, window: str
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray, list[int], dict[str, Any]]:
    """Returns in the window, VIX levels, and Heston transitions (t, t+1) inside one segment."""
    xs, levels, now, nxt, ret = [], [], [], [], []
    bounds = []
    for mask in segments(x.index, window):
        xs.append(x.to_numpy()[mask])
    for mask in segments(vix.index, window):
        part = vix[mask]
        bounds.append((part.index[0].date().isoformat(), part.index[-1].date().isoformat()))
        levels.append(part.to_numpy())
        returns = x.reindex(part.index).to_numpy()
        now.append(part.to_numpy()[:-1])
        nxt.append(part.to_numpy()[1:])
        ret.append(returns[1:])
    v_now = vix_percent_to_variance(np.concatenate(now))
    v_next = vix_percent_to_variance(np.concatenate(nxt))
    x_next = np.concatenate(ret)
    if np.isnan(x_next).any():
        raise ValueError("SPY return missing for a VIX transition")
    info = {
        "declared": [list(pair) for pair in WINDOWS[window]],
        "used_segments": [list(pair) for pair in bounds],
        "spy_return_rows": int(sum(len(a) for a in xs)),
        "vix_rows": int(sum(len(a) for a in levels)),
        "heston_transitions": len(v_now),
    }
    transition_lengths = [len(part) for part in now]
    return (
        np.concatenate(xs),
        np.concatenate(levels),
        v_now,
        v_next,
        x_next,
        transition_lengths,
        info,
    )


def estimate_window(x: pd.Series, vix: pd.Series, window: str, draws: int) -> dict[str, Any]:
    xs, levels, v_now, v_next, x_next, transition_lengths, info = window_data(x, vix, window)
    gbm = gbm_fit(xs)
    fit = heston_fit(v_now, v_next, x_next)
    resid = heston_residuals(v_now, v_next, fit)
    feller_lhs = 2.0 * fit["kappa"] * fit["theta"]
    realized_var = float(np.mean(xs**2) * TRADING_DAYS_PER_YEAR)
    mean_vix_var = float(np.mean(vix_percent_to_variance(levels)))
    heston = {k: v for k, v in fit.items() if not k.startswith("_")}
    return {
        "window": info,
        "gbm": {
            "sigma_hist": gbm["sigma"],
            "sigma_hist_se_iid": gbm["sigma_se_iid"],
            "sigma_vix": float(np.mean(levels) / 100.0),
            "sigma_vix_se_iid_naive": float(
                np.std(levels, ddof=1) / 100.0 / math.sqrt(len(levels))
            ),
            "used_for_simulator": "sigma_hist",
        },
        "heston": heston,
        "diagnostics": {
            "feller_2kappa_theta": feller_lhs,
            "xi_squared": fit["xi"] ** 2,
            "feller_satisfied": bool(feller_lhs >= fit["xi"] ** 2),
            "feller_ratio": feller_lhs / fit["xi"] ** 2,
            "half_life_years": math.log(2.0) / fit["kappa"] if fit["kappa"] > 0 else None,
            "half_life_sessions": (
                math.log(2.0) / fit["kappa"] * TRADING_DAYS_PER_YEAR if fit["kappa"] > 0 else None
            ),
            "regression_r2": fit["_r2"],
            "standardized_variance_residuals": moments(resid, transition_lengths),
            "corr_raw_dv_vs_return": float(np.corrcoef(v_next - v_now, x_next)[0, 1]),
            "mean_vix_squared_variance": mean_vix_var,
            "realized_variance_annualized": realized_var,
            "variance_premium_ratio_vix2_over_realized": mean_vix_var / realized_var,
            "v_min": float(v_now.min()),
            "v_max": float(v_now.max()),
        },
        "bootstrap": bootstrap(xs, levels, v_now, v_next, x_next, draws),
    }


def multiplicative_range(point: float) -> list[float]:
    return [point / RANGE_MULTIPLIER, point * RANGE_MULTIPLIER]


def rho_range(point: float) -> list[float]:
    lo, hi = RHO_CLIP
    return [min(max(point - RHO_HALF_WIDTH, lo), hi), min(max(point + RHO_HALF_WIDTH, lo), hi)]


def regime_ranges(result: dict[str, Any]) -> dict[str, list[float]]:
    heston = result["heston"]
    return {
        "gbm_sigma": multiplicative_range(result["gbm"]["sigma_hist"]),
        "kappa": multiplicative_range(heston["kappa"]),
        "theta": multiplicative_range(heston["theta"]),
        "xi": multiplicative_range(heston["xi"]),
        "rho": rho_range(heston["rho"]),
        "v0": multiplicative_range(heston["v0"]),
    }


# ---- audit (used window only; file-level facts from metadata) -----------------------------
def runs_of_equal(series: pd.Series) -> dict[str, Any]:
    values = series.to_numpy()
    same = values[1:] == values[:-1]
    longest = current = 0
    for flag in same:
        current = current + 1 if flag else 0
        longest = max(longest, current)
    return {
        "days_equal_to_previous": int(same.sum()),
        "longest_run_extra_days": int(longest),
        "dates": [d.date().isoformat() for d in series.index[1:][same]],
    }


def audit(spy: pd.DataFrame, vix: pd.DataFrame, x: pd.Series) -> dict[str, Any]:
    idx = spy.index
    simple = close_to_close(spy).dropna()
    extremes = simple[simple.abs() > EXTREME_RETURN]
    gaps = pd.Series(idx[1:] - idx[:-1], index=idx[1:]).dt.days
    long_gaps = gaps[gaps > 4]
    sessions_in_30cd = [
        int(((idx > d) & (idx <= d + pd.Timedelta(days=VIX_CALENDAR_DAYS))).sum())
        for d in idx[idx <= idx[-1] - pd.Timedelta(days=VIX_CALENDAR_DAYS)]
    ]
    span_30s = (idx[OPTION_SESSIONS:] - idx[:-OPTION_SESSIONS]).days
    vix_close = vix["Close"]
    adj = spy["Adj Close"].pct_change().dropna()
    divs = spy["Dividends"][spy["Dividends"] > 0]
    return {
        "used_rows": {"spy": len(spy), "vix": len(vix)},
        "used_first_last": {
            "spy": [idx[0].date().isoformat(), idx[-1].date().isoformat()],
            "vix": [vix.index[0].date().isoformat(), vix.index[-1].date().isoformat()],
        },
        "calendar": {
            "dates_spy_only": [d.date().isoformat() for d in idx.difference(vix.index)],
            "dates_vix_only": [d.date().isoformat() for d in vix.index.difference(idx)],
            "common_sessions": len(idx.intersection(vix.index)),
            "gaps_over_4_calendar_days": {
                d.date().isoformat(): int(g) for d, g in long_gaps.items()
            },
        },
        "stale_values": {
            "spy_close": runs_of_equal(spy["Close"]),
            "vix_close": runs_of_equal(vix_close),
        },
        "spy_returns": {
            "log_return_rows": len(x),
            "extreme_abs_simple_return_gt_10pct": {
                d.date().isoformat(): float(r) for d, r in extremes.items()
            },
            "min": [simple.idxmin().date().isoformat(), float(simple.min())],
            "max": [simple.idxmax().date().isoformat(), float(simple.max())],
            "max_abs_diff_vs_adj_close_pct_change": float(
                (simple - adj.reindex(simple.index)).abs().max()
            ),
        },
        "dividends": {
            "ex_dates": len(divs),
            "sum_usd": float(divs.sum()),
            "first": divs.index[0].date().isoformat(),
            "last": divs.index[-1].date().isoformat(),
        },
        "vix": {
            "min": [vix_close.idxmin().date().isoformat(), float(vix_close.min())],
            "max": [vix_close.idxmax().date().isoformat(), float(vix_close.max())],
            "mean": float(vix_close.mean()),
            "median": float(vix_close.median()),
            "units": "percent (VIX 20.0 = 20% annualized vol); variance proxy (VIX/100)^2",
        },
        "horizon_overlap": {
            "sessions_in_30_calendar_days": {
                "mean": float(np.mean(sessions_in_30cd)),
                "min": int(min(sessions_in_30cd)),
                "max": int(max(sessions_in_30cd)),
            },
            "calendar_days_spanned_by_30_sessions": {
                "mean": float(np.mean(span_30s)),
                "min": int(span_30s.min()),
                "max": int(span_30s.max()),
            },
        },
    }


# ---- driver -----------------------------------------------------------------------------------
def estimate(spy_path: Path, vix_path: Path, draws: int = BOOT_DRAWS) -> dict[str, Any]:
    """All estimates and audit facts; depends only on rows dated <= CUTOFF."""
    spy = load_guarded(spy_path, ("Close", "Dividends", "Adj Close"), "SPY")
    vix = load_guarded(vix_path, ("Close",), "VIX")
    vix_percent_to_variance(vix["Close"].to_numpy())  # unit check on the whole used window
    if not spy.index.equals(vix.index):
        # Transitions pair v_t, v_{t+1} with the SPY return over (t, t+1]; needs one calendar.
        raise ValueError("SPY and VIX calendars differ on or before the cutoff")
    x = spy_log_returns(spy)
    windows = {name: estimate_window(x, vix["Close"], name, draws) for name in WINDOWS}
    return {
        "cutoff": CUTOFF.isoformat(),
        "cutoff_assertion": {
            "max_spy_date_used": spy.index.max().date().isoformat(),
            "max_vix_date_used": vix.index.max().date().isoformat(),
            "all_used_dates_le_cutoff": bool(
                spy.index.max() <= pd.Timestamp(CUTOFF) and vix.index.max() <= pd.Timestamp(CUTOFF)
            ),
        },
        "windows": windows,
        "ranges": {regime: regime_ranges(windows[regime]) for regime in REGIMES},
        "audit": audit(spy, vix, x),
    }


def constants() -> dict[str, Any]:
    return {
        "trading_days_per_year": TRADING_DAYS_PER_YEAR,
        "dt": DT,
        "windows": {k: [list(p) for p in v] for k, v in WINDOWS.items()},
        "range_multiplier": RANGE_MULTIPLIER,
        "rho_half_width": RHO_HALF_WIDTH,
        "rho_clip": list(RHO_CLIP),
        "bootstrap": {
            "method": "stationary (Politis-Romano), circular",
            "seed": BOOT_SEED,
            "draws": BOOT_DRAWS,
            "mean_block_length": BOOT_MEAN_BLOCK,
            "percentiles": list(BOOT_PERCENTILES),
        },
        "extreme_return_threshold": EXTREME_RETURN,
        "measure": (
            "simulate under a martingale: zero drift, zero rates, zero dividends, and zero "
            "variance risk premium (lambda = 0). Use VIX^2 (forward implied variance) as a "
            "proxy for latent spot variance."
        ),
    }


def git_state() -> dict[str, Any]:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
    return {"head": head, "dirty": dirty}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--spy", type=Path, default=SPY_PATH)
    parser.add_argument("--vix", type=Path, default=VIX_PATH)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--force", action="store_true", help="overwrite an existing output")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.out.exists() and not args.force:
        LOGGER.error("%s exists; pass --force to overwrite", args.out)
        return 2
    hashes = {"spy": sha256(args.spy), "vix": sha256(args.vix)}
    # The project files are checked against their manifests (as load_snapshot does).
    checks = (("spy", args.spy, SPY_PATH, SPY_MANIFEST), ("vix", args.vix, VIX_PATH, VIX_MANIFEST))
    for key, path, default, manifest in checks:
        if path == default and manifest_sha256(manifest, path.name) != hashes[key]:
            raise ValueError(f"{path}: sha256 does not match {manifest}")
    result = estimate(args.spy, args.vix)
    output = {
        "study": "study5",
        "purpose": "GBM/Heston simulator parameters for deep hedging; development data only",
        "created_utc": datetime.now(UTC).isoformat(),
        "script": "scripts/study45_data/estimate_sim_params.py",
        "git": git_state(),
        "inputs": {
            key: {
                "path": str(path).replace("\\", "/"),
                "sha256": hashes[key],
                "file_metadata": file_metadata(path),
            }
            for key, path in (("spy", args.spy), ("vix", args.vix))
        },
        "constants": constants(),
        **result,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8", newline="\n")
    LOGGER.info("wrote %s", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
