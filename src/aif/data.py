"""Frozen daily returns, weekly decision dates and signal-close features."""

from dataclasses import dataclass
from hashlib import file_digest
from io import StringIO, TextIOWrapper
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import yaml


_ROOT = Path(__file__).resolve().parents[2]


def load_protocol(path: str | Path = "configs/protocol.yaml") -> dict:
    """Load a protocol file relative to the project root."""
    with (_ROOT / path).open(encoding="utf-8") as source:
        return yaml.safe_load(source)


_PROTOCOL = load_protocol()
_DATA = _PROTOCOL["data"]
ZIP_SHA256 = _DATA["sha256"]
_WEEK = _PROTOCOL["calendar"]["week"]


def load_daily(*, final: bool = False, start: str | None = None,
               root: str | Path | None = None, indicative_2026: bool = False,
               protocol: dict | None = None) -> pd.DataFrame:
    """Read the verified value-weighted table, admitting test rows only on opt-in."""
    config = _DATA if protocol is None else protocol["data"]
    boundary = pd.Timestamp(config["test_end" if final is True else "development_end"])
    if boundary > pd.Timestamp("2025-12-31"):
        if not indicative_2026 or final is not True or boundary > pd.Timestamp("2026-09-30"):
            raise ValueError("Post-2025 data requires the explicit indicative T26 evaluation")
    source = Path(root or _ROOT) / config["zip"]
    expected = ZIP_SHA256 if protocol is None else config["sha256"]
    with source.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError("ZIP SHA-256 differs from the frozen protocol")
    lower = pd.Timestamp(start or config["warmup_start"]).strftime("%Y%m%d")
    upper = boundary.strftime("%Y%m%d")
    with ZipFile(source) as archive, archive.open(archive.namelist()[0]) as member:
        lines = TextIOWrapper(member, encoding="ascii")
        for line in lines:
            if line.rstrip("\r\n") == config["table_header"]:
                break
        else:
            raise ValueError("Daily value-weighted table missing")
        header = next(lines)
        names = [name.strip() for name in header.strip().split(",")[1:]]
        if not all(names) or len(names) != len(set(names)) or not names:
            raise ValueError("Invalid industry names")
        selected = StringIO()
        selected.write(header)
        for line in lines:
            if not line.strip():
                break
            date = line.partition(",")[0].strip()
            if date > upper:
                break
            if date >= lower:
                selected.write(line)
    selected.seek(0)
    daily = pd.read_csv(selected, index_col=0)
    daily.columns = names
    daily.index = pd.to_datetime(daily.index.astype(str), format="%Y%m%d")
    if not daily.index.is_unique or not daily.index.is_monotonic_increasing:
        raise ValueError("Trading dates must be unique and increasing")
    return daily.astype(np.float64).replace(config["missing_codes"], np.nan) / 100


def check_complete(daily: pd.DataFrame, start: str = _DATA["development_start"]) -> None:
    """Raise if the requested period includes a missing industry return."""
    if daily.loc[start:].isna().any().any():
        raise ValueError(f"Missing industry returns from {start}")


def build_calendar(dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Map each weekly signal close to its execution and inclusive holding period."""
    if not dates.is_unique or not dates.is_monotonic_increasing:
        raise ValueError("Trading dates must be unique and increasing")
    trading = dates.to_series()
    signal = trading.groupby(dates.to_period(_WEEK)).last()
    following = trading.shift(-1)
    execution = signal.map(following)
    return pd.DataFrame({"signal": signal, "execution": execution,
                         "first return": execution.map(following),
                         "next execution": execution.shift(-1)}).dropna()


def _holding_bounds(daily: pd.DataFrame, calendar: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    first = daily.index.get_indexer(calendar["first return"])
    last = daily.index.get_indexer(calendar["next execution"])
    if (first < 0).any() or (last < first).any():
        raise ValueError("Invalid holding period in calendar")
    return first, last + 1


def _complete(daily: pd.DataFrame, first: np.ndarray, end: np.ndarray) -> np.ndarray:
    missing = np.vstack((np.zeros(daily.shape[1], dtype=int), daily.isna().to_numpy().cumsum(axis=0)))
    return missing[end] == missing[first]


def industry_growth(daily: pd.DataFrame, calendar: pd.DataFrame) -> np.ndarray:
    """Compound each holding period over the observed days (a missing day counts as a zero return).

    Eligibility is decided at the signal close (`build_dataset`); in the protocol period no eligible
    industry has a missing day while held, which `build_dataset` asserts.
    """
    first, end = _holding_bounds(daily, calendar)
    returns = daily.fillna(0).to_numpy(dtype=np.float64)
    # Account for a total loss without introducing -inf into later prefix sums.
    total_loss = returns == -1
    if (returns < -1).any():
        raise ValueError("Daily simple return below -100%")
    logs = np.log1p(np.where(total_loss, 0, returns))
    prefix = np.vstack((np.zeros(daily.shape[1]), logs.cumsum(axis=0)))
    growth = np.exp(prefix[end] - prefix[first])
    if total_loss.any():
        losses = np.vstack((np.zeros(daily.shape[1], dtype=int), total_loss.cumsum(axis=0)))
        growth[losses[end] != losses[first]] = 0
    return growth


def holding_gaps(daily: pd.DataFrame, calendar: pd.DataFrame) -> np.ndarray:
    """True where an industry has a missing daily return inside the holding period."""
    return ~_complete(daily, *_holding_bounds(daily, calendar))


def _feature_bounds(daily: pd.DataFrame, calendar: pd.DataFrame, window: int
                    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if window < 1:
        raise ValueError("Feature windows must be positive")
    weeks = calendar["signal"].dt.to_period(_WEEK)
    first_week = weeks - (window - 1)
    first = daily.index.searchsorted(first_week.dt.start_time)
    end = daily.index.searchsorted(calendar["signal"], side="right")
    return first, end, (first_week >= daily.index[0].to_period(_WEEK)).to_numpy()


def availability(daily: pd.DataFrame, calendar: pd.DataFrame, lookback_weeks_max: int) -> np.ndarray:
    """Eligibility known at the signal close: a complete feature history, nothing from the holding period."""
    first, end, ready = _feature_bounds(daily, calendar, lookback_weeks_max)
    return ready[:, None] & _complete(daily, first, end)


def momentum(daily: pd.DataFrame, calendar: pd.DataFrame, lookback_weeks: int,
             skip_weeks: int = 0) -> np.ndarray:
    """Compounded return over the trailing calendar weeks through the signal close.

    The window is counted in calendar weeks (the same definition as `volatility`), so a week without
    any trading day still counts as one of the lookback weeks.
    """
    if lookback_weeks < 1:
        raise ValueError("Momentum lookback must be positive")
    if skip_weeks < 0 or skip_weeks >= lookback_weeks:
        raise ValueError("Skip must be nonnegative and shorter than the momentum span")
    first, end, ready = _feature_bounds(daily, calendar, lookback_weeks)
    if skip_weeks:
        # Exclude exactly the most recent calendar weeks, including the signal week.
        cutoff = (calendar["signal"].dt.to_period(_WEEK) - (skip_weeks - 1)).dt.start_time
        end = daily.index.searchsorted(cutoff)
    values = 1 + daily.to_numpy(dtype=np.float64)
    result = np.full((len(calendar), daily.shape[1]), np.nan)
    for i in np.flatnonzero(ready & (end > first)):
        result[i] = np.nanprod(values[first[i]:end[i]], axis=0) - 1
    return result


def volatility(daily: pd.DataFrame, calendar: pd.DataFrame, window_weeks: int) -> np.ndarray:
    """Sample standard deviation of daily returns in the trailing calendar weeks."""
    first, end, ready = _feature_bounds(daily, calendar, window_weeks)
    values = daily.to_numpy(dtype=np.float64)
    result = np.full((len(calendar), daily.shape[1]), np.nan)
    for i in np.flatnonzero(ready & (end - first > 1)):
        result[i] = values[first[i]:end[i]].std(axis=0, ddof=1)
    return result


def market_state(daily: pd.DataFrame, calendar: pd.DataFrame,
                 window_weeks: int) -> tuple[np.ndarray, np.ndarray]:
    """Trailing daily volatility and compounded return of the equal-weight market."""
    market = daily.mean(axis=1).to_frame()
    shape = (len(calendar), daily.shape[1])
    return (np.broadcast_to(volatility(market, calendar, window_weeks), shape),
            np.broadcast_to(momentum(market, calendar, window_weeks), shape))


def cross_sectional_norm(x: np.ndarray, mask: np.ndarray, mode: str) -> np.ndarray:
    """Normalize available industries by week; ranks are average percentile ranks."""
    x = np.asarray(x, dtype=np.float64)
    if mode == "none":
        return np.where(mask, x, 0.0)
    frame = pd.DataFrame(np.where(mask, x, np.nan))
    if mode == "rank":
        result = frame.rank(axis=1, pct=True)
    elif mode == "zscore":
        # Start from a common offset so a broadcast market feature centers to exact zero.
        shifted = frame.sub(frame.min(axis=1), axis=0)
        centered = shifted.sub(shifted.mean(axis=1), axis=0)
        result = centered.div(shifted.std(axis=1, ddof=0).clip(lower=1e-12), axis=0)
    else:
        raise ValueError(f"Unknown cross-sectional normalization {mode!r}")
    return np.where(mask, result, 0.0)


class Standardizer:
    """Feature statistics pooled over available training week/industry pairs."""

    mean: np.ndarray
    std: np.ndarray

    def fit(self, X: np.ndarray, mask: np.ndarray) -> "Standardizer":
        """Estimate population means and standard deviations for later transforms."""
        sample = np.asarray(X, dtype=np.float64)[mask]
        if len(sample) == 0 or not np.isfinite(sample).all():
            raise ValueError("Standardization needs finite, available training inputs")
        self.mean = sample.mean(axis=0)
        self.std = sample.std(axis=0).clip(min=1e-12)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Apply the stored training statistics without refitting."""
        return (np.asarray(X, dtype=np.float64) - self.mean) / self.std


@dataclass(frozen=True)
class Dataset:
    """Aligned calendar, raw features, holding-period growth and investable mask."""

    weeks: pd.DataFrame
    X: np.ndarray
    growth: np.ndarray
    mask: np.ndarray
    feature_names: tuple[str, ...]

    def slice(self, idx: slice | np.ndarray | list[int]) -> "Dataset":
        """Select weeks by position, preserving the feature order."""
        return Dataset(self.weeks.iloc[idx], self.X[idx], self.growth[idx], self.mask[idx], self.feature_names)


def build_dataset(daily: pd.DataFrame, calendar: pd.DataFrame, feature_spec: dict, *,
                  allow_holding_gaps: bool = False) -> Dataset:
    """Build raw signal-close features; fit their standardizer separately per split.

    Eligibility (the mask) uses only information at the signal close: a complete feature history.
    A missing daily return inside an eligible holding period would need information from after the
    signal; the protocol period (from 1975, complete data from 1972) has none, and this is asserted.
    ``allow_holding_gaps`` exists only for engine tests on the pre-1972 history.
    """
    features = {}
    windows = []
    skip = int(feature_spec.get("skip_weeks", 0))
    scaled = feature_spec.get("vol_scaled", False)
    denominator = None
    if scaled:
        floor = feature_spec["volatility_floor"]
        if not np.isfinite(floor) or floor <= 0:
            raise ValueError("Volatility floor must be finite and positive")
        window = feature_spec["volatility_window"]
        denominator = np.maximum(volatility(daily, calendar, window), floor)
        windows.append(window)
    for kind in ("momentum", "vol", "market_state"):
        for window in feature_spec.get(kind, []):
            if kind == "momentum" and window <= skip:
                continue
            windows.append(window)
            if kind == "market_state":
                vol, ret = market_state(daily, calendar, window)
                features[f"market_vol_{window}"] = vol
                features[f"market_return_{window}"] = ret
            else:
                if kind == "momentum":
                    values = momentum(daily, calendar, window, skip)
                    name = f"momentum_{window}" + (f"_skip{skip}" if skip else "")
                    if scaled:
                        values = values / denominator
                        name += f"_over_vol{feature_spec['volatility_window']}"
                    features[name] = values
                else:
                    features[f"{kind}_{window}"] = volatility(daily, calendar, window)
    mask = availability(daily, calendar, max(windows, default=1))
    gaps = mask & holding_gaps(daily, calendar)
    if gaps.any() and not allow_holding_gaps:
        weeks = calendar["signal"][gaps.any(axis=1)].dt.date.tolist()
        raise ValueError(f"Eligible industries with missing returns while held (signal weeks {weeks[:5]}); "
                         "the protocol period must not contain in-holding gaps")
    mode = feature_spec.get("cross_sectional_norm", "none")
    # Market-state features are the same for every industry: a weekly cross-sectional rank or z-score
    # would turn them into constants, so only industry-specific features are normalized (the train-only
    # Standardizer scales the market-state features).
    arrays = [cross_sectional_norm(x, mask, "none" if name.startswith("market_") else mode)
              for name, x in features.items()]
    X = np.stack(arrays, axis=-1) if arrays else np.empty((*mask.shape, 0))
    return Dataset(calendar, X, np.where(mask, industry_growth(daily, calendar), 1.0), mask, tuple(features))
