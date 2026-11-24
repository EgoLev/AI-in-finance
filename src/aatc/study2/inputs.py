"""Study2 observation I/O and bounded causal portfolio inputs; confirmation uses the seal API."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
import yaml

from aatc.config import Protocol
from aatc.data.returns import close_to_close, open_to_open
from aatc.data.view import MarketData
from aatc.features.daily import daily_features
from aatc.features.normalizer import Normalizer
from aatc.features.sequences import build_inputs
from aatc.schedule import build_schedule
from aatc.strategies.sleeves import sleeve_tensor
from aatc.study2.policy import Batch
from aatc.study2.risk import align_vix
from aatc.study2.seal import digest, load_confirmation

Array = npt.NDArray[np.float64]
BASE_ASSETS = ("SPY", "IEF", "GLD", "SHY")


def draft(root: Path) -> dict[str, Any]:
    return cast(
        dict[str, Any], yaml.safe_load((root / "configs/study2/protocol.yaml").read_text("utf-8"))
    )


def load_primary(
    root: Path, until: pd.Timestamp, *, breadth: bool = False
) -> dict[str, pd.DataFrame]:
    """Load only hash-verified declared primary snapshots, truncating immediately to permitted end.

    No result paths, learned objects or sealed folder is reachable through this reader.
    """
    frames = {}
    groups = ["data/snapshot", "data/study2/risk"]
    if breadth:
        groups += ["data/study2/primary_global", "data/study2/breadth"]
    for group in groups:
        directory = root / group
        metadata = json.loads((directory / "manifest.json").read_text("utf-8"))
        for name, record in metadata["files"].items():
            if digest(directory / name) != record["sha256"]:
                raise ValueError("primary data hash differs")
            frames[record["ticker"]] = pd.read_parquet(directory / name).loc[:until].copy()
    return frames


def load_pool(
    root: Path, until: pd.Timestamp, *, breadth: bool = False
) -> dict[str, pd.Series[float]]:
    """Truncate French and ETF data before transforms, strictly excluding all future labels."""
    frames = load_primary(root, until, breadth=breadth)
    result: dict[str, pd.Series[float]] = {}
    for group, filename in (("french", "market.parquet"), ("french10", "industry10.parquet")):
        directory = root / "data/study2" / group
        manifest = json.loads((directory / "manifest.json").read_text("utf-8"))
        if digest(directory / filename) != manifest["files"][filename]["sha256"]:
            raise ValueError("French hash differs")
        frame = pd.read_parquet(directory / filename).loc[:until]
        if group == "french":
            result["French-market"] = pd.Series(
                np.log1p(frame["Mkt-RF"] + frame["RF"]), index=frame.index
            )
        else:
            for column in frame:
                result["French-" + str(column)] = pd.Series(
                    np.log1p(frame[column]), index=frame.index
                )
    tickers = draft(root)["data"]["breadth_risky_assets" if breadth else "primary_risky_assets"]
    for ticker in tickers:
        result[ticker] = close_to_close(frames[ticker], log=True)
    return result


def capped_inverse(volatility: Array, cap: float, *, redistribute: bool) -> Array:
    """Map only decision-known nonnegative volatility to risky weights; residual is cash."""
    if not 0 < cap <= 1 or not np.isfinite(volatility).all() or (volatility < 0).any():
        raise ValueError("valid cap and finite nonnegative volatility required")
    raw = np.divide(1.0, volatility, out=np.zeros_like(volatility), where=volatility > 0)
    weights = np.zeros_like(raw)
    free = raw > 0
    if not free.any():
        return weights
    if not redistribute:
        return cast(Array, np.minimum(raw / raw.sum(), cap))
    while free.any():
        proposal = (1 - weights.sum()) * raw[free] / raw[free].sum()
        indices = np.flatnonzero(free)
        capped = proposal > cap
        if not capped.any():
            weights[free] = proposal
            break
        weights[indices[capped]] = cap
        free[indices[capped]] = False
    return weights


def breadth_signals(momentum: Array, volatility: Array, cap: float) -> Array:
    """Mean signed/vol-scaled horizons; positive scores only, cap and leave residual SHY."""
    if momentum.ndim != 2 or momentum.shape[1] != len(volatility):
        raise ValueError("horizon/asset signals disagree")
    inv = np.divide(1.0, volatility, out=np.zeros_like(volatility), where=volatility > 0)
    score = np.maximum(np.sign(momentum).mean(0), 0.0) * inv
    a = np.minimum(score / inv.sum(), cap) if inv.sum() else np.zeros_like(inv)
    b = capped_inverse(volatility, cap, redistribute=True)
    return np.stack([a, b])


def targets(
    frames: Mapping[str, pd.DataFrame],
    decisions: pd.DatetimeIndex,
    config: Protocol,
    spec: dict[str, Any],
    variant: str,
) -> tuple[Array, tuple[str, ...]]:
    """Each sleeve uses only dates <= its decision. K's only additional asset is gated EWJ."""
    core = MarketData({t: frames[t] for t in (*BASE_ASSETS, "^IRX")})
    if variant != "A1c":
        q = sleeve_tensor(core, decisions, config)
        if variant == "A1a":
            return q, BASE_ASSETS
        cash = np.zeros((len(q), 1, len(BASE_ASSETS)))
        cash[:, 0, -1] = 1
        q = np.concatenate([q, cash], 1)
        if variant == "K":
            q = np.pad(q, ((0, 0), (0, 0), (0, 1)))
            q[:, 2] = 0
            q[:, 2, -1] = 1
            return q, (*BASE_ASSETS, "EWJ")
        return q, BASE_ASSETS
    tickers = tuple(spec["data"]["breadth_risky_assets"])
    names = (*tickers, "SHY")
    q = np.zeros((len(decisions), 4, len(names)), dtype=np.float64)
    bspec = spec["breadth"]
    for row, day in enumerate(decisions):
        daily = [close_to_close(frames[t].loc[:day]).dropna() for t in tickers]
        max_window = max(bspec["momentum_months"]) * bspec["sessions_per_month"]
        if min(len(s) for s in daily) < max_window:
            raise ValueError("A1c needs full common momentum warmup")
        # Compare compounded excess against decision-known IRX daily accrual.
        rate = float(frames["^IRX"].loc[:day, "Close"].iloc[-1]) / 100
        momentum = np.array(
            [
                [
                    np.prod(1 + s.iloc[-m * bspec["sessions_per_month"] :])
                    - (1 + rate / bspec["annualization"]) ** (m * bspec["sessions_per_month"])
                    for s in daily
                ]
                for m in bspec["momentum_months"]
            ]
        )
        vol = np.array([s.iloc[-bspec["volatility_window"] :].std(ddof=1) for s in daily])
        q[row, :2, :-1] = breadth_signals(momentum, vol, bspec["per_asset_cap"])
        q[row, :2, -1] = np.maximum(0, 1 - q[row, :2].sum(-1))
        q[row, 2, tickers.index("SPY")] = 1
        q[row, 3, -1] = 1
    return q, names


@dataclass(frozen=True)
class Prepared:
    batch: Batch
    schedule: pd.DataFrame
    normalizer: Normalizer
    assets: tuple[str, ...]


def prepare(
    frames: Mapping[str, pd.DataFrame],
    config: Protocol,
    spec: dict[str, Any],
    variant: str,
    *,
    until: pd.Timestamp,
    fit_end: pd.Timestamp,
    forecasts: pd.DataFrame | None = None,
) -> Prepared:
    """Bound every frame to until before any operation; normalizer fits only through fit_end."""
    bounded = {t: f.loc[:until].copy() for t, f in frames.items()}
    core = MarketData({t: bounded[t] for t in (*BASE_ASSETS, "^IRX")})
    features = daily_features(core, config)
    if variant != "A1a":
        if forecasts is None:
            raise ValueError("causal forecast bank required")
        expected = (
            spec["variants"]["A1b" if variant == "K" else variant]["features"]
            - len(features.columns)
            - 1
        )
        if len(forecasts.columns) != expected:
            raise ValueError("risk input width differs from the frozen design")
        features = features.join(forecasts.loc[:until])
        features["VIX"] = align_vix(
            bounded["^VIX"]["Close"],
            pd.DatetimeIndex(features.index),
            spec["data"]["max_vix_stale_sessions"],
        )
    normalizer = Normalizer.fit(features, fit_end, config.features.zscore_clip)
    schedule = build_schedule(core.calendar, config.schedule.primary_weekday)
    schedule = schedule.loc[schedule["evaluable"]].copy()
    inputs = build_inputs(
        normalizer.transform(features),
        pd.DatetimeIndex(schedule["decision"]),
        config.features.lookback_days,
    )
    schedule = schedule.loc[schedule["decision"].isin(inputs.decisions)].reset_index(drop=True)
    q, assets = targets(bounded, inputs.decisions, config, spec, variant)
    starts, ends = pd.DatetimeIndex(schedule["execution"]), pd.DatetimeIndex(schedule["exit"])
    r = np.column_stack([open_to_open(bounded[t], starts, ends) for t in assets])
    return Prepared(
        (torch.tensor(inputs.sequences), torch.tensor(q), torch.tensor(r)),
        schedule,
        normalizer,
        assets,
    )


def confirmation_frames(root: Path, until: pd.Timestamp) -> dict[str, pd.DataFrame]:
    """K is never accessed through a general primary reader; the seal validates every decode."""
    frames = load_primary(root, until)
    frames["EWJ"] = load_confirmation(root, "EWJ").loc[:until].copy()
    return frames
