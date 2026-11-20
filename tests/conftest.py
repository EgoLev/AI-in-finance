"""Offline market fixtures; all simulated values are unrelated to research calibration."""

import re
import shutil
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aatc import ASSETS
from aatc.data.view import MarketData

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def tmp_path(request: pytest.FixtureRequest) -> Path:
    """Avoid Windows Python 3.12.4+ owner-only ACLs from pytest's mode 0o700 dirs.

    Create workspace-local directories with Path.mkdir's default mode so the sandbox
    token can access them. Remove stale contents first and retain files for inspection.
    """
    temp_root = ROOT / ".pytest_tmp"
    directory = temp_root / re.sub(r"[^A-Za-z0-9_-]", "_", request.node.nodeid)
    if directory.resolve().parent != temp_root.resolve():
        raise ValueError("Test temp directory must stay within the workspace temp root")
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    return directory


@pytest.fixture
def protocol_path() -> Path:
    return ROOT / "configs" / "protocol.yaml"


@pytest.fixture
def synthetic_market() -> Callable[[int], MarketData]:
    """Generate four years of daily OHLC data, holidays, cash dividends, and IRX."""

    def make(seed: int = 0) -> MarketData:
        rng = np.random.default_rng(seed)
        calendar = pd.bdate_range("2008-01-01", "2011-12-31").difference(
            pd.to_datetime(["2008-03-21", "2008-05-26", "2009-04-10", "2010-05-31"])
        )
        frames = {}
        for ticker in ASSETS:
            close = 100 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, len(calendar))))
            previous = np.concatenate(([close[0]], close[:-1]))
            opening = previous * np.exp(rng.normal(0, 0.003, len(calendar)))
            dividends = np.zeros(len(calendar))
            if ticker in ("SPY", "IEF"):
                monthly = ~calendar.to_period("M").duplicated(keep="last")
                dividends[monthly] = 0.1
            frames[ticker] = pd.DataFrame(
                {
                    "Open": opening,
                    "High": np.maximum(opening, close) * 1.005,
                    "Low": np.minimum(opening, close) * 0.995,
                    "Close": close,
                    # Schema placeholder only; TR cross-checks use the real snapshot in M1.
                    "Adj Close": close.copy(),
                    "Volume": rng.integers(100_000, 1_000_000, len(calendar)),
                    "Dividends": dividends,
                    "Stock Splits": np.zeros(len(calendar)),
                },
                index=calendar,
            )
        frames["^IRX"] = pd.DataFrame({"Close": rng.uniform(0, 5, len(calendar))}, index=calendar)
        return MarketData(frames)

    return make


@pytest.fixture
def poison_after() -> Callable[[MarketData, pd.Timestamp, int], MarketData]:
    """Replace every value strictly after the boundary, preserving dtype and shape."""

    def poison(market: MarketData, t_star: pd.Timestamp, seed: int = 1) -> MarketData:
        rng = np.random.default_rng(seed)
        frames = market.frames
        for frame in frames.values():
            mask = frame.index > t_star
            for column in frame:
                dtype = frame[column].dtype
                if pd.api.types.is_integer_dtype(dtype):
                    garbage = rng.integers(-1_000_000, 1_000_000, int(mask.sum()))
                else:
                    garbage = rng.normal(0, 1_000, int(mask.sum()))
                frame.loc[mask, column] = garbage.astype(dtype)
        return MarketData(frames)

    return poison
