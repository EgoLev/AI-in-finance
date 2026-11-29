"""Shared pytest fixtures.

Task T00 adds the `synthetic_market` fixture (docs/TEST_PLAN.md §0) to this file.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aatc import ASSETS
from aatc.config import CPU_THREADS
from aatc.data.view import MarketData

ROOT = Path(__file__).resolve().parents[1]
TMP_ROOT = ROOT / ".pytest_tmp" / str(os.getpid())


def _tmp_dir_name(nodeid: str) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9_-]", "_", nodeid)
    return f"{sanitized[-32:]}_{hashlib.sha1(nodeid.encode('utf-8')).hexdigest()[:10]}"


def pytest_addoption(parser):
    parser.addoption(
        "--update-golden", action="store_true", help="explicitly record synthetic golden metrics"
    )
    parser.addoption(
        "--control-calibration",
        default=None,
        help="T07 calibration JSON for the single pre-freeze calibrated control run",
    )


@pytest.fixture(scope="session", autouse=True)
def single_thread_cpu():
    """Match deterministic training's CPU thread count and avoid tiny-tensor thread overhead."""
    import torch

    torch.set_num_threads(CPU_THREADS)


@pytest.fixture
def tmp_path(request: pytest.FixtureRequest) -> Path:
    """Workspace-local temporary directory for one test (overrides pytest's built-in).

    Python 3.12.4+ on Windows gives directories created with mode 0o700 (pytest's default
    temp dirs) an owner-only ACL, which sandboxed agents cannot access. This fixture uses
    plain ``Path.mkdir`` (default mode) inside the repository instead (decision D-017).
    The directory is recreated for every run and kept afterwards for inspection.
    Short names reduce the risk of exceeding Windows path length limits.
    """
    name = _tmp_dir_name(request.node.nodeid)
    directory = TMP_ROOT / name
    if directory.resolve().parent != TMP_ROOT.resolve():
        raise ValueError("test temp directory must stay inside .pytest_tmp")
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    return directory


@pytest.fixture
def synthetic_market():
    """Factory for four years of causal GBM data with gaps, dividends and holidays."""

    def make(seed: int = 0) -> MarketData:
        rng = np.random.default_rng(seed)
        calendar = pd.bdate_range("2009-01-01", "2012-12-31").difference(
            pd.to_datetime(["2009-04-10", "2009-05-25", "2010-04-02", "2011-04-22"])
        )
        frames = {}
        for i, ticker in enumerate(ASSETS):
            close = 100 * np.exp(np.cumsum(rng.normal(0.0001, 0.004 + i * 0.001, len(calendar))))
            opening = np.r_[100.0, close[:-1]] * np.exp(rng.normal(0, 0.002, len(calendar)))
            div = np.zeros(len(calendar))
            if i in (0, 1):
                div[np.flatnonzero(calendar.day <= 3)[::3]] = 0.05
            tr = (close[1:] + div[1:]) / close[:-1]
            adj = close[0] * np.r_[1.0, np.cumprod(tr)]
            frames[ticker] = pd.DataFrame(
                {
                    "Open": opening,
                    "High": np.maximum(opening, close) * 1.01,
                    "Low": np.minimum(opening, close) * 0.99,
                    "Close": close,
                    "Adj Close": adj,
                    "Volume": np.full(len(calendar), 100000, dtype=np.int64),
                    "Dividends": div,
                    "Stock Splits": np.zeros(len(calendar)),
                },
                index=calendar,
            )
        frames["^IRX"] = pd.DataFrame(
            {"Close": rng.uniform(0.01, 2.0, len(calendar))}, index=calendar
        )
        return MarketData(frames)

    return make


def poison_after(market: MarketData, t_star: str | pd.Timestamp, seed: int = 0) -> MarketData:
    """Copy a market and replace all observations strictly after t_star, preserving dtypes."""
    rng = np.random.default_rng(seed)
    frames = {}
    for ticker in market.tickers:
        frame = market.frame(ticker)
        mask = frame.index > pd.Timestamp(t_star)
        for column in frame.columns:
            dtype = frame[column].dtype
            frame.loc[mask, column] = rng.uniform(1, 1000, mask.sum()).astype(dtype)
        frames[ticker] = frame
    return MarketData(frames)


@pytest.fixture
def real_snapshot(request):
    """Load the committed snapshot only for explicitly slow tests; never download in tests."""
    from aatc.data.snapshot import load_snapshot

    if request.node.get_closest_marker("slow") is None:
        raise RuntimeError("real_snapshot is restricted to slow tests")
    if not (ROOT / "data/snapshot/manifest.json").exists():
        pytest.skip("real snapshot missing; run aatc data download (T01)")
    return load_snapshot(ROOT / "data/snapshot")
