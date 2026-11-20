"""Snapshot download and hash-verified I/O. Tests replace the network history provider."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import yfinance as yf

from aatc.config import Protocol
from aatc.data.view import MarketData

LOGGER = logging.getLogger(__name__)
ETF_COLUMNS = ("Open", "High", "Low", "Close", "Adj Close", "Volume", "Dividends", "Stock Splits")


def file_sha256(path: Path) -> str:
    """Hash a snapshot file without interpreting observation timestamps."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot_filename(ticker: str) -> str:
    return ticker.removeprefix("^") + ".parquet"


def download_snapshot(
    config: Protocol,
    *,
    force: bool = False,
    history: Callable[..., pd.DataFrame] | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> Path:
    """Download start through cutoff inclusive; retry failures three times with backoff.

    All tickers are retrieved before writing anything. Existing snapshots require explicit force.
    Only this function contacts the data vendor; all research consumes the saved snapshot.
    """
    directory = config.data.snapshot_dir
    if directory.exists() and any(directory.iterdir()) and not force:
        raise FileExistsError("snapshot already exists; use --force to replace it")
    tickers = (*config.data.tickers, config.data.risk_free_ticker)
    frames: dict[str, pd.DataFrame] = {}
    if history is None:
        # Keep vendor timezone/cookie caches in the workspace, not the user's profile.
        yf.set_tz_cache_location(str(Path("results/cache/yfinance").resolve()))
    for attempt in range(3):
        try:
            for ticker in tickers:
                if ticker in frames:
                    continue
                provider = yf.Ticker(ticker).history if history is None else history
                options: dict[str, Any] = {
                    "start": config.data.start.isoformat(),
                    "end": (config.data.cutoff + timedelta(days=1)).isoformat(),
                    "auto_adjust": False,
                    "actions": True,
                }
                if history is not None:
                    options["ticker"] = ticker
                frame = provider(**options)
                if frame.empty:
                    raise ValueError(f"empty history for {ticker}")
                frame = frame.copy()
                index = pd.DatetimeIndex(frame.index)
                frame.index = index.tz_localize(None).normalize()
                columns = ETF_COLUMNS if ticker in config.data.tickers else ("Close",)
                frame = frame.loc[:, list(columns)]
                if (
                    frame.index.min().date() < config.data.start
                    or frame.index.max().date() > config.data.cutoff
                ):
                    raise ValueError(f"history outside configured range for {ticker}")
                frames[ticker] = frame
            break
        except Exception as error:
            LOGGER.warning("snapshot attempt %d/3 failed: %s", attempt + 1, error)
            if attempt == 2:
                raise RuntimeError("data download failed after 3 attempts with backoff") from error
            sleep(float(2**attempt))
    MarketData(frames)  # Validate dates and identical ETF calendars before writing.
    directory.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "downloaded_at_utc": datetime.now(UTC).isoformat(),
        "yfinance_version": yf.__version__,
        "start": config.data.start.isoformat(),
        "cutoff": config.data.cutoff.isoformat(),
        "files": {},
    }
    for ticker, frame in frames.items():
        filename = snapshot_filename(ticker)
        path = directory / filename
        frame.to_parquet(path)
        manifest["files"][filename] = {
            "ticker": ticker,
            "rows": len(frame),
            "first_date": frame.index.min().date().isoformat(),
            "last_date": frame.index.max().date().isoformat(),
            "sha256": file_sha256(path),
        }
    (directory / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return directory


def load_snapshot(directory: str | Path = "data/snapshot") -> MarketData:
    """Verify raw parquet hashes before loading the full snapshot for guarded or causal use."""
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    frames = {}
    for filename, record in manifest["files"].items():
        if filename != snapshot_filename(record["ticker"]):
            raise ValueError("manifest filename does not match ticker")
        path = directory / filename
        if file_sha256(path) != record["sha256"]:
            raise ValueError(f"snapshot hash mismatch: {filename}")
        frame = pd.read_parquet(path)
        if (
            len(frame) != record["rows"]
            or frame.index.min().date().isoformat() != record["first_date"]
            or frame.index.max().date().isoformat() != record["last_date"]
        ):
            raise ValueError(f"snapshot metadata mismatch: {filename}")
        frames[record["ticker"]] = frame
    return MarketData(frames)
