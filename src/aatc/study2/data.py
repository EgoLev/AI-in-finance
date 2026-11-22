"""Separate A1 acquisition; sealed vendor frames are serialized once with metadata only."""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import yfinance as yf

from aatc.config import load_protocol
from aatc.data.snapshot import ETF_COLUMNS
from aatc.study2.seal import digest, unseal

LOGGER = logging.getLogger(__name__)


def acquire(
    root: Path,
    *,
    history: Callable[..., pd.DataFrame] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    destinations: dict[str, tuple[str, ...]] | None = None,
) -> dict[str, Any]:
    """Acquire original date bounds; inspect sealed data only for count and date-range metadata."""
    config = load_protocol(root / "configs/protocol.yaml")
    if destinations is None:
        if (root / "docs/study2/reclassification.json").exists():
            raise FileExistsError(
                "legacy E1/E2 acquisition retired by D-052; use revision-download"
            )
        destinations = {"risk": ("^VIX",), "sealed": ("EFA", "EEM")}
    for group in destinations:
        directory = root / f"data/study2/{group}"
        if directory.exists() and any(p.name != "AGENTS.md" for p in directory.iterdir()):
            raise FileExistsError("separate Study 2 acquisition already exists; never overwrite")
    if history is None:
        yf.set_tz_cache_location(str(root / "results/cache/study2/yfinance"))
    manifests: dict[str, Any] = {}
    for group, tickers in destinations.items():
        frames = {}
        for ticker in tickers:
            for attempt in range(3):
                try:
                    options: dict[str, Any] = dict(
                        start=config.data.start.isoformat(),
                        end=(config.data.cutoff + timedelta(days=1)).isoformat(),
                        auto_adjust=False,
                        actions=True,
                    )
                    if history is None:
                        frame = yf.Ticker(ticker).history(**options)
                    else:
                        frame = history(ticker=ticker, **options)
                    if frame.empty:
                        raise ValueError("empty acquisition")
                    frame = frame.copy()
                    frame.index = pd.DatetimeIndex(frame.index).tz_localize(None).normalize()
                    if (
                        frame.index.min().date() < config.data.start
                        or frame.index.max().date() > config.data.cutoff
                    ):
                        raise ValueError("vendor history outside registered bounds")
                    frames[ticker] = frame.loc[
                        :, ["Close"] if group == "risk" else list(ETF_COLUMNS)
                    ]
                    break
                except Exception as error:
                    LOGGER.warning("%s acquisition attempt %d/3: %s", ticker, attempt + 1, error)
                    if attempt == 2:
                        raise RuntimeError(
                            "hard stop 5: acquisition failed after three attempts"
                        ) from error
                    sleep(float(2**attempt))
        directory = root / f"data/study2/{group}"
        directory.mkdir(parents=True, exist_ok=True)
        manifest: dict[str, Any] = {
            "study": "A1",
            "sealed": group in {"sealed", "sealed_k"},
            "downloaded_at_utc": datetime.now(UTC).isoformat(),
            "yfinance_version": yf.__version__,
            "start": config.data.start.isoformat(),
            "cutoff": config.data.cutoff.isoformat(),
            "inspection": "hashes, rows and date bounds only; no value statistics",
            "files": {},
        }
        for ticker, frame in frames.items():
            name = ticker.removeprefix("^") + ".parquet"
            frame.to_parquet(directory / name)
            manifest["files"][name] = {
                "ticker": ticker,
                "rows": len(frame),
                "first_date": frame.index.min().date().isoformat(),
                "last_date": frame.index.max().date().isoformat(),
                "sha256": digest(directory / name),
            }
        (directory / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        manifests[group] = manifest
    return manifests


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("download")
    sub.add_parser("revision-download")
    opening = sub.add_parser("unseal")
    opening.add_argument("--confirm", required=True)
    args = parser.parse_args()
    root = Path.cwd()
    if args.command == "download":
        LOGGER.info("Acquisition metadata: %s", acquire(root))
    elif args.command == "revision-download":
        LOGGER.info(
            "Revision acquisition metadata: %s",
            acquire(
                root,
                destinations={
                    "breadth": ("TLT", "LQD", "DBC", "VNQ"),
                    "sealed_k": ("EWJ", "EWU", "EWC"),
                },
            ),
        )
    else:
        LOGGER.info("Unseal receipt: %s", unseal(root, args.confirm))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
