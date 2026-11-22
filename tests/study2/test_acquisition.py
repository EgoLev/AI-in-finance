"""Metadata-only acquisition and backed-off failure; no network in tests."""

import json
from pathlib import Path

import pandas as pd
import pytest

from aatc.study2.data import acquire

pytestmark = pytest.mark.unit


def configure(root: Path) -> None:
    (root / "configs").mkdir()
    (root / "configs/protocol.yaml").write_bytes(Path("configs/protocol.yaml").read_bytes())


def test_acquisition_publishes_only_metadata_and_does_not_decode(tmp_path, monkeypatch):
    configure(tmp_path)
    calls = []

    def history(**options):
        calls.append(options)
        return pd.DataFrame(
            {
                k: [1.0, 2.0]
                for k in (
                    "Open",
                    "High",
                    "Low",
                    "Close",
                    "Adj Close",
                    "Volume",
                    "Dividends",
                    "Stock Splits",
                )
            },
            index=pd.to_datetime(["2005-01-03", "2005-01-04"]),
        )

    def forbidden(*args, **kwargs):
        raise AssertionError("acquisition must never reopen a sealed parquet")

    monkeypatch.setattr(pd, "read_parquet", forbidden)
    metadata = acquire(tmp_path, history=history)
    assert [c["ticker"] for c in calls] == ["^VIX", "EFA", "EEM"]
    assert all(c["end"] == "2026-11-14" and c["auto_adjust"] is False for c in calls)
    for record in metadata["sealed"]["files"].values():
        assert set(record) == {"ticker", "rows", "first_date", "last_date", "sha256"}
        assert record["rows"] == 2
    assert json.loads((tmp_path / "data/study2/sealed/manifest.json").read_text("utf-8"))["sealed"]
    with pytest.raises(FileExistsError):
        acquire(tmp_path, history=history)


def test_three_attempt_failure_with_backoff(tmp_path):
    configure(tmp_path)
    calls, sleeps = [], []

    def broken(**options):
        calls.append(options)
        raise OSError("synthetic vendor failure")

    with pytest.raises(RuntimeError, match="three attempts"):
        acquire(tmp_path, history=broken, sleep=sleeps.append)
    assert len(calls) == 3 and sleeps == [1.0, 2.0]
    assert not (tmp_path / "data/study2/sealed").exists()
