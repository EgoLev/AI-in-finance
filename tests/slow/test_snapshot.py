"""Real committed snapshot integrity (never reaches the network)."""

import json
from pathlib import Path

import pytest

from aatc import ASSETS
from aatc.config import load_protocol
from aatc.data.snapshot import file_sha256
from aatc.data.verify import annualized_crosscheck, validate_schema, verify_market

pytestmark = pytest.mark.slow


def test_snapshot_hashes(real_snapshot):
    directory = Path("data/snapshot")
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["files"]) == 5
    for filename, record in manifest["files"].items():
        assert file_sha256(directory / filename) == record["sha256"]


def test_identical_calendars(real_snapshot):
    for ticker in ASSETS:
        assert real_snapshot.frame(ticker).index.equals(real_snapshot.calendar)


def test_schema_and_types(real_snapshot):
    validate_schema(real_snapshot, load_protocol())


def test_no_splits(real_snapshot):
    for ticker in ASSETS:
        assert (real_snapshot.frame(ticker)["Stock Splits"] == 0).all()


def test_gld_no_dividends(real_snapshot):
    assert (real_snapshot.frame("GLD")["Dividends"] == 0).all()


def test_tr_crosscheck_adjclose(real_snapshot):
    for ticker in ASSETS:
        assert annualized_crosscheck(real_snapshot.frame(ticker)) < 0.001


def test_extreme_returns_flagged(real_snapshot):
    verify_market(real_snapshot, load_protocol())
