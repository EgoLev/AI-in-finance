"""Explicit D-072 confirmation ticker binding; preserve every frozen numerical function."""

from __future__ import annotations

import argparse
import functools
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pandas as pd

from aatc.study2 import production, runner, walk
from aatc.study2.inputs import load_primary
from aatc.study2.seal import digest, freeze_proof, primary_proof, timestamp

DIRECTORY = "results/study2/eligibility/D072"
SELECTION = DIRECTORY + "/selection.json"
AUTHORIZATION = "docs/study2/evidence/K-D072-human.json"
LEGACY_SLOT = "EWJ"


def document(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text("utf-8"))


def binding_proof(root: Path, ticker: str) -> dict[str, Any]:
    """Validate only receipt/hash metadata; never decode data or re-run any eligibility check."""
    if ticker not in ("EWU", "EWC"):
        raise PermissionError("EWJ is ineligible; only the recorded D-072 candidate is permitted")
    selected = document(root / SELECTION)
    if (
        selected["ticker"] != ticker
        or selected["decision"] != "D-072 [human, 2026-11-23]"
        or selected["selection_basis"] != "first eligible in EWU,EWC order; no performance"
        or selected["binding_source_sha256"] != digest(root / "scripts/study2_K_binding.py")
        or selected["launcher_source_sha256"] != digest(root / "scripts/study2_launch_K.py")
        or selected["authorization_sha256"] != digest(root / AUTHORIZATION)
    ):
        raise PermissionError("explicit ticker/selection/source authorization mismatch")
    frozen = freeze_proof(root)
    primary = primary_proof(root, frozen)
    directory = root / DIRECTORY
    candidates = ("EWU",) if ticker == "EWU" else ("EWU", "EWC")
    previous_time = timestamp(document(root / "data/study2/unseal.json")["unsealed_at_utc"])
    for candidate in candidates:
        receipt = document(directory / f"{candidate}-unseal.json")
        verdict = document(directory / f"{candidate}-verdict.json")
        opened = timestamp(receipt["unsealed_at_utc"])
        checked = timestamp(verdict["checked_at_utc"])
        expected_hash = digest(root / "data/study2/sealed_k" / (candidate + ".parquet"))
        if (
            receipt["ticker"] != candidate
            or verdict["ticker"] != candidate
            or receipt["data_sha256"] != expected_hash
            or verdict["data_sha256"] != expected_hash
            or receipt["primary_completion_sha256"] != primary["receipt_sha256"]
            or receipt["freeze_commit"] != frozen["commit"]
            or receipt["human_authorization_sha256"] != digest(root / AUTHORIZATION)
            or verdict["unseal_receipt_sha256"] != digest(directory / f"{candidate}-unseal.json")
            or opened <= previous_time
            or checked < opened
            or checked > datetime.now(UTC)
            or verdict["passed"] is not (candidate == ticker)
        ):
            raise PermissionError("ordered eligibility receipt/hash/verdict mismatch")
        previous_time = checked
    if selected["verdict_sha256"] != digest(directory / f"{ticker}-verdict.json"):
        raise PermissionError("selected eligibility verdict changed")
    return selected


def load_bound_equity(root: Path, ticker: str, legacy: str) -> pd.DataFrame:
    """Decode only the already-eligible ticker after its explicit D-072 receipt/hash proof."""
    if legacy != LEGACY_SLOT:
        raise PermissionError("unexpected frozen confirmation slot")
    binding_proof(root, ticker)
    return pd.read_parquet(root / "data/study2/sealed_k" / (ticker + ".parquet"))


def bound_frames(root: Path, until: pd.Timestamp, *, ticker: str) -> dict[str, pd.DataFrame]:
    """Keep primary context unchanged; bind the recorded equity to the legacy C-only input slot."""
    frames = load_primary(root, until)
    frames[LEGACY_SLOT] = load_bound_equity(root, ticker, LEGACY_SLOT).loc[:until].copy()
    return frames


def install_worker(root_text: str, ticker: str) -> None:
    """Install only two I/O bindings in every spawned worker; never patch numerical functions."""
    root = Path(root_text)
    binding_proof(root, ticker)
    # production_plan calls (root, legacy); adapt this positional signature explicitly.
    production.load_confirmation = lambda directory, legacy: load_bound_equity(
        directory, ticker, legacy
    )
    walk.confirmation_frames = functools.partial(bound_frames, ticker=ticker)


def bound_units(root: Path, ticker: str) -> list[dict[str, Any]]:
    """Record actual ticker, legacy slot and adapter hashes in every frozen planned unit."""
    selected = binding_proof(root, ticker)
    install_worker(str(root), ticker)
    binding = dict(
        confirmation_ticker=ticker,
        confirmation_legacy_internal_slot=LEGACY_SLOT,
        confirmation_asset_order=["SPY", "IEF", "GLD", "SHY", ticker],
        confirmation_selection_sha256=digest(root / SELECTION),
        confirmation_binding_sha256=selected["binding_source_sha256"],
        confirmation_launcher_sha256=selected["launcher_source_sha256"],
    )
    return [{**unit, **binding} for unit in production.production_plan(root, "K")]


def controller(root: Path, ticker: str, workers: int, *, human_launch: bool) -> None:
    """Run the original cold runner only after a future explicit human launch command."""
    if not human_launch:
        raise PermissionError("K requires explicit --human-launch")
    units = bound_units(root, ticker)
    pool = functools.partial(
        ProcessPoolExecutor, initializer=install_worker, initargs=(str(root), ticker)
    )
    with patch.object(runner, "ProcessPoolExecutor", pool):
        runner.execute(root, "K", units, max_workers=workers, human_launch=True)


def supervisor(root: Path, ticker: str, *, human_launch: bool, status: bool, stop: bool) -> int:
    """Reuse the unchanged Windows job/sleep/stop supervisor; bind its controller entry only."""
    if not (status or stop or human_launch):
        raise PermissionError("K requires explicit --human-launch")
    binding_proof(root, ticker)
    import study2_runtime
    from t10_runtime import WindowsJob

    original_spawn = WindowsJob.spawn

    def spawn(job: Any, command: list[str], cwd: Path) -> Any:
        marker = command.index("-m")
        if command[marker + 1] != "aatc.study2.runner":
            raise ValueError("unexpected supervisor controller command")
        changed = [
            *command[:marker],
            str(root / "scripts/study2_K_binding.py"),
            "--controller",
            "--ticker",
            ticker,
            *command[marker + 2 :],
        ]
        return original_spawn(job, changed, cwd)

    argv = ["study2_runtime.py", "--step", "K", "--root", str(root)]
    if status:
        argv.append("--status")
    elif stop:
        argv.append("--stop")
    else:
        argv.append("--human-launch")
    with patch.object(WindowsJob, "spawn", spawn), patch.object(sys, "argv", argv):
        return study2_runtime.main()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controller", action="store_true", required=True)
    parser.add_argument("--ticker", choices=("EWU", "EWC"), required=True)
    parser.add_argument("--step", choices=("K",), required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=11)
    parser.add_argument("--human-launch", action="store_true")
    args = parser.parse_args()
    controller(args.root, args.ticker, args.workers, human_launch=args.human_launch)


if __name__ == "__main__":
    main()
