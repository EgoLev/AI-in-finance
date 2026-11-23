"""D-072 human-authorized eligibility inspection only; never launch, fit or evaluate K."""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from aatc.config import load_protocol
from aatc.study2.artifacts import publish, publish_json
from aatc.study2.inputs import draft, load_primary
from aatc.study2.seal import digest, freeze_proof, primary_proof, timestamp

DIRECTORY = "results/study2/eligibility/D072"
AUTHORIZATION = "docs/study2/evidence/K-D072-human.json"
PINNED_LAUNCHER = "c4db684b165e0bb0f0d621437056cae65c1e2809"
LAUNCHER = "scripts/study2_launch_K.py"
ORDER = ("EWU", "EWC")


def document(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text("utf-8"))


def split_rows(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Inspect only the corporate-action column; do not compute prices or returns."""
    series = frame["Stock Splits"]
    return [
        dict(date=d.date().isoformat(), ratio=float(v)) for d, v in series[series.ne(0)].items()
    ]


def require_order(root: Path, ticker: str) -> None:
    """Never open EWC before a failed EWU verdict, and never repeat a recorded inspection."""
    folder = root / DIRECTORY
    if ticker not in ORDER:
        raise PermissionError("EWJ is ineligible and must never be retried")
    if (folder / f"{ticker}-unseal.json").exists() or (folder / f"{ticker}-verdict.json").exists():
        raise PermissionError("already opened/checked; never retry or replace evidence")
    if ticker == "EWC":
        earlier = document(folder / "EWU-verdict.json")
        if earlier["ticker"] != "EWU" or earlier["passed"] is not False:
            raise PermissionError("EWC stays sealed unless EWU failed its inherited checks")


def pinned_checker(root: Path) -> Callable[..., dict[str, float]]:
    """Import the original pinned launcher's unmodified verifier, never its main/launcher."""
    committed = subprocess.check_output(["git", "show", f"{PINNED_LAUNCHER}:{LAUNCHER}"], cwd=root)
    if (root / LAUNCHER).read_bytes() != committed:
        raise ValueError("pinned launcher changed before eligibility inspection")
    spec = importlib.util.spec_from_file_location("K_pinned_preflight", root / LAUNCHER)
    if spec is None or spec.loader is None:
        raise ImportError("cannot import pinned verifier")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.verify_frames


def inspect(root: Path, ticker: str) -> dict[str, Any]:
    """Open one candidate, then run inherited checks once; publish no return statistics."""
    require_order(root, ticker)
    authorization = document(root / AUTHORIZATION)
    if (
        authorization["actor"] != "human"
        or authorization["decision"] != "D-072"
        or authorization["ordered_candidates"] != list(ORDER)
        or authorization["recorded_before_EWU_EWC_decode"] is not True
    ):
        raise PermissionError("explicit eligibility-only human decision required before decoding")
    frozen = freeze_proof(root)
    primary = primary_proof(root, frozen)
    old_unseal = root / "data/study2/unseal.json"
    old_gate = root / "results/study2/K-data-check.json"
    original = document(old_unseal)
    failed = document(old_gate)
    if failed != dict(passed=False, reason="unexpected stock split: SPY", ticker="EWJ"):
        raise ValueError("only the recorded genuine EWJ corporate-action failure is authorized")
    directory = root / "data/study2/sealed_k"
    manifest = document(directory / "manifest.json")
    hashes = {name: digest(directory / name) for name in manifest["files"]}
    if (
        original["freeze_commit"] != frozen["commit"]
        or original["primary_completion_sha256"] != primary["receipt_sha256"]
        or original["manifest_sha256"] != digest(directory / "manifest.json")
        or original["sealed_sha256"] != hashes
        or any(manifest["files"][n]["sha256"] != h for n, h in hashes.items())
    ):
        raise ValueError("original seal/data provenance differs")
    checker = pinned_checker(root)
    now = datetime.now(UTC)
    if now <= timestamp(primary["completed_at_utc"]) or now <= timestamp(
        original["unsealed_at_utc"]
    ):
        raise ValueError(
            "candidate opening must follow the freeze, released primary and EWJ opening"
        )
    if manifest["files"][ticker + ".parquet"]["ticker"] != ticker:
        raise ValueError("candidate manifest ticker mapping differs")
    folder = root / DIRECTORY
    if not (folder / "archive/EWJ-unseal.json").exists():
        publish(folder / "archive/EWJ-unseal.json", old_unseal.read_bytes())
        publish(folder / "archive/EWJ-failed-check.json", old_gate.read_bytes())
        publish(folder / "human-decision.json", (root / AUTHORIZATION).read_bytes())
    receipt = dict(
        decision="D-072 [human, 2026-11-23]",
        ticker=ticker,
        scope="eligibility-only; no K launch or performance statistics",
        unsealed_at_utc=now.isoformat(),
        freeze_commit=frozen["commit"],
        primary_completion_sha256=primary["receipt_sha256"],
        human_authorization_sha256=digest(root / AUTHORIZATION),
        original_EWJ_unseal_sha256=digest(old_unseal),
        manifest_sha256=digest(directory / "manifest.json"),
        data_sha256=hashes[ticker + ".parquet"],
        checker_source_sha256=digest(root / LAUNCHER),
        checker_pinned_commit=PINNED_LAUNCHER,
        earlier_failed_ticker="EWJ" if ticker == "EWU" else "EWU",
    )
    publish_json(folder / f"{ticker}-unseal.json", receipt)
    # This is the only candidate decoder. Its explicit receipt is durable before the read.
    equity = pd.read_parquet(directory / (ticker + ".parquet"))
    config = load_protocol()
    frames = load_primary(root, pd.Timestamp(draft(root)["data"]["cutoff"]))
    passed, reason = True, None
    try:
        checker(
            frames, equity, config
        )  # Ignore integrity cross-check scalars; publish only verdict.
    except ValueError as error:
        passed = False
        # Do not expose a numeric TR cross-check difference or return event values.
        reason = str(error)
        if reason.startswith(("adjusted-close cross-check failed:", "extreme daily total returns")):
            reason = reason.split(":")[0]
    verdict = dict(
        ticker=ticker,
        passed=passed,
        failed_check=reason,
        checked_at_utc=datetime.now(UTC).isoformat(),
        split_rows=split_rows(equity),
        data_sha256=hashes[ticker + ".parquet"],
        unseal_receipt_sha256=digest(folder / f"{ticker}-unseal.json"),
        identical_pinned_inherited_checks=True,
        performance_statistics_computed=False,
        check_result_scalars_published=False,
        training_started=False,
    )
    if hashes != {name: digest(directory / name) for name in hashes}:
        raise ValueError("sealed source bytes changed; retain opening evidence and stop")
    if digest(old_unseal) != receipt["original_EWJ_unseal_sha256"]:
        raise ValueError("original EWJ receipt changed")
    publish_json(folder / f"{ticker}-verdict.json", verdict)
    return verdict


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", choices=ORDER, required=True)
    parser.add_argument("--eligibility-only", action="store_true", required=True)
    args = parser.parse_args()
    print(json.dumps(inspect(Path.cwd(), args.candidate), indent=2))


if __name__ == "__main__":
    main()
