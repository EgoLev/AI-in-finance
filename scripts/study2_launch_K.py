"""Human K entry: inherited data checks after explicit unseal, then the frozen supervisor."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

from aatc.config import Protocol, load_protocol
from aatc.data.verify import verify_market
from aatc.data.view import MarketData
from aatc.study2.artifacts import publish_json
from aatc.study2.inputs import BASE_ASSETS, draft, load_primary
from aatc.study2.seal import digest, load_confirmation


def verify_frames(
    frames: dict[str, pd.DataFrame], equity: pd.DataFrame, config: Protocol
) -> dict[str, float]:
    """Inherit unchanged schema/actions/TR checks; substitute only the equity frame for validation.

    This is eligibility checking after unseal, not a policy or return calculation used for tuning.
    No threshold, universe, simulator or price adjustment is introduced.
    """
    if not equity.index.equals(frames["SPY"].index):
        raise ValueError("confirmation calendar differs; never select an intersection")
    aliased = {ticker: frames[ticker] for ticker in (*BASE_ASSETS, "^IRX")}
    aliased["SPY"] = equity
    return verify_market(MarketData(aliased), config)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--human-launch", action="store_true")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--status", action="store_true")
    action.add_argument("--stop", action="store_true")
    args = parser.parse_args()
    root = Path.cwd()
    command = [sys.executable, "-B", "scripts/study2_runtime.py", "--step", "K"]
    gate = root / "results/study2/K-data-check.json"
    if args.status:
        if gate.exists():
            print(json.dumps(json.loads(gate.read_text("utf-8")), indent=2))
        return subprocess.call([*command, "--status"], cwd=root)
    if args.stop:
        return subprocess.call([*command, "--stop"], cwd=root)
    if not args.human_launch:
        raise PermissionError("K requires explicit --human-launch after A1a and unseal")
    # The sealed reader proves freeze, A1a completion and explicit receipt before decoding.
    equity = load_confirmation(root, "EWJ")
    if gate.exists():
        record = json.loads(gate.read_text("utf-8"))
        if not record["passed"]:
            raise RuntimeError("recorded data hard stop; do not repair, replace or bypass")
        if record["equity_sha256"] != digest(root / "data/study2/sealed_k/EWJ.parquet"):
            raise RuntimeError("confirmation file differs from validated data")
    else:
        frames = load_primary(root, pd.Timestamp(draft(root)["data"]["cutoff"]))
        try:
            crosschecks = verify_frames(frames, equity, load_protocol())
        except ValueError as error:
            publish_json(gate, dict(passed=False, reason=str(error), ticker="EWJ"))
            raise RuntimeError(
                "hard stop: sealed confirmation data failed inherited checks"
            ) from error
        publish_json(
            gate,
            dict(
                passed=True,
                ticker="EWJ",
                inherited_crosschecks=crosschecks,
                equity_sha256=digest(root / "data/study2/sealed_k/EWJ.parquet"),
            ),
        )
    return subprocess.call([*command, "--human-launch"], cwd=root)


if __name__ == "__main__":
    raise SystemExit(main())
