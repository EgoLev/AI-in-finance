"""Offline artifact/report reproduction, or explicit human full training from the fixed snapshot."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def verify_final() -> None:
    """Verify the committed analysis inventory before executing its read-only notebook."""
    from aatc.config import protocol_sha256
    from aatc.data.snapshot import load_snapshot
    from aatc.data.verify import verify_market
    from aatc.walkforward import check_protocol, market_hash

    config, _ = check_protocol(ROOT / "configs/protocol.yaml")
    market = load_snapshot(config.data.snapshot_dir)
    verify_market(market, config)
    primary = json.loads((ROOT / "results/final/primary.json").read_text("utf-8"))
    if primary["protocol_hash"] != protocol_sha256() or primary["data_hash"] != market_hash(market):
        raise ValueError("snapshot/protocol provenance differs from committed study")
    manifest = json.loads((ROOT / "results/final/artifacts.json").read_text("utf-8"))
    for relative, expected in manifest["sha256"].items():
        path = ROOT / "results/final" / relative
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"final artifact mismatch: {relative}")
    for directory in (ROOT / "results/final/posthoc", ROOT / "docs/presentation"):
        supplementary = directory / "artifacts.json"
        if supplementary.exists():
            entries = json.loads(supplementary.read_text("utf-8"))["sha256"]
            actual = {
                p.relative_to(directory).as_posix()
                for p in directory.rglob("*")
                if p.is_file() and p.name != "artifacts.json"
            }
            if actual != set(entries):
                raise ValueError(f"supplemental artifact coverage mismatch: {directory}")
            for relative, expected in entries.items():
                if hashlib.sha256((directory / relative).read_bytes()).hexdigest() != expected:
                    raise ValueError(f"supplemental artifact mismatch: {relative}")
    print("Snapshot, protocol and all final artifact hashes verified.")


def compare_tables(output: Path) -> None:
    """Compare all registered numerical tables with committed results without replacing them."""
    import numpy as np
    import pandas as pd

    actual_names = {p.name for p in output.glob("*.csv")}
    expected_names = {p.name for p in (ROOT / "results/final").glob("*.csv")}
    if actual_names != expected_names:
        raise ValueError("reproduction is missing or adding registered CSV tables")
    for path in sorted(output.glob("*.csv")):
        reference = ROOT / "results/final" / path.name
        if not reference.exists():
            raise FileNotFoundError(reference)
        actual, expected = pd.read_csv(path), pd.read_csv(reference)
        if list(actual.columns) != list(expected.columns) or actual.shape != expected.shape:
            raise ValueError(f"reproduction schema mismatch: {path.name}")
        for column in actual:
            if pd.api.types.is_numeric_dtype(actual[column]) and pd.api.types.is_numeric_dtype(
                expected[column]
            ):
                np.testing.assert_allclose(
                    actual[column],
                    expected[column],
                    rtol=0,
                    atol=1e-9,
                    equal_nan=True,
                    err_msg=f"{path.name}:{column}",
                )
            else:
                pd.testing.assert_series_equal(actual[column], expected[column], check_names=True)
    print("All regenerated CSV tables match committed results (absolute tolerance 1e-9).")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--report-only", action="store_true", help="offline verification and notebook; no fitting"
    )
    mode.add_argument(
        "--from-snapshot", action="store_true", help="human only: full frozen training, many hours"
    )
    parser.add_argument(
        "--resume", help="resume a full reproduction run at identical clean source SHA"
    )
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.resume and not args.from_snapshot:
        parser.error("--resume requires --from-snapshot")
    verify_final()
    if args.from_snapshot:
        from aatc.evaluation.primary import write_primary
        from aatc.evaluation.robustness import write_robustness
        from aatc.walkforward import run_walkforward

        # Explicit human entry point only. The agent uses --report-only during T13.
        # Real training keeps the same models, seeds, settings, source guards and immutable outputs.
        run_id = run_walkforward(resume=args.resume)
        output = ROOT / "results/cache/reproduction" / run_id / "final"
        if not (output / "primary.json").exists():
            write_primary(run_id, output)
        if not (output / "robustness.json").exists():
            write_robustness(run_id, output)
        compare_tables(output)
        print(f"New immutable run: {run_id}; separate analysis: {output.relative_to(ROOT)}")
    subprocess.run([sys.executable, str(ROOT / "scripts/run_report.py")], cwd=ROOT, check=True)
    subprocess.run([sys.executable, str(ROOT / "scripts/export_report.py")], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
