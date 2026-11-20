"""Use the scratch first fold's timing/memory only to apply the predeclared full-runtime gate."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import psutil

from aatc.config import load_protocol
from aatc.data.snapshot import load_snapshot
from aatc.walkforward import estimate_runtime, prepare_market


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    folder = Path("results/runs") / args.run
    config = load_protocol()
    first_year = config.walkforward.first_test_year
    first_path = folder / f"folds/{first_year}/complete.json"
    first = json.loads(first_path.read_text(encoding="utf-8"))
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    assert not manifest["synthetic"]
    prepared = prepare_market(load_snapshot(config.data.snapshot_dir), config)
    rows = {
        year: int((prepared.schedule["exit"].dt.year < year).sum())
        for year in range(first_year, config.walkforward.last_test_year + 1)
    }
    elapsed = (
        datetime.fromtimestamp(first_path.stat().st_mtime, UTC)
        - datetime.fromisoformat(manifest["started_utc"])
    ).total_seconds()
    memory = psutil.virtual_memory()
    estimate = estimate_runtime(
        first,
        rows,
        available_bytes=memory.available,
        total_bytes=memory.total,
        max_workers=config.calibration.n_jobs,
        setup_seconds=max(0.0, elapsed - first["wall_seconds"]),
    )
    estimate["scratch_run_id"] = args.run
    estimate["source_git_sha"] = manifest["git_sha"]
    estimate["first_fold_wall_seconds"] = first["wall_seconds"]
    with args.output.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(estimate, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: estimate[k]
                for k in ("first_fold_wall_seconds", "estimated_hours", "hard_stop_over_8h")
            }
        )
    )


if __name__ == "__main__":
    main()
