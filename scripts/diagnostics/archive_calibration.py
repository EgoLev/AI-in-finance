"""Audit the completed grid and add an honest retrospective execution manifest."""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from aatc.config import load_protocol
from aatc.evaluation.calibration import aggregate_grid


def main():
    root = Path("results/calibration")
    path = root / "epochs.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    config = load_protocol()
    assert len(report["trajectories"]) == 72
    assert len(report["grid"]) == 72 and len(report["selected"]) == 4
    assert len(list((root / "trajectories").glob("*.json"))) == 72
    for record in report["trajectories"]:
        saved = (
            root
            / "trajectories"
            / (
                f"{record['model']}_lr{record['lr']:.0e}_wd{record['weight_decay']:.0e}"
                f"_seed{record['seed']}.json"
            )
        )
        assert json.loads(saved.read_text(encoding="utf-8")) == record
        assert record["signature"] == report["signature"]
        assert [p["epochs"] for p in record["checkpoints"]] == [100, 300, 1000]
        assert np.isfinite([[p["train_loss"], p["val_loss"]] for p in record["checkpoints"]]).all()
    rows, choices = aggregate_grid(report["trajectories"], config)
    assert rows == report["grid"] and choices == report["selected"]
    for source, expected in report["source_sha256"].items():
        original = subprocess.check_output(["git", "show", f"{report['git_sha']}:{source}"])
        assert hashlib.sha256(original).hexdigest() == expected
    original_protocol = subprocess.check_output(
        ["git", "show", f"{report['git_sha']}:configs/protocol.yaml"]
    )
    started = datetime(2026, 11, 20, 16, 41, 42, tzinfo=UTC)
    ended = datetime.fromtimestamp(path.stat().st_mtime, tz=UTC)
    manifest = {
        "kind": "retrospective T07 calibration execution manifest; evidence not overwritten",
        "command": "uv run aatc calibrate epochs --dev-only",
        "git_sha": report["git_sha"],
        "dirty": None,
        "dirty_note": "not captured at launch; original source hashes verified against git SHA",
        "protocol_sha256": hashlib.sha256(original_protocol).hexdigest(),
        "data_manifest_sha256": hashlib.sha256(
            (config.data.snapshot_dir / "manifest.json").read_bytes()
        ).hexdigest(),
        "result_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "execution": {
            "workers": 4,
            "torch_threads_per_worker": 1,
            "device": "cpu",
            "dtype": "float64",
            "ram_physical_bytes": 16780496896,
            "ram_installed_bytes": 17179869184,
        },
        "started_utc": started.isoformat(),
        "finished_utc": ended.isoformat(),
        "wall_seconds": (ended - started).total_seconds(),
        "seeds": [0, 1, 2],
        "torch_version": report["torch_version"],
        "trajectories": 72,
        "registered_grid_rows": 72,
        "next_jobs_workers": config.calibration.n_jobs,
        "transition": "D-034 safe-resume exception; active grid finished on original four workers",
    }
    with (root / "manifest.json").open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(manifest, indent=2) + "\n")
    print("Verified all saved trajectories, seed-mean grid, selections and original source hashes")


if __name__ == "__main__":
    main()
