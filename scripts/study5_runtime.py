"""Windows supervisor for a Study 5 launcher.

Usage: python scripts/study5_runtime.py <run_name> [extra args]
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import signal
import subprocess
import sys
import uuid
from pathlib import Path

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parent))

from t10_runtime import WindowsJob, kernel, owner_alive

import aatc.study5.runs  # noqa: F401  (registers all runs, controls included)
from aatc.study5.cli import RUN_ROOT, RUNS
from aatc.study5.config import StudyConfig, load_config
from aatc.study5.controls import controls_units
from aatc.study5.family_l import controls_l_units, tuning_l_units
from aatc.study5.family_l_config import load_family_l_config
from aatc.study5.runner import BLAS_THREAD_VARS, request_stop, status
from aatc.study5.runs import (
    ALL_RUNS,
    forecaster_units,
    learning_curve_units,
    pretest_units,
    status_units,
    walkforward_units,
)
from aatc.study5.tuning import ext_units, tuning_units
from aatc.walkforward import t10_lock


def runtime_table(config: StudyConfig) -> str:
    """Count current plans without fitting; distinguish measured and untimed work."""
    l_config = load_family_l_config()
    # Historical calibrated core estimates at the current Freeze B epochs.
    # Family L cannot inherit neural per-epoch timings: keep it explicitly untimed.
    baseline = {
        "tuning": (7.2, 0.80),
        "tuning_ext": (7.5, 0.83),
        "controls": (None, 8225 / 3600),
        "pretest": (17.9, 2.0),
        "forecaster": (0.4, 0.04),
        "walkforward": (58.8, 6.5),
        "learning_curve": (6.1, 0.7),
    }
    # A1 took 110 worker-seconds for 800 epochs on the 1927-1979 training window.
    seconds_per_epoch_year = 110 / (800 * 53)
    plans = {
        "tuning": tuning_units(config),
        "tuning_ext": ext_units(config),
        "controls": controls_units(config),
        "pretest": pretest_units(config),
        "forecaster": forecaster_units(config),
        "walkforward": walkforward_units(config),
        "learning_curve": learning_curve_units(config),
    }
    l_counts = {
        "tuning_l": len(tuning_l_units(l_config, config)),
        "controls_l": len(controls_l_units(config, l_config)),
        "pretest": len(pretest_units(config, l_config=l_config)) - len(plans["pretest"]),
        "walkforward": len(walkforward_units(config, l_config=l_config))
        - len(plans["walkforward"]),
    }
    lines = [
        "| Run | Total units | Core worker-hours | Core wall hours | Untimed L units |",
        "|---|---:|---:|---:|---:|",
    ]
    total_wall = 0.0
    for name in ALL_RUNS:
        if name not in baseline:
            lines.append(f"| {name} | {l_counts[name]} | n/a | unmeasured | {l_counts[name]} |")
            continue
        worker_hours, wall_hours = baseline[name]
        fits = [
            unit
            for unit in plans[name]
            if name in ("pretest", "walkforward") and unit.task == "A1S"
        ]
        years = sum(unit.fold - config.split.first_train_year for unit in fits)
        extra = years * config.training.a1s.epochs * seconds_per_epoch_year / 3600
        hours = f"{worker_hours + extra:.1f}" if worker_hours is not None else "not measured"
        wall = wall_hours + extra / 9
        if name != "tuning":
            total_wall += wall
        count = l_counts.get(name, 0)
        lines.append(f"| {name} | {len(plans[name]) + count} | {hours} | {wall:.2f} | {count} |")
    lines.extend(
        [
            "",
            "Core controls: owner-reported measurement, 8225 s wall for 360 units.",
            "Other core wall estimates assume 9 workers; controls worker-hours were not supplied.",
            f"Core work after tuning: about {total_wall:.1f} wall hours, "
            "plus unmeasured Family L work.",
            "Counts assume no exclusions. Family L timings require separate evidence; "
            "no fits run here.",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run")
    mode.add_argument("--estimate", action="store_true", help="print the calibrated runtime table")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--first-fold-only", action="store_true")
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--stop", action="store_true")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--dry", action="store_true")
    args = parser.parse_args()
    if args.estimate:
        print(runtime_table(load_config()))
        return 0
    if not args.run or not all(c.isalnum() or c in "-_" for c in args.run):
        parser.error("run must be a simple identifier")
    if args.workers is not None and args.workers < 1:
        parser.error("workers must be positive")
    folder = (args.scratch if args.scratch is not None else RUN_ROOT) / args.run
    command = [sys.executable, "-B", "-u", "-m", "aatc.study5", "run", args.run]
    if args.workers is not None:
        command.extend(["--workers", str(args.workers)])
    if args.first_fold_only:
        command.append("--first-fold-only")
    if args.scratch is not None:
        command.extend(["--scratch", str(args.scratch)])
    if args.dry:
        print(subprocess.list2cmdline(command))
        return 0
    if args.status:
        if args.run not in RUNS:
            print(f"{args.run}: not implemented in this build", file=sys.stderr)
            return 2
        units = status_units(args.run) if args.run in ALL_RUNS else RUNS[args.run]().units
        print(json.dumps(status(folder, units)))
        return 0
    owner_path = folder / "owner.json"
    if args.stop:
        owner = json.loads(owner_path.read_text(encoding="utf-8")) if owner_path.exists() else {}
        if not owner_alive(owner):
            raise RuntimeError("no active launcher")
        request_stop(folder)
        return 0
    if os.name != "nt":
        raise RuntimeError("Windows supervisor requires Windows")
    import _winapi

    for var in BLAS_THREAD_VARS:
        os.environ[var] = "1"
    folder.mkdir(parents=True, exist_ok=True)
    with t10_lock(folder / "supervisor.lock"):
        owner = {
            "pid": os.getpid(),
            "create_time": psutil.Process().create_time(),
            "host": platform.node(),
        }
        temporary = folder / f"owner-{uuid.uuid4().hex}.tmp"
        try:
            with temporary.open("x", encoding="utf-8", newline="\n") as handle:
                json.dump(owner, handle)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, owner_path)
        finally:
            temporary.unlink(missing_ok=True)
        job = WindowsJob()
        api = kernel()
        previous = signal.signal(signal.SIGINT, lambda *_: request_stop(folder))
        process = None
        try:
            process, _ = job.spawn(command, Path.cwd())
            while api.WaitForSingleObject(process, 200) == 258:
                pass
            return int(_winapi.GetExitCodeProcess(process))
        finally:
            signal.signal(signal.SIGINT, previous)
            if process is not None:
                _winapi.CloseHandle(process)
            job.close()
            owner_path.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
