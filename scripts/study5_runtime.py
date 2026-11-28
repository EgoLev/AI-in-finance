"""Windows supervisor for a Study 5 launcher."""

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
from aatc.study5.runner import BLAS_THREAD_VARS, request_stop, status
from aatc.study5.runs import ALL_RUNS, pretest_units, status_units, walkforward_units
from aatc.walkforward import t10_lock


def runtime_table(config: StudyConfig) -> str:
    """Update the nine-worker estimates in docs/study5/RUNTIME.md for the D-115 folds."""
    # Published worker-hours and wall hours before D-115 (rounded independently).
    baseline = {
        "tuning": (7.2, 0.80),
        "tuning_ext": (7.5, 0.83),
        "controls": (1.6, 0.2),
        "pretest": (17.9, 2.0),
        "forecaster": (0.4, 0.04),
        "walkforward": (58.8, 6.5),
        "learning_curve": (6.1, 0.7),
    }
    # A1 took 110 worker-seconds for 800 epochs on the 1927-1979 training window.
    seconds_per_epoch_year = 110 / (800 * 53)
    plans = {"pretest": pretest_units(config), "walkforward": walkforward_units(config)}
    lines = [
        "| Run | Added A1S fits | Worker-hours | Wall hours (9 workers) |",
        "|---|---:|---:|---:|",
    ]
    total_hours = 0.0
    for name, (worker_hours, wall_hours) in baseline.items():
        fits = [unit for unit in plans.get(name, []) if unit.task == "A1S"]
        years = sum(unit.fold - config.split.first_train_year for unit in fits)
        extra = years * config.training.a1s.epochs * seconds_per_epoch_year / 3600
        hours = worker_hours + extra
        if name != "tuning":
            total_hours += hours
        lines.append(f"| {name} | {len(fits)} | {hours:.1f} | {wall_hours + extra / 9:.2f} |")
    lines.append(f"| All runs after tuning | | {total_hours:.1f} | {total_hours / 9:.1f} |")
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
