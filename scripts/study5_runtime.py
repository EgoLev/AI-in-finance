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
from aatc.study5.runner import request_stop, run_lock, status


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--first-fold-only", action="store_true")
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--stop", action="store_true")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--dry", action="store_true")
    args = parser.parse_args()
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
        print(json.dumps(status(folder, RUNS[args.run]().units)))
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

    with run_lock(folder):
        (folder / "STOP").unlink(missing_ok=True)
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
