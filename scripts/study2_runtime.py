"""Study2 process-tree/sleep supervisor, reusing the original Windows Job Object implementation."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import signal
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path

import psutil

from aatc.study2.artifacts import publish_json
from aatc.study2.runner import status


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", required=True)
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--stop", action="store_true")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--workers", type=int, default=11)
    parser.add_argument("--human-launch", action="store_true")
    args = parser.parse_args()
    if not args.step.replace("-", "").replace("_", "").isalnum():
        raise ValueError("step must be a simple identifier")
    if args.status:
        state = status(args.root, args.step)
        state.pop("manifest", None)
        print(json.dumps(state, indent=2))
        return 0
    if (
        args.step in ("A1a", "K", "forecaster-evaluation")
        and not args.synthetic
        and not args.stop
        and not args.human_launch
    ):
        raise PermissionError(
            "real runs require --human-launch; agent preparation may not start them"
        )
    folder = args.root / "results/study2/runs" / args.step
    folder.mkdir(parents=True, exist_ok=True)
    owner_path = folder / "owner.json"
    lock_path = folder / "supervisor.lock"
    if os.name != "nt":
        raise RuntimeError(
            "Windows supervisor only; other hosts need a verified process-tree adapter"
        )
    import _winapi
    import msvcrt

    from t10_runtime import WindowsJob, kernel, owner_alive

    if args.stop:
        owner = json.loads(owner_path.read_text("utf-8"))
        if not owner_alive(owner):
            raise RuntimeError("no validated active supervisor")
        api = kernel()
        event = api.OpenEventW(0x0002, False, owner["stop_event"])
        if not event:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            api.SetEvent(event)
        finally:
            api.CloseHandle(event)
        return 0
    with lock_path.open("a+b") as lock:
        if lock.tell() == 0:
            lock.write(b"\0")
            lock.flush()
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        job = WindowsJob()
        api = job.api
        event_name = "Local\\aatc-study2-" + uuid.uuid4().hex
        event = api.CreateEventW(None, True, False, event_name)
        owner = dict(
            pid=os.getpid(),
            create_time=psutil.Process().create_time(),
            host=platform.node(),
            stop_event=event_name,
            state="running",
            start_utc=datetime.now(UTC).isoformat(),
        )

        # Owner updates are replaceable control metadata, never immutable research outputs.
        def write_owner() -> None:
            temporary = folder / ("owner-" + uuid.uuid4().hex + ".json")
            publish_json(temporary, owner)
            os.replace(temporary, owner_path)

        def stopping(*unused):
            api.SetEvent(event)
            job.terminate()

        callback_type = ctypes.WINFUNCTYPE(ctypes.wintypes.BOOL, ctypes.wintypes.DWORD)

        def closing(kind):
            if kind in (0, 1, 2, 5, 6):
                stopping()
                return True
            return False

        callback = callback_type(closing)
        api.SetConsoleCtrlHandler(callback, True)
        prior = {s: signal.signal(s, stopping) for s in (signal.SIGINT, signal.SIGBREAK)}
        handle = None
        try:
            api.SetThreadExecutionState.argtypes = [ctypes.c_uint32]
            api.SetThreadExecutionState.restype = ctypes.c_uint32
            if not api.SetThreadExecutionState(0x80000001):
                raise RuntimeError("cannot temporarily prevent idle sleep")
            python = sys.executable
            if args.step.startswith("forecaster") and not args.synthetic:
                hardware = json.loads((args.root / "docs/study2/hardware.json").read_text("utf-8"))
                if hardware["device"] == "cuda":
                    python = str(
                        args.root / "environments/study2-forecaster/.venv/Scripts/python.exe"
                    )
            command = [
                python,
                "-B",
                "-u",
                "-m",
                "aatc.study2.runner",
                "--step",
                args.step,
                "--root",
                str(args.root),
                "--workers",
                str(args.workers),
            ]
            if args.synthetic:
                command.append("--synthetic")
            if args.human_launch:
                command.append("--human-launch")
            write_owner()
            handle, child_pid = job.spawn(command, Path.cwd())
            owner["controller_pid"] = child_pid
            write_owner()
            handles = (ctypes.wintypes.HANDLE * 2)(handle, event)
            while True:
                result = api.WaitForMultipleObjects(2, handles, False, 100)
                if result in (0, 1):
                    break
                if result != 258:
                    raise ctypes.WinError(ctypes.get_last_error())
            job.terminate()
            job.drain()
            code = _winapi.GetExitCodeProcess(handle)
            owner.update(
                state="finished" if code == 0 else "stopped", end_utc=datetime.now(UTC).isoformat()
            )
            write_owner()
            return int(code)
        finally:
            job.terminate()
            job.drain()
            if handle is not None:
                _winapi.CloseHandle(handle)
            job.close()
            api.CloseHandle(event)
            api.SetConsoleCtrlHandler(callback, False)
            api.SetThreadExecutionState(0x80000000)
            for signum, previous in prior.items():
                signal.signal(signum, previous)
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


if __name__ == "__main__":
    raise SystemExit(main())
