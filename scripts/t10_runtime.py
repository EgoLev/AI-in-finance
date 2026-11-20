"""Windows-only T10 process supervisor; no training imports or research calculations."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import signal
import subprocess
import sys
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from ctypes import wintypes as wt
from datetime import UTC, datetime
from pathlib import Path
from types import FrameType
from typing import Any, get_args

import psutil

from aatc.config import ModelName, load_protocol


class BasicLimits(ctypes.Structure):
    _fields_ = [
        ("process_time", ctypes.c_int64),
        ("job_time", ctypes.c_int64),
        ("flags", wt.DWORD),
        ("min_working_set", ctypes.c_size_t),
        ("max_working_set", ctypes.c_size_t),
        ("active_limit", wt.DWORD),
        ("affinity", ctypes.c_size_t),
        ("priority", wt.DWORD),
        ("scheduling", wt.DWORD),
    ]


class ExtendedLimits(ctypes.Structure):
    _fields_ = [
        ("basic", BasicLimits),
        ("io", ctypes.c_uint64 * 6),
        ("process_memory", ctypes.c_size_t),
        ("job_memory", ctypes.c_size_t),
        ("peak_process_memory", ctypes.c_size_t),
        ("peak_job_memory", ctypes.c_size_t),
    ]


class Accounting(ctypes.Structure):
    _fields_ = [
        ("times", ctypes.c_int64 * 4),
        ("faults", wt.DWORD),
        ("total", wt.DWORD),
        ("active", wt.DWORD),
        ("terminated", wt.DWORD),
    ]


def kernel() -> Any:
    """Declare pointer-width-safe Windows API signatures before using native handles."""
    api = ctypes.WinDLL("kernel32", use_last_error=True)
    signatures = {
        "CreateJobObjectW": ([wt.LPVOID, wt.LPCWSTR], wt.HANDLE),
        "SetInformationJobObject": ([wt.HANDLE, ctypes.c_int, wt.LPVOID, wt.DWORD], wt.BOOL),
        "QueryInformationJobObject": (
            [wt.HANDLE, ctypes.c_int, wt.LPVOID, wt.DWORD, wt.LPVOID],
            wt.BOOL,
        ),
        "AssignProcessToJobObject": ([wt.HANDLE, wt.HANDLE], wt.BOOL),
        "TerminateJobObject": ([wt.HANDLE, wt.UINT], wt.BOOL),
        "TerminateProcess": ([wt.HANDLE, wt.UINT], wt.BOOL),
        "ResumeThread": ([wt.HANDLE], wt.DWORD),
        "CloseHandle": ([wt.HANDLE], wt.BOOL),
        "CreateEventW": ([wt.LPVOID, wt.BOOL, wt.BOOL, wt.LPCWSTR], wt.HANDLE),
        "OpenEventW": ([wt.DWORD, wt.BOOL, wt.LPCWSTR], wt.HANDLE),
        "SetEvent": ([wt.HANDLE], wt.BOOL),
        "WaitForSingleObject": ([wt.HANDLE, wt.DWORD], wt.DWORD),
        "WaitForMultipleObjects": (
            [wt.DWORD, ctypes.POINTER(wt.HANDLE), wt.BOOL, wt.DWORD],
            wt.DWORD,
        ),
        "SetConsoleCtrlHandler": ([wt.LPVOID, wt.BOOL], wt.BOOL),
    }
    for name, (args, result) in signatures.items():
        function = getattr(api, name)
        function.argtypes, function.restype = args, result
    return api


class WindowsJob:
    """A child is assigned while suspended; every descendant dies when this handle closes."""

    def __init__(self) -> None:
        self.api = kernel()
        self.handle = self.api.CreateJobObjectW(None, None)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())
        limits = ExtendedLimits()
        limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE; no breakaway.
        if not self.api.SetInformationJobObject(
            self.handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)
        ):
            self.api.CloseHandle(self.handle)
            raise ctypes.WinError(ctypes.get_last_error())

    def spawn(self, command: list[str], cwd: Path) -> tuple[int, int]:
        import _winapi

        startup = subprocess.STARTUPINFO()
        startup.dwFlags |= subprocess.STARTF_USESTDHANDLES
        startup.hStdInput = _winapi.GetStdHandle(_winapi.STD_INPUT_HANDLE)
        startup.hStdOutput = _winapi.GetStdHandle(_winapi.STD_OUTPUT_HANDLE)
        startup.hStdError = _winapi.GetStdHandle(_winapi.STD_ERROR_HANDLE)
        process, thread, pid, _ = _winapi.CreateProcess(
            command[0],
            subprocess.list2cmdline(command),
            None,
            None,
            True,  # Only standard handles inherit; job/event/lock handles are non-inheritable.
            0x00000004 | subprocess.CREATE_NEW_PROCESS_GROUP,  # CREATE_SUSPENDED
            None,
            str(cwd),
            startup,
        )
        try:
            if not self.api.AssignProcessToJobObject(self.handle, process):
                raise ctypes.WinError(ctypes.get_last_error())
            if self.api.ResumeThread(thread) == 0xFFFFFFFF:
                raise ctypes.WinError(ctypes.get_last_error())
        except BaseException:
            self.api.TerminateProcess(process, 1)
            _winapi.CloseHandle(process)
            raise
        finally:
            _winapi.CloseHandle(thread)
        return process, pid

    def terminate(self) -> None:
        if not self.api.TerminateJobObject(self.handle, 130):
            raise ctypes.WinError(ctypes.get_last_error())

    def drain(self) -> None:
        """Wait until the whole job, including loky resource trackers, has exited."""
        deadline = time.monotonic() + 10
        while True:
            info = Accounting()
            if not self.api.QueryInformationJobObject(
                self.handle, 1, ctypes.byref(info), ctypes.sizeof(info), None
            ):
                raise ctypes.WinError(ctypes.get_last_error())
            if info.active == 0:
                return
            if time.monotonic() > deadline:
                raise RuntimeError("T10 process group did not exit within ten seconds")
            time.sleep(0.02)

    def close(self) -> None:
        self.api.CloseHandle(self.handle)


def owner_alive(owner: dict[str, Any]) -> bool:
    """PID plus OS creation time prevents a reused PID from being treated as the owner."""
    try:
        return (
            owner.get("host") == platform.node()
            and psutil.Process(owner["pid"]).create_time() == owner["create_time"]
        )
    except (psutil.NoSuchProcess, KeyError, psutil.AccessDenied):
        return False


def read_owner(cache: Path) -> dict[str, Any]:
    path = cache / "t10-launcher.json"
    return json.loads(path.read_text("utf-8")) if path.exists() else {}


def atomic_owner(cache: Path, owner: dict[str, Any]) -> None:
    temporary = cache / f"launcher-{uuid.uuid4().hex}.tmp"
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(owner, handle, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        # Windows readers can briefly deny replacement. A status poll must not abort a run.
        deadline = time.monotonic() + 2
        while True:
            try:
                os.replace(temporary, cache / "t10-launcher.json")
                break
            except PermissionError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.02)
    finally:
        temporary.unlink(missing_ok=True)


def lock_active(path: Path) -> bool:
    """Read-only OS lock probe; persistent lock-file presence does not imply an active run."""
    import msvcrt

    if not path.exists():
        return False
    with path.open("rb") as handle:
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            return True
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
    return False


@contextmanager
def launcher_lock(cache: Path) -> Iterator[None]:
    """Never delete the lock file: a new inode would allow concurrent owners."""
    import msvcrt

    cache.mkdir(parents=True, exist_ok=True)
    with (cache / "t10-launcher.lock").open("a+b") as handle:
        if handle.tell() == 0:
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            raise RuntimeError("another T10 launcher is active") from error
        try:
            if lock_active(cache / "t10.lock"):
                raise RuntimeError("another T10 controller is active")
            previous = read_owner(cache)
            if previous.get("state") == "running":
                if owner_alive(previous):
                    raise RuntimeError(
                        "previous T10 owner is still alive; refusing to clear its state"
                    )
                print("Recovered stale T10 launcher state; OS locks are free.", flush=True)
            yield
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


def remaining_summary(results: Path) -> str:
    """Count registered seed files for console-close reporting; never train or read metrics."""
    folders = [
        p.parent
        for p in (results / "runs").glob("*/manifest.json")
        if json.loads(p.read_text("utf-8")).get("purpose") == "t10"
    ]
    if len(folders) > 1:
        raise ValueError("multiple T10 manifests; use status to inspect")
    folder = folders[0] if folders else None
    config = (
        json.loads((folder / "manifest.json").read_text("utf-8"))["config"]
        if folder
        else load_protocol().model_dump(mode="json", by_alias=True)
    )
    years = range(
        config["walkforward"]["first_test_year"], config["walkforward"]["last_test_year"] + 1
    )
    names = [n for n in get_args(ModelName) if n not in config["models"]["excluded"]]
    seeds = config["training"]["seeds"]
    total = len(years) * len(names) * len(seeds)
    done = (
        sum(
            (folder / f"folds/{year}/seeds/{name}_{seed}.npz").is_file()
            for year in years
            for name in names
            for seed in seeds
        )
        if folder
        else 0
    )
    return f"Jobs remaining: {total - done}/{total}; safe to resume: run the same command again"


def request_stop(results: Path) -> None:
    """Signal the validated supervisor's random event; never kill a PID from stale data."""
    cache = results / "cache"
    owner = read_owner(cache)
    if not owner_alive(owner) or not lock_active(cache / "t10-launcher.lock"):
        raise RuntimeError("no active supervised T10 run; use Ctrl+C in a direct CLI window")
    api = kernel()
    event = api.OpenEventW(0x0002, False, owner["stop_event"])
    if not event:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        if not api.SetEvent(event):
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        api.CloseHandle(event)
    print("Stop requested; no new jobs will be started.", flush=True)


def supervise(command: list[str], *, results: Path, cwd: Path) -> int:
    """Guard the full process tree, including a killed supervisor/closed PowerShell window."""
    import _winapi

    cache = results / "cache"
    with launcher_lock(cache):
        job = WindowsJob()
        api = job.api
        name = f"Local\\aatc-t10-{uuid.uuid4().hex}"
        event = api.CreateEventW(None, True, False, name)
        if not event:
            job.close()
            raise ctypes.WinError(ctypes.get_last_error())
        owner = {
            "pid": os.getpid(),
            "create_time": psutil.Process().create_time(),
            "host": platform.node(),
            "start_utc": datetime.now(UTC).isoformat(),
            "state": "running",
            "stop_event": name,
        }
        process = None
        reported = False

        def report() -> None:
            nonlocal reported
            if not reported:
                message = remaining_summary(results)
                print(message, flush=True)
                (cache / "t10-last-stop.txt").write_text(
                    message + "\n", encoding="utf-8", newline="\n"
                )
                reported = True

        def stop(signum: int, frame: FrameType | None) -> None:
            api.SetEvent(event)
            job.terminate()

        callback_type = ctypes.WINFUNCTYPE(wt.BOOL, wt.DWORD)

        def console_close(kind: int) -> bool:
            if kind not in (0, 1, 2, 5, 6):
                return False
            api.SetEvent(event)
            job.terminate()
            if kind in (2, 5, 6):
                report()  # Best effort before Windows destroys the console; retained in cache.
            return True

        callback = callback_type(console_close)
        old_signals = {s: signal.signal(s, stop) for s in (signal.SIGINT, signal.SIGBREAK)}
        if not api.SetConsoleCtrlHandler(callback, True):
            api.CloseHandle(event)
            job.close()
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            atomic_owner(cache, owner)
            process, pid = job.spawn(command, cwd)
            owner["controller_pid"] = pid
            atomic_owner(cache, owner)
            handles = (wt.HANDLE * 2)(process, event)
            while True:
                result = api.WaitForMultipleObjects(2, handles, False, 100)
                if result == 0:
                    break
                if result == 1:
                    job.terminate()
                    break
                if result != 258:
                    raise ctypes.WinError(ctypes.get_last_error())
            job.terminate()  # Also remove idle resource trackers after a normal controller exit.
            job.drain()
            code = _winapi.GetExitCodeProcess(process)
            owner.update(
                state="finished" if code == 0 else "stopped", end_utc=datetime.now(UTC).isoformat()
            )
            atomic_owner(cache, owner)
            return code
        finally:
            try:
                job.terminate()
                job.drain()
            finally:
                if process is not None:
                    _winapi.CloseHandle(process)
                job.close()
                api.CloseHandle(event)
                api.SetConsoleCtrlHandler(callback, False)
                for signum, previous in old_signals.items():
                    signal.signal(signum, previous)
                report()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stop", action="store_true")
    args = parser.parse_args()
    results = Path("results")
    try:
        if args.stop:
            request_stop(results)
            return 0
        return supervise(
            [sys.executable, "-c", "from aatc.cli import app; app()", "t10"],
            results=results,
            cwd=Path.cwd(),
        )
    except (OSError, RuntimeError, ValueError) as error:
        print(f"T10: {error}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
