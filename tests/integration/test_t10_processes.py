"""Windows kernel process-lifetime tests; synthetic sleepers only, never T10 training."""

import json
import os
import runpy
import subprocess
import sys
import threading
import time

import psutil
import pytest

from aatc import walkforward as wf

pytestmark = [
    pytest.mark.integration,
    pytest.mark.slow,
    pytest.mark.skipif(os.name != "nt", reason="Windows Job Object integration"),
]


def wait_until(predicate, timeout=15):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError("process condition timed out")
        time.sleep(0.05)


def launch(root, *, interrupt=False, sleeper=True):
    ready = root / "ready.json"
    child = (
        "import subprocess,sys,time,json,os; from pathlib import Path; "
        "p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(90)']); "
        f"Path({str(ready)!r}).write_text(json.dumps([os.getpid(),p.pid])); time.sleep(90)"
    )
    command = [
        sys.executable,
        "-c",
        child if sleeper else "print('child stdout inherited',flush=True)",
    ]
    code = (
        "import runpy,sys,threading,signal,time; from pathlib import Path; "
        "m=runpy.run_path('scripts/t10_runtime.py'); "
    )
    if interrupt:
        code += (
            f"ready=Path({str(ready)!r}); "
            "threading.Thread(target=lambda: ([time.sleep(.05) "
            "for _ in iter(lambda: ready.exists(),True)],"
            "time.sleep(.2),signal.raise_signal(signal.SIGINT)),daemon=True).start(); "
        )
    code += (
        f"raise SystemExit(m['supervise']({command!r},"
        f"results=Path({str(root / 'results')!r}),cwd=Path.cwd()))"
    )
    process = subprocess.Popen(
        [sys.executable, "-u", "-c", code],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    return process, ready


def identities(ready):
    ids = json.loads(ready.read_text())
    processes = [psutil.Process(pid) for pid in ids]
    processes += processes[0].children(recursive=True)
    return {p.pid: p.create_time() for p in processes}


def alive(identities):
    for pid, created in identities.items():
        try:
            if psutil.Process(pid).create_time() == created:
                return True
        except psutil.NoSuchProcess:
            pass
    return False


def test_owner_update_tolerates_a_concurrent_status_reader(tmp_path):
    runtime = runpy.run_path("scripts/t10_runtime.py")
    cache = tmp_path / "cache"
    cache.mkdir()
    runtime["atomic_owner"](cache, {"state": "old"})
    reader = (cache / "t10-launcher.json").open("rb")
    timer = threading.Timer(0.1, reader.close)
    timer.start()
    try:
        runtime["atomic_owner"](cache, {"state": "new"})
        assert runtime["read_owner"](cache) == {"state": "new"}
    finally:
        reader.close()
        timer.join()


@pytest.mark.parametrize("method", ["event", "sigint"])
def test_stop_kills_whole_tree_and_refuses_duplicate(tmp_path, method):
    runtime = runpy.run_path("scripts/t10_runtime.py")
    process, ready = launch(tmp_path, interrupt=method == "sigint")
    members = {}
    try:
        wait_until(ready.exists)
        members = identities(ready)
        if method == "event":
            status = wf.t10_status(tmp_path / "results/runs")
            assert status["active"] and status["launcher_pid"] is not None
            assert status["elapsed_seconds"] > 0 and not status["stale_launcher"]
            owner = (tmp_path / "results/cache/t10-launcher.json").read_bytes()
            with (
                pytest.raises(RuntimeError, match="another T10 launcher"),
                runtime["launcher_lock"](tmp_path / "results/cache"),
            ):
                pytest.fail("duplicate acquired the lock")
            assert (tmp_path / "results/cache/t10-launcher.json").read_bytes() == owner
            runtime["request_stop"](tmp_path / "results")
        output, _ = process.communicate(timeout=15)
        assert process.returncode == 130, output
        wait_until(lambda: not alive(members))
        assert "Jobs remaining: 560/560" in output
        assert "safe to resume: run the same command again" in output
        assert not runtime["lock_active"](tmp_path / "results/cache/t10-launcher.lock")
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=10)
        if members:
            wait_until(lambda: not alive(members))


def test_killed_supervisor_leaves_no_orphans_and_recovers_stale_owner(tmp_path):
    runtime = runpy.run_path("scripts/t10_runtime.py")
    process, ready = launch(tmp_path)
    members = {}
    resumed = None
    try:
        wait_until(ready.exists)
        members = identities(ready)
        owner = runtime["read_owner"](tmp_path / "results/cache")
        assert runtime["owner_alive"](owner)
        tree = {process.pid, *(p.pid for p in psutil.Process(process.pid).children(recursive=True))}
        assert owner["pid"] in tree
        # Stronger than window close: kill the actual owner, so no Python finally runs.
        psutil.Process(owner["pid"]).kill()
        process.wait(timeout=10)
        wait_until(lambda: not alive(members))
        owner = runtime["read_owner"](tmp_path / "results/cache")
        assert owner["state"] == "running" and not runtime["owner_alive"](owner)
        resumed, _ = launch(tmp_path, sleeper=False)
        output, _ = resumed.communicate(timeout=15)
        assert resumed.returncode == 0, output
        assert "Recovered stale T10 launcher state" in output
        assert "child stdout inherited" in output
        assert not runtime["lock_active"](tmp_path / "results/cache/t10-launcher.lock")
    finally:
        if resumed is not None and resumed.poll() is None:
            resumed.kill()
            resumed.wait(timeout=10)
        if process.poll() is None:
            process.kill()
            process.wait(timeout=10)
        if members:
            wait_until(lambda: not alive(members))
