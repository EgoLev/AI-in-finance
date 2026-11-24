"""Mandatory slow software acceptance: interrupt/resume every step type, no real market fits."""

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import pytest

pytestmark = [pytest.mark.integration, pytest.mark.slow]
ROOT = Path.cwd()


def command(root, step, *extra):
    return [
        sys.executable,
        "-B",
        "scripts/study2_runtime.py",
        "--root",
        str(root),
        "--step",
        step,
        "--synthetic",
        *extra,
    ]


def contents(root, step):
    folder = root / "results/study2/runs" / step
    assert json.loads((folder / "DONE.json").read_text("utf-8"))["passed"]
    values = []
    for path in sorted((folder / "units").glob("*/arrays.npz")):
        with np.load(path, allow_pickle=False) as archive:
            values.append(
                {key: archive[key].tobytes() for key in archive.files if key != "__metadata__"}
            )
    return values


@pytest.mark.parametrize(
    "step", ["forecaster", "controls", "calibration", "scratch", "walkforward"]
)
def test_interrupt_resume_step_and_worker_identity(tmp_path, step):
    folder = tmp_path / "results/study2/runs" / step
    folder.mkdir(parents=True)
    hold = folder / "hold"
    hold.touch()
    with (tmp_path / "supervisor.log").open("wb") as log:
        process = subprocess.Popen(
            command(tmp_path, step), cwd=ROOT, stdout=log, stderr=subprocess.STDOUT
        )
        try:
            deadline = time.monotonic() + 45
            while not (folder / "started.txt").exists():
                if process.poll() is not None or time.monotonic() > deadline:
                    raise AssertionError((tmp_path / "supervisor.log").read_text("utf-8"))
                time.sleep(0.05)
            descendants = psutil.Process(process.pid).children(recursive=True)
            identities = [(p.pid, p.create_time()) for p in descendants]
            stopped = subprocess.run(
                command(tmp_path, step, "--stop"), cwd=ROOT, capture_output=True, timeout=20
            )
            assert stopped.returncode == 0, stopped.stderr.decode()
            process.wait(timeout=15)
            for pid, created in identities:
                assert not psutil.pid_exists(pid) or psutil.Process(pid).create_time() != created
            assert not list((folder / "units").glob("*/complete.json"))
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=15)
    hold.unlink()
    resumed = subprocess.run(
        command(tmp_path, step, "--workers", "2"), cwd=ROOT, capture_output=True, timeout=90
    )
    assert resumed.returncode == 0, resumed.stdout.decode() + resumed.stderr.decode()
    first = contents(tmp_path, step)
    progress = [
        json.loads(line) for line in (folder / "progress.log").read_text("utf-8").splitlines()
    ]
    assert max(row["workers"] for row in progress) == 2
    # Different root, same step/settings: uninterrupted one-worker outputs must match exactly.
    baseline = tmp_path / "baseline"
    baseline.mkdir()
    complete = subprocess.run(
        command(baseline, step, "--workers", "1"), cwd=ROOT, capture_output=True, timeout=90
    )
    assert complete.returncode == 0, complete.stderr.decode()
    assert first == contents(baseline, step)
    status = subprocess.run(
        command(tmp_path, step, "--status"), cwd=ROOT, capture_output=True, timeout=15
    )
    assert json.loads(status.stdout)["state"] == "complete"
