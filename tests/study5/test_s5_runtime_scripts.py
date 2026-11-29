"""Tests for the Study 5 launcher entry points."""

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "expected",
    [
        "8225 s",
        "| controls | 360 | not measured | 2.28 |",
        "tuning_l",
        "controls_l",
        "570",
        "1352",
    ],
)
def test_runtime_table_tracks_current_plans_and_measurement(expected):
    from aatc.study5.config import load_config

    spec = importlib.util.spec_from_file_location("review_runtime", "scripts/study5_runtime.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert expected in module.runtime_table(load_config())


def test_fresh_process_registers_controls():
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path("src").resolve())
    result = subprocess.run(
        [sys.executable, "-m", "aatc.study5", "status", "controls"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert '"total"' in result.stdout


def test_supervisor_dry(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            "scripts/study5_runtime.py",
            "--run",
            "demo",
            "--workers",
            "2",
            "--first-fold-only",
            "--scratch",
            str(tmp_path),
            "--dry",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "aatc.study5 run demo" in result.stdout
    assert "--workers 2" in result.stdout and "--first-fold-only" in result.stdout


def test_powershell_syntax():
    shell = shutil.which("powershell")
    if shell is None:
        pytest.skip("powershell is unavailable")
    path = str(Path("scripts/run_study5.ps1").resolve()).replace("'", "''")
    code = (
        "$e=$null; [void][System.Management.Automation.Language.Parser]::"
        f"ParseFile('{path}',[ref]$null,[ref]$e); if ($e.Count) {{ exit 1 }}"
    )
    subprocess.run([shell, "-NoProfile", "-Command", code], check=True)


def test_status_and_stop_do_not_fail_on_unfinished_upstream_gates(tmp_path, monkeypatch):
    import json

    from typer.testing import CliRunner

    from aatc.study5 import cli

    monkeypatch.setattr(cli, "RUN_ROOT", tmp_path)
    runner = CliRunner()
    res = runner.invoke(cli.app, ["status", "walkforward"])
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output)
    assert payload["total"] > 0 and payload["done"] == 0
    stop_res = runner.invoke(cli.app, ["stop", "walkforward"])
    assert stop_res.exit_code == 0, stop_res.output
    assert (tmp_path / "walkforward" / "STOP").exists()


def test_supervisor_lock_protects_owner_json(tmp_path):
    import json

    from aatc.walkforward import t10_lock

    folder = tmp_path / "controls"
    folder.mkdir()
    owner_path = folder / "owner.json"
    sentinel = json.dumps({"pid": 999999, "host": "active"})
    owner_path.write_text(sentinel, encoding="utf-8")
    with t10_lock(folder / "supervisor.lock"):
        result = subprocess.run(
            [
                sys.executable,
                "scripts/study5_runtime.py",
                "--run",
                "controls",
                "--scratch",
                str(tmp_path),
            ],
            capture_output=True,
            text=True,
        )
        assert result.returncode != 0
    # Active owner.json must remain intact and not be overwritten or unlinked.
    assert owner_path.read_text(encoding="utf-8") == sentinel


def test_main_module_pins_blas_threads():
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path("src").resolve())
    env["OMP_NUM_THREADS"] = "8"
    env["OPENBLAS_NUM_THREADS"] = "8"
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import os, runpy, sys\n"
                "sys.argv = ['aatc.study5', 'status', 'walkforward']\n"
                "try:\n"
                "    runpy.run_module('aatc.study5', run_name='__main__')\n"
                "except SystemExit:\n"
                "    pass\n"
                "print(os.environ['OMP_NUM_THREADS'], os.environ['OPENBLAS_NUM_THREADS'])\n"
            ),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip().splitlines()[-1] == "1 1"
