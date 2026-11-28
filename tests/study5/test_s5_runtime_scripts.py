"""Tests for the Study 5 launcher entry points."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit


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
