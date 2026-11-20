"""Toolchain smoke tests: run by setup.ps1 before any agent work starts."""

from pathlib import Path

import pytest

import aatc

pytestmark = pytest.mark.unit


def test_package_constants() -> None:
    assert aatc.ASSETS == ("SPY", "IEF", "GLD", "SHY")
    assert aatc.SLEEVES == ("A", "B", "C")


def test_tmp_path_is_workspace_local_and_writable(tmp_path: Path) -> None:
    assert ".pytest_tmp" in tmp_path.parts
    target = tmp_path / "probe.txt"
    target.write_text("ok", encoding="utf-8")
    assert target.read_text(encoding="utf-8") == "ok"
