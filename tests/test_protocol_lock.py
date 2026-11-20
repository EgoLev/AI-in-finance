"""Freeze, tamper detection, and the repository's research-constant guard."""

import ast
import logging
from pathlib import Path

import pytest
from typer.testing import CliRunner

from aatc.cli import app
from aatc.config import ProtocolLockError, protocol_sha256, verify_protocol_lock

pytestmark = pytest.mark.unit
runner = CliRunner()


def test_repository_protocol_lock(protocol_path: Path) -> None:
    # Drafts need no lock. Once frozen this same test requires a byte-exact match.
    verify_protocol_lock(protocol_path)


def test_lock_refuses_draft_without_changing_files(
    protocol_path: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "protocol.yaml"
    original = protocol_path.read_bytes()
    path.write_bytes(original)
    lock = path.with_suffix(".lock")
    lock.write_bytes(b"existing lock\n")
    result = runner.invoke(app, ["protocol", "lock", "--config", str(path)])
    assert result.exit_code == 1
    assert "frozen: true" in caplog.text
    assert path.read_bytes() == original
    assert lock.read_bytes() == b"existing lock\n"


def test_frozen_lock_and_tamper_detection(
    protocol_path: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "protocol.yaml"
    frozen = protocol_path.read_bytes().replace(b"frozen: false", b"frozen: true")
    path.write_bytes(frozen)
    with pytest.raises(ProtocolLockError, match="missing lock"):
        verify_protocol_lock(path)
    with caplog.at_level(logging.INFO, logger="aatc.cli"):
        result = runner.invoke(app, ["protocol", "lock", "--config", str(path)])
    assert result.exit_code == 0, result.exception
    assert "Protocol locked" in caplog.text
    assert path.read_bytes() == frozen
    assert path.with_suffix(".lock").read_bytes() == (protocol_sha256(path) + "\n").encode("utf-8")
    verify_protocol_lock(path)
    path.write_bytes(frozen + b"# comment changes the exact hash\n")
    with pytest.raises(ProtocolLockError, match="does not match"):
        verify_protocol_lock(path)


def test_invalid_protocol_cannot_be_locked(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "protocol.yaml"
    path.write_bytes(b"frozen: true\n")
    result = runner.invoke(app, ["protocol", "lock", "--config", str(path)])
    assert result.exit_code == 1
    assert "Cannot lock protocol" in caplog.text
    assert not path.with_suffix(".lock").exists()


@pytest.mark.parametrize(
    ("arguments", "milestone"),
    [
        (["data", "download"], "M1"),
        (["data", "verify"], "M1"),
        (["sleeves", "report", "--dev-only"], "M3"),
        (["calibrate", "lambda", "--dev-only"], "M3"),
        (["calibrate", "epochs", "--dev-only"], "M4c"),
        (["walkforward"], "M5"),
        (["evaluate", "--run", "example"], "M6a"),
    ],
)
def test_command_stubs(
    arguments: list[str], milestone: str, caplog: pytest.LogCaptureFixture
) -> None:
    result = runner.invoke(app, arguments)
    assert result.exit_code == 1
    assert f"not implemented (milestone {milestone})" in caplog.text


@pytest.mark.parametrize("group", [[], ["data"], ["sleeves"], ["calibrate"], ["protocol"]])
def test_command_help(group: list[str]) -> None:
    result = runner.invoke(app, [*group, "--help"])
    assert result.exit_code == 0
    assert "Usage" in result.output


def test_no_hardcoded_research_constants() -> None:
    source = Path(__file__).resolve().parents[1] / "src" / "aatc"
    forbidden = {126, 63, 0.60, 5e-4}
    for path in source.rglob("*.py"):
        if path.name == "config.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
                assert node.value not in forbidden, f"Research constant in {path}:{node.lineno}"
