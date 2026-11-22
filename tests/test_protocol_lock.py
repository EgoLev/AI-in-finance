"""Protocol locking requires a complete frozen design and preserves raw bytes."""

from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from aatc.cli import app
from aatc.config import protocol_sha256

pytestmark = pytest.mark.unit
runner = CliRunner()


def test_lock_refuses_draft(tmp_path):
    path = tmp_path / "protocol.yaml"
    raw = yaml.safe_load(Path("configs/protocol.yaml").read_text(encoding="utf-8"))
    raw["frozen"] = False
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    result = runner.invoke(app, ["protocol", "lock", "--config", str(path)])
    assert result.exit_code != 0
    assert "frozen: true" in result.output
    assert not path.with_suffix(".lock").exists()


def test_frozen_lock_hash(tmp_path):
    path = tmp_path / "protocol.yaml"
    raw = yaml.safe_load(Path("configs/protocol.yaml").read_text(encoding="utf-8"))
    raw["frozen"] = True
    raw["training"]["lambda"] = raw["training"]["lambda_grid"][0]
    raw["training"]["epochs"] = dict.fromkeys(
        raw["training"]["epochs"], raw["training"]["epoch_grid"][0]
    )
    raw["training"]["optimizers"] = {
        name: {
            "lr": raw["training"]["lr_grid"][0],
            "weight_decay": raw["training"]["weight_decay_grid"][0],
        }
        for name in raw["training"]["optimizers"]
    }
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    original = path.read_bytes()
    result = runner.invoke(app, ["protocol", "lock", "--config", str(path)])
    assert result.exit_code == 0, result.output
    assert path.read_bytes() == original
    assert path.with_suffix(".lock").read_text(encoding="utf-8").strip() == protocol_sha256(path)


def test_evaluate_dispatch_and_missing_run(monkeypatch):
    from aatc.evaluation import primary

    seen = []
    monkeypatch.setattr(primary, "write_primary", lambda run: seen.append(run))
    result = runner.invoke(app, ["evaluate", "--run", "test"])
    assert result.exit_code == 0 and seen == ["test"]

    def missing(run):
        raise FileNotFoundError("missing run " + run)

    monkeypatch.setattr(primary, "write_primary", missing)
    result = runner.invoke(app, ["evaluate", "--run", "test"])
    assert result.exit_code != 0 and "missing run test" in result.output


def test_help_tree():
    for command in [[], ["data"], ["sleeves"], ["calibrate"], ["protocol"]]:
        result = runner.invoke(app, [*command, "--help"])
        assert result.exit_code == 0


def test_no_hardcoded_research_literals():
    import re

    pattern = re.compile(r"(?<![\w.])(?:126|63|0\.60|5e-4)(?![\w.])")
    for path in Path("src/aatc").rglob("*.py"):
        if path.name != "config.py":
            assert not pattern.search(path.read_text(encoding="utf-8")), str(path)
