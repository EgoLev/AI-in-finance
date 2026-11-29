"""Configuration completeness and compatibility with the Freeze A authoring tool."""

import importlib.util
import json
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from aatc.study5.config import StudyConfig, load_config, require_frozen, verify_freeze

pytestmark = pytest.mark.unit

CONFIG = Path("configs/study5.yaml")
PROTOCOL = Path("docs/study5/PROTOCOL.md")
LOCK = Path("configs/study5.lock")


def test_complete_typed_design_and_real_run_guard() -> None:
    config = load_config()
    assert config.model_dump(mode="json", by_alias=True) == yaml.safe_load(CONFIG.read_bytes())
    assert config.version == "5.0-freeze-b-d118"
    assert config.inference.holm_family_s == ("HS1", "HS2")
    assert "A1S" in config.controls.variants
    assert config.controls.generator.planted_ic == 0.10
    assert config.loss.lambda_ == 0.5
    assert config.training.tuned.M5b.epochs == 800  # Freeze B (D-116)
    require_frozen(config)
    data = config.model_dump()
    data["frozen"] = False
    with pytest.raises(ValueError, match="frozen"):
        require_frozen(StudyConfig.model_validate(data))
    with pytest.raises(ValidationError, match="frozen"):
        config.training.threads_per_worker = 3
    for key in ("unexpected", "lr"):
        invalid = config.model_dump()
        invalid["training"]["tuned"]["A1"][key] = "invalid"
        with pytest.raises(ValidationError):
            StudyConfig.model_validate(invalid)


def test_freeze_matches_lock_script() -> None:
    spec = importlib.util.spec_from_file_location("study5_lock", "scripts/study5_lock.py")
    assert spec is not None and spec.loader is not None
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    assert verify_freeze(CONFIG, PROTOCOL, LOCK) == script.check_lock(PROTOCOL, CONFIG, LOCK)


def test_freeze_rejects_corrupt_nested_digest(tmp_path: Path) -> None:
    record = json.loads(LOCK.read_bytes())
    record["freeze_a"]["config_without_tuned_sha256"] = "0" * 64
    lock = tmp_path / "study5.lock"
    lock.write_bytes(json.dumps(record).encode("utf-8"))
    with pytest.raises(ValueError, match="Freeze A"):
        verify_freeze(CONFIG, PROTOCOL, lock)


@pytest.mark.parametrize("change_config", [True, False])
def test_freeze_accepts_crlf_and_rejects_changed_bytes(tmp_path: Path, change_config: bool) -> None:
    source = CONFIG if change_config else PROTOCOL
    copy = tmp_path / source.name
    crlf = source.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    copy.write_bytes(crlf)
    paths = (copy, PROTOCOL, LOCK) if change_config else (CONFIG, copy, LOCK)
    assert verify_freeze(*paths)["freeze"] == "B"
    copy.write_bytes(crlf + b"# edit\r\n")
    with pytest.raises(ValueError, match="config_sha256" if change_config else "protocol_sha256"):
        verify_freeze(*paths)
