"""Family L configuration, Freeze L-A/L-B lock rules, and core Freeze B preservation."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from aatc.study5.family_l_config import (
    FAMILY_L_CONFIG_PATH,
    FAMILY_L_LOCK_PATH,
    FAMILY_L_PROTOCOL_PATH,
    FamilyLConfig,
    family_l_tuned_complete,
    load_family_l_config,
    require_family_l_frozen,
    verify_family_l_freeze,
)

pytestmark = pytest.mark.unit

SPEC = importlib.util.spec_from_file_location(
    "study5_family_l_lock", "scripts/study5_family_l_lock.py"
)
assert SPEC is not None and SPEC.loader is not None
lock_tool = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(lock_tool)


EMPTY_L_TUNED = (
    "tuned:\n"
    "  L1: { alpha_per_obs: null }\n"
    "  L2: { max_iter: null, learning_rate: null, max_leaf_nodes: null }\n"
    "  L3: { max_depth: null, max_features: null }\n"
)


def empty_la_yaml_bytes(source: Path = Path(FAMILY_L_CONFIG_PATH)) -> bytes:
    """Build a Freeze L-A copy of `study5_family_l.yaml` independent of live repo state."""
    text = source.read_bytes().decode("utf-8").replace("\r\n", "\n")
    head, _ = text.split("\ntuned:\n", 1)
    head = head.replace('version: "5.0-family-l-b"', 'version: "5.0-family-l-a"', 1)
    return (head + "\n" + EMPTY_L_TUNED).encode("utf-8")


def write_freeze_la_files(root: Path) -> dict[str, object]:
    """Populate `root` with a temporary Freeze L-A config, protocol, lock script, and LA lock."""
    for rel in ("scripts/study5_family_l_lock.py", FAMILY_L_PROTOCOL_PATH):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(rel, root / rel)
    cfg = root / FAMILY_L_CONFIG_PATH
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_bytes(empty_la_yaml_bytes())
    lock = root / FAMILY_L_LOCK_PATH
    lock.unlink(missing_ok=True)
    return dict(lock_tool.write_lock("LA", root / FAMILY_L_PROTOCOL_PATH, cfg, lock))


def _filled_config(base: dict[str, object]) -> dict[str, object]:
    out = yaml.safe_load(yaml.safe_dump(base))
    out["version"] = "5.0-family-l-b"
    out["tuned"] = {
        "L1": {"alpha_per_obs": 0.1},
        "L2": {"max_iter": 100, "learning_rate": 0.03, "max_leaf_nodes": 7},
        "L3": {"max_depth": 5, "max_features": 0.33},
    }
    return out


def test_real_family_l_config_and_lock_verify() -> None:
    cfg = load_family_l_config()
    raw = yaml.safe_load(Path(FAMILY_L_CONFIG_PATH).read_bytes())
    assert cfg.model_dump(mode="json") == raw
    assert cfg.allocation.tilt_strength == 4.0
    assert cfg.tasks == ("L1", "L2", "L3")
    assert cfg.inference.holm_family_l == (
        "HL1_B0",
        "HL2_B0",
        "HL3_B0",
        "HA1_L1",
        "HA1_L2",
        "HA1_L3",
    )
    require_family_l_frozen(cfg)
    assert family_l_tuned_complete(cfg)
    live_lock = verify_family_l_freeze()
    assert live_lock == lock_tool.check_lock()
    assert live_lock["freeze"] == "LB"
    data = cfg.model_dump()
    data["frozen"] = False
    with pytest.raises(ValueError, match="frozen"):
        require_family_l_frozen(FamilyLConfig.model_validate(data))
    data["frozen"] = True
    data["tuned"]["L2"] = {"max_iter": 50, "learning_rate": None, "max_leaf_nodes": None}
    with pytest.raises(ValidationError):
        FamilyLConfig.model_validate(data)


def test_freeze_la_to_lb_lifecycle_and_violation_refusals(tmp_path: Path) -> None:
    protocol = tmp_path / "PROTOCOL_FAMILY_L.md"
    config = tmp_path / "study5_family_l.yaml"
    lock = tmp_path / "study5_family_l.lock"
    protocol.write_bytes(Path(FAMILY_L_PROTOCOL_PATH).read_bytes())
    la_bytes = empty_la_yaml_bytes()
    raw = yaml.safe_load(la_bytes.decode("utf-8"))
    config.write_bytes(la_bytes)
    assert not family_l_tuned_complete(load_family_l_config(config))

    first = lock_tool.write_lock("LA", protocol, config, lock)
    assert first["freeze"] == "LA"
    assert verify_family_l_freeze(config, protocol, lock) == first

    with pytest.raises(ValueError, match="tuned slots"):
        lock_tool.write_lock("LB", protocol, config, lock)

    filled = _filled_config(raw)
    config.write_bytes(yaml.safe_dump(filled, sort_keys=False).encode("utf-8"))
    assert family_l_tuned_complete(load_family_l_config(config))
    second = lock_tool.write_lock("LB", protocol, config, lock)
    assert second["freeze"] == "LB"
    assert len(second["amendments"]) == 1
    assert second["amendments"][0]["config_sha256"] == first["config_sha256"]
    assert verify_family_l_freeze(config, protocol, lock) == second

    # CRLF equivalence
    crlf = config.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    config.write_bytes(crlf)
    assert verify_family_l_freeze(config, protocol, lock)["freeze"] == "LB"

    # Re-running write_lock("LB") on unchanged files is idempotent (same bytes and record)
    lock_bytes = lock.read_bytes()
    assert lock_tool.write_lock("LB", protocol, config, lock) == second
    assert lock.read_bytes() == lock_bytes
    assert (
        lock_tool.write_lock(
            "LB",
            protocol,
            config,
            lock,
            config_bytes=crlf.replace(b"\r\n", b"\n"),
            write=False,
        )
        == second
    )
    assert lock.read_bytes() == lock_bytes

    # Changing a tuned slot after Freeze LB is refused and leaves the lock unchanged
    changed_tuned = yaml.safe_load(yaml.safe_dump(filled))
    changed_tuned["tuned"]["L1"]["alpha_per_obs"] = 10.0
    config.write_bytes(yaml.safe_dump(changed_tuned, sort_keys=False).encode("utf-8"))
    with pytest.raises(ValueError, match="Freeze LB is already written"):
        lock_tool.write_lock("LB", protocol, config, lock)
    assert lock.read_bytes() == lock_bytes

    # Mutating outside tuned is also refused
    tampered = yaml.safe_load(yaml.safe_dump(filled))
    tampered["allocation"]["tilt_strength"] = 2.0
    config.write_bytes(yaml.safe_dump(tampered, sort_keys=False).encode("utf-8"))
    with pytest.raises(ValueError, match="Freeze LB is already written"):
        lock_tool.write_lock("LB", protocol, config, lock)
    with pytest.raises(ValueError, match="mismatch"):
        verify_family_l_freeze(config, protocol, lock)


def test_core_lock_freeze_b_recipes_and_study2_freeze_untouched() -> None:
    protected = (
        "configs/study5.yaml",
        "docs/study5/PROTOCOL.md",
        "configs/study5.lock",
        "pyproject.toml",
        "uv.lock",
        "docs/study2/freeze.json",
    )
    for rel in protected:
        expected = subprocess.check_output(["git", "show", f"4f7d0d6:{rel}"]).replace(
            b"\r\n", b"\n"
        )
        actual = Path(rel).read_bytes().replace(b"\r\n", b"\n")
        assert actual == expected, f"protected core file modified: {rel}"

    freeze_b = yaml.safe_load(
        subprocess.check_output(["git", "show", "9b9db87:configs/study5.yaml"]).decode("utf-8")
    )
    current_core = yaml.safe_load(Path("configs/study5.yaml").read_bytes().decode("utf-8"))
    assert current_core["training"]["tuned"] == freeze_b["training"]["tuned"]
    assert current_core["training"]["a1s"] == freeze_b["training"]["a1s"]
    assert Path(FAMILY_L_LOCK_PATH).exists()
