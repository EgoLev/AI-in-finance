"""Study 5 freeze lock: hashing, Freeze A/B rules, the lock of the real files (PROTOCOL 13)."""

import importlib.util
import json
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

SPEC = importlib.util.spec_from_file_location("study5_lock", "scripts/study5_lock.py")
assert SPEC is not None and SPEC.loader is not None
lock_tool = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(lock_tool)

TASKS = lock_tool.TUNED_TASKS


def config_text(frozen: bool, tuned: bool, extra: int = 1) -> str:
    slot = (
        {"lr": 0.001, "weight_decay": 0.0, "epochs": 100}
        if tuned
        else dict.fromkeys(("lr", "weight_decay", "epochs"))
    )
    data = {
        "frozen": frozen,
        "other": extra,
        "training": {"epochs_grid": [50], "tuned": dict.fromkeys(TASKS, slot)},
    }
    return yaml.safe_dump(data, sort_keys=True)


def make(tmp_path: Path, frozen: bool = True, tuned: bool = False) -> tuple[Path, Path, Path]:
    protocol, config, lock = (
        tmp_path / "PROTOCOL.md",
        tmp_path / "study5.yaml",
        tmp_path / "study5.lock",
    )
    protocol.write_bytes(b"line one\nline two\n")
    config.write_bytes(config_text(frozen, tuned).encode("utf-8"))
    return protocol, config, lock


def test_hash_is_the_same_for_lf_and_crlf(tmp_path: Path) -> None:
    lf, crlf = tmp_path / "lf.md", tmp_path / "crlf.md"
    lf.write_bytes(b"a\nb\n")
    crlf.write_bytes(b"a\r\nb\r\n")
    assert lock_tool.file_sha256(lf) == lock_tool.file_sha256(crlf)


def test_config_hash_without_tuned_ignores_only_the_tuned_block(tmp_path: Path) -> None:
    _, config, _ = make(tmp_path)
    before = lock_tool.config_without_tuned_sha256(config)
    config.write_bytes(config_text(True, True).encode("utf-8"))
    assert lock_tool.config_without_tuned_sha256(config) == before
    config.write_bytes(config_text(True, True, extra=2).encode("utf-8"))
    assert lock_tool.config_without_tuned_sha256(config) != before


def test_freeze_a_then_b_and_every_violation_is_refused(tmp_path: Path) -> None:
    protocol, config, lock = make(tmp_path)
    record = lock_tool.write_lock("A", protocol, config, lock)
    assert record["freeze"] == "A" and lock_tool.check_lock(protocol, config, lock)["freeze"] == "A"
    # Freeze B before the tuned slots are filled is refused.
    with pytest.raises(ValueError, match="tuned slots"):
        lock_tool.write_lock("B", protocol, config, lock)
    # Fill the tuned block: allowed for Freeze B, and Freeze A would no longer verify.
    config.write_bytes(config_text(True, True).encode("utf-8"))
    with pytest.raises(ValueError, match="mismatch"):
        lock_tool.check_lock(protocol, config, lock)
    record = lock_tool.write_lock("B", protocol, config, lock)
    assert record["freeze"] == "B" and lock_tool.check_lock(protocol, config, lock)["freeze"] == "B"
    assert record["freeze_a"]["protocol_sha256"] == lock_tool.file_sha256(protocol)
    # A later change of the protocol or of the config outside `tuned` is detected, not re-lockable.
    protocol.write_bytes(b"changed\n")
    with pytest.raises(ValueError):
        lock_tool.check_lock(protocol, config, lock)
    with pytest.raises(ValueError, match="protocol changed"):
        lock_tool.write_lock("B", protocol, config, lock)
    protocol.write_bytes(b"line one\nline two\n")
    config.write_bytes(config_text(True, True, extra=2).encode("utf-8"))
    with pytest.raises(ValueError):
        lock_tool.check_lock(protocol, config, lock)
    with pytest.raises(ValueError, match=r"outside training\.tuned"):
        lock_tool.write_lock("B", protocol, config, lock)


def test_freeze_a_can_be_amended_until_freeze_b(tmp_path: Path) -> None:
    protocol, config, lock = make(tmp_path)
    first = lock_tool.write_lock("A", protocol, config, lock)
    assert "amendments" not in first
    protocol.write_bytes(b"line one\nline two\namended\n")
    second = lock_tool.write_lock("A", protocol, config, lock)
    assert [a["protocol_sha256"] for a in second["amendments"]] == [first["protocol_sha256"]]
    assert second["freeze_a"]["protocol_sha256"] == lock_tool.file_sha256(protocol)
    assert lock_tool.check_lock(protocol, config, lock)["freeze"] == "A"
    config.write_bytes(config_text(True, True).encode("utf-8"))
    third = lock_tool.write_lock("B", protocol, config, lock)
    assert third["freeze"] == "B"
    assert [a["protocol_sha256"] for a in third["amendments"]] == [first["protocol_sha256"]]
    config.write_bytes(config_text(True, False).encode("utf-8"))
    with pytest.raises(ValueError, match="no longer be amended"):
        lock_tool.write_lock("A", protocol, config, lock)


def test_post_freeze_b_amendment_keeps_history_and_forbids_tuned_changes(tmp_path: Path) -> None:
    from aatc.study5.config import verify_freeze

    protocol, config, lock = make(tmp_path)
    first = lock_tool.write_lock("A", protocol, config, lock)
    protocol.write_bytes(b"line one\nline two\namended a\n")
    lock_tool.write_lock("A", protocol, config, lock)
    config.write_bytes(config_text(True, True).encode("utf-8"))
    freeze_b = lock_tool.write_lock("B", protocol, config, lock)
    # Post-Freeze-B amendment updates protocol + non-tuned config while keeping tuned identical.
    protocol.write_bytes(b"line one\nline two\namended b\n")
    config.write_bytes(config_text(True, True, extra=2).encode("utf-8"))
    amended = lock_tool.amend_freeze_b("D-118", protocol, config, lock)
    assert amended["freeze"] == "B"
    assert amended["post_freeze_b_amendment"]["decision"] == "D-118"
    assert amended["freeze_a"] == freeze_b["freeze_a"]
    assert [a["protocol_sha256"] for a in amended["amendments"]] == [
        first["protocol_sha256"],
        freeze_b["protocol_sha256"],
    ]
    assert lock_tool.check_lock(protocol, config, lock) == amended
    assert verify_freeze(config, protocol, lock) == amended
    # Mutating training.tuned is refused both by amend_freeze_b and by check_lock/verify_freeze.
    mutated = yaml.safe_load(config.read_bytes().decode("utf-8"))
    mutated["training"]["tuned"]["A1"]["epochs"] = 999
    config.write_bytes(yaml.safe_dump(mutated, sort_keys=True).encode("utf-8"))
    with pytest.raises(ValueError, match=r"training\.tuned changed"):
        lock_tool.amend_freeze_b("D-119", protocol, config, lock)
    with pytest.raises(ValueError, match="lock mismatch"):
        lock_tool.check_lock(protocol, config, lock)
    with pytest.raises(ValueError, match="lock mismatch"):
        verify_freeze(config, protocol, lock)


def test_the_config_must_be_marked_frozen_and_freeze_a_needs_empty_tuned(tmp_path: Path) -> None:
    protocol, config, lock = make(tmp_path, frozen=False)
    with pytest.raises(ValueError, match="frozen: true"):
        lock_tool.write_lock("A", protocol, config, lock)
    config.write_bytes(config_text(True, True).encode("utf-8"))
    with pytest.raises(ValueError, match="empty"):
        lock_tool.write_lock("A", protocol, config, lock)


def test_real_lock_matches_the_real_files() -> None:
    lock = Path("configs/study5.lock")
    if not lock.exists():
        pytest.skip("Study 5 is not frozen yet (no configs/study5.lock)")
    record = lock_tool.check_lock()
    assert record["freeze"] in ("A", "B")
    assert json.loads(lock.read_text("utf-8"))["freeze_a"][
        "protocol_sha256"
    ] == lock_tool.file_sha256(Path("docs/study5/PROTOCOL.md"))
