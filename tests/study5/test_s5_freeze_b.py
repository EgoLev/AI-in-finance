"""Freeze B helper: the tuned block is replaced, nothing else in the config changes."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import yaml

ROOT = Path(__file__).resolve().parents[2]
TASKS = ("A1", "F1", "M1", "M2", "M3", "M4", "M5a", "M5b")


def _load(name: str, file: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_replace_tuned_block_changes_only_the_tuned_block(tmp_path: Path) -> None:
    helper = _load("study5_freeze_b_tool", "study5_freeze_b.py")
    lock = _load("study5_lock_tool_b", "study5_lock.py")
    frozen_text = (ROOT / "configs" / "study5.yaml").read_bytes().decode("utf-8")
    empty = "  tuned:\n" + "".join(
        f"    {t}: {{ lr: null, weight_decay: null, epochs: null"
        f"{', rho: null' if t == 'A1' else ''} }}\n"
        for t in TASKS
    )
    text = helper._replace_tuned_block(frozen_text, empty)  # the Freeze A shape of the config
    block = "  tuned:\n" + "".join(
        f"    {t}: {{ lr: 0.003, weight_decay: 0.0001, epochs: 200"
        f"{', rho: 0.0' if t == 'A1' else ''} }}\n"
        for t in TASKS
    )
    new_text = helper._replace_tuned_block(text, block)
    before = tmp_path / "before.yaml"
    after = tmp_path / "after.yaml"
    before.write_bytes(text.encode("utf-8"))
    after.write_bytes(new_text.encode("utf-8"))
    assert lock.config_without_tuned_sha256(before) == lock.config_without_tuned_sha256(after)
    assert lock.tuned_complete(after) and not lock.tuned_complete(before)
    parsed = yaml.safe_load(new_text)
    assert set(parsed["training"]["tuned"]) == set(TASKS)
    assert parsed["training"]["tuned"]["M5b"]["epochs"] == 200
