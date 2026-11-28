"""Freeze L-B consumes only clean, complete, dual-lock tuning artifacts."""

import importlib.util
import json
import shutil

import numpy as np
import pytest
from test_s5_runs import run_manifest

from aatc.study5 import family_l, provenance, runs
from aatc.study5.config import load_config
from aatc.study5.family_l_config import combined_lock_sha256, load_family_l_config
from aatc.study5.units import UnitStore

pytestmark = pytest.mark.unit


def freezer():
    spec = importlib.util.spec_from_file_location("review_freeze_l", "scripts/study5_freeze_l.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tuning_checkout(tmp_path, monkeypatch):
    root = tmp_path / "checkout"
    for name in (
        "scripts/study5_lock.py",
        "scripts/study5_family_l_lock.py",
        "scripts/study5_freeze_l.py",
        "configs/study5.yaml",
        "configs/study5.lock",
        "docs/study5/PROTOCOL.md",
        "configs/study5_family_l.yaml",
        "configs/study5_family_l.lock",
        "docs/study5/PROTOCOL_FAMILY_L.md",
        "environments/study5-family-l/uv.lock",
    ):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(name, root / name)
    monkeypatch.setattr(runs, "input_hashes", lambda *args: {})
    core = load_config(root / "configs/study5.yaml")
    l_cfg = load_family_l_config(root / "configs/study5_family_l.yaml")
    core_lock = json.loads((root / "configs/study5.lock").read_bytes())
    l_lock = json.loads((root / "configs/study5_family_l.lock").read_bytes())
    folder = root / "results/study5/runs/tuning_l"
    store = UnitStore(folder)
    units = family_l.tuning_l_units(l_cfg, core)
    for unit in units:
        store.write(
            unit,
            {"validation": np.array([0.1])},
            {
                "git_sha": "a" * 40,
                "lock_sha256": combined_lock_sha256(root),
            },
        )
    manifest = run_manifest(
        root,
        l_lock["config_sha256"],
        l_lock["protocol_sha256"],
        combined_lock_sha256(root),
        runs._dual_lock_binding(root, core_lock, l_lock),
    )
    (folder / "manifest.json").write_bytes(json.dumps(manifest).encode("utf-8"))
    session = folder / "sessions" / "recorded"
    session.mkdir(parents=True)
    (session / "start.json").write_bytes(
        json.dumps({"time": "2026-01-01", "dirty": False}).encode("utf-8")
    )
    (session / "end.json").write_bytes(json.dumps({"reason": "completed"}).encode("utf-8"))
    return root, folder, units, manifest


@pytest.mark.parametrize(
    "defect", ["missing", "dirty", "scratch", "source", "lock", "environment", "package"]
)
def test_initial_freeze_rejects_incomplete_tuning_provenance(tmp_path, monkeypatch, defect):
    root, folder, units, manifest = tuning_checkout(tmp_path, monkeypatch)
    path = folder / "manifest.json"
    if defect == "missing":
        path.unlink()
    elif defect == "source":
        store = UnitStore(folder)
        arrays, meta = store.read(units[0])
        (folder / units[0].relative_path).unlink()
        store.write(units[0], arrays, {**meta, "git_sha": "b" * 40})
    else:
        if defect == "dirty":
            manifest["dirty"] = True
        elif defect == "scratch":
            manifest["scratch"] = True
        elif defect == "lock":
            manifest["core_lock_sha256"] = "0" * 64
        elif defect == "environment":
            manifest.pop("family_l_env_lock_sha256")
        else:
            manifest["packages"].pop("scipy")
        path.write_bytes(json.dumps(manifest).encode("utf-8"))
    before = [
        (root / name).read_bytes()
        for name in (
            "configs/study5_family_l.yaml",
            "configs/study5_family_l.lock",
        )
    ]
    with pytest.raises(ValueError, match=r"provenance|environment"):
        freezer().apply_freeze_l(root, apply=True)
    assert before == [
        (root / name).read_bytes()
        for name in (
            "configs/study5_family_l.yaml",
            "configs/study5_family_l.lock",
        )
    ]


def test_freeze_validates_transition_before_either_write(tmp_path, monkeypatch):
    root, _, _, _ = tuning_checkout(tmp_path, monkeypatch)
    protocol = root / "docs/study5/PROTOCOL_FAMILY_L.md"
    protocol.write_bytes(protocol.read_bytes() + b"\nUnregistered change.\n")
    config = root / "configs/study5_family_l.yaml"
    lock = root / "configs/study5_family_l.lock"
    before = config.read_bytes(), lock.read_bytes()
    with pytest.raises((ValueError, RuntimeError)):
        freezer().apply_freeze_l(root, apply=True)
    assert (config.read_bytes(), lock.read_bytes()) == before


def test_initial_freeze_accepts_complete_provenance_and_preserves_core(tmp_path, monkeypatch):
    root, _, _, _ = tuning_checkout(tmp_path, monkeypatch)
    before = provenance.lock_sha256(root)
    assert freezer().apply_freeze_l(root, apply=True)["lock"]["freeze"] == "LB"
    assert provenance.lock_sha256(root) == before


def test_low_level_cli_cannot_bypass_tuning_validation(tmp_path, monkeypatch):
    root, folder, _, _ = tuning_checkout(tmp_path, monkeypatch)
    config = root / "configs/study5_family_l.yaml"
    summary = family_l.summarise_tuning_l(
        folder, load_family_l_config(config), load_config(root / "configs/study5.yaml")
    )
    # A manually filled YAML used to let the alternate CLI skip the tuning artifact entirely.
    config.write_bytes(
        config.read_bytes().split(b"\ntuned:\n")[0]
        + b"\n"
        + family_l.render_family_l_tuned_yaml(summary["tuned"]).encode("utf-8")
    )
    (folder / "manifest.json").unlink()
    lock = root / "configs/study5_family_l.lock"
    before = config.read_bytes(), lock.read_bytes()
    module = freezer()._lock_tool(root)
    monkeypatch.chdir(root)
    assert module.main(["--freeze", "LB"]) == 1
    assert (config.read_bytes(), lock.read_bytes()) == before


def test_alternate_freeze_cli_uses_the_validated_transition(tmp_path, monkeypatch):
    root, _, _, _ = tuning_checkout(tmp_path, monkeypatch)
    module = freezer()._lock_tool(root)
    monkeypatch.chdir(root)
    assert module.main(["--freeze", "LB"]) == 0
    assert json.loads((root / "configs/study5_family_l.lock").read_bytes())["freeze"] == "LB"


def test_verified_la_but_invalid_proposed_yaml_leaves_both_files_unchanged(tmp_path, monkeypatch):
    root, _, _, _ = tuning_checkout(tmp_path, monkeypatch)
    module = freezer()
    config = root / "configs/study5_family_l.yaml"
    lock = root / "configs/study5_family_l.lock"
    before = config.read_bytes(), lock.read_bytes()
    assert (
        module.verify_family_l_freeze(
            config,
            root / "docs/study5/PROTOCOL_FAMILY_L.md",
            lock,
        )["freeze"]
        == "LA"
    )
    original_render = module.render_family_l_tuned_yaml
    monkeypatch.setattr(
        module,
        "render_family_l_tuned_yaml",
        lambda tuned: (
            original_render(tuned) + "\nallocation: {tilt_strength: 5.0, rank_ties: average}\n"
        ),
    )
    tool = module._lock_tool(root)
    original_write = tool.write_lock
    calls = []

    def checked_write(*args, **kwargs):
        calls.append(kwargs["write"])
        assert (config.read_bytes(), lock.read_bytes()) == before
        return original_write(*args, **kwargs)

    monkeypatch.setattr(tool, "write_lock", checked_write)
    monkeypatch.setattr(module, "_lock_tool", lambda base: tool)
    with pytest.raises(ValueError, match="outside tuned"):
        module.apply_freeze_l(root, apply=True)
    assert calls == [False]
    assert (config.read_bytes(), lock.read_bytes()) == before


@pytest.mark.parametrize("reason", ["failed", "running", "missing"])
def test_freeze_requires_completed_last_tuning_session(tmp_path, monkeypatch, reason):
    root, folder, _, _ = tuning_checkout(tmp_path, monkeypatch)
    if reason != "missing":
        last = folder / "sessions" / "last"
        last.mkdir()
        (last / "start.json").write_bytes(
            json.dumps({"time": "2026-01-02", "dirty": False}).encode()
        )
        if reason == "failed":
            (last / "end.json").write_bytes(json.dumps({"reason": reason}).encode())
    else:
        (folder / "sessions/recorded/start.json").unlink()
        (folder / "sessions/recorded/end.json").unlink()
    config = root / "configs/study5_family_l.yaml"
    lock = root / "configs/study5_family_l.lock"
    before = config.read_bytes(), lock.read_bytes()
    with pytest.raises(ValueError, match=r"completed.*session"):
        freezer().apply_freeze_l(root, apply=True)
    assert (config.read_bytes(), lock.read_bytes()) == before
