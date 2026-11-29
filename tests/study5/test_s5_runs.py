"""Run plans, prerequisites, registration and the tuning summary."""

import hashlib
import importlib.util
import json
import pickle
import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from aatc.study5 import cli, provenance, runs, tuning
from aatc.study5.config import load_config
from aatc.study5.runner import RunSpec
from aatc.study5.tasks import TUNED_TASKS, tuning_size
from aatc.study5.units import Unit, UnitStore

pytestmark = pytest.mark.unit

SPEC = importlib.util.spec_from_file_location("study5_lock_for_runs", "scripts/study5_lock.py")
assert SPEC is not None and SPEC.loader is not None
lock_tool = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(lock_tool)

EMPTY_SLOT = "{ lr: null, weight_decay: null, epochs: null }"
FILLED_SLOT = "{ lr: 0.003, weight_decay: 0.0001, epochs: 200 }"


# ---------------------------------------------------------------------------------------------
# Plans
# ---------------------------------------------------------------------------------------------


def test_plan_sizes_follow_protocol_section_12() -> None:
    config = load_config()
    years_pre, years_test = 10, 26
    plans = {
        "tuning": (tuning.tuning_units(config), 8 * 9 * 3),
        "tuning_ext": (tuning.ext_units(config), 7 * 9 * 3),
        "pretest": (runs.pretest_units(config), years_pre * (8 * 5 + 1 + 5)),
        "forecaster": (runs.forecaster_units(config), years_test * 5),
        "walkforward": (runs.walkforward_units(config), years_test * (8 * 5 + 1)),
        "learning_curve": (runs.learning_curve_units(config), years_test * 2 * 4 * 5),
    }
    for name, (units, count) in plans.items():
        assert len(units) == count, name
        assert len(set(units)) == count, name
    assert sum(u.task == "B2" for u in plans["walkforward"][0]) == years_test
    assert {u.seed for u in plans["walkforward"][0] if u.task == "B2"} == {0}
    assert {u.fold for u in plans["pretest"][0]} == set(range(1990, 2000))
    assert {u.fold for u in plans["walkforward"][0]} == set(range(2000, 2026))
    assert {u.size for u in plans["learning_curve"][0]} == {"5", "10", "20", "40"}
    assert {u.fold for u in plans["tuning"][0]} == {1980}
    assert len({u.size for u in plans["tuning"][0]}) == 9


@pytest.mark.parametrize(
    "plan", [runs.pretest_units, runs.walkforward_units, runs.learning_curve_units]
)
def test_plans_are_ordered_by_fold(plan) -> None:
    folds = [u.fold for u in plan(load_config())]
    assert folds == sorted(folds)


def test_excluded_tasks_are_not_planned_but_b2_is_kept() -> None:
    config = load_config()
    units = runs.walkforward_units(config, {"M4", "A1"})
    assert not {"M4", "A1"} & {u.task for u in units}
    assert "B2" in {u.task for u in units}
    assert len(units) == 26 * (6 * 5 + 1)
    assert {u.task for u in runs.learning_curve_units(config, {"F1"})} == {"A1"}


def test_first_fold_only_keeps_1990_for_pretest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = RunSpec("pretest", runs.pretest_units(load_config()), lambda u: ({}, {}), 1024, 1)
    seen: list[RunSpec] = []
    monkeypatch.setattr(cli, "RUN_ROOT", tmp_path)
    monkeypatch.setitem(cli.RUNS, "pretest", lambda: spec)
    monkeypatch.setattr(cli, "execute", lambda s, folder, workers: seen.append(s) or _Report())
    result = CliRunner().invoke(cli.app, ["run", "pretest", "--first-fold-only"])
    assert result.exit_code == 0, result.output
    assert {u.fold for u in seen[0].units} == {1990}
    assert len(seen[0].units) == 8 * 5 + 1 + 5


class _Report:
    done, pending, reason, session_id = 0, 0, "completed", "x"


def test_runs_are_registered_and_controls_only_if_its_module_exists() -> None:
    expected = {"tuning", "tuning_ext", "pretest", "forecaster", "walkforward", "learning_curve"}
    assert expected <= set(cli.RUNS)
    assert ("controls" in cli.RUNS) == (
        importlib.util.find_spec("aatc.study5.controls") is not None
    )


def test_registered_test_runs_refuse_in_the_freeze_a_checkout(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    for name in ("pretest", "forecaster", "walkforward", "learning_curve"):
        with pytest.raises(RuntimeError, match="Freeze B"):
            runs.prerequisites(name, root)


# ---------------------------------------------------------------------------------------------
# Prerequisites
# ---------------------------------------------------------------------------------------------


def make_root(tmp_path: Path) -> Path:
    """A checkout-shaped folder with the real protocol, config and lock tool, locked at Freeze A."""
    root = tmp_path / "checkout"
    for name in (
        "scripts/study5_lock.py",
        "docs/study5/PROTOCOL.md",
        "configs/study5.yaml",
        "environments/study5-family-l/uv.lock",
    ):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(name, root / name)
    path = root / "configs/study5.yaml"
    original = path.read_text(encoding="utf-8")
    start, end = original.index("  tuned:"), original.index("forecaster:")
    empty = "  tuned:\n" + "".join(
        f"    {task}: "
        + (
            "{ lr: null, weight_decay: null, epochs: null, rho: null }"
            if task == "A1"
            else EMPTY_SLOT
        )
        + "\n"
        for task in TUNED_TASKS
    )
    path.write_text(original[:start] + empty + "\n" + original[end:], encoding="utf-8")
    lock_tool.write_lock(
        "A",
        root / "docs/study5/PROTOCOL.md",
        root / "configs/study5.yaml",
        root / "configs/study5.lock",
    )
    return root


def freeze_b(root: Path) -> None:
    path = root / "configs/study5.yaml"
    path.write_bytes(path.read_bytes().replace(EMPTY_SLOT.encode(), FILLED_SLOT.encode()))
    path.write_bytes(
        path.read_bytes().replace(
            b"{ lr: null, weight_decay: null, epochs: null, rho: null }",
            b"{ lr: 0.003, weight_decay: 0.0001, epochs: 200, rho: 0.0 }",
        )
    )
    lock_tool.write_lock(
        "B",
        root / "docs/study5/PROTOCOL.md",
        path,
        root / "configs/study5.lock",
    )


def write_verdict(root: Path, passed: dict[str, bool] | None = None) -> None:
    flags = dict.fromkeys((*TUNED_TASKS, "A1S"), True) | (passed or {})
    entries = {
        task: {
            "passed": flag,
            "positive_rate": 1.0,
            "noise_mean": 0.0,
            "noise_se": 0.1,
            "noise_rejections": 0,
        }
        for task, flag in flags.items()
    }
    path = root / "results/study5/runs/controls/verdict.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(entries), encoding="utf-8")
    lock = json.loads((root / "configs/study5.lock").read_bytes())
    path.with_name("verdict_meta.json").write_text(
        json.dumps(
            {"config_hash": lock["config_sha256"], "protocol_hash": lock["protocol_sha256"]}
        ),
        encoding="utf-8",
    )


def write_pretest(root: Path, config, skip: int = 0, session: str = "completed") -> None:
    run_dir = root / "results/study5/runs/pretest"
    store = UnitStore(run_dir)
    lock_sha = provenance.lock_sha256(root)
    for unit in runs.pretest_units(config)[skip:]:
        store.write(unit, {"rows": np.zeros(1, dtype=np.int64)}, valid_meta(config, lock_sha))
    lock = json.loads((root / "configs/study5.lock").read_bytes())
    manifest = run_manifest(root, lock["config_sha256"], lock["protocol_sha256"], lock_sha)
    (run_dir / "manifest.json").write_bytes(json.dumps(manifest).encode("utf-8"))
    end = run_dir / "sessions" / "s1" / "end.json"
    end.parent.mkdir(parents=True)
    (end.parent / "start.json").write_text(
        json.dumps({"time": "2020-01-01", "dirty": False}), encoding="utf-8"
    )
    end.write_text(json.dumps({"reason": session}), encoding="utf-8")
    lock = json.loads((root / "configs/study5.lock").read_bytes())
    (run_dir / "receipt.json").write_text(
        json.dumps(
            {
                "passed": True,
                "input_hashes": {},
                "config_hash": lock["config_sha256"],
                "protocol_hash": lock["protocol_sha256"],
                "lock_sha256": lock_sha,
                "git_sha": manifest["git_sha"],
                "manifest_sha256": hashlib.sha256(
                    (run_dir / "manifest.json").read_bytes()
                ).hexdigest(),
            }
        ),
        encoding="utf-8",
    )


def run_manifest(root, config_hash, protocol_hash, lock_hash, extra=None):
    from aatc.study5.runner import _package_versions, family_l_env_lock_sha256

    return {
        "git_sha": "a" * 40,
        "dirty": False,
        "scratch": False,
        "config_hash": config_hash,
        "protocol_hash": protocol_hash,
        "lock_sha256": lock_hash,
        "input_hashes": {},
        "packages": _package_versions(),
        "family_l_env_lock_sha256": family_l_env_lock_sha256(root),
        **(extra or {}),
    }


def valid_meta(config, lock_sha: str | None = None):
    n = config.data.industry_count
    meta: dict[str, object] = {"eval_missing": 0, "eval_active_min": n, "eval_active_max": n}
    if lock_sha is not None:
        meta["git_sha"] = "a" * 40
        meta["lock_sha256"] = lock_sha
    return meta


@pytest.mark.parametrize("defect", ["missing", "dirty", "source", "lock"])
def test_pretest_stamp_gate_validates_manifest(tmp_path, defect):
    unit = runs.Unit("A1", 1990, "all", 0)
    store = UnitStore(tmp_path)
    manifest = {"git_sha": "a" * 40, "dirty": False, "lock_sha256": "locked"}
    meta = {"git_sha": "a" * 40, "lock_sha256": "locked"}
    if defect == "dirty":
        manifest["dirty"] = True
    elif defect == "source":
        meta["git_sha"] = "b" * 40
    elif defect == "lock":
        manifest["lock_sha256"] = "stale"
    store.write(unit, {"rows": np.zeros(1, dtype=np.int64)}, meta)
    if defect != "missing":
        (tmp_path / "manifest.json").write_bytes(json.dumps(manifest).encode("utf-8"))
    with pytest.raises(provenance.ProvenanceError, match="provenance"):
        provenance.validate_run(tmp_path, [unit], {"lock_sha256": "locked"})


def test_freeze_a_suffices_for_tuning_only_and_controls_needs_freeze_b(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    for name in ("tuning", "tuning_ext"):
        assert runs.prerequisites(name, root).excluded == frozenset()
    for name in ("controls", "pretest", "forecaster", "walkforward", "learning_curve"):
        with pytest.raises(RuntimeError, match="Freeze B is required"):
            runs.prerequisites(name, root)
    freeze_b(root)
    assert runs.prerequisites("controls", root).excluded == frozenset()
    with pytest.raises(RuntimeError, match="unknown run"):
        runs.prerequisites("nonsense", root)


def test_a_changed_config_or_missing_lock_is_refused(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    config = root / "configs/study5.yaml"
    config.write_bytes(config.read_bytes().replace(b"replicates: 20", b"replicates: 21"))
    with pytest.raises(RuntimeError, match="freeze check failed"):
        runs.prerequisites("tuning", root)
    (root / "configs/study5.lock").unlink()
    with pytest.raises(RuntimeError, match="freeze check failed"):
        runs.prerequisites("tuning", root)


def test_controls_verdict_is_required_complete_and_not_a_double_failure(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    freeze_b(root)
    with pytest.raises(RuntimeError, match="verdict missing"):
        runs.prerequisites("pretest", root)
    path = root / "results/study5/runs/controls/verdict.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"A1": {"passed": True}}), encoding="utf-8")
    lock = json.loads((root / "configs/study5.lock").read_bytes())
    path.with_name("verdict_meta.json").write_text(
        json.dumps(
            {"config_hash": lock["config_sha256"], "protocol_hash": lock["protocol_sha256"]}
        ),
        encoding="utf-8",
    )
    assert runs.prerequisites("pretest", root).excluded == {*TUNED_TASKS, "A1S"} - {"A1"}
    path.write_text("{invalid", encoding="utf-8")
    with pytest.raises(RuntimeError, match="invalid controls verdict"):
        runs.prerequisites("pretest", root)
    write_verdict(root, {"A1": False, "F1": False})
    with pytest.raises(RuntimeError, match="S5-1"):
        runs.prerequisites("pretest", root)
    write_verdict(root, {"M4": False})
    assert runs.prerequisites("pretest", root).excluded == {"M4"}
    write_verdict(root)
    assert runs.prerequisites("pretest", root).excluded == frozenset()


def test_later_runs_need_a_complete_error_free_pretest(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(runs, "input_hashes", lambda config, root: {})
    root = make_root(tmp_path)
    freeze_b(root)
    write_verdict(root)
    config = load_config(root / "configs/study5.yaml")
    for name in ("forecaster", "walkforward", "learning_curve"):
        with pytest.raises(RuntimeError, match="pretest is not complete"):
            runs.prerequisites(name, root)
    write_pretest(root, config, skip=1)
    with pytest.raises(RuntimeError, match="pretest is not complete"):
        runs.prerequisites("walkforward", root)
    store = UnitStore(root / "results/study5/runs/pretest")
    store.write(
        runs.pretest_units(config)[0],
        {"rows": np.zeros(1, dtype=np.int64)},
        valid_meta(config, provenance.lock_sha256(root)),
    )
    assert runs.prerequisites("walkforward", root).config.version == config.version
    failed = root / "results/study5/runs/pretest/sessions/s1/end.json"
    failed.write_text(json.dumps({"reason": "failed"}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="pretest is not complete"):
        runs.prerequisites("forecaster", root)
    later = failed.parent.parent / "a-later"
    later.mkdir()
    (later / "start.json").write_text(
        json.dumps({"time": "2021-01-01", "dirty": False}), encoding="utf-8"
    )
    (later / "end.json").write_text(json.dumps({"reason": "completed"}), encoding="utf-8")
    assert runs.prerequisites("forecaster", root).config == config


def test_later_runs_reject_failed_receipt_and_stale_verdict(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(runs, "input_hashes", lambda config, root: {})
    root = make_root(tmp_path)
    freeze_b(root)
    write_verdict(root)
    write_pretest(root, load_config(root / "configs/study5.yaml"))
    receipt = root / "results/study5/runs/pretest/receipt.json"
    data = json.loads(receipt.read_bytes())
    data["passed"] = False
    receipt.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(RuntimeError, match="receipt"):
        runs.prerequisites("walkforward", root)
    data["passed"] = True
    data["protocol_hash"] = "stale"
    receipt.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(RuntimeError, match="receipt"):
        runs.prerequisites("forecaster", root)
    meta = root / "results/study5/runs/controls/verdict_meta.json"
    meta.write_text(
        json.dumps({"config_hash": "stale", "protocol_hash": "stale"}), encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="verdict_meta"):
        runs.prerequisites("pretest", root)
    meta.unlink()
    with pytest.raises(RuntimeError, match="verdict_meta"):
        runs.prerequisites("pretest", root)


def test_later_runs_reject_stale_pretest_unit_stamp(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(runs, "input_hashes", lambda config, root: {})
    root = make_root(tmp_path)
    freeze_b(root)
    write_verdict(root)
    config = load_config(root / "configs/study5.yaml")
    write_pretest(root, config)
    assert runs.prerequisites("walkforward", root).config == config
    # Tamper a single completed pretest unit stamp while leaving receipt.json valid.
    unit = runs.pretest_units(config)[0]
    run_dir = root / "results/study5/runs/pretest"
    (run_dir / unit.relative_path).unlink()
    UnitStore(run_dir).write(
        unit,
        {"rows": np.zeros(1, dtype=np.int64)},
        valid_meta(config, "0" * 64),
    )
    with pytest.raises(RuntimeError, match="provenance stamp mismatch"):
        runs.prerequisites("walkforward", root)


def test_write_pretest_receipt_calls_evaluator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from aatc.study5 import evaluate

    expected = {"passed": False, "hard_stops": ["S5-2"], "config_hash": "a", "protocol_hash": "b"}
    monkeypatch.setattr(evaluate, "pretest_check", lambda root: expected, raising=False)
    monkeypatch.setattr(runs, "load_config", lambda path: None)
    monkeypatch.setattr(runs, "input_hashes", lambda config, root: {"data": "digest"})
    path = runs.write_pretest_receipt(tmp_path)
    assert json.loads(path.read_text(encoding="utf-8")) == expected


def test_factories_build_specs_from_the_lock_and_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runs, "input_hashes", lambda config, root: {})
    root = make_root(tmp_path)
    spec = runs.tuning_run(root)
    lock = json.loads((root / "configs/study5.lock").read_bytes())
    assert spec.name == "tuning" and len(spec.units) == 216
    extended = runs.tuning_ext_run(root)
    assert extended.name == "tuning_ext" and len(extended.units) == 54 + 135
    assert runs.prerequisites("tuning_ext", root).lock == runs.prerequisites("tuning", root).lock
    assert extended.function.keywords["kind"] == "tuning_ext"
    config = load_config(root / "configs/study5.yaml")
    assert spec.peak_bytes == config.runtime.worker_peak_mib * 1024 * 1024
    assert spec.max_workers == config.runtime.max_workers
    assert (spec.config_hash, spec.protocol_hash) == (
        lock["config_sha256"],
        lock["protocol_sha256"],
    )
    assert list(spec.seeds) == [0, 1, 2, 3, 4]
    pickle.dumps(spec.function)
    freeze_b(root)
    write_verdict(root, {"M4": False})
    pretest = runs.pretest_run(root)
    assert pretest.name == "pretest" and len(pretest.units) == 10 * (7 * 5 + 1 + 5)
    assert all(u.task != "M4" for u in pretest.units)
    config = load_config(root / "configs/study5.yaml")
    write_pretest(root, config)
    # The pretest above was written for the plan without exclusions; M4 ones are surplus files.
    assert len(runs.walkforward_run(root).units) == 26 * (7 * 5 + 1)
    assert len(runs.forecaster_run(root).units) == 26 * 5
    assert len(runs.learning_curve_run(root).units) == 26 * 2 * 4 * 5
    assert runs.walkforward_run(root).name == "walkforward"


@pytest.mark.parametrize(
    "field,value", [("eval_missing", 1), ("eval_active_min", 1), ("eval_active_max", 1)]
)
def test_pretest_rejects_bad_evaluation_metadata(tmp_path: Path, field: str, value: int) -> None:
    config = load_config()
    unit = Unit("A1", 1990, "all", 0)
    meta = valid_meta(config) | {field: value}
    UnitStore(tmp_path).write(unit, {"rows": np.zeros(1, dtype=np.int64)}, meta)
    (tmp_path / "manifest.json").write_text("{}", encoding="utf-8")
    session = tmp_path / "sessions/s1"
    session.mkdir(parents=True)
    (session / "start.json").write_text('{"time":"2020"}', encoding="utf-8")
    (session / "end.json").write_text('{"reason":"completed"}', encoding="utf-8")
    assert not runs._plan_complete(tmp_path, [unit], config.data.industry_count)


def test_pretest_requires_all_industries(tmp_path: Path) -> None:
    config = load_config()
    unit = Unit("A1", 1990, "all", 0)
    store = UnitStore(tmp_path)
    store.write(unit, {"rows": np.zeros(1, dtype=np.int64)}, valid_meta(config))
    (tmp_path / "manifest.json").write_text("{}", encoding="utf-8")
    session = tmp_path / "sessions/s1"
    session.mkdir(parents=True)
    (session / "start.json").write_text('{"time":"2020"}', encoding="utf-8")
    (session / "end.json").write_text('{"reason":"completed"}', encoding="utf-8")
    assert runs._plan_complete(tmp_path, [unit], config.data.industry_count)
    other = tmp_path / "minimum"
    meta = valid_meta(config) | {
        "eval_active_min": config.panel.min_active_assets,
        "eval_active_max": config.panel.min_active_assets,
    }
    UnitStore(other).write(unit, {"rows": np.zeros(1, dtype=np.int64)}, meta)
    (other / "manifest.json").write_text("{}", encoding="utf-8")
    (other / "sessions").mkdir()
    shutil.copytree(session, other / "sessions/s1")
    assert not runs._plan_complete(other, [unit], config.data.industry_count)


def test_excluded_forecaster_has_nothing_to_run(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(runs, "input_hashes", lambda config, root: {})
    root = make_root(tmp_path)
    freeze_b(root)
    write_verdict(root, {"F1": False})
    write_pretest(root, load_config(root / "configs/study5.yaml"))
    with pytest.raises(ValueError, match="nothing to run"):
        runs.forecaster_run(root)


# ---------------------------------------------------------------------------------------------
# Tuning summary
# ---------------------------------------------------------------------------------------------

OFFSETS = (-0.125, 0.0, 0.125)  # exact in binary floating point: the seed mean is the base value


def write_tuning_units(run_dir: Path, config, best: dict[str, list[tuple[float, float, int]]]):
    """Base value 4; each task's `best` cells have 1 (all seeds) except a seed-0-only trap."""
    store = UnitStore(run_dir)
    epochs = list(config.training.epochs_grid)
    for task in TUNED_TASKS:
        cells = best[task]
        for lr, wd in tuning.grid(config):
            for seed in config.training.tuning_seeds:
                values = []
                for epoch in epochs:
                    value = 1.0 if (lr, wd, epoch) in cells else 4.0
                    if (task, lr, wd, epoch) == ("A1", 0.01, 0.001, 50):
                        value = [0.0, 8.0, 8.0][seed]  # best for seed 0, bad on average
                    values.append(value + OFFSETS[seed])
                arrays = {
                    "epochs": np.asarray(epochs, dtype=np.int64),
                    "validation": np.asarray(values),
                    "train_value": np.zeros(len(epochs)),
                }
                unit = Unit(task, 1980, tuning_size(lr, wd), seed)
                store.write(unit, arrays, {"lr": lr, "weight_decay": wd})
    ext = UnitStore(run_dir / "tuning_ext")
    for unit in tuning.rho_units(config):
        ext.write(
            unit,
            {
                "epochs": np.asarray(epochs),
                "validation": np.full(len(epochs), 5.0),
                "train_value": np.zeros(len(epochs)),
            },
            {},
        )


def test_summarise_selects_with_tie_order_boundary_and_all_tasks(tmp_path: Path) -> None:
    config = load_config()
    config = config.model_copy(
        update={"training": config.training.model_copy(update={"extension_tasks": ()})}
    )
    best = {
        "A1": [(0.003, 0.0001, 800)],  # boundary
        "F1": [(0.001, 0.0, 50)],
        "M1": [(0.003, 0.0001, 800), (0.001, 0.0, 400)],  # tie: fewer epochs wins
        "M2": [(0.01, 0.0, 100), (0.003, 0.0, 100)],  # tie: smaller lr wins
        "M3": [(0.003, 0.001, 200), (0.003, 0.0, 200)],  # tie: smaller weight decay wins
        "M4": [(0.01, 0.001, 400)],
        "M5a": [(0.001, 0.001, 100)],
        "M5b": [(0.003, 0.0, 50)],
    }
    write_tuning_units(tmp_path, config, best)
    result = tuning.summarise(tmp_path, config, ext_dir=tmp_path / "tuning_ext")
    assert list(result["tuned"]) == list(TUNED_TASKS)
    expected = {
        "A1": (0.003, 0.0001, 800),
        "F1": (0.001, 0.0, 50),
        "M1": (0.001, 0.0, 400),
        "M2": (0.003, 0.0, 100),
        "M3": (0.003, 0.0, 200),
        "M4": (0.01, 0.001, 400),
        "M5a": (0.001, 0.001, 100),
        "M5b": (0.003, 0.0, 50),
    }
    for task, (lr, wd, epochs) in expected.items():
        expected_slot = {"lr": lr, "weight_decay": wd, "epochs": epochs}
        if task == "A1":
            expected_slot["rho"] = 0.0
        assert result["tuned"][task] == expected_slot
    assert result["boundary"] == {task: task == "A1" for task in TUNED_TASKS}


def test_summarise_refuses_missing_units_and_wrong_checkpoints(tmp_path: Path) -> None:
    config = load_config()
    with pytest.raises(ValueError, match="missing tuning unit"):
        tuning.summarise(tmp_path, config)
    unit = tuning.tuning_units(config, ("A1",))[0]
    bad = {"epochs": np.asarray([1, 2]), "validation": np.zeros(2), "train_value": np.zeros(2)}
    other = tmp_path / "other"
    UnitStore(other).write(unit, bad, {"lr": 0.001, "weight_decay": 0.0})
    with pytest.raises(ValueError):
        tuning.summarise(other, config)


def test_render_yaml_matches_the_config_layout_and_parses(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    config = load_config(root / "configs/study5.yaml")
    config = config.model_copy(
        update={"training": config.training.model_copy(update={"extension_tasks": ()})}
    )
    lr, wd, epoch = (
        config.training.lr_grid[0],
        config.training.weight_decay_grid[1],
        config.training.epochs_grid[1],
    )
    write_tuning_units(tmp_path, config, {key: [(lr, wd, epoch)] for key in TUNED_TASKS})
    block = tuning.summarise(tmp_path, config, ext_dir=tmp_path / "tuning_ext")["tuned"]
    text = tuning.render_yaml(block)
    assert text.splitlines()[0] == "  tuned:"
    assert text.splitlines()[1] == (
        f"    A1: {{ lr: {lr}, weight_decay: {wd}, epochs: {epoch}, rho: 0.0 }}"
    )
    assert yaml.safe_load("training:\n" + text)["training"]["tuned"] == block
    assert "weight_decay: 1.0e-05" in tuning.render_yaml(
        {"A1": {"lr": 1e-3, "weight_decay": 1e-5, "epochs": 5}}
    )
    # The block drops into the real config and is a complete Freeze B block.
    path = root / "configs/study5.yaml"
    original = path.read_text(encoding="utf-8")
    start = original.index("  tuned:")
    end = original.index("forecaster:")
    patched = original[:start] + text + "\n" + original[end:]
    filled = tmp_path / "filled.yaml"
    filled.write_text(patched, encoding="utf-8")
    assert lock_tool.tuned_complete(filled)
    assert load_config(filled).training.tuned.A1.epochs == epoch
