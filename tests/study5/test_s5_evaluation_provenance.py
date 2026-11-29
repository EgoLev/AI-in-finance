"""Offline checks for Study 5 evaluation provenance and table publication."""

import hashlib
import json
import re

import numpy as np
import pytest
from test_s5_evaluate import (
    CORE_LOCK,
    GIT_SHA,
    make_config,
    make_panel,
    write_evaluation_provenance,
    write_json,
)

from aatc.study5 import evaluate, provenance, runner, runs, tables
from aatc.study5.family_l_config import (
    FAMILY_L_CONFIG_PATH,
    FAMILY_L_LOCK_PATH,
    FAMILY_L_TASKS,
    combined_lock_sha256,
    family_l_lock_sha256,
    load_family_l_config,
)
from aatc.study5.folds import make_folds
from aatc.study5.tasks import ALLOCATOR_TASKS, FORECAST_TASK
from aatc.study5.units import Unit, UnitStore

pytestmark = pytest.mark.unit

EXCLUDED = {"M5b", "L3"}
L_LOCK = {"config_sha256": "lc", "protocol_sha256": "lp"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def change_json(path, **changes):
    write_json(path, {**read_json(path), **changes})


def report(phase="test", excluded=()):
    return {
        "phase": phase,
        "years": [2021, 2022],
        "excluded": sorted(excluded),
        "primary_holm": {},
        "secondary": {"HS1": {}, "HS2": {}, "by_year": [{"year": 2021}], "subperiods": []},
        "family_m": {"holm": {}},
        "h4": {},
        "hard_stops": {"s5_2": {"ok": True, "violations": []}, "s5_4": {"ok": True}},
    }


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    config = make_config()
    l_config = load_family_l_config()
    write_json(tmp_path / FAMILY_L_CONFIG_PATH, {})
    write_json(tmp_path / FAMILY_L_LOCK_PATH, L_LOCK)
    write_json(tmp_path / runner.FAMILY_L_ENV_LOCK_PATH, {"environment": "synthetic"})
    write_evaluation_provenance(tmp_path, config, EXCLUDED, l_config=l_config, l_lock=L_LOCK)

    run_root = tmp_path / tables.RUN_ROOT
    for name, tasks, lock in (
        ("controls", (*ALLOCATOR_TASKS, FORECAST_TASK), CORE_LOCK),
        ("controls_l", FAMILY_L_TASKS, L_LOCK),
    ):
        directory = run_root / name
        write_json(
            directory / "verdict.json", {task: {"passed": task not in EXCLUDED} for task in tasks}
        )
        lock_hash = provenance.lock_sha256(tmp_path)
        meta = {"config_hash": lock["config_sha256"], "protocol_hash": lock["protocol_sha256"]}
        manifest = {"git_sha": GIT_SHA, "dirty": False, "lock_sha256": lock_hash}
        if name == "controls_l":
            meta.update(
                core_config_hash=CORE_LOCK["config_sha256"],
                core_protocol_hash=CORE_LOCK["protocol_sha256"],
                core_lock_sha256=lock_hash,
                family_l_lock_sha256=family_l_lock_sha256(tmp_path),
                combined_lock_sha256=combined_lock_sha256(tmp_path),
            )
            manifest.update(meta, scratch=False, lock_sha256=meta["combined_lock_sha256"])
        write_json(directory / "verdict_meta.json", meta)
        write_json(directory / "manifest.json", manifest)
        write_json(directory / "completion.json", {"git_sha": GIT_SHA})
        for session in ("z", "a"):
            write_json(directory / "sessions" / session / "start.json", {})

    monkeypatch.setattr(tables, "load_config", lambda *args: config)
    monkeypatch.setattr(tables, "verify_freeze", lambda *args: CORE_LOCK)
    monkeypatch.setattr(tables, "load_family_l_config", lambda *args: l_config)
    monkeypatch.setattr(tables, "verify_family_l_freeze", lambda *args: L_LOCK)
    return config, run_root


@pytest.mark.parametrize(
    ("name", "defect", "reason"),
    [
        ("walkforward", "dirty", "dirty"),
        ("walkforward", "scratch", "scratch"),
        ("walkforward", "unstated_scratch", "scratch"),
        ("forecaster", "lock", "lock_sha256"),
        ("learning_curve", "inputs", "input_hashes"),
        ("walkforward", "dual_lock", "family_l_lock_sha256"),
        ("walkforward", "environment", "family_l_env_lock_sha256"),
        ("forecaster", "completion_missing", "completion.json"),
        ("forecaster", "completion_failed", "completion.json"),
        ("learning_curve", "session", "last session"),
        ("learning_curve", "unit_stamp", "stamp mismatch"),
        ("walkforward", "unit_missing", "missing unit"),
        ("pretest", "receipt_missing", "receipt.json"),
        ("pretest", "receipt_failed", "receipt.json"),
        ("pretest", "receipt_stale", "receipt.json"),
    ],
)
def test_provenance_failure_precedes_panel_and_table_output(
    checkout, tmp_path, monkeypatch, name, defect, reason
):
    config, root = checkout
    directory = root / name
    manifest = directory / "manifest.json"
    manifest_changes = {
        "dirty": {"dirty": True},
        "scratch": {"scratch": True},
        "lock": {"lock_sha256": "wrong"},
        "dual_lock": {"family_l_lock_sha256": "wrong"},
        "inputs": {"input_hashes": {}},
        "environment": {"family_l_env_lock_sha256": "wrong"},
    }
    if defect in manifest_changes:
        change_json(manifest, **manifest_changes[defect])
    elif defect == "unstated_scratch":
        doc = read_json(manifest)
        del doc["scratch"]
        write_json(manifest, doc)
    elif defect == "completion_missing":
        (directory / "completion.json").unlink()
    elif defect == "completion_failed":
        change_json(directory / "completion.json", passed=False)
    elif defect == "session":
        write_json(
            directory / "sessions" / "0-latest" / "start.json",
            {"time": "2021-01-01", "dirty": False},
        )
    elif defect == "unit_stamp":
        unit = runs.learning_curve_units(config)[0]
        store = UnitStore(directory)
        arrays, meta = store.read(unit)
        (directory / unit.relative_path).unlink()
        store.write(unit, arrays, {**meta, "git_sha": "b" * 40})
    elif defect == "unit_missing":
        (directory / runs.walkforward_units(config)[0].relative_path).unlink()
    elif defect == "receipt_missing":
        (directory / "receipt.json").unlink()
    elif defect == "receipt_failed":
        change_json(directory / "receipt.json", passed=False)
    elif defect == "receipt_stale":
        change_json(directory / "receipt.json", manifest_sha256="wrong")

    def premature(*args, **kwargs):
        pytest.fail("evaluation started before provenance validation")

    monkeypatch.setattr(tables, "build_panel", premature)
    monkeypatch.setattr(tables, "evaluate_all", premature)
    target = tmp_path / "output"
    pattern = rf"^provenance: .*[/\\]{name}: .*{re.escape(reason)}"
    with pytest.raises(provenance.ProvenanceError, match=pattern):
        tables.run_evaluation(tmp_path, target)
    assert not target.exists()


def test_pretest_evaluation_requires_its_own_completed_run(checkout, tmp_path, monkeypatch):
    _, root = checkout
    (root / "pretest" / "completion.json").unlink()

    def premature(*args, **kwargs):
        pytest.fail("pretest panel built before provenance validation")

    monkeypatch.setattr(tables, "build_panel", premature)
    target = tmp_path / "output"
    with pytest.raises(provenance.ProvenanceError, match=r"pretest.*completion\.json"):
        tables.run_evaluation(tmp_path, target, phase="pretest")
    assert not target.exists()


@pytest.mark.parametrize("phase", ["test", "pretest"])
def test_evaluation_manifest_names_and_hashes_its_sources(checkout, tmp_path, monkeypatch, phase):
    config, root = checkout
    if phase == "pretest":
        (root / "pretest" / "receipt.json").unlink()
        (root / "walkforward" / "manifest.json").unlink()
    for name in ("tuning", "tuning_ext"):
        write_json(root / name / "manifest.json", {"git_sha": GIT_SHA, "dirty": False})

    names = (
        {"pretest", "forecaster", "learning_curve", "walkforward"}
        if phase == "test"
        else {"pretest"}
    )
    expected = {
        name: (GIT_SHA, read_json(root / name / "manifest.json")["lock_sha256"]) for name in names
    }
    panel = object()

    def evaluate_stub(cfg, panel_arg, run_root, *, run_stamps, excluded, phase, **kwargs):
        assert cfg is config and panel_arg is panel and run_root == root
        assert run_stamps == expected and excluded == EXCLUDED
        results = report(phase, excluded)
        results["family_m"]["m5_gap"] = {"A1": {"gap": 0.0}, "M5a": {"gap": 0.0}}
        return results

    # A1 uses tuning_ext and M5a uses tuning in the diagnostics.
    tuned = config.training.tuned.model_copy(
        update={"A1": config.training.tuned.A1.model_copy(update={"rho": 0.01})}
    )
    config = config.model_copy(
        update={"training": config.training.model_copy(update={"tuned": tuned})}
    )
    monkeypatch.setattr(tables, "load_config", lambda *args: config)
    monkeypatch.setattr(tables, "build_panel", lambda *args, **kwargs: panel)
    monkeypatch.setattr(tables, "evaluate_all", evaluate_stub)
    monkeypatch.setattr(tables, "run_etf_continuity", lambda *args, **kwargs: [{"path": "A1"}])
    target = tmp_path / "output"
    tables.run_evaluation(tmp_path, target, phase=phase)

    index = read_json(target / "tables_manifest.json")
    assert index["phase"] == phase
    assert index["repository_git_sha"] is None  # reproducible: independent of HEAD
    assert index["excluded"] == sorted(EXCLUDED)
    assert index["locks"] == {
        "core_lock_sha256": provenance.lock_sha256(tmp_path),
        "family_l_lock_sha256": family_l_lock_sha256(tmp_path),
        "combined_lock_sha256": combined_lock_sha256(tmp_path),
    }
    sources = index["sources"]
    assert set(sources) == names | {"controls", "controls_l", "tuning", "tuning_ext"}
    for name, source in sources.items():
        manifest = read_json(root / name / "manifest.json")
        for key in ("git_sha", "dirty", "scratch", "lock_sha256", *index["locks"]):
            assert source[key] == manifest.get(key)
        assert source["manifest_sha256"] == sha(root / name / "manifest.json")
        completion = root / name / "completion.json"
        assert source["completion_sha256"] == (sha(completion) if completion.exists() else None)
    assert sources["controls"]["scratch"] is None
    assert sources["controls"]["sessions"] == ["a", "z"]
    for name in ("controls", "controls_l"):
        assert sources[name]["verdict_sha256"] == sha(root / name / "verdict.json")


def test_excluded_forecaster_run_is_not_required(checkout, tmp_path):
    config, root = checkout
    (root / "forecaster" / "manifest.json").unlink()
    manifests = runs.validate_consumed_runs(
        tmp_path,
        root,
        "test",
        config,
        CORE_LOCK,
        EXCLUDED | {"F1"},
        l_config=load_family_l_config(),
        l_lock=L_LOCK,
    )
    assert set(manifests) == {"pretest", "walkforward", "learning_curve"}


def test_load_task_checks_each_seed_when_a_stamp_is_given(tmp_path):
    store = UnitStore(tmp_path)
    lock = "lock"
    for seed, git in enumerate((GIT_SHA, "b" * 40)):
        store.write(
            Unit("A1", 2021, "all", seed),
            {"rows": np.array([0]), "weights": np.ones((1, 1))},
            {"git_sha": git, "lock_sha256": lock},
        )
    assert evaluate.load_task(tmp_path, "A1", [2021], [0, 1]).seeds == (0, 1)
    assert evaluate.load_task(
        tmp_path, "A1", [2021], [0], expected_stamp=(GIT_SHA, lock)
    ).seeds == (0,)
    with pytest.raises(provenance.ProvenanceError, match=r"all_s1.*stamp mismatch"):
        evaluate.load_task(tmp_path, "A1", [2021], [0, 1], expected_stamp=(GIT_SHA, lock))


def test_only_test_phase_has_registered_subperiods(tmp_path):
    config = make_config()
    panel = make_panel(config)
    pretest_rows = make_folds(panel, config, "pretest")[0].eval_rows
    pretest = evaluate.secondary(panel, config, pretest_rows, {}, phase="pretest")
    assert pretest["subperiods"] == []
    assert {row["year"] for row in pretest["by_year"]} == {config.split.pretest.first_year}

    results = report("pretest")
    results["secondary"] |= pretest
    out = tmp_path / "output"
    out.mkdir()
    stale = out / "secondary_subperiods.csv"
    stale.write_bytes(b"period\n2000-2012\n2013-2025\n")
    index_path = out / "tables_manifest.json"
    index_path.write_bytes(b'["secondary_subperiods.csv"]\n')
    tables.write_tables(results, out)
    assert not stale.exists()
    assert stale.name not in read_json(index_path)["files"]

    rows = np.concatenate([fold.eval_rows for fold in make_folds(panel, config, "test")])
    year = panel.year[rows]
    test = config.split.test
    midpoint = (test.first_year + test.last_year + 1) // 2
    old_periods = [
        (f"{test.first_year}-{midpoint - 1}", year < midpoint),
        (f"{midpoint}-{test.last_year}", year >= midpoint),
    ]
    expected = [
        {
            "path": name,
            "period": label,
            **evaluate.path_metrics_of(config, path, panel.rf[rows], mask),
        }
        for name, path in evaluate.build_paths(panel, config, rows, {}).items()
        for label, mask in old_periods
    ]
    assert evaluate.secondary(panel, config, rows, {}, phase="test")["subperiods"] == expected


def test_table_manifest_hashes_are_deterministic_and_track_byte_changes(tmp_path):
    results = report()
    path = tmp_path / "tables_manifest.json"
    names = tables.write_tables(results, tmp_path)
    before = path.read_bytes()
    original = json.loads(before)
    assert original["schema"] == "study5-tables-manifest-1"
    assert original["files"] == {name: sha(tmp_path / name) for name in names}
    assert path.name not in original["files"]

    tables.write_tables(results, tmp_path)
    assert path.read_bytes() == before

    results["secondary"]["by_year"][0]["year"] += 1
    tables.write_tables(results, tmp_path)
    current = read_json(path)
    assert {name for name in names if original["files"][name] != current["files"][name]} == {
        "secondary_by_year.csv"
    }
    assert current["files"]["secondary_by_year.csv"] == sha(tmp_path / "secondary_by_year.csv")
