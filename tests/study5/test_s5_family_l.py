"""Family L tests: allocation, future poisoning, determinism, tuning_l, controls_l, eval."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from test_s5_controls import FAIL_P, NOISE_P, PASS_P, SPREAD, tiny_config
from test_s5_evaluate import build_runs, make_config, make_panel, put, tilt
from test_s5_runs import freeze_b, make_root, run_manifest, write_verdict

from aatc.study5 import cli, controls, evaluate, family_l, folds, provenance, runs, tables
from aatc.study5 import runner as runner_mod
from aatc.study5.config import load_config, verify_freeze
from aatc.study5.family_l_config import (
    FAMILY_L_CONFIG_PATH,
    FAMILY_L_LOCK_PATH,
    FAMILY_L_PROTOCOL_PATH,
    FamilyLConfig,
    combined_lock_sha256,
    family_l_lock_sha256,
    load_family_l_config,
    verify_family_l_freeze,
)
from aatc.study5.runner import execute
from aatc.study5.synthetic import build_synthetic_panel, make_dataset
from aatc.study5.tables import _plain, write_tables
from aatc.study5.tasks import make_context
from aatc.study5.units import UnitStore

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _clean_repo_state(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runner_mod, "repository_state", lambda: ("a" * 40, False))


def _small_l_config(*, filled: bool = True) -> FamilyLConfig:
    data = load_family_l_config().model_dump()
    data["models"]["L1"]["alpha_per_obs_grid"] = [0.01, 1.0]
    data["models"]["L2"].update(
        min_samples_leaf=5,
        max_bins=32,
        seeds_tuning=[0, 1],
        seeds_ensemble=[0, 1],
        max_iter_grid=[5, 10],
        learning_rate_grid=[0.1],
        max_leaf_nodes_grid=[4],
    )
    data["models"]["L3"].update(
        n_estimators=10,
        min_samples_leaf=5,
        seeds_tuning=[0, 1],
        seeds_ensemble=[0, 1],
        max_depth_grid=[2, 3],
        max_features_grid=[0.5],
    )
    if filled:
        data["tuned"] = {
            "L1": {"alpha_per_obs": 0.1},
            "L2": {"max_iter": 10, "learning_rate": 0.1, "max_leaf_nodes": 4},
            "L3": {"max_depth": 3, "max_features": 0.5},
        }
    return FamilyLConfig.model_validate(data)


# ---------------------------------------------------------------------------------------------
# 1. Hand-computed allocation rule & identities
# ---------------------------------------------------------------------------------------------


def test_rank_tilt_allocate_hand_computed_and_identities() -> None:
    # 4 active assets, tau = 4.0:
    # scores [0.01, 0.04, 0.02, 0.03] -> ranks [1, 4, 2, 3] -> s = [-1/2, +1/2, -1/6, +1/6]
    # raw = (1 + 4 s)/4 = [-3/12, 9/12, 1/12, 5/12]; simplex threshold theta = 1/12
    # projected weights = [0, 8/12, 0, 4/12] = [0, 2/3, 0, 1/3]
    scores = np.array(
        [
            [0.01, 0.04, 0.02, 0.03, np.nan],
            [0.02, 0.02, 0.02, 0.02, 999.0],
            [0.05, np.nan, np.nan, np.nan, np.nan],
        ],
        dtype=np.float64,
    )
    active = np.array(
        [
            [True, True, True, True, False],
            [True, True, True, True, False],
            [True, False, False, False, False],
        ],
        dtype=np.bool_,
    )
    w = family_l.rank_tilt_allocate(scores, active, 4.0)
    np.testing.assert_allclose(w[0], [0.0, 2.0 / 3.0, 0.0, 1.0 / 3.0, 0.0], atol=1e-12, rtol=0)
    np.testing.assert_allclose(w[1], [0.25, 0.25, 0.25, 0.25, 0.0], atol=1e-12, rtol=0)
    np.testing.assert_allclose(w[2], [1.0, 0.0, 0.0, 0.0, 0.0], atol=1e-12, rtol=0)
    assert np.all(w >= 0.0)
    np.testing.assert_allclose(w.sum(axis=1), np.ones(3), atol=1e-12, rtol=0)
    assert np.all(w[~active] == 0.0)

    with pytest.raises(ValueError, match="non-finite"):
        family_l.rank_tilt_allocate(
            np.array([[0.1, np.nan]], dtype=np.float64),
            np.array([[True, True]], dtype=np.bool_),
            4.0,
        )


def test_family_l_runs_registered_and_unit_counts() -> None:
    core = load_config()
    l_cfg = load_family_l_config()
    assert {"tuning_l", "controls_l"} <= set(cli.RUNS)
    t_units = family_l.tuning_l_units(l_cfg, core)
    assert len(t_units) == len(set(t_units)) == 59
    assert sum(u.task == "L1" for u in t_units) == 5
    assert sum(u.task == "L2" for u in t_units) == 36
    assert sum(u.task == "L3" for u in t_units) == 18
    c_units = family_l.controls_l_units(core, l_cfg)
    assert len(c_units) == len(set(c_units)) == 120
    assert runs.status_units("tuning_l") == t_units
    assert runs.status_units("controls_l") == c_units
    for task in l_cfg.tasks:
        for recipe in family_l.family_l_grid(l_cfg, task):
            assert family_l.decode_l_size(task, family_l.encode_l_size(task, recipe)) == recipe


# ---------------------------------------------------------------------------------------------
# 2. Future poisoning for L1, L2, L3
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("task", ["L1", "L2", "L3"])
def test_family_l_future_poisoning(task: str) -> None:
    pytest.importorskip("sklearn")
    core = tiny_config(replicates=1)
    l_cfg = _small_l_config(filled=True)
    data = make_dataset("planted_alloc", 0, core)
    clean_panel = build_synthetic_panel(data, core)
    split = controls.split_rows(clean_panel, core)
    cut_row = int(split.test_rows[10])
    cutoff = int(clean_panel.decision_day[cut_row])

    rng = np.random.default_rng(19)
    industries = data.industries.copy()
    future = industries.iloc[cutoff + 1 :]
    industries.iloc[cutoff + 1 :] = 0.08 * rng.standard_normal(future.shape)
    market = pd.DataFrame(
        {"Mkt-RF": industries.to_numpy().mean(axis=1), "RF": 0.0}, index=industries.index
    )
    poisoned_panel = build_synthetic_panel(
        replace(data, industries=industries, market=market), core
    )

    recipe = family_l.frozen_l_recipe(l_cfg, task)
    eval_prefix = split.test_rows[:11]
    stats_c = folds.fit_stats(clean_panel, split.train_rows)
    stats_p = folds.fit_stats(poisoned_panel, split.train_rows)
    w_c, s_c = family_l.fit_predict_family_l(
        task,
        folds.alloc_inputs(clean_panel, split.train_rows, stats_c, regime=False).numpy(),
        clean_panel.active[split.train_rows],
        clean_panel.ret[split.train_rows],
        folds.alloc_inputs(clean_panel, eval_prefix, stats_c, regime=False).numpy(),
        clean_panel.active[eval_prefix],
        recipe,
        0,
        l_cfg,
    )
    w_p, s_p = family_l.fit_predict_family_l(
        task,
        folds.alloc_inputs(poisoned_panel, split.train_rows, stats_p, regime=False).numpy(),
        poisoned_panel.active[split.train_rows],
        poisoned_panel.ret[split.train_rows],
        folds.alloc_inputs(poisoned_panel, eval_prefix, stats_p, regime=False).numpy(),
        poisoned_panel.active[eval_prefix],
        recipe,
        0,
        l_cfg,
    )
    assert np.array_equal(s_c, s_p)
    assert np.array_equal(w_c, w_p)


# ---------------------------------------------------------------------------------------------
# 3. Determinism & worker-count independence + mini controls_l
# ---------------------------------------------------------------------------------------------


def test_controls_l_workers_match_bytes_and_writes_verdict(tmp_path: Path) -> None:
    pytest.importorskip("sklearn")
    core = tiny_config(replicates=2)
    l_cfg = _small_l_config(filled=True)
    spec = family_l.controls_l_run(core, l_cfg)
    assert len(spec.units) == 2 * 3 * 2
    rep1 = execute(spec, tmp_path / "one", workers=1)
    rep2 = execute(spec, tmp_path / "two", workers=2)
    assert (rep1.done, rep1.pending, rep1.reason) == (12, 0, "completed")
    assert (rep2.done, rep2.pending, rep2.reason) == (12, 0, "completed")
    for unit in spec.units:
        assert (tmp_path / "one" / unit.relative_path).read_bytes() == (
            tmp_path / "two" / unit.relative_path
        ).read_bytes()
    v = family_l.verdict_l(tmp_path / "one", core, l_cfg)
    assert set(v) == {"L1", "L2", "L3"}
    assert (tmp_path / "one" / "verdict.json").exists()
    assert (tmp_path / "one" / "verdict_meta.json").exists()
    core_lock = verify_freeze(
        "configs/study5.yaml", "docs/study5/PROTOCOL.md", "configs/study5.lock"
    )
    l_lock = verify_family_l_freeze()
    meta = json.loads((tmp_path / "one" / "verdict_meta.json").read_text(encoding="utf-8"))
    assert meta == {
        "combined_lock_sha256": combined_lock_sha256(),
        "config_hash": str(l_lock["config_sha256"]),
        "core_config_hash": str(core_lock["config_sha256"]),
        "core_lock_sha256": provenance.lock_sha256(),
        "core_protocol_hash": str(core_lock["protocol_sha256"]),
        "family_l_lock_sha256": family_l_lock_sha256(),
        "protocol_hash": str(l_lock["protocol_sha256"]),
    }


# ---------------------------------------------------------------------------------------------
# 4. Mini tuning_l, deterministic tie-breaks, and study5_freeze_l
# ---------------------------------------------------------------------------------------------


def test_mini_tuning_l_tie_breaks_and_freeze_l(tmp_path: Path, monkeypatch) -> None:
    pytest.importorskip("sklearn")
    core = make_config()
    panel = make_panel(core)
    ctx = make_context(core, panel)
    l_cfg = _small_l_config(filled=False)

    # Run every mini tuning_l unit and check summarise_tuning_l
    run_dir = tmp_path / "tuning_l"
    store = UnitStore(run_dir)
    for unit in family_l.tuning_l_units(l_cfg, core):
        arrays, meta = family_l.tuning_l_unit(unit, ctx, l_cfg)
        store.write(unit, arrays, meta)
    summary = family_l.summarise_tuning_l(run_dir, l_cfg, core)
    assert set(summary["tuned"]) == {"L1", "L2", "L3"}

    # Verify deterministic tie-breaks when all grid points have identical validation loss
    tie_dir = tmp_path / "ties"
    tie_store = UnitStore(tie_dir)
    for unit in family_l.tuning_l_units(l_cfg, core):
        tie_store.write(unit, {"validation": np.array([-0.1], dtype=np.float64)}, {})
    tied = family_l.summarise_tuning_l(tie_dir, l_cfg, core)["tuned"]
    assert tied["L1"]["alpha_per_obs"] == 1.0  # larger alpha wins tie
    assert tied["L2"]["max_iter"] == 5  # smaller max_iter wins tie
    assert tied["L3"]["max_depth"] == 2  # smaller max_depth wins tie

    # Verify scripts/study5_freeze_l.py --apply round-trip to Freeze L-B
    spec_fl = importlib.util.spec_from_file_location(
        "study5_freeze_l", "scripts/study5_freeze_l.py"
    )
    assert spec_fl is not None and spec_fl.loader is not None
    freeze_l_mod = importlib.util.module_from_spec(spec_fl)
    spec_fl.loader.exec_module(freeze_l_mod)

    from test_s5_freeze_l_provenance import tuning_checkout

    checkout, _, _, _ = tuning_checkout(tmp_path, monkeypatch)
    # A complete synthetic 59-unit store with clean, dual-lock provenance.
    full_core = load_config(checkout / "configs/study5.yaml")
    full_l = load_family_l_config(checkout / FAMILY_L_CONFIG_PATH)
    applied = freeze_l_mod.apply_freeze_l(checkout, apply=True)
    assert applied["lock"]["freeze"] == "LB"
    assert (
        verify_family_l_freeze(
            checkout / FAMILY_L_CONFIG_PATH,
            checkout / FAMILY_L_PROTOCOL_PATH,
            checkout / FAMILY_L_LOCK_PATH,
        )["freeze"]
        == "LB"
    )
    # Re-applying with identical results is idempotent
    yaml_before = (checkout / FAMILY_L_CONFIG_PATH).read_bytes()
    lock_before = (checkout / FAMILY_L_LOCK_PATH).read_bytes()
    again = freeze_l_mod.apply_freeze_l(checkout, apply=True)
    assert again["lock"] == applied["lock"]
    assert (checkout / FAMILY_L_CONFIG_PATH).read_bytes() == yaml_before
    assert (checkout / FAMILY_L_LOCK_PATH).read_bytes() == lock_before
    # Re-applying with different tuning results is refused BEFORE modifying study5_family_l.yaml
    alt_store = UnitStore(checkout / "results/study5/runs/tuning_l_alt")
    for idx_u, unit in enumerate(family_l.tuning_l_units(full_l, full_core)):
        alt_store.write(unit, {"validation": np.array([-0.2 - idx_u * 1e-4])}, {})
    shutil.copytree(
        checkout / "results/study5/runs/tuning_l/sessions",
        checkout / "results/study5/runs/tuning_l_alt/sessions",
    )
    with pytest.raises(ValueError, match="Freeze LB is already written"):
        freeze_l_mod.apply_freeze_l(
            checkout, run_dir=checkout / "results/study5/runs/tuning_l_alt", apply=True
        )
    assert (checkout / FAMILY_L_CONFIG_PATH).read_bytes() == yaml_before
    assert (checkout / FAMILY_L_LOCK_PATH).read_bytes() == lock_before


# ---------------------------------------------------------------------------------------------
# 5. Dual-lock prerequisites: core D-118 controls untouched + Family L controls_l
# ---------------------------------------------------------------------------------------------


def test_dual_lock_prerequisites_and_exclusions(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    freeze_b(root)
    write_verdict(root)

    # Copy Family L files at Freeze L-A
    for rel in (
        "scripts/study5_family_l_lock.py",
        FAMILY_L_CONFIG_PATH,
        FAMILY_L_PROTOCOL_PATH,
        FAMILY_L_LOCK_PATH,
    ):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(rel, root / rel)

    # tuning_l allowed at Freeze L-A; controls_l and pretest require Freeze L-B
    assert runs.prerequisites("tuning_l", root).excluded == frozenset()
    with pytest.raises(RuntimeError, match="Freeze LB"):
        runs.prerequisites("controls_l", root)
    with pytest.raises(RuntimeError, match="Freeze LB"):
        runs.prerequisites("pretest", root)

    # Upgrade checkout's Family L lock to Freeze L-B (core lock stays completely untouched!)
    core_lock_before = (root / "configs/study5.lock").read_bytes()
    cfg_path = root / FAMILY_L_CONFIG_PATH
    raw = yaml.safe_load(cfg_path.read_bytes().decode("utf-8"))
    raw["version"] = "5.0-family-l-b"
    raw["tuned"] = {
        "L1": {"alpha_per_obs": 0.1},
        "L2": {"max_iter": 100, "learning_rate": 0.03, "max_leaf_nodes": 7},
        "L3": {"max_depth": 5, "max_features": 0.33},
    }
    cfg_path.write_bytes(yaml.safe_dump(raw, sort_keys=False).encode("utf-8"))
    spec_l = importlib.util.spec_from_file_location(
        "l_lock_tmp", root / "scripts/study5_family_l_lock.py"
    )
    assert spec_l is not None and spec_l.loader is not None
    l_lock_mod = importlib.util.module_from_spec(spec_l)
    spec_l.loader.exec_module(l_lock_mod)
    l_lock = l_lock_mod.write_lock(
        "LB", root / FAMILY_L_PROTOCOL_PATH, cfg_path, root / FAMILY_L_LOCK_PATH
    )
    assert (root / "configs/study5.lock").read_bytes() == core_lock_before

    # controls_l now passes prerequisites
    assert runs.prerequisites("controls_l", root).excluded == frozenset()
    # pretest requires controls_l verdict
    with pytest.raises(RuntimeError, match="controls_l verdict missing"):
        runs.prerequisites("pretest", root)

    # Write controls_l verdict where L2 fails (L1 and L3 pass)
    cl_dir = root / "results/study5/runs/controls_l"
    cl_dir.mkdir(parents=True)
    verdict_l_doc = {
        "L1": {"passed": True, "positive_rate": 1.0, "noise_mean": 0.0, "noise_se": 0.1},
        "L2": {"passed": False, "positive_rate": 0.5, "noise_mean": 0.0, "noise_se": 0.1},
        "L3": {"passed": True, "positive_rate": 1.0, "noise_mean": 0.0, "noise_se": 0.1},
    }
    (cl_dir / "verdict.json").write_text(json.dumps(verdict_l_doc), encoding="utf-8")
    core_lock_doc = json.loads((root / "configs/study5.lock").read_bytes())
    valid_cl_meta = {
        "combined_lock_sha256": combined_lock_sha256(root),
        "config_hash": l_lock["config_sha256"],
        "core_config_hash": core_lock_doc["config_sha256"],
        "core_lock_sha256": provenance.lock_sha256(root),
        "core_protocol_hash": core_lock_doc["protocol_sha256"],
        "family_l_lock_sha256": family_l_lock_sha256(root),
        "protocol_hash": l_lock["protocol_sha256"],
    }
    (cl_dir / "verdict_meta.json").write_text(json.dumps(valid_cl_meta), encoding="utf-8")
    checked = runs.prerequisites("pretest", root)
    assert checked.excluded == {"L2"}
    l_cfg = load_family_l_config(cfg_path)
    wf_units = runs.walkforward_units(checked.config, checked.excluded, l_config=l_cfg)
    assert "L1" in {u.task for u in wf_units} and "L3" in {u.task for u in wf_units}
    assert "L2" not in {u.task for u in wf_units}
    assert {u.seed for u in wf_units if u.task == "L1"} == {0}
    assert {u.seed for u in wf_units if u.task == "L3"} == {0, 1, 2, 3, 4}

    # Excluding ALL L tasks never triggers S5-1
    for t in ("L1", "L2", "L3"):
        verdict_l_doc[t]["passed"] = False
    (cl_dir / "verdict.json").write_text(json.dumps(verdict_l_doc), encoding="utf-8")
    assert runs.prerequisites("pretest", root).excluded == {"L1", "L2", "L3"}
    assert tables.load_excluded(root / "results/study5/runs", checked.lock, l_lock=l_lock) == {
        "L1",
        "L2",
        "L3",
    }

    # Core controls/verdict_meta.json contains ONLY core keys and remains valid independently.
    core_meta_keys = set(
        json.loads(
            (root / "results/study5/runs/controls/verdict_meta.json").read_text(encoding="utf-8")
        )
    )
    assert core_meta_keys == {"config_hash", "protocol_hash"}
    assert tables.load_excluded(root / "results/study5/runs", checked.lock) == frozenset()

    # Tampering ANY Family L OR core hash in controls_l/verdict_meta.json is refused by both
    # runs.prerequisites and tables.load_excluded.
    for tamper_key in (
        "config_hash",
        "protocol_hash",
        "family_l_lock_sha256",
        "core_config_hash",
        "core_protocol_hash",
        "core_lock_sha256",
        "combined_lock_sha256",
    ):
        tampered = dict(valid_cl_meta)
        tampered[tamper_key] = "0" * 64
        (cl_dir / "verdict_meta.json").write_text(json.dumps(tampered), encoding="utf-8")
        with pytest.raises(RuntimeError, match="receipt"):
            runs.prerequisites("pretest", root)
        with pytest.raises(ValueError, match="verdict metadata"):
            tables.load_excluded(root / "results/study5/runs", checked.lock, l_lock=l_lock)
    # Restore valid metadata
    (cl_dir / "verdict_meta.json").write_text(json.dumps(valid_cl_meta), encoding="utf-8")
    assert runs.prerequisites("pretest", root).excluded == {"L1", "L2", "L3"}


def _setup_dual_lock_checkout(tmp_path: Path) -> tuple[Path, dict[str, object], dict[str, object]]:
    """Build a checkout with core Freeze B, Family L Freeze LB, and passing controls/controls_l."""
    root = make_root(tmp_path)
    freeze_b(root)
    write_verdict(root)
    for rel in (
        "scripts/study5_family_l_lock.py",
        FAMILY_L_CONFIG_PATH,
        FAMILY_L_PROTOCOL_PATH,
        FAMILY_L_LOCK_PATH,
    ):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(rel, root / rel)
    cfg_path = root / FAMILY_L_CONFIG_PATH
    raw = yaml.safe_load(cfg_path.read_bytes().decode("utf-8"))
    raw["version"] = "5.0-family-l-b"
    raw["tuned"] = {
        "L1": {"alpha_per_obs": 0.1},
        "L2": {"max_iter": 100, "learning_rate": 0.03, "max_leaf_nodes": 7},
        "L3": {"max_depth": 5, "max_features": 0.33},
    }
    cfg_path.write_bytes(yaml.safe_dump(raw, sort_keys=False).encode("utf-8"))
    spec_l = importlib.util.spec_from_file_location(
        "l_lock_dual", root / "scripts/study5_family_l_lock.py"
    )
    assert spec_l is not None and spec_l.loader is not None
    l_lock_mod = importlib.util.module_from_spec(spec_l)
    spec_l.loader.exec_module(l_lock_mod)
    l_lock = l_lock_mod.write_lock(
        "LB", root / FAMILY_L_PROTOCOL_PATH, cfg_path, root / FAMILY_L_LOCK_PATH
    )
    core_lock = json.loads((root / "configs/study5.lock").read_bytes())
    cl_dir = root / "results/study5/runs/controls_l"
    cl_dir.mkdir(parents=True)
    verdict_l_doc = {
        t: {"passed": True, "positive_rate": 1.0, "noise_mean": 0.0, "noise_se": 0.1}
        for t in ("L1", "L2", "L3")
    }
    (cl_dir / "verdict.json").write_text(json.dumps(verdict_l_doc), encoding="utf-8")
    (cl_dir / "verdict_meta.json").write_text(
        json.dumps(
            {
                "combined_lock_sha256": combined_lock_sha256(root),
                "config_hash": l_lock["config_sha256"],
                "core_config_hash": core_lock["config_sha256"],
                "core_lock_sha256": provenance.lock_sha256(root),
                "core_protocol_hash": core_lock["protocol_sha256"],
                "family_l_lock_sha256": family_l_lock_sha256(root),
                "protocol_hash": l_lock["protocol_sha256"],
            }
        ),
        encoding="utf-8",
    )
    return root, core_lock, l_lock


def test_controls_l_manifest_binds_both_locks_and_checks_on_resume(tmp_path: Path) -> None:
    root, core_lock, _l_lock = _setup_dual_lock_checkout(tmp_path)
    spec = family_l.controls_l_run(root=root)
    comb = combined_lock_sha256(root)
    assert spec.lock_hash == comb
    assert spec.extra_binding == {
        "combined_lock_sha256": comb,
        "core_config_hash": str(core_lock["config_sha256"]),
        "core_lock_sha256": provenance.lock_sha256(root),
        "core_protocol_hash": str(core_lock["protocol_sha256"]),
        "family_l_lock_sha256": family_l_lock_sha256(root),
    }

    # Run a tiny subset using the same dual-lock spec bindings and verify resume mismatch checks.
    mini_spec = replace(
        spec,
        units=spec.units[:1],
        function=lambda u: ({"delta_ceq": np.array([0.0]), "p": np.array([0.5])}, {}),
        on_complete=None,
    )
    run_dir = tmp_path / "cl_resume"
    assert execute(mini_spec, run_dir, workers=1).reason == "completed"
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["lock_sha256"] == comb
    assert manifest["core_lock_sha256"] == provenance.lock_sha256(root)
    assert manifest["family_l_lock_sha256"] == family_l_lock_sha256(root)
    assert manifest["combined_lock_sha256"] == comb

    # Changing core lock hash OR Family L lock hash on resume must be refused.
    for key in ("core_lock_sha256", "family_l_lock_sha256", "core_config_hash"):
        bad_extra = dict(mini_spec.extra_binding)
        bad_extra[key] = "f" * 64
        with pytest.raises(ValueError, match="run manifest mismatch"):
            execute(replace(mini_spec, extra_binding=bad_extra), run_dir, workers=1)
    with pytest.raises(ValueError, match="lock"):
        execute(replace(mini_spec, lock_hash="f" * 64), run_dir, workers=1)


def test_dual_lock_pretest_receipt_and_unit_stamps_verified_by_walkforward(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runs, "input_hashes", lambda config, root: {})
    root, core_lock, l_lock = _setup_dual_lock_checkout(tmp_path)
    config = load_config(root / "configs/study5.yaml")
    l_cfg = load_family_l_config(root / FAMILY_L_CONFIG_PATH)
    comb = combined_lock_sha256(root)
    n = config.data.industry_count

    # Verify pretest_run and walkforward_run bind the combined lock.
    pre_spec = runs.pretest_run(root)
    assert pre_spec.lock_hash == comb
    assert pre_spec.extra_binding["core_lock_sha256"] == provenance.lock_sha256(root)
    assert pre_spec.extra_binding["family_l_lock_sha256"] == family_l_lock_sha256(root)
    assert pre_spec.extra_binding["combined_lock_sha256"] == comb

    # Write a complete dual-lock pretest run with combined-lock stamps and dual-lock receipt.
    pre_dir = root / "results/study5/runs/pretest"
    store = UnitStore(pre_dir)
    plan = runs.pretest_units(config, l_config=l_cfg)
    stamp_meta = {
        "eval_missing": 0,
        "eval_active_min": n,
        "eval_active_max": n,
        "git_sha": "a" * 40,
        "lock_sha256": comb,
    }
    for unit in plan:
        store.write(unit, {"rows": np.zeros(1, dtype=np.int64)}, stamp_meta)
    manifest = run_manifest(
        root,
        core_lock["config_sha256"],
        core_lock["protocol_sha256"],
        comb,
        runs._dual_lock_binding(root, core_lock, l_lock),
    )
    manifest_path = pre_dir / "manifest.json"
    manifest_path.write_bytes(json.dumps(manifest).encode("utf-8"))
    sess = pre_dir / "sessions/s1"
    sess.mkdir(parents=True)
    (sess / "start.json").write_text(
        json.dumps({"time": "2026-01-01", "dirty": False}), encoding="utf-8"
    )
    (sess / "end.json").write_text(json.dumps({"reason": "completed"}), encoding="utf-8")
    valid_receipt = {
        "passed": True,
        "input_hashes": {},
        "config_hash": core_lock["config_sha256"],
        "protocol_hash": core_lock["protocol_sha256"],
        "core_lock_sha256": provenance.lock_sha256(root),
        "family_l_config_hash": l_lock["config_sha256"],
        "family_l_protocol_hash": l_lock["protocol_sha256"],
        "family_l_lock_sha256": family_l_lock_sha256(root),
        "combined_lock_sha256": comb,
        "lock_sha256": comb,
        "git_sha": manifest["git_sha"],
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
    }
    (pre_dir / "receipt.json").write_text(json.dumps(valid_receipt), encoding="utf-8")

    # Valid dual-lock pretest passes walkforward prerequisites and walkforward_run binds both locks.
    validated = []
    original_validate = provenance.validate_run

    def count_validation(run_dir, *args):
        validated.append(run_dir)
        return original_validate(run_dir, *args)

    monkeypatch.setattr(provenance, "validate_run", count_validation)
    assert runs.prerequisites("walkforward", root).excluded == frozenset()
    assert validated == [pre_dir]
    wf_spec = runs.walkforward_run(root)
    assert wf_spec.lock_hash == comb
    assert wf_spec.extra_binding["combined_lock_sha256"] == comb

    for key, value in (("dirty", True), ("git_sha", "b" * 40), ("config_hash", "stale")):
        manifest_path.write_bytes(json.dumps({**manifest, key: value}).encode("utf-8"))
        with pytest.raises(RuntimeError, match="provenance"):
            runs.prerequisites("walkforward", root)
    manifest_path.write_bytes(json.dumps(manifest).encode("utf-8"))

    # Tampering any dual-lock key in pretest/receipt.json is refused by walkforward prerequisites.
    for key in (
        "lock_sha256",
        "combined_lock_sha256",
        "core_lock_sha256",
        "family_l_lock_sha256",
        "family_l_config_hash",
        "family_l_protocol_hash",
    ):
        bad = dict(valid_receipt)
        bad[key] = "0" * 64
        (pre_dir / "receipt.json").write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(RuntimeError, match="receipt"):
            runs.prerequisites("walkforward", root)
    (pre_dir / "receipt.json").write_text(json.dumps(valid_receipt), encoding="utf-8")

    # Tampering a completed pretest unit stamp (both core A1 and Family L L1) is refused
    # by walkforward prerequisites even though receipt.json is valid!
    for target_task in ("A1", "L1"):
        target_unit = next(u for u in plan if u.task == target_task)
        (pre_dir / target_unit.relative_path).unlink()
        store.write(
            target_unit,
            {"rows": np.zeros(1, dtype=np.int64)},
            {**stamp_meta, "lock_sha256": provenance.lock_sha256(root)},  # core-only, not combined!
        )
        with pytest.raises(RuntimeError, match="provenance stamp mismatch"):
            runs.prerequisites("walkforward", root)
        # Restore valid combined stamp
        (pre_dir / target_unit.relative_path).unlink()
        store.write(target_unit, {"rows": np.zeros(1, dtype=np.int64)}, stamp_meta)
    assert runs.prerequisites("walkforward", root).excluded == frozenset()


@pytest.mark.parametrize(
    "session_status", ["completed", "failed", "running", "missing", "bad_active"]
)
def test_pretest_check_records_combined_lock_and_checks_unit_stamps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, session_status: str
) -> None:
    root, core_lock, l_lock = _setup_dual_lock_checkout(tmp_path)
    config = make_config()
    panel = make_panel(config)
    l_cfg = _small_l_config(filled=True)
    comb = combined_lock_sha256(root)

    # Patch only data loading and config to run synthetic pretest_check against real dual locks.
    monkeypatch.setattr(evaluate, "load_config", lambda *args: config)
    monkeypatch.setattr(runs, "input_hashes", lambda *args: {})
    monkeypatch.setattr(evaluate, "load_inputs", lambda *args: (None, None, None))
    monkeypatch.setattr(evaluate, "build_panel_from_frames", lambda *args, **kwargs: panel)
    monkeypatch.setattr(
        evaluate,
        "verify_freeze",
        lambda *args: {
            "config_sha256": core_lock["config_sha256"],
            "protocol_sha256": core_lock["protocol_sha256"],
        },
    )
    from aatc.study5 import family_l_config as fl_cfg_mod

    monkeypatch.setattr(fl_cfg_mod, "load_family_l_config", lambda *args: l_cfg)
    monkeypatch.setattr(
        tables,
        "load_excluded",
        lambda *args, **kwargs: frozenset({*evaluate.FAMILY_M, "A1S", "F1", "L2", "L3"}),
    )

    rows = evaluate.make_folds(panel, config, "pretest")[0].eval_rows
    b0 = evaluate.b0_weights(panel, rows)
    n = config.data.industry_count
    good_meta = {
        "eval_missing": 1 if session_status == "bad_active" else 0,
        "eval_active_min": n,
        "eval_active_max": n,
        "git_sha": "a" * 40,
        "lock_sha256": comb,
    }
    pre_dir = root / "results/study5/runs/pretest"
    store = UnitStore(pre_dir)
    for unit in runs.pretest_units(
        config, frozenset({*evaluate.FAMILY_M, "A1S", "F1", "L2", "L3"}), l_config=l_cfg
    ):
        store.write(unit, {"rows": rows, "weights": b0}, good_meta)

    manifest = run_manifest(
        root,
        core_lock["config_sha256"],
        core_lock["protocol_sha256"],
        comb,
        runs._dual_lock_binding(root, core_lock, l_lock),
    )
    manifest_path = pre_dir / "manifest.json"
    manifest_path.write_bytes(json.dumps(manifest).encode("utf-8"))
    if session_status != "missing":
        session = pre_dir / "sessions" / "last"
        session.mkdir(parents=True)
        (session / "start.json").write_bytes(
            json.dumps({"time": "2026-01-02", "dirty": False}).encode("utf-8")
        )
        if session_status != "running":
            (session / "end.json").write_bytes(
                json.dumps(
                    {
                        "reason": "failed" if session_status == "failed" else "completed",
                    }
                ).encode("utf-8")
            )

    res = evaluate.pretest_check(root)
    if session_status != "completed":
        assert res["passed"] is False, res
        assert any("not complete" in stop for stop in res["hard_stops"])
        return
    assert res["passed"] is True, res
    assert res["lock_sha256"] == comb
    assert res["combined_lock_sha256"] == comb
    assert res["core_lock_sha256"] == provenance.lock_sha256(root)
    assert res["family_l_lock_sha256"] == family_l_lock_sha256(root)
    assert res["family_l_config_hash"] == l_lock["config_sha256"]
    assert res["family_l_protocol_hash"] == l_lock["protocol_sha256"]

    for key, value in (("dirty", True), ("git_sha", "b" * 40), ("core_lock_sha256", "stale")):
        manifest_path.write_bytes(json.dumps({**manifest, key: value}).encode("utf-8"))
        assert evaluate.pretest_check(root)["passed"] is False
    manifest_path.write_bytes(json.dumps(manifest).encode("utf-8"))

    # Stamp a single L1 pretest unit with a stale lock hash -> pretest_check must fail!
    l1_unit = next(
        u
        for u in runs.pretest_units(
            config, frozenset({*evaluate.FAMILY_M, "A1S", "F1", "L2", "L3"}), l_config=l_cfg
        )
        if u.task == "L1"
    )
    (pre_dir / l1_unit.relative_path).unlink()
    store.write(l1_unit, {"rows": rows, "weights": b0}, {**good_meta, "lock_sha256": "0" * 64})
    bad_res = evaluate.pretest_check(root)
    assert bad_res["passed"] is False
    assert any("stamp mismatch" in s for s in bad_res["hard_stops"])


# ---------------------------------------------------------------------------------------------
# 6. Evaluation: 6 Family L hypotheses, Holm, untestable handling, ladder, primary untouched
# ---------------------------------------------------------------------------------------------


def _add_l_units(
    root: Path, config, panel, l_cfg: FamilyLConfig, *, skip: tuple[str, ...] = ()
) -> None:
    folds_test = evaluate.make_folds(panel, config, "test")
    rng = np.random.default_rng(101)
    for f in folds_test:
        rows = f.eval_rows
        for task, strength in (("L1", 0.02), ("L2", 0.04), ("L3", 0.03)):
            if task in skip:
                continue
            for seed in family_l.seeds_for_family_l(l_cfg, task, tuning=False):
                noise = rng.normal(size=panel.ret[rows].shape)
                put(
                    root,
                    "walkforward",
                    task,
                    f.year,
                    "all",
                    seed,
                    rows,
                    weights=tilt(noise, strength),
                )


def test_evaluate_all_family_l_holm_untestable_and_ladder(tmp_path: Path) -> None:
    config = make_config()
    panel = make_panel(config)
    l_cfg = _small_l_config(filled=True)

    run_dir = tmp_path / "runs"
    build_runs(run_dir, config, panel)
    _add_l_units(run_dir, config, panel, l_cfg)

    without_l = evaluate.evaluate_all(config, panel, run_dir)
    with_l = evaluate.evaluate_all(config, panel, run_dir, l_config=l_cfg)

    # Primary H1-H3, Family M and Family S are byte-identical with or without Family L.
    for key in ("h1", "h2", "h3", "primary_holm", "family_m"):
        assert json.dumps(_plain(without_l[key]), sort_keys=True) == json.dumps(
            _plain(with_l[key]), sort_keys=True
        )
    for key in ("HS1", "HS2"):
        assert json.dumps(_plain(without_l["secondary"][key]), sort_keys=True) == json.dumps(
            _plain(with_l["secondary"][key]), sort_keys=True
        )

    # All 6 Family L hypotheses present and testable
    assert set(with_l["family_l"]["holm"]) == {
        "HL1_B0",
        "HL2_B0",
        "HL3_B0",
        "HA1_L1",
        "HA1_L2",
        "HA1_L3",
    }
    assert all(h["testable"] for h in with_l["family_l"]["holm"].values())

    # Complexity ladder ordering: B0 -> B1 -> B2 -> L1 -> L2 -> L3 -> A1 -> A1S -> M*
    ladder_paths = [row["path"] for row in with_l["ladder_summary"]]
    assert ladder_paths[:8] == ["B0", "B1", "B2", "L1", "L2", "L3", "A1", "A1S"]

    # Untestable handling when L2 is excluded
    no_l2 = evaluate.evaluate_all(config, panel, run_dir, excluded={"L2"}, l_config=l_cfg)
    assert not no_l2["family_l"]["holm"]["HL2_B0"]["testable"]
    assert not no_l2["family_l"]["holm"]["HA1_L2"]["testable"]
    assert no_l2["family_l"]["holm"]["HL2_B0"]["p"] == 1.0
    assert no_l2["family_l"]["holm"]["HL1_B0"]["testable"]
    assert no_l2["family_l"]["holm"]["HA1_L3"]["testable"]

    # Untestable handling when A1 is excluded: HA1_Lk untestable, HLk_B0 stays testable!
    no_a1 = evaluate.evaluate_all(config, panel, run_dir, excluded={"A1"}, l_config=l_cfg)
    for name in ("HA1_L1", "HA1_L2", "HA1_L3"):
        assert not no_a1["family_l"]["holm"][name]["testable"]
        assert no_a1["family_l"]["holm"][name]["p"] == 1.0
    for name in ("HL1_B0", "HL2_B0", "HL3_B0"):
        assert no_a1["family_l"]["holm"][name]["testable"]

    # Table emission includes family_l and ladder_summary
    with_l["hard_stops"]["s5_2"]["ok"] = True
    written = write_tables(with_l, tmp_path / "final")
    assert {"family_l_tests.csv", "family_l.json", "ladder_summary.csv", "summary.json"} <= set(
        written
    )
    summary = json.loads((tmp_path / "final" / "summary.json").read_text(encoding="utf-8"))
    assert set(summary["family_l"]) == set(with_l["family_l"]["holm"])
    assert FAIL_P and PASS_P and NOISE_P and len(SPREAD) == 5  # imported fixtures reachable


def test_fold_l_unit_shapes_and_metadata() -> None:
    pytest.importorskip("sklearn")
    from aatc.study5.units import Unit

    core = make_config()
    panel = make_panel(core)
    ctx = make_context(core, panel)
    l_cfg = _small_l_config(filled=True)
    for task in ("L1", "L2", "L3"):
        arrays, meta = family_l.fold_l_unit(Unit(task, 2021, "all", 0), "test", ctx, l_cfg)
        assert arrays["weights"].shape[0] == len(arrays["rows"])
        np.testing.assert_allclose(arrays["weights"].sum(axis=1), 1.0, atol=1e-12)
        assert meta["eval_missing"] == 0 and meta["eval_active_min"] == core.data.industry_count
