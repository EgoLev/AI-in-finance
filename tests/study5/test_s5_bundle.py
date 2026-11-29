"""Lossless bundle round trips and reproduction of the committed Study 5 tables."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from test_s5_evaluate import (
    CORE_LOCK,
    GIT_SHA,
    make_config,
    make_panel,
    put,
    tilt,
    write_evaluation_provenance,
    write_json,
)
from typer.testing import CliRunner

from aatc.study5 import bundle, evaluate, provenance, runner, runs, tables
from aatc.study5.cli import app
from aatc.study5.family_l_config import (
    FAMILY_L_CONFIG_PATH,
    FAMILY_L_LOCK_PATH,
    load_family_l_config,
)
from aatc.study5.folds import alloc_inputs, fit_stats, make_folds
from aatc.study5.models import Allocator
from aatc.study5.tasks import ALLOCATOR_TASKS, FORECAST_TASK, variant_spec
from aatc.study5.units import UnitStore

ROOT = Path(__file__).resolve().parents[2]


def tree_bytes(directory):
    return {
        path.relative_to(directory).as_posix(): path.read_bytes()
        for path in directory.rglob("*")
        if path.is_file()
    }


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    config = make_config()
    config = config.model_copy(
        update={
            "etf_check": config.etf_check.model_copy(update={"last_year": 2022}),
            "too_good": config.too_good.model_copy(
                update={"delta_sharpe_vs_equal_weight": 100, "r2_oos_log_variance_vs_har": 1}
            ),
            "controls": config.controls.model_copy(update={"replicates": 1}),
        }
    )
    panel = make_panel(config)
    l_config = load_family_l_config()
    l_lock = {"config_sha256": "lc", "protocol_sha256": "lp"}
    write_json(tmp_path / FAMILY_L_CONFIG_PATH, {})
    write_json(tmp_path / FAMILY_L_LOCK_PATH, l_lock)
    write_json(tmp_path / runner.FAMILY_L_ENV_LOCK_PATH, {"environment": "synthetic"})
    excluded = frozenset({"M5b", "L3"})
    run_root = tmp_path / tables.RUN_ROOT
    plans = bundle._plans(config, excluded, l_config)
    for name in bundle.OUTPUT_RUNS:
        phase = "pretest" if name == "pretest" else "test"
        folds = {fold.year: fold for fold in make_folds(panel, config, phase)}
        for unit in plans[name]:
            fold = folds[unit.fold]
            rows = fold.eval_rows
            signal = panel.x_asset[rows, :, 0]
            size = 3 if unit.size == "all" else int(unit.size)
            arrays = {}
            if unit.task == "F1":
                arrays["h_har"] = np.full(signal.shape, panel.rv.mean())
                arrays["h_net"] = arrays["h_har"] * np.exp(0.02 * (size + unit.seed) * signal)
            else:
                scale = 0.01 * (size + unit.seed + len(unit.task))
                arrays["weights"] = tilt(signal, scale)
                if unit.task == "M4":
                    arrays["prob"] = 0.5 + 0.1 * np.tanh(signal + unit.seed)
                if name == "walkforward" and unit.task == "A1" and unit.fold == 2022:
                    x = alloc_inputs(panel, rows, fit_stats(panel, fold.train_rows))
                    model = Allocator(variant_spec(config, unit.task, x.shape[-1]))
                    arrays.update(
                        {
                            f"state__{key}": np.zeros_like(value.numpy())
                            for key, value in model.state_dict().items()
                        }
                    )
            put(run_root, name, unit.task, unit.fold, unit.size, unit.seed, rows, **arrays)
    write_evaluation_provenance(tmp_path, config, excluded, l_config=l_config, l_lock=l_lock)

    core = runs._run_binding(tmp_path, config, CORE_LOCK)
    dual = runs._dual_lock_binding(tmp_path, CORE_LOCK, l_lock)
    for name in sorted(plans.keys() - set(bundle.OUTPUT_RUNS)):
        directory = run_root / name
        binding = dict(core)
        if name.endswith("_l"):
            binding.update(
                dual,
                config_hash=l_lock["config_sha256"],
                protocol_hash=l_lock["protocol_sha256"],
                lock_sha256=dual["combined_lock_sha256"],
            )
        if name.startswith("controls"):
            binding["input_hashes"] = {}
            tasks = l_config.tasks if name == "controls_l" else (*ALLOCATOR_TASKS, FORECAST_TASK)
            write_json(
                directory / "verdict.json", {t: {"passed": t not in excluded} for t in tasks}
            )
            write_json(directory / "verdict_meta.json", binding)
        stamp = {"git_sha": GIT_SHA, "lock_sha256": binding["lock_sha256"]}
        manifest = {
            **binding,
            **stamp,
            "dirty": False,
            "packages": runner._package_versions(),
            "family_l_env_lock_sha256": runner.family_l_env_lock_sha256(tmp_path),
        }
        write_json(directory / "manifest.json", manifest)
        write_json(directory / "sessions/a/start.json", {"time": "2020-01-01", "dirty": False})
        write_json(directory / "sessions/a/end.json", {"reason": "completed"})
        write_json(
            directory / "completion.json",
            {**stamp, "dirty": False, "total_units": len(plans[name])},
        )
        store = UnitStore(directory)
        for unit in plans[name]:
            epochs = np.array((*config.training.epochs_grid, config.training.epochs_extension))
            values = 0.1 * np.arange(len(epochs)) + unit.seed
            store.write(
                unit, {"epochs": epochs, "validation": values, "train_value": values / 2}, stamp
            )

    etf_panel = replace(
        panel,
        industries=config.etf_check.assets,
        active=panel.active[:, :4],
        ret=panel.ret[:, :4],
        x_asset=panel.x_asset[:, :4],
    )

    def continuity(base, cfg, industry_panel, **kwargs):
        return evaluate.etf_continuity(
            cfg, industry_panel, etf_panel, base / tables.RUN_ROOT / "walkforward", **kwargs
        )

    monkeypatch.setattr(
        tables, "evaluation_config", lambda base: (config, CORE_LOCK, l_config, l_lock)
    )
    monkeypatch.setattr(tables, "build_panel", lambda *args, **kwargs: panel)
    monkeypatch.setattr(bundle, "build_panel", lambda *args, **kwargs: panel)
    monkeypatch.setattr(tables, "run_etf_continuity", continuity)
    return config, panel, run_root


@pytest.mark.integration
def test_bundle_round_trip_and_tampering(checkout, tmp_path, monkeypatch):
    config, panel, run_root = checkout
    first, second = tmp_path / "b1", tmp_path / "b2"
    manifest = bundle.export_bundle(tmp_path, first)
    assert bundle.export_bundle(tmp_path, second) == manifest
    original = tree_bytes(first)
    assert original == tree_bytes(second)
    assert bundle.verify_bundle(tmp_path, first) == manifest

    directory = bundle.DirectorySource(run_root)
    packed = bundle.BundleSource(first, root=tmp_path)
    for phase in ("test", "pretest"):
        raw_out, bundle_out = tmp_path / f"{phase}-raw", tmp_path / f"{phase}-bundle"
        raw = tables.run_evaluation(tmp_path, raw_out, phase=phase, source=directory)
        with monkeypatch.context() as patch:

            def unexpected_read(*args, **kwargs):
                pytest.fail("bundle evaluation accessed raw units")

            patch.setattr(UnitStore, "read", unexpected_read)
            result = tables.run_evaluation(tmp_path, bundle_out, phase=phase, source=packed)
        assert tables._plain(raw) == tables._plain(result)
        assert tree_bytes(raw_out) == tree_bytes(bundle_out)

    years, seeds = (2021, 2022), config.training.ensemble_seeds
    seed_outputs = [directory.task("walkforward", "A1", years, [s]) for s in seeds]
    ensemble = packed.task("walkforward", "A1", years, seeds)
    np.testing.assert_array_equal(
        ensemble.weights, np.mean([output.weights for output in seed_outputs], axis=0)
    )
    with np.load(first / "seeds/walkforward/A1.npz", allow_pickle=False) as series:
        assert set(series.files) == {
            "net_return",
            "turnover",
            "max_weight",
            "top3_weight",
            "effective_n",
        }
        assert all(series[name].shape == (len(seeds), len(ensemble.rows)) for name in series.files)
        assert np.all(
            (series["max_weight"] >= 1 / config.data.industry_count) & (series["max_weight"] <= 1)
        )
        for i, output in enumerate(seed_outputs):
            want = evaluate.build_paths(panel, config, output.rows, {"A1": output.weights})["A1"]
            np.testing.assert_array_equal(series["net_return"][i], want.net)
            np.testing.assert_array_equal(series["turnover"][i], want.turnover)

    array = "outputs/walkforward/A1__all.npz"
    data = original[array]
    (first / array).write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    with pytest.raises(ValueError, match="A1__all"):
        bundle.verify_bundle(tmp_path, first)
    (first / array).write_bytes(data)
    path = first / bundle.MANIFEST
    altered = {**manifest, "repository_git_sha": "b" * 40}
    write_json(path, altered)
    with pytest.raises(ValueError, match="manifest checksum"):
        bundle.verify_bundle(tmp_path, first)

    index = first / "runs/walkforward/units_index.json"
    indexed = json.loads(index.read_bytes())
    next(iter(indexed.values()))["git_sha"] = "b" * 40
    write_json(index, indexed)
    altered.pop("manifest_sha256")
    altered["files"] = bundle._inventory(first)
    bundle._finish_manifest(first, altered)
    with pytest.raises(provenance.ProvenanceError, match="stamp mismatch"):
        bundle.verify_bundle(tmp_path, first)

    path = run_root / "controls/manifest.json"
    controls = json.loads(path.read_bytes())
    write_json(path, {**controls, "scratch": True})
    with pytest.raises(provenance.ProvenanceError, match="scratch"):
        bundle.export_bundle(tmp_path, tmp_path / "scratch")
    assert not (tmp_path / "scratch").exists()


@pytest.mark.slow
@pytest.mark.parametrize("phase", ["test", "pretest"])
def test_committed_bundle_reproduces_final_tables(tmp_path, monkeypatch, phase):
    packed = ROOT / bundle.DEFAULT_BUNDLE
    if not packed.is_dir():
        pytest.skip("Study 5 evaluation bundle is absent")
    monkeypatch.chdir(ROOT)

    def unexpected_read(*args, **kwargs):
        pytest.fail("a clean clone has no raw Study 5 units")

    monkeypatch.setattr(UnitStore, "read", unexpected_read)
    out = tmp_path / "out"
    result = CliRunner().invoke(
        app, ["bundle-evaluate", "--phase", phase, "--out", str(out), "--bundle", str(packed)]
    )
    assert result.exit_code == 0, result.exception or result.output
    expected = tree_bytes(ROOT / tables.FINAL_DIRS[phase])
    actual = tree_bytes(out)
    assert actual.keys() == expected.keys()
    for name in expected:
        assert actual[name] == expected[name], name
