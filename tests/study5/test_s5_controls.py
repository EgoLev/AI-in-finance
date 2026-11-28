"""Controls: verdict logic on hand-made units, a mini end-to-end run, initialisation, causality."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from aatc.study5 import cli, controls, folds
from aatc.study5.config import StudyConfig, load_config
from aatc.study5.controls import (
    ALLOCATORS,
    allocator_control,
    allocator_weights,
    control_unit,
    controls_run,
    controls_units,
    datasets_for,
    excluded_tasks,
    forecaster_predictions,
    split_rows,
    synthetic_panel,
    verdict,
    write_verdict,
)
from aatc.study5.runner import execute
from aatc.study5.synthetic import build_synthetic_panel, make_dataset
from aatc.study5.trainer import Recipe
from aatc.study5.units import Unit, UnitStore

pytestmark = pytest.mark.unit

EPOCHS = 3


def tiny_config(replicates: int = 2, variants: tuple[str, ...] | None = None) -> StudyConfig:
    """A smaller `controls` block and tiny recipes for tests only; frozen files are untouched."""
    cfg = load_config()
    gen = cfg.controls.generator.model_copy(update={"warmup_weeks": 60})
    ctl = cfg.controls.model_copy(
        update={
            "assets": 6,
            "weeks": 160,
            "train_weeks": 130,
            "test_weeks": 30,
            "replicates": replicates,
            "generator": gen,
            "variants": variants if variants is not None else cfg.controls.variants,
            "seeds": (0, 1),
        }
    )
    tuned = cfg.training.tuned.model_copy(
        update={
            name: getattr(cfg.training.tuned, name).model_copy(update={"epochs": EPOCHS})
            for name in type(cfg.training.tuned).model_fields
        }
    )
    a1s = cfg.training.a1s.model_copy(update={"epochs": EPOCHS})
    training = cfg.training.model_copy(
        update={"epochs_grid": (EPOCHS, *cfg.training.epochs_grid), "tuned": tuned, "a1s": a1s}
    )
    boot = cfg.inference.bootstrap.model_copy(update={"draws": 200})
    inference = cfg.inference.model_copy(update={"bootstrap": boot})
    return cfg.model_copy(update={"controls": ctl, "training": training, "inference": inference})


# ----- verdict logic on hand-made unit arrays ------------------------------------------------

PASS_P = [0.01, 0.02, 0.03, 0.04, 0.9]  # 4 of 5 below 0.05: exactly the pass fraction
FAIL_P = [0.01, 0.02, 0.03, 0.2, 0.9]  # 3 of 5
NOISE_P = [0.3, 0.5, 0.7, 0.2, 0.9]
SPREAD = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])  # sd 0.7906, SE 0.3536, 2 SE 0.7071


def write_task(
    run_dir: Path,
    task: str,
    positive_p: list[float],
    noise_p: list[float],
    noise_stat: np.ndarray,
    cfg: StudyConfig,
) -> None:
    noise, positive = datasets_for(task)
    key = "mean_diff" if task == "F1" else "delta_ceq"
    store = UnitStore(run_dir)
    for k in range(cfg.controls.replicates):
        meta = {"task": task, "replicate": k}
        store.write(
            Unit(task, k, positive, 0), {key: np.array([0.5]), "p": np.array([positive_p[k]])}, meta
        )
        store.write(
            Unit(task, k, noise, 0),
            {key: np.array([noise_stat[k]]), "p": np.array([noise_p[k]])},
            meta,
        )


def verdict_for(tmp_path: Path, **cases: tuple[list[float], list[float], np.ndarray]) -> dict:
    cfg = tiny_config(replicates=5, variants=tuple(cases))
    if "A1S" in cfg.controls.tasks:
        cases.setdefault("A1S", (PASS_P, NOISE_P, SPREAD))
    for task, (positive_p, noise_p, noise_stat) in cases.items():
        write_task(tmp_path, task, positive_p, noise_p, noise_stat, cfg)
    return verdict(tmp_path, cfg)


def test_allocator_positive_control_pass_and_fail(tmp_path: Path) -> None:
    result = verdict_for(
        tmp_path,
        A1=(PASS_P, NOISE_P, SPREAD),
        M1=(FAIL_P, NOISE_P, SPREAD),
        M2=([0.05, 0.05, 0.05, 0.05, 0.05], NOISE_P, SPREAD),
    )
    assert result["A1"]["passed"] and result["A1"]["positive_rate"] == 0.8
    assert not result["M1"]["passed"] and result["M1"]["positive_rate"] == 0.6
    assert not result["M1"]["positive_passed"] and result["M1"]["noise_passed"]
    assert not result["M2"]["passed"] and result["M2"]["positive_rate"] == 0.0  # p < 0.05 is strict
    assert excluded_tasks(result) == ["M1", "M2"]


def test_allocator_noise_control_uses_mean_plus_two_standard_errors(tmp_path: Path) -> None:
    result = verdict_for(
        tmp_path,
        A1=(PASS_P, NOISE_P, SPREAD + 0.70),  # mean 0.70 < 2 SE = 0.7071
        M1=(PASS_P, NOISE_P, SPREAD + 0.72),  # mean 0.72 > 2 SE
        M2=(PASS_P, NOISE_P, SPREAD - 5.0),  # a negative mean never fails
        M3=(PASS_P, NOISE_P, SPREAD * 0.0),  # no dispersion, mean zero: not above zero
        M4=(PASS_P, NOISE_P, SPREAD * 0.0 + 0.01),  # zero SE, positive mean: fails
    )
    assert result["A1"]["passed"] and result["A1"]["noise_se"] == pytest.approx(0.35355339)
    assert result["A1"]["noise_mean"] == pytest.approx(0.70)
    assert not result["M1"]["passed"] and result["M1"]["positive_passed"]
    assert not result["M1"]["noise_passed"]
    assert result["M2"]["passed"] and result["M3"]["passed"]
    assert not result["M4"]["passed"]


def test_exact_noise_boundary() -> None:
    cfg = tiny_config(replicates=2)
    p = np.array([0.01, 0.01])
    noise = np.array([1.0, 3.0])  # mean = 2, sample SE = 1
    assert controls._task_verdict("A1", p, p, noise, cfg)["noise_passed"]
    assert not controls._task_verdict("A1", p, p, noise + 1e-8, cfg)["noise_passed"]


def test_control_signs(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = tiny_config()
    panel = synthetic_panel("noise", 0, cfg)
    ret = np.zeros_like(panel.ret)
    ret[:, 0] = 0.02
    panel = replace(panel, ret=ret, active=np.ones_like(panel.active), rv=np.ones_like(panel.rv))
    for winner in (True, False):
        weights = torch.zeros((cfg.controls.test_weeks, cfg.controls.assets), dtype=torch.float64)
        weights[:, 0 if winner else 1] = 1
        monkeypatch.setattr(controls, "allocator_weights", lambda *args, value=weights: value)
        result = allocator_control("A1", panel, cfg)
        assert result["delta_ceq"] > 0 if winner else result["delta_ceq"] < 0
        assert result["p"] < 0.05 if winner else result["p"] > 0.95
    for winner in (True, False):
        shape = (cfg.controls.test_weeks, cfg.controls.assets)
        good = np.ones(shape)
        bad = np.broadcast_to(np.linspace(1.8, 2.2, shape[0])[:, None], shape)
        predictions = (bad, good) if winner else (good, bad)
        monkeypatch.setattr(
            controls, "forecaster_predictions", lambda *args, value=predictions: value
        )
        result = controls.forecaster_control(panel, cfg)
        assert result["mean_diff"] > 0 if winner else result["mean_diff"] < 0
        assert result["p"] < 0.05 if winner else result["p"] > 0.95


def test_forecaster_controls(tmp_path: Path) -> None:
    three, four = [0.01, 0.02, 0.03, 0.9, 0.9], [0.01, 0.02, 0.03, 0.04, 0.9]
    zeros = np.zeros(5)
    result = verdict_for(
        tmp_path,
        F1=(PASS_P, three, zeros),
    )
    assert result["F1"]["passed"] and result["F1"]["noise_rejections"] == 3
    other = tmp_path / "other"
    result = verdict_for(other, F1=(PASS_P, four, zeros))
    assert not result["F1"]["passed"] and result["F1"]["noise_rejections"] == 4
    assert result["F1"]["positive_passed"] and not result["F1"]["noise_passed"]
    third = tmp_path / "third"
    result = verdict_for(third, F1=(FAIL_P, three, zeros))
    assert not result["F1"]["passed"] and not result["F1"]["positive_passed"]
    # The allocator noise rule does not apply to F1: a large mean difference alone does not fail it.
    fourth = tmp_path / "fourth"
    assert verdict_for(fourth, F1=(PASS_P, three, SPREAD + 10.0))["F1"]["passed"]


def test_missing_and_nonfinite_units_never_pass(tmp_path: Path) -> None:
    cfg = tiny_config(replicates=5, variants=("A1",))
    with pytest.raises(ValueError, match="missing control unit"):
        verdict(tmp_path / "empty", cfg)
    stat = SPREAD.copy()
    stat[2] = np.nan
    result = verdict_for(tmp_path / "nan", A1=(PASS_P, NOISE_P, stat))
    assert not result["A1"]["passed"] and result["A1"]["noise_mean"] is None
    assert excluded_tasks(result) == ["A1"]
    write_verdict(tmp_path / "nan", result)  # JSON has no NaN
    assert json.loads((tmp_path / "nan" / "verdict.json").read_text(encoding="utf-8"))["A1"]


def test_write_verdict_is_utf8_sorted_lf_and_not_overwritten(tmp_path: Path) -> None:
    result = verdict_for(tmp_path, M1=(PASS_P, NOISE_P, SPREAD), A1=(PASS_P, NOISE_P, SPREAD))
    path = write_verdict(tmp_path, result)
    raw = path.read_bytes()
    assert path.name == "verdict.json" and raw.endswith(b"\n") and b"\r" not in raw
    assert json.loads(raw.decode("utf-8")) == result
    lock = controls.verify_freeze(
        controls._CONFIG_PATH, controls._PROTOCOL_PATH, controls._LOCK_PATH
    )
    assert json.loads((tmp_path / "verdict_meta.json").read_text(encoding="utf-8")) == {
        "config_hash": lock["config_sha256"],
        "protocol_hash": lock["protocol_sha256"],
    }
    assert raw.decode("utf-8").index('"A1"') < raw.decode("utf-8").index('"M1"')
    assert write_verdict(tmp_path, result) == path and path.read_bytes() == raw
    result["A1"]["passed"] = False
    with pytest.raises(ValueError):
        write_verdict(tmp_path, result)
    assert path.read_bytes() == raw


def test_units_and_registered_run() -> None:
    cfg = load_config()
    units = controls_units(cfg)
    assert len(units) == len(set(units)) == 20 * (8 * 2 + 2)
    assert {u.seed for u in units} == {0} and {u.size for u in units} == {
        "noise",
        "planted_alloc",
        "planted_var",
    }
    assert {u.size for u in units if u.task == "F1"} == {"noise", "planted_var"}
    assert {u.size for u in units if u.task == "A1"} == {"noise", "planted_alloc"}
    assert {u.fold for u in units} == set(range(20))
    assert "controls" in cli.RUNS
    spec = cli.RUNS["controls"]()
    assert spec.name == "controls" and spec.units == units and spec.function is control_unit
    assert len(spec.config_hash) == len(spec.protocol_hash) == 64
    assert spec.seeds == cfg.controls.seeds
    from aatc.study5.tasks import recipe_for

    for task in cfg.controls.tasks:
        assert controls.control_recipe(cfg, task) == recipe_for(cfg, task)
    for bad in (
        Unit("A1", 0, "planted_var", 0),
        Unit("F1", 0, "planted_alloc", 0),
        Unit("A1", 0, "noise", 1),
    ):
        with pytest.raises(ValueError):
            control_unit(bad)
    with pytest.raises(ValueError):
        datasets_for("B2")


# ----- the real pipeline on a tiny design ----------------------------------------------------


def test_mini_control_runs_and_writes_a_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from aatc.study5 import runner as runner_mod

    monkeypatch.setattr(runner_mod, "repository_state", lambda: ("a" * 40, False))
    cfg = tiny_config(replicates=2)
    spec = controls_run(cfg)
    assert len(spec.units) == 2 * (8 * 2 + 2)
    run_dir = tmp_path / "controls"
    report = execute(spec, run_dir, workers=1)
    assert (report.done, report.pending, report.reason) == (36, 0, "completed")
    store = UnitStore(run_dir)
    arrays, meta = store.read(Unit("A1", 1, "planted_alloc", 0))
    assert set(arrays) == {"delta_ceq", "p"} and arrays["p"].shape == (1,)
    stamps = {"git_sha", "lock_sha256"}  # provenance stamps added by the launcher
    assert {k: v for k, v in meta.items() if k not in stamps} == {
        "task": "A1",
        "dataset": "planted_alloc",
        "replicate": 1,
    }
    assert stamps <= meta.keys()
    arrays, _ = store.read(Unit("F1", 0, "planted_var", 0))
    assert set(arrays) == {"mean_diff", "p"} and 0 < arrays["p"][0] <= 1
    # Units are pure functions of the unit and the configuration.
    again, _ = control_unit(Unit("M3", 1, "noise", 0), cfg)
    stored, _ = store.read(Unit("M3", 1, "noise", 0))
    assert np.array_equal(again["delta_ceq"], stored["delta_ceq"])
    result = verdict(run_dir, cfg)
    assert set(result) == {*cfg.controls.variants, "A1S"}
    for entry in result.values():
        assert set(entry) >= {
            "passed",
            "positive_rate",
            "noise_mean",
            "noise_se",
            "noise_rejections",
        }
    path = write_verdict(run_dir, result)
    assert json.loads(path.read_text(encoding="utf-8")) == json.loads(json.dumps(result))
    assert set(excluded_tasks(result)) <= {*cfg.controls.variants, "A1S"}


def test_tiny_real_controls_workers_match_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from aatc.study5 import runner as runner_mod

    monkeypatch.setattr(runner_mod, "repository_state", lambda: ("a" * 40, False))
    cfg = tiny_config(replicates=2)
    spec = controls_run(cfg)
    execute(spec, tmp_path / "one", workers=1)
    execute(spec, tmp_path / "two", workers=2)
    for unit in spec.units:
        assert (tmp_path / "one" / unit.relative_path).read_bytes() == (
            tmp_path / "two" / unit.relative_path
        ).read_bytes()


@pytest.mark.parametrize("task", ALLOCATORS)
def test_every_allocator_starts_at_equal_weights(task: str) -> None:
    cfg = tiny_config()
    panel = synthetic_panel("noise", 0, cfg)
    split = split_rows(panel, cfg)
    assert 0 < len(split.train_rows) < cfg.controls.train_weeks  # the embargo drops about a year
    assert split.train_rows.max() < cfg.controls.train_weeks
    assert (
        panel.exit_day[split.train_rows].max()
        < panel.decision_day[split.test_rows[0]] - cfg.split.embargo_trading_days
    )
    assert cfg.controls.train_weeks - 1 not in split.train_rows
    weights = allocator_weights(task, panel, split, cfg, Recipe(0.01, 0.0, 0), (0, 1))
    mask = torch.from_numpy(panel.active[split.test_rows])
    torch.testing.assert_close(
        weights, mask.double() / mask.sum(-1, keepdim=True), rtol=0, atol=1e-12
    )
    zero = allocator_control(task, panel, cfg, Recipe(0.01, 0.0, 0), (0,))
    assert abs(zero["delta_ceq"]) < 1e-12


def test_forecaster_starts_at_har() -> None:
    cfg = tiny_config()
    panel = synthetic_panel("noise", 0, cfg)
    split = split_rows(panel, cfg)
    h_har, h_net = forecaster_predictions(panel, split, cfg, Recipe(0.01, 0.0, 0), (0, 1))
    assert np.all(h_har > 0)
    np.testing.assert_allclose(h_net, h_har, rtol=1e-12, atol=0)
    trained_har, trained = forecaster_predictions(panel, split, cfg, Recipe(0.01, 0.0, 5), (0, 1))
    assert np.array_equal(trained_har, h_har) and not np.allclose(trained, h_har, rtol=1e-9)


def test_pipeline_ignores_everything_after_the_decision() -> None:
    cfg = tiny_config()
    data = make_dataset("planted_alloc", 0, cfg)
    panel = build_synthetic_panel(data, cfg)
    cut_row = 100
    cutoff = int(panel.decision_day[cut_row])
    rng = np.random.default_rng(5)
    industries = data.industries.copy()
    future = industries.iloc[cutoff + 1 :]
    industries.iloc[cutoff + 1 :] = 0.05 * rng.standard_normal(future.shape)
    market = pd.DataFrame(
        {"Mkt-RF": industries.to_numpy().mean(axis=1), "RF": 0.0}, index=industries.index
    )
    poisoned = build_synthetic_panel(replace(data, industries=industries, market=market), cfg)
    known = np.flatnonzero(panel.decision_day <= cutoff)
    assert known[-1] == cut_row
    for name in (
        "decision_day",
        "exec_day",
        "active",
        "x_asset",
        "x_market_raw",
        "x_macro_raw",
        "har_raw",
    ):
        assert np.array_equal(getattr(panel, name)[known], getattr(poisoned, name)[known]), name
    assert not np.array_equal(panel.x_asset[known[-1] + 1 :], poisoned.x_asset[known[-1] + 1 :])
    rows = folds.allowed_rows(panel, cut_row, cfg.split.embargo_trading_days)
    assert np.array_equal(
        rows, folds.allowed_rows(poisoned, cut_row, cfg.split.embargo_trading_days)
    )
    stats, stats_poisoned = folds.fit_stats(panel, rows), folds.fit_stats(poisoned, rows)
    for name in ("market_mean", "market_sd", "macro_mean", "macro_sd", "har_mean", "har_sd"):
        assert np.array_equal(getattr(stats, name), getattr(stats_poisoned, name)), name
    assert torch.equal(
        folds.alloc_inputs(panel, known, stats), folds.alloc_inputs(poisoned, known, stats_poisoned)
    )
    assert torch.equal(
        folds.forecaster_inputs(panel, known, stats),
        folds.forecaster_inputs(poisoned, known, stats_poisoned),
    )
