"""Synthetic controls of Study 5 (PROTOCOL section 10): units, run and pass/fail verdict.

Timing: a control fits once on the first `controls.train_weeks` synthetic decision weeks (rows whose
holding window ended inside the embargo before the first test decision are dropped) and evaluates
the last `controls.test_weeks` decision weeks without refits. Inputs come from the real builders.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache, lru_cache, partial
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from aatc.execution import MIB
from aatc.study5 import folds, har, inference, provenance
from aatc.study5.cli import RUNS, register_run
from aatc.study5.config import StudyConfig, load_config, require_frozen, verify_freeze
from aatc.study5.models import ForecasterNet, make_variant
from aatc.study5.panel import Panel
from aatc.study5.runner import RunSpec
from aatc.study5.simulator import get_simulator
from aatc.study5.synthetic import KINDS, build_synthetic_panel, make_dataset
from aatc.study5.trainer import (
    Recipe,
    ensemble_log_variance,
    ensemble_weights,
    predict_forecast,
    predict_weights,
    train_allocator,
    train_forecaster,
)
from aatc.study5.units import Unit, UnitStore

_Floats = NDArray[np.float64]

ALLOCATORS = ("A1", "M1", "M2", "M3", "M4", "M5a", "M5b")
FORECASTER = "F1"
VERDICT_FILE = "verdict.json"
_BPS = 10_000.0
_CONFIG_PATH = "configs/study5.yaml"
_PROTOCOL_PATH = "docs/study5/PROTOCOL.md"
_LOCK_PATH = "configs/study5.lock"


def datasets_for(task: str) -> tuple[str, ...]:
    """Allocators run on noise and planted_alloc, F1 on noise and planted_var."""
    if task in ALLOCATORS:
        return ("noise", "planted_alloc")
    if task == FORECASTER:
        return ("noise", "planted_var")
    raise ValueError(f"unknown control task: {task}")


@dataclass(frozen=True)
class RowSplit:
    train_rows: NDArray[np.int_]
    test_rows: NDArray[np.int_]


def split_rows(panel: Panel, config: StudyConfig) -> RowSplit:
    """Embargoed training rows (relative to the first test decision) and the test rows."""
    ctl = config.controls
    if len(panel.decision_day) < ctl.train_weeks + ctl.test_weeks:
        raise ValueError("synthetic panel is shorter than train_weeks + test_weeks")
    train = folds.allowed_rows(panel, ctl.train_weeks, config.split.embargo_trading_days)
    return RowSplit(train, np.arange(ctl.train_weeks, ctl.train_weeks + ctl.test_weeks))


def control_recipe(config: StudyConfig) -> Recipe:
    rec = config.controls.recipe
    return Recipe(rec.lr, rec.weight_decay, rec.epochs)


@lru_cache(maxsize=4)
def synthetic_panel(kind: str, replicate: int, config: StudyConfig) -> Panel:
    """Per-process cache of one synthetic panel."""
    return build_synthetic_panel(make_dataset(kind, replicate, config), config)


def allocator_weights(
    task: str,
    panel: Panel,
    split: RowSplit,
    config: StudyConfig,
    recipe: Recipe,
    seeds: Sequence[int],
) -> torch.Tensor:
    """Seed-ensemble weights on the test rows (mean of the weight matrices over `seeds`)."""
    if task not in ALLOCATORS:
        raise ValueError(f"not an allocator: {task}")
    stats = folds.fit_stats(panel, split.train_rows)
    regime = task == "M3"
    x_train = folds.alloc_inputs(panel, split.train_rows, stats, regime=regime)
    x_test = folds.alloc_inputs(panel, split.test_rows, stats, regime=regime)
    mask_train = folds.active_mask(panel, split.train_rows)
    mask_test = folds.active_mask(panel, split.test_rows)
    ret_train = torch.from_numpy(panel.ret[split.train_rows])
    rf_train = torch.from_numpy(panel.rf[split.train_rows])
    labels = folds.direction_labels(panel, split.train_rows) if task == "M4" else None
    fm = config.family_m
    small_big = task in ("M5a", "M5b")
    hidden = {"M5a": fm.m5a_hidden, "M5b": fm.m5b_hidden}.get(task, config.network.hidden)
    spec = make_variant(
        task,
        x_train.shape[-1],
        hidden,
        fm.dropout if small_big else 0.0,
        config.network.epsilon,
        fm.momentum_mapping_c,
    )
    out = []
    for seed in seeds:
        states = train_allocator(
            spec,
            x_train,
            mask_train,
            ret_train,
            rf_train,
            recipe,
            seed,
            [recipe.epochs],
            kappa=config.loss.kappa_bps / _BPS,
            lam=config.loss.lambda_,
            smooth_eps=config.training.smooth_abs_eps,
            simulator=get_simulator(config.controls.assets),
            gamma=fm.turnover_penalty,
            sharpe_eps=fm.sharpe_epsilon,
            annualization=float(config.calendar.annualization),
            grad_clip=config.training.grad_clip_norm,
            labels=labels,
        )
        out.append(predict_weights(spec, states[recipe.epochs], x_test, mask_test))
    return ensemble_weights(out)


def _net_returns(weights: torch.Tensor, ret: _Floats, config: StudyConfig) -> _Floats:
    sim = get_simulator(weights.shape[1])
    with torch.no_grad():
        result = sim(weights, torch.from_numpy(ret), config.loss.kappa_bps / _BPS, None)
    return np.asarray(result.net_returns.detach().numpy(), dtype=np.float64)


def allocator_control(
    task: str,
    panel: Panel,
    config: StudyConfig,
    recipe: Recipe | None = None,
    seeds: Sequence[int] | None = None,
) -> dict[str, float]:
    """`delta_ceq = CEQ(model) - CEQ(1/N)` on the test weeks and its one-sided bootstrap p."""
    split = split_rows(panel, config)
    weights = allocator_weights(
        task,
        panel,
        split,
        config,
        recipe if recipe is not None else control_recipe(config),
        seeds if seeds is not None else config.controls.recipe.seeds,
    )
    mask = folds.active_mask(panel, split.test_rows)
    equal = mask.to(weights.dtype) / mask.sum(dim=-1, keepdim=True)
    ret = panel.ret[split.test_rows]
    r_model = _net_returns(weights, ret, config)
    r_equal = _net_returns(equal, ret, config)
    lam, ann = config.loss.lambda_, float(config.calendar.annualization)
    boot = config.inference.bootstrap
    idx = inference.bootstrap_indices(len(r_model), boot.draws, boot.mean_block, boot.seed)
    draws = inference.paired_ceq_delta_draws(r_model, r_equal, idx, lam, ann)
    delta = float(inference.ceq_np(r_model, lam, ann) - inference.ceq_np(r_equal, lam, ann))
    return {"delta_ceq": delta, "p": inference.percentile_p_le(draws)}


def forecaster_predictions(
    panel: Panel,
    split: RowSplit,
    config: StudyConfig,
    recipe: Recipe,
    seeds: Sequence[int],
) -> tuple[_Floats, _Floats]:
    """HAR (fitted on the training rows) and seed-ensemble F1 variance forecasts, test rows."""
    fc = config.forecaster
    train, test = split.train_rows, split.test_rows
    model = har.fit_har(
        np.log(panel.rv[train]),
        panel.har_raw[train],
        panel.active[train],
        fc.variance_floor,
        fc.har_min_rows_intercept,
    )
    h_train = har.har_variance(model, panel.har_raw[train])
    h_test = har.har_variance(model, panel.har_raw[test])
    stats = folds.fit_stats(panel, train)
    z_train = folds.forecaster_inputs(panel, train, stats)
    z_test = folds.forecaster_inputs(panel, test, stats)
    mask_train = folds.active_mask(panel, train)
    preds = []
    for seed in seeds:
        net = ForecasterNet(z_train.shape[-1], config.network.hidden)
        states = train_forecaster(
            net,
            z_train,
            mask_train,
            torch.from_numpy(panel.rv[train]),
            torch.from_numpy(h_train),
            recipe,
            seed,
            [recipe.epochs],
            fc.variance_floor,
            config.training.grad_clip_norm,
        )
        preds.append(predict_forecast(states[recipe.epochs], z_test, torch.from_numpy(h_test)))
    return h_test, ensemble_log_variance(preds).numpy()


def _weekly_qlike(rv: _Floats, h: _Floats, active: NDArray[np.bool_], floor: float) -> _Floats:
    ratio = np.maximum(rv, floor) / np.maximum(h, floor)
    values = np.where(active, ratio - np.log(ratio) - 1, 0.0)
    return np.asarray(values.sum(axis=1) / active.sum(axis=1), dtype=np.float64)


def forecaster_control(
    panel: Panel,
    config: StudyConfig,
    recipe: Recipe | None = None,
    seeds: Sequence[int] | None = None,
) -> dict[str, float]:
    """Mean weekly `QLIKE(HAR) - QLIKE(F1)` on the test weeks and its one-sided DM p."""
    split = split_rows(panel, config)
    h_har, h_net = forecaster_predictions(
        panel,
        split,
        config,
        recipe if recipe is not None else control_recipe(config),
        seeds if seeds is not None else config.controls.recipe.seeds,
    )
    rv = panel.rv[split.test_rows]
    active = panel.active[split.test_rows]
    floor = config.forecaster.variance_floor
    diff = _weekly_qlike(rv, h_har, active, floor) - _weekly_qlike(rv, h_net, active, floor)
    result = inference.dm_one_sided(diff, config.inference.dm_lag, config.inference.untestable_p)
    return {"mean_diff": float(result["mean"]), "p": float(result["p"])}


@cache
def _default_config() -> StudyConfig:
    config = load_config(_CONFIG_PATH)
    require_frozen(config)
    return config


def control_unit(
    unit: Unit, config: StudyConfig | None = None
) -> tuple[dict[str, NDArray[Any]], dict[str, Any]]:
    """Unit(task, fold=replicate, size=dataset, seed=0): one control of one task on one dataset."""
    cfg = config if config is not None else _default_config()
    task, dataset, replicate = unit.task, unit.size, unit.fold
    if dataset not in KINDS or dataset not in datasets_for(task) or unit.seed != 0:
        raise ValueError(f"not a control unit: {unit.unit_id}")
    panel = synthetic_panel(dataset, replicate, cfg)
    if task == FORECASTER:
        res = forecaster_control(panel, cfg)
        arrays = {"mean_diff": np.array([res["mean_diff"]]), "p": np.array([res["p"]])}
    else:
        res = allocator_control(task, panel, cfg)
        arrays = {"delta_ceq": np.array([res["delta_ceq"]]), "p": np.array([res["p"]])}
    return arrays, {"task": task, "dataset": dataset, "replicate": replicate}


def controls_units(config: StudyConfig) -> list[Unit]:
    """All control units, replicate by replicate so that a worker reuses its synthetic panels."""
    units: list[Unit] = []
    for replicate in range(config.controls.replicates):
        for task in config.controls.variants:
            units.extend(Unit(task, replicate, kind, 0) for kind in datasets_for(task))
    return units


def controls_run(config: StudyConfig | None = None) -> RunSpec:
    """The `controls` run; the default configuration is verified against the Freeze lock."""
    if config is None:
        cfg = _default_config()
        lock = verify_freeze(_CONFIG_PATH, _PROTOCOL_PATH, _LOCK_PATH)
        config_hash, protocol_hash = str(lock["config_sha256"]), str(lock["protocol_sha256"])
        function = control_unit
    else:
        cfg, config_hash, protocol_hash = config, "", ""
        function = partial(control_unit, config=cfg)
    return RunSpec(
        "controls",
        controls_units(cfg),
        function,
        cfg.runtime.worker_peak_mib * MIB,
        cfg.runtime.max_workers,
        config_hash,
        protocol_hash,
        cfg.controls.recipe.seeds,
        on_complete=partial(_finish_controls, config=cfg),
        lock_hash=provenance.lock_sha256(Path(_LOCK_PATH).parent.parent),
    )


def _finish_controls(run_dir: Path, config: StudyConfig) -> None:
    write_verdict(run_dir, verdict(run_dir, config))


if "controls" not in RUNS:
    register_run("controls", controls_run)


def _values(store: UnitStore, task: str, dataset: str, key: str, config: StudyConfig) -> _Floats:
    out = []
    for replicate in range(config.controls.replicates):
        unit = Unit(task, replicate, dataset, 0)
        try:
            arrays, _ = store.read(unit)
        except (OSError, ValueError, KeyError) as exc:
            raise ValueError(f"missing control unit: {unit.unit_id}") from exc
        out.append(float(arrays[key][0]))
    return np.array(out)


def _task_verdict(
    task: str, positive_p: _Floats, noise_p: _Floats, noise_stat: _Floats, config: StudyConfig
) -> dict[str, Any]:
    ctl = config.controls
    alpha = config.inference.alpha
    n = len(positive_p)
    finite = bool(np.isfinite(positive_p).all() and np.isfinite(noise_p).all())
    finite = finite and bool(np.isfinite(noise_stat).all())
    positive_rate = float(np.count_nonzero(positive_p < alpha)) / n
    rejections = int(np.count_nonzero(noise_p < alpha))
    noise_mean = float(noise_stat.mean())
    noise_se = float(noise_stat.std(ddof=1) / math.sqrt(n)) if n > 1 else math.inf
    if task == FORECASTER:
        noise_ok = rejections <= ctl.noise_forecaster_max_rejections
    else:
        noise_ok = noise_mean <= ctl.noise_allocator_max_mean_delta_ceq_se * noise_se
    positive_ok = positive_rate >= ctl.positive_min_pass_fraction
    passed = finite and positive_ok and bool(noise_ok)
    return {
        "passed": bool(passed),
        "positive_passed": bool(finite and positive_ok),
        "noise_passed": bool(finite and noise_ok),
        "positive_rate": positive_rate,
        "noise_mean": noise_mean if math.isfinite(noise_mean) else None,
        "noise_se": noise_se if math.isfinite(noise_se) else None,
        "noise_rejections": rejections,
    }


def verdict(run_dir: Path, config: StudyConfig) -> dict[str, dict[str, Any]]:
    """Apply the criteria 2 to 5 of PROTOCOL section 10 to a finished `controls` run.

    A missing unit raises; non-finite values fail. Standard errors use sample standard
    deviation (ddof=1) divided by the square root of the replicate count.
    """
    store = UnitStore(Path(run_dir))
    result: dict[str, dict[str, Any]] = {}
    for task in config.controls.variants:
        noise, positive = datasets_for(task)
        stat = "mean_diff" if task == FORECASTER else "delta_ceq"
        result[task] = _task_verdict(
            task,
            _values(store, task, positive, "p", config),
            _values(store, task, noise, "p", config),
            _values(store, task, noise, stat, config),
            config,
        )
    return result


def excluded_tasks(verdict_: dict[str, dict[str, Any]]) -> list[str]:
    """Tasks that did not pass a control; they are reported as excluded and never run."""
    return sorted(task for task, entry in verdict_.items() if not entry["passed"])


def write_verdict(run_dir: Path, verdict_: dict[str, dict[str, Any]]) -> Path:
    """Write `verdict.json` (UTF-8, sorted keys, LF); a different existing verdict is kept."""
    path = Path(run_dir) / VERDICT_FILE
    data = (json.dumps(verdict_, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")
    lock = verify_freeze(_CONFIG_PATH, _PROTOCOL_PATH, _LOCK_PATH)
    meta = (
        json.dumps(
            {
                "config_hash": str(lock["config_sha256"]),
                "protocol_hash": str(lock["protocol_sha256"]),
            },
            sort_keys=True,
            indent=2,
        )
        + "\n"
    ).encode("utf-8")
    for target, content in ((path, data), (path.with_name("verdict_meta.json"), meta)):
        if target.exists() and target.read_bytes() != content:
            raise ValueError(f"a different {target.name} already exists for this run")
    for target, content in ((path.with_name("verdict_meta.json"), meta), (path, data)):
        if not target.exists():
            name = ""
            try:
                with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as temp:
                    name = temp.name
                    temp.write(content)
                os.replace(name, target)
            finally:
                if name and os.path.exists(name):
                    os.unlink(name)
    return path


__all__ = [
    "ALLOCATORS",
    "FORECASTER",
    "RowSplit",
    "allocator_control",
    "allocator_weights",
    "control_recipe",
    "control_unit",
    "controls_run",
    "controls_units",
    "datasets_for",
    "excluded_tasks",
    "forecaster_control",
    "forecaster_predictions",
    "split_rows",
    "synthetic_panel",
    "verdict",
    "write_verdict",
]
