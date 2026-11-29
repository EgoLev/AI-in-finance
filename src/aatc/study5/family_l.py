"""Secondary classical ML Family L (Ridge L1, HGBR L2, RandomForest L3; D-119).

Timing contract: every fit uses only embargoed training rows (`make_folds` or `controls.split_rows`)
and fold-fixed standardisation (`fit_stats` on training rows only). Predictions on evaluation rows
are mapped to long-only simplex weights via the fixed cross-sectional rank-tilt rule (tau = 4.0)
followed by Euclidean simplex projection, then evaluated in the single Study 5 simulator (R6).
"""

from __future__ import annotations

import importlib
import json
import os
import tempfile
from collections import defaultdict
from collections.abc import Mapping, Sequence
from functools import cache, partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray

from aatc.execution import MIB
from aatc.models.allocation import project_simplex
from aatc.study5 import controls, folds, inference, provenance
from aatc.study5.config import StudyConfig, load_config, require_frozen, verify_freeze
from aatc.study5.family_l_config import (
    FAMILY_L_CONFIG_PATH,
    FAMILY_L_LOCK_PATH,
    FAMILY_L_PROTOCOL_PATH,
    FAMILY_L_TASKS,
    FamilyLConfig,
    combined_lock_sha256,
    family_l_lock_sha256,
    family_l_tuned_complete,
    load_family_l_config,
    require_family_l_frozen,
    verify_family_l_freeze,
)
from aatc.study5.panel import Panel
from aatc.study5.runner import RunSpec, family_l_env_lock_sha256
from aatc.study5.simulator import get_simulator
from aatc.study5.synthetic import KINDS
from aatc.study5.tasks import BASIS_POINTS, CONFIG_PATH, LOCK_PATH, PROTOCOL_PATH, Context
from aatc.study5.trainer import ensemble_weights, validation_objective
from aatc.study5.units import Unit, UnitStore

_Floats = NDArray[np.float64]
_Bools = NDArray[np.bool_]
_Recipe = dict[str, float | int]

VERDICT_FILE = "verdict.json"
CONTROLS_L_DATASETS: tuple[str, str] = ("noise", "planted_alloc")


def _token(value: float) -> str:
    return repr(float(value)).replace(".", "p")


def _un_token(text: str) -> float:
    return float(text.replace("p", "."))


def seeds_for_family_l(
    l_config: FamilyLConfig, task: str, *, tuning: bool = False
) -> tuple[int, ...]:
    """Return tuning or ensemble seeds for a Family L task."""
    spec = getattr(l_config.models, task)
    return tuple(spec.seeds_tuning if tuning else spec.seeds_ensemble)


def family_l_grid(l_config: FamilyLConfig, task: str) -> list[_Recipe]:
    """Enumerate every hyperparameter recipe for a Family L task in canonical order."""
    if task == "L1":
        return [{"alpha_per_obs": float(a)} for a in l_config.models.L1.alpha_per_obs_grid]
    if task == "L2":
        m2 = l_config.models.L2
        return [
            {
                "max_iter": int(mi),
                "learning_rate": float(lr),
                "max_leaf_nodes": int(ml),
            }
            for mi in m2.max_iter_grid
            for lr in m2.learning_rate_grid
            for ml in m2.max_leaf_nodes_grid
        ]
    if task == "L3":
        m3 = l_config.models.L3
        return [
            {"max_depth": int(md), "max_features": float(mf)}
            for md in m3.max_depth_grid
            for mf in m3.max_features_grid
        ]
    raise ValueError(f"unknown Family L task: {task}")


def encode_l_size(task: str, recipe: Mapping[str, float | int]) -> str:
    """Encode a Family L hyperparameter recipe into a dot-free unit size identifier."""
    if task == "L1":
        return f"a{_token(float(recipe['alpha_per_obs']))}"
    if task == "L2":
        return (
            f"mi{int(recipe['max_iter'])}"
            f"_lr{_token(float(recipe['learning_rate']))}"
            f"_ml{int(recipe['max_leaf_nodes'])}"
        )
    if task == "L3":
        return f"md{int(recipe['max_depth'])}_mf{_token(float(recipe['max_features']))}"
    raise ValueError(f"unknown Family L task: {task}")


def decode_l_size(task: str, size: str) -> _Recipe:
    """Invert `encode_l_size` into a typed recipe dictionary."""
    if task == "L1":
        if not size.startswith("a"):
            raise ValueError(f"invalid L1 size: {size}")
        return {"alpha_per_obs": _un_token(size[1:])}
    if task == "L2":
        parts = size.split("_")
        if (
            len(parts) != 3
            or not parts[0].startswith("mi")
            or not parts[1].startswith("lr")
            or not parts[2].startswith("ml")
        ):
            raise ValueError(f"invalid L2 size: {size}")
        return {
            "max_iter": int(parts[0][2:]),
            "learning_rate": _un_token(parts[1][2:]),
            "max_leaf_nodes": int(parts[2][2:]),
        }
    if task == "L3":
        parts = size.split("_")
        if len(parts) != 2 or not parts[0].startswith("md") or not parts[1].startswith("mf"):
            raise ValueError(f"invalid L3 size: {size}")
        return {
            "max_depth": int(parts[0][2:]),
            "max_features": _un_token(parts[1][2:]),
        }
    raise ValueError(f"unknown Family L task: {task}")


def frozen_l_recipe(l_config: FamilyLConfig, task: str) -> _Recipe:
    """Return the frozen Freeze L-B recipe for a Family L task; refuses unfilled slots."""
    if task == "L1":
        slot = l_config.tuned.L1
        if slot.alpha_per_obs is None:
            raise ValueError("family_l.tuned.L1 is not filled (Freeze L-B)")
        return {"alpha_per_obs": float(slot.alpha_per_obs)}
    if task == "L2":
        slot2 = l_config.tuned.L2
        if slot2.max_iter is None or slot2.learning_rate is None or slot2.max_leaf_nodes is None:
            raise ValueError("family_l.tuned.L2 is not filled (Freeze L-B)")
        return {
            "max_iter": int(slot2.max_iter),
            "learning_rate": float(slot2.learning_rate),
            "max_leaf_nodes": int(slot2.max_leaf_nodes),
        }
    if task == "L3":
        slot3 = l_config.tuned.L3
        if slot3.max_depth is None or slot3.max_features is None:
            raise ValueError("family_l.tuned.L3 is not filled (Freeze L-B)")
        return {
            "max_depth": int(slot3.max_depth),
            "max_features": float(slot3.max_features),
        }
    raise ValueError(f"unknown Family L task: {task}")


def rank_tilt_allocate(scores: _Floats, active: _Bools, tilt_strength: float) -> _Floats:
    """Map predicted next-week returns to simplex weights via fixed rank-tilt + projection.

    Timing: operates week by week on decision-time predicted returns `scores[w]` over active
    industries `active[w]` only. Inactive entries receive weight 0. Constant predictions yield
    exact 1/N over active industries.
    """
    if scores.shape != active.shape or scores.ndim != 2:
        raise ValueError("scores and active must be 2D arrays with matching shape")
    if not np.isfinite(tilt_strength) or tilt_strength <= 0:
        raise ValueError("tilt_strength must be finite and positive")
    n_weeks, n_assets = scores.shape
    weights = np.zeros((n_weeks, n_assets), dtype=np.float64)
    for row in range(n_weeks):
        idx = np.flatnonzero(active[row])
        count = len(idx)
        if count == 0:
            raise ValueError(f"row {row} has no active industries")
        vals = np.asarray(scores[row, idx], dtype=np.float64)
        if not np.all(np.isfinite(vals)):
            raise ValueError(f"non-finite predicted score in row {row}")
        if count == 1:
            weights[row, idx[0]] = 1.0
            continue
        ranks = pd.Series(vals).rank(method="average").to_numpy(dtype=np.float64)
        scaled = (ranks - 1.0) / (count - 1.0) - 0.5
        raw = (1.0 + tilt_strength * scaled) / count
        projected = project_simplex(torch.from_numpy(np.ascontiguousarray(raw, dtype=np.float64)))
        weights[row, idx] = projected.detach().numpy()
    return weights


def _build_estimator(
    task: str,
    recipe: Mapping[str, float | int],
    seed: int,
    n_obs: int,
    l_config: FamilyLConfig,
) -> Any:
    """Instantiate the configured scikit-learn estimator with lazy import."""
    if task == "L1":
        mod = importlib.import_module("sklearn.linear_model")
        spec = l_config.models.L1
        return mod.Ridge(
            alpha=float(recipe["alpha_per_obs"]) * float(n_obs),
            fit_intercept=spec.fit_intercept,
            solver=spec.solver,
        )
    if task == "L2":
        mod = importlib.import_module("sklearn.ensemble")
        spec2 = l_config.models.L2
        return mod.HistGradientBoostingRegressor(
            loss=spec2.loss,
            max_iter=int(recipe["max_iter"]),
            learning_rate=float(recipe["learning_rate"]),
            max_leaf_nodes=int(recipe["max_leaf_nodes"]),
            min_samples_leaf=spec2.min_samples_leaf,
            l2_regularization=spec2.l2_regularization,
            early_stopping=spec2.early_stopping,
            max_bins=spec2.max_bins,
            random_state=int(seed),
        )
    if task == "L3":
        mod = importlib.import_module("sklearn.ensemble")
        spec3 = l_config.models.L3
        return mod.RandomForestRegressor(
            n_estimators=spec3.n_estimators,
            max_depth=int(recipe["max_depth"]),
            max_features=float(recipe["max_features"]),
            min_samples_leaf=spec3.min_samples_leaf,
            max_samples=spec3.max_samples,
            n_jobs=spec3.n_jobs,
            random_state=int(seed),
        )
    raise ValueError(f"unknown Family L task: {task}")


def fit_predict_family_l(
    task: str,
    x_train: _Floats,
    active_train: _Bools,
    ret_train: _Floats,
    x_eval: _Floats,
    active_eval: _Bools,
    recipe: Mapping[str, float | int],
    seed: int,
    l_config: FamilyLConfig,
) -> tuple[_Floats, _Floats]:
    """Fit one Family L model on stacked active training rows and allocate on evaluation rows.

    Timing: uses strictly `x_train` / `ret_train` where `active_train` is True; predicts on
    `x_eval` where `active_eval` is True and converts scores via `rank_tilt_allocate`.
    """
    x_tr = np.ascontiguousarray(x_train[active_train], dtype=np.float64)
    y_tr = np.ascontiguousarray(ret_train[active_train], dtype=np.float64)
    if x_tr.shape[0] == 0:
        raise ValueError("no active training observations")
    estimator = _build_estimator(task, recipe, seed, int(y_tr.shape[0]), l_config)
    estimator.fit(x_tr, y_tr)
    scores = np.zeros(active_eval.shape, dtype=np.float64)
    if active_eval.any():
        x_ev = np.ascontiguousarray(x_eval[active_eval], dtype=np.float64)
        preds = np.asarray(estimator.predict(x_ev), dtype=np.float64)
        scores[active_eval] = preds
    weights = rank_tilt_allocate(scores, active_eval, l_config.allocation.tilt_strength)
    return weights, scores


# ---------------------------------------------------------------------------------------------
# Tuning (data <= 1989)
# ---------------------------------------------------------------------------------------------


def tuning_l_units(l_config: FamilyLConfig, core_config: StudyConfig) -> list[Unit]:
    """All 59 tuning units for Family L (5 L1 + 36 L2 + 18 L3), keyed by validation year."""
    year = core_config.split.tuning.validation_first_year
    units: list[Unit] = []
    for task in l_config.tasks:
        seeds = seeds_for_family_l(l_config, task, tuning=True)
        for recipe in family_l_grid(l_config, task):
            size = encode_l_size(task, recipe)
            for seed in seeds:
                units.append(Unit(task, year, size, seed))
    return units


def tuning_l_unit(
    unit: Unit, ctx: Context, l_config: FamilyLConfig
) -> tuple[dict[str, NDArray[Any]], dict[str, Any]]:
    """Run one Family L tuning unit on the settled 1927-1979 / 1980-1989 tuning fold."""
    if unit.task not in FAMILY_L_TASKS:
        raise ValueError(f"not a Family L task: {unit.task}")
    fold = ctx.folds["tuning"][0]
    if unit.fold != fold.year:
        raise ValueError(f"tuning_l fold {unit.fold} does not match {fold.year}")
    recipe = decode_l_size(unit.task, unit.size)
    panel, config = ctx.panel, ctx.config
    stats = folds.fit_stats(panel, fold.train_rows)
    x_train = folds.alloc_inputs(panel, fold.train_rows, stats, regime=False).numpy()
    x_eval = folds.alloc_inputs(panel, fold.eval_rows, stats, regime=False).numpy()
    active_train = panel.active[fold.train_rows]
    active_eval = panel.active[fold.eval_rows]
    ret_train = panel.ret[fold.train_rows]
    ret_eval = panel.ret[fold.eval_rows]

    weights_eval, _ = fit_predict_family_l(
        unit.task,
        x_train,
        active_train,
        ret_train,
        x_eval,
        active_eval,
        recipe,
        unit.seed,
        l_config,
    )
    kappa = config.loss.kappa_bps / BASIS_POINTS
    lam = config.loss.lambda_
    ann = float(config.calendar.annualization)
    val_loss = validation_objective(
        torch.from_numpy(weights_eval),
        torch.from_numpy(np.ascontiguousarray(ret_eval, dtype=np.float64)),
        kappa,
        lam,
        ann,
        ctx.simulator,
    )
    arrays: dict[str, NDArray[Any]] = {"validation": np.array([val_loss], dtype=np.float64)}
    meta: dict[str, Any] = {
        "task": unit.task,
        "seed": unit.seed,
        "size": unit.size,
        **recipe,
        "train_rows": len(fold.train_rows),
        "eval_rows": len(fold.eval_rows),
    }
    return arrays, meta


def _tie_key(task: str, size: str) -> tuple[float, ...]:
    """Deterministic tie-break key (smaller wins = simpler / stronger regularisation)."""
    recipe = decode_l_size(task, size)
    if task == "L1":
        return (-float(recipe["alpha_per_obs"]),)
    if task == "L2":
        return (
            float(recipe["max_iter"]),
            float(recipe["max_leaf_nodes"]),
            float(recipe["learning_rate"]),
        )
    if task == "L3":
        return (float(recipe["max_depth"]), float(recipe["max_features"]))
    raise ValueError(f"unknown Family L task: {task}")


def summarise_tuning_l(
    run_dir: str | Path, l_config: FamilyLConfig, core_config: StudyConfig
) -> dict[str, Any]:
    """Average validation -CEQ over tuning seeds and select one recipe per Family L task."""
    store = UnitStore(Path(run_dir))
    selected: dict[str, _Recipe] = {}
    tables: dict[str, list[dict[str, Any]]] = {}
    for task in l_config.tasks:
        sums: dict[str, list[float]] = defaultdict(list)
        for unit in [u for u in tuning_l_units(l_config, core_config) if u.task == task]:
            if not store.done(unit):
                raise ValueError(f"missing tuning_l unit: {unit.unit_id}")
            arrays, _ = store.read(unit)
            val = float(arrays["validation"][0])
            if not np.isfinite(val):
                raise ValueError(f"non-finite validation loss in {unit.unit_id}")
            sums[unit.size].append(val)
        means = {size: sum(vals) / len(vals) for size, vals in sums.items()}
        best_size = min(means, key=lambda s: (means[s], _tie_key(task, s)))
        selected[task] = decode_l_size(task, best_size)
        tables[task] = [
            {"size": s, **decode_l_size(task, s), "mean_validation": means[s]}
            for s in sorted(means, key=lambda s: (means[s], _tie_key(task, s)))
        ]
    return {"tuned": selected, "tables": tables}


def render_family_l_tuned_yaml(block: Mapping[str, Mapping[str, float | int]]) -> str:
    """Render the `tuned:` block of `configs/study5_family_l.yaml`."""
    l1 = block["L1"]
    l2 = block["L2"]
    l3 = block["L3"]
    lines = [
        "tuned:",
        f"  L1: {{ alpha_per_obs: {float(l1['alpha_per_obs'])!r} }}",
        (
            f"  L2: {{ max_iter: {int(l2['max_iter'])}, "
            f"learning_rate: {float(l2['learning_rate'])!r}, "
            f"max_leaf_nodes: {int(l2['max_leaf_nodes'])} }}"
        ),
        (
            f"  L3: {{ max_depth: {int(l3['max_depth'])}, "
            f"max_features: {float(l3['max_features'])!r} }}"
        ),
    ]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------------------------
# Pretest & walk-forward folds
# ---------------------------------------------------------------------------------------------


def fold_l_unit(
    unit: Unit, phase: str, ctx: Context, l_config: FamilyLConfig
) -> tuple[dict[str, NDArray[Any]], dict[str, Any]]:
    """Run one Family L annual fold (expanding window, embargoed, fold-fixed stats)."""
    if unit.task not in FAMILY_L_TASKS or unit.size != "all":
        raise ValueError(f"not a Family L fold unit: {unit.unit_id}")
    if unit.seed not in seeds_for_family_l(l_config, unit.task, tuning=False):
        raise ValueError(f"invalid seed {unit.seed} for {unit.task}")
    by_year = {f.year: f for f in ctx.folds[phase]}
    if unit.fold not in by_year:
        raise ValueError(f"{phase} has no fold {unit.fold}")
    fold = by_year[unit.fold]
    panel = ctx.panel
    recipe = frozen_l_recipe(l_config, unit.task)
    stats = folds.fit_stats(panel, fold.train_rows)
    x_train = folds.alloc_inputs(panel, fold.train_rows, stats, regime=False).numpy()
    x_eval = folds.alloc_inputs(panel, fold.eval_rows, stats, regime=False).numpy()
    weights, _ = fit_predict_family_l(
        unit.task,
        x_train,
        panel.active[fold.train_rows],
        panel.ret[fold.train_rows],
        x_eval,
        panel.active[fold.eval_rows],
        recipe,
        unit.seed,
        l_config,
    )
    active_counts = panel.active[fold.eval_rows].sum(axis=1)
    arrays: dict[str, NDArray[Any]] = {
        "rows": np.asarray(fold.eval_rows, dtype=np.int64),
        "weights": np.ascontiguousarray(weights, dtype=np.float64),
    }
    meta: dict[str, Any] = {
        "task": unit.task,
        "phase": phase,
        "fold": unit.fold,
        "seed": unit.seed,
        **recipe,
        "train_rows": len(fold.train_rows),
        "eval_rows": len(fold.eval_rows),
        "eval_missing": int(panel.missing_count[fold.eval_rows].sum()),
        "eval_active_min": int(active_counts.min()),
        "eval_active_max": int(active_counts.max()),
    }
    return arrays, meta


# ---------------------------------------------------------------------------------------------
# Synthetic controls (`controls_l`)
# ---------------------------------------------------------------------------------------------


def controls_l_units(core_config: StudyConfig, l_config: FamilyLConfig) -> list[Unit]:
    """All 120 controls_l units (20 replicates x 3 tasks x {noise, planted_alloc})."""
    units: list[Unit] = []
    for replicate in range(core_config.controls.replicates):
        for task in l_config.tasks:
            units.extend(Unit(task, replicate, kind, 0) for kind in CONTROLS_L_DATASETS)
    return units


def family_l_control(
    task: str,
    panel: Panel,
    core_config: StudyConfig,
    l_config: FamilyLConfig,
    recipe: Mapping[str, float | int] | None = None,
    seeds: Sequence[int] | None = None,
) -> dict[str, float]:
    """`delta_ceq = CEQ(Lk) - CEQ(1/N)` on synthetic test weeks and one-sided bootstrap p."""
    if task not in FAMILY_L_TASKS:
        raise ValueError(f"not a Family L task: {task}")
    split = controls.split_rows(panel, core_config)
    rec = dict(recipe) if recipe is not None else frozen_l_recipe(l_config, task)
    use_seeds = (
        tuple(seeds) if seeds is not None else seeds_for_family_l(l_config, task, tuning=False)
    )
    stats = folds.fit_stats(panel, split.train_rows)
    x_train = folds.alloc_inputs(panel, split.train_rows, stats, regime=False).numpy()
    x_test = folds.alloc_inputs(panel, split.test_rows, stats, regime=False).numpy()
    active_train = panel.active[split.train_rows]
    active_test = panel.active[split.test_rows]
    ret_train = panel.ret[split.train_rows]
    per_seed = [
        torch.from_numpy(
            fit_predict_family_l(
                task, x_train, active_train, ret_train, x_test, active_test, rec, seed, l_config
            )[0]
        )
        for seed in use_seeds
    ]
    weights = ensemble_weights(per_seed)
    mask = folds.active_mask(panel, split.test_rows)
    equal = mask.to(weights.dtype) / mask.sum(dim=-1, keepdim=True)
    ret = panel.ret[split.test_rows]
    sim = get_simulator(weights.shape[1])
    kappa = core_config.loss.kappa_bps / BASIS_POINTS
    with torch.no_grad():
        r_model = np.asarray(
            sim(weights, torch.from_numpy(ret), kappa, None).net_returns.detach().numpy(),
            dtype=np.float64,
        )
        r_equal = np.asarray(
            sim(equal, torch.from_numpy(ret), kappa, None).net_returns.detach().numpy(),
            dtype=np.float64,
        )
    lam, ann = core_config.loss.lambda_, float(core_config.calendar.annualization)
    boot = core_config.inference.bootstrap
    idx = inference.bootstrap_indices(len(r_model), boot.draws, boot.mean_block, boot.seed)
    draws = inference.paired_ceq_delta_draws(r_model, r_equal, idx, lam, ann)
    delta = float(inference.ceq_np(r_model, lam, ann) - inference.ceq_np(r_equal, lam, ann))
    return {"delta_ceq": delta, "p": inference.percentile_p_le(draws)}


@cache
def _default_configs(root: str = ".") -> tuple[StudyConfig, FamilyLConfig]:
    base = Path(root)
    core = load_config(base / CONFIG_PATH)
    require_frozen(core)
    fam = load_family_l_config(base / FAMILY_L_CONFIG_PATH)
    require_family_l_frozen(fam)
    return core, fam


def controls_l_unit(
    unit: Unit,
    core_config: StudyConfig | None = None,
    l_config: FamilyLConfig | None = None,
    root: str = ".",
) -> tuple[dict[str, NDArray[Any]], dict[str, Any]]:
    """Unit(task, fold=replicate, size=dataset, seed=0): one Family L control unit."""
    if core_config is None or l_config is None:
        core_cfg, l_cfg = _default_configs(root)
    else:
        core_cfg, l_cfg = core_config, l_config
    task, dataset, replicate = unit.task, unit.size, unit.fold
    if (
        task not in FAMILY_L_TASKS
        or dataset not in KINDS
        or dataset not in CONTROLS_L_DATASETS
        or unit.seed != 0
    ):
        raise ValueError(f"not a controls_l unit: {unit.unit_id}")
    panel = controls.synthetic_panel(dataset, replicate, core_cfg)
    res = family_l_control(task, panel, core_cfg, l_cfg)
    arrays: dict[str, NDArray[Any]] = {
        "delta_ceq": np.array([res["delta_ceq"]], dtype=np.float64),
        "p": np.array([res["p"]], dtype=np.float64),
    }
    return arrays, {"task": task, "dataset": dataset, "replicate": replicate}


def verdict_l(
    run_dir: Path, core_config: StudyConfig, l_config: FamilyLConfig
) -> dict[str, dict[str, Any]]:
    """Apply PROTOCOL section 10 allocator pass/fail criteria to a finished `controls_l` run."""
    store = UnitStore(Path(run_dir))
    result: dict[str, dict[str, Any]] = {}
    for task in l_config.tasks:
        result[task] = controls._task_verdict(
            task,
            controls._values(store, task, "planted_alloc", "p", core_config),
            controls._values(store, task, "noise", "p", core_config),
            controls._values(store, task, "noise", "delta_ceq", core_config),
            core_config,
        )
    return result


def write_verdict_l(
    run_dir: Path, verdict_: dict[str, dict[str, Any]], root: str | Path = "."
) -> Path:
    """Write `controls_l/verdict.json` and dual-lock `verdict_meta.json`."""
    base = Path(root)
    path = Path(run_dir) / VERDICT_FILE
    data = (json.dumps(verdict_, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")
    core_lock = verify_freeze(base / CONFIG_PATH, base / PROTOCOL_PATH, base / LOCK_PATH)
    l_lock = verify_family_l_freeze(
        base / FAMILY_L_CONFIG_PATH,
        base / FAMILY_L_PROTOCOL_PATH,
        base / FAMILY_L_LOCK_PATH,
    )
    meta = (
        json.dumps(
            {
                "combined_lock_sha256": combined_lock_sha256(base),
                "config_hash": str(l_lock["config_sha256"]),
                "core_config_hash": str(core_lock["config_sha256"]),
                "core_lock_sha256": provenance.lock_sha256(base),
                "core_protocol_hash": str(core_lock["protocol_sha256"]),
                "family_l_lock_sha256": family_l_lock_sha256(base),
                "protocol_hash": str(l_lock["protocol_sha256"]),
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


def _finish_controls_l(
    run_dir: Path, core_config: StudyConfig, l_config: FamilyLConfig, root: str = "."
) -> None:
    write_verdict_l(run_dir, verdict_l(run_dir, core_config, l_config), root=root)


def controls_l_run(
    core_config: StudyConfig | None = None,
    l_config: FamilyLConfig | None = None,
    root: str | Path = ".",
) -> RunSpec:
    """The `controls_l` run; binds BOTH core Freeze B and Family L Freeze LB by default."""
    base = Path(root)
    extra_binding: dict[str, Any] = {}
    if core_config is None or l_config is None:
        core_cfg, l_cfg = _default_configs(str(base))
        core_lock = verify_freeze(base / CONFIG_PATH, base / PROTOCOL_PATH, base / LOCK_PATH)
        if core_lock.get("freeze") != "B":
            raise RuntimeError("controls_l: core Freeze B is required")
        l_lock = verify_family_l_freeze(
            base / FAMILY_L_CONFIG_PATH,
            base / FAMILY_L_PROTOCOL_PATH,
            base / FAMILY_L_LOCK_PATH,
        )
        if l_lock.get("freeze") != "LB" or not family_l_tuned_complete(l_cfg):
            raise RuntimeError("controls_l: Family L Freeze LB is required (L1, L2, L3 filled)")
        config_hash = str(l_lock["config_sha256"])
        protocol_hash = str(l_lock["protocol_sha256"])
        lock_hash = combined_lock_sha256(base)
        extra_binding = {
            "combined_lock_sha256": lock_hash,
            "core_config_hash": str(core_lock["config_sha256"]),
            "core_lock_sha256": provenance.lock_sha256(base),
            "core_protocol_hash": str(core_lock["protocol_sha256"]),
            "family_l_lock_sha256": family_l_lock_sha256(base),
        }
        function = partial(controls_l_unit, root=str(base))
    else:
        core_cfg, l_cfg = core_config, l_config
        config_hash, protocol_hash, lock_hash = "", "", ""
        function = partial(controls_l_unit, core_config=core_cfg, l_config=l_cfg, root=str(base))
    seeds = sorted(
        {s for task in l_cfg.tasks for s in seeds_for_family_l(l_cfg, task, tuning=False)}
    )
    return RunSpec(
        "controls_l",
        controls_l_units(core_cfg, l_cfg),
        function,
        core_cfg.runtime.worker_peak_mib * MIB,
        core_cfg.runtime.max_workers,
        config_hash,
        protocol_hash,
        seeds,
        on_complete=partial(
            _finish_controls_l, core_config=core_cfg, l_config=l_cfg, root=str(base)
        ),
        lock_hash=lock_hash,
        extra_binding=extra_binding,
        env_lock_sha256=family_l_env_lock_sha256(base),
    )


__all__ = [
    "CONTROLS_L_DATASETS",
    "FAMILY_L_TASKS",
    "controls_l_run",
    "controls_l_unit",
    "controls_l_units",
    "decode_l_size",
    "encode_l_size",
    "family_l_control",
    "family_l_grid",
    "fit_predict_family_l",
    "fold_l_unit",
    "frozen_l_recipe",
    "rank_tilt_allocate",
    "render_family_l_tuned_yaml",
    "seeds_for_family_l",
    "summarise_tuning_l",
    "tuning_l_unit",
    "tuning_l_units",
    "verdict_l",
    "write_verdict_l",
]
