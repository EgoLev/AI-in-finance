"""Pure per-unit computations of the Study 5 runs (PROTOCOL sections 6-9, 12).

Every unit function is a deterministic function of the unit, the frozen configuration and the
panel. Timing contract: a decision row uses inputs at its decision close only; the training rows
of a fold come from `folds.make_folds` (or `allowed_rows` for a learning-curve size) and are
separated from the first evaluation decision by the embargo; fold statistics (feature moments,
regime medians, HAR coefficients) are fitted on the training rows only and applied unchanged to
the evaluation rows. Labels (M4) and realised variances come from training rows only.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from aatc.study5 import har
from aatc.study5.config import StudyConfig, load_config, require_frozen, verify_freeze
from aatc.study5.folds import (
    Fold,
    active_mask,
    alloc_inputs,
    allowed_rows,
    direction_labels,
    fit_stats,
    forecaster_inputs,
    make_folds,
)
from aatc.study5.losses import qlike_loss
from aatc.study5.models import (
    VARIANTS,
    Allocator,
    ForecasterNet,
    StaticLogits,
    VariantSpec,
    make_variant,
)
from aatc.study5.panel import Panel, build_panel
from aatc.study5.simulator import get_simulator
from aatc.study5.trainer import (
    Recipe,
    Simulator,
    State,
    predict_forecast,
    predict_weights,
    train_allocator,
    train_forecaster,
    train_static,
    validation_objective,
)
from aatc.study5.units import Unit

__all__ = [
    "ALLOCATOR_TASKS",
    "TUNED_TASKS",
    "Context",
    "context",
    "dispatch",
    "fold_unit",
    "learning_curve_unit",
    "make_context",
    "parse_tuning_recipe",
    "parse_tuning_size",
    "recipe_for",
    "tuning_size",
    "tuning_unit",
    "variant_spec",
]

CONFIG_PATH = "configs/study5.yaml"
PROTOCOL_PATH = "docs/study5/PROTOCOL.md"
LOCK_PATH = "configs/study5.lock"

ALLOCATOR_TASKS: tuple[str, ...] = (*VARIANTS, "A1S")
FORECAST_TASK = "F1"
STATIC_TASK = "B2"
RHO_TASK = "A1"
TUNED_TASKS: tuple[str, ...] = ("A1", FORECAST_TASK, *VARIANTS[1:])
PHASES = ("pretest", "test")
BASIS_POINTS = 10_000

Arrays = dict[str, NDArray[Any]]
_Rows = NDArray[np.int_]


@dataclass(frozen=True, eq=False)
class Context:
    """Frozen configuration, the panel, the three phases' folds and the 49-asset simulator."""

    config: StudyConfig
    panel: Panel
    folds: dict[str, list[Fold]]
    simulator: Simulator


def make_context(config: StudyConfig, panel: Panel) -> Context:
    """Assemble the context from an already built panel (also used for synthetic panels)."""
    folds = {phase: make_folds(panel, config, phase) for phase in ("tuning", *PHASES)}
    return Context(config, panel, folds, get_simulator(len(panel.industries)))


@functools.cache
def context(root: str = ".", phase: str = "test") -> Context:
    """Build and cache only the requested phase's settled panel and folds."""
    if phase not in ("tuning", *PHASES):
        raise ValueError(f"unknown phase: {phase}")
    base = Path(root)
    config = load_config(base / CONFIG_PATH)
    require_frozen(config)
    verify_freeze(base / CONFIG_PATH, base / PROTOCOL_PATH, base / LOCK_PATH)
    panel = build_panel(config, base, phase=phase)  # type: ignore[arg-type]
    return Context(
        config,
        panel,
        {phase: make_folds(panel, config, phase)},
        get_simulator(len(panel.industries)),
    )


# ---------------------------------------------------------------------------------------------
# Naming and recipes
# ---------------------------------------------------------------------------------------------


def _token(value: float) -> str:
    """Encode a grid value as a simple identifier fragment (a dot is not allowed in a size)."""
    return repr(float(value)).replace(".", "p")


def tuning_size(lr: float, weight_decay: float, rho: float = 0.0) -> str:
    """Unit size of a tuning unit, for example `lr0p001_wd0p0001`."""
    size = f"lr{_token(lr)}_wd{_token(weight_decay)}"
    return size if rho == 0 else f"{size}_rho{_token(rho)}"


def parse_tuning_size(size: str) -> tuple[float, float]:
    """Invert `tuning_size`."""
    head, separator, tail = size.partition("_wd")
    if not separator or not head.startswith("lr"):
        raise ValueError(f"not a tuning size: {size}")
    return float(head[2:].replace("p", ".")), float(tail.replace("p", "."))


def parse_tuning_recipe(size: str) -> tuple[float, float, float]:
    """Decode a tuning size, with zero for the original form."""
    base, separator, tail = size.partition("_rho")
    lr, wd = parse_tuning_size(base)
    rho = float(tail.replace("p", ".")) if separator else 0.0
    return lr, wd, rho


def recipe_for(config: StudyConfig, task: str) -> Recipe:
    """Frozen recipe of a task (B2 reuses A1); refuses unfilled Freeze B slots."""
    if task == "A1S":
        fixed = config.training.a1s
        return Recipe(fixed.lr, fixed.weight_decay, fixed.epochs, fixed.rho)
    slot = getattr(config.training.tuned, "A1" if task == STATIC_TASK else task)
    if slot.lr is None or slot.weight_decay is None or slot.epochs is None:
        raise ValueError(f"training.tuned.{task} is not filled (Freeze B)")
    rho = 0.0
    if task == RHO_TASK:
        rho_value = config.training.tuned.A1.rho
        if rho_value is None:
            raise ValueError("training.tuned.A1.rho is not filled (Freeze B)")
        rho = float(rho_value)
    return Recipe(float(slot.lr), float(slot.weight_decay), int(slot.epochs), rho)


def variant_spec(config: StudyConfig, task: str, in_dim: int) -> VariantSpec:
    """Hyperparameters of an allocator from `network` and `family_m`."""
    family = config.family_m
    sized = {"M5a": family.m5a_hidden, "M5b": family.m5b_hidden}
    dropout = family.dropout if task in sized else 0.0
    return make_variant(
        "A1" if task == "A1S" else task,
        in_dim,
        sized.get(task, config.network.hidden),
        dropout,
        config.network.epsilon,
        family.momentum_mapping_c,
    )


def _kappa(config: StudyConfig) -> float:
    return config.loss.kappa_bps / BASIS_POINTS


def _f64(values: NDArray[Any]) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(values, dtype=np.float64))


# ---------------------------------------------------------------------------------------------
# Allocators
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Batch:
    x: torch.Tensor
    mask: torch.Tensor
    ret: torch.Tensor


@dataclass(frozen=True)
class _AllocatorFit:
    spec: VariantSpec
    states: dict[int, State]
    train: _Batch
    evaluation: _Batch


def _fit_allocator(
    ctx: Context,
    task: str,
    train_rows: _Rows,
    eval_rows: _Rows,
    recipe: Recipe,
    seed: int,
    checkpoints: Sequence[int],
) -> _AllocatorFit:
    """Train one trajectory on the training rows; inputs of both row sets use training moments."""
    config, panel = ctx.config, ctx.panel
    stats = fit_stats(panel, train_rows)
    regime = task == "M3"

    def batch(rows: _Rows) -> _Batch:
        return _Batch(
            alloc_inputs(panel, rows, stats, regime),
            active_mask(panel, rows),
            _f64(panel.ret[rows]),
        )

    train, evaluation = batch(train_rows), batch(eval_rows)
    spec = variant_spec(config, task, int(train.x.shape[-1]))
    labels = direction_labels(panel, train_rows) if task == "M4" else None
    states = train_allocator(
        spec,
        train.x,
        train.mask,
        train.ret,
        _f64(panel.rf[train_rows]),
        recipe,
        seed,
        checkpoints,
        kappa=_kappa(config),
        lam=config.loss.lambda_,
        smooth_eps=config.training.smooth_abs_eps,
        simulator=ctx.simulator,
        gamma=config.family_m.turnover_penalty,
        sharpe_eps=config.family_m.sharpe_epsilon,
        annualization=float(config.calendar.annualization),
        grad_clip=config.training.grad_clip_norm,
        labels=labels,
    )
    return _AllocatorFit(spec, states, train, evaluation)


def _allocator_value(ctx: Context, weights: torch.Tensor, ret: torch.Tensor) -> float:
    """Primary objective: minus the certainty equivalent of exact-cost net returns."""
    config = ctx.config
    return validation_objective(
        weights,
        ret,
        _kappa(config),
        config.loss.lambda_,
        float(config.calendar.annualization),
        ctx.simulator,
    )


# ---------------------------------------------------------------------------------------------
# Forecaster
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _ForecastFit:
    states: dict[int, State]
    z_train: torch.Tensor
    z_eval: torch.Tensor
    har_train: torch.Tensor
    har_eval: torch.Tensor
    rv_train: torch.Tensor
    rv_eval: torch.Tensor
    mask_train: torch.Tensor
    mask_eval: torch.Tensor


def _har_terms(panel: Panel, rows: _Rows) -> NDArray[np.float64]:
    """HAR terms of the supplied decisions; inactive industries (NaN terms) get 0."""
    return np.where(panel.active[rows][..., None], panel.har_raw[rows], 0.0)


def har_forecasts(ctx: Context, train_rows: _Rows, *row_sets: _Rows) -> list[NDArray[np.float64]]:
    """Fit the HAR on the training rows only and forecast each row set (floor if inactive)."""
    panel, floor = ctx.panel, ctx.config.forecaster.variance_floor
    model = har.fit_har(
        np.log(panel.rv[train_rows]),
        _har_terms(panel, train_rows),
        panel.active[train_rows],
        floor,
        ctx.config.forecaster.har_min_rows_intercept,
    )
    return [
        np.where(panel.active[rows], har.har_variance(model, _har_terms(panel, rows)), floor)
        for rows in row_sets
    ]


def _fit_forecaster(
    ctx: Context,
    train_rows: _Rows,
    eval_rows: _Rows,
    recipe: Recipe,
    seed: int,
    checkpoints: Sequence[int],
) -> _ForecastFit:
    config, panel = ctx.config, ctx.panel
    stats = fit_stats(panel, train_rows)
    z_train = forecaster_inputs(panel, train_rows, stats)
    z_eval = forecaster_inputs(panel, eval_rows, stats)
    har_train, har_eval = (_f64(h) for h in har_forecasts(ctx, train_rows, train_rows, eval_rows))
    mask_train, mask_eval = active_mask(panel, train_rows), active_mask(panel, eval_rows)
    rv_train, rv_eval = _f64(panel.rv[train_rows]), _f64(panel.rv[eval_rows])
    net = ForecasterNet(int(z_train.shape[-1]), config.network.hidden)
    states = train_forecaster(
        net,
        z_train,
        mask_train,
        rv_train,
        har_train,
        recipe,
        seed,
        checkpoints,
        config.forecaster.variance_floor,
        config.training.grad_clip_norm,
    )
    return _ForecastFit(
        states, z_train, z_eval, har_train, har_eval, rv_train, rv_eval, mask_train, mask_eval
    )


def _qlike(
    ctx: Context, state: State, z: torch.Tensor, h: torch.Tensor, rv: torch.Tensor, m: torch.Tensor
) -> float:
    forecast = predict_forecast(state, z, h)
    return float(qlike_loss(rv, forecast, ctx.config.forecaster.variance_floor, m))


# ---------------------------------------------------------------------------------------------
# Tuning units
# ---------------------------------------------------------------------------------------------


def tuning_unit(
    unit: Unit, ctx: Context | None = None, *, extended: bool = False
) -> tuple[Arrays, dict[str, Any]]:
    """Train once to the largest epoch checkpoint on the inner training rows (data <= 1979).

    Validation rows are the settled decisions of 1980-1989 (PROTOCOL section 8). Arrays:
    `epochs`, `validation` and `train_value` at each checkpoint of `training.epochs_grid`.
    """
    ctx = ctx or context(phase="tuning")
    config = ctx.config
    lr, weight_decay, rho = parse_tuning_recipe(unit.size)
    training = config.training
    if (
        unit.task not in TUNED_TASKS
        or (extended and unit.task not in training.extension_tasks)
        or unit.fold != config.split.tuning.validation_first_year
        or unit.seed not in training.tuning_seeds
        or lr not in training.lr_grid
        or weight_decay not in training.weight_decay_grid
        or rho not in training.rho_grid
        or (rho > 0 and (unit.task != RHO_TASK or extended))
    ):
        raise ValueError(f"not a tuning unit of the grid: {unit.unit_id}")
    fold = ctx.folds["tuning"][0]
    epochs = sorted(
        (*training.epochs_grid, training.epochs_extension) if extended else training.epochs_grid
    )
    recipe = Recipe(lr, weight_decay, epochs[-1], rho)
    validation: list[float] = []
    train_value: list[float] = []
    if unit.task == FORECAST_TASK:
        ff = _fit_forecaster(ctx, fold.train_rows, fold.eval_rows, recipe, unit.seed, epochs)
        for epoch in epochs:
            state = ff.states[epoch]
            validation.append(_qlike(ctx, state, ff.z_eval, ff.har_eval, ff.rv_eval, ff.mask_eval))
            train_value.append(
                _qlike(ctx, state, ff.z_train, ff.har_train, ff.rv_train, ff.mask_train)
            )
    else:
        af = _fit_allocator(
            ctx, unit.task, fold.train_rows, fold.eval_rows, recipe, unit.seed, epochs
        )
        for epoch in epochs:
            for batch, out in ((af.evaluation, validation), (af.train, train_value)):
                weights = predict_weights(af.spec, af.states[epoch], batch.x, batch.mask)
                out.append(_allocator_value(ctx, weights, batch.ret))
    arrays: Arrays = {
        "epochs": np.asarray(epochs, dtype=np.int64),
        "validation": np.asarray(validation, dtype=np.float64),
        "train_value": np.asarray(train_value, dtype=np.float64),
    }
    meta = {
        "kind": "tuning_ext" if extended or rho > 0 else "tuning",
        "task": unit.task,
        "seed": unit.seed,
        "lr": lr,
        "weight_decay": weight_decay,
        "rho": rho,
        "n_train": len(fold.train_rows),
        "n_validation": len(fold.eval_rows),
    }
    return arrays, meta


# ---------------------------------------------------------------------------------------------
# Fold and learning-curve units
# ---------------------------------------------------------------------------------------------


def _checked_seed(unit: Unit, allowed: Sequence[int]) -> None:
    if unit.seed not in allowed:
        raise ValueError(f"seed not allowed for {unit.unit_id}")


def _compute(
    ctx: Context,
    unit: Unit,
    train_rows: _Rows,
    eval_rows: _Rows,
    *,
    store_state: bool,
    extra: dict[str, Any],
) -> tuple[Arrays, dict[str, Any]]:
    """Train the unit's task on `train_rows` with its frozen recipe and predict `eval_rows`."""
    config, panel = ctx.config, ctx.panel
    recipe = recipe_for(config, unit.task)
    arrays: Arrays = {"rows": np.asarray(eval_rows, dtype=np.int64)}
    if unit.task == FORECAST_TASK:
        ff = _fit_forecaster(ctx, train_rows, eval_rows, recipe, unit.seed, [recipe.epochs])
        state = ff.states[recipe.epochs]
        floor = config.forecaster.variance_floor
        h_net = predict_forecast(state, ff.z_eval, ff.har_eval).numpy()
        arrays["h_har"] = ff.har_eval.numpy().copy()
        arrays["h_net"] = np.where(panel.active[eval_rows], h_net, floor)
        arrays["train_value"] = np.asarray(
            [_qlike(ctx, state, ff.z_train, ff.har_train, ff.rv_train, ff.mask_train)]
        )
    elif unit.task == STATIC_TASK:
        mask_train, mask_eval = active_mask(panel, train_rows), active_mask(panel, eval_rows)
        ret_train = _f64(panel.ret[train_rows])
        states = train_static(
            mask_train,
            ret_train,
            recipe,
            _kappa(config),
            config.loss.lambda_,
            config.training.smooth_abs_eps,
            ctx.simulator,
            [recipe.epochs],
            grad_clip=config.training.grad_clip_norm,
        )
        model = StaticLogits(len(panel.industries))
        model.load_state_dict(states[recipe.epochs])
        model.eval()
        with torch.no_grad():
            arrays["weights"] = model.weights(mask_eval).numpy().copy()
            train_weights = model.weights(mask_train)
        arrays["train_value"] = np.asarray([_allocator_value(ctx, train_weights, ret_train)])
    else:
        af = _fit_allocator(
            ctx, unit.task, train_rows, eval_rows, recipe, unit.seed, [recipe.epochs]
        )
        state = af.states[recipe.epochs]
        weights = predict_weights(af.spec, state, af.evaluation.x, af.evaluation.mask)
        arrays["weights"] = weights.numpy().copy()
        if unit.task == "M4":
            classifier = Allocator(af.spec)
            classifier.load_state_dict(state)
            classifier.eval()
            with torch.no_grad():
                prob = classifier.scores(af.evaluation.x).sigmoid()
                arrays["prob"] = torch.where(af.evaluation.mask, prob, 0.5).numpy().copy()
        train_weights = predict_weights(af.spec, state, af.train.x, af.train.mask)
        arrays["train_value"] = np.asarray([_allocator_value(ctx, train_weights, af.train.ret)])
        if store_state:
            for key, value in state.items():
                arrays[f"state__{key}"] = value.detach().numpy().copy()
    active = panel.active[eval_rows]
    meta = {
        "task": unit.task,
        "fold": unit.fold,
        "size": unit.size,
        "seed": unit.seed,
        "lr": recipe.lr,
        "weight_decay": recipe.weight_decay,
        "epochs": recipe.epochs,
        "n_train": len(train_rows),
        "n_eval": len(eval_rows),
        "train_first_row": int(train_rows[0]),
        "train_last_row": int(train_rows[-1]),
        "train_last_exit_day": int(panel.exit_day[train_rows].max()),
        "eval_active_min": int(active.sum(axis=1).min()),
        "eval_active_max": int(active.sum(axis=1).max()),
        "eval_missing": int(panel.missing_count[eval_rows].sum()),
        **extra,
    }
    return arrays, meta


def _fold_of(ctx: Context, phase: str, year: int) -> Fold:
    if phase not in PHASES:
        raise ValueError(f"unknown phase: {phase}")
    for fold in ctx.folds[phase]:
        if fold.year == year:
            return fold
    raise ValueError(f"no {phase} fold for {year}")


def _check_eval(ctx: Context, fold: Fold) -> None:
    active = ctx.panel.active[fold.eval_rows]
    if (active.sum(axis=1) != ctx.config.data.industry_count).any() or (
        ctx.panel.missing_count[fold.eval_rows][active] != 0
    ).any():
        raise ValueError("evaluation rows violate S5-4")


def fold_unit(unit: Unit, phase: str, ctx: Context | None = None) -> tuple[Arrays, dict[str, Any]]:
    """Fit the frozen recipe on the fold's embargoed training rows; predict the fold's year.

    `phase` is `pretest` or `test`. Arrays: `rows`, `weights` (allocators, B2) or `h_har` and
    `h_net` (F1), and `train_value`. The A1 units of the test phase also store the network state
    as `state__<key>` for the ETF continuity check. B2 is deterministic and uses seed 0 only.
    """
    ctx = ctx or context(phase=phase)
    config = ctx.config
    if unit.size != "all" or unit.task not in (*ALLOCATOR_TASKS, FORECAST_TASK, STATIC_TASK):
        raise ValueError(f"not a fold unit: {unit.unit_id}")
    _checked_seed(unit, (0,) if unit.task == STATIC_TASK else config.training.ensemble_seeds)
    fold = _fold_of(ctx, phase, unit.fold)
    _check_eval(ctx, fold)
    return _compute(
        ctx,
        unit,
        fold.train_rows,
        fold.eval_rows,
        store_state=phase == "test" and unit.task == "A1",
        extra={"kind": "fold", "phase": phase},
    )


def learning_curve_unit(unit: Unit, ctx: Context | None = None) -> tuple[Arrays, dict[str, Any]]:
    """Train on the last `years * weeks_per_year` allowed weeks before the embargoed cut."""
    ctx = ctx or context(phase="test")
    config = ctx.config
    curve = config.learning_curve
    if unit.task not in ("A1", FORECAST_TASK) or not unit.size.isdigit():
        raise ValueError(f"not a learning-curve unit: {unit.unit_id}")
    years = int(unit.size)
    if years not in curve.sizes_years:
        raise ValueError(f"size not in learning_curve.sizes_years: {unit.size}")
    _checked_seed(unit, curve.seeds)
    fold = _fold_of(ctx, "test", unit.fold)
    _check_eval(ctx, fold)
    rows = allowed_rows(
        ctx.panel,
        int(fold.eval_rows[0]),
        config.split.embargo_trading_days,
    )
    rows = rows[ctx.panel.year[rows] >= config.split.first_train_year]
    rows = rows[-years * curve.weeks_per_year :]
    return _compute(
        ctx, unit, rows, fold.eval_rows, store_state=False, extra={"kind": "learning_curve"}
    )


def dispatch(unit: Unit, kind: str, root: str = ".") -> tuple[Arrays, dict[str, Any]]:
    """Picklable entry point used by the run specifications (one panel per worker process)."""
    if kind == "tuning_l":
        from aatc.study5 import family_l
        from aatc.study5.family_l_config import (
            FAMILY_L_CONFIG_PATH,
            FAMILY_L_LOCK_PATH,
            FAMILY_L_PROTOCOL_PATH,
            load_family_l_config,
            require_family_l_frozen,
            verify_family_l_freeze,
        )

        base = Path(root)
        verify_family_l_freeze(
            base / FAMILY_L_CONFIG_PATH,
            base / FAMILY_L_PROTOCOL_PATH,
            base / FAMILY_L_LOCK_PATH,
        )
        l_cfg = load_family_l_config(base / FAMILY_L_CONFIG_PATH)
        require_family_l_frozen(l_cfg)
        return family_l.tuning_l_unit(unit, context(root, "tuning"), l_cfg)
    phase = "test" if kind == "learning_curve" else "tuning" if kind == "tuning_ext" else kind
    ctx = context(root, phase)
    if kind == "tuning":
        return tuning_unit(unit, ctx)
    if kind == "tuning_ext":
        return tuning_unit(unit, ctx, extended=unit.task in ctx.config.training.extension_tasks)
    if kind == "learning_curve":
        return learning_curve_unit(unit, ctx)
    if kind in PHASES:
        from aatc.study5.family_l_config import FAMILY_L_TASKS

        if unit.task in FAMILY_L_TASKS:
            from aatc.study5 import family_l
            from aatc.study5.family_l_config import (
                FAMILY_L_CONFIG_PATH,
                FAMILY_L_LOCK_PATH,
                FAMILY_L_PROTOCOL_PATH,
                load_family_l_config,
                require_family_l_frozen,
                verify_family_l_freeze,
            )

            base = Path(root)
            l_lock = verify_family_l_freeze(
                base / FAMILY_L_CONFIG_PATH,
                base / FAMILY_L_PROTOCOL_PATH,
                base / FAMILY_L_LOCK_PATH,
            )
            if l_lock.get("freeze") != "LB":
                raise RuntimeError("Family L fold unit requires Freeze LB")
            l_cfg = load_family_l_config(base / FAMILY_L_CONFIG_PATH)
            require_family_l_frozen(l_cfg)
            return family_l.fold_l_unit(unit, kind, ctx, l_cfg)
        return fold_unit(unit, kind, ctx)
    raise ValueError(f"unknown unit kind: {kind}")
