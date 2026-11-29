"""Tuning grid, unit plan and selection summary (PROTOCOL section 8).

Selection is a function of validation values on data up to 1989 only. The caller pastes the
rendered block into `configs/study5.yaml` at Freeze B.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from aatc.study5.config import StudyConfig
from aatc.study5.tasks import RHO_TASK, TUNED_TASKS, parse_tuning_recipe, tuning_size
from aatc.study5.trainer import select_recipe, select_recipe_rho
from aatc.study5.units import Unit, UnitStore

__all__ = ["ext_units", "grid", "render_yaml", "rho_units", "summarise", "tuning_units"]


def grid(config: StudyConfig) -> list[tuple[float, float]]:
    """All `(lr, weight_decay)` pairs, learning rate varying slowest."""
    training = config.training
    return [(lr, wd) for lr in training.lr_grid for wd in training.weight_decay_grid]


def tuning_units(config: StudyConfig, tasks: Sequence[str] = TUNED_TASKS) -> list[Unit]:
    """One unit per task, grid pair and tuning seed, keyed by the first validation year."""
    if any(task not in TUNED_TASKS for task in tasks):
        raise ValueError("only tuned tasks may have tuning units")
    year = config.split.tuning.validation_first_year
    return [
        Unit(task, year, tuning_size(lr, wd), seed)
        for task in tasks
        for lr, wd in grid(config)
        for seed in config.training.tuning_seeds
    ]


def ext_units(config: StudyConfig) -> list[Unit]:
    """Plan extended trajectories followed by A1 shrinkage trajectories."""
    return tuning_units(config, config.training.extension_tasks) + rho_units(config)


def rho_units(config: StudyConfig) -> list[Unit]:
    """Plan positive-rho A1 trajectories on the original epoch grid."""
    return [
        Unit(RHO_TASK, config.split.tuning.validation_first_year, tuning_size(lr, wd, rho), seed)
        for rho in config.training.rho_grid
        if rho > 0
        for lr, wd in grid(config)
        for seed in config.training.tuning_seeds
    ]


def summarise(
    run_dir: str | Path, config: StudyConfig, *, ext_dir: Path | None = None
) -> dict[str, Any]:
    """Average validation values over seeds and select one recipe per task.

    Smaller is better for allocators (minus CEQ) and for F1 (QLIKE). Returns
    The result contains tuned recipes, boundary flags and the best validation row per A1 rho.
    A boundary flag identifies a best checkpoint at the largest epoch for that task.
    """
    store = UnitStore(Path(run_dir))
    ext_store = UnitStore(ext_dir if ext_dir is not None else Path(run_dir).parent / "tuning_ext")
    grid_epochs = np.asarray(sorted(config.training.epochs_grid), dtype=np.int64)
    tuned: dict[str, dict[str, float | int]] = {}
    boundary: dict[str, bool] = {}
    rho_table: dict[float, dict[str, float | int]] = {}
    for task in TUNED_TASKS:
        extended = task in config.training.extension_tasks
        epochs = np.asarray(
            sorted((*config.training.epochs_grid, config.training.epochs_extension))
            if extended
            else grid_epochs,
            dtype=np.int64,
        )
        sums: dict[tuple[float, float, int], list[float]] = defaultdict(list)
        for unit in tuning_units(config, (task,)):
            if not store.done(unit):
                raise ValueError(f"missing tuning unit: {unit.unit_id}")
            original, original_meta = store.read(unit)
            if not np.array_equal(original["epochs"], grid_epochs):
                raise ValueError(f"unexpected checkpoints in {unit.unit_id}")
            if extended:
                if not ext_store.done(unit):
                    raise ValueError(f"missing extended tuning unit: {unit.unit_id}")
                arrays, meta = ext_store.read(unit)
                if not np.array_equal(arrays["epochs"], epochs):
                    raise ValueError(f"unexpected checkpoints in {unit.unit_id}")
                for key in ("validation", "train_value"):
                    if (
                        arrays[key].shape != epochs.shape
                        or original[key].shape != grid_epochs.shape
                        or not np.allclose(arrays[key][:-1], original[key], rtol=1e-9, atol=0)
                    ):
                        raise ValueError(f"checkpoint mismatch in {unit.unit_id}: {key}")
            else:
                arrays, meta = original, original_meta
            if not np.array_equal(arrays["epochs"], epochs):
                raise ValueError(f"unexpected checkpoints in {unit.unit_id}")
            for epoch, value in zip(epochs.tolist(), arrays["validation"].tolist(), strict=True):
                sums[(meta["lr"], meta["weight_decay"], epoch)].append(value)
        table = {key: sum(values) / len(values) for key, values in sums.items()}
        if task == RHO_TASK:
            rho_sums: dict[tuple[float, float, float, int], list[float]] = defaultdict(list)
            for (lr, wd, epoch), value in table.items():
                rho_sums[(0.0, lr, wd, epoch)].append(value)
            for unit in rho_units(config):
                if not ext_store.done(unit):
                    raise ValueError(f"missing extended tuning unit: {unit.unit_id}")
                arrays, _ = ext_store.read(unit)
                if not np.array_equal(arrays["epochs"], grid_epochs):
                    raise ValueError(f"unexpected checkpoints in {unit.unit_id}")
                lr, wd, rho = parse_tuning_recipe(unit.size)
                for epoch, value in zip(
                    grid_epochs.tolist(), arrays["validation"].tolist(), strict=True
                ):
                    rho_sums[(rho, lr, wd, epoch)].append(value)
            full_table = {key: sum(values) / len(values) for key, values in rho_sums.items()}
            recipe, at_boundary = select_recipe_rho(full_table)
            for rho in config.training.rho_grid:
                subset = {key: value for key, value in full_table.items() if key[0] == rho}
                best, _ = select_recipe_rho(subset)
                rho_table[rho] = {
                    "lr": best.lr,
                    "weight_decay": best.weight_decay,
                    "epochs": best.epochs,
                    "value": subset[(rho, best.lr, best.weight_decay, best.epochs)],
                }
        else:
            recipe, at_boundary = select_recipe(table)
        tuned[task] = {
            "lr": recipe.lr,
            "weight_decay": recipe.weight_decay,
            "epochs": recipe.epochs,
        }
        if task == RHO_TASK:
            tuned[task]["rho"] = recipe.rho
        boundary[task] = at_boundary
    return {"tuned": tuned, "boundary": boundary, "rho_table": rho_table}


def _number(value: float) -> str:
    """YAML 1.1 compatible float text (PyYAML needs a dot before the exponent)."""
    text = repr(float(value))
    if "e" in text and "." not in text:
        mantissa, exponent = text.split("e")
        text = f"{mantissa}.0e{exponent}"
    return text


def render_yaml(block: dict[str, dict[str, float | int]]) -> str:
    """Print the `tuned` block in the layout of `configs/study5.yaml` (inside `training:`)."""
    lines = ["  tuned:"]
    for task, slot in block.items():
        rho = f", rho: {_number(slot['rho'])}" if task == RHO_TASK and "rho" in slot else ""
        lines.append(
            f"    {task}: {{ lr: {_number(slot['lr'])}, "
            f"weight_decay: {_number(slot['weight_decay'])}, epochs: {int(slot['epochs'])}{rho} }}"
        )
    return "\n".join(lines) + "\n"
