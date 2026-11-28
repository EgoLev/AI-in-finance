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
from aatc.study5.tasks import TUNED_TASKS, tuning_size
from aatc.study5.trainer import select_recipe
from aatc.study5.units import Unit, UnitStore

__all__ = ["grid", "render_yaml", "summarise", "tuning_units"]


def grid(config: StudyConfig) -> list[tuple[float, float]]:
    """All `(lr, weight_decay)` pairs, learning rate varying slowest."""
    training = config.training
    return [(lr, wd) for lr in training.lr_grid for wd in training.weight_decay_grid]


def tuning_units(config: StudyConfig, tasks: Sequence[str] = TUNED_TASKS) -> list[Unit]:
    """One unit per task, grid pair and tuning seed, keyed by the first validation year."""
    year = config.split.tuning.validation_first_year
    return [
        Unit(task, year, tuning_size(lr, wd), seed)
        for task in tasks
        for lr, wd in grid(config)
        for seed in config.training.tuning_seeds
    ]


def summarise(run_dir: str | Path, config: StudyConfig) -> dict[str, Any]:
    """Average validation values over seeds and select one recipe per task.

    Smaller is better for allocators (minus CEQ) and for F1 (QLIKE). Returns
    `{"tuned": {task: {lr, weight_decay, epochs}}, "boundary": {task: bool}}`, where
    `boundary` flags a best checkpoint at the largest epoch of `training.epochs_grid`.
    """
    store = UnitStore(Path(run_dir))
    epochs = np.asarray(sorted(config.training.epochs_grid), dtype=np.int64)
    tuned: dict[str, dict[str, float | int]] = {}
    boundary: dict[str, bool] = {}
    for task in TUNED_TASKS:
        sums: dict[tuple[float, float, int], list[float]] = defaultdict(list)
        for unit in tuning_units(config, (task,)):
            if not store.done(unit):
                raise ValueError(f"missing tuning unit: {unit.unit_id}")
            arrays, meta = store.read(unit)
            if not np.array_equal(arrays["epochs"], epochs):
                raise ValueError(f"unexpected checkpoints in {unit.unit_id}")
            for epoch, value in zip(epochs.tolist(), arrays["validation"].tolist(), strict=True):
                sums[(meta["lr"], meta["weight_decay"], epoch)].append(value)
        table = {key: sum(values) / len(values) for key, values in sums.items()}
        recipe, at_boundary = select_recipe(table)
        tuned[task] = {
            "lr": recipe.lr,
            "weight_decay": recipe.weight_decay,
            "epochs": recipe.epochs,
        }
        boundary[task] = at_boundary
    return {"tuned": tuned, "boundary": boundary}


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
        lines.append(
            f"    {task}: {{ lr: {_number(slot['lr'])}, "
            f"weight_decay: {_number(slot['weight_decay'])}, epochs: {int(slot['epochs'])} }}"
        )
    return "\n".join(lines) + "\n"
