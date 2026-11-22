"""D-066 cold A1a development trajectories; no observations after 2012 are transformed."""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

from aatc.config import load_protocol
from aatc.study2.inputs import draft, load_primary, prepare
from aatc.study2.policy import Batch, fit_policy


def calibration_units(spec: dict[str, Any]) -> list[dict[str, Any]]:
    """One full trajectory per model/lr/decay/seed; all checkpoints share that cold trajectory."""
    c = spec["calibration"]
    return [
        dict(
            id=f"{name}-lr{lr:g}-wd{decay:g}-seed{seed}",
            kind="A1a-calibration",
            variant="A1a",
            model=name,
            lr=lr,
            decay=decay,
            seed=seed,
            epochs=max(c["epochs_grid"]),
        )
        for name, lr, decay, seed in itertools.product(
            spec["runtime"]["models"], c["lr_grid"], c["weight_decay_grid"], c["seeds"]
        )
    ]


def fit_trajectory(root: Path, unit: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Train exits <=2010; validate decisions >2010 with exits <=2012; never load later data."""
    spec = draft(root)
    c = spec["calibration"]
    end, cutoff = pd.Timestamp(c["dev_train_end"]), pd.Timestamp(c["dev_end"])
    if cutoff > pd.Timestamp("2012-12-31") or end >= cutoff:
        raise ValueError("dev-only calibration cutoff violated")
    prepared = prepare(
        load_primary(root, cutoff), load_protocol(), spec, "A1a", until=cutoff, fit_end=end
    )
    schedule = prepared.schedule
    training = (schedule["exit"] <= end).to_numpy()
    validation = (schedule["decision"] > end).to_numpy()
    batch = prepared.batch
    train = cast(Batch, tuple(t[training] for t in batch))
    val = cast(Batch, tuple(t[validation] for t in batch))
    model, points = fit_policy(
        unit["model"],
        train,
        load_protocol(),
        epochs=unit["epochs"],
        seed=unit["seed"],
        lambda_=c["fixed_lambda"],
        lr=unit["lr"],
        decay=unit["decay"],
        checkpoints=tuple(c["epochs_grid"]),
        validation=val,
    )
    arrays = {name: value.numpy() for name, value in model.state_dict().items()}
    arrays["normalizer_mean"] = prepared.normalizer.mean.to_numpy()
    arrays["normalizer_std"] = prepared.normalizer.std.to_numpy()
    return arrays, dict(
        checkpoints=points,
        train_rows=int(training.sum()),
        validation_rows=int(validation.sum()),
        train_last_exit=schedule.loc[training, "exit"].max().isoformat(),
        validation_last_exit=schedule.loc[validation, "exit"].max().isoformat(),
        lambda_=c["fixed_lambda"],
    )


def select_grid(rows: list[dict[str, Any]], spec: dict[str, Any]) -> dict[str, Any]:
    """Select all-seed mean validation loss; tie: fewer epochs, larger decay, smaller lr."""
    c = spec["calibration"]
    candidates, selected = [], {}
    for model in spec["runtime"]["models"]:
        group = []
        for lr, decay, epoch in itertools.product(
            c["lr_grid"], c["weight_decay_grid"], c["epochs_grid"]
        ):
            matches = [
                r
                for r in rows
                if r["unit"]["model"] == model
                and r["unit"]["lr"] == lr
                and r["unit"]["decay"] == decay
            ]
            if sorted(r["unit"]["seed"] for r in matches) != sorted(c["seeds"]):
                raise ValueError("every registered calibration seed is required exactly once")
            values = [
                next(p["val_loss"] for p in r["metrics"]["checkpoints"] if p["epochs"] == epoch)
                for r in matches
            ]
            if not np.isfinite(values).all():
                raise ValueError("nonfinite calibration loss")
            point = dict(
                model=model,
                lr=lr,
                decay=decay,
                epochs=epoch,
                seed_val_losses=values,
                mean_val_loss=float(np.mean(values)),
            )
            candidates.append(point)
            group.append(point)
        selected[model] = min(
            group, key=lambda p: (p["mean_val_loss"], p["epochs"], -p["decay"], p["lr"])
        )
    return dict(passed=True, selected=selected, candidates=candidates, lambda_=c["fixed_lambda"])
