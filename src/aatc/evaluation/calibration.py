"""Registered dev-only optimizer/checkpoint calibration and immutable trajectory records."""

from __future__ import annotations

import hashlib
import itertools
import json
import logging
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed, parallel_config

from aatc.config import CPU_THREADS, ModelName, Protocol
from aatc.data.development import development_market
from aatc.data.view import MarketData
from aatc.execution import choose_workers, estimated_worker_peak
from aatc.features.daily import daily_features
from aatc.features.normalizer import Normalizer
from aatc.features.sequences import build_inputs
from aatc.models.residual import study_models
from aatc.models.static import fit_static
from aatc.schedule import build_schedule, holding_period_returns
from aatc.strategies.sleeves import sleeve_tensor
from aatc.training.trainer import train_checkpoints

LOGGER = logging.getLogger(__name__)
Batch = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class CalibrationInputs:
    train: Batch
    validation: Batch
    b_star: torch.Tensor
    metadata: dict[str, Any]


def prepare_calibration(market: MarketData, config: Protocol, lambda_: float) -> CalibrationInputs:
    """Truncate to dev end first; fit normalization and static anchor only on purged dev-train."""
    dev = development_market(market, config)
    schedule = build_schedule(dev.calendar, config.schedule.primary_weekday)
    schedule = schedule.loc[schedule["evaluable"]].copy()
    daily = daily_features(dev, config)
    train_end = pd.Timestamp(config.calibration.dev_train_end)
    normalizer = Normalizer.fit(daily, train_end, config.features.zscore_clip)
    inputs = build_inputs(
        normalizer.transform(daily),
        pd.DatetimeIndex(schedule["decision"]),
        config.features.lookback_days,
    )
    selected = schedule.loc[schedule["decision"].isin(inputs.decisions)].copy()
    x = torch.tensor(inputs.sequences)
    Q = torch.tensor(sleeve_tensor(dev, inputs.decisions, config))
    R = torch.tensor(holding_period_returns(dev, selected))
    train_mask = torch.tensor((selected["exit"] <= train_end).to_numpy())
    val_mask = torch.tensor((selected["decision"] > train_end).to_numpy())
    if int(train_mask.sum()) < 2 or int(val_mask.sum()) < 2:
        raise ValueError("calibration needs at least two complete decisions in each dev split")
    train = (x[train_mask], Q[train_mask], R[train_mask])
    validation = (x[val_mask], Q[val_mask], R[val_mask])
    b_star = fit_static(train[1], train[2], config, lambda_)
    metadata = {
        "dev_end": config.calibration.dev_end.isoformat(),
        "normalizer_train_end": train_end.date().isoformat(),
        "train_decisions": selected.loc[train_mask.numpy(), "decision"]
        .dt.strftime("%Y-%m-%d")
        .tolist(),
        "train_last_exit": selected.loc[train_mask.numpy(), "exit"].max().date().isoformat(),
        "validation_decisions": selected.loc[val_mask.numpy(), "decision"]
        .dt.strftime("%Y-%m-%d")
        .tolist(),
        "validation_last_exit": selected.loc[val_mask.numpy(), "exit"].max().date().isoformat(),
        "normalizer_mean": normalizer.mean.tolist(),
        "normalizer_std": normalizer.std.tolist(),
        "static_logits": b_star.tolist(),
    }
    return CalibrationInputs(train, validation, b_star, metadata)


def aggregate_grid(
    records: list[dict[str, Any]], config: Protocol
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select mean fixed-window validation loss over all registered seeds, never Sharpe."""
    rows: list[dict[str, Any]] = []
    selected: dict[str, Any] = {}
    for name in study_models(config):
        candidates: list[dict[str, Any]] = []
        for lr, decay, epoch in itertools.product(
            config.training.lr_grid, config.training.weight_decay_grid, config.training.epoch_grid
        ):
            matches = [
                r
                for r in records
                if r["model"] == name and r["lr"] == lr and r["weight_decay"] == decay
            ]
            if sorted(r["seed"] for r in matches) != sorted(config.calibration.calib_seeds):
                raise ValueError("calibration requires every registered seed exactly once")
            points = [next(p for p in r["checkpoints"] if p["epochs"] == epoch) for r in matches]
            losses = [p["val_loss"] for p in points]
            if not np.isfinite(losses).all():
                raise ValueError("non-finite validation loss cannot be selected")
            row = {
                "model": name,
                "lr": lr,
                "weight_decay": decay,
                "epochs": epoch,
                "seed_val_losses": losses,
                "mean_val_loss": float(np.mean(losses)),
                "mean_train_loss": float(np.mean([p["train_loss"] for p in points])),
            }
            rows.append(row)
            candidates.append(row)
        selected[name] = min(
            candidates, key=lambda r: (r["mean_val_loss"], r["epochs"], -r["weight_decay"], r["lr"])
        )
    return rows, selected


def _trajectory(
    name: ModelName,
    lr: float,
    decay: float,
    seed: int,
    data: CalibrationInputs,
    config: Protocol,
    lambda_: float,
    signature: str,
    folder: Path,
) -> dict[str, Any]:
    """Reuse only a matching immutable completed dev trajectory; never overwrite or retry it."""
    output = folder / f"{name}_lr{lr:.0e}_wd{decay:.0e}_seed{seed}.json"
    if output.exists():
        record: dict[str, Any] = json.loads(output.read_text(encoding="utf-8"))
        if record["signature"] != signature:
            raise ValueError(f"trajectory provenance differs: {output}")
        return record
    _, points = train_checkpoints(
        name,
        data.b_star,
        data.train,
        data.validation,
        config,
        lambda_=lambda_,
        seed=seed,
        lr=lr,
        weight_decay=decay,
    )
    record = {
        "model": name,
        "lr": lr,
        "weight_decay": decay,
        "seed": seed,
        "signature": signature,
        "checkpoints": [asdict(point) for point in points],
    }
    # Exclusive creation protects completed records if another process is launched accidentally.
    with output.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(record, indent=2) + "\n")
    return record


def write_training_calibration(
    market: MarketData,
    config: Protocol,
    lambda_: float,
    output: Path = Path("results/calibration/epochs.json"),
) -> dict[str, Any]:
    """Run the complete registered dev grid once; partial completed trajectories may be resumed."""
    if config.frozen:
        raise ValueError("training calibration must precede protocol freeze")
    if output.exists():
        raise FileExistsError(output)
    data = prepare_calibration(market, config, lambda_)
    digest = hashlib.sha256(config.model_dump_json(by_alias=True).encode())
    digest.update(str(lambda_).encode())
    digest.update(torch.__version__.encode())
    digest.update(json.dumps(data.metadata, sort_keys=True).encode())
    for tensor in (*data.train, *data.validation, data.b_star):
        digest.update(tensor.numpy().tobytes())
    sources = {
        str(path).replace("\\", "/"): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(Path("src/aatc").rglob("*.py"))
    }
    digest.update(json.dumps(sources, sort_keys=True).encode())
    signature = digest.hexdigest()
    folder = output.parent / "trajectories"
    folder.mkdir(parents=True, exist_ok=True)
    tasks = list(
        itertools.product(
            study_models(config),
            config.training.lr_grid,
            config.training.weight_decay_grid,
            config.calibration.calib_seeds,
        )
    )
    execution = choose_workers(
        estimated_worker_peak(len(data.train[0])), max_workers=config.calibration.n_jobs
    )
    LOGGER.info(
        "Registered calibration: %d trajectories; %d workers", len(tasks), execution.workers
    )
    with parallel_config(backend="loky", inner_max_num_threads=CPU_THREADS):
        records = Parallel(
            n_jobs=execution.workers,
            max_nbytes=None,
            temp_folder=str(output.parent / ".joblib_tmp"),
            verbose=10,
        )(
            delayed(_trajectory)(name, lr, decay, seed, data, config, lambda_, signature, folder)
            for name, lr, decay, seed in tasks
        )
    rows, choices = aggregate_grid(records, config)
    report = {
        "lambda": lambda_,
        "execution": asdict(execution),
        "signature": signature,
        "split": data.metadata,
        "selected": choices,
        "grid": rows,
        "trajectories": records,
        "excluded": list(config.models.excluded),
        "source_sha256": sources,
        "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "torch_version": torch.__version__,
    }
    with output.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(report, indent=2) + "\n")
    return report
