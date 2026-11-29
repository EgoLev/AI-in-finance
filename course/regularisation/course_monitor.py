"""Epoch loss diagnostics and validation checkpoint restoration for the course follow-up."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import cast

import torch
from torch.utils.checkpoint import checkpoint

from aatc.config import Protocol
from aatc.models.residual import ModelName, ResidualPolicy
from aatc.training.loss import allocation_loss
from aatc.training.trainer import Checkpoint, make_optimizer, seed_everything

Batch = tuple[torch.Tensor, torch.Tensor, torch.Tensor]
TrainingObjective = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class Execution:
    threads: int = 2
    chunk_size: int = 64
    save_every: int = 10


def forward_chunks(
    model: ResidualPolicy, x: torch.Tensor, chunk_size: int, *, training: bool = False
) -> torch.Tensor:
    """Bound encoder activations while retaining all allocations for one chronological loss."""
    if len(x) <= chunk_size:
        return cast(torch.Tensor, model(x))
    parts = torch.split(x, chunk_size)
    if training:
        return torch.cat([checkpoint(model, part, use_reentrant=False) for part in parts])
    return torch.cat([cast(torch.Tensor, model(part)) for part in parts])


@dataclass(frozen=True)
class EpochMonitor:
    history: tuple[Checkpoint, ...]
    best_epoch: int


def fit_monitored(
    name: ModelName,
    anchor: torch.Tensor,
    train: Batch,
    validation: Batch | None,
    config: Protocol,
    *,
    lambda_: float,
    epochs: int,
    seed: int,
    lr: float,
    weight_decay: float,
    patience: int | None = None,
    execution: Execution | None = None,
    resume_path: Path | None = None,
    training_objective: TrainingObjective | None = None,
    model_factory: Callable[[], ResidualPolicy] | None = None,
    validation_objective: TrainingObjective | None = None,
) -> tuple[ResidualPolicy, EpochMonitor]:
    """Score complete past-only batches, then restore the best validation checkpoint."""
    if epochs <= 0 or (patience is not None and patience <= 0):
        raise ValueError("epochs and patience must be positive")
    if patience is not None and validation is None:
        raise ValueError("early stopping requires a development validation split")
    seed_everything(seed)
    if execution is not None:
        torch.set_num_threads(execution.threads)
    chunk_size = execution.chunk_size if execution is not None else len(train[0])
    save_every = execution.save_every if execution is not None else 10
    model = ResidualPolicy(name, anchor, config) if model_factory is None else model_factory()
    optimizer = make_optimizer(model, config, lr=lr, weight_decay=weight_decay)

    def score(batch: Batch, objective: TrainingObjective | None = None) -> float:
        x, sleeves, returns = batch
        with torch.no_grad():
            predictions = forward_chunks(model, x, chunk_size)
            value = (
                allocation_loss(predictions, sleeves, returns, config, lambda_, training=False)
                if objective is None
                else objective(predictions, sleeves, returns)
            )
        if not torch.isfinite(value):
            raise ValueError("non-finite diagnostic loss")
        return float(value)

    x, sleeves, returns = train
    model.eval()
    first_epoch = 1
    history: list[Checkpoint] = []
    best_epoch = 0
    best_weights = None
    if resume_path is not None and resume_path.exists():
        saved = torch.load(resume_path, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["rng"])
        history = [Checkpoint(**row) for row in saved["history"]]
        best_epoch, best_weights = saved["best_epoch"], saved["best_weights"]
        first_epoch = saved["epoch"] + 1
    elif validation is not None:
        history.append(Checkpoint(0, score(train), score(validation, validation_objective)))
        best_weights = deepcopy(model.state_dict())

    for epoch in range(first_epoch, epochs + 1):
        if patience is not None and epoch - 1 - best_epoch >= patience:
            break
        model.train()
        optimizer.zero_grad()
        predictions = forward_chunks(model, x, chunk_size, training=True)
        loss = (
            allocation_loss(predictions, sleeves, returns, config, lambda_)
            if training_objective is None
            else training_objective(predictions, sleeves, returns)
        )
        if not torch.isfinite(loss):
            raise ValueError("non-finite optimization loss")
        loss.backward()  # type: ignore[no-untyped-call]
        torch.nn.utils.clip_grad_norm_(model.g.parameters(), config.training.grad_clip_norm)
        optimizer.step()
        model.eval()
        if validation is not None:
            point = Checkpoint(epoch, score(train), score(validation, validation_objective))
            history.append(point)
            if point.val_loss < history[best_epoch].val_loss:
                best_epoch = epoch
                best_weights = deepcopy(model.state_dict())
        stopped = patience is not None and epoch - best_epoch >= patience
        if resume_path is not None and (epoch % save_every == 0 or stopped or epoch == epochs):
            temporary = resume_path.with_suffix(".tmp")
            torch.save(
                {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "rng": torch.get_rng_state(),
                    "history": [asdict(point) for point in history],
                    "best_epoch": best_epoch,
                    "best_weights": best_weights,
                },
                temporary,
            )
            temporary.replace(resume_path)
        if stopped:
            break
    if best_weights is not None:
        model.load_state_dict(best_weights)
    return model, EpochMonitor(tuple(history), best_epoch)


def patience_choice(history: tuple[Checkpoint, ...], patience: int) -> tuple[Checkpoint, int]:
    """Find the checkpoint an online patience rule would have restored on this validation path."""
    best = history[0]
    for point in history:
        if point.val_loss < best.val_loss:
            best = point
        if point.epochs - best.epochs >= patience:
            return best, point.epochs
    return best, history[-1].epochs
