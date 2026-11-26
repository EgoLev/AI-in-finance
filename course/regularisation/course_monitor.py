"""Epoch loss diagnostics and validation checkpoint restoration for the course follow-up."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

import torch

from aatc.config import Protocol
from aatc.models.residual import ModelName, ResidualPolicy
from aatc.training.loss import allocation_loss
from aatc.training.trainer import Checkpoint, make_optimizer, seed_everything

Batch = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class EpochMonitor:
    history: tuple[Checkpoint, ...]
    best_epoch: int


def fit_monitored(
    name: ModelName,
    anchor: torch.Tensor,
    train: Batch,
    validation: Batch,
    config: Protocol,
    *,
    lambda_: float,
    epochs: int,
    seed: int,
    lr: float,
    weight_decay: float,
    patience: int | None = None,
) -> tuple[ResidualPolicy, EpochMonitor]:
    """Score complete past-only batches, then restore the best validation checkpoint."""
    if epochs <= 0 or (patience is not None and patience <= 0):
        raise ValueError("epochs and patience must be positive")
    seed_everything(seed)
    model = ResidualPolicy(name, anchor, config)
    optimizer = make_optimizer(model, config, lr=lr, weight_decay=weight_decay)

    def score(batch: Batch) -> float:
        x, sleeves, returns = batch
        with torch.no_grad():
            value = allocation_loss(model(x), sleeves, returns, config, lambda_, training=False)
        if not torch.isfinite(value):
            raise ValueError("non-finite diagnostic loss")
        return float(value)

    x, sleeves, returns = train
    model.eval()
    best = Checkpoint(0, score(train), score(validation))
    history = [best]
    weights = deepcopy(model.state_dict())
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        loss = allocation_loss(model(x), sleeves, returns, config, lambda_)
        if not torch.isfinite(loss):
            raise ValueError("non-finite optimization loss")
        loss.backward()  # type: ignore[no-untyped-call]
        torch.nn.utils.clip_grad_norm_(model.g.parameters(), config.training.grad_clip_norm)
        optimizer.step()
        model.eval()
        point = Checkpoint(epoch, score(train), score(validation))
        history.append(point)
        if point.val_loss < best.val_loss:
            best = point
            weights = deepcopy(model.state_dict())
        if patience is not None and epoch - best.epochs >= patience:
            break
    model.load_state_dict(weights)
    return model, EpochMonitor(tuple(history), best.epochs)


def patience_choice(history: tuple[Checkpoint, ...], patience: int) -> tuple[Checkpoint, int]:
    """Find the checkpoint an online patience rule would have restored on this validation path."""
    best = history[0]
    for point in history:
        if point.val_loss < best.val_loss:
            best = point
        if point.epochs - best.epochs >= patience:
            return best, point.epochs
    return best, history[-1].epochs
