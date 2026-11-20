"""Deterministic CPU full-batch optimization, with no validation-based stopping."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import cast

import numpy as np
import torch

from aatc.config import CPU_THREADS, OptimizerConfig, Protocol
from aatc.models.residual import ModelName, ResidualPolicy
from aatc.training.loss import allocation_loss


def seed_everything(seed: int) -> None:
    """Set all stochastic sources before a model is created; no time-dependent randomness."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(CPU_THREADS)


def make_optimizer(
    model: ResidualPolicy,
    config: Protocol,
    *,
    lr: float | None = None,
    weight_decay: float | None = None,
) -> torch.optim.AdamW:
    """Decay only g parameters; the frozen same-fold b_star buffer is never optimized."""
    selected = cast(OptimizerConfig | None, getattr(config.training.optimizers, model.name))
    rate = selected.lr if selected is not None else config.training.lr
    decay = selected.weight_decay if selected is not None else config.training.weight_decay
    return torch.optim.AdamW(
        [
            {
                "params": list(model.g.parameters()),
                "weight_decay": decay if weight_decay is None else weight_decay,
            }
        ],
        lr=rate if lr is None else lr,
    )


def train_model(
    name: ModelName,
    b_star: torch.Tensor,
    x: torch.Tensor,
    Q: torch.Tensor,
    R: torch.Tensor,
    config: Protocol,
    *,
    lambda_: float,
    epochs: int,
    seed: int,
    lr: float | None = None,
    weight_decay: float | None = None,
) -> ResidualPolicy:
    """Train on one supplied chronological fold batch for a fixed duration, without validation."""
    if len(x) != len(Q) or len(x) != len(R) or epochs <= 0:
        raise ValueError("training arrays must align and epochs must be positive")
    seed_everything(seed)
    model = ResidualPolicy(name, b_star, config)
    optimizer = make_optimizer(model, config, lr=lr, weight_decay=weight_decay)
    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = allocation_loss(model(x), Q, R, config, lambda_)
        if not torch.isfinite(loss):
            raise ValueError("non-finite training objective")
        loss.backward()  # type: ignore[no-untyped-call]
        torch.nn.utils.clip_grad_norm_(model.g.parameters(), config.training.grad_clip_norm)
        optimizer.step()
    model.eval()
    return model


def predict(model: ResidualPolicy, x: torch.Tensor) -> torch.Tensor:
    """Evaluate supplied decision inputs with dropout disabled, without fitting any statistics."""
    model.eval()
    with torch.no_grad():
        return cast(torch.Tensor, model(x)).detach().clone()


@dataclass(frozen=True)
class Checkpoint:
    epochs: int
    train_loss: float
    val_loss: float


def train_checkpoints(
    name: ModelName,
    b_star: torch.Tensor,
    train: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    validation: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    config: Protocol,
    *,
    lambda_: float,
    seed: int,
    lr: float,
    weight_decay: float,
) -> tuple[ResidualPolicy, tuple[Checkpoint, ...]]:
    """Evaluate fixed dev checkpoints along one training trajectory, never fitting on validation.

    Eval/no_grad consumes no RNG and preserves optimizer state. The caller supplies already purged
    chronological train/validation arrays, with normalizer/static anchor fitted on train only.
    """
    x, Q, R = train
    vx, vQ, vR = validation
    if len(x) != len(Q) or len(x) != len(R) or len(vx) != len(vQ) or len(vx) != len(vR):
        raise ValueError("checkpoint arrays must align")
    seed_everything(seed)
    model = ResidualPolicy(name, b_star, config)
    optimizer = make_optimizer(model, config, lr=lr, weight_decay=weight_decay)
    checkpoints = []
    model.train()
    for epoch in range(1, max(config.training.epoch_grid) + 1):
        optimizer.zero_grad()
        loss = allocation_loss(model(x), Q, R, config, lambda_)
        if not torch.isfinite(loss):
            raise ValueError("non-finite calibration training objective")
        loss.backward()  # type: ignore[no-untyped-call]
        torch.nn.utils.clip_grad_norm_(model.g.parameters(), config.training.grad_clip_norm)
        optimizer.step()
        if epoch in config.training.epoch_grid:
            model.eval()
            with torch.no_grad():
                train_loss = allocation_loss(model(x), Q, R, config, lambda_, training=False)
                val_loss = allocation_loss(model(vx), vQ, vR, config, lambda_, training=False)
            if not torch.isfinite(train_loss) or not torch.isfinite(val_loss):
                raise ValueError("non-finite calibration checkpoint objective")
            checkpoints.append(Checkpoint(epoch, float(train_loss), float(val_loss)))
            model.train()
    model.eval()
    return model, tuple(checkpoints)


def seed_ensemble(allocations: list[torch.Tensor]) -> torch.Tensor:
    """Mean the allocations of all pre-specified seeds for matching decision rows."""
    if not allocations or any(value.shape != allocations[0].shape for value in allocations):
        raise ValueError("ensemble members must be nonempty and have matching shapes")
    return torch.stack(allocations).mean(0)
