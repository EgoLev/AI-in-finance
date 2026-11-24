"""Fresh dimension-aware CPU/float64 controllers; architectures and optimization are inherited."""

from __future__ import annotations

from typing import cast

import torch
from torch import nn

from aatc.config import Protocol
from aatc.models.allocation import residual_allocation
from aatc.models.residual import SequenceResidual
from aatc.study2.accounting import engine
from aatc.training.trainer import seed_everything

Batch = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


class Policy(nn.Module):
    def __init__(self, name: str, features: int, sleeves: int, config: Protocol):
        super().__init__()
        self.name = name
        self.epsilon = config.models.residual.epsilon
        self.register_buffer("anchor", torch.full((sleeves,), 1 / sleeves, dtype=torch.float64))
        self.g: nn.Module
        if name == "linear":
            self.g = nn.Linear(features, sleeves)
        elif name == "linear_flat":
            self.g = nn.Linear(features * config.features.lookback_days, sleeves)
        elif name == "mlp":
            self.g = nn.Sequential(
                nn.Linear(features, config.models.mlp.hidden),
                nn.ReLU(),
                nn.Dropout(config.models.mlp.dropout),
                nn.Linear(config.models.mlp.hidden, sleeves),
            )
        elif name == "transformer":
            sequence = SequenceResidual(features, config)
            if sleeves != cast(nn.Linear, sequence.head[-1]).out_features:
                sequence.head[-1] = nn.Linear(config.models.transformer.d_model, sleeves)
            self.g = sequence
        else:
            raise ValueError("only registered Study2 policy models supported")
        head = [m for m in self.g.modules() if isinstance(m, nn.Linear)][-1]
        nn.init.zeros_(head.weight)
        nn.init.zeros_(head.bias)
        self.double().cpu()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Allocate at decision close using only the caller's causal sequence, never market I/O."""
        if x.dtype != torch.float64 or x.device.type != "cpu":
            raise ValueError("controllers require CPU float64")
        if self.name in ("linear", "mlp"):
            x = x[:, -1] if x.ndim == 3 else x
        elif self.name == "linear_flat":
            x = x.flatten(1)
        logits = cast(torch.Tensor, self.g(x))
        return residual_allocation(cast(torch.Tensor, self.anchor), logits, self.epsilon)


def fit_policy(
    name: str,
    batch: Batch,
    config: Protocol,
    *,
    epochs: int,
    seed: int,
    lambda_: float,
    lr: float,
    decay: float,
    checkpoints: tuple[int, ...] = (),
    validation: Batch | None = None,
) -> tuple[Policy, list[dict[str, float]]]:
    """Cold full-batch fit on purged training observations; validation never updates state."""
    x, q, r = batch
    if epochs < 1 or len(x) != len(q) or len(x) != len(r):
        raise ValueError("aligned nonempty training arrays and positive epochs required")
    seed_everything(seed)
    model = Policy(name, x.shape[-1], q.shape[1], config)
    optimizer = torch.optim.AdamW(model.g.parameters(), lr=lr, weight_decay=decay)
    loss, _ = engine(r.shape[1], q.shape[1])
    records = []
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        objective = loss(model(x), q, r, config, lambda_)
        if not torch.isfinite(objective):
            raise ValueError("nonfinite controller training loss")
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.g.parameters(), config.training.grad_clip_norm)
        optimizer.step()
        if epoch in checkpoints:
            model.eval()
            with torch.no_grad():
                value = float(loss(model(x), q, r, config, lambda_, training=False))
                val = (
                    value
                    if validation is None
                    else float(
                        loss(
                            model(validation[0]),
                            validation[1],
                            validation[2],
                            config,
                            lambda_,
                            training=False,
                        )
                    )
                )
            records.append(dict(epochs=epoch, train_loss=value, val_loss=val))
    return model.eval(), records


def fresh_static(
    q: torch.Tensor, r: torch.Tensor, config: Protocol, lambda_: float
) -> torch.Tensor:
    """Fit only on the supplied training fold, never using a saved Study1 anchor."""
    logits = torch.zeros(q.shape[1], dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.Adam([logits], lr=config.training.static_optimal.lr)
    loss, _ = engine(r.shape[1], q.shape[1])
    for _ in range(config.training.static_optimal.steps):
        optimizer.zero_grad()
        objective = loss(logits.softmax(-1).expand(len(q), -1), q, r, config, lambda_)
        objective.backward()
        optimizer.step()
    return logits.detach()
