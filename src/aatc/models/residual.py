"""Fixed residual policies: every learned deviation starts exactly at the static benchmark."""

from __future__ import annotations

import logging
from typing import cast

import torch
from torch import nn

from aatc import ASSETS, SLEEVES
from aatc.config import ModelName as ModelName
from aatc.config import Protocol
from aatc.models.allocation import residual_allocation

LOGGER = logging.getLogger(__name__)
MODEL_NAMES: tuple[ModelName, ...] = (
    "linear",
    "mlp",
    "transformer",
    "linear_flat",
    "mlp_flat",
    "lstm",
)


def study_models(config: Protocol) -> tuple[ModelName, ...]:
    """Return only models not excluded by the pre-freeze control rule; no metric selection."""
    return tuple(name for name in MODEL_NAMES if name not in config.models.excluded)


def feature_dimension(config: Protocol) -> int:
    """Count fixed daily feature families from protocol windows, without observations."""
    per_asset = 1 + len(config.features.mom_windows) + len(config.features.vol_windows)
    pairs = len(config.sleeves.b_eligible)
    relatives = len(config.sleeves.b_eligible) - 1
    return len(ASSETS) * per_asset + pairs + relatives + 2 * len(SLEEVES)


class SequenceResidual(nn.Module):
    def __init__(self, features: int, config: Protocol):
        super().__init__()
        spec = config.models.transformer
        self.projection = nn.Linear(features, spec.d_model)
        self.position = nn.Embedding(config.features.lookback_days, spec.d_model)
        nn.init.normal_(self.position.weight, mean=0.0, std=spec.pos_init_std)
        layer = nn.TransformerEncoderLayer(
            d_model=spec.d_model,
            nhead=spec.n_heads,
            dim_feedforward=spec.ff,
            dropout=spec.dropout,
            batch_first=True,
            norm_first=spec.norm_first,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=spec.n_layers, enable_nested_tensor=False
        )
        self.head = nn.Sequential(
            nn.Linear(spec.d_model, spec.d_model), nn.ReLU(), nn.Linear(spec.d_model, len(SLEEVES))
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode only the supplied past-through-decision sequence and pool its last token."""
        positions = torch.arange(x.shape[1], device=x.device)
        encoded = self.encoder(self.projection(x) + self.position(positions).unsqueeze(0))
        return cast(torch.Tensor, self.head(encoded[:, -1]))


class LSTMResidual(nn.Module):
    def __init__(self, features: int, config: Protocol):
        super().__init__()
        spec = config.models.lstm
        self.recurrence = nn.LSTM(
            features, spec.hidden, num_layers=spec.n_layers, batch_first=spec.batch_first
        )
        self.head = nn.Sequential(
            nn.Linear(spec.hidden, spec.hidden),
            nn.ReLU(),
            nn.Dropout(spec.dropout),
            nn.Linear(spec.hidden, len(SLEEVES)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Consume past-through-decision rows in order and pool the last recurrent hidden state."""
        _, (hidden, _) = self.recurrence(x)
        return cast(torch.Tensor, self.head(hidden[-1]))


class ResidualPolicy(nn.Module):
    def __init__(self, name: ModelName, b_star: torch.Tensor, config: Protocol):
        super().__init__()
        self.name = name
        self.register_buffer(
            "b_star", b_star.detach().clone().to(dtype=torch.float64, device="cpu")
        )
        self.register_buffer("a_star", cast(torch.Tensor, self.b_star).softmax(-1))
        self.epsilon = config.models.residual.epsilon
        features = feature_dimension(config)
        outputs = len(SLEEVES)
        self.g: nn.Module
        final: nn.Module
        if name == "linear":
            self.g = nn.Linear(features, outputs)
            final = self.g
        elif name == "mlp":
            hidden = config.models.mlp.hidden
            final = nn.Linear(hidden, outputs)
            self.g = nn.Sequential(
                nn.Linear(features, hidden), nn.ReLU(), nn.Dropout(config.models.mlp.dropout), final
            )
        elif name == "linear_flat":
            self.g = nn.Linear(features * config.features.lookback_days, outputs)
            final = self.g
        elif name == "mlp_flat":
            hidden = config.models.mlp_flat.hidden
            final = nn.Linear(hidden, outputs)
            self.g = nn.Sequential(
                nn.Linear(features * config.features.lookback_days, hidden), nn.ReLU(), final
            )
        elif name == "transformer":
            sequence = SequenceResidual(features, config)
            self.g = sequence
            final = sequence.head[-1]
        elif name == "lstm":
            recurrent = LSTMResidual(features, config)
            self.g = recurrent
            final = recurrent.head[-1]
        else:
            raise ValueError(f"unknown model: {name}")
        assert isinstance(final, nn.Linear)
        nn.init.zeros_(final.weight)
        nn.init.zeros_(final.bias)
        self.double()
        LOGGER.info(
            "%s: %d trainable parameters", name, sum(p.numel() for p in self.g.parameters())
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Output decision allocations from supplied causal features; never read market frames."""
        if self.name in ("linear", "mlp") and x.ndim == 3:
            x = x[:, -1]
        elif self.name in ("linear_flat", "mlp_flat"):
            x = x.flatten(start_dim=1)
        residual = cast(torch.Tensor, self.g(x))
        return residual_allocation(cast(torch.Tensor, self.a_star), residual, self.epsilon)
