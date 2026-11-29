"""Study 5 pooled models for aligned industry-week tensors."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

import torch
from torch import Tensor, nn

VARIANTS = ("A1", "M1", "M2", "M3", "M4", "M5a", "M5b")


class PooledMLP(nn.Module):
    """Apply one shared network independently to each industry-week row."""

    def __init__(self, in_dim: int, hidden: Sequence[int], dropout: float = 0.0) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        previous = in_dim
        for i, width in enumerate(hidden):
            layers.extend((nn.Linear(previous, width), nn.Tanh()))
            if dropout and i < len(hidden) - 1:
                layers.append(nn.Dropout(dropout))
            previous = width
        last = nn.Linear(previous, 1)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        layers.append(last)
        self.net = nn.Sequential(*layers)
        self.double()

    def forward(self, x: Tensor) -> Tensor:
        """Score each supplied row without mixing weeks or industries."""
        return cast(Tensor, self.net(x)).squeeze(-1)

    def parameters_for_decay(self) -> list[nn.Parameter]:
        return list(self.parameters())


def masked_softmax_weights(scores: Tensor, mask: Tensor, epsilon: float) -> Tensor:
    """Allocate independently within each week's active cross-section."""
    if scores.shape != mask.shape or mask.dtype != torch.bool or not 0 <= epsilon <= 1:
        raise ValueError("invalid scores, mask, or epsilon")
    counts = mask.sum(dim=-1, keepdim=True)
    if torch.any(counts == 0):
        raise ValueError("each row must contain an active industry")
    probs = torch.softmax(scores.masked_fill(~mask, -torch.inf), dim=-1)
    return (1 - epsilon) * mask.to(scores.dtype) / counts + epsilon * probs


@dataclass(frozen=True)
class VariantSpec:
    """Architecture, dropout, loss, and output-mapping specification for an allocator variant."""

    name: str
    in_dim: int
    hidden: Sequence[int]
    dropout: float
    loss: str
    epsilon: float
    c: float


def make_variant(
    name: str, in_dim: int, hidden: Sequence[int], dropout: float, epsilon: float, c: float
) -> VariantSpec:
    """Construct a validated VariantSpec for a named Study 5 allocator variant."""
    if name not in VARIANTS:
        raise ValueError("unknown variant")
    loss = {"M1": "turnover", "M2": "sharpe", "M4": "bce"}.get(name, "mean_variance")
    return VariantSpec(name, in_dim, tuple(hidden), dropout, loss, epsilon, c)


class Allocator(nn.Module):
    """Pooled per-industry neural or linear-classifier portfolio allocator."""

    def __init__(self, spec: VariantSpec) -> None:
        super().__init__()
        self.spec = spec
        if spec.name == "M4":
            self.g: nn.Module = nn.Linear(spec.in_dim, 1)
            nn.init.zeros_(self.g.weight)
            nn.init.zeros_(self.g.bias)
        else:
            self.g = PooledMLP(spec.in_dim, spec.hidden, spec.dropout)
        self.double()

    def scores(self, x: Tensor) -> Tensor:
        """Score each week independently."""
        value: Tensor = self.g(x)
        return value.squeeze(-1) if self.spec.name == "M4" else value

    def weights(self, x: Tensor, mask: Tensor) -> Tensor:
        """Allocate each week over its active industries."""
        scores = self.scores(x)
        if self.spec.name != "M4":
            return masked_softmax_weights(scores, mask, self.spec.epsilon)
        if (
            mask.shape != scores.shape
            or mask.dtype != torch.bool
            or torch.any(mask.sum(dim=-1) == 0)
            or not 0 <= self.spec.c < 1
        ):
            raise ValueError("invalid mask or mapping coefficient")
        raw = (1 + self.spec.c * (2 * scores.sigmoid() - 1)) * mask
        return raw / raw.sum(dim=-1, keepdim=True)

    def parameters_for_decay(self) -> list[nn.Parameter]:
        return list(self.g.parameters())


class StaticLogits(nn.Module):
    """Train-only static-optimal logit portfolio baseline (B2)."""

    def __init__(self, n_assets: int) -> None:
        super().__init__()
        self.logits = nn.Parameter(torch.zeros(n_assets, dtype=torch.float64))

    def weights(self, mask: Tensor) -> Tensor:
        """Apply the same logits to each week's active set."""
        return masked_softmax_weights(self.logits.expand_as(mask), mask, 1.0)

    def parameters_for_decay(self) -> list[nn.Parameter]:
        return [self.logits]


class ForecasterNet(nn.Module):
    """Multiplicative HAR-residual neural volatility forecaster (F1)."""

    def __init__(self, in_dim: int, hidden: Sequence[int]) -> None:
        super().__init__()
        self.g = PooledMLP(in_dim, hidden)

    def variance(self, h_har: Tensor, z: Tensor) -> Tensor:
        """Correct aligned HAR forecasts using the supplied decision-time features."""
        return h_har * self.g.forward(z).exp()

    def parameters_for_decay(self) -> list[nn.Parameter]:
        return list(self.g.parameters())
