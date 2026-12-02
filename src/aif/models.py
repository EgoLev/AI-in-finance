"""Shared industry scores and long-only, fully invested portfolio weights."""

import numpy as np
import torch
from torch import nn


def masked_softmax(scores: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Apply stable softmax across available industries with exact zeros elsewhere."""
    if mask.shape != scores.shape or mask.dtype != torch.bool:
        raise ValueError("Scores need an aligned boolean availability mask")
    if not mask.any(dim=-1).all():
        raise ValueError("Each investment week needs at least one available industry")
    return torch.softmax(scores.masked_fill(~mask, -torch.inf), dim=-1, dtype=torch.float64)


class LinearScore(nn.Module):
    """Bias-free linear score initialized at the equal-weight policy."""

    def __init__(self, n_features: int) -> None:
        super().__init__()
        self.linear = nn.Linear(n_features, 1, bias=False, dtype=torch.float64, device="cpu")
        nn.init.zeros_(self.linear.weight)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return self.linear(X).squeeze(-1)


class MLP(nn.Module):
    """One or two shared hidden layers and an initially zero output score."""

    def __init__(self, n_features: int, width: int, depth: int, activation: str,
                 dropout: float, seed: int) -> None:
        super().__init__()
        activations = {"relu": nn.ReLU, "leaky_relu": nn.LeakyReLU, "tanh": nn.Tanh}
        if depth not in (1, 2) or activation not in activations or min(width, n_features) < 1:
            raise ValueError("Invalid MLP dimensions or activation")
        self.activation = activation
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            layers = []
            for _ in range(depth):
                layers.extend((nn.Linear(n_features, width, dtype=torch.float64, device="cpu"),
                               activations[activation](), nn.Dropout(dropout)))
                n_features = width
            self.hidden = nn.Sequential(*layers)
            self.output = nn.Linear(width, 1, bias=False, dtype=torch.float64, device="cpu")
            nn.init.zeros_(self.output.weight)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return self.output(self.hidden(X)).squeeze(-1)


def scores_to_weights(model: nn.Module, X: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Convert shared scores to portfolio weights for each week."""
    return masked_softmax(model(X), mask)


@torch.no_grad()
def dead_unit_report(model: MLP, X: torch.Tensor, mask: torch.Tensor) -> dict[str, int | float | bool]:
    """Diagnose the units of every hidden layer over the available inputs.

    A unit is dead only if its gradient is zero on every input. That happens for relu with a
    nonpositive preactivation everywhere; leaky_relu and tanh units are never dead. ``all_dead`` is
    true when any hidden layer has only dead units (the score is then constant). ``negative_share``
    (information only) is the share of negative preactivations, averaged over layers.
    """
    h = X[mask]
    n_units, n_dead, all_dead, negative = 0, 0, False, []
    for layer in model.hidden:
        if isinstance(layer, nn.Linear):
            preactivation = layer(h)
            dead = int((preactivation <= 0).all(dim=0).sum()) if model.activation == "relu" else 0
            width = int(preactivation.shape[1])
            n_units, n_dead = n_units + width, n_dead + dead
            all_dead = all_dead or dead == width  # one fully dead layer makes the score constant
            negative.append(float((preactivation < 0).double().mean()))
            h = preactivation
        elif not isinstance(layer, nn.Dropout):  # dropout is off at evaluation
            h = layer(h)
    return {"n_units": n_units, "n_dead": n_dead, "all_dead": all_dead, "negative_share": float(np.mean(negative))}
