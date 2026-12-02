"""Full-batch optimization of weekly net certainty equivalent."""

from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn

from .backtest import net_returns_torch
from .data import Dataset, Standardizer, load_protocol
from .models import MLP, dead_unit_report, scores_to_weights


_PROTOCOL = load_protocol()
_OBJECTIVE = _PROTOCOL["objective"]
Batch = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class FitResult:
    """Weekly losses, selected and stopping updates, and first-layer diagnostics."""

    history: pd.DataFrame
    best_update: int
    stopped_update: int
    best_val_loss: float
    dead_at_init: dict | None
    dead_at_best: dict | None
    flagged_dead: bool


def standardise_split(train_ds: Dataset, val_ds: Dataset) -> tuple[np.ndarray, np.ndarray]:
    """Return train and validation features in training-sample units."""
    scaler = Standardizer().fit(train_ds.X, train_ds.mask)
    return scaler.transform(train_ds.X), scaler.transform(val_ds.X)


@torch.no_grad()
def predict_weights(model: nn.Module, X: torch.Tensor | np.ndarray,
                    mask: torch.Tensor | np.ndarray) -> np.ndarray:
    """Return deterministic policy weights with dropout disabled."""
    model.eval()
    features = torch.as_tensor(X, dtype=torch.float64, device="cpu")
    available = torch.as_tensor(mask, dtype=torch.bool, device="cpu")
    return scores_to_weights(model, features, available).numpy()


def _loss(model: nn.Module, batch: Batch, gamma: float, fee: float, k: int) -> torch.Tensor:
    X, growth, mask = batch
    net = net_returns_torch(scores_to_weights(model, X, mask), growth, fee=fee, k=k, mask=mask)
    return -(net.mean() - gamma / 2 * net.var(unbiased=True))


def fit(model: nn.Module, train: Batch, val: Batch, *, optimizer: str = _PROTOCOL["training"]["optimizer"],
        lr: float, weight_decay: float = 0.0, max_updates: int, patience: int | None = None,
        checkpoint: str = "val", gamma: float = _OBJECTIVE["gamma"], fee: float,
        k: int = _OBJECTIVE["rebalance_weeks"], seed: int | None = None) -> FitResult:
    """Record losses before each step and restore the earliest best checkpoint."""
    if max_updates < 0 or (patience is not None and patience < 0) or checkpoint not in ("train", "val"):
        raise ValueError("Invalid update limit, patience or checkpoint criterion")
    if min(len(train[0]), len(val[0])) < 2:
        raise ValueError("Sample variance requires at least two weeks per split")
    model.requires_grad_(True)
    if optimizer == "adamw":
        weights = [p for name, p in model.named_parameters() if not name.endswith("bias")]
        biases = [p for name, p in model.named_parameters() if name.endswith("bias")]
        opt = torch.optim.AdamW([{"params": weights, "weight_decay": weight_decay},
                                 {"params": biases, "weight_decay": 0.0}], lr=lr)
    elif optimizer == "adam" and weight_decay == 0:
        opt = torch.optim.Adam(model.parameters(), lr=lr)
    else:
        raise ValueError("Expected AdamW or legacy Adam without decay")

    records = []
    best_loss = float("inf")
    init = dead_unit_report(model, train[0], train[2]) if isinstance(model, MLP) else None
    with torch.random.fork_rng(devices=[], enabled=seed is not None):
        if seed is not None:
            torch.manual_seed(seed)
        for update in range(max_updates + 1):
            model.train()
            loss = _loss(model, train, gamma, fee, k)
            model.eval()
            with torch.no_grad():
                val_loss = _loss(model, val, gamma, fee, k).item()
            train_loss = loss.item()
            if not np.isfinite(train_loss) or not np.isfinite(val_loss):
                raise ValueError(f"Nonfinite loss at update {update}")
            records.append((update, train_loss, val_loss))
            criterion = val_loss if checkpoint == "val" else train_loss
            if criterion < best_loss:
                best_loss = criterion
                best_update = update
                best_state = deepcopy(model.state_dict())
            if update == max_updates or (patience is not None and update - best_update >= patience):
                break
            opt.zero_grad()
            loss.backward()
            opt.step()

    model.load_state_dict(best_state)
    model.eval().requires_grad_(False)
    best = dead_unit_report(model, train[0], train[2]) if isinstance(model, MLP) else None
    history = pd.DataFrame(records, columns=["update", "train_loss", "val_loss"])
    return FitResult(history, best_update, update, records[best_update][2], init, best,
                     best is not None and best["all_dead"])


def fit_fixed(model: nn.Module, train: Batch, *, lr: float, weight_decay: float, updates: int,
              gamma: float = _OBJECTIVE["gamma"], fee: float, k: int = _OBJECTIVE["rebalance_weeks"],
              seed: int | None = None) -> pd.DataFrame:
    """Take exactly ``updates`` AdamW steps (no early stopping, no evaluation data); return the train losses.

    Used for every outer refit and the final test: the number of updates was chosen on an inner block.
    ``updates == 0`` leaves the zero-initialised output, i.e. the 1/N policy.
    """
    if updates < 0:
        raise ValueError("Invalid number of updates")
    model.requires_grad_(True)
    opt = torch.optim.AdamW(
        [{"params": [p for n, p in model.named_parameters() if not n.endswith("bias")], "weight_decay": weight_decay},
         {"params": [p for n, p in model.named_parameters() if n.endswith("bias")], "weight_decay": 0.0}], lr=lr)
    records = []
    with torch.random.fork_rng(devices=[], enabled=seed is not None):
        if seed is not None:
            torch.manual_seed(seed)
        model.train()
        for update in range(updates):
            loss = _loss(model, train, gamma, fee, k)
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite training loss at update {update}")
            records.append((update, loss.item()))
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval().requires_grad_(False)
    return pd.DataFrame(records, columns=["update", "train_loss"])

