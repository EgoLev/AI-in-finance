"""Protocol-v2 fixed-horizon Adam, coupled L2 and a cosine learning rate."""

import math

import numpy as np
import pandas as pd
import torch

from . import train
from .models import MLP, dead_unit_report


def fit(model, batch, *, lr, l2, updates, fee, gamma, k=1, seed=0, val=None):
    """Always return the last iterate; validation is recorded, never used to stop or restore."""
    if (not isinstance(updates, int) or updates < 1 or not np.isfinite([lr, l2]).all()
            or lr <= 0 or l2 < 0 or len(batch[0]) < 2):
        raise ValueError("Expected positive updates/lr, nonnegative L2 and at least two training weeks")
    model.requires_grad_(True)
    weights = [p for name, p in model.named_parameters() if not name.endswith("bias")]
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0.)
    initial = dead_unit_report(model, batch[0], batch[2]) if isinstance(model, MLP) else None
    records = []
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        for update in range(updates + 1):
            rate = lr * (.05 + .95 * (1 + math.cos(math.pi * min(update, updates - 1)
                                                  / max(1, updates - 1))) / 2)
            model.train()
            economic = train._loss(model, batch, gamma, fee, k)
            penalty = l2 * sum(p.square().sum() for p in weights)
            loss = economic + penalty
            model.eval()
            with torch.no_grad():
                validation = train._loss(model, val, gamma, fee, k).item() if val is not None else np.nan
            if not torch.isfinite(loss) or (val is not None and not np.isfinite(validation)):
                raise ValueError(f"Nonfinite v2 loss at update {update}")
            records.append((update, economic.item(), validation, penalty.item(), rate))
            if update == updates:
                break
            opt.param_groups[0]["lr"] = rate
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval().requires_grad_(False)
    last = dead_unit_report(model, batch[0], batch[2]) if isinstance(model, MLP) else None
    history = pd.DataFrame(records, columns=["update", "train_loss", "val_loss", "l2_penalty", "lr"])
    return train.FitResult(history, updates, updates, validation, initial, last,
                           last is not None and last["all_dead"])
