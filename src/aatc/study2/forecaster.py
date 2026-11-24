"""Lean pooled volatility LSTM; every fit is cold and every next-five label is settled."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset

from aatc.study2.risk import validate_index

Array = npt.NDArray[np.float64]


@dataclass(frozen=True)
class ForecastSpec:
    lookback: int = 60
    horizon: int = 5
    stride: int = 5
    windows: tuple[int, int] = (5, 22)
    floor: float = 1e-12
    hidden: int = 32
    batch_size: int = 256
    lr: float = 0.001
    decay: float = 0.0001
    clip: float = 1.0
    seed: int = 12345


def columns(returns: pd.Series[float], spec: ForecastSpec) -> Array:
    """Build each row from that close and earlier returns only; no fitting or future labels."""
    squared = returns**2
    return np.column_stack(
        [returns, returns.abs(), squared, *[squared.rolling(w).mean() for w in spec.windows]]
    ).astype(np.float64)


class Pool(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Store daily rows and window offsets, not an expanded tensor of overlapping sequences."""

    def __init__(
        self,
        series: Mapping[str, pd.Series[float]],
        until: pd.Timestamp,
        spec: ForecastSpec,
        normalizer: tuple[Array, Array] | None = None,
    ):
        self.spec = spec
        self.daily: list[Array] = []
        self.dates: list[pd.DatetimeIndex] = []
        self.names: list[str] = []
        self.offsets: list[tuple[int, int, float]] = []
        unique = []
        for name in sorted(series):
            validate_index(series[name].index)
            past = series[name].loc[:until]
            raw = past.to_numpy(dtype=np.float64)
            features = columns(past, spec)
            used = np.zeros(len(past), dtype=bool)
            group = len(self.daily)
            self.names.append(name)
            self.dates.append(pd.DatetimeIndex(past.index))
            for t in range(
                max(spec.windows) + spec.lookback - 2, len(past) - spec.horizon, spec.stride
            ):
                lo = t + 1 - spec.lookback
                future = raw[t + 1 : t + 1 + spec.horizon]
                if not (np.isfinite(features[lo : t + 1]).all() and np.isfinite(future).all()):
                    continue
                target = float(np.log(max(float(np.sum(future**2)), spec.floor)))
                self.offsets.append((group, t, target))
                used[lo : t + 1] = True
            if used.any():
                unique.append(features[used])
            self.daily.append(features)
        if not self.offsets:
            raise ValueError("no complete, settled pooled windows")
        if normalizer is None:
            values = np.concatenate(unique)
            self.mean = values.mean(0)
            self.std = values.std(0, ddof=1)
            self.std[self.std == 0] = 1
        else:
            self.mean, self.std = normalizer

    def __len__(self) -> int:
        return len(self.offsets)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        group, t, target = self.offsets[index]
        x = self.daily[group][t + 1 - self.spec.lookback : t + 1]
        standardized = np.clip((x - self.mean) / self.std, -5.0, 5.0).astype(np.float32)
        return torch.from_numpy(standardized), torch.tensor(target, dtype=torch.float32)


class Volatility(nn.Module):
    def __init__(self, spec: ForecastSpec):
        super().__init__()
        self.recurrence = nn.LSTM(3 + len(spec.windows), spec.hidden, batch_first=True)
        self.head = nn.Linear(spec.hidden, 1)
        self.float()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forecast at each supplied window close; default hidden/cell states reset every call."""
        _, (hidden, _) = self.recurrence(x)
        return cast(torch.Tensor, self.head(hidden[-1])).squeeze(-1)


def initialize(spec: ForecastSpec, device: str) -> Volatility:
    """Set deterministic fixed seeds before a fresh model; never select device from fit outcomes."""
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.manual_seed(spec.seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    if device == "cuda":
        torch.cuda.manual_seed_all(spec.seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    return Volatility(spec).to(device)


def fit_volatility(
    pool: Pool, *, epochs: int, device: str, checkpoints: tuple[int, ...] = ()
) -> tuple[Volatility, dict[int, dict[str, Any]]]:
    """Cold float32 fit on bounded windows; validation only inspects saved checkpoints."""
    if epochs < 1 or epochs > 20:
        raise ValueError("D-060 forecaster epochs must be between one and twenty")
    model = initialize(pool.spec, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=pool.spec.lr, weight_decay=pool.spec.decay)
    loader = torch.utils.data.DataLoader(
        pool, batch_size=pool.spec.batch_size, shuffle=False, num_workers=0
    )
    saved = {}
    for epoch in range(1, epochs + 1):
        model.train()
        for x, target in loader:
            optimizer.zero_grad()
            objective = (model(x.to(device)) - target.to(device)).square().mean()
            if not torch.isfinite(objective):
                raise ValueError("nonfinite forecaster training loss")
            objective.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), pool.spec.clip)
            optimizer.step()
        if epoch in checkpoints:
            saved[epoch] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return model.eval(), saved


def predict_variance(model: Volatility, x: Array, mean: Array, std: Array, device: str) -> Array:
    """Infer from caller-supplied past-only windows, with original training normalization."""
    model.eval()
    with torch.no_grad():
        tensor = torch.tensor(np.clip((x - mean) / std, -5, 5), dtype=torch.float32, device=device)
        result = model(tensor).exp().cpu().numpy().astype(np.float64)
    if not np.isfinite(result).all():
        raise ValueError("nonfinite volatility prediction")
    return cast(Array, result)


def qlike(realized: Array, predicted: Array, floor: float) -> Array:
    """Score a fully settled variance proxy against a forecast issued before its horizon."""
    if (realized < 0).any() or (predicted < 0).any():
        raise ValueError("variance cannot be negative")
    ratio = np.maximum(realized, floor) / np.maximum(predicted, floor)
    return ratio - np.log(ratio) - 1


def ewma(returns: Array, decay: float) -> Array:
    """Daily variance after each known return; the first finite return initializes recursion."""
    if not 0 < decay < 1 or not len(returns) or not np.isfinite(returns).all():
        raise ValueError("finite returns and decay in (0,1) required")
    result = np.empty_like(returns)
    result[0] = returns[0] ** 2
    for t in range(1, len(returns)):
        result[t] = decay * result[t - 1] + (1 - decay) * returns[t] ** 2
    return result
