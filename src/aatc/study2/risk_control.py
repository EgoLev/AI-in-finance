"""Registered predictable-variance/constant-conditional-mean risk control; no outcome tuning."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import numpy.typing as npt
import torch

from aatc.config import Protocol
from aatc.study2.accounting import engine
from aatc.study2.policy import Batch, fit_policy

Array = npt.NDArray[np.float64]


def daily_logs(sigma: Array, innovations: Array, mean: float, sessions: int) -> Array:
    """Conditional simple weekly mean is mean in either variance state, by Gaussian MGF."""
    return cast(
        Array,
        (
            np.log1p(mean) / sessions
            - sigma[:, None, None] ** 2 / (2 * sessions)
            + sigma[:, None, None] / np.sqrt(sessions) * innovations
        ),
    )


def prefix_har(
    logs: Array, train_end: int, windows: tuple[int, ...], horizon: int, minimum: int
) -> Array:
    """Each training forecast uses only labels settled then; OOS coefficients freeze at train_end.

    Precompute identical OLS rows once, using the same window means/sums/lstsq as fit_har.
    Targets are constructed only through the allowed training end, never from test innovations.
    """
    square = logs**2
    result = np.full_like(logs, np.nan)
    first = max(windows) - 1
    for asset in range(logs.shape[1]):
        x = np.full((len(logs), len(windows) + 1), np.nan)
        for t in range(first, len(logs)):
            x[t] = [1.0, *[square[t - w + 1 : t + 1, asset].mean() for w in windows]]
        y = np.array(
            [
                square[t + 1 : t + 1 + horizon, asset].sum()
                for t in range(first, train_end - horizon + 1)
            ]
        )
        coefficients = None
        for t in range(first + horizon + minimum - 1, len(logs)):
            if t <= train_end:
                count = t - horizon + 1 - first
                coefficients = np.linalg.lstsq(x[first : first + count], y[:count], rcond=None)[0]
            if coefficients is not None:
                result[t, asset] = np.sqrt(max(float(x[t] @ coefficients), 0.0))
    return result


def generator(seed: int, spec: dict[str, Any]) -> tuple[Array, Array, Array]:
    """Reveal states/quotes before independent innovations; conditional mean stays fixed."""
    c = spec["risk_control"]
    weeks = c["warmup_weeks"] + c["periods"]
    rng_state = np.random.default_rng(np.random.SeedSequence([seed, c["state_stream"]]))
    state = np.empty(weeks, dtype=np.int64)
    state[0] = rng_state.integers(2)
    for t in range(1, weeks):
        state[t] = state[t - 1] if rng_state.random() < c["stay_probability"] else 1 - state[t - 1]
    sigma = np.array(c["risky_weekly_log_volatility"])[state]
    innovations = np.random.default_rng(np.random.SeedSequence([seed, c["risky_stream"]])).normal(
        size=(weeks, c["sessions_per_week"], 3)
    )
    sessions = c["sessions_per_week"]
    logs = daily_logs(sigma, innovations, c["risky_conditional_mean"], sessions)
    # Day immediately preceding a new holding week knows its state's quote already.
    quote_week = np.minimum((np.arange(weeks * sessions) + 1) // sessions, weeks - 1)
    quotes = 100 * np.sqrt(spec["annualization"]) * sigma[quote_week]
    return logs.reshape(-1, 3), quotes, state


def batches(seed: int, spec: dict[str, Any], *, family: str) -> dict[str, Batch]:
    """Construct both registered variants with identical risky returns and independent old noise."""
    if family != "HAR-RV":
        raise RuntimeError(
            "LSTM risk-control prefix input evidence is required; never substitute HAR"
        )
    c = spec["risk_control"]
    logs, quotes, _ = generator(seed, spec)
    sessions = c["sessions_per_week"]
    train_end = (c["warmup_weeks"] + c["training_periods"]) * sessions - 1
    risk = prefix_har(
        logs,
        train_end,
        tuple(spec["risk"]["har_windows"]),
        spec["risk"]["horizon_sessions"],
        spec["risk"]["min_fit_rows"],
    )
    added = np.column_stack([risk, quotes])
    decisions = (c["warmup_weeks"] + np.arange(c["periods"])) * sessions - 1
    lookback = spec["lookback"]
    sequences = np.stack([added[t + 1 - lookback : t + 1] for t in decisions])
    if not np.isfinite(sequences).all():
        raise ValueError("registered warmup does not provide complete causal risk inputs")
    random = np.random.default_rng(np.random.SeedSequence([seed, c["legacy_stream"]]))
    old = random.normal(0.0, c["legacy_feature_sd"], (c["periods"], lookback, 35))
    weekly = np.expm1(logs.reshape(-1, sessions, 3).sum(1))[c["warmup_weeks"] :]
    returns = np.column_stack([weekly, np.full(len(weekly), c["cash_weekly_return"])])
    result = {}
    for variant, sleeves, x in (("A1a", 3, old), ("A1b", 4, np.concatenate([old, sequences], -1))):
        q = np.broadcast_to(np.eye(4)[:sleeves], (len(old), sleeves, 4)).copy()
        result[variant] = (torch.tensor(x), torch.tensor(q), torch.tensor(returns))
    return result


def fit_case(
    seed: int, name: str, spec: dict[str, Any], config: Protocol, family: str
) -> tuple[dict[str, npt.NDArray[Any]], dict[str, float]]:
    """One registered dataset, both variants; only supplied training periods update parameters."""
    all_batches = batches(seed, spec, family=family)
    split = spec["risk_control"]["training_periods"]
    result = {}
    arrays = {}
    for variant, batch in all_batches.items():
        train = cast(Batch, tuple(t[:split] for t in batch))
        x, q, r = (t[split:] for t in batch)
        model, _ = fit_policy(
            name,
            train,
            config,
            epochs=max(config.training.epoch_grid),
            seed=0,
            lambda_=spec["risk_control"]["lambda"],
            lr=config.training.lr,
            decay=config.training.weight_decay,
        )
        loss, _ = engine(r.shape[1], q.shape[1])
        with torch.no_grad():
            allocation = model(x)
            anchor = torch.full_like(allocation, 1 / q.shape[1])
            delta = loss(
                anchor, q, r, config, spec["risk_control"]["lambda"], training=False
            ) - loss(allocation, q, r, config, spec["risk_control"]["lambda"], training=False)
        result[variant] = float(delta) * spec["annualization"]
        arrays[variant + "::allocations"] = allocation.numpy()
        arrays[variant + "::returns"] = r.numpy()
        arrays[variant + "::sleeves"] = q.numpy()
    return arrays, result
