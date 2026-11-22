"""Cold A1a and C-only EWJ confirmation folds; all numerical accounting is shared."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch

from aatc.config import load_protocol
from aatc.study2.accounting import engine
from aatc.study2.inputs import confirmation_frames, draft, load_primary, prepare
from aatc.study2.policy import Batch, fit_policy, fresh_static


def fold_masks(schedule: pd.DataFrame, year: int) -> tuple[npt.NDArray[np.bool_], ...]:
    """Training exits precede test year; executions (not decision dates) assign test folds."""
    train = (schedule["exit"] < pd.Timestamp(year=year, month=1, day=1)).to_numpy()
    test = (schedule["execution"].dt.year == year).to_numpy()
    if np.any(train & test) or train.sum() < 2 or not test.any():
        raise ValueError("purged nonempty train/test folds required")
    return train, test


def walk_units(spec: dict[str, Any], variant: str, years: list[int]) -> list[dict[str, Any]]:
    """Plan every admitted seed/model plus one fresh diagnostic static per fold; no fits."""
    if variant not in ("A1a", "K"):
        raise ValueError("A1b/A1c are withdrawn, registered but not executed")
    models = spec["runtime"]["models"] if variant == "A1a" else spec["confirmation"]["models"]
    units = []
    for year in years:
        units.append(
            dict(
                id=f"{year}-diagnostic-static",
                kind="walk-fit",
                variant=variant,
                model="diagnostic_static",
                seed=0,
                year=year,
            )
        )
        for name in models:
            settings = spec["calibration"]["selected_A1a"][name]
            for seed in spec["execution"]["seeds"]:
                units.append(
                    dict(
                        id=f"{year}-{name}-{seed}",
                        kind="walk-fit",
                        variant=variant,
                        model=name,
                        seed=seed,
                        year=year,
                        **{k: settings[k] for k in ("lr", "decay", "epochs")},
                    )
                )
    return units


def fit_fold(root: Path, unit: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fit fresh state only on purged training; hold the year's normalizer/model fixed OOS."""
    spec, config = draft(root), load_protocol()
    year, variant = unit["year"], unit["variant"]
    end = pd.Timestamp(year=year - 1, month=12, day=31)
    # Include the next year's first exit so the last execution-year holding interval is retained.
    until = min(pd.Timestamp(spec["data"]["cutoff"]), pd.Timestamp(year=year + 1, month=1, day=10))
    frames = confirmation_frames(root, until) if variant == "K" else load_primary(root, until)
    prepared = prepare(frames, config, spec, variant, until=until, fit_end=end)
    train_mask, test_mask = fold_masks(prepared.schedule, year)
    training = cast(Batch, tuple(t[train_mask] for t in prepared.batch))
    x, q, r = (t[test_mask] for t in prepared.batch)
    lambda_ = spec["calibration"]["fixed_lambda"]
    arrays = {}
    if unit["model"] == "diagnostic_static":
        logits = fresh_static(training[1], training[2], config, lambda_)
        allocation = logits.softmax(-1).expand(len(x), -1).clone()
        arrays["logits"] = logits.numpy()
    else:
        model, _ = fit_policy(
            unit["model"],
            training,
            config,
            epochs=unit["epochs"],
            seed=unit["seed"],
            lambda_=lambda_,
            lr=unit["lr"],
            decay=unit["decay"],
        )
        with torch.no_grad():
            allocation = model(x)
        arrays.update({"state::" + k: v.numpy() for k, v in model.state_dict().items()})
    arrays.update(
        allocations=allocation.numpy(),
        sleeves=q.numpy(),
        returns=r.numpy(),
        normalizer_mean=prepared.normalizer.mean.to_numpy(),
        normalizer_std=prepared.normalizer.std.to_numpy(),
    )
    selected = prepared.schedule.loc[test_mask]
    for name in ("decision", "execution", "exit"):
        arrays[name] = selected[name].to_numpy(dtype="datetime64[ns]").astype(np.int64)
    return arrays, dict(
        train_rows=int(train_mask.sum()),
        test_rows=int(test_mask.sum()),
        train_last_exit=prepared.schedule.loc[train_mask, "exit"].max().isoformat(),
        year=year,
        variant=variant,
        dtype="float64",
        device="cpu",
        lambda_=lambda_,
    )


def replay_stitched(
    blocks: list[dict[str, Any]], config: Any
) -> dict[str, npt.NDArray[np.float64]]:
    """Stitch chronologically before one simulation so year boundaries retain drift and costs."""
    if not blocks:
        raise ValueError("nonempty blocks required")
    execution = np.concatenate([b["execution"] for b in blocks])
    exits = np.concatenate([b["exit"] for b in blocks])
    if (np.diff(execution) <= 0).any() or not np.array_equal(exits[:-1], execution[1:]):
        raise ValueError("OOS dates must be unique, chronological and contiguous")
    a = np.concatenate([b["allocations"] for b in blocks])
    q = np.concatenate([b["sleeves"] for b in blocks])
    r = np.concatenate([b["returns"] for b in blocks])
    _, simulator = engine(r.shape[1], q.shape[1])
    path = simulator(
        torch.tensor(np.einsum("tk,tki->ti", a, q)),
        torch.tensor(r),
        config.costs.kappa_bps_primary / 10000,
    )
    return dict(
        allocations=a,
        sleeves=q,
        returns=r,
        net=path.net_returns.numpy(),
        execution=execution,
        exit=exits,
    )
