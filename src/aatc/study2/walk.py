"""Cold A1a and C-only EWJ confirmation folds; all numerical accounting is shared."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch

from aatc.config import Protocol, load_protocol
from aatc.data.returns import open_to_open
from aatc.study2.accounting import engine
from aatc.study2.inputs import Prepared, confirmation_frames, draft, load_primary, prepare
from aatc.study2.policy import Batch, fit_policy, fresh_static
from aatc.training.trainer import seed_everything


def fold_masks(schedule: pd.DataFrame, year: int) -> tuple[npt.NDArray[np.bool_], ...]:
    """Training exits precede test year; executions (not decision dates) assign test folds."""
    train = (schedule["exit"] < pd.Timestamp(year=year, month=1, day=1)).to_numpy(copy=True)
    test = (schedule["execution"].dt.year == year).to_numpy(copy=True)
    if np.any(train & test) or train.sum() < 2 or not test.any():
        raise ValueError("purged nonempty train/test folds required")
    return train, test


def walk_units(spec: dict[str, Any], variant: str, years: list[int]) -> list[dict[str, Any]]:
    """Plan every admitted seed/model plus one fresh diagnostic static per fold; no fits."""
    if variant not in ("A1a", "K"):
        raise ValueError("A1b/A1c are withdrawn, registered but not executed")
    models = spec["runtime"]["models"] if variant == "A1a" else spec["confirmation"]["models"]
    units: list[dict[str, Any]] = []
    for year in years:
        start = len(units)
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
        # Measure one of every architecture/shape first, then maximize the known-shape pool.
        fold = units[start:]
        first_seed = spec["execution"]["seeds"][0]
        units[start:] = [
            u for u in fold if u["model"] == "diagnostic_static" or u["seed"] == first_seed
        ]
        units.extend(
            u for u in fold if u["model"] != "diagnostic_static" and u["seed"] != first_seed
        )
    return units


def confirmation_batch(prepared: Prepared, equity: pd.DataFrame) -> Prepared:
    """Change only C's asset to EWJ; keep all A1a features, normalizer, A/B and dates exact."""
    schedule = prepared.schedule
    starts, ends = pd.DatetimeIndex(schedule["execution"]), pd.DatetimeIndex(schedule["exit"])
    if not starts.isin(equity.index).all() or not ends.isin(equity.index).all():
        raise ValueError("EWJ lacks a required execution/exit; never choose a new intersection")
    x, q, r = prepared.batch
    extra = torch.zeros((*q.shape[:2], 1), dtype=torch.float64)
    expanded = torch.cat((q, extra), dim=-1)
    expanded[:, 2] = 0
    expanded[:, 2, -1] = 1
    equity_returns = torch.tensor(open_to_open(equity, starts, ends).to_numpy(dtype=np.float64))
    returns = torch.cat((r, equity_returns[:, None]), dim=-1)
    return Prepared(
        (x, expanded, returns), schedule, prepared.normalizer, (*prepared.assets, "EWJ")
    )


def fit_fold(root: Path, unit: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fit fresh state only on purged training; hold the year's normalizer/model fixed OOS."""
    spec, config = draft(root), load_protocol()
    year, variant = unit["year"], unit["variant"]
    if variant not in ("A1a", "K"):
        raise ValueError("A1b/A1c withdrawn; no fold fitting authorized")
    seed_everything(unit["seed"])
    end = pd.Timestamp(year=year - 1, month=12, day=31)
    # Include the next year's first exit so the last execution-year holding interval is retained.
    until = min(pd.Timestamp(spec["data"]["cutoff"]), pd.Timestamp(year=year + 1, month=1, day=10))
    frames = confirmation_frames(root, until) if variant == "K" else load_primary(root, until)
    if variant == "K" and not frames["EWJ"].index.equals(frames["SPY"].index):
        raise ValueError("K requires the identical ETF calendar; never select an intersection")
    prepared = prepare(frames, config, spec, "A1a", until=until, fit_end=end)
    if variant == "K":
        prepared = confirmation_batch(prepared, frames["EWJ"])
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
    blocks: list[dict[str, Any]], config: Protocol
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
