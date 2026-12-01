"""Purged weekly evaluation blocks and expanding training windows."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


def weeks_in_block(calendar: pd.DataFrame, start: str, end: str) -> np.ndarray:
    """Select weeks with both execution closes inside the inclusive dates."""
    return (calendar["execution"].between(start, end)
            & calendar["next execution"].between(start, end)).to_numpy()


@dataclass(frozen=True)
class Fold:
    """Positions into the original calendar and nominal inclusive date boundaries."""

    name: str
    train_idx: np.ndarray
    val_idx: np.ndarray
    train_range: tuple[str, str]
    val_range: tuple[str, str]


def _fold(calendar: pd.DataFrame, name: str, train: tuple[str, str],
          val: tuple[str, str], embargo: int) -> Fold:
    train_idx = np.flatnonzero(weeks_in_block(calendar, *train))
    val_idx = np.flatnonzero(weeks_in_block(calendar, *val))
    if embargo < 0 or train[1] >= val[0]:
        raise ValueError("Invalid embargo or overlapping date ranges")
    if embargo:
        train_idx = train_idx[:-embargo]
    if not len(train_idx) or not len(val_idx):
        raise ValueError(f"Insufficient calendar coverage for {name}")
    return Fold(name, train_idx, val_idx, train, val)


def make_folds(calendar: pd.DataFrame, protocol: dict, train_start: str | None = None) -> list[Fold]:
    """Create one purged and embargoed expanding fold per validation block."""
    config = protocol["folds"]
    start = train_start or protocol["data"]["development_start"]
    folds = []
    for first, last in config["validation_blocks"]:
        val = (f"{first}-01-01", f"{last}-12-31")
        end = (pd.Timestamp(val[0]) - pd.Timedelta(days=1)).date().isoformat()
        folds.append(_fold(calendar, f"{first}-{last}", (start, end), val, config["embargo_weeks"]))
    return folds


def legacy_split(calendar: pd.DataFrame, protocol: dict) -> Fold:
    """Reproduce the notebook train/validation split."""
    config = protocol["folds"]["legacy"]
    return _fold(calendar, "legacy", tuple(config["train"]), tuple(config["validation"]), config["embargo_weeks"])


def final_split(calendar: pd.DataFrame, protocol: dict, final: bool, train_start: str | None = None) -> Fold:
    """Build the embargoed development/test split only with explicit final opt-in."""
    if final is not True:
        raise ValueError("Final evaluation requires final=True")
    data = protocol["data"]
    return _fold(calendar, "final", (train_start or data["development_start"], data["development_end"]),
                 (data["test_start"], data["test_end"]), protocol["folds"]["embargo_weeks"])
