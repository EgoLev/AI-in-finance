"""Purged weekly evaluation blocks, expanding training windows and nested inner blocks."""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


def weeks_in_block(calendar: pd.DataFrame, start: str, end: str) -> np.ndarray:
    """Select weeks with both execution closes inside the inclusive dates."""
    return (calendar["execution"].between(start, end)
            & calendar["next execution"].between(start, end)).to_numpy()


_EMPTY = np.array([], dtype=int)


@dataclass(frozen=True)
class Fold:
    """Positions into the original calendar and the nominal inclusive training date range.

    ``train_idx`` is the outer training window T (purged, embargoed before the outer block ``val_idx``).
    The inner block ``inner_idx`` is the last ``inner_block_weeks`` of T; ``inner_train_idx`` is T minus
    the inner block minus an embargo before it. Selection (early stopping, configurations, strategy
    parameters) uses only inner blocks; the outer block is scored once by a fixed-length refit on T.
    """

    name: str
    train_idx: np.ndarray
    val_idx: np.ndarray
    train_range: tuple[str, str]
    inner_train_idx: np.ndarray = field(default_factory=lambda: _EMPTY)
    inner_idx: np.ndarray = field(default_factory=lambda: _EMPTY)


def _inner(train_idx: np.ndarray, protocol: dict, name: str) -> tuple[np.ndarray, np.ndarray]:
    weeks = protocol["folds"]["inner_block_weeks"]
    embargo = protocol["folds"]["embargo_weeks"]
    if len(train_idx) <= weeks + embargo:
        raise ValueError(f"Training window of {name} is too short for an inner block")
    if not (np.diff(train_idx) == 1).all():
        raise ValueError(f"Training window of {name} must be contiguous")
    return train_idx[:-(weeks + embargo)], train_idx[-weeks:]


def _train(calendar: pd.DataFrame, train: tuple[str, str], embargo: int, name: str) -> np.ndarray:
    if embargo < 0:
        raise ValueError("Invalid embargo")
    train_idx = np.flatnonzero(weeks_in_block(calendar, *train))
    if embargo:
        train_idx = train_idx[:-embargo]
    if not len(train_idx):
        raise ValueError(f"Insufficient calendar coverage for {name}")
    return train_idx


def _fold(calendar: pd.DataFrame, name: str, train: tuple[str, str],
          val: tuple[str, str], embargo: int, protocol: dict | None = None) -> Fold:
    if train[1] >= val[0]:
        raise ValueError("Invalid embargo or overlapping date ranges")
    train_idx = _train(calendar, train, embargo, name)
    val_idx = np.flatnonzero(weeks_in_block(calendar, *val))
    if not len(val_idx):
        raise ValueError(f"Insufficient calendar coverage for {name}")
    if protocol is None:
        return Fold(name, train_idx, val_idx, train)
    return Fold(name, train_idx, val_idx, train, *_inner(train_idx, protocol, name))


def make_folds(calendar: pd.DataFrame, protocol: dict, train_start: str | None = None) -> list[Fold]:
    """Create one purged and embargoed expanding fold per outer block, each with its inner block."""
    config = protocol["folds"]
    start = train_start or protocol["data"]["development_start"]
    folds = []
    for first, last in config["validation_blocks"]:
        val = (f"{first}-01-01", f"{last}-12-31")
        end = (pd.Timestamp(val[0]) - pd.Timedelta(days=1)).date().isoformat()
        folds.append(_fold(calendar, f"{first}-{last}", (start, end), val, config["embargo_weeks"], protocol))
    return folds


def development_fold(calendar: pd.DataFrame, protocol: dict, train_start: str | None = None) -> Fold:
    """The final-test training window (development data only) and its inner block B_T.

    The window is every purged development week from the start minus the embargo before the test, so
    it is identical whether or not the test rows are loaded. It has no outer block.
    """
    data = protocol["data"]
    train = (train_start or data["development_start"], data["development_end"])
    train_idx = _train(calendar, train, protocol["folds"]["embargo_weeks"], "T")
    return Fold("T", train_idx, _EMPTY, train, *_inner(train_idx, protocol, "T"))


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
                 (data["test_start"], data["test_end"]), protocol["folds"]["embargo_weeks"], protocol)
