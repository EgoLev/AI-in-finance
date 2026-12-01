"""Purging from notebook cells 4 and 9 plus the frozen protocol embargo."""

import numpy as np
import pandas as pd
import pytest

from aif.data import build_calendar
from aif.folds import final_split, legacy_split, make_folds, weeks_in_block


def test_walk_forward(calendar, protocol):
    folds = make_folds(calendar, protocol)
    assert len(folds) == 5
    embargo = protocol["folds"]["embargo_weeks"]
    for fold, (first, last) in zip(folds, protocol["folds"]["validation_blocks"], strict=True):
        start, end = pd.Timestamp(first, 1, 1), pd.Timestamp(last, 12, 31)
        valid = calendar.iloc[fold.val_idx]
        assert valid["execution"].min() >= start and valid["next execution"].max() <= end
        assert calendar.iloc[fold.train_idx]["next execution"].max() <= start - pd.Timedelta(weeks=embargo)
        eligible = ((calendar["execution"] >= protocol["data"]["development_start"])
                    & (calendar["next execution"] < start))
        np.testing.assert_array_equal(fold.train_idx, np.flatnonzero(eligible)[:-embargo])
        np.testing.assert_array_equal(fold.val_idx, np.flatnonzero(weeks_in_block(calendar, start, end)))
    for prev, curr in zip(folds, folds[1:]):
        assert prev.val_idx[-1] < curr.val_idx[0]
        np.testing.assert_array_equal(prev.train_idx, curr.train_idx[:len(prev.train_idx)])


def test_legacy_and_final(calendar, daily, protocol):
    legacy = legacy_split(calendar, protocol)
    assert (len(legacy.train_idx), len(legacy.val_idx)) == (1043, 260)
    assert daily.index.max() <= pd.Timestamp("2020-12-31")
    with pytest.raises(ValueError, match="final=True"):
        final_split(calendar, protocol, final=False)
    with pytest.raises(ValueError, match="coverage"):
        final_split(calendar, protocol, final=True)
    # Verify final geometry with synthetic dates only.
    dates = pd.bdate_range(protocol["data"]["warmup_start"], protocol["data"]["test_end"])
    full = build_calendar(dates)
    fold = final_split(full, protocol, final=True)
    eligible = np.flatnonzero(weeks_in_block(full, *fold.train_range))
    np.testing.assert_array_equal(fold.train_idx, eligible[:-protocol["folds"]["embargo_weeks"]])
    np.testing.assert_array_equal(fold.val_idx, np.flatnonzero(weeks_in_block(full, "2021-01-01", "2025-12-31")))
