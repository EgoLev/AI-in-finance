"""Purging from notebook cells 4 and 9 plus the frozen protocol embargo."""

import numpy as np
import pandas as pd
import pytest

from aif.data import build_calendar
from aif.folds import development_fold, final_split, legacy_split, make_folds, weeks_in_block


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


def _check_inner(fold, calendar, protocol):
    weeks = protocol["folds"]["inner_block_weeks"]
    embargo = protocol["folds"]["embargo_weeks"]
    assert (weeks, embargo) == (104, 4)
    assert len(fold.inner_idx) == weeks
    np.testing.assert_array_equal(fold.inner_idx, fold.train_idx[-weeks:])
    np.testing.assert_array_equal(fold.inner_train_idx, fold.train_idx[:-(weeks + embargo)])
    for idx in (fold.inner_idx, fold.inner_train_idx):
        assert (np.diff(idx) == 1).all()  # contiguous
    assert not set(fold.inner_idx) & set(fold.inner_train_idx)
    assert set(fold.inner_idx) <= set(fold.train_idx) and set(fold.inner_train_idx) <= set(fold.train_idx)
    # the inner training weeks end at least `embargo` weeks before the inner block starts
    assert fold.inner_idx[0] - fold.inner_train_idx[-1] == embargo + 1
    gap = calendar.iloc[fold.inner_idx[0]]["execution"] - calendar.iloc[fold.inner_train_idx[-1]]["next execution"]
    assert gap >= pd.Timedelta(0)  # no holding period of the inner train reaches into the inner block
    assert (calendar.iloc[fold.inner_train_idx]["next execution"].max()
            < calendar.iloc[fold.inner_idx]["execution"].min())
    # the inner block ends inside T, hence before the outer embargo
    assert fold.inner_idx[-1] == fold.train_idx[-1]
    return gap


def test_inner_blocks_of_every_fold(calendar, protocol):
    embargo = protocol["folds"]["embargo_weeks"]
    folds = make_folds(calendar, protocol)
    for fold in folds:
        _check_inner(fold, calendar, protocol)
        # the inner block ends before the outer embargo and the outer block
        assert fold.inner_idx[-1] + embargo < fold.val_idx[0]
        assert not set(fold.inner_idx) & set(fold.val_idx)
        assert not set(fold.inner_train_idx) & set(fold.val_idx)
    # expanding windows: inner blocks of consecutive folds are different, later ones end later
    assert all(a.inner_idx[-1] < b.inner_idx[-1] for a, b in zip(folds, folds[1:]))
    assert all(len(a.inner_train_idx) < len(b.inner_train_idx) for a, b in zip(folds, folds[1:]))


def _synthetic_calendar(protocol, end):
    return build_calendar(pd.bdate_range(protocol["data"]["warmup_start"], end))


def test_development_fold_is_identical_with_and_without_test_rows(protocol):
    data = protocol["data"]
    with_test = _synthetic_calendar(protocol, data["test_end"])
    without = _synthetic_calendar(protocol, data["development_end"])
    a, b = development_fold(with_test, protocol), development_fold(without, protocol)
    for name in ("train_idx", "inner_train_idx", "inner_idx"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
    assert a.name == b.name == "T" and a.train_range == b.train_range
    assert len(a.val_idx) == len(b.val_idx) == 0
    # the window is the development weeks minus the embargo, and never touches the test period
    embargo = protocol["folds"]["embargo_weeks"]
    eligible = np.flatnonzero(weeks_in_block(with_test, data["development_start"], data["development_end"]))
    np.testing.assert_array_equal(a.train_idx, eligible[:-embargo])
    assert with_test.iloc[a.train_idx]["next execution"].max() < pd.Timestamp(data["test_start"])
    _check_inner(a, with_test, protocol)
    # B_T is the last 104 weeks of the development window: about 2018-12 through 2020-11
    block = with_test.iloc[a.inner_idx]
    assert pd.Timestamp("2018-11-15") <= block["execution"].min() <= pd.Timestamp("2018-12-15")
    assert pd.Timestamp("2020-11-01") <= block["next execution"].max() <= pd.Timestamp("2020-12-05")
    # a later training start only shortens the inner training part
    shorter = development_fold(with_test, protocol, "2000-01-01")
    np.testing.assert_array_equal(shorter.inner_idx, a.inner_idx)
    assert len(shorter.inner_train_idx) < len(a.inner_train_idx)


def test_final_split_carries_inner_fields_and_legacy_does_not(calendar, protocol):
    full = _synthetic_calendar(protocol, protocol["data"]["test_end"])
    fold = final_split(full, protocol, final=True)
    _check_inner(fold, full, protocol)
    development = development_fold(full, protocol)
    np.testing.assert_array_equal(fold.train_idx, development.train_idx)
    np.testing.assert_array_equal(fold.inner_idx, development.inner_idx)
    np.testing.assert_array_equal(fold.inner_train_idx, development.inner_train_idx)
    assert len(fold.val_idx) > 0
    legacy = legacy_split(calendar, protocol)
    assert len(legacy.inner_idx) == len(legacy.inner_train_idx) == 0


def test_too_short_windows_are_refused(protocol):
    weeks = protocol["folds"]["inner_block_weeks"]
    embargo = protocol["folds"]["embargo_weeks"]
    dates = pd.bdate_range("2003-01-01", "2025-12-31")
    calendar = build_calendar(dates)
    # an outer training window shorter than inner block + embargo (+ the outer embargo) is refused
    with pytest.raises(ValueError, match="too short"):
        make_folds(calendar, protocol, "2005-06-01")
    ok = make_folds(calendar, protocol, calendar["execution"].iloc[0].date().isoformat())
    assert all(len(f.train_idx) > weeks + embargo for f in ok)
    with pytest.raises(ValueError, match="too short"):
        development_fold(calendar, {**protocol, "data": {**protocol["data"], "development_start": "2020-06-01",
                                                          "development_end": "2021-06-30"}})
    # non-contiguous training window
    from aif.folds import _inner
    with pytest.raises(ValueError, match="contiguous"):
        _inner(np.r_[np.arange(100), np.arange(101, 300)], protocol, "gap")
    with pytest.raises(ValueError, match="too short"):
        _inner(np.arange(weeks + embargo), protocol, "short")
    inner_train, inner = _inner(np.arange(weeks + embargo + 1), protocol, "exact")
    assert len(inner_train) == 1 and len(inner) == weeks
