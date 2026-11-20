"""Fold-boundary purge and train-only normalization/static anchor under future poisoning."""

import pandas as pd
import pytest
import torch
from conftest import poison_after

from aatc import walkforward as wf
from aatc.config import load_protocol
from aatc.models.static import fit_static

pytestmark = [pytest.mark.leakage, pytest.mark.slow]


def test_fold_purge_and_training_future_poisoning():
    config = wf.mini_design(load_protocol())
    market = wf.synthetic_market(config)
    original = wf.prepare_fold(wf.prepare_market(market, config), config, 2013)
    poisoned = wf.prepare_fold(
        wf.prepare_market(poison_after(market, "2012-12-31", 3), config), config, 2013
    )
    assert original.train_schedule["exit"].max() <= pd.Timestamp("2012-12-31")
    assert (original.test_schedule["execution"].dt.year == 2013).all()
    assert set(original.train_schedule["decision"]).isdisjoint(original.test_schedule["decision"])
    assert (original.test_schedule["exit"].dt.year == 2014).any()
    for a, b in zip(original.train, poisoned.train, strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    pd.testing.assert_series_equal(original.normalizer.mean, poisoned.normalizer.mean)
    pd.testing.assert_series_equal(original.normalizer.std, poisoned.normalizer.std)
    before = fit_static(*original.train[1:], config, 0.5)
    after = fit_static(*poisoned.train[1:], config, 0.5)
    torch.testing.assert_close(before, after, atol=0, rtol=0)
