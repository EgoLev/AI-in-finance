"""Dev calibration cannot use future rows in normalization, static fitting or training."""

import pandas as pd
import pytest
import torch
from conftest import poison_after

from aatc.config import load_protocol
from aatc.data.view import MarketData
from aatc.evaluation.calibration import prepare_calibration

pytestmark = [pytest.mark.leakage, pytest.mark.slow]


def test_calibration_dev_and_train_boundaries(synthetic_market):
    config = load_protocol()
    config = config.model_copy(
        update={
            "training": config.training.model_copy(
                update={
                    "static_optimal": config.training.static_optimal.model_copy(update={"steps": 3})
                }
            )
        }
    )
    original = synthetic_market(0)
    future_dates = pd.bdate_range("2013-01-01", periods=20)
    frames = {}
    for ticker in original.tickers:
        frame = original.frame(ticker)
        extra = frame.iloc[-20:].copy()
        extra.index = future_dates
        frames[ticker] = pd.concat([frame, extra])
    market = MarketData(frames)
    clean = prepare_calibration(market, config, 0.5)
    future = prepare_calibration(poison_after(market, config.calibration.dev_end, 11), config, 0.5)
    for left, right in zip(
        (*clean.train, *clean.validation, clean.b_star),
        (*future.train, *future.validation, future.b_star),
        strict=True,
    ):
        torch.testing.assert_close(left, right, atol=0, rtol=0)
    assert clean.metadata == future.metadata
    poisoned = prepare_calibration(
        poison_after(market, config.calibration.dev_train_end, 12), config, 0.5
    )
    for left, right in zip(
        (*clean.train, clean.b_star), (*poisoned.train, poisoned.b_star), strict=True
    ):
        torch.testing.assert_close(left, right, atol=0, rtol=0)
    assert clean.metadata["normalizer_mean"] == poisoned.metadata["normalizer_mean"]
    assert clean.metadata["normalizer_std"] == poisoned.metadata["normalizer_std"]
    assert not torch.equal(clean.validation[0], poisoned.validation[0])
    assert clean.metadata["train_last_exit"] <= "2010-12-31"
    assert all("2011-01-01" <= d <= "2012-12-31" for d in clean.metadata["validation_decisions"])
    assert clean.metadata["validation_last_exit"] <= "2012-12-31"
