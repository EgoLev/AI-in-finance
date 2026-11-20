"""Protocol worked examples and degenerate/tied fixed-sleeve signals."""

import numpy as np
import pandas as pd
import pytest

from aatc.config import load_protocol
from aatc.schedule import build_schedule
from aatc.strategies.sleeves import a_equals_b, ready_schedule, sleeve_tensor, weights_from_signals

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "momentum,vol,expected",
    [
        ([0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 1.0]),
        ([1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0], [0.6, 0.0, 0.0, 0.4]),
        ([1.0, 1.0, 0.0, 0.0], [5.0, 1.25, 1.0, 1.0], [0.2, 0.6, 0.0, 0.2]),
        ([1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 1.0, 1.0], [1 / 3, 1 / 3, 1 / 3, 0.0]),
    ],
)
def test_a_worked_examples(momentum, vol, expected):
    Q = weights_from_signals(np.array(momentum), np.array(vol), load_protocol())
    np.testing.assert_allclose(Q[0], expected, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(Q[2], [1.0, 0.0, 0.0, 0.0])


def test_b_waterfill_worked_example():
    Q = weights_from_signals(
        np.ones(4), np.array([1 / 0.7, 1 / 0.2, 1 / 0.1, 1.0]), load_protocol()
    )
    np.testing.assert_allclose(Q[1], [0.6, 0.4 * 2 / 3, 0.4 / 3, 0.0], atol=1e-12, rtol=0)


def test_a_equals_b_diagnostic():
    config = load_protocol()
    cases = [
        ([1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 1.0, 1.0]),
        ([1.0, 1.0, 1.0, 0.0], [0.1, 1.0, 1.0, 1.0]),
        ([1.0, 0.0, 1.0, 0.0], [1.0, 1.0, 1.0, 1.0]),
    ]
    Q = np.stack([weights_from_signals(np.array(mom), np.array(vol), config) for mom, vol in cases])
    np.testing.assert_array_equal(a_equals_b(Q), [True, False, False])


def test_nonnegative_cash_randomized():
    rng = np.random.default_rng(10)
    config = load_protocol()
    for _ in range(100):
        volatility = rng.uniform(0.8, 1.2, 4)
        Q = weights_from_signals(np.array([1.0, 1.0, 1.0, 0.0]), volatility, config)
        assert Q[0, 3] >= 0
        np.testing.assert_allclose(Q.sum(1), 1, atol=1e-12, rtol=0)


def test_inverse_vol_roundoff_no_negative_cash():
    # Regression: normalized active weights summed to 1 + one ulp for this case.
    rng = np.random.default_rng(86749)
    mom, vol = rng.normal(size=4), np.exp(rng.normal(size=4))
    Q = weights_from_signals(mom, vol, load_protocol())
    assert Q[0, 3] >= 0
    np.testing.assert_allclose(Q.sum(1), 1, atol=1e-12, rtol=0)


def test_invalid_volatility_rejected():
    with pytest.raises(ValueError, match="volatility"):
        weights_from_signals(np.ones(4), np.array([0.0, 1.0, 1.0, 1.0]), load_protocol())


def test_warmup_schedule_and_empty_tensor(synthetic_market):
    market, config = synthetic_market(0), load_protocol()
    ready = ready_schedule(market, build_schedule(market.calendar, 4), config)
    assert ready["evaluable"].all()
    assert (market.calendar.searchsorted(ready["decision"]) >= config.sleeves.momentum_window).all()
    assert sleeve_tensor(market, pd.DatetimeIndex([]), config).shape == (0, 3, 4)
    with pytest.raises(ValueError, match="ASSETS"):
        weights_from_signals(np.ones(3), np.ones(4), config)
