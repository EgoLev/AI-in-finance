"""Weight validity, waterfill ordering and deterministic tie handling over random signals."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aatc.config import load_protocol
from aatc.strategies.sleeves import weights_from_signals

pytestmark = pytest.mark.property


@given(st.integers(0, 2**32 - 1))
@settings(max_examples=50, deadline=None, derandomize=True)
def test_strategy_invariants(seed):
    rng = np.random.default_rng(seed)
    mom, vol = rng.normal(size=4), np.exp(rng.normal(size=4))
    config = load_protocol()
    Q = weights_from_signals(mom, vol, config)
    assert (Q >= 0).all()
    np.testing.assert_allclose(Q.sum(1), 1, atol=1e-12, rtol=0)
    assert (Q[:2, :3] <= config.sleeves.cap + 1e-12).all()
    order = np.argsort(1 / vol[:3])
    assert (np.diff(Q[1, order]) >= -1e-12).all()
    np.testing.assert_array_equal(Q, weights_from_signals(mom, vol, config))
