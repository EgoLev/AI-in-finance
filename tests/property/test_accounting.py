"""Frozen randomized differential/accounting and schedule invariants."""

import numpy as np
import pandas as pd
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from reference.loop_simulator import loop_simulate
from reference.share_simulator import share_simulate

from aatc.portfolio.simulator import combine, simulate
from aatc.schedule import build_schedule

pytestmark = pytest.mark.property


@st.composite
def paths(draw):
    n = draw(st.integers(1, 40))
    rng = np.random.default_rng(draw(st.integers(0, 2**32 - 1)))
    p = rng.dirichlet(np.ones(4), n)
    returns = rng.uniform(-0.25, 0.30, (n, 4))
    kappa = draw(st.floats(0, 0.01, allow_nan=False, allow_infinity=False))
    return p, returns, kappa


@given(paths())
@settings(max_examples=35, deadline=None, derandomize=True)
def test_references_agree(path):
    p, returns, kappa = path
    loop, shares = loop_simulate(p, returns, kappa), share_simulate(p, returns, kappa)
    for key in loop:
        np.testing.assert_allclose(loop[key], shares[key], atol=1e-12, rtol=0)


@given(paths())
@settings(max_examples=35, deadline=None, derandomize=True)
def test_differential_loop_and_shares(path):
    p, returns, kappa = path
    result = simulate(torch.tensor(p), torch.tensor(returns), kappa)
    for reference in [loop_simulate(p, returns, kappa), share_simulate(p, returns, kappa)]:
        for key, expected in reference.items():
            np.testing.assert_allclose(getattr(result, key).detach(), expected, atol=1e-12, rtol=0)


@given(paths())
@settings(max_examples=35, deadline=None, derandomize=True)
def test_cost_monotonic(path):
    p, returns, _ = path
    wealth = [
        simulate(torch.tensor(p), torch.tensor(returns), kappa).wealth[-1].item()
        for kappa in [0.0, 0.0002, 0.001]
    ]
    assert wealth[0] >= wealth[1] >= wealth[2]


@given(st.integers(0, 2**32 - 1))
@settings(max_examples=25, deadline=None, derandomize=True)
def test_weights_valid(seed):
    rng = np.random.default_rng(seed)
    alloc = torch.tensor(rng.dirichlet(np.ones(3), 20))
    Q = torch.tensor(rng.dirichlet(np.ones(4), (20, 3)))
    p = combine(alloc, Q)
    assert p.dtype == torch.float64 and p.shape == (20, 4)
    assert (p >= 0).all()
    torch.testing.assert_close(p.sum(1), torch.ones(20, dtype=torch.float64), atol=1e-12, rtol=0)


@given(st.integers(0, 4), st.integers(0, 100))
@settings(max_examples=30, deadline=None, derandomize=True)
def test_schedule_invariants(weekday, seed):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2019-12-20", "2021-01-15")
    calendar = dates[rng.random(len(dates)) > 0.1]
    schedule = build_schedule(calendar, weekday)
    decisions = pd.DatetimeIndex(schedule["decision"])
    assert decisions.is_monotonic_increasing and decisions.is_unique
    assert decisions.isin(calendar).all()
    assert (decisions.weekday <= weekday).all()
    assert len(decisions.to_period("W")) == len(set(decisions.to_period("W")))
    for row in schedule.itertuples():
        if pd.notna(row.execution):
            assert row.execution == calendar[calendar.get_loc(row.decision) + 1]
    valid = schedule.loc[schedule["evaluable"]]
    assert (valid["exit"] > valid["execution"]).all()
