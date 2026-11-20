"""Additional input rejection tests; the independent T02 judges remain frozen."""

import pandas as pd
import pytest
import torch

from aatc.portfolio.simulator import combine, simulate
from aatc.schedule import build_schedule

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "case", ["float32", "nan", "sum", "shape", "empty", "returns", "loss", "kappa", "eps", "fees"]
)
def test_invalid_simulator_input(case):
    p = torch.full((2, 4), 0.25, dtype=torch.float64)
    R = torch.zeros_like(p)
    kappa, eps = 0.0, None
    if case == "float32":
        p = p.float()
    elif case == "nan":
        p[0, 0] = float("nan")
    elif case == "sum":
        p *= 2
    elif case == "shape":
        R = R[:1]
    elif case == "empty":
        p, R = p[:0], R[:0]
    elif case == "returns":
        R = R.float()
    elif case == "loss":
        R[0, 0] = -1.0
    elif case == "kappa":
        kappa = -1.0
    elif case == "eps":
        eps = 0.0
    else:
        p[0] = torch.tensor([1.0, 0.0, 0.0, 0.0])
        p[1] = torch.tensor([0.0, 1.0, 0.0, 0.0])
        kappa = 1.0
    with pytest.raises(ValueError):
        simulate(p, R, kappa, smooth_eps=eps)


def test_combination_shape_and_calendar_validation():
    a = torch.full((2, 3), 1 / 3, dtype=torch.float64)
    Q = torch.full((1, 3, 4), 0.25, dtype=torch.float64)
    with pytest.raises(ValueError, match="dimensions"):
        combine(a, Q)
    with pytest.raises(ValueError, match="shape"):
        combine(a[:, :2], Q)
    with pytest.raises(ValueError, match="calendar"):
        build_schedule(pd.bdate_range("2020-01-01", periods=5)[::-1], 4)
