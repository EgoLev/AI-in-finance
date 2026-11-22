"""Independent hand arithmetic and registered inference invariants."""

import math

import numpy as np
import pytest

from aatc.config import load_protocol
from aatc.evaluation.inference import (
    ar1_innovations,
    bootstrap_pair,
    placebo_null,
    stationary_indices,
)
from aatc.evaluation.metrics import path_metrics

pytestmark = pytest.mark.unit


def test_hand_metrics():
    # Wealth 1 -> 1.2 -> .9 -> 1.1; sample return variance computed separately below.
    r = np.array([0.2, -0.25, 2 / 9])
    rf = np.array([0.01, 0.02, 0.03])
    stats = path_metrics(
        r,
        rf,
        np.array([0.0, 0.2, 0.4]),
        np.array([0.0, 0.001, 0.002]),
        annualization=52,
        lambda_=0.5,
        calendar_days=365.25,
    )
    excess = [0.19, -0.27, 2 / 9 - 0.03]
    mean = sum(excess) / 3
    excess_sd = math.sqrt(sum((x - mean) ** 2 for x in excess) / 2)
    rmean = sum(r) / 3
    variance = sum((x - rmean) ** 2 for x in r) / 2
    assert stats["sharpe"] == pytest.approx(mean / excess_sd * math.sqrt(52), abs=1e-9)
    assert stats["ceq"] == pytest.approx(52 * (rmean - 0.5 * variance), abs=1e-9)
    assert stats["sortino"] == pytest.approx(
        mean / math.sqrt(0.27**2 / 3) * math.sqrt(52), abs=1e-9
    )
    assert stats["cagr"] == pytest.approx(0.1, abs=1e-9)
    assert stats["max_drawdown"] == pytest.approx(0.25, abs=1e-9)
    assert stats["volatility"] == pytest.approx(math.sqrt(52 * variance), abs=1e-9)
    assert stats["mean_turnover"] == pytest.approx(0.2, abs=1e-9)
    assert stats["total_costs"] == pytest.approx(0.003, abs=1e-9)


def test_initial_loss_and_zero_dispersion(caplog):
    r = np.zeros(4)
    stats = path_metrics(r, r, r, r, annualization=52, lambda_=0.5, calendar_days=28)
    assert math.isnan(stats["sharpe"]) and math.isnan(stats["sortino"])
    assert "zero dispersion" in caplog.text
    stats = path_metrics(
        np.array([-0.2, 0.0]),
        np.zeros(2),
        np.zeros(2),
        np.zeros(2),
        annualization=52,
        lambda_=0.5,
        calendar_days=14,
    )
    assert stats["max_drawdown"] == pytest.approx(0.2)
    with pytest.raises(ValueError):
        path_metrics(r, r[:2], r, r, annualization=52, lambda_=0.5, calendar_days=28)


def test_stationary_blocks_and_identical_pairs():
    idx = stationary_indices(200, 1000, 8, 12345)
    np.testing.assert_array_equal(idx, stationary_indices(200, 1000, 8, 12345))
    # A restart can accidentally draw the natural next index; correct that probability.
    restart_rate = np.mean(idx[:, 1:] != (idx[:, :-1] + 1) % 200) / (1 - 1 / 200)
    assert 1 / restart_rate == pytest.approx(8, rel=0.025)
    r = np.random.default_rng(2).normal(0, 0.01, 80)
    ci, draws = bootstrap_pair(r, r.copy(), r / 10, load_protocol(), 8)
    np.testing.assert_array_equal(ci, np.zeros((2, 2)))
    np.testing.assert_array_equal(draws, np.zeros((5000, 2)))
    with pytest.raises(ValueError):
        stationary_indices(1, 100, 8, 0)


def test_placebo_stationarity_reproducibility_and_map():
    config = load_protocol()
    p = config.evaluation.placebo.model_copy(update={"n": 30})
    config = config.model_copy(
        update={"evaluation": config.evaluation.model_copy(update={"placebo": p})}
    )
    u = ar1_innovations(1000, config, np.random.default_rng(4))
    assert u.std() == pytest.approx(0.5, abs=0.015)
    assert np.corrcoef(u[:, :-1].ravel(), u[:, 1:].ravel())[0, 1] == pytest.approx(0.9, abs=0.01)
    Q = np.tile(np.eye(3, 4), (30, 1, 1))
    R = np.random.default_rng(4).normal(0, 0.01, (30, 4))
    anchors = [np.array([0.8, 0.1, 0.1]), np.array([0.1, 0.2, 0.7])]
    args = (anchors, [Q[:15], Q[15:]], R, np.zeros(30), config)
    actual = placebo_null(*args)
    np.testing.assert_array_equal(actual, placebo_null(*args))
    # With epsilon zero every placebo reduces to the known, continuous anchor path.
    config = config.model_copy(
        update={
            "models": config.models.model_copy(
                update={"residual": config.models.residual.model_copy(update={"epsilon": 0.0})}
            )
        }
    )
    null = placebo_null(anchors, [Q[:15], Q[15:]], R, np.zeros(30), config)
    np.testing.assert_array_equal(null, np.tile(null[0], (30, 1)))
