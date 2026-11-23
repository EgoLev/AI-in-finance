"""Hand-computed synthetic checks for the post-hoc 2B robust static anchors (no real data read)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.unit

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/study2_posthoc/robust_static.py"


def load():
    spec = importlib.util.spec_from_file_location("study2_robust_static", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_sleeve_returns_dot_product():
    rs = load()
    q = np.array([[[1.0, 0, 0, 0], [0.5, 0.5, 0, 0], [0, 0, 0.25, 0.75]]])
    r = np.array([[0.02, -0.01, 0.04, 0.0]])
    # A = 0.02; B = 0.5*0.02 + 0.5*(-0.01) = 0.005; C = 0.25*0.04 = 0.01.
    assert rs.sleeve_returns(q, r) == pytest.approx(np.array([[0.02, 0.005, 0.01]]), abs=1e-15)
    with pytest.raises(ValueError):
        rs.sleeve_returns(q, r[:, :3])


def test_ledoit_wolf_hand_computed():
    rs = load()
    x = np.array([[1.0, 0], [-1, 0], [0, 2], [0, -2]])
    # Mean zero; S = X'X/4 = diag(0.5, 2); m = 1.25; d2 = 0.75^2 * 2 = 1.125.
    # Each ||x x' - S||^2 = 0.5^2 + 2^2 = 4.25; b2_bar = 4 * 4.25 / 16 = 1.0625 (< d2).
    # delta = 1.0625 / 1.125 = 17/18; shrunk = delta*1.25*I + (1 - delta)*S.
    shrunk, delta, sample = rs.ledoit_wolf(x)
    assert sample == pytest.approx(np.diag([0.5, 2.0]), abs=1e-15)
    assert delta == pytest.approx(17 / 18, abs=1e-15)
    assert shrunk == pytest.approx(np.diag([21.75 / 18, 23.25 / 18]), abs=1e-15)


def test_ledoit_wolf_demeans_and_clips_intensity():
    rs = load()
    # Shifted copy of (1,1),(-1,-1): S = [[1,1],[1,1]], m = 1, d2 = 2; each x x' = S -> delta 0.
    shrunk, delta, _ = rs.ledoit_wolf(np.array([[4.0, 6.0], [2.0, 4.0]]))
    assert delta == 0.0
    assert shrunk == pytest.approx(np.ones((2, 2)), abs=1e-15)
    # S already equals the target (d2 = 0): (1,0),(-1,0),(0,1),(0,-1) has S = 0.5 I -> delta 1.
    shrunk, delta, _ = rs.ledoit_wolf(np.array([[1.0, 0], [-1, 0], [0, 1], [0, -1]]))
    assert delta == 1.0
    assert shrunk == pytest.approx(0.5 * np.eye(2), abs=1e-15)
    # Clipping b2_bar > d2: (1,0),(-1,0),(0,1.1),(0,-1.1): S = diag(.5, .605), m = .5525,
    # d2 = 2 * .0525^2 = .0055125; each ||xx'-S||^2 = .25 + .366025 -> b2_bar = .15400625.
    shrunk, delta, _ = rs.ledoit_wolf(np.array([[1.0, 0], [-1, 0], [0, 1.1], [0, -1.1]]))
    assert delta == 1.0
    assert shrunk == pytest.approx(0.5525 * np.eye(2), abs=1e-15)
    # (3,0),(-3,0),(0,0),(0,0): S = diag(4.5, 0), m = 2.25, d2 = 2 * 2.25^2 = 10.125;
    # every ||xx'-S||^2 = 4.5^2 = 20.25 -> b2_bar = 81/16 = 5.0625 -> delta = 0.5.
    _, delta, _ = rs.ledoit_wolf(np.array([[3.0, 0], [-3, 0], [0, 0], [0, 0]]))
    assert delta == pytest.approx(0.5, abs=1e-15)


def test_min_variance_interior_and_boundary():
    rs = load()
    # Diagonal: w proportional to 1/variance = (1, 1/2, 1/4) / 1.75.
    w = rs.min_variance_simplex(np.diag([1.0, 2.0, 4.0]))
    assert w == pytest.approx(np.array([4 / 7, 2 / 7, 1 / 7]), abs=1e-15)
    # Unconstrained solution shorts asset 2; best feasible support is {1,3}: (0.5, 0, 0.5),
    # variance 0.5 < edge {2,3} (0.2, 0.8) variance 0.8 < vertices (1, 4, 1).
    cov = np.array([[1.0, 1.5, 0], [1.5, 4, 0], [0, 0, 1]])
    assert rs.min_variance_simplex(cov) == pytest.approx(np.array([0.5, 0, 0.5]), abs=1e-15)
    # Vertex: asset 1 has variance 0.01 and covariance 0.05 with the others, so every
    # two-asset support shorts it (infeasible) except {2,3} (variance 0.525); KKT holds at e1.
    cov = np.array([[0.01, 0.05, 0.05], [0.05, 1, 0.05], [0.05, 0.05, 1]])
    assert rs.min_variance_simplex(cov) == pytest.approx(np.array([1.0, 0, 0]), abs=1e-15)
    with pytest.raises(ValueError):
        rs.min_variance_simplex(np.array([[1.0, 1], [1, 1]]))


def test_inverse_volatility_and_equal_weight():
    rs = load()
    s = np.array([[1.0, 2, 0.5], [-1, -2, -0.5]])
    # Sample std (ddof=1): sqrt(2), 2*sqrt(2), 0.5*sqrt(2) -> inverse 1 : 0.5 : 2 -> / 3.5.
    assert rs.inverse_volatility(s) == pytest.approx(np.array([2, 1, 4]) / 7, abs=1e-15)
    assert rs.equal_weight(3) == pytest.approx(np.full(3, 1 / 3), abs=0)
    with pytest.raises(ValueError):
        rs.inverse_volatility(np.ones((3, 3)))


def fake_fit(q, r):
    """Deterministic stand-in for fit_static: normalized mean sleeve return magnitudes."""
    s = np.abs(np.einsum("tki,ti->tk", q, r)).mean(0) + 1
    return s / s.sum()


def test_michaud_mean_order_and_worker_independence():
    rs = load()
    rng = np.random.default_rng(0)
    q = rng.random((6, 3, 4))
    r = rng.normal(size=(6, 4))
    idx = np.array([[0, 1, 2, 3, 4, 5], [5, 5, 0, 1, 2, 3], [2, 3, 4, 5, 0, 1]])
    expected = np.mean([fake_fit(q[i], r[i]) for i in idx], axis=0)
    one, each = rs.michaud_mean(q, r, idx, fake_fit, workers=1, chunk=2, backend="threading")
    two, _ = rs.michaud_mean(q, r, idx, fake_fit, workers=2, chunk=1, backend="threading")
    assert each.shape == (3, 3)
    assert np.array_equal(one, expected) and np.array_equal(one, two)


def test_projection():
    rs = load()
    # 20 s per fit, 14 folds x 500 = 7000 fits, 10 workers -> 14000 s.
    assert rs.project_seconds(20.0, 7000, 10) == 14000.0
    with pytest.raises(ValueError):
        rs.project_seconds(1.0, 1, 0)
