"""Hand-checked post-hoc calculations; no learned-model fitting."""

import numpy as np
import pytest

from aatc.config import load_protocol
from aatc.evaluation.metrics import paired_estimands
from aatc.evaluation.posthoc import (
    case_moves,
    decomposition,
    fold_means,
    hac_attribution,
    intensity,
    placebo_intensities,
    replay,
)

pytestmark = pytest.mark.unit


def test_hac_hand_computed():
    # X'X=diag(4,4), beta=(2,3), residual=(1,-1,1,-1).
    # Scores=(1,-1),(-1,1),(1,1),(-1,-1).
    # lag 0 meat=diag(4,4); lag 1 Bartlett half yields diag(1,3).
    x = np.array([-1.0, -1.0, 1.0, 1.0])
    y = 2 + 3 * x + np.array([1.0, -1.0, 1.0, -1.0])
    zero = hac_attribution(y, x, 0, 52)
    assert zero == pytest.approx(
        dict(annualized_intercept=104, intercept_hac_se=26, slope=3, slope_hac_se=0.5)
    )
    one = hac_attribution(y, x, 1, 52)
    assert one["intercept_hac_se"] == pytest.approx(13)
    assert one["slope_hac_se"] == pytest.approx(np.sqrt(3) / 4)
    with pytest.raises(ValueError):
        hac_attribution(y, np.ones(4), 1, 52)


def test_fold_means_and_continuous_replay():
    a = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    fixed = fold_means(a, np.array([1, 1, 2], dtype=np.int64))
    np.testing.assert_array_equal(fixed, [[0.5, 0.5, 0], [0.5, 0.5, 0], [0, 0, 1]])
    q = np.tile(np.eye(4)[:3], (3, 1, 1))
    r = np.zeros((3, 4))
    # No first turnover; at fold change L1 turnover=2, so cost=.02.
    np.testing.assert_allclose(replay(fixed, q, r, 0.01), [0, 0, -0.02], atol=1e-12)


def test_metric_decomposition_telescope():
    static = np.array([0.01, -0.01, 0.02, 0.00])
    mean = static + 0.001
    learned = static + 0.002
    rf = np.zeros(4)
    out = decomposition(learned, mean, static, rf, 52, 0.5)
    # All variances equal: CEQ increment = 52 * .001; Sharpe increment = sqrt(52)*.001/std.
    for part in ("timing", "tilt"):
        assert out[f"{part}_delta_ceq"] == pytest.approx(0.052)
        assert out[f"{part}_delta_sharpe"] == pytest.approx(
            np.sqrt(52) * 0.001 / static.std(ddof=1)
        )
    total = paired_estimands(learned, rf, 52, 0.5) - paired_estimands(static, rf, 52, 0.5)
    assert out["timing_delta_sharpe"] + out["tilt_delta_sharpe"] == pytest.approx(total[0])


def test_intensity_and_placebo_determinism():
    anchors = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    alloc = np.array([[0.5, 0.5, 0.0], [0.0, 0.75, 0.25]])
    assert intensity(alloc, anchors) == pytest.approx(0.75)  # (1 + .5)/2
    config = load_protocol()
    p = config.evaluation.placebo.model_copy(update={"n": 3, "stationary_sd": 0.0})
    config = config.model_copy(
        update={"evaluation": config.evaluation.model_copy(update={"placebo": p})}
    )
    # All innovations zero: softmax-1/3=0, so projected anchors do not move.
    np.testing.assert_allclose(
        placebo_intensities([anchors[0], anchors[1]], [2, 3], config), 0, atol=1e-12
    )


def test_case_moves_hand_count():
    a = np.array([[0.0, 0.0, 1.0], [0.2, 0.0, 0.8], [0.1, 0.1, 0.8], [0.3, 0.1, 0.6]])
    assert case_moves(a) == pytest.approx(dict(c_to_a_moves=2, mean_A=0.15, mean_C=0.8))
