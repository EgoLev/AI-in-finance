import math

import numpy as np
import pytest

from aatc.study5 import inference as inf

pytestmark = pytest.mark.unit


def test_metrics_and_paired_draws():
    r = np.array([[0.0, 1.0, 2.0], [1.0, 2.0, 3.0]])
    np.testing.assert_allclose(inf.ceq_np(r, 0.5, 2), [1, 3], atol=1e-12)
    np.testing.assert_allclose(inf.sharpe_np(r, np.zeros(3), 4), [2, 4], atol=1e-12)
    idx = np.array([[0, 1, 2], [2, 1, 0]])
    np.testing.assert_allclose(
        inf.paired_ceq_delta_draws(r[1], r[0], idx, 0.5, 2), [2, 2], atol=1e-12
    )
    assert inf.r2_oos_log_variance(
        np.array([1.0, 2.0]), np.array([1.0, 1.0]), np.array([0.0, 0.0])
    ) == pytest.approx(0.8)


def test_pvalues_holm_and_slope():
    assert inf.percentile_p_le(np.array([1.0, 2.0, 3.0])) == 0.25
    assert inf.percentile_p_ge(np.array([-1.0, -2.0, -3.0])) == 0.25
    assert inf.percentile_p_ge(np.array([0.0, 1.0])) == 1
    assert inf.holm([0.01, 0.04, 0.03, 0.002]) == pytest.approx([0.03, 0.06, 0.06, 0.008])
    assert inf.holm_with_untestable([0.01, 0.001, 0.03], [True, False, True]) == pytest.approx(
        [0.03, 1, 0.06]
    )
    x = np.array([1.0, 2.0, 4.0])
    assert inf.yearly_slope(3 * x + 2, x) == pytest.approx(3)


@pytest.mark.parametrize("fn", [inf.percentile_p_le, inf.percentile_p_ge])
@pytest.mark.parametrize(
    "bad",
    [
        np.array([], dtype=np.float64),
        np.array([1.0, np.nan]),
        np.array([1.0, np.inf]),
        np.array([-np.inf, 0.0]),
    ],
)
def test_percentile_p_rejects_empty_or_non_finite_draws(fn, bad):
    with pytest.raises(ValueError, match="bootstrap draws"):
        fn(bad)


def test_learning_curve_and_paired_year_bootstrap(monkeypatch):
    years = np.array([2000] * 4 + [2001] * 4)
    x = np.array([[1.0, 2.0, 3.0], [1.0, 2.0, 4.0]])
    base = np.array([0.01, 0.02, -0.01, 0.03, -0.02, 0.01, 0.04, 0.02])
    returns = np.stack([base, base + 0.01, base + 0.02])
    benchmark = base.copy()
    statistic = inf.learning_curve_statistic(years, returns, benchmark, x, 2, 52)
    assert statistic < 0
    assert inf.learning_curve_statistic(years, returns[::-1], benchmark, x, 2, 52) > 0
    original = inf.bootstrap_indices
    calls = []

    def checked(periods, draws, mean_block, seed):
        indices = original(periods, draws, mean_block, seed)
        assert periods == 4 and indices.min() >= 0 and indices.max() < periods
        calls.append((seed, indices.copy()))
        return indices

    monkeypatch.setattr(inf, "bootstrap_indices", checked)
    actual, samples = inf.learning_curve_bootstrap(years, returns, benchmark, x, 20, 2, 7, 2, 52)
    assert actual == pytest.approx(statistic)
    assert [c[0] for c in calls] == [2007, 2008]
    expected = []
    for draw in range(20):
        slopes = []
        for i, year in enumerate([2000, 2001]):
            indices = calls[i][1][draw]
            sub = returns[:, years == year][:, indices]
            bench = benchmark[years == year][indices]
            delta = -inf.ceq_np(sub, 2, 52) + inf.ceq_np(bench, 2, 52)
            slopes.append(inf.yearly_slope(delta, x[i]))
        expected.append(np.mean(slopes))
    np.testing.assert_allclose(samples, expected, atol=1e-12)
    _, repeat = inf.learning_curve_bootstrap(years, returns, benchmark, x, 20, 2, 7, 2, 52)
    np.testing.assert_array_equal(samples, repeat)
    np.testing.assert_array_equal(original(8, 4, 2, 5), original(8, 4, 2, 5))


def test_dm_direction_and_zero_se():
    result = inf.dm_one_sided(np.array([1.0, 2.0, 1.0, 2.0, 1.0, 2.0]), 0)
    assert result["mean"] == pytest.approx(1.5)
    assert result["p"] < 0.01 and result["t"] > 0
    zero = inf.dm_one_sided(np.ones(4), 0, 0.9)
    assert zero["hac_se"] == 0 and math.isnan(zero["t"]) and zero["p"] == 0.9
