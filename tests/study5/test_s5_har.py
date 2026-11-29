import numpy as np
import pytest

from aatc.study5.har import (
    ewma_variance,
    fit_har,
    har_terms,
    har_variance,
    realised_variance,
    weekly_ewma_forecast,
)

pytestmark = pytest.mark.unit


def test_fit_and_missing():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(1000, 2, 3))
    y = 1 + x @ np.array([0.2, -0.3, 0.4]) + rng.normal(scale=0.01, size=(1000, 2))
    active = np.ones(y.shape, dtype=bool)
    active[1:, 1] = False
    model = fit_har(y, x, active, 0.01, 2)
    np.testing.assert_allclose(model.beta, [1, 0.2, -0.3, 0.4], atol=0.002)
    assert model.industry_intercept[1] == 0
    residual = y[active] - np.column_stack((np.ones(active.sum()), x[active])) @ model.beta
    np.testing.assert_allclose(
        model.smearing, np.exp(residual - model.industry_intercept[np.nonzero(active)[1]]).mean()
    )
    y[~active] = np.nan
    x[~active] = np.nan
    other = fit_har(y, x, active, 0.01, 2)
    np.testing.assert_array_equal(model.beta, other.beta)
    y[0, 0] = np.nan
    with pytest.raises(ValueError):
        fit_har(y, x, active, 0.01, 2)


def test_causal_forecasts():
    returns = np.array([[np.nan], [1.0], [2.0], [np.nan], [0.0], [3.0]])
    s2 = ewma_variance(returns, 0.5)
    np.testing.assert_allclose(s2[:, 0], [np.nan, 1, 2.5, 2.5, 1.25, 5.125], equal_nan=True)
    changed = returns.copy()
    changed[4:] = 100
    np.testing.assert_array_equal(s2[:4], ewma_variance(changed, 0.5)[:4])
    np.testing.assert_allclose(
        weekly_ewma_forecast(s2, np.array([1, 2]), 2, 5)[:, 0], [np.nan, 12.5], equal_nan=True
    )
    terms = har_terms(returns, np.array([2]), (1, 2), 0.1)
    np.testing.assert_allclose(terms[0, 0], np.log([4, 2.5]))
    np.testing.assert_array_equal(terms, har_terms(changed, np.array([2]), (1, 2), 0.1))
    assert np.isfinite(har_terms(np.zeros((2, 1)), np.array([1]), (2,), 0.1)).all()
    rv, missing = realised_variance(returns, np.array([1]), np.array([5]), 5, 0.1)
    np.testing.assert_allclose(rv, [[(4 + 9) * 5 / 4]])
    np.testing.assert_array_equal(missing, [[1]])


def test_forecast_floor():
    from aatc.study5.har import HarModel

    model = HarModel(np.array([0.0, 1.0, 0.0, 0.0]), np.array([0.0, -10.0]), 2.0, 0.1)
    np.testing.assert_allclose(har_variance(model, np.zeros((1, 2, 3))), [[2.0, 0.1]])
