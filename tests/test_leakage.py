"""Signals and scores available at each weekly close (notebook cells 4, 27 and 31)."""

import numpy as np
import pandas as pd
import pytest
import torch

from aif.data import Standardizer, build_calendar, build_dataset, cross_sectional_norm
from aif.models import LinearScore, MLP
from aif.train import predict_weights, standardise_split


@pytest.mark.parametrize("mode", ["none", "rank", "zscore"])
def test_future_perturbation(mode):
    rng = np.random.default_rng(21)
    daily = pd.DataFrame(rng.normal(0, 0.01, (90, 5)), index=pd.bdate_range("2001-01-01", periods=90))
    calendar = build_calendar(daily.index)
    t = calendar["signal"].iloc[len(calendar) // 2]
    changed = daily.copy()
    future = daily.index > t
    changed.loc[future] = rng.normal(0.05, 0.08, (future.sum(), daily.shape[1]))
    spec = {"momentum": [2, 3], "vol": [2], "market_state": [3], "cross_sectional_norm": mode}
    original, altered = (build_dataset(frame, calendar, spec) for frame in (daily, changed))
    past = calendar["signal"] <= t
    np.testing.assert_array_equal(original.X[past], altered.X[past])
    assert not np.array_equal(original.growth[past], altered.growth[past])
    assert not np.array_equal(original.X[~past], altered.X[~past])

    available = past & original.mask.any(axis=1)
    features = original.X.shape[-1]
    linear = LinearScore(features)
    mlp = MLP(features, 4, 1, "tanh", 0, seed=42)
    with torch.no_grad():
        linear.linear.weight.fill_(1)
        mlp.output.weight.fill_(0.5)  # Exercise a nonconstant policy.
    for model in (linear, mlp):
        a, b = [predict_weights(model, ds.X[available], ds.mask[available]) for ds in (original, altered)]
        np.testing.assert_array_equal(a, b)
        assert np.ptp(a, axis=1).max() > 0

    train, val = original.slice(available.to_numpy()), original.slice((~past).to_numpy())
    unchanged, transformed = standardise_split(train, val)
    retrain, reval = altered.slice(available.to_numpy()), altered.slice((~past).to_numpy())
    refit = Standardizer().fit(retrain.X, retrain.mask)
    scaler = Standardizer().fit(train.X, train.mask)
    np.testing.assert_array_equal(refit.mean, scaler.mean)
    np.testing.assert_array_equal(refit.std, scaler.std)
    np.testing.assert_array_equal(unchanged, standardise_split(retrain, reval)[0])
    np.testing.assert_array_equal(transformed, (val.X - train.X[train.mask].mean(axis=0))
                                  / train.X[train.mask].std(axis=0).clip(min=1e-12))


def test_feature_values_and_masked_normalization():
    rng = np.random.default_rng(12)
    dates = pd.bdate_range("2001-01-01", periods=45).delete(18)
    daily = pd.DataFrame(rng.normal(0, 0.02, (len(dates), 3)), index=dates)
    cal = build_calendar(dates)
    ds = build_dataset(daily, cal, {"momentum": [2], "vol": [2], "market_state": [2]})
    for i in range(1, len(cal)):
        window = daily.loc[(cal.index[i] - 1).start_time:cal["signal"].iloc[i]]
        market = window.mean(axis=1)
        expected = [(1 + window).prod() - 1, window.std(), market.std(), (1 + market).prod() - 1]
        for j, x in enumerate(expected):
            np.testing.assert_allclose(ds.X[i, :, j], x, rtol=0, atol=1e-14)
    sample = np.array([[2., -99., 4.]])
    mask = np.array([[True, False, True]])
    np.testing.assert_array_equal(cross_sectional_norm(sample, mask, "rank"), [[0.5, 0, 1]])
    np.testing.assert_array_equal(cross_sectional_norm(sample, mask, "zscore"), [[-1, 0, 1]])
