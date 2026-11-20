"""Frozen feature-family arithmetic, shadow timing, window completeness and scaling judges."""

import math
import statistics

import numpy as np
import pandas as pd
import pytest

from aatc import ASSETS
from aatc.config import load_protocol
from aatc.data.view import MarketData
from aatc.features.daily import daily_features, shadow_returns
from aatc.features.normalizer import Normalizer
from aatc.features.sequences import build_inputs

pytestmark = pytest.mark.unit


def small_config():
    config = load_protocol()
    return config.model_copy(
        update={
            "sleeves": config.sleeves.model_copy(update={"momentum_window": 4, "vol_window": 3}),
            "features": config.features.model_copy(
                update={
                    "lookback_days": 3,
                    "mom_windows": (2, 3, 4),
                    "vol_windows": (2, 3),
                    "corr_window": 3,
                    "rel_window": 3,
                    "shadow_mom_window": 3,
                    "shadow_dd_window": 4,
                }
            ),
        }
    )


def known_market():
    calendar = pd.bdate_range("2020-01-06", periods=50)
    base = np.resize(np.array([0.01, 0.02, -0.01, 0.03, 0.005, -0.02, 0.04]), 49)
    logs = [base, base / 2, -base, base / 10]
    frames = {}
    for ticker, returns in zip(ASSETS, logs, strict=True):
        close = 100 * np.exp(np.r_[0.0, np.cumsum(returns)])
        frames[ticker] = pd.DataFrame(
            {"Open": close, "Close": close, "Dividends": 0.0}, index=calendar
        )
    return MarketData(frames), logs


def test_each_asset_feature_hand_values():
    market, logs = known_market()
    config = small_config()
    features = daily_features(market, config)
    t = 20
    for ticker, returns in zip(ASSETS, logs, strict=True):
        row = features.iloc[t]
        assert row[f"{ticker}_r1"] == pytest.approx(returns[t - 1], abs=1e-12)
        for window in config.features.mom_windows:
            assert row[f"{ticker}_mom{window}"] == pytest.approx(
                sum(returns[t - window : t]), abs=1e-12
            )
        for window in config.features.vol_windows:
            expected = statistics.stdev(returns[t - window : t]) * math.sqrt(
                config.features.annualize_daily
            )
            assert row[f"{ticker}_vol{window}"] == pytest.approx(expected, abs=1e-12)
    assert features.iloc[0].isna().any()
    assert features.shape == (50, 35)


def test_cross_asset_hand_values():
    market, logs = known_market()
    features = daily_features(market, small_config())
    row = features.iloc[20]
    assert row["corr3_SPY_IEF"] == pytest.approx(1.0, abs=1e-12)
    assert row["corr3_SPY_GLD"] == pytest.approx(-1.0, abs=1e-12)
    assert row["corr3_IEF_GLD"] == pytest.approx(-1.0, abs=1e-12)
    spy = sum(logs[0][17:20])
    assert row["rel3_SPY_IEF"] == pytest.approx(spy / 2, abs=1e-12)
    assert row["rel3_SPY_GLD"] == pytest.approx(2 * spy, abs=1e-12)


def test_shadow_return_strict_prior_decision():
    dates = pd.bdate_range("2020-01-06", periods=5)
    daily = pd.DataFrame([[0.1, 0.2, 0.3, 0.4]] * 5, index=dates, columns=ASSETS)
    Q = np.zeros((2, 3, 4))
    Q[0, :, 0] = 1.0
    Q[1, :, 1] = 1.0
    shadow = shadow_returns(daily, dates[[0, 2]], Q)
    assert shadow.iloc[0].isna().all()
    # At the second decision close the old target still supplies that day's shadow return.
    np.testing.assert_allclose(
        shadow.iloc[1:].to_numpy(), [[0.1] * 3, [0.1] * 3, [0.2] * 3, [0.2] * 3], atol=1e-12, rtol=0
    )


def test_shadow_feature_values():
    market, logs = known_market()
    features = daily_features(market, small_config())
    # C always holds SPY: the last 3 log shadow returns are exactly its daily log TRs.
    assert features["smom3_C"].iloc[20] == pytest.approx(sum(logs[0][17:20]), abs=1e-12)
    # Drawdown of the current shadow index from the max of its last 4 daily values.
    levels = [math.exp(sum(logs[0][:t])) for t in range(17, 21)]
    assert features["sdd4_C"].iloc[20] == pytest.approx(levels[-1] / max(levels) - 1, abs=1e-12)
    complete = features.dropna()
    assert len(complete) > 0 and np.isfinite(complete.to_numpy()).all()


def test_sequence_shape_end_row_and_warmup(synthetic_market):
    market, config = synthetic_market(0), load_protocol()
    features = daily_features(market, config)
    decisions = market.calendar[::5]
    result = build_inputs(features, decisions, config.features.lookback_days)
    assert result.sequences.shape == (len(result.decisions), 60, 35)
    assert len(result.decisions) > 0
    assert np.isfinite(result.sequences).all()
    np.testing.assert_array_equal(result.last_day, features.loc[result.decisions].to_numpy())
    np.testing.assert_array_equal(result.sequences[:, -1], result.last_day)
    first = features.index.get_loc(result.decisions[0])
    expected = features.iloc[first - 59 : first + 1].to_numpy()
    np.testing.assert_array_equal(result.sequences[0], expected)
    previous = decisions[decisions < result.decisions[0]][-1]
    pos = features.index.get_loc(previous)
    assert pos < 59 or features.iloc[pos - 59 : pos + 1].isna().any().any()


def test_all_shadow_feature_hand_values():
    market, logs = known_market()
    features = daily_features(market, small_config())
    # All four-day momentum sums are positive. A=(1/3,3/5,0,1/15) after the IEF cap;
    # B=(1/4,1/2,1/4,0) from inverse vol ratios 1:2:1. Both remain constant here.
    for sleeve, weights in {
        "A": [1 / 3, 3 / 5, 0.0, 1 / 15],
        "B": [1 / 4, 1 / 2, 1 / 4, 0.0],
    }.items():
        shadow_logs = [
            math.log1p(sum(w * math.expm1(logs[i][t - 1]) for i, w in enumerate(weights)))
            for t in range(1, 21)
        ]
        assert features[f"smom3_{sleeve}"].iloc[20] == pytest.approx(
            sum(shadow_logs[17:20]), abs=1e-12
        )
        levels = [math.exp(sum(shadow_logs[:t])) for t in range(17, 21)]
        assert features[f"sdd4_{sleeve}"].iloc[20] == pytest.approx(
            levels[-1] / max(levels) - 1, abs=1e-12
        )


def test_normalizer_hand_values_clip_and_round_trip():
    dates = pd.bdate_range("2020-01-01", periods=5)
    frame = pd.DataFrame(
        {"a": [1.0, 2.0, 3.0, 100.0, 200.0], "b": [2.0, 4.0, 6.0, 8.0, 10.0]}, index=dates
    )
    normalizer = Normalizer.fit(frame, dates[2], 5.0)
    np.testing.assert_allclose(normalizer.mean, [2.0, 4.0], atol=1e-12, rtol=0)
    np.testing.assert_allclose(normalizer.std, [1.0, 2.0], atol=1e-12, rtol=0)
    transformed = normalizer.transform(frame)
    np.testing.assert_allclose(
        transformed.iloc[:3], [[-1.0, -1.0], [0.0, 0.0], [1.0, 1.0]], atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(
        transformed.iloc[:3] * normalizer.std + normalizer.mean, frame.iloc[:3], atol=1e-12, rtol=0
    )
    assert transformed.iloc[-1, 0] == 5.0
    poisoned = frame.copy()
    poisoned.iloc[3:] *= -100
    other = Normalizer.fit(poisoned, dates[2], 5.0)
    pd.testing.assert_series_equal(normalizer.mean, other.mean)
    pd.testing.assert_series_equal(normalizer.std, other.std)
