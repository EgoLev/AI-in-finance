"""Frozen source, units and missing-data conventions from notebook cell 2."""

from inspect import Parameter, signature

import numpy as np
import pandas as pd
import pytest

from aif import data


def test_frozen_source(daily, monkeypatch):
    assert daily.index.max() <= pd.Timestamp("2020-12-31")
    assert daily.columns.is_unique and len(daily.columns) == 49
    assert all(daily.dtypes == np.float64)
    data.check_complete(daily)
    used = daily.loc["1996":]
    assert used.notna().all().all() and used.abs().max().max() < 1
    assert 0.005 < used.std(axis=1).mean() < 0.03

    monkeypatch.setattr(data, "ZIP_SHA256", "wrong")
    with pytest.raises(ValueError, match="SHA-256"):
        data.load_daily()


def test_parser_receives_only_permitted_lines(monkeypatch):
    # Audit the parser boundary, even if the caller requests a later start.
    read_csv = pd.read_csv
    observed = []

    def check_rows(buffer, **kwargs):
        dates = [row.partition(",")[0].strip() for row in buffer.getvalue().splitlines()[1:]]
        observed.extend(dates)
        assert all("20201201" <= date <= "20201231" for date in dates)
        return read_csv(buffer, **kwargs)

    monkeypatch.setattr(pd, "read_csv", check_rows)
    assert len(data.load_daily(start="2020-12-01")) == len(observed) > 0
    final = signature(data.load_daily).parameters["final"]
    assert final.kind == Parameter.KEYWORD_ONLY and final.default is False
    with pytest.raises(TypeError):
        data.load_daily(True)


def test_explicit_final_opt_in(protocol):
    # Move a synthetic holdout boundary into development to exercise both branches
    # with the frozen ZIP and without opening the real test period.
    config = {**protocol, "data": {**protocol["data"], "warmup_start": "2020-12-01",
                                   "development_end": "2020-12-15", "test_end": "2020-12-31"}}
    assert data.load_daily(protocol=config).index.max() == pd.Timestamp("2020-12-15")
    assert data.load_daily(protocol=config, final=True).index.max() == pd.Timestamp("2020-12-31")


def test_missing_growth_and_availability():
    dates = pd.bdate_range("2000-01-03", periods=35)
    daily = pd.DataFrame(0.01, index=dates, columns=["a", "b"])
    cal = data.build_calendar(dates)
    daily.loc[cal["first return"].iloc[1], "a"] = np.nan
    with pytest.raises(ValueError, match="Missing"):
        data.check_complete(daily)
    mask = data.availability(daily, cal, 2)
    assert not mask[0].any()  # partial lookback
    assert not mask[1, 0] and mask[1, 1]  # holding-period gap
    assert not mask[2, 0] and not mask[3, 0]  # gap in signal history
    assert mask[4:].all()
    growth = data.industry_growth(daily, cal)
    for i, (_, row) in enumerate(cal.iterrows()):
        segment = daily.loc[row["first return"]:row["next execution"]]
        expected = (1 + segment).prod(skipna=False).fillna(1)
        np.testing.assert_allclose(growth[i], expected, atol=1e-12, rtol=0)


def test_development_available(daily, calendar, protocol):
    lookback = max(protocol["evaluation"]["momentum_lookbacks_weeks"])
    mask = data.availability(daily, calendar, lookback)
    assert mask[calendar["execution"] >= protocol["data"]["development_start"]].all()


@pytest.mark.parametrize("mode", ["rank", "zscore"])
def test_cross_sectional_norm_leaves_market_state_untouched(daily, mode):
    import numpy as np
    from aif.data import build_calendar, build_dataset
    raw_spec = {"momentum": [4], "market_state": [4], "cross_sectional_norm": "none"}
    sample = daily.loc["1996-01-01":"2000-12-31"]
    calendar = build_calendar(sample.index)
    raw = build_dataset(sample, calendar, raw_spec)
    normed = build_dataset(sample, calendar, {**raw_spec, "cross_sectional_norm": mode})
    market = [i for i, name in enumerate(raw.feature_names) if name.startswith("market_")]
    industry = [i for i, name in enumerate(raw.feature_names) if not name.startswith("market_")]
    assert market and industry
    ok = raw.mask.all(axis=1)
    for i in market:
        column = normed.X[ok][:, 0, i]
        assert column.std() > 1e-6                      # still varies across weeks
        np.testing.assert_array_equal(normed.X[..., i], raw.X[..., i])   # and is not rank/z-score transformed
        assert np.ptp(normed.X[ok][:, :, i], axis=1).max() == 0          # constant across industries within a week
    assert not np.allclose(normed.X[..., industry], raw.X[..., industry])  # momentum is normalised
