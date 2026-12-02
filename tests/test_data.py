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
    gap_day = cal["first return"].iloc[1]  # first return of signal week 1, i.e. a day of week 2
    daily.loc[gap_day, "a"] = np.nan
    with pytest.raises(ValueError, match="Missing"):
        data.check_complete(daily)
    mask = data.availability(daily, cal, 2)
    assert not mask[0].any()  # partial lookback
    # Eligibility is causal: the gap lies in the holding period of week 1 and does not affect week 1's mask.
    assert mask[1, 0] and mask[1, 1]
    assert not mask[2, 0] and not mask[3, 0]  # the gap is inside the feature history of weeks 2 and 3
    assert mask[2, 1] and mask[3, 1]
    assert mask[4:].all()
    assert data.holding_gaps(daily, cal)[:, 0].nonzero()[0].tolist() == [1]
    assert not data.holding_gaps(daily, cal)[:, 1].any()

    growth = data.industry_growth(daily, cal)
    for i, (_, row) in enumerate(cal.iterrows()):
        segment = daily.loc[row["first return"]:row["next execution"]]
        expected = (1 + segment.fillna(0)).prod()  # a missing day is a zero return
        np.testing.assert_allclose(growth[i], expected, atol=1e-12, rtol=0)
    # the old rule would have set growth to 1 here; the new rule compounds the observed days
    segment = daily.loc[cal["first return"].iloc[1]:cal["next execution"].iloc[1], "a"]
    assert growth[1, 0] == pytest.approx(1.01 ** (len(segment) - 1)) and growth[1, 0] != 1

    spec = {"momentum": [2]}
    with pytest.raises(ValueError, match="missing returns while held"):
        data.build_dataset(daily, cal, spec)
    ds = data.build_dataset(daily, cal, spec, allow_holding_gaps=True)
    np.testing.assert_array_equal(ds.mask, mask)
    np.testing.assert_allclose(ds.growth[ds.mask], growth[ds.mask], atol=1e-12, rtol=0)
    assert (ds.growth[~ds.mask] == 1).all()  # growth is neutral where the industry is not eligible
    assert ds.growth[1, 0] == growth[1, 0] != 1 and ds.growth[2, 0] == 1
    # no gap, no flag needed
    complete = daily.fillna(0.01)
    assert data.build_dataset(complete, cal, spec).mask[2:].all()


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


def _window(daily, calendar, i, weeks):
    week = calendar["signal"].iloc[i].to_period(data._WEEK)
    return daily.loc[(week - (weeks - 1)).start_time:calendar["signal"].iloc[i]]


def test_momentum_counts_calendar_weeks_like_volatility():
    rng = np.random.default_rng(5)
    dates = pd.bdate_range("2001-01-01", periods=80)
    dates = dates[~((dates >= "2001-02-12") & (dates <= "2001-02-16"))]  # one whole week without trading
    daily = pd.DataFrame(rng.normal(0, 0.01, (len(dates), 3)), index=dates)
    cal = data.build_calendar(dates)
    weeks = cal["signal"].dt.to_period(data._WEEK)
    assert (weeks.diff().dropna().map(lambda gap: gap.n) == 1).sum() == len(cal) - 2  # exactly one gap of 2 weeks
    assert pd.Period("2001-02-12", data._WEEK) not in set(weeks)
    for lookback in (1, 2, 3, 5):
        momentum = data.momentum(daily, cal, lookback)
        vol = data.volatility(daily, cal, lookback)
        for i in range(len(cal)):
            first_week = weeks.iloc[i] - (lookback - 1)
            if first_week < dates[0].to_period(data._WEEK):
                assert np.isnan(momentum[i]).all()
                continue
            window = _window(daily, cal, i, lookback)
            np.testing.assert_allclose(momentum[i], (1 + window).prod() - 1, rtol=0, atol=1e-14)
            if len(window) > 1:
                np.testing.assert_allclose(vol[i], window.std(ddof=1), rtol=0, atol=1e-14)
            assert window.index[0] >= first_week.start_time
    # The empty week still counts as one of the lookback weeks: signals just after it reach one trading
    # week less far back than a count of weekly groups would.
    after = np.flatnonzero((weeks == pd.Period("2001-02-19", data._WEEK)).to_numpy())[0]
    window = _window(daily, cal, after, 3)
    assert window.index[0] == pd.Timestamp("2001-02-05")  # 3 calendar weeks: 02-05, (empty) 02-12, 02-19
    assert len(window) == 5 + 5
    np.testing.assert_allclose(data.momentum(daily, cal, 3)[after], (1 + window).prod() - 1, rtol=0, atol=1e-14)
    # a window that only touches the empty week and one trading week is the single week
    one = data.momentum(daily, cal, 2)[after]
    np.testing.assert_allclose(one, (1 + daily.loc["2001-02-19":cal["signal"].iloc[after]]).prod() - 1,
                               rtol=0, atol=1e-14)


def _weekly_group_momentum(daily, calendar, lookback):
    """The previous definition: compound the last `lookback` weekly groups of trading days."""
    weekly = (1 + daily).groupby(daily.index.to_period(data._WEEK)).prod()
    windows = np.lib.stride_tricks.sliding_window_view(weekly.to_numpy(), lookback, axis=0)
    compounded = np.full(weekly.shape, np.nan)
    compounded[lookback - 1:] = windows.prod(axis=-1) - 1
    return pd.DataFrame(compounded, index=weekly.index).loc[calendar["signal"].dt.to_period(data._WEEK)].to_numpy()


@pytest.mark.parametrize("lookback", [4, 12, 26, 52])
def test_momentum_equals_weekly_groups_on_real_data_without_empty_weeks(daily, lookback):
    sample = daily.loc["1996-01-01":"2020-12-31"]
    cal = data.build_calendar(sample.index)
    weeks = cal["signal"].dt.to_period(data._WEEK)
    assert (weeks.diff().dropna().map(lambda gap: gap.n) == 1).all()  # no calendar week without trading days
    np.testing.assert_allclose(data.momentum(sample, cal, lookback), _weekly_group_momentum(sample, cal, lookback),
                               rtol=0, atol=1e-12, equal_nan=True)


def test_development_data_from_1972_has_no_gaps_for_eligible_industries():
    daily = data.load_daily(start="1972-01-01")
    assert daily.index[0] == pd.Timestamp("1972-01-03")
    assert not daily.isna().any().any()
    data.check_complete(daily, "1972-01-01")
    cal = data.build_calendar(daily.index)
    lookback = 52
    mask = data.availability(daily, cal, lookback)
    assert mask[cal["execution"] >= "1973-02-01"].all()
    assert not (mask & data.holding_gaps(daily, cal)).any()
    # the strict build (no allow_holding_gaps) succeeds and carries the observed holding growth
    ds = data.build_dataset(daily, cal, {"momentum": [4, lookback], "vol": [26], "market_state": [26]})
    np.testing.assert_array_equal(ds.mask, mask)
    assert (ds.growth[ds.mask] > 0).all() and (ds.growth[~ds.mask] == 1).all()
