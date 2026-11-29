"""Scheduled-week, phase and market-ingestion guards."""

import numpy as np
import pandas as pd
import pytest
from test_s5_panel import frames, small_config

from aatc.study5.panel import build_panel_from_frames


@pytest.mark.parametrize("phase,year", [("pretest", 1999), ("test", 2000)])
def test_missing_in_last_retained_holding_window_raises(phase: str, year: int) -> None:
    from aatc.study5.config import StudyConfig

    monday = pd.Timestamp(f"{year}-01-01") + pd.offsets.Week(weekday=0)
    dates = pd.bdate_range(monday, periods=12)
    industry = pd.DataFrame(0.0, index=dates, columns=["A", "B", "C", "D"])
    industry.iloc[-2, 0] = np.nan
    market = pd.DataFrame(0.0, index=dates, columns=["RF", "Mkt-RF"])
    months = pd.date_range(f"{year - 1}-01-31", f"{year}-01-31", freq="ME")
    macro = pd.DataFrame(0.0, index=months, columns=["tms", "dfy", "dp"])
    data = small_config().model_dump(by_alias=True)
    data["data"]["industry_count"] = 4
    data["panel"].update(valid_lookback_days=2, min_active_assets=2)
    data["split"][phase].update(first_year=year, last_year=year)
    with pytest.raises(ValueError, match="S5-4: missing holding return"):
        build_panel_from_frames(
            industry, market, macro, StudyConfig.model_validate(data), phase=phase
        )


@pytest.mark.parametrize("phase,year", [("pretest", 1990), ("test", 2000)])
def test_missing_holding_return_in_scheduled_week_raises(phase: str, year: int) -> None:
    from test_s5_tasks import small_config, synthetic_frames

    from aatc.study5.config import StudyConfig

    industry, market, macro = synthetic_frames()
    for frame in (industry, market):
        frame.index = frame.index - pd.Timedelta(days=4748)
    macro.index = (macro.index.to_period("M") - 156).to_timestamp("M")
    data = small_config().model_dump(by_alias=True)
    data["split"]["first_train_year"] = 1987
    data["split"]["tuning"] = dict(
        inner_train_last_year=1988, validation_first_year=1989, validation_last_year=1989
    )
    data["split"]["pretest"].update(first_year=1990, last_year=1991)
    data["split"]["test"].update(first_year=1992, last_year=2000)
    # For the test case extend the calendar and macro series to 2000 while keeping values complete.
    if year == 2000:
        dates = pd.bdate_range("2000-01-03", "2000-02-04")
        industry = pd.concat([industry, pd.DataFrame(0.0, index=dates, columns=industry.columns)])
        market = pd.concat([market, pd.DataFrame(0.0, index=dates, columns=market.columns)])
        extra_months = pd.date_range("1994-01-31", "2000-01-31", freq="ME")
        macro = pd.concat([macro, pd.DataFrame(0.0, index=extra_months, columns=macro.columns)])
    date = pd.Timestamp(f"{year}-01-10")
    industry.loc[date, "I0"] = np.nan
    with pytest.raises(ValueError, match="S5-4"):
        build_panel_from_frames(
            industry, market, macro, StudyConfig.model_validate(data), phase=phase
        )


@pytest.mark.parametrize("name", ["RF", "Mkt-RF"])
def test_nonfinite_market_reports_date(name: str) -> None:
    industry, market, macro = frames()
    market.loc[pd.Timestamp("2024-05-20"), name] = np.inf
    with pytest.raises(ValueError, match=f"{name}.*2024-05-20"):
        build_panel_from_frames(industry, market, macro, small_config())


def test_later_infinity_is_outside_tuning_but_not_test() -> None:
    industry, market, macro = frames()
    industry.loc[pd.Timestamp("2024-06-11"), "A"] = np.inf
    build_panel_from_frames(industry, market, macro, small_config(), phase="tuning")
    with pytest.raises(ValueError, match="non-finite holding outcome"):
        build_panel_from_frames(industry, market, macro, small_config(), phase="test")


def test_dropped_first_scheduled_week_raises() -> None:
    dates = pd.bdate_range("1999-11-01", "2000-02-01")
    industry = pd.DataFrame(0.0, index=dates, columns=["A", "B", "C", "D"])
    industry.loc["2000-01-03", "A"] = np.nan
    market = pd.DataFrame(0.0, index=dates, columns=["RF", "Mkt-RF"])
    months = pd.date_range("1999-01-31", "2000-01-31", freq="ME")
    macro = pd.DataFrame(0.0, index=months, columns=["tms", "dfy", "dp"])
    config = small_config().model_dump()
    config["data"]["industry_count"] = len(industry.columns)
    config["panel"]["min_active_assets"] = len(industry.columns)
    config["split"]["test"].update(first_year=2000, last_year=2000)
    from aatc.study5.config import StudyConfig

    with pytest.raises(ValueError, match=r"S5-4.*2000-01-07"):
        build_panel_from_frames(industry, market, macro, StudyConfig.model_validate(config))
