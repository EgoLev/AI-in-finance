"""Scheduled-week, phase and market-ingestion guards."""

import numpy as np
import pandas as pd
import pytest
from test_s5_panel import frames, small_config

from aatc.study5.panel import build_panel_from_frames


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
