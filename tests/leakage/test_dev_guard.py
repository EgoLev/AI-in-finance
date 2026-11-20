"""Development CLI commands and helpers cannot inspect dates after the dev cutoff."""

import pandas as pd
import pytest
from typer.testing import CliRunner

from aatc.cli import app
from aatc.config import load_protocol
from aatc.data.development import development_market, development_view
from aatc.data.view import LookAheadError, MarketData

pytestmark = pytest.mark.leakage


def test_dev_only_guard(synthetic_market):
    config = load_protocol()
    original = synthetic_market(0)
    frames = {ticker: original.frame(ticker) for ticker in original.tickers}
    for frame in frames.values():
        frame.index += pd.Timedelta(days=365)
    market = MarketData(frames)
    assert market.calendar.max() > pd.Timestamp(config.calibration.dev_end)
    view = development_view(market, config)
    with pytest.raises(LookAheadError):
        view.row("SPY", "2013-01-01")
    dev = development_market(market, config)
    assert dev.calendar.max() <= pd.Timestamp(config.calibration.dev_end)
    for command in [["sleeves", "report"], ["calibrate", "lambda"], ["calibrate", "epochs"]]:
        result = CliRunner().invoke(app, command)
        assert result.exit_code != 0 and "--dev-only is required" in result.output
