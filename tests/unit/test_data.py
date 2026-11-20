"""Offline tests for snapshot persistence, retries, integrity and causal IRX alignment."""

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from aatc.cli import app
from aatc.config import load_protocol
from aatc.data.calendar import good_friday, next_trading_day, required_closures, trading_calendar
from aatc.data.snapshot import download_snapshot, load_snapshot
from aatc.data.verify import align_irx, annualized_crosscheck, validate_schema, verify_market
from aatc.data.view import MarketData

pytestmark = pytest.mark.unit


def saved_config(tmp_path):
    config = load_protocol()
    return config.model_copy(
        update={"data": config.data.model_copy(update={"snapshot_dir": tmp_path / "snapshot"})}
    )


def test_download_roundtrip_and_hashes(tmp_path, synthetic_market):
    config = saved_config(tmp_path)
    market = synthetic_market(9)
    calls = []

    def history(**options):
        calls.append(options)
        frame = market.frame(options["ticker"])
        frame.index = frame.index.tz_localize("America/New_York")
        return frame

    directory = download_snapshot(config, history=history)
    assert len(calls) == 5
    assert calls[0]["auto_adjust"] is False and calls[0]["actions"] is True
    assert calls[0]["end"] == "2026-11-14"
    restored = load_snapshot(directory)
    for ticker in market.tickers:
        pd.testing.assert_frame_equal(
            restored.frame(ticker), market.frame(ticker), check_freq=False
        )
    assert (directory / "IRX.parquet").exists()
    with pytest.raises(FileExistsError):
        download_snapshot(config, history=history)
    download_snapshot(config, force=True, history=history)
    path = directory / "SPY.parquet"
    path.write_bytes(path.read_bytes() + b"tampering")
    with pytest.raises(ValueError, match="hash mismatch"):
        load_snapshot(directory)


def test_manifest_metadata_and_filename(tmp_path, synthetic_market):
    config = saved_config(tmp_path)
    directory = download_snapshot(
        config, history=lambda **kw: synthetic_market(1).frame(kw["ticker"])
    )
    path = directory / "manifest.json"
    original = json.loads(path.read_text(encoding="utf-8"))
    original["files"]["SPY.parquet"]["rows"] += 1
    path.write_text(json.dumps(original), encoding="utf-8")
    with pytest.raises(ValueError, match="metadata"):
        load_snapshot(directory)
    original["files"]["bad.parquet"] = original["files"].pop("SPY.parquet")
    path.write_text(json.dumps(original), encoding="utf-8")
    with pytest.raises(ValueError, match="filename"):
        load_snapshot(directory)


def test_three_retries_backoff(tmp_path):
    calls, sleeps = [], []

    def failing(**kwargs):
        calls.append(kwargs)
        return pd.DataFrame()

    config = saved_config(tmp_path)
    with pytest.raises(RuntimeError, match="after 3 attempts"):
        download_snapshot(config, history=failing, sleep=sleeps.append)
    assert len(calls) == 3
    assert sleeps == [1.0, 2.0]
    assert not config.data.snapshot_dir.exists()


def test_retry_then_success(tmp_path, synthetic_market):
    market = synthetic_market(2)
    calls = []

    def transient(**kwargs):
        calls.append(kwargs["ticker"])
        if len(calls) == 1:
            raise OSError("transient")
        return market.frame(kwargs["ticker"])

    download_snapshot(saved_config(tmp_path), history=transient, sleep=lambda _: None)
    assert calls[:2] == ["SPY", "SPY"]


def test_calendar_and_next_day(synthetic_market):
    market = synthetic_market(3)
    frames = {ticker: market.frame(ticker) for ticker in market.tickers}
    calendar = trading_calendar(frames)
    assert next_trading_day(calendar, "2009-04-09") == pd.Timestamp("2009-04-13")
    assert next_trading_day(calendar, "2009-05-22") == pd.Timestamp("2009-05-26")
    with pytest.raises(ValueError, match="no next"):
        next_trading_day(calendar, calendar[-1])
    frames["SPY"] = frames["SPY"].iloc[:-1]
    with pytest.raises(ValueError, match="identical"):
        trading_calendar(frames)
    assert good_friday(2025) == date(2025, 4, 18)


def test_schema_and_types(synthetic_market):
    market = synthetic_market(8)
    validate_schema(market, load_protocol())
    assert annualized_crosscheck(market.frame("SPY")) < 1e-12


@pytest.mark.parametrize(
    "column,value,match",
    [
        ("Open", -1, "invalid prices"),
        ("Dividends", -1, "invalid prices"),
        ("Low", 10000, "OHLC"),
        ("High", 0.001, "OHLC"),
        ("Close", np.nan, "non-finite"),
        ("Stock Splits", 2, "split"),
        ("Volume", -1, "invalid prices"),
    ],
)
def test_ohlc_sanity(synthetic_market, column, value, match):
    market = synthetic_market(8)
    frames = {ticker: market.frame(ticker) for ticker in market.tickers}
    frames["SPY"].loc[frames["SPY"].index[0], column] = value
    with pytest.raises(ValueError, match=match):
        validate_schema(MarketData(frames), load_protocol())


def test_irx_staleness(synthetic_market):
    config = load_protocol()
    market = synthetic_market(4)
    frames = {ticker: market.frame(ticker) for ticker in market.tickers}
    irx = frames["^IRX"]
    expected = irx["Close"].iloc[4]
    frames["^IRX"] = irx.drop(irx.index[5:10])
    aligned = align_irx(MarketData(frames), config)
    np.testing.assert_array_equal(aligned.iloc[5:10], np.full(5, expected))
    frames["^IRX"] = irx.drop(irx.index[5:11])
    with pytest.raises(ValueError, match="stale"):
        align_irx(MarketData(frames), config)
    frames["^IRX"] = irx.iloc[1:]
    with pytest.raises(ValueError, match="start"):
        align_irx(MarketData(frames), config)


def test_verify_closure_violation(synthetic_market):
    with pytest.raises(ValueError, match="closure"):
        verify_market(synthetic_market(0), load_protocol())


def test_cli_data_commands_offline(monkeypatch, synthetic_market):
    market = synthetic_market(1)
    calls = []
    monkeypatch.setattr("aatc.cli.download_snapshot", lambda config, force: calls.append(force))
    monkeypatch.setattr("aatc.cli.load_snapshot", lambda path: market)
    monkeypatch.setattr("aatc.cli.verify_market", lambda market, config: {})
    runner = CliRunner()
    assert runner.invoke(app, ["data", "download", "--force"]).exit_code == 0
    assert calls == [True]
    assert runner.invoke(app, ["data", "verify"]).exit_code == 0

    def fail(*args, **kwargs):
        raise ValueError("deliberate integrity failure")

    monkeypatch.setattr("aatc.cli.verify_market", fail)
    result = runner.invoke(app, ["data", "verify"])
    assert result.exit_code != 0 and "integrity failure" in result.output


@pytest.mark.parametrize(
    "failure,match",
    [
        ("columns", "columns"),
        ("types", "nonnumeric"),
        ("nan", "non-finite"),
        ("price", "prices"),
        ("ohlc", "OHLC"),
        ("split", "split"),
        ("gld", "GLD"),
        ("dates", "range"),
        ("irx_columns", "IRX"),
        ("irx_inf", "non-finite"),
    ],
)
def test_invalid_snapshot_schema(synthetic_market, failure, match):
    config = load_protocol()
    market = synthetic_market(0)
    frames = {ticker: market.frame(ticker) for ticker in market.tickers}
    frame = frames["SPY"]
    if failure == "columns":
        frames["SPY"] = frame.drop(columns="Volume")
    elif failure == "types":
        frame["Volume"] = "bad"
    elif failure == "nan":
        frame.iloc[0, 0] = np.nan
    elif failure == "price":
        frame.iloc[0, 0] = -1
    elif failure == "ohlc":
        frame.iloc[0, 1] = 1
    elif failure == "split":
        frame.loc[frame.index[0], "Stock Splits"] = 2
    elif failure == "gld":
        frames["GLD"].loc[frame.index[0], "Dividends"] = 1
    elif failure == "dates":
        config = config.model_copy(
            update={"data": config.data.model_copy(update={"cutoff": date(2010, 1, 1)})}
        )
    elif failure == "irx_columns":
        frames["^IRX"]["bad"] = 1
    else:
        frames["^IRX"].iloc[0, 0] = np.inf
    with pytest.raises(ValueError, match=match):
        validate_schema(MarketData(frames), config)


def test_full_verification_pass_and_bad_returns(synthetic_market):
    config = load_protocol()
    market = synthetic_market(0)
    closures = required_closures(config.data.start, config.data.cutoff)
    frames = {
        ticker: market.frame(ticker).drop(index=list(closures), errors="ignore")
        for ticker in market.tickers
    }
    # Restore vendor cross-check identity after removing days: reconstruct the adjusted index.
    from aatc.data.returns import close_to_close

    for ticker in config.data.tickers:
        frame = frames[ticker]
        frame["Adj Close"] = (
            frame["Close"].iloc[0] * (1 + close_to_close(frame)).fillna(1).cumprod()
        )
    assert set(verify_market(MarketData(frames), config)) == set(config.assets)
    altered = {ticker: frame.copy() for ticker, frame in frames.items()}
    altered["SPY"].loc[altered["SPY"].index[5], "Dividends"] = 100
    with pytest.raises(ValueError, match="extreme"):
        verify_market(MarketData(altered), config)
    altered = {ticker: frame.copy() for ticker, frame in frames.items()}
    altered["SPY"].loc[altered["SPY"].index[-1], "Adj Close"] *= 2
    with pytest.raises(ValueError, match="cross-check"):
        verify_market(MarketData(altered), config)


def test_good_friday_known_dates():
    assert good_friday(2008) == date(2008, 3, 21)
    assert good_friday(2025) == date(2025, 4, 18)
