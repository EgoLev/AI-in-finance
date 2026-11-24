"""Hand arithmetic, sealed lifecycle and future-poisoning; no learned model is fitted."""

import hashlib
import io
import json
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aatc.study2.forecast_guards import forecaster_choice, settled_windows
from aatc.study2.french import acquire_french, parse_daily
from aatc.study2.seal import digest

pytestmark = pytest.mark.leakage


def test_pooled_inputs_targets_settle_and_ignore_future():
    dates = pd.date_range("2000-01-01", periods=7)
    returns = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], index=dates)
    options = dict(lookback=2, horizon=2, floor=1e-12, windows=(1, 2))
    x, y, decisions = settled_windows(returns, dates[4], **options)
    # At day 3: inputs days 2/3, future squared returns 4^2+5^2=41, label settles day 5.
    assert x.shape == (1, 2, 5)
    np.testing.assert_array_equal(x[0], [[2, 2, 4, 4, 2.5], [3, 3, 9, 9, 6.5]])
    assert y[0] == np.log(41)
    assert decisions.equals(pd.DatetimeIndex([dates[2]]))
    poisoned = returns.copy()
    poisoned.loc[dates[5] :] = np.nan
    px, py, pdays = settled_windows(poisoned, dates[4], **options)
    assert x.tobytes() == px.tobytes() and y.tobytes() == py.tobytes()
    assert decisions.equals(pdays)
    broken = returns.copy()
    broken.iloc[2] = np.nan
    assert settled_windows(broken, dates[5], **options)[0].shape == (0, 2, 5)
    zero = returns * 0
    assert settled_windows(zero, dates[4], **options)[1][0] == np.log(1e-12)


def test_fallback_only_before_freeze():
    assert forecaster_choice(synthetic_passed=True, frozen=False) == "LSTM"
    assert forecaster_choice(synthetic_passed=False, frozen=False) == "HAR-RV"
    for passed in (False, True):
        with pytest.raises(PermissionError):
            forecaster_choice(synthetic_passed=passed, frozen=True)


def test_french_percent_missing_and_first_daily_block():
    text = (
        "Missing codes -99.99 and -999\nAverage Value Weighted Returns -- Daily\n"
        ",One,Two,Three\n19260701,1,-1,-99.99\n19260702,-999,2,-99\n"
        "19260703,100,100,100\n\nAverage Equal Weighted Returns -- Daily\n"
        ",One,Two,Three\n19260701,999,999,999\n"
    )
    frame, metadata = parse_daily(text, "1926-07-02")
    assert frame.shape == (2, 3)
    np.testing.assert_allclose(frame.iloc[0], [0.01, -0.01, np.nan], equal_nan=True)
    np.testing.assert_allclose(frame.iloc[1], [np.nan, 0.02, -0.99], equal_nan=True)
    assert metadata["missing_code_cells"] == 2
    assert metadata["stored_units"] == "decimal simple daily return"


def test_french_failure_three_attempts_with_backoff(tmp_path):
    calls, pauses = [], []

    def broken(url):
        calls.append(url)
        raise OSError("synthetic offline failure")

    with pytest.raises(RuntimeError, match="hard stop 5"):
        acquire_french(tmp_path, download=broken, sleep=pauses.append)
    assert len(calls) == 3 and pauses == [1.0, 2.0]
    assert not (tmp_path / "data/study2/french").exists()


def test_french_success_preserves_raw_zip_and_converts_units(tmp_path):
    def vendor(url):
        columns = (
            ["Mkt-RF", "SMB", "HML", "RF"] if "Factors" in url else [f"I{i}" for i in range(49)]
        )
        text = (
            "Average Value Weighted Returns -- Daily\n,"
            + ",".join(columns)
            + "\n19260701,"
            + ",".join(["2"] * len(columns))
            + "\n19260702,"
            + ",".join(["-99.99"] * len(columns))
            + "\n\n"
        )
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("synthetic.csv", text)
        return buffer.getvalue()

    metadata = acquire_french(tmp_path, download=vendor)
    assert {r["rows"] for r in metadata["files"].values()} == {2}
    directory = tmp_path / "data/study2/french"
    for name, record in metadata["sources"].items():
        assert digest(directory / record["archive"]) == record["archive_sha256"]
        # Decoding is only of this synthetic fixture, never of real confirmation data.
        frame = pd.read_parquet(directory / f"{name}.parquet")
        assert (frame.iloc[0] == 0.02).all()
        assert frame.iloc[1].isna().all()


def test_reclassification_audited_before_move_and_bytes_unchanged():
    audit = json.loads(Path("docs/study2/reclassification.json").read_text("utf-8"))
    old = Path("data/study2/sealed/manifest.json")
    new = json.loads(Path("data/study2/primary_global/manifest.json").read_text("utf-8"))
    assert digest(old) == audit["original_manifest_sha256"]
    assert audit["inspected_observations"] is False
    assert audit["audited_at_utc"] == new["reclassified_at_utc"]
    for name, record in audit["files"].items():
        assert not (old.parent / name).exists()
        assert digest(Path("data/study2/primary_global") / name) == record["sha256"]
    for commit, files in audit["history_source_sha256"].items():
        for name, expected in files.items():
            raw = subprocess.check_output(["git", "show", f"{commit}:{name}"])
            assert hashlib.sha256(raw).hexdigest() == expected


def test_original_seal_retired_and_french_archives_immutable():
    from aatc.study2.data import acquire

    with pytest.raises(FileExistsError, match="retired"):
        acquire(Path.cwd())
    directory = Path("data/study2/french")
    manifest = json.loads((directory / "manifest.json").read_text("utf-8"))
    for record in manifest["sources"].values():
        assert digest(directory / record["archive"]) == record["archive_sha256"]
        assert record["missing_codes"] == [-99.99, -999.0]
    with pytest.raises(FileExistsError, match="immutable"):
        acquire_french(Path.cwd())
