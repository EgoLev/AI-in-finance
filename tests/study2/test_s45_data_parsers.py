"""Study 4 stage-1 data parsers: synthetic text only, offline, tmp_path, no observations."""

from __future__ import annotations

import importlib.util
import io
import json
import math
import zipfile
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.unit
SCRIPTS = Path(__file__).resolve().parents[2] / "scripts/study45_data"


def load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


french = load("acquire_french_monthly")
macro = load("acquire_macro")
NAMES = [f"I{k:02d}" for k in range(49)]


def industry_text(vw_first: str = "1.00") -> str:
    header = "," + ",".join(f"{n} " for n in NAMES)
    vw = [
        f"192607,{vw_first}," + ",".join(["-99.99"] + ["0.50"] * 47),
        "192608,-2.50," + ",".join(["-999"] + ["0.25"] * 47),
    ]
    ew = ["192607," + ",".join(["9.00"] * 49), "192608," + ",".join(["9.00"] * 49)]
    annual = ["  1927," + ",".join(["7.00"] * 49)]
    return "\n".join(
        [
            "This file was created using the 202609 CRSP database.",
            "Missing data are indicated by -99.99 or -999.",
            "",
            "  Average Value Weighted Returns -- Monthly",
            header,
            *vw,
            "",
            "  Average Equal Weighted Returns -- Monthly",
            header,
            *ew,
            "",
            "  Average Value Weighted Returns -- Annual",
            header,
            *annual,
            "",
        ]
    )


def factors_text() -> str:
    return "\n".join(
        [
            "This file was created using the 202609 CRSP database.",
            "",
            ",Mkt-RF,SMB,HML,RF",
            "192607,   2.89,  -2.42,  -2.75,   0.22",
            "192608,   2.64,  -1.44,   4.13,   0.25",
            "",
            " Annual Factors: January-December ",
            ",Mkt-RF,SMB,HML,RF",
            "  1927,  29.44,  -3.05,  -3.36,   3.12",
        ]
    )


def zipped(text: str, member: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(member, text)
    return buffer.getvalue()


def test_vw_block_selected_percent_to_decimal_sentinels_and_month_end():
    frame, meta = french.parse_monthly(industry_text(), french.VW_BLOCK)
    assert list(frame.columns) == NAMES and frame.shape == (2, 49)
    assert list(frame.index) == [pd.Timestamp("1926-07-31"), pd.Timestamp("1926-08-31")]
    assert frame.index.name == "month_end"
    assert frame.iloc[0, 0] == pytest.approx(0.01, abs=1e-15)
    assert frame.iloc[1, 0] == pytest.approx(-0.025, abs=1e-15)
    assert frame.iloc[0, 2] == pytest.approx(0.005, abs=1e-15)
    assert math.isnan(frame.iloc[0, 1]) and math.isnan(frame.iloc[1, 1])
    assert meta["missing_code_cells"] == 2 and meta["missing_code_cells_by_column"] == {"I01": 2}
    assert not (frame == 0.09).any().any(), "equal-weighted block must never be read"
    assert "202609 CRSP" in meta["source_preamble"]


def test_first_block_factors_and_annual_block_excluded():
    frame, meta = french.parse_monthly(factors_text(), None)
    assert list(frame.columns) == ["Mkt-RF", "SMB", "HML", "RF"]
    assert len(frame) == 2 and frame.index[-1] == pd.Timestamp("1926-08-31")
    assert frame.loc["1926-07-31", "RF"] == pytest.approx(0.0022, abs=1e-15)
    assert meta["missing_code_cells"] == 0


def test_month_end_handles_february_and_leap_years():
    index = french.month_end_index(["202402", "202302", "199912"])
    assert [d.date().isoformat() for d in index] == ["2024-02-29", "2023-02-28", "1999-12-31"]


def test_french_acquire_manifest_hashes_and_immutability(tmp_path):
    payloads = {
        "49_Industry_Portfolios_CSV.zip": zipped(industry_text(), "49_Industry_Portfolios.csv"),
        "F-F_Research_Data_Factors_CSV.zip": zipped(factors_text(), "F-F.csv"),
    }
    manifest = french.acquire(tmp_path, download=lambda url: payloads[url.rsplit("/", 1)[1]])
    directory = tmp_path / "data/study4/french49m"
    stored = json.loads((directory / "manifest.json").read_text("utf-8"))
    assert stored == manifest
    for name, record in stored["files"].items():
        assert record["sha256"] == macro.digest(directory / name)
        assert record["first_date"] == "1926-07-31" and record["last_date"] == "1926-08-31"
    for source in stored["sources"].values():
        assert source["archive_sha256"] == macro.digest(directory / source["archive"])
    with pytest.raises(FileExistsError):
        french.acquire(tmp_path, download=lambda url: payloads[url.rsplit("/", 1)[1]])


def test_french_acquire_three_attempts_then_hard_stop(tmp_path):
    calls, sleeps = [], []

    def broken(url):
        calls.append(url)
        raise OSError("synthetic failure")

    with pytest.raises(RuntimeError, match="hard stop 5"):
        french.acquire(tmp_path, download=broken, sleep=sleeps.append)
    assert len(calls) == 3 and sleeps == [1.0, 2.0]
    assert not (tmp_path / "data/study4/french49m").exists()


def test_compound_daily_excludes_incomplete_month():
    days = pd.to_datetime(["1926-07-01", "1926-07-02", "1926-08-02"])
    daily = pd.DataFrame({"A": [0.01, 0.02, np.nan], "B": [0.0, 0.0, 0.03]}, index=days)
    compounded, counts = french.compound_daily(daily)
    assert compounded.loc["1926-07-31", "A"] == pytest.approx(1.01 * 1.02 - 1, abs=1e-12)
    assert math.isnan(compounded.loc["1926-08-31", "A"])
    assert compounded.loc["1926-08-31", "B"] == pytest.approx(0.03, abs=1e-12)
    assert counts.loc["1926-07-31", "A"] == 2


def test_rounding_audit_counts_only_available_pairs_and_all_rounded_fields():
    daily = pd.DataFrame(
        {"Mkt": [0.0, np.nan, 0.0, 0.0, 0.0]},
        index=pd.date_range("1926-07-01", periods=5, freq="MS"),
    )
    monthly = pd.DataFrame(
        {"Mkt": [0.00015, 0.0, 0.001, np.nan, -0.0001]},
        index=pd.date_range("1926-07-31", periods=5, freq="ME"),
    )
    single = french.difference_stats(monthly, daily)
    double = french.difference_stats(monthly, daily, rounded_fields=2)
    assert double["compared_cells"] == 3
    assert double["cells_unavailable"] == 2
    assert double["cells_monthly_only"] == double["cells_daily_only"] == 1
    assert double["monthly_only_months_by_column"] == {"Mkt": ["1926-08"]}
    assert single["cells_beyond_rounding_bound"] == single["cells_beyond_approximate_bound"] == 2
    assert double["cells_beyond_rounding_bound"] == double["cells_beyond_approximate_bound"] == 1
    assert double["share_beyond_rounding_bound_by_period"]["1926-1974"] == 1 / 3
    assert double["share_beyond_approximate_bound"] == 1 / 3


def test_feature_windows_and_target_split_counts():
    dates = pd.date_range("1926-07-31", periods=64, freq="ME")
    monthly = pd.DataFrame(0.01, index=dates, columns=["A", "B"])
    monthly.loc["1931-08-31", "A"] = np.nan
    complete_daily = pd.DataFrame(True, index=dates, columns=monthly.columns)
    complete_daily.loc["1930-07-31", "B"] = False

    windows = french.feature_windows(monthly.notna(), complete_daily)
    momentum = windows["mom_12_2_monthly"]
    assert not momentum.loc["1927-06-30", "A"]
    assert momentum.loc["1927-07-31", "A"]
    assert momentum.loc["1931-08-31", "A"] and momentum.loc["1931-09-30", "A"]
    assert not momentum.loc["1931-10-31", "A"]
    decisions = french.decision_eligibility(windows)
    assert decisions.loc["1931-05-31"].tolist() == [False, False]
    assert decisions.loc["1931-06-30"].tolist() == [True, False]
    assert decisions.loc["1931-07-31"].tolist() == [True, True]

    targets = french.target_eligibility(decisions, monthly)
    assert targets.loc["1931-07-31"].tolist() == [True, False]
    assert targets.loc["1931-08-31"].tolist() == [False, True]
    periods = {"train": ("1931-07", "1931-08"), "validation": ("1931-09", "1931-09")}
    counts = french.period_counts(targets, periods)
    assert counts == {
        "train": dict(
            target_months=2,
            target_months_with_any_industry=2,
            industry_months=2,
            min_industries=1,
            max_industries=1,
        ),
        "validation": dict(
            target_months=1,
            target_months_with_any_industry=1,
            industry_months=1,
            min_industries=1,
            max_industries=1,
        ),
    }


def workbook(rows: list[list[str]]) -> bytes:
    shared = sorted({c for row in rows for c in row if not c.replace(".", "").isdigit()})
    lookup = {s: i for i, s in enumerate(shared)}

    def cell(ref: str, value: str) -> str:
        if value in lookup:
            return f'<c r="{ref}" t="s"><v>{lookup[value]}</v></c>'
        return f'<c r="{ref}"><v>{value}</v></c>'

    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    body = "".join(
        f'<row r="{i + 1}">'
        + "".join(cell(f"{letters[j]}{i + 1}", v) for j, v in enumerate(row))
        + "</row>"
        for i, row in enumerate(rows)
    )
    ns = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
    rel = 'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(
            "xl/workbook.xml",
            f'<workbook {ns} {rel}><sheets><sheet name="Monthly" sheetId="1" r:id="rId1"/>'
            "</sheets></workbook>",
        )
        archive.writestr(
            "xl/_rels/workbook.xml.rels",
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>',
        )
        archive.writestr(
            "xl/sharedStrings.xml",
            f"<sst {ns}>" + "".join(f"<si><t>{s}</t></si>" for s in shared) + "</sst>",
        )
        archive.writestr(
            "xl/worksheets/sheet1.xml", f"<worksheet {ns}><sheetData>{body}</sheetData></worksheet>"
        )
        archive.writestr(
            "docProps/core.xml",
            '<cp:coreProperties xmlns:cp="c" xmlns:dcterms="d">'
            "<dcterms:modified>2026-01-01T00:00:00Z</dcterms:modified></cp:coreProperties>",
        )
    return buffer.getvalue()


def goyal_rows() -> list[list[str]]:
    header = ["yyyymm", *macro.EXPECTED]
    first = ["202511", "100", "2", "5", "0.5", "0.03", "0.05", "0.06", "0.04"]
    second = ["202512", "200", "4", "8", "0.4", "0.02", "0.05", "0.07", "0.045"]
    tail = ["0.001", "0.003", "0.002", "0.01", "0.01", "0.0016", "NaN", "0.02", "0.019"]
    return [header, first + tail, second + tail]


def test_goyal_monthly_sheet_parse_nan_and_month_end():
    frame, meta = macro.parse_goyal_monthly(
        macro.read_xlsx_sheet(workbook(goyal_rows()), "Monthly")
    )
    assert list(frame.columns) == list(macro.EXPECTED)
    assert list(frame.index) == [pd.Timestamp("2025-11-30"), pd.Timestamp("2025-12-31")]
    assert frame.loc["2025-12-31", "Index"] == 200.0 and frame["csp"].isna().all()
    assert meta["missing_cells_by_column"]["csp"] == 2
    with pytest.raises(ValueError, match="not found"):
        macro.read_xlsx_sheet(workbook(goyal_rows()), "Weekly")


def test_goyal_parse_rejects_missing_columns_and_gaps():
    rows = goyal_rows()
    with pytest.raises(ValueError, match="lacks columns"):
        macro.parse_goyal_monthly([[c for c in rows[0] if c != "svar"], *rows[1:]])
    gapped = [rows[0], rows[1], ["202602", *rows[2][1:]]]
    with pytest.raises(ValueError, match="gaps"):
        macro.parse_goyal_monthly(gapped)


def test_derived_formulas_on_hand_numbers():
    raw = pd.DataFrame(
        {
            "Index": [100.0],
            "D12": [2.0],
            "E12": [5.0],
            "lty": [0.04],
            "tbl": [0.03],
            "BAA": [0.06],
            "AAA": [0.05],
        },
        index=pd.DatetimeIndex([pd.Timestamp("2025-11-30")]),
    )
    out = macro.derive(raw).iloc[0]
    assert out["dp"] == pytest.approx(math.log(0.02), abs=1e-12)
    assert out["ep"] == pytest.approx(math.log(0.05), abs=1e-12)
    assert out["tms"] == pytest.approx(0.01, abs=1e-12)
    assert out["dfy"] == pytest.approx(0.01, abs=1e-12)


def test_lag_months_uses_only_earlier_dated_values():
    index = pd.date_range("2020-01-31", periods=4, freq="ME")
    toy = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "e": [10.0, 20.0, 30.0, 40.0]}, index=index)
    lagged = macro.lag_months(toy, 1)
    assert math.isnan(lagged["x"].iloc[0]) and lagged["x"].tolist()[1:] == [1.0, 2.0, 3.0]
    mixed = macro.lag_months(toy, {"e": 3})
    assert mixed["x"].tolist()[1:] == [1.0, 2.0, 3.0]
    assert mixed["e"].isna().sum() == 3 and mixed["e"].iloc[3] == 10.0
    with pytest.raises(ValueError, match="at least one"):
        macro.lag_months(toy, 0)
    with pytest.raises(ValueError, match="gap-free"):
        macro.lag_months(toy.drop(index[1]), 1)


def test_fred_csv_parse_month_end_and_missing():
    text = "observation_date,BAA\n2025-11-01,5.86\n2025-12-01,.\n2026-01-01,\n"
    series, meta = macro.parse_fred_csv(text, "BAA")
    assert list(series.index) == [
        pd.Timestamp(d) for d in ("2025-11-30", "2025-12-31", "2026-01-31")
    ]
    assert series.iloc[0] == 5.86 and meta["missing_cells"] == 2
    with pytest.raises(ValueError, match="header"):
        macro.parse_fred_csv(text, "AAA")


def test_macro_acquire_manifest_secondary_label_and_immutability(tmp_path):
    french_dir = tmp_path / "data/study4/french49m"
    french_dir.mkdir(parents=True)
    (french_dir / "manifest.json").write_text(
        json.dumps({"files": {"industry49m.parquet": {"last_date": "2026-02-28"}}}), "utf-8"
    )
    fred_text = "observation_date,{s}\n2025-12-01,1.0\n2026-01-01,1.1\n"

    def download(url):
        if url == macro.GOYAL_URL:
            return workbook(goyal_rows()), "PredictorData2025.xlsx"
        series = url.rsplit("=", 1)[1]
        return fred_text.format(s=series).encode(), ""

    manifest = macro.acquire(tmp_path, download=download)
    directory = tmp_path / "data/study4/macro"
    assert manifest["primary"]["archive_sha256"] == macro.digest(
        directory / "PredictorData2025.xlsx"
    )
    for name, record in manifest["files"].items():
        assert record["sha256"] == macro.digest(directory / name)
    assert manifest["secondary"]["label"].startswith("SECONDARY")
    assert "fred" not in " ".join(pd.read_parquet(directory / "goyal_monthly.parquet").columns)
    assert set(pd.read_parquet(directory / "fred_secondary.parquet").columns) == set(
        macro.FRED_SERIES
    )
    with pytest.raises(FileExistsError):
        macro.acquire(tmp_path, download=download)


def test_macro_goyal_failure_stops_without_substitute(tmp_path):
    sleeps = []

    def broken(url):
        raise OSError("synthetic failure")

    with pytest.raises(RuntimeError, match="hard stop 5: Goyal"):
        macro.acquire(tmp_path, download=broken, sleep=sleeps.append)
    assert sleeps == [1.0, 2.0] and not (tmp_path / "data/study4/macro").exists()
