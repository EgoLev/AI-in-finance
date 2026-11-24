"""Study 4 stage 1: immutable Welch-Goyal macro predictor snapshot (+ labelled FRED extension).

Primary source: Amit Goyal's official "Updated data" workbook (PredictorData20xx.xlsx,
Monthly sheet), linked from https://sites.google.com/view/agoyal145/ next to Goyal and
Welch (2008, RFS) and hosted on Google Drive. Secondary (only if the workbook ends before
the French data): FRED keyless CSV series, stored in a SEPARATE parquet, never merged.

No model is fitted; the audit computes only date ranges, missing counts, units checks and
consistency statistics against French RF/market and FRED.

Usage (from the repository root):
    uv run --frozen python scripts/study45_data/acquire_macro.py acquire
    uv run --frozen python scripts/study45_data/acquire_macro.py audit
"""

from __future__ import annotations

import io
import json
import logging
import re
import sys
import time
import urllib.request
import zipfile
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import numpy as np
import pandas as pd

from aatc.study2.seal import digest

LOGGER = logging.getLogger(__name__)
TARGET = Path("data/study4/macro")
FRENCH_MANIFEST = Path("data/study4/french49m/manifest.json")
GOYAL_HOME = "https://sites.google.com/view/agoyal145/"
GOYAL_DRIVE_ID = "1qwpl2R_DNujpU5YUkk8lacP1tTeMb9iJ"
GOYAL_LINK = f"https://docs.google.com/spreadsheets/d/{GOYAL_DRIVE_ID}/edit"
GOYAL_URL = f"https://drive.google.com/uc?export=download&id={GOYAL_DRIVE_ID}"
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id="
FRED_SERIES = ("BAA", "AAA", "TB3MS", "GS10", "CPIAUCNS", "CPIAUCSL")
EXPECTED = (
    "Index",
    "D12",
    "E12",
    "b/m",
    "tbl",
    "AAA",
    "BAA",
    "lty",
    "ntis",
    "Rfree",
    "infl",
    "ltr",
    "corpr",
    "svar",
    "csp",
    "CRSP_SPvw",
    "CRSP_SPvwx",
)
UNITS = {
    "Index": "S&P 500 price level (index points)",
    "D12": "12-month moving sum of S&P 500 dividends (index points)",
    "E12": "12-month moving sum of S&P 500 earnings (index points)",
    "b/m": "book-to-market ratio, Dow Jones Industrial Average (ratio)",
    "tbl": "3-month T-bill yield, decimal per annum",
    "AAA": "Moody's AAA corporate bond yield, decimal per annum",
    "BAA": "Moody's BAA corporate bond yield, decimal per annum",
    "lty": "long-term government bond yield, decimal per annum",
    "ntis": "net equity expansion (ratio, 12-month moving sum / NYSE cap)",
    "Rfree": "risk-free rate, decimal per month",
    "infl": "CPI inflation, decimal per month",
    "ltr": "long-term government bond return, decimal per month",
    "corpr": "long-term corporate bond return, decimal per month",
    "svar": "stock variance: sum of squared daily S&P 500 returns in the month",
    "csp": "cross-sectional beta premium (Polk-Thompson-Vuolteenaho)",
    "CRSP_SPvw": "CRSP S&P 500 value-weighted return incl. dividends, decimal per month",
    "CRSP_SPvwx": "CRSP S&P 500 value-weighted return excl. dividends, decimal per month",
}
DERIVATIONS = {
    "dp": "log(D12) - log(Index)",
    "ep": "log(E12) - log(Index)",
    "tms": "lty - tbl",
    "dfy": "BAA - AAA",
}
NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"


# --------------------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------------------


def _column_number(ref: str) -> int:
    letters = re.match(r"[A-Z]+", ref)
    if letters is None:
        raise ValueError(f"bad cell reference {ref}")
    number = 0
    for char in letters.group(0):
        number = number * 26 + ord(char) - 64
    return number - 1


def read_xlsx_sheet(raw: bytes, sheet: str) -> list[list[str | None]]:
    """Read one worksheet of an .xlsx workbook as text cells (stdlib only, no formulas run)."""
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        workbook = ElementTree.fromstring(archive.read("xl/workbook.xml"))
        rels = ElementTree.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        targets = {r.get("Id"): r.get("Target") for r in rels}
        sheets = workbook.find("m:sheets", NS)
        if sheets is None:
            raise ValueError("workbook without sheets")
        rid = next((s.get(REL) for s in sheets if s.get("name") == sheet), None)
        if rid is None:
            raise ValueError(f"sheet {sheet!r} not found")
        target = str(targets[rid]).lstrip("/")
        path = target if target.startswith("xl/") else "xl/" + target
        shared: list[str] = []
        if "xl/sharedStrings.xml" in archive.namelist():
            root = ElementTree.fromstring(archive.read("xl/sharedStrings.xml"))
            for item in root.findall("m:si", NS):
                shared.append("".join(t.text or "" for t in item.iter(f"{{{NS['m']}}}t")))
        data = ElementTree.fromstring(archive.read(path)).find("m:sheetData", NS)
    if data is None:
        raise ValueError("sheet without data")
    rows: list[list[str | None]] = []
    for row in data:
        cells: list[str | None] = []
        for cell in row:
            position = _column_number(str(cell.get("r")))
            cells.extend([None] * (position + 1 - len(cells)))
            kind = cell.get("t")
            if kind == "inlineStr":
                value: str | None = "".join(t.text or "" for t in cell.iter(f"{{{NS['m']}}}t"))
            else:
                node = cell.find("m:v", NS)
                value = None if node is None else node.text
                if kind == "s" and value is not None:
                    value = shared[int(value)]
            cells[position] = value
        rows.append(cells)
    return rows


def month_end(keys: list[str]) -> pd.DatetimeIndex:
    """YYYYMM labels -> calendar month-end timestamps (value dated in that month)."""
    periods = pd.PeriodIndex(pd.to_datetime(keys, format="%Y%m"), freq="M")
    index = pd.DatetimeIndex(periods.to_timestamp(how="end").normalize())
    index.name = "month_end"
    return index


def parse_goyal_monthly(rows: list[list[str | None]]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Monthly sheet rows -> float frame indexed by month end; 'NaN'/blank -> NaN.

    Timing contract: the row labelled YYYYMM carries the workbook's value DATED that month
    (end-of-month level, or flow over the month). It is not a real-time vintage; usage lags
    are applied separately by ``lag_months``.
    """
    header = [str(c).strip() if c is not None else "" for c in rows[0]]
    if header[0] != "yyyymm":
        raise ValueError("Monthly sheet must start with yyyymm")
    columns = header[1:]
    missing_expected = [c for c in EXPECTED if c not in columns]
    if missing_expected:
        raise ValueError(f"Monthly sheet lacks columns {missing_expected}")
    keys, values = [], []
    for row in rows[1:]:
        if not row or row[0] is None or not str(row[0]).strip():
            continue
        key = str(row[0]).strip()
        if not re.fullmatch(r"\d{6}", key):
            raise ValueError(f"unexpected month label {key!r}")
        cells = list(row[1 : len(header)]) + [None] * (len(header) - len(row))
        parsed = []
        for cell in cells[: len(columns)]:
            text = "" if cell is None else str(cell).strip()
            parsed.append(np.nan if text in ("", "NaN", "NA", "#N/A") else float(text))
        keys.append(key)
        values.append(parsed)
    frame = pd.DataFrame(np.array(values, dtype=np.float64), index=month_end(keys), columns=columns)
    if not frame.index.is_monotonic_increasing or frame.index.has_duplicates:
        raise ValueError("Goyal monthly index not strictly increasing")
    expected_months = pd.date_range(frame.index[0], frame.index[-1], freq="ME")
    if len(expected_months) != len(frame):
        raise ValueError("Goyal monthly index has gaps")
    metadata = dict(
        columns=columns,
        missing_code="text 'NaN' (or blank) -> NaN",
        missing_cells_by_column={c: int(n) for c, n in frame.isna().sum().items()},
        units={c: UNITS.get(c, "undocumented") for c in columns},
        conversion="none: workbook values are stored as given (rates already decimal)",
    )
    return frame, metadata


def derive(frame: pd.DataFrame) -> pd.DataFrame:
    """Documented derived predictors (Goyal-Welch 2008 definitions); same dating as inputs."""
    out = pd.DataFrame(index=frame.index)
    out["dp"] = np.log(frame["D12"]) - np.log(frame["Index"])
    out["ep"] = np.log(frame["E12"]) - np.log(frame["Index"])
    out["tms"] = frame["lty"] - frame["tbl"]
    out["dfy"] = frame["BAA"] - frame["AAA"]
    return out


def lag_months(frame: pd.DataFrame, lags: int | Mapping[str, int] = 1) -> pd.DataFrame:
    """Usage-lag a monthly frame: the row at month end t holds the value DATED t - k.

    ``lags`` is one k for every column or a per-column mapping (unlisted columns use 1).
    Requires a gap-free month-end index so that a row shift equals a calendar-month shift.
    Timing contract: output at t depends only on input rows dated <= t - k (k >= 1).
    """
    index = pd.DatetimeIndex(frame.index)
    if len(index) and len(pd.date_range(index[0], index[-1], freq="ME")) != len(index):
        raise ValueError("lag_months requires a gap-free month-end index")
    if not all(ts == ts + pd.offsets.MonthEnd(0) for ts in index):
        raise ValueError("lag_months requires month-end timestamps")
    per_column = {c: (lags if isinstance(lags, int) else int(lags.get(c, 1))) for c in frame}
    if any(k < 1 for k in per_column.values()):
        raise ValueError("usage lags must be at least one month")
    return pd.DataFrame({c: frame[c].shift(k) for c, k in per_column.items()}, index=index)


def parse_fred_csv(text: str, series: str) -> tuple[pd.Series, dict[str, Any]]:
    """FRED fredgraph CSV -> month-end Series in FRED's own units; '.'/blank -> NaN.

    FRED monthly observations are dated on the first of the month and refer to the whole
    month (averages of daily yields, or the monthly CPI level); they are re-indexed to the
    month end. Timing contract: value dated month m covers month m.
    """
    lines = [line for line in text.splitlines() if line.strip()]
    header = [h.strip() for h in lines[0].split(",")]
    if header[0] not in ("observation_date", "DATE") or header[1] != series:
        raise ValueError(f"unexpected FRED header {header}")
    dates, values = [], []
    for line in lines[1:]:
        date, _, value = line.partition(",")
        dates.append(date.strip())
        value = value.strip()
        values.append(np.nan if value in ("", ".") else float(value))
    days = pd.to_datetime(dates, format="%Y-%m-%d")
    if not all(d.day == 1 for d in days):
        raise ValueError("FRED monthly observations must be dated on the first")
    index = pd.DatetimeIndex(days.to_period("M").to_timestamp(how="end").normalize())
    index.name = "month_end"
    data = pd.Series(values, index=index, name=series, dtype=np.float64)
    missing = int(data.isna().sum())
    return data, dict(missing_cells=missing, missing_code="'.' or blank -> NaN")


# --------------------------------------------------------------------------------------
# Acquisition
# --------------------------------------------------------------------------------------


def fetch_with_name(url: str) -> tuple[bytes, str]:
    """Download an explicitly authorized source; return bytes and attachment file name."""
    # urllib's default User-Agent on purpose: FRED drops connections that send a bare
    # browser-like agent string (observed 2026-11-23), while Google Drive accepts either.
    with urllib.request.urlopen(url, timeout=120) as response:
        payload = response.read()
        disposition = response.headers.get("Content-Disposition", "") or ""
    match = re.search(r'filename="?([^";]+)"?', disposition)
    if not isinstance(payload, bytes):
        raise TypeError("download did not return bytes")
    return payload, match.group(1) if match else ""


def _retry(
    label: str,
    action: Callable[[], Any],
    sleep: Callable[[float], None],
    failures: list[str],
) -> Any:
    for attempt in range(3):
        try:
            return action()
        except Exception as error:
            failures.append(f"{label} attempt {attempt + 1}/3: {type(error).__name__}: {error}")
            LOGGER.warning(failures[-1])
            if attempt == 2:
                raise RuntimeError(f"hard stop 5: {label} failed three attempts") from error
            sleep(float(2**attempt))
    raise AssertionError("unreachable")


def _record(path: Path, frame: pd.DataFrame | pd.Series) -> dict[str, Any]:
    return dict(
        rows=len(frame),
        first_date=frame.index.min().date().isoformat(),
        last_date=frame.index.max().date().isoformat(),
        sha256=digest(path),
    )


def acquire(
    root: Path,
    *,
    download: Callable[[str], tuple[bytes, str]] = fetch_with_name,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Immutable macro snapshot. Goyal failure after three attempts stops (no substitute)."""
    directory = root / TARGET
    if directory.exists():
        raise FileExistsError("macro snapshot is immutable; never overwrite")
    failures: list[str] = []

    def goyal() -> tuple[bytes, str, pd.DataFrame, dict[str, Any], list[str]]:
        raw, name = download(GOYAL_URL)
        if not re.fullmatch(r"PredictorData\d{4}\.xlsx", name):
            raise ValueError(f"unexpected Goyal file name {name!r}")
        frame, meta = parse_goyal_monthly(read_xlsx_sheet(raw, "Monthly"))
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            sheets = ElementTree.fromstring(archive.read("xl/workbook.xml")).find("m:sheets", NS)
            names = [str(s.get("name")) for s in (sheets if sheets is not None else [])]
            core = archive.read("docProps/core.xml").decode("utf-8")
        modified = re.search(r"<dcterms:modified[^>]*>([^<]+)<", core)
        meta["workbook_sheets"] = names
        meta["workbook_core_modified"] = modified.group(1) if modified else "absent"
        return raw, name, frame, meta, names

    raw, filename, frame, meta, _ = _retry("Goyal workbook", goyal, sleep, failures)
    french_last = pd.Timestamp(
        json.loads((root / FRENCH_MANIFEST).read_text("utf-8"))["files"]["industry49m.parquet"][
            "last_date"
        ]
    )
    fred: dict[str, tuple[bytes, pd.Series, dict[str, Any]]] = {}
    if frame.index[-1] < french_last:
        for series in FRED_SERIES:

            def one(series: str = series) -> tuple[bytes, pd.Series, dict[str, Any]]:
                payload, _ = download(FRED_URL + series)
                data, info = parse_fred_csv(payload.decode("utf-8-sig"), series)
                return payload, data, info

            fred[series] = _retry(f"FRED {series}", one, sleep, failures)
    downloaded = datetime.now(UTC).isoformat()
    directory.mkdir(parents=True)
    (directory / filename).write_bytes(raw)
    frame.to_parquet(directory / "goyal_monthly.parquet")
    derived = derive(frame)
    derived.to_parquet(directory / "goyal_monthly_derived.parquet")
    manifest: dict[str, Any] = dict(
        study="Study 4 stage 1 (A1 data acquisition)",
        downloaded_at_utc=downloaded,
        inspection="format/units/missing codes and count/date metadata only; no performance",
        primary=dict(
            source="Amit Goyal, 'Updated data' link for Goyal and Welch (2008, RFS)",
            homepage=GOYAL_HOME,
            link_on_homepage=GOYAL_LINK,
            download_url=GOYAL_URL,
            archive=filename,
            archive_sha256=digest(directory / filename),
            vintage_label=filename.removesuffix(".xlsx")
            + " ('Updated data (up to 2025)'; from 2022 lty from FRED, ltr/corpr from"
            " Bloomberg indices, per the homepage)",
            sheet="Monthly",
            real_time_vintage=False,
            derivations=DERIVATIONS,
            **meta,
        ),
        files={
            "goyal_monthly.parquet": _record(directory / "goyal_monthly.parquet", frame),
            "goyal_monthly_derived.parquet": _record(
                directory / "goyal_monthly_derived.parquet", derived
            ),
        },
        failures=failures,
    )
    if fred:
        table = pd.concat([data for _, data, _ in fred.values()], axis=1)
        sources = {}
        for series, (payload, data, info) in fred.items():
            csv_name = f"fred_{series}.csv"
            (directory / csv_name).write_bytes(payload)
            sources[series] = dict(
                url=FRED_URL + series,
                file=csv_name,
                sha256=digest(directory / csv_name),
                first_date=data.first_valid_index().date().isoformat(),
                last_date=data.last_valid_index().date().isoformat(),
                **info,
            )
        table.to_parquet(directory / "fred_secondary.parquet")
        manifest["files"]["fred_secondary.parquet"] = _record(
            directory / "fred_secondary.parquet", table
        )
        manifest["secondary"] = dict(
            label="SECONDARY / EXTENSION DATA - not merged into the Goyal file",
            reason=(
                f"Goyal Monthly ends {frame.index[-1].date()} before French {french_last.date()}"
            ),
            units="FRED native units: yields in percent per annum; CPI index levels",
            vintage=(
                "FRED current vintage at downloaded_at_utc (revisable; not ALFRED "
                "real-time); CPIAUCNS is not seasonally adjusted, CPIAUCSL is"
            ),
            series=sources,
        )
    (directory / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return manifest


# --------------------------------------------------------------------------------------
# Audit statistics (availability and consistency only)
# --------------------------------------------------------------------------------------


def availability(frame: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """First/last non-missing month and missing counts inside that range per column."""
    out = {}
    for column in frame.columns:
        series = frame[column]
        first, last = series.first_valid_index(), series.last_valid_index()
        if first is None or last is None:
            out[str(column)] = dict(first="never", last="never", rows=0, internal_missing=0)
            continue
        inner = series.loc[first:last]
        out[str(column)] = dict(
            first=first.strftime("%Y-%m"),
            last=last.strftime("%Y-%m"),
            rows=int(inner.notna().sum()),
            internal_missing=int(inner.isna().sum()),
        )
    return out


def compare(a: pd.Series, b: pd.Series) -> dict[str, Any]:
    """Audit statistics for two aligned monthly series, including +-1 month dating checks."""
    out: dict[str, Any] = {}
    for shift in (-1, 0, 1):
        joined = pd.concat([a, b.shift(shift)], axis=1).dropna()
        diff = (joined.iloc[:, 0] - joined.iloc[:, 1]).abs()
        out[f"shift_{shift:+d}"] = dict(
            months=len(joined),
            median_abs_diff=float(diff.median()),
            max_abs_diff=float(diff.max()),
            share_gt_10bp=float((diff > 1e-3).mean()),
            correlation=float(joined.corr().iloc[0, 1]),
        )
    joined = pd.concat([a, b], axis=1).dropna()
    out["overlap"] = [joined.index[0].strftime("%Y-%m"), joined.index[-1].strftime("%Y-%m")]
    return out


def audit(root: Path) -> dict[str, Any]:
    directory = root / TARGET
    goyal = pd.read_parquet(directory / "goyal_monthly.parquet")
    derived = pd.read_parquet(directory / "goyal_monthly_derived.parquet")
    french = pd.read_parquet(root / "data/study4/french49m/factorsm.parquet")
    out: dict[str, Any] = dict(
        goyal_range=[goyal.index[0].strftime("%Y-%m"), goyal.index[-1].strftime("%Y-%m")],
        goyal_rows=len(goyal),
        availability=availability(goyal),
        derived_availability=availability(derived),
        french_last=french.index[-1].strftime("%Y-%m"),
        gap_months_goyal_to_french=len(pd.date_range(goyal.index[-1], french.index[-1], freq="ME"))
        - 1,
        rfree_vs_french_rf=compare(goyal["Rfree"], french["RF"]),
        crsp_spvw_vs_french_mkt=compare(goyal["CRSP_SPvw"], french["Mkt-RF"] + french["RF"]),
    )
    gkx = ["dp", "ep", "b/m", "ntis", "tbl", "tms", "dfy", "svar"]
    combined = pd.concat([goyal, derived], axis=1)
    lagged = lag_months(combined[gkx], 1)
    out["gkx8_first_month_all_available_lag1"] = (
        lagged.dropna().index[0].strftime("%Y-%m") if not lagged.dropna().empty else "never"
    )
    out["gkx8_last_month_all_available_lag1_within_goyal"] = (
        lagged.dropna().index[-1].strftime("%Y-%m")
    )
    fred_path = directory / "fred_secondary.parquet"
    if fred_path.exists():
        fred = pd.read_parquet(fred_path)
        out["fred_availability"] = availability(fred)
        pairs = {
            "tbl_vs_TB3MS": ("tbl", "TB3MS"),
            "AAA_vs_AAA": ("AAA", "AAA"),
            "BAA_vs_BAA": ("BAA", "BAA"),
            "lty_vs_GS10": ("lty", "GS10"),
        }
        checks: dict[str, Any] = {}
        for name, (g, f) in pairs.items():
            checks[name] = compare(goyal[g], fred[f] / 100.0)
            recent = pd.concat([goyal[g], fred[f] / 100.0], axis=1).loc["2022-01-31":].dropna()
            recent_diff = (recent.iloc[:, 0] - recent.iloc[:, 1]).abs()
            checks[name]["since_2022_max_abs_diff"] = float(recent_diff.max())
            checks[name]["since_2022_share_exact_1e-9"] = float((recent_diff < 1e-9).mean())
        for cpi in ("CPIAUCNS", "CPIAUCSL"):
            checks[f"infl_vs_{cpi}_pct_change"] = compare(goyal["infl"], fred[cpi].pct_change())
        out["goyal_vs_fred"] = checks
    return out


def main(argv: list[str]) -> None:
    logging.basicConfig(level=logging.INFO)
    root = Path.cwd()
    command = argv[1] if len(argv) > 1 else "acquire"
    if command == "acquire":
        manifest = acquire(root)
        LOGGER.info("macro files: %s", json.dumps(manifest["files"], indent=2))
    elif command == "audit":
        sys.stdout.write(json.dumps(audit(root), indent=2) + "\n")
    else:
        raise SystemExit("usage: acquire_macro.py [acquire|audit]")


if __name__ == "__main__":
    main(sys.argv)
