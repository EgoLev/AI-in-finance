"""Study 4 stage 1: immutable French MONTHLY snapshot plus metadata-level audit statistics.

Downloads the official Kenneth French monthly 49-industry file (average value-weighted
monthly block only) and the monthly Fama-French research factors (first block only).
No model is fitted and no performance statistic is computed; the audit reports only
consistency statistics between the monthly files and the already committed daily snapshot
(data/study2/french) plus feature-availability counts.

Usage (from the repository root):
    uv run --frozen python scripts/study45_data/acquire_french_monthly.py acquire
    uv run --frozen python scripts/study45_data/acquire_french_monthly.py audit
"""

from __future__ import annotations

import csv
import io
import json
import logging
import sys
import time
import zipfile
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from aatc.study2.french import BASE, fetch
from aatc.study2.seal import digest

LOGGER = logging.getLogger(__name__)
TARGET = Path("data/study4/french49m")
VW_BLOCK = "Average Value Weighted Returns -- Monthly"
SOURCES = {
    "industry49m": ("49_Industry_Portfolios_CSV.zip", VW_BLOCK, 49),
    "factorsm": ("F-F_Research_Data_Factors_CSV.zip", None, 4),
}
MISSING_CODES = (-99.99, -999.0)
HALF_ROUNDING_UNIT = 0.5e-4  # Two decimals in percent, expressed in decimal returns.


def _is_month_key(line: str) -> bool:
    key = line.split(",")[0].strip()
    return len(key) == 6 and key.isdigit()


def month_end_index(keys: list[str]) -> pd.DatetimeIndex:
    """Map YYYYMM labels to calendar month-end timestamps (the month the return accrues in).

    Timing contract: a value labelled YYYYMM covers the whole calendar month and is known
    at that month's end; the index is that month end (e.g. 192607 -> 1926-07-31).
    """
    periods = pd.PeriodIndex(pd.to_datetime(keys, format="%Y%m"), freq="M")
    index = pd.DatetimeIndex(periods.to_timestamp(how="end").normalize())
    index.name = "month_end"
    return index


def parse_monthly(text: str, block: str | None) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Parse one monthly block of a French CSV; percent to decimal, sentinels to NaN.

    ``block`` is the exact block title (e.g. the average value-weighted monthly block);
    ``None`` selects the first block of YYYYMM rows (the monthly factor block). The parse
    stops at the first non-YYYYMM row, so annual and equal-weighted blocks are never read.
    Timing contract: row YYYYMM is the simple return over that calendar month, indexed by
    its month end.
    """
    lines = text.splitlines()
    if block is None:
        start = next(i for i, line in enumerate(lines) if _is_month_key(line))
        title = "first monthly block"
    else:
        title_at = next(i for i, line in enumerate(lines) if line.strip() == block)
        start = next(i for i in range(title_at + 1, len(lines)) if _is_month_key(lines[i]))
        title = block
    header = next(line for line in reversed(lines[:start]) if line.lstrip().startswith(","))
    columns = [s.strip() for s in next(csv.reader([header]))][1:]
    rows: list[list[str]] = []
    for line in lines[start:]:
        if not _is_month_key(line):
            break
        rows.append([s.strip() for s in next(csv.reader([line]))])
    if any(len(row) != len(columns) + 1 for row in rows):
        raise ValueError("ragged monthly rows")
    values = np.array([[float(v) for v in row[1:]] for row in rows], dtype=np.float64)
    frame = pd.DataFrame(values, index=month_end_index([r[0] for r in rows]), columns=columns)
    if not frame.index.is_monotonic_increasing or frame.index.has_duplicates:
        raise ValueError("monthly index not strictly increasing")
    sentinels = frame.isin(list(MISSING_CODES))
    preamble_end = next(i for i, line in enumerate(lines) if line.strip()) if lines else 0
    preamble = "\n".join(
        line.strip() for line in lines[preamble_end:start] if line.strip() and "," not in line
    )
    metadata: dict[str, Any] = dict(
        selected_block=title,
        source_units="percent per month",
        stored_units="decimal simple monthly return",
        conversion="replace -99.99 and -999 with NaN, then divide by 100",
        missing_codes=list(MISSING_CODES),
        missing_code_cells=int(sentinels.to_numpy().sum()),
        missing_code_cells_by_column={c: int(n) for c, n in sentinels.sum().items() if int(n) > 0},
        columns=columns,
        source_preamble=preamble,
    )
    return frame.mask(sentinels) / 100.0, metadata


def read_zip_csv(raw: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        members = [s for s in archive.namelist() if s.lower().endswith(".csv")]
        if len(members) != 1:
            raise ValueError("expected exactly one vendor CSV")
        return archive.read(members[0]).decode("utf-8-sig")


def acquire(
    root: Path,
    *,
    download: Callable[[str], bytes] = fetch,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Immutable monthly snapshot; three attempts with backoff, then hard stop 5."""
    directory = root / TARGET
    if directory.exists():
        raise FileExistsError("French monthly snapshot is immutable; never overwrite")
    manifest: dict[str, Any] = dict(
        study="Study 4 stage 1 (A1 data acquisition)",
        downloaded_at_utc=datetime.now(UTC).isoformat(),
        files={},
        sources={},
        inspection="format/units/missing codes and count/date metadata only; no performance",
    )
    acquired = {}
    for name, (filename, block, width) in SOURCES.items():
        url = BASE + filename
        for attempt in range(3):
            try:
                raw = download(url)
                frame, checks = parse_monthly(read_zip_csv(raw), block)
                if len(frame.columns) != width or frame.empty:
                    raise ValueError("unexpected monthly schema")
                if "CRSP database" not in checks["source_preamble"]:
                    raise ValueError("vintage line missing from preamble")
                acquired[name] = (filename, raw, frame, checks, url)
                break
            except Exception as error:
                LOGGER.warning("French %s attempt %d/3: %s", name, attempt + 1, error)
                if attempt == 2:
                    raise RuntimeError(
                        "hard stop 5: French monthly download failed three attempts"
                    ) from error
                sleep(float(2**attempt))
    directory.mkdir(parents=True)
    for name, (filename, raw, frame, checks, url) in acquired.items():
        (directory / filename).write_bytes(raw)
        parquet = name + ".parquet"
        frame.to_parquet(directory / parquet)
        manifest["files"][parquet] = dict(
            rows=len(frame),
            columns=len(frame.columns),
            first_date=frame.index.min().date().isoformat(),
            last_date=frame.index.max().date().isoformat(),
            sha256=digest(directory / parquet),
        )
        vintage = checks["source_preamble"].splitlines()[0]
        manifest["sources"][name] = dict(
            url=url,
            archive=filename,
            archive_sha256=digest(directory / filename),
            vintage_note=vintage,
            **checks,
        )
    (directory / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return manifest


# --------------------------------------------------------------------------------------
# Audit statistics (consistency and availability only; no return summaries)
# --------------------------------------------------------------------------------------


def compound_daily(daily: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compound daily simple returns to calendar months; a month with any NaN day is NaN.

    Returns (compounded, day_counts). Timing contract: the month-end label covers all
    trading days in that calendar month.
    """
    key = daily.index.to_period("M").to_timestamp(how="end").normalize()
    grouped = (1.0 + daily).groupby(key)
    compounded = grouped.prod(min_count=1) - 1.0
    complete = daily.notna().groupby(key).all()
    compounded = compounded.where(complete)
    compounded.index.name = "month_end"
    return compounded, daily.notna().groupby(key).sum()


def difference_stats(
    monthly: pd.DataFrame, daily: pd.DataFrame, *, rounded_fields: int = 1
) -> dict[str, Any]:
    """Compare reported monthly returns with daily returns from the same calendar month.

    Each rounded field contributes up to half a rounding unit per observation on both
    sides. Use endpoint products for the daily interval (gross returns are positive).
    """
    daily = daily.loc[:, list(monthly.columns)]
    compounded, day_counts = compound_daily(daily)
    half_width = rounded_fields * HALF_ROUNDING_UNIT
    common = monthly.index.intersection(compounded.index)
    m = monthly.loc[common]
    c = compounded.loc[common]
    both = m.notna() & c.notna()
    diff = (m - c).abs().where(both)
    stacked = diff.stack().dropna()
    worst = stacked.sort_values(ascending=False).head(10)
    per_col = diff.max()
    only_monthly = m.notna() & c.isna()
    only_daily = int((m.isna() & c.notna()).to_numpy().sum())
    # Retain the original first-order approximation as a comparison with the exact envelope.
    approximate_bound = (day_counts.loc[common] + 1) * half_width * 1.1
    beyond_approximate = (diff > approximate_bound).stack().loc[stacked.index]
    lower, _ = compound_daily(daily - half_width)
    upper, _ = compound_daily(daily + half_width)
    # Keep touching endpoints inside the envelope despite floating-point roundoff.
    tolerance = 1e-12
    outside = ((m + half_width + tolerance) < lower.loc[common]) | (
        (m - half_width - tolerance) > upper.loc[common]
    )
    beyond = outside.stack().loc[stacked.index]
    years = stacked.index.get_level_values(0).year
    periods = {
        "1926-1974": (years <= 1974),
        "1975-1989": (years >= 1975) & (years <= 1989),
        "1990-2026": (years >= 1990),
    }
    return dict(
        common_months=len(common),
        compared_cells=len(stacked),
        cells_unavailable=int(both.size - len(stacked)),
        cells_monthly_only=int(only_monthly.to_numpy().sum()),
        monthly_only_months_by_column={
            col: only_monthly.index[only_monthly[col]].strftime("%Y-%m").tolist()
            for col in only_monthly
            if only_monthly[col].any()
        },
        cells_daily_only=only_daily,
        median_abs_diff=float(stacked.median()),
        mean_abs_diff=float(stacked.mean()),
        max_abs_diff=float(stacked.max()),
        share_gt_1bp=float((stacked > 1e-4).mean()),
        share_gt_10bp=float((stacked > 1e-3).mean()),
        share_beyond_rounding_bound=float(beyond.mean()),
        cells_beyond_rounding_bound=int(beyond.sum()),
        share_beyond_approximate_bound=float(beyond_approximate.mean()),
        cells_beyond_approximate_bound=int(beyond_approximate.sum()),
        share_gt_10bp_by_period={
            k: float((stacked[mask] > 1e-3).mean()) for k, mask in periods.items()
        },
        share_beyond_rounding_bound_by_period={
            k: float(beyond[mask].mean()) for k, mask in periods.items()
        },
        share_beyond_approximate_bound_by_period={
            k: float(beyond_approximate[mask].mean()) for k, mask in periods.items()
        },
        median_abs_diff_by_period={k: float(stacked[mask].median()) for k, mask in periods.items()},
        max_abs_diff_by_column={k: float(v) for k, v in per_col.items()},
        worst10=[
            dict(month=idx[0].strftime("%Y-%m"), column=str(idx[1]), abs_diff=float(v))
            for idx, v in worst.items()
        ],
    )


def full_window(available: pd.DataFrame, window: int) -> pd.DataFrame:
    """True at month end t iff months t-window+1..t are all available (inclusive window).

    Timing contract: uses only availability flags dated <= t.
    """
    return available.astype(int).rolling(window).sum() == window


def feature_windows(avail_m: pd.DataFrame, avail_d: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Availability as of decision month end t. Inputs share a gap-free month-end index."""
    return dict(
        beta60_monthly=full_window(avail_m, 60),
        mom_12_2_monthly=full_window(avail_m, 11).shift(2, fill_value=False),
        vol12_daily=full_window(avail_d, 12),
        ivol_daily_1m=avail_d,
        maxret_daily_1m=avail_d,
    )


def decision_eligibility(windows: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Require every feature window at the same decision month end."""
    masks = iter(windows.values())
    ready = next(masks)
    for mask in masks:
        ready = ready & mask
    return ready


def target_eligibility(features_ready: pd.DataFrame, returns: pd.DataFrame) -> pd.DataFrame:
    """A return in month m is usable only with features ready at the close of month m-1."""
    prior_decisions = features_ready.shift(freq=pd.offsets.MonthEnd())
    prior_decisions = prior_decisions.reindex(
        index=returns.index, columns=returns.columns, fill_value=False
    )
    return prior_decisions & returns.notna()


def period_counts(
    targets_ready: pd.DataFrame, periods: dict[str, tuple[str, str]]
) -> dict[str, dict[str, int]]:
    """Count target months and industry-months per period.

    A target month m counts an industry iff its features are ready at decision month end
    m-1 and its return in month m is present. Periods are inclusive YYYY-MM target months.
    """
    per_month = targets_ready.sum(axis=1)
    out = {}
    for name, (start, end) in periods.items():
        window = per_month.loc[pd.Timestamp(start) : pd.Timestamp(end) + pd.offsets.MonthEnd(0)]
        out[name] = dict(
            target_months=len(window),
            target_months_with_any_industry=int((window > 0).sum()),
            industry_months=int(window.sum()),
            min_industries=int(window.min()),
            max_industries=int(window.max()),
        )
    return out


def audit(root: Path, test_ends: tuple[str, ...] = ("2026-02", "2026-09")) -> dict[str, Any]:
    """Consistency (monthly vs compounded daily) and feature-availability statistics."""
    monthly_dir = root / TARGET
    daily_dir = root / "data/study2/french"
    ind_m = pd.read_parquet(monthly_dir / "industry49m.parquet")
    fac_m = pd.read_parquet(monthly_dir / "factorsm.parquet")
    ind_d = pd.read_parquet(daily_dir / "industry49.parquet")
    fac_d = pd.read_parquet(daily_dir / "market.parquet")
    mkt_m = pd.DataFrame({"Mkt": fac_m["Mkt-RF"] + fac_m["RF"], "RF": fac_m["RF"]})
    mkt_d = pd.DataFrame({"Mkt": fac_d["Mkt-RF"] + fac_d["RF"], "RF": fac_d["RF"]})
    out: dict[str, Any] = dict(
        industry=difference_stats(ind_m, ind_d),
        market_rf={
            "Mkt": difference_stats(mkt_m[["Mkt"]], mkt_d, rounded_fields=2),
            "RF": difference_stats(mkt_m[["RF"]], mkt_d),
        },
        columns_equal=list(ind_m.columns) == list(ind_d.columns),
        monthly_range=[ind_m.index.min().strftime("%Y-%m"), ind_m.index.max().strftime("%Y-%m")],
        daily_range=[ind_d.index.min().date().isoformat(), ind_d.index.max().date().isoformat()],
        factors_range=[fac_m.index.min().strftime("%Y-%m"), fac_m.index.max().strftime("%Y-%m")],
        factor_missing_cells=int(fac_m.isna().to_numpy().sum()),
    )
    # Availability per industry: monthly return present / every trading day present.
    avail_m = ind_m.notna()
    daily_months = ind_d.index + pd.offsets.MonthEnd(0)
    avail_d = ind_d.notna().groupby(daily_months).all().reindex(ind_m.index, fill_value=False)
    first_return = {c: ind_m[c].first_valid_index() for c in ind_m.columns}
    out["industries_starting_after_first_month"] = {
        c: d.strftime("%Y-%m") for c, d in first_return.items() if d != ind_m.index[0]
    }
    gap_months: dict[str, dict[str, list[str]]] = {"monthly": {}, "daily": {}}
    for label, avail in (("monthly", avail_m), ("daily", avail_d)):
        for c in ind_m.columns:
            missing = avail[c].loc[first_return[c] :]
            missing = missing[~missing]
            if len(missing):
                gap_months[label][c] = [d.strftime("%Y-%m") for d in missing.index]
    out["internal_gap_months_after_first_return"] = gap_months
    # The market inputs have no missing month or day, so only industries bind.
    windows = feature_windows(avail_m, avail_d)
    features_ready = decision_eligibility(windows)
    targets_ready = target_eligibility(features_ready, ind_m)
    earliest, latest = {}, {}
    for feature, ready in windows.items():
        firsts = [ready[c][ready[c]].index.min() for c in ind_m.columns]
        earliest[feature] = min(firsts).strftime("%Y-%m")
        latest[feature] = max(firsts).strftime("%Y-%m")
    out["first_month_by_feature_earliest_industry"] = earliest
    out["first_month_by_feature_latest_industry"] = latest
    count = features_ready.sum(axis=1)
    first_decision = count[count > 0].index[0]
    out["first_month_any_industry_all_features"] = first_decision.strftime("%Y-%m")
    out["industries_at_first_decision_month"] = int(count.loc[first_decision])
    out["first_month_all49_all_features"] = (
        count[count == 49].index[0].strftime("%Y-%m") if (count == 49).any() else "never"
    )
    out["months_after_first_all49_with_fewer_than_49"] = [
        d.strftime("%Y-%m")
        for d in count.loc[count[count == 49].index[0] :][lambda s: s < 49].index
    ]
    by_year = count.groupby(count.index.year).agg(["min", "max"])
    out["industries_with_all_features_by_year_minmax"] = {
        int(y): [int(r["min"]), int(r["max"])] for y, r in by_year.iterrows() if y <= 1976
    }
    decision_years = count.gt(0).groupby(count.index.year).sum()
    out["first_calendar_year_all_12_months_any_industry"] = int(
        decision_years[decision_years == 12].index[0]
    )
    target_count = targets_ready.sum(axis=1)
    first_target = target_count[target_count > 0].index[0]
    out["first_target_month_any_industry"] = first_target.strftime("%Y-%m")
    target_years = target_count.gt(0).groupby(target_count.index.year).sum()
    first_year = int(target_years[target_years == 12].index[0])
    periods = {"train": (f"{first_year}-01", "1974-12"), "validation": ("1975-01", "1989-12")}
    periods.update({f"test_to_{e}": ("1990-01", e) for e in test_ends})
    out["first_full_target_year"] = first_year
    out["period_counts_by_target_month"] = period_counts(targets_ready, periods)
    out["all_ready_counts_by_month"] = count
    return out


def main(argv: list[str]) -> None:
    logging.basicConfig(level=logging.INFO)
    root = Path.cwd()
    command = argv[1] if len(argv) > 1 else "acquire"
    if command == "acquire":
        manifest = acquire(root)
        LOGGER.info("French monthly files: %s", json.dumps(manifest["files"], indent=2))
    elif command == "audit":
        result = audit(root)
        result.pop("all_ready_counts_by_month")
        sys.stdout.write(json.dumps(result, indent=2, default=str) + "\n")
    else:
        raise SystemExit("usage: acquire_french_monthly.py [acquire|audit]")


if __name__ == "__main__":
    main(sys.argv)
