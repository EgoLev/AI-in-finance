"""Trading calendars are observed snapshot dates, never inferred business-day offsets."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date, timedelta

import pandas as pd

from aatc import ASSETS


def trading_calendar(frames: Mapping[str, pd.DataFrame]) -> pd.DatetimeIndex:
    """Return the common full-snapshot ETF calendar, failing rather than intersecting dates."""
    calendar = pd.DatetimeIndex(frames[ASSETS[0]].index)
    if calendar.empty or calendar.tz is not None:
        raise ValueError("calendar must be nonempty and tz-naive")
    if not calendar.is_unique or not calendar.is_monotonic_increasing:
        raise ValueError("calendar must be sorted and unique")
    if any(not frames[ticker].index.equals(calendar) for ticker in ASSETS):
        raise ValueError("ETF calendars must be identical")
    return calendar.copy()


def next_trading_day(calendar: pd.DatetimeIndex, when: date | str | pd.Timestamp) -> pd.Timestamp:
    """Return the first observed trading date strictly after when, or fail at snapshot end."""
    position = int(calendar.searchsorted(pd.Timestamp(when), side="right"))
    if position == len(calendar):
        raise ValueError("no next trading day within the snapshot")
    return calendar[position]


def good_friday(year: int) -> date:
    """Compute the Gregorian Good Friday closure for a calendar year (no market observations)."""
    # Gregorian computus, valid for the entire research interval.
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    ell = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * ell) // 451
    month, day0 = divmod(h + ell - 7 * m + 114, 31)
    return date(year, month, day0 + 1) - timedelta(days=2)


def required_closures(start: date, end: date) -> tuple[pd.Timestamp, ...]:
    """Return pre-specified exceptional and Good Friday closures within the snapshot range."""
    special = [
        date.fromisoformat(value)
        for value in ("2007-01-02", "2012-10-29", "2012-10-30", "2018-12-05", "2025-01-09")
    ]
    dates = special + [good_friday(year) for year in range(start.year, end.year + 1)]
    return tuple(pd.Timestamp(value) for value in sorted(dates) if start <= value <= end)
