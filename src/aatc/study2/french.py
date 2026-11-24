"""Official French acquisition/units checks only; no fitted models or performance statistics."""

from __future__ import annotations

import csv
import io
import json
import logging
import time
import urllib.request
import zipfile
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from aatc.study2.seal import digest

LOGGER = logging.getLogger(__name__)
SOURCES = {
    "market": "F-F_Research_Data_Factors_daily_CSV.zip",
    "industry49": "49_Industry_Portfolios_Daily_CSV.zip",
}
BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"


def parse_daily(text: str, cutoff: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Select the first daily block only; percent to decimal, vendor missing sentinels to NaN.

    Rows after cutoff are discarded before serialization; no return summary is computed.
    For industry files this is the labelled average-value-weighted return block, never the
    subsequent equal-weighted block. Negative valid returns are retained.
    """
    lines = text.splitlines()
    start = next(
        i
        for i, line in enumerate(lines)
        if len(line.split(",")[0].strip()) == 8 and line.split(",")[0].strip().isdigit()
    )
    header = next(line for line in reversed(lines[:start]) if line.lstrip().startswith(","))
    rows = []
    for line in lines[start:]:
        key = line.split(",")[0].strip()
        if not (len(key) == 8 and key.isdigit()):
            break
        rows.append(next(csv.reader([line])))
    columns = [s.strip() for s in next(csv.reader([header]))][1:]
    values = np.array([[float(v) for v in row[1:]] for row in rows], dtype=np.float64)
    index = pd.to_datetime([row[0].strip() for row in rows], format="%Y%m%d")
    frame = pd.DataFrame(values, index=index, columns=columns).loc[:cutoff]
    frame.index.name = "date"
    sentinels = frame.isin([-99.99, -999.0])
    metadata = dict(
        source_units="percent (French daily return-file convention)",
        stored_units="decimal simple daily return",
        conversion="divide by 100 after replacing -99.99 and -999 with NaN",
        missing_codes=[-99.99, -999.0],
        missing_code_cells=int(sentinels.to_numpy().sum()),
        selected_block="first daily return block; industries are value-weighted",
        columns=columns,
        source_preamble="\n".join(lines[: start - 1]).strip(),
    )
    return frame.mask(sentinels) / 100.0, metadata


def fetch(url: str) -> bytes:
    """Download an explicitly authorized official source; no observational analysis."""
    with urllib.request.urlopen(url, timeout=120) as response:
        payload = response.read()
    if not isinstance(payload, bytes):
        raise TypeError("official download did not return bytes")
    return payload


def acquire_french(
    root: Path,
    *,
    download: Callable[[str], bytes] = fetch,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Immutable full-history snapshot through cutoff; validate format, units and missing codes."""
    directory = root / "data/study2/french"
    if directory.exists():
        raise FileExistsError("French acquisition is immutable; never overwrite")
    manifest: dict[str, Any] = dict(
        study="A1",
        downloaded_at_utc=datetime.now(UTC).isoformat(),
        cutoff="2026-11-13",
        files={},
        sources={},
        inspection="format/units/missing codes and count/date metadata only; no performance",
    )
    acquired = {}
    for name, filename in SOURCES.items():
        url = BASE + filename
        for attempt in range(3):
            try:
                raw = download(url)
                with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                    members = [s for s in archive.namelist() if s.lower().endswith(".csv")]
                    if len(members) != 1:
                        raise ValueError("expected exactly one vendor CSV")
                    text = archive.read(members[0]).decode("utf-8-sig")
                frame, checks = parse_daily(text, manifest["cutoff"])
                expected = 4 if name == "market" else 49
                if len(frame.columns) != expected or frame.empty:
                    raise ValueError("unexpected daily schema")
                if name == "industry49" and "Value Weighted" not in checks["source_preamble"]:
                    raise ValueError("industry return block not identified as value weighted")
                acquired[name] = (filename, raw, frame, checks, url)
                break
            except Exception as error:
                LOGGER.warning("French %s attempt %d/3: %s", name, attempt + 1, error)
                if attempt == 2:
                    raise RuntimeError(
                        "hard stop 5: French download failed three attempts"
                    ) from error
                sleep(float(2**attempt))
    directory.mkdir(parents=True)
    for name, (filename, raw, frame, checks, url) in acquired.items():
        (directory / filename).write_bytes(raw)
        parquet = name + ".parquet"
        frame.to_parquet(directory / parquet)
        manifest["files"][parquet] = dict(
            ticker="French-" + name,
            rows=len(frame),
            first_date=frame.index.min().date().isoformat(),
            last_date=frame.index.max().date().isoformat(),
            sha256=digest(directory / parquet),
        )
        manifest["sources"][name] = dict(
            url=url,
            archive=filename,
            archive_sha256=digest(directory / filename),
            **checks,
        )
    (directory / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return manifest


def acquire_ten(root: Path) -> dict[str, Any]:
    """D-060 immutable ten-industry acquisition; no forecaster or return-performance analysis."""
    directory = root / "data/study2/french10"
    if directory.exists():
        raise FileExistsError("ten-industry snapshot is immutable")
    filename = "10_Industry_Portfolios_Daily_CSV.zip"
    for attempt in range(3):
        try:
            raw = fetch(BASE + filename)
            with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                member = next(n for n in archive.namelist() if n.lower().endswith(".csv"))
                frame, checks = parse_daily(archive.read(member).decode("utf-8-sig"), "2026-11-13")
            if len(frame.columns) != 10 or "Value Weighted" not in checks["source_preamble"]:
                raise ValueError("expected ten value-weighted daily industries")
            break
        except Exception as error:
            if attempt == 2:
                raise RuntimeError("hard stop 5: ten-industry acquisition failed") from error
            time.sleep(float(2**attempt))
    directory.mkdir(parents=True)
    (directory / filename).write_bytes(raw)
    frame.to_parquet(directory / "industry10.parquet")
    metadata = dict(
        decision="D-060 [human]",
        downloaded_at_utc=datetime.now(UTC).isoformat(),
        source_url=BASE + filename,
        archive=filename,
        archive_sha256=digest(directory / filename),
        checks=checks,
        files={
            "industry10.parquet": dict(
                ticker="French-industry10",
                rows=len(frame),
                first_date=frame.index.min().date().isoformat(),
                last_date=frame.index.max().date().isoformat(),
                sha256=digest(directory / "industry10.parquet"),
            )
        },
    )
    (directory / "manifest.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return metadata


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    LOGGER.info("French metadata: %s", acquire_french(Path.cwd()))
