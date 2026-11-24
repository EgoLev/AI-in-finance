"""Study 4 A2: read-only audit of the Kenneth French international listing.

The audit parses the public Data Library index and the linked details pages (metadata only:
titles, file names, stated date ranges and stated data sources). It downloads return files only
when the index lists international INDUSTRY portfolios, and then seals them: raw zip plus parquet,
inspection limited to hashes, row counts, column names and date bounds. No return values are
summarised anywhere in this module.

Usage (repository root):
    uv run --frozen python scripts/study45_data/verify_intl.py audit
    uv run --frozen python scripts/study45_data/verify_intl.py audit --download-sealed
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import io
import json
import logging
import re
import time
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

LOGGER = logging.getLogger("verify_intl")
LIBRARY = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/"
INDEX_URL = LIBRARY + "data_library.html"
USER_AGENT = "Mozilla/5.0 (compatible; research-data-audit)"
REPORT = Path("docs/study4/data-audit-intl-listing.json")
SEALED = Path("data/study4/sealed_intl")
ATTEMPTS = 3
# Order matters: the more specific names are matched first ("Asia Pacific ex Japan" before Japan).
REGIONS = (
    ("Developed ex US", "Developed ex US"),
    ("Asia Pacific ex Japan", "Asia Pacific ex Japan"),
    ("Developed", "Developed"),
    ("European", "Europe"),
    ("Europe", "Europe"),
    ("Japanese", "Japan"),
    ("Japan", "Japan"),
    ("North American", "North America"),
    ("North America", "North America"),
    ("Emerging", "Emerging"),
    ("Country Portfolios", "International countries (per-country files)"),
    ("Index Portfolios", "International index (EAFE-weighted countries)"),
)
SORT_KEYS = (
    ("Book-to-Market", "B/M"),
    ("Operating Profitability", "OP"),
    ("Investment", "Inv"),
    ("Momentum", "Mom"),
)
# Read-only HEAD probes for plausible unlisted names; a 404 is evidence, not proof, of absence.
PROBES = (
    "Developed_3_Factors_CSV.zip",  # control: listed file, expected to exist
    "Developed_49_Industry_Portfolios_CSV.zip",
    "Developed_ex_US_10_Industry_Portfolios_CSV.zip",
    "Europe_10_Industry_Portfolios_CSV.zip",
    "Japan_10_Industry_Portfolios_CSV.zip",
    "Emerging_10_Industry_Portfolios_CSV.zip",
    "International_Industry_Portfolios_CSV.zip",
)
MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"


def sha256_bytes(payload: bytes) -> str:
    """Hash opaque bytes; no decoding of observations."""
    return hashlib.sha256(payload).hexdigest()


def canonical_sha256(value: Any) -> str:
    """Hash of the canonical JSON form (sorted keys, two-space indent, trailing newline)."""
    text = json.dumps(value, indent=2, sort_keys=True) + "\n"
    return sha256_bytes(text.encode("utf-8"))


def page_text(raw: str) -> str:
    """Visible text of an HTML page: scripts, styles and comments removed, one line per block."""
    text = re.sub(r"(?is)<script.*?</script>|<style.*?</style>|<!--.*?-->", " ", raw)
    text = re.sub(r"(?i)<br\s*/?>|</p>|</tr>|</li>|</h\d>|</div>", "\n", text)
    text = html.unescape(re.sub(r"<[^>]+>", " ", text))
    lines = (re.sub(r"\s+", " ", line).strip() for line in text.splitlines())
    return "\n".join(line for line in lines if line)


def _inline(fragment: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", fragment))).strip()


def classify(title: str, files: list[str]) -> dict[str, Any]:
    """Region, frequency, portfolio count and sort definition from a listing title only.

    Factor files carry no portfolio count. Titles without "[Daily]" and without "_Daily" in the
    file name are monthly files (the details pages state their monthly and annual ranges).
    """
    region = next((name for key, name in REGIONS if key in title), "US (domestic)")
    daily = "[Daily]" in title or any("_daily" in name.lower() for name in files)
    leading = re.match(r"\s*(\d+)\s", title)
    if "Industry" in title:
        sort = "Industry"
    elif "Factor" in title:
        sort = "Factors (Mom)" if "Momentum" in title else "Factors"
    elif "B/M, E/P, CE/P" in title:
        sort = "Value/growth: B/M, E/P, CE/P, D/P (top/bottom 30%, per country)"
    else:
        parts = (["Size"] if "Size" in title else []) + [
            short for key, short in SORT_KEYS if key in title
        ]
        sort = " x ".join(parts) if parts else "unclassified"
    return dict(
        region=region,
        frequency="daily" if daily else "monthly",
        n_portfolios=int(leading.group(1)) if leading else None,
        sort=sort,
        industry="Industry" in title,
        ex_dividends="ex. Dividends" in title or any("Wout_Div" in name for name in files),
    )


def parse_listing(raw: str) -> list[dict[str, Any]]:
    """Every downloadable entry of the index in document order.

    An entry is a bold title followed by its zip links (in the same bold element or in following
    bold TXT/CSV elements) and an optional "Details" page link. Bold elements whose text is only
    TXT/CSV contribute links to the current entry; bold headings without zip links are dropped.
    Each entry records whether it lies after the index's ``International`` anchor.
    """
    anchors = [(m.start(), m.group(1)) for m in re.finditer(r'<a\s+name="([^"]+)"', raw, re.I)]
    international = next((pos for pos, name in anchors if name == "International"), None)
    token = re.compile(r'(?is)<b>(.*?)</b>|href="(Data_Library/[^"]+\.html)"')
    entries: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for match in token.finditer(raw):
        if match.group(2) is not None:
            if current is not None and current["details"] is None:
                current["details"] = match.group(2)
            continue
        inner = match.group(1)
        links = re.findall(r'href="(?:[^"]*/)?(ftp/[^"]+\.zip)"', inner, re.I)
        text = _inline(inner)
        if text in {"", "TXT", "CSV"}:
            if current is not None:
                current["files"].extend(link.removeprefix("ftp/") for link in links)
            continue
        section = next((name for pos, name in reversed(anchors) if pos < match.start()), None)
        current = dict(
            title=text,
            files=[link.removeprefix("ftp/") for link in links],
            details=None,
            section_anchor=section,
            international=international is not None and match.start() > international,
        )
        entries.append(current)
    listed = []
    for entry in entries:
        if not entry["files"]:
            continue
        entry.update(classify(entry["title"], entry["files"]))
        entry["urls"] = [LIBRARY + "ftp/" + name for name in entry["files"]]
        listed.append(entry)
    return listed


def sentences(flat: str, pattern: str) -> list[str]:
    """Sentences of flattened text that match a regular expression (split at '. ' + capital)."""
    parts = re.split(r"(?<=\.)\s+(?=[A-Z])", flat)
    return [part.strip() for part in parts if re.search(pattern, part)]


def details_metadata(raw: str) -> dict[str, Any]:
    """Stated return ranges and stated raw-data sources of a details page (text only)."""
    text = page_text(raw)
    flat = re.sub(r"\s+", " ", text)
    ranges = {}
    pattern = re.compile(
        r"(Daily|Monthly|Annual)\s+Returns:\s*(.+?)(?=(?:Daily|Monthly|Annual)\s+Returns:"
        r"|Construction:|Country|$)"
    )
    for match in pattern.finditer(flat):
        ranges.setdefault(match.group(1).lower(), match.group(2).strip())
    sources = sentences(
        flat,
        r"\b(?:raw data|Bloomberg|Morgan Stanley|International Finance Corporation|"
        r"Datastream|Compustat|Worldscope|CRSP)\b",
    )
    title = text.splitlines()[0] if text else ""
    return dict(title=title, stated_ranges=ranges, stated_sources=sources)


def vintage(raw: str) -> dict[str, Any]:
    """The index's own vintage statements (no table values are read)."""
    flat = re.sub(r"\s+", " ", page_text(raw))
    statements = sentences(flat, r"\b(?:FIZ|CIZ)\b")
    month = re.search(
        rf"routine update.*?({MONTHS})\s*(?:<[^>]+>|\s|&nbsp;)*(\d{{4}})", raw, re.I | re.S
    )
    intl = sentences(flat, r"raw data are from")
    return dict(
        current_research_returns=statements,
        routine_update_table_header=f"{month.group(1)} {month.group(2)}" if month else None,
        international_country_index_source=intl,
    )


def fetch(url: str, *, method: str = "GET") -> tuple[int, bytes]:
    """One read-only HTTP request; HTTP errors return their status, network errors status 0."""
    request = urllib.request.Request(url, method=method, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return int(response.status), bytes(response.read())
    except urllib.error.HTTPError as error:
        return int(error.code), b""
    except OSError as error:
        LOGGER.warning("%s %s: %s", method, url, error)
        return 0, b""


def fetch_ok(
    url: str,
    *,
    get: Callable[[str], tuple[int, bytes]] = fetch,
    sleep: Callable[[float], None] = time.sleep,
) -> bytes:
    """GET with three attempts and exponential backoff; the third failure is hard stop 5."""
    for attempt in range(ATTEMPTS):
        try:
            status, payload = get(url)
            if status == 200 and payload:
                return payload
            raise ValueError(f"HTTP {status}")
        except (OSError, ValueError) as error:
            LOGGER.warning("%s attempt %d/%d: %s", url, attempt + 1, ATTEMPTS, error)
            if attempt == ATTEMPTS - 1:
                raise RuntimeError("hard stop 5: download failed after three attempts") from error
            sleep(float(2**attempt))
    raise AssertionError("unreachable")


def parse_monthly_block(text: str) -> pd.DataFrame:
    """First YYYYMM block of a French CSV, values exactly as stated by the vendor.

    No unit conversion, sentinel handling or statistic is applied (sealed inspection rule).
    """
    lines = text.splitlines()
    start = next(
        i
        for i, line in enumerate(lines)
        if re.fullmatch(r"\d{6}", line.split(",")[0].strip()) is not None
    )
    header = next(line for line in reversed(lines[:start]) if line.lstrip().startswith(","))
    rows = []
    for line in lines[start:]:
        if re.fullmatch(r"\d{6}", line.split(",")[0].strip()) is None:
            break
        rows.append(next(csv.reader([line])))
    columns = [s.strip() for s in next(csv.reader([header]))][1:]
    index = pd.to_datetime([row[0].strip() for row in rows], format="%Y%m")
    frame = pd.DataFrame([[float(v) for v in row[1:]] for row in rows], index=index)
    frame.columns = columns
    frame.index.name = "month"
    return frame


def acquire_sealed(
    root: Path,
    entries: list[dict[str, Any]],
    *,
    get: Callable[[str], tuple[int, bytes]] = fetch,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Immutable sealed snapshot of monthly CSV industry files; refuses to overwrite.

    Inspection is limited to sha256, row counts, column names and date bounds.
    """
    directory = root / SEALED
    if directory.exists():
        raise FileExistsError("sealed international snapshot is immutable; never overwrite")
    wanted = [
        (entry["title"], name)
        for entry in entries
        if entry["international"] and entry["industry"] and entry["frequency"] == "monthly"
        for name in entry["files"]
        if not name.endswith("_TXT.zip")
    ]
    if not wanted:
        raise ValueError("no international monthly industry CSV files listed")
    acquired = []
    for title, name in wanted:
        url = LIBRARY + "ftp/" + name
        raw = fetch_ok(url, get=get, sleep=sleep)
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            members = [m for m in archive.namelist() if m.lower().endswith(".csv")]
            if len(members) != 1:
                raise ValueError(f"{name}: expected exactly one vendor CSV")
            frame = parse_monthly_block(archive.read(members[0]).decode("utf-8-sig"))
        acquired.append((title, name, url, raw, frame))
    directory.mkdir(parents=True)
    manifest: dict[str, Any] = dict(
        study="Study 4 sealed confirmation (A2)",
        sealed=True,
        downloaded_at_utc=datetime.now(UTC).isoformat(),
        inspection="hashes, row counts, column names and date bounds only; no value statistics",
        stored_values="first monthly block exactly as stated by the vendor (no conversion)",
        files={},
        archives={},
    )
    for title, name, url, raw, frame in acquired:
        (directory / name).write_bytes(raw)
        parquet = name.removesuffix(".zip") + ".parquet"
        frame.to_parquet(directory / parquet)
        manifest["archives"][name] = dict(
            title=title, source_url=url, sha256=sha256_bytes((directory / name).read_bytes())
        )
        manifest["files"][parquet] = dict(
            archive=name,
            rows=len(frame),
            columns=list(frame.columns),
            first_date=frame.index.min().strftime("%Y-%m"),
            last_date=frame.index.max().strftime("%Y-%m"),
            sha256=sha256_bytes((directory / parquet).read_bytes()),
        )
    (directory / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return manifest


def verify_manifest(directory: Path) -> None:
    """Recompute every recorded sha256 of a sealed directory; raises on any mismatch."""
    manifest = json.loads((directory / "manifest.json").read_text("utf-8"))
    if manifest.get("sealed") is not True:
        raise ValueError("manifest is not marked sealed")
    for group in ("archives", "files"):
        for name, record in manifest[group].items():
            if sha256_bytes((directory / name).read_bytes()) != record["sha256"]:
                raise ValueError(f"sha256 mismatch: {name}")


def build_report(
    get: Callable[[str], tuple[int, bytes]] = fetch,
    head: Callable[[str], tuple[int, bytes]] | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Fetch the index and international details pages read-only; return the listing report."""
    accessed = datetime.now(UTC).isoformat()
    raw_bytes = fetch_ok(INDEX_URL, get=get, sleep=sleep)
    raw = raw_bytes.decode("cp1252", "replace")
    entries = parse_listing(raw)
    intl = [e for e in entries if e["international"]]
    details = {}
    for link in sorted({e["details"] for e in intl if e["details"]}):
        url = LIBRARY + link
        page = fetch_ok(url, get=get, sleep=sleep)
        text = page.decode("cp1252", "replace")
        details[link] = dict(url=url, sha256=sha256_bytes(page), **details_metadata(text))
        sleep(1.0)
    probe = head or (lambda url: fetch(url, method="HEAD"))
    probes = {}
    for name in PROBES:
        probes[name] = probe(LIBRARY + "ftp/" + name)[0]
        sleep(1.0)
    directory_status = get(LIBRARY + "ftp/")[0]
    report: dict[str, Any] = dict(
        purpose="Study 4 A2: does the French library list international INDUSTRY portfolios?",
        accessed_at_utc=accessed,
        index=dict(url=INDEX_URL, sha256=sha256_bytes(raw_bytes), bytes=len(raw_bytes)),
        vintage=vintage(raw),
        ftp_directory_listing=dict(url=LIBRARY + "ftp/", http_status=directory_status),
        head_probes_unlisted_names=dict(
            note="read-only HEAD requests; 404 is evidence of absence only for these exact names",
            status=probes,
        ),
        counts=dict(
            entries_total=len(entries),
            entries_international=len(intl),
            files_international=sum(len(e["files"]) for e in intl),
            industry_entries_international=sum(e["industry"] for e in intl),
            industry_entries_any_region=sum(e["industry"] for e in entries),
            industry_entries_non_us=sum(
                e["industry"] and e["region"] != "US (domestic)" for e in entries
            ),
        ),
        international_entries=intl,
        us_industry_entries=[
            dict(title=e["title"], files=e["files"]) for e in entries if e["industry"]
        ],
        details_pages=details,
    )
    report["listing_sha256"] = canonical_sha256(
        dict(entries=report["international_entries"], industries=report["us_industry_entries"])
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    audit = sub.add_parser("audit")
    audit.add_argument("--download-sealed", action="store_true")
    args = parser.parse_args()
    root = Path.cwd()
    report = build_report()
    target = root / REPORT
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(report, indent=2) + "\n")
    LOGGER.info("listing report written: %s counts=%s", target, report["counts"])
    if report["counts"]["industry_entries_non_us"] == 0:
        LOGGER.info("no international industry portfolios listed; nothing downloaded")
    elif args.download_sealed:
        LOGGER.info("sealed manifest: %s", acquire_sealed(root, report["international_entries"]))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
