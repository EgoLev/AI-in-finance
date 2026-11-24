"""Study 4 A2: offline tests of the French international listing audit (synthetic HTML only)."""

from __future__ import annotations

import importlib.util
import io
import json
import zipfile
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.unit


def load() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "verify_intl", ROOT / "scripts/study45_data/verify_intl.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


INDEX = """
<html><body>
<a name="Research"></a>
<b>Industry Portfolios</b><br/>
<b>49 Industry Portfolios</b>
&nbsp;<b><a href="ftp/49_Industry_Portfolios_TXT.zip">TXT</a></b>
&nbsp;<b><a href="ftp/49_Industry_Portfolios_CSV.zip">CSV</a></b>
&nbsp;<a href="Data_Library/det_49_ind_port.html">Details</a><br/>
<b>49 Industry Portfolios [Daily]</b>
&nbsp;<b><a href="ftp/49_Industry_Portfolios_daily_CSV.zip">CSV</a></b><br/>
<b><font><a name="International"></a>International Research Returns Data</font></b>
<b><a href="ftp/F-F_International_Countries.zip">Country Portfolios formed on B/M,
 E/P, CE/P, and D/P</a></b> <a href="Data_Library/int_country_port_formed.html">Details</a>
<b><font><a name="Developed"></a>Developed Markets Factors and Returns</font></b>
<a href="Data_Library/details_main.html">Details</a>
<b>Fama/French Asia Pacific ex Japan 3 Factors [Daily]</b>
&nbsp;<b><a href="ftp/Asia_Pacific_ex_Japan_3_Factors_Daily_TXT.zip">TXT</a></b>
&nbsp;<b><a href="ftp/Asia_Pacific_ex_Japan_3_Factors_Daily_CSV.zip">CSV</a></b>
&nbsp;<a href="Data_Library/f-f_3developed.html">Details</a><br/>
<b>25 Portfolios Formed on Size and Momentum (5 x 5)</b><br/>
<b>25 European Portfolios Formed on Size and Momentum (5 x 5)</b>
&nbsp;<b><a href="ftp/Europe_25_Portfolios_ME_Prior_12_2_CSV.zip">CSV</a></b><br/>
<b>4 Emerging Market Portfolios Formed on Book-to-Market and Investment (2 x 2)</b>
&nbsp;<b><a href="ftp/Emerging_Markets_4_Portfolios_BE-ME_INV_CSV.zip">CSV</a></b><br/>
</body></html>
"""


def test_listing_parser_regions_sorts_and_international_flag() -> None:
    module = load()
    entries = module.parse_listing(INDEX)
    titles = [entry["title"] for entry in entries]
    assert "Industry Portfolios" not in titles  # heading without files is dropped
    assert "25 Portfolios Formed on Size and Momentum (5 x 5)" not in titles
    by_title = {entry["title"]: entry for entry in entries}
    us = by_title["49 Industry Portfolios"]
    assert us["international"] is False and us["industry"] is True
    assert us["region"] == "US (domestic)" and us["n_portfolios"] == 49
    assert us["files"] == ["49_Industry_Portfolios_TXT.zip", "49_Industry_Portfolios_CSV.zip"]
    assert us["details"] == "Data_Library/det_49_ind_port.html"
    assert by_title["49 Industry Portfolios [Daily]"]["frequency"] == "daily"
    country = by_title["Country Portfolios formed on B/M, E/P, CE/P, and D/P"]
    assert country["international"] is True and country["frequency"] == "monthly"
    assert country["files"] == ["F-F_International_Countries.zip"]
    assert country["sort"].startswith("Value/growth") and country["n_portfolios"] is None
    apxj = by_title["Fama/French Asia Pacific ex Japan 3 Factors [Daily]"]
    assert (apxj["region"], apxj["frequency"], apxj["sort"]) == (
        "Asia Pacific ex Japan",
        "daily",
        "Factors",
    )
    assert apxj["section_anchor"] == "Developed"
    assert apxj["details"] == "Data_Library/f-f_3developed.html"
    europe = by_title["25 European Portfolios Formed on Size and Momentum (5 x 5)"]
    assert (europe["region"], europe["n_portfolios"], europe["sort"]) == (
        "Europe",
        25,
        "Size x Mom",
    )
    emerging = by_title[
        "4 Emerging Market Portfolios Formed on Book-to-Market and Investment (2 x 2)"
    ]
    assert (emerging["region"], emerging["sort"]) == ("Emerging", "B/M x Inv")
    assert not any(entry["industry"] for entry in entries if entry["international"])


def test_listing_parser_detects_an_international_industry_entry() -> None:
    module = load()
    html = INDEX.replace(
        "</body>",
        '<b>10 European Industry Portfolios</b> <b><a href="ftp/Europe_10_Ind_CSV.zip">CSV</a></b>'
        "</body>",
    )
    found = [e for e in module.parse_listing(html) if e["international"] and e["industry"]]
    assert [(e["region"], e["n_portfolios"], e["files"]) for e in found] == [
        ("Europe", 10, ["Europe_10_Ind_CSV.zip"])
    ]


def test_details_page_ranges_sources_and_index_vintage() -> None:
    module = load()
    page = (
        "<html><title>Detail</title><script>var x = 'Monthly Returns: 1900';</script>"
        "<b>Monthly Returns:</b><br/>July 1989 &ndash; September, 2026<br/>"
        "<b>Annual Returns:</b> 1990&ndash;2025<br/><b>Construction:</b> text.<br/>"
        "Data: The raw data incorporate data from Bloomberg for 1995 to present. Other.</html>"
    )
    meta = module.details_metadata(page)
    assert meta["stated_ranges"] == {
        "monthly": "July 1989 – September, 2026",
        "annual": "1990–2025",
    }
    assert meta["stated_sources"] == [
        "Data: The raw data incorporate data from Bloomberg for 1995 to present."
    ]
    index = (
        "<p>Beginning with the January 2025 data release, we use the new Flat File Format 2.0 "
        "(CIZ) files. Unrelated sentence.</p>"
        "<p>The raw data are from Morgan Stanley Capital International for 1975 to 2006.</p>"
        "<!-- Begin nested table for routine update -->"
        "<td><font>    September\n <br />2026</font></td>"
    )
    stated = module.vintage(index)
    assert stated["routine_update_table_header"] == "September 2026"
    assert stated["current_research_returns"] == [
        "Beginning with the January 2025 data release, we use the new Flat File Format 2.0 "
        "(CIZ) files."
    ]
    assert stated["international_country_index_source"] == [
        "The raw data are from Morgan Stanley Capital International for 1975 to 2006."
    ]


def vendor_zip() -> bytes:
    text = (
        "Synthetic preamble\n\n  Average Value Weighted Returns -- Monthly\n"
        ",Ind1,Ind2\n199001,   1.00,  -2.00\n199002,   0.50,  -99.99\n\n"
        "  Annual\n,Ind1,Ind2\n1990,   3.00,   4.00\n"
    )
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("Europe_10_Ind.csv", text)
    return buffer.getvalue()


def test_sealed_manifest_hashes_bounds_and_immutability(tmp_path: Path) -> None:
    module = load()
    payload = vendor_zip()
    requested: list[str] = []

    def get(url: str) -> tuple[int, bytes]:
        requested.append(url)
        return 200, payload

    entries = module.parse_listing(
        '<a name="International"></a><b>10 European Industry Portfolios</b>'
        '<b><a href="ftp/Europe_10_Ind_TXT.zip">TXT</a></b>'
        '<b><a href="ftp/Europe_10_Ind_CSV.zip">CSV</a></b>'
    )
    manifest = module.acquire_sealed(tmp_path, entries, get=get, sleep=lambda _: None)
    assert requested == [module.LIBRARY + "ftp/Europe_10_Ind_CSV.zip"]  # TXT twin not fetched
    directory = tmp_path / module.SEALED
    assert manifest["sealed"] is True
    record = manifest["files"]["Europe_10_Ind_CSV.parquet"]
    assert {k: record[k] for k in ("rows", "columns", "first_date", "last_date")} == {
        "rows": 2,
        "columns": ["Ind1", "Ind2"],
        "first_date": "1990-01",
        "last_date": "1990-02",
    }
    assert set(record) == {"archive", "rows", "columns", "first_date", "last_date", "sha256"}
    assert manifest["archives"]["Europe_10_Ind_CSV.zip"]["sha256"] == module.sha256_bytes(payload)
    stored = json.loads((directory / "manifest.json").read_text("utf-8"))
    assert stored == manifest
    module.verify_manifest(directory)
    with pytest.raises(FileExistsError):
        module.acquire_sealed(tmp_path, entries, get=get, sleep=lambda _: None)
    (directory / "Europe_10_Ind_CSV.zip").write_bytes(payload + b"tampered")
    with pytest.raises(ValueError, match="sha256 mismatch"):
        module.verify_manifest(directory)


def test_download_hard_stop_after_three_attempts_with_backoff() -> None:
    module = load()
    waits: list[float] = []
    with pytest.raises(RuntimeError, match="hard stop 5"):
        module.fetch_ok("https://x/y.zip", get=lambda _: (503, b""), sleep=waits.append)
    assert waits == [1.0, 2.0]


def test_committed_listing_artifact_checksum_and_internal_counts() -> None:
    """Check consistency of the saved artifact from the captured index."""
    module = load()
    report = json.loads((ROOT / module.REPORT).read_text("utf-8"))
    recomputed = module.canonical_sha256(
        dict(entries=report["international_entries"], industries=report["us_industry_entries"])
    )
    assert recomputed == report["listing_sha256"]
    counts = report["counts"]
    assert counts["entries_international"] == len(report["international_entries"])
    assert counts["industry_entries_international"] == 0 == counts["industry_entries_non_us"]
    assert not any(entry["industry"] for entry in report["international_entries"])
