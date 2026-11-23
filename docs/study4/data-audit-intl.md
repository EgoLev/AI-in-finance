# Study 4 A2: international industry portfolios in the Kenneth French Data Library

Status: availability audit for a sealed confirmation universe. No return file was downloaded,
no model was trained, and no return value was read.
Accessed: 2026-11-23. The machine-readable record (`data-audit-intl-listing.json`, in this
folder) was written at 2026-11-23T18:25:37Z UTC.
Agent: Claude (Opus 5.5), Study 4 stage 1, sub-agent A2.
Tool: `scripts/study45_data/verify_intl.py audit`. It reads the pages only and downloads return
files only if international industry portfolios are listed.

## Answer

**Non-US industry portfolios are absent from the captured index.**
It lists 311 downloadable entries. All 31 industry entries are in the US research section:
5, 10, 12, 17, 30, 38, 48 and 49 industries, each as monthly, `[ex. Dividends]` and `[Daily]`
files, plus `[Old Specification]` for every size except 49. None of the 163 entries (322 files)
after the index's `International` anchor is an industry file. The raw HTML after that anchor
contains no "industr", "sector", "SIC" or "GICS" string. Because nothing qualifies,
`data/study4/sealed_intl/` was not created.

## Evidence (pages read, read-only)

| Page | What it showed |
|---|---|
| https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html | Full listing. 245,761 bytes, sha256 `dd48316327898aea2e3ad3dd070b34c3325ce3b25ced7f719245efd5ad36146a` |
| https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/ | HTTP 403. The file directory cannot be listed, so unlisted files cannot be enumerated |
| 28 distinct `Data_Library/*.html` detail pages linked from international entries | Stated date ranges, construction, region membership and data sources. The JSON records these pages' URLs, SHA-256 hashes and parsed metadata in `details_pages` |
| HEAD requests on `ftp/` names | Control `Developed_3_Factors_CSV.zip` returned 200. `Developed_49_Industry_Portfolios_CSV.zip`, `Developed_ex_US_10_Industry_Portfolios_CSV.zip`, `Europe_10_Industry_Portfolios_CSV.zip`, `Japan_10_Industry_Portfolios_CSV.zip`, `Emerging_10_Industry_Portfolios_CSV.zip` and `International_Industry_Portfolios_CSV.zip` returned 404 |

The JSON lists every international entry: title, file names, URLs, region, frequency, portfolio
count, sort definition and details link. `listing_sha256` covers the canonical JSON encoding of
the international entries and the US industry entries. The checksum test verifies the saved
artifact's internal consistency.

## Every international file offered (2026-11-23)

Each entry is offered as a TXT zip and a CSV zip, unless noted. Returns are in US dollars, as the
developed and emerging details pages state.

### International Research Returns (value/growth sorts, countries as units)

| File | Content | Frequency | Stated range |
|---|---|---|---|
| `F-F_International_Countries.zip` | Per-country value (top 30 %) and growth (bottom 30 %) portfolios on B/M, E/P, CE/P and D/P, plus country market. Formed each December, value-weighted | monthly + annual | January 1975 (or later) to December 2025 |
| `F-F_International_Countries_Wout_Div.zip` | Same, excluding dividends | monthly + annual | same |
| `F-F_International_Indices.zip` | Same sorts aggregated across countries with EAFE + Canada weights. Regions: Major Markets, Europe x/UK, Europe w/UK, UK, Scandinavia, Asia Pacific | monthly + annual | January 1975 to December 2025 |
| `F-F_International_Indices_Wout_Div.zip` | Same, excluding dividends | monthly + annual | same |

These four entries have one zip each (no TXT/CSV pair). Country inception dates stated on the
index-portfolio page: Australia, Belgium, Switzerland, Germany, Spain, France, Great Britain,
Hong Kong, Italy, Japan, Netherlands, Norway, Sweden and Singapore 1975; Canada 1977;
Austria 1987; Finland and New Zealand 1988; Denmark 1989; Ireland 1991; Malaysia 1994-2001;
Portugal 2008; Greece 2008-2013; Israel 2011. That table has no US row. The number of columns
in each file was not determined, because the files were not downloaded.

### Developed Markets: six regions

The regions are Developed, Developed ex US, Europe, Japan, Asia Pacific ex Japan and
North America. Each region has 14 monthly entries and 11 daily entries:

| Sort (portfolios) | Monthly | Daily |
|---|---|---|
| Fama/French 3 Factors; 5 Factors; Momentum factor (Mom) | yes | yes |
| Size x B/M: 6 (2x3), 25 (5x5) | yes | yes |
| Size x OP: 6, 25 | yes | yes |
| Size x Inv: 6, 25 | yes | yes |
| Size x Momentum: 6, 25 | yes | yes |
| 32 (2x4x4): Size x B/M x OP; Size x B/M x Inv; Size x OP x Inv | yes | no |

Stated ranges:
- Monthly: July 1990 to September 2026.
- Momentum-based monthly: December 1990 to September 2026.
- Daily: 1990-07-01 to 2026-09-30.
- Momentum-based daily: from 1990-12-01.
- Annual: 1991 to 2025.

The file-name pattern is `<Region>_<...>_{TXT,CSV}.zip`, for example `Developed_ex_US_3_Factors_CSV.zip`
or `Europe_25_Portfolios_ME_Prior_12_2_CSV.zip`. The JSON has the exact names.

Region membership, from the check-mark table on `Data_Library/f-f_3developed.html`:
- The United States is in **Developed** and **North America** only.
- Canada is in Developed, Developed ex US and North America.
- Europe: Austria, Belgium, Switzerland, Germany, Denmark, Spain, Finland, France,
  Great Britain, Greece, Ireland, Italy, Netherlands, Norway, Portugal and Sweden.
- Asia Pacific ex Japan: Australia, Hong Kong, New Zealand and Singapore.

### Emerging Markets (monthly only)

| Entry | Stated monthly range |
|---|---|
| Fama/French Emerging 5 Factors | July 1989 to September 2026 |
| Emerging Momentum Factor (Mom) | January 1990 to September 2026 |
| 6 Size x B/M (2x3) | July 1989 to September 2026 |
| 6 Size x OP | July 1991 to September 2026 |
| 6 Size x Inv | July 1992 to September 2026 |
| 6 Size x Mom | January 1990 to September 2026 |
| 4 B/M x OP (2x2) | July 1991 to September 2026 |
| 4 OP x Inv | July 1992 to September 2026 |
| 4 B/M x Inv | July 1992 to September 2026 |

Countries as currently stated: Brazil, Chile, China, Colombia, Czech Republic, Egypt, Greece,
Hungary, India, Indonesia, Malaysia, Mexico, Kuwait, Peru, Philippines, Poland, Qatar,
Saudi Arabia, South Africa, South Korea, Taiwan, Thailand, Turkey and United Arab Emirates.

## Vintage statements of the library (as read on 2026-11-23)

- **US files**, from the index "Current Research Returns" note:
  - CRSP's Legacy Format (FIZ) files were discontinued after the December 2024 data release.
  - Starting with the January 2025 data release, US research returns use CRSP Flat File
    Format 2.0 (CIZ).
  - In CIZ, monthly returns are compounded daily returns, with dividends reinvested on their
    ex-dates.
  - The index's routine-update table is headed **September 2026**; its values were not read.
  - The index also says that since September 2021 the library uses CRSP-provided CRSP/Compustat
    links.
  - Per-file CRSP database dates (from the file headers) were not read, because A2 downloaded
    no US file.
- **International country/index value-growth files**: "The raw data are from Morgan Stanley
  Capital International for 1975 to 2006 and from Bloomberg for 2007 to present" (index page).
  Their stated range ends December 2025.
- **Emerging files**: "The raw data incorporate data from both International Finance Corporation
  and Bloomberg for 1989 to 1994 and from Bloomberg for 1995 to present" (Emerging details pages).
- **Developed and regional files**:
  - No data vendor is stated on any page read.
  - No mention of Compustat Global, Datastream or Worldscope was found on the international pages.
  - Stated ranges end on 2026-09-30.
- **Terms**: the index states no data license or terms of use. Apart from the copyright footer,
  the only rights statement is an HTML source comment about the site's images and code.

## Could not be determined

- Whether files exist that are not linked from the index. The `ftp/` listing is forbidden (403),
  and HEAD probes cover six guessed names only.
- The column counts and country lists inside the country/index zips, and file-header vintages.
  No return file was downloaded.
- The data vendor for the Developed and regional files.

## Alternatives for a sealed confirmation (no recommendation)

### (a) No sealed universe: the untouched 1990+ test period is the decisive test

Under this option, the design is fixed without test data, and the test period, as stated in the
Study 4 brief, is the only out-of-sample evidence.
- Pros:
  - No new data source, vendor or format risk.
  - The result stays directly comparable with the design universe.
  - No additional multiple-testing burden.
- Cons:
  - One universe gives no independent replication.
  - The period is untouched by this project, but not by the literature. Industry momentum was
    published by Moskowitz and Grinblatt (1999), and Gu, Kelly and Xiu (stocks to 2016) are cited
    in the brief. Design priors may therefore reflect published findings from part of the test
    period.
  - No second chance if the period is unusual.

### (b) French international SORTED portfolios (they exist; they are not industries)

Candidates independent of US stocks:
- Developed ex US, Europe, Japan and Asia Pacific ex Japan, each with:
  - 6/25 Size x B/M, Size x OP, Size x Inv and Size x Mom portfolios, monthly and daily from
    July 1990 (momentum from December 1990) to September 2026;
  - 32 three-way sorts, monthly.
- Emerging 6 and 4 sorts, monthly from 1989-1992 to September 2026.
- Country/index value-growth files: B/M, E/P, CE/P and D/P, January 1975 to December 2025.
  Countries or regions act as assets here.

What this would test: whether the allocation method transfers to a different cross-section of
value-weighted non-US equity portfolios. It would not test industry rotation.
- Pros:
  - Same vendor, file format and conventions as the US panel, so parser reuse is possible.
  - Free.
  - Non-US stocks.
  - Monthly data through September 2026.
  - Easy to seal by the Study 2 pattern.
- Cons:
  - Not industries, so a different economic object. The portfolios are built to spread on a
    characteristic and are rebalanced each June (December for the country files).
  - Momentum-sorted portfolios are sorted on past returns, so any momentum-type signal is
    partly built into the assets.
  - Shorter history (1990+), with no pre-1990 period in the same universe.
  - These portfolios are the published Fama-French (2012) and later factor-literature objects.
  - The country/index files end in December 2025, change vendor in 2006/2007 (MSCI to
    Bloomberg), and their country set changes over time.

Rejected for independence: Developed and North America files (they include US stocks, per the
membership table).

### (c) Other free international industry sources

**None verified.** Network access for this task was limited to the French Data Library, so no
other provider page was read. Under the brief's rule, no such source can be listed as an option.
Leads that a separately authorized step could check (coverage, frequency, history, licence and
independence all unverified): MSCI sector or industry index pages; STOXX Europe 600 supersector
indices; regional sector UCITS ETFs; JKP Global Factor Data; LSEG Datastream industry indices
(subscription, so likely not free).

Rejected as non-independent (verified from the French index): US 5, 10, 12, 17, 30, 38 and 48
industry files, and all `[ex. Dividends]`, `[Daily]` and `[Old Specification]` variants including
the 49-industry ones. They regroup the same CRSP NYSE/AMEX/NASDAQ stocks as the US 49-industry
panel, so their returns are mechanically related to it.

### (d) Construct industry portfolios from licensed non-US security-level data with historical industry classifications

Unverified and requires a paid license.
