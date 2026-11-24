# Study 4 data audit: Welch-Goyal macro predictors (+ FRED secondary extension)

Stage 1, agent A1. Scope is acquisition, format, units, missing codes, dates and
consistency. No model was trained and no predictive statistic was computed. The snapshot
checks use `scripts/study45_data/acquire_macro.py audit` (run 2026-11-23) and the coverage
calculation below.

## Primary source: Goyal "Updated data" workbook

| item | value |
|---|---|
| homepage | `https://sites.google.com/view/agoyal145/` (publications list) |
| link text | under Goyal and Welch (2008, RFS 21(4)): "Updated data (up to 2025) (From 2022, data on lty from FRED, data on ltr/corpr from Bloomberg indices)" |
| link | `https://docs.google.com/spreadsheets/d/1qwpl2R_DNujpU5YUkk8lacP1tTeMb9iJ/edit` (an .xlsx stored in Google Drive) |
| automated download URL | `https://drive.google.com/uc?export=download&id=1qwpl2R_DNujpU5YUkk8lacP1tTeMb9iJ` (HTTP 303 to the file, `Content-Disposition: attachment; filename="PredictorData2025.xlsx"`); succeeded on the first attempt, and an earlier probe download produced identical bytes |
| vintage | **PredictorData2025.xlsx**, workbook `dcterms:modified` 2026-08-18T16:17:12Z; sheets Monthly, Quarterly, Annual |
| retrieved | 2026-11-23T18:30:13Z |
| archive sha256 | `8d210b779442a5a9206702060aac67c1de4283186c0f167ebdb4488d149be872` (485,064 bytes) |
| `goyal_monthly.parquet` | Monthly sheet as given: 1,860 rows, 1871-01-31 .. 2025-12-31, sha256 `ca3e41d27c9443b697c6be41e109a39d38788ef3a469101a36fe34e6cad3f122` |
| `goyal_monthly_derived.parquet` | dp, ep, tms, dfy: 1,860 rows, sha256 `996504094f8c724322c817d811b700e27d719b8e4b46e8523aa4f1adbf308c02` |
| manifest | `data/study4/macro/manifest.json` (`primary`, `secondary`, `files`, `failures` = []) |

The Ivo Welch fallback was not needed and was not downloaded.

Parsing: the workbook is read with a standard-library reader (zip + XML; no formulas
evaluated). Header row: `yyyymm, Index, D12, E12, b/m, tbl, AAA, BAA, lty, ntis, Rfree,
infl, ltr, corpr, svar, csp, CRSP_SPvw, CRSP_SPvwx`. **There is no `CRSPvw` column.** The
market columns are the CRSP **S&P 500** value-weighted returns with (`CRSP_SPvw`) and
without (`CRSP_SPvwx`) dividends. The missing code is the text `NaN`. Index: `month_end`
of the `yyyymm` label. The parser checks that the index has no gaps.

Units are stored as given, with no conversion. All rates are **decimals**, not percent:
- `tbl`, `AAA`, `BAA`, `lty` are decimals per annum (for example 0.0378).
- `Rfree`, `infl`, `ltr`, `corpr` and `CRSP_SP*` are decimals per month.
- `svar` is the sum of squared daily returns.
- `Index`, `D12` and `E12` are S&P 500 index points.
- `b/m` and `ntis` are ratios.

Derived series, same dating as their inputs (Goyal and Welch 2008 definitions):
`dp = log(D12) - log(Index)`, `ep = log(E12) - log(Index)`, `tms = lty - tbl`,
`dfy = BAA - AAA`.

### First / last month and missing counts (Monthly sheet)

There are no internal gaps. "NaN cells" counts all `NaN` cells in 1871-01..2025-12.

| variable | first | last | NaN cells | | variable | first | last | NaN cells |
|---|---|---|---|---|---|---|---|---|
| Index | 1871-01 | 2025-12 | 0 | | Rfree | 1871-02 | 2025-12 | 1 |
| D12 | 1871-01 | 2025-12 | 0 | | infl | 1913-02 | 2025-12 | 505 |
| E12 | 1871-01 | 2025-12 | 0 | | ltr | 1926-01 | 2025-12 | 660 |
| b/m | 1921-03 | 2025-12 | 602 | | corpr | 1926-01 | 2025-12 | 660 |
| tbl | 1920-01 | 2025-12 | 588 | | svar | 1885-02 | 2025-12 | 169 |
| AAA | 1919-01 | 2025-12 | 576 | | csp | 1937-05 | **2002-12** | 1,072 |
| BAA | 1919-01 | 2025-12 | 576 | | CRSP_SPvw | 1926-01 | 2025-12 | 660 |
| lty | 1919-01 | 2025-12 | 576 | | CRSP_SPvwx | 1926-01 | 2025-12 | 660 |
| ntis | 1926-12 | 2025-12 | 671 | | dp / ep | 1871-01 | 2025-12 | 0 |
| tms | 1920-01 | 2025-12 | 588 | | dfy | 1919-01 | 2025-12 | 576 |

`csp` has 796 leading missing months and 276 trailing missing months after 2002-12.
It cannot be used in the validation-to-test design.

### End of data: the critical gap

- **Goyal Monthly last month: 2025-12. French last month: 2026-09. Gap: 9 months
  (2026-01 .. 2026-09) without any Goyal value.**
- Under the proposed lags, the last decision month with all nine macro inputs, including
  `infl`, is 2026-01. The lag-one inputs use values dated 2025-12. The last forecastable
  target month is **2026-02**. With macro data, a Goyal-only test therefore covers target months
  1990-01..2026-02 (434 months). Covering 2026-03..2026-09 (7 more target months) would need
  macro values dated 2026-01..2026-08.
- FRED (below) can extend only `tbl`, `AAA`, `BAA`, `lty` (GS10) and `infl`, through
  2026-10. It **cannot** extend `D12`, `E12`, `b/m`, `ntis` or `svar` (dp, ep, bm, ntis,
  svar). The full macro set therefore cannot be extended past 2025-12 from the authorized
  sources. This is a design decision for the caller; nothing was merged.

## Secondary source: FRED (extension / cross-check only; NOT merged)

Downloaded because Goyal ends before French. Stored separately as `fred_<ID>.csv` plus
`fred_secondary.parquet` (FRED native units: percent per annum for yields, index levels for
CPI; first-of-month observation dates re-indexed to month end). The manifest labels it
`SECONDARY / EXTENSION DATA - not merged into the Goyal file`. Endpoint:
`https://fred.stlouisfed.org/graph/fredgraph.csv?id=<ID>`, retrieved
2026-11-23T18:30:13Z. This is FRED's **current vintage**, not ALFRED real-time data.
Market yields are effectively unrevised. CPIAUCNS (not seasonally adjusted) is normally
not revised. CPIAUCSL (seasonally adjusted) is revised each year.

| series | first | last | missing | sha256 (csv) |
|---|---|---|---|---|
| BAA | 1919-01 | 2026-10 | 0 | `0d7a21abcb6af2a2d7ac83fb6a8941a5e3ad8ddcec913dcff1b7d9d50eed6404` |
| AAA | 1919-01 | 2026-10 | 0 | `0f89a825d20cbc97cda34952c9727a642eda7167625feb5d77d1756f53dec59a` |
| TB3MS | 1934-01 | 2026-10 | 0 | `33fae406051a658c316580f8e8b5e461157e6663bc03b35648cc7cd3e89ee26b` |
| GS10 | 1953-04 | 2026-10 | 0 | `018e609eb98c52ec8d2cf0ea9f8e1450c24974c31cca455cc19717a77703af78` |
| CPIAUCNS | 1913-01 | 2026-10 | 1 (2025-10) | `0e1fc35d62c4b76698418b4e6a8f259ca23407a52bf3f5971597afe0388cadfc` |
| CPIAUCSL | 1947-01 | 2026-10 | 1 (2025-10) | `c9be2d4909ffd28d91f07df5d113151b0fe7ba602144ee6fd453d3bc8426efde` |

`fred_secondary.parquet`: 1,366 rows, 1913-01-31 .. 2026-10-31, sha256
`12a5570231e15f7c2a69043f64da358e2798367aba1eb319f7e0805abd7b6852`.

Goyal vs FRED over the overlap (FRED / 100). "Shift" means the FRED series moved by ±1
month; each check also shows that the dating is aligned.

| pair | overlap | same month: max abs diff | shifted +-1: median abs diff |
|---|---|---|---|
| tbl vs TB3MS | 1934-01..2025-12 | **0 (exact)** | 7 bp |
| AAA vs AAA | 1919-01..2025-12 | **0 (exact)** | 6 bp |
| BAA vs BAA | 1919-01..2025-12 | **0 (exact)** | 8 bp |
| lty vs GS10 | 1953-04..2025-12 | 145 bp (median 26 bp over full overlap, 28 bp before 2022); **exact since 2022-01** | 28 bp |
| infl vs CPIAUCNS % change | 1913-02..2025-12 | **0 (exact)** where FRED has both months | 26 bp |
| infl vs CPIAUCSL % change | 1947-02..2025-12 | 80 bp (median 12 bp), corr 0.88 | 19 bp |

Consequences:
- Goyal `tbl`, `AAA` and `BAA` are FRED TB3MS/AAA/BAA. FRED extends them consistently.
- `lty` is Ibbotson's long-term government yield until 2021 and GS10 from 2022. **The
  definition breaks inside the test period** (median absolute difference 28 bp before 2022,
  26 bp over the full overlap).
  `tms` inherits the break. `ltr` and `corpr` switch to Bloomberg indices in 2022
  (homepage note), a second break.
- `infl` is CPI-U NSA, **dated by CPI reference month**: the workbook does not pre-lag it.
  **October 2025:** BLS published no October 2025 CPI (FRED missing). The workbook still
  has infl 2025-10 = -0.001044 and 2025-11 = -0.001045, i.e. the Sep-to-Nov change split
  equally. **The 2025-10 value thus uses November CPI, released in December 2025.**

## Sanity check against French (audit statistics only)

| pair | months | same month | shifted +-1 |
|---|---|---|---|
| Goyal `Rfree` vs French monthly `RF` | 1926-07..2025-12 (1,194 compared) | max abs diff **0** (identical series) | median 2 bp, corr 0.976 |
| Goyal `CRSP_SPvw` vs French `Mkt-RF + RF` | 1926-07..2025-12 | median abs diff 35 bp, max 5.55%, corr 0.992 | median 3.9-4.0%, corr 0.07-0.09 |

The dating of Goyal's market-priced series matches French. The CRSP_SPvw differences
reflect the S&P 500 versus the all-CRSP universe, not a dating error. Goyal `Rfree` is the
French/Ibbotson (ICE from 2024-06) 1-month T-bill rate.

## (c) Publication-lag table and proposed conservative usage rule

Evidence:
- Goyal and Welch (2008, RFS) data section (PDF linked from the homepage):
  - "Because inflation information is released only in the following month, we wait for
    one month before using it in our monthly regressions."
  - Earnings after 1988 are "our own estimates based on interpolation of quarterly earnings
    provided by the S&P Corporation".
  - Dividends and earnings are 12-month moving sums (Shiller before 1988, then S&P).
  - b/m uses the book value at the end of the previous year for March-December and the book
    value of two years ago for January-February, divided by the current month-end price.
  - cay components are "publicly released ... about 1-2 months after the fact".
- Goyal, Welch and Zafirov (2024, RFS):
  - "Financial statement and macroeconomic variables ... are often not available in time
    ... released a few months after the period ... revised for years after the fact. We
    simply use the authors' choices (typically assuming immediate availability), although
    we also consider a version delayed by 6 months for our annual variables."
- Observed in the workbook:
  - D12 and E12 are piecewise linear within calendar quarters. The 2025 monthly steps are
    constant within each quarter, and the December value equals the annual total.
  - E12 for 2025-10 (238.20) already moves toward the Q4-2025 total (246.47), which S&P
    publishes only after Q4 reports (about February to March 2026).
  - The workbook was last modified on 2026-08-18. Every value is therefore an ex-post
    vintage.

At decision month end t, "lag k" means the value dated t-k (`lag_months` in
`acquire_macro.py`). GKX-8 = dp, ep, b/m, ntis, tbl, tms, dfy, svar.

| variable | what the value dated m contains | when it is actually public | proposed lag k | confidence |
|---|---|---|---|---|
| Index | S&P 500 month-end level | end of m | 1 | high |
| D12 -> dp | 12-month dividend sum, interpolated within the quarter toward the quarter-end total | quarter-end total plus a few weeks; up to about m+3 | **4** | medium (S&P dividend release timing not documented in the workbook) |
| E12 -> ep | 12-month earnings sum, interpolated toward the quarter-end total; S&P reports about 2-3 months after quarter end | up to about m+5 | **6** (matches GWZ's 6-month delay) | medium |
| b/m | prior-year (or two-year-old) DJIA book / month-end price | built to use only filed book values; 10-K filings arrive about 60-90 days after year end, borderline in March | 1 (optional robustness: 2) | medium |
| tbl | monthly average of the daily 3-month T-bill rate (TB3MS) | end of m | 1 | high |
| AAA, BAA -> dfy | Moody's monthly average yields | end of m | 1 | high |
| lty -> tms | long-term government yield (Ibbotson; GS10 from 2022) | end of m | 1 | high (definition break 2022) |
| ntis | 12-month NYSE net issues / cap from CRSP market caps | inputs are market data at end of m (CRSP files are distributed later) | 1 | medium-high |
| svar | sum of squared daily S&P returns in m | end of m | 1 | high |
| infl | CPI-U NSA change of reference month m | BLS release about mid m+1; 2025-10 was imputed in December 2025 | **2** (1 matches GW 2008; 2 also covers the 2025-10 imputation and release delays) | high for >= 1; 2 is the conservative choice |
| Rfree | 1-month T-bill return for m (French RF) | known at the start of m | 1 (target-side only) | high |
| ltr, corpr | bond returns over m (Bloomberg from 2022) | end of m | 1 | high (definition break 2022) |
| csp | cross-sectional beta premium | ends 2002-12 | not usable | - |
| CRSP_SPvw(x) | S&P 500 return over m | end of m | 1 | high |

**Proposed conservative [auto] rule for the ex-post workbook**

- Every macro variable used at decision month end t is dated at most t-1, as in Gu-Kelly-Xiu.
- Inflation uses t-2. This deviates from the human brief's one-month inflation lag.
  The choice between one and two months is open for human review.
- dp uses t-4 and ep uses t-6. These accounting-based variables come from quarterly
  interpolated earnings and dividends.
- b/m keeps t-1, because its construction already lags book value.

For the coverage check, join the raw and derived Goyal panels, select GKX-8 plus `infl`,
and reindex through the last French month before shifting by the proposed lags. The first
complete decision month is 1927-01 (`ntis` starts 1926-12). The last is 2026-01, when the
lag-one variables use 2025-12 values and inflation uses 2025-11. The coverage dates are the
same with a one-month inflation lag. French features first become available for decision
month 1931-06 and target month 1931-07.

**Uncertainty and limitations.**
- The proposed design uses lagged ex-post data and lacks point-in-time vintages. The
  workbook has no release-date history for D12, E12, book values or `ntis`. The lags are
  conservative assumptions based on documented construction and typical publication
  timing. Restatements and interpolation can still affect the values available in this
  vintage.
- FRED data are also current-vintage.
- The lty/tms and ltr/corpr definitions break in 2022.
