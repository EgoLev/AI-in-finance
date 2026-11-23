# Study 4 data audit: Kenneth French monthly 49 industries and factors

Stage 1, agent A1. Scope is acquisition, format, units, missing codes, dates, counts and
consistency. No model was trained. No return summary (means, Sharpe ratios, etc.) was computed.
Every number below comes from
`scripts/study45_data/acquire_french_monthly.py audit` (run 2026-11-23).

## Source and snapshot

| item | value |
|---|---|
| source | Kenneth R. French Data Library, `https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/` |
| retrieved | 2026-11-23T18:23:11Z (`downloaded_at_utc` in manifest) |
| vintage | preamble of both files: "This file was created using the 202609 CRSP database." (same vintage as the daily snapshot in `data/study2/french`) |
| snapshot dir | `data/study4/french49m/` (immutable; the script refuses to overwrite) |
| `49_Industry_Portfolios_CSV.zip` | sha256 `d1a3b0b9896e1e633ed2aa85e24ca144d7998f8ab2ff344e2379383ebeb7b836` |
| `F-F_Research_Data_Factors_CSV.zip` | sha256 `b03d39e4bb253dda0f14893db3b78e64b40b8d6549a0fc0fd4111dae84c98618` |
| `industry49m.parquet` | 1,203 rows x 49 cols, 1926-07-31 .. 2026-09-30, sha256 `8b6e496a4990f3067c4fb362998e27b0aeeafb8289058ff5dd71bcc10881e7bd` |
| `factorsm.parquet` | 1,203 rows x 4 cols (`Mkt-RF`, `SMB`, `HML`, `RF`), 1926-07-31 .. 2026-09-30, sha256 `9490b15fd41ba3819cbdbd016ed2060143562e86ad63c840e65308c549e81bf6` |
| manifest | `data/study4/french49m/manifest.json` (per-file rows, first/last date, sha256, URL, block, missing counts, preamble) |

Block selection: the industry parser takes only the block titled
`Average Value Weighted Returns -- Monthly`. It stops at the first row that is not a
`YYYYMM` row, so it never reads the equal-weighted, annual, number-of-firms or
firm-size blocks. The factor parser takes only the first block of `YYYYMM` rows, the monthly
factors; the annual block follows it. Column names are stripped of the vendor's padding
(`Food ` becomes `Food`). They are identical, in order, to the 49 columns of the daily
snapshot.

Units: the vendor gives percent per month with two decimals. The parser maps the sentinels
-99.99 and -999 to NaN, then divides by 100. Stored values are decimal simple monthly
returns. Index: `month_end`, the calendar month end of the `YYYYMM` label (192607 becomes
1926-07-31). Timing: the row is the return over that calendar month.

### Missing codes (sentinel cells, industry file; factors: 0)

Total 2,868 cells. All are leading runs (the industry has no firms yet), except Rubbr
(see gaps below).

| industry | sentinel months | first return month |
|---|---|---|
| Soda | 444 | 1963-07 |
| FabPr | 444 | 1963-07 |
| Guns | 444 | 1963-07 |
| Gold | 444 | 1963-07 |
| Softw | 468 | 1965-07 |
| Hlth | 516 | 1969-07 |
| Rubbr | 60 (48 leading + 12 internal) | 1930-07 |
| Paper | 36 | 1929-07 |
| PerSv | 12 | 1927-07 |

Internal monthly gap after the first return: Rubbr 1943-07 .. 1944-06 (12 months).
Months where the monthly file has a value but the daily file has at least one missing day
(35 cells, all before 1946 except Softw 1971-03): Rubbr (20), PerSv (13 incl. 1927-07),
Paper (8), Toys 1930-08/1941-07, Books 1927-05, MedEq 1933-08, LabEq 1945-06, Softw 1971-03.

### First and last month per variable

| variable(s) | first month | last month |
|---|---|---|
| 40 industries (all except the 9 above) | 1926-07 | 2026-09 |
| PerSv / Paper / Rubbr | 1927-07 / 1929-07 / 1930-07 | 2026-09 |
| Soda, FabPr, Guns, Gold | 1963-07 | 2026-09 |
| Softw | 1965-07 | 2026-09 |
| Hlth | 1969-07 | 2026-09 |
| Mkt-RF, SMB, HML, RF | 1926-07 | 2026-09 |

## (a) Monthly vs compounded daily consistency

Method: for each industry-month, compare the monthly VW return with the compounded daily
VW return over that calendar month, prod(1 + r_d) - 1, from
`data/study2/french/industry49.parquet`. Months where any trading day is NaN count as
"monthly only" and are excluded. The market (Mkt-RF + RF) and RF are compared the same way,
against `data/study2/french/market.parquet`. Rounding bound: each printed value has
+-0.5 bp rounding error. A month with n trading days therefore has at most about
(n + 1) x 0.5 bp of error; the audit uses this bound with a 10% allowance.

| statistic | 49 industries | Mkt (Mkt-RF+RF) | RF |
|---|---|---|---|
| compared cells | 58,947 | 1,203 | 1,203 |
| median abs diff | 1.08 bp | 3.86 bp | 3.91 bp |
| mean abs diff | 1.99 bp | | |
| max abs diff | 2,074 bp (RlEst 1932-04) | 40.0 bp (1931-09) | 13.0 bp |
| share > 1 bp | 50.5% | 84.1% | 76.3% |
| share > 10 bp | 1.39% | 9.06% | 5.57% |
| cells beyond rounding bound | 3,578 (6.07%) | 11 (0.91%) | 0 |

Industry share > 10 bp by period: 1926-1974 0.86%, 1975-1989 2.81%, 1990-2026 1.51%.
Beyond the rounding bound: 1926-1974 10.8%, 1975-1989 2.3%, 1990-2026 1.3%.
Median by period: 1.11 / 1.11 / 1.04 bp.

Max abs diff per industry (bp; median across industries 181 bp):
Agric 345, Food 181, Soda 310, Beer 138, Smoke 108, Toys 951, Fun 82, Books 190, Hshld 45,
Clths 208, Hlth 116, MedEq 203, Drugs 165, Chems 254, Rubbr 141, Txtls 253, BldMt 259,
Cnstr 134, Steel 77, FabPr 362, Mach 40, ElcEq 43, Autos 31, Aero 104, Ships 162, Guns 83,
Gold 842, Mines 155, Coal 515, Oil 68, Util 302, Telcm 318, PerSv 276, BusSv 787, Hardw 57,
Softw 42, Chips 103, LabEq 221, Paper 232, Boxes 218, Trans 73, Whlsl 213, Rtail 20,
Meals 39, Banks 311, Insur 236, RlEst 2074, Fin 100, Other 188.

Worst 10 industry-months (abs diff): RlEst 1932-04 20.74%; Toys 1990-01 9.50%;
Gold 1998-10 8.42%; BusSv 1939-08 7.87%; Coal 1968-04 5.15%; RlEst 1974-01 4.47%;
Coal 1993-06 4.10%; FabPr 2026-07 3.62%; RlEst 1979-11 3.51%; Agric 2018-06 3.45%.
Market worst: 1931-09 40 bp, 1989-05 18 bp, 1930-01 17 bp.

Interpretation:
- **Not a vintage mismatch.** Both monthly and daily files state the 202609 CRSP database.
  RF never leaves the rounding bound. The market leaves it in only 11 of 1,203 months.
- **Typical differences are rounding.** For independent rounding errors over about 21 days,
  the expected median abs error is about 0.9 bp; the industry median is 1.08 bp.
  The daily RF is printed with two decimals in percent, so its rounding is systematic.
  This explains RF differences of up to 13 bp within the bound.
- **The tail (6% of cells beyond the bound, 1.4% > 10 bp) is construction, not rounding.**
  The daily portfolios are built from the daily CRSP file and the monthly ones from the
  monthly file. The two differ in mid-month listings and delistings, in delisting returns,
  and in missing daily prices; dividends also make the weights drift. The large outliers fall
  in thin early or small industries (RlEst 1930s-1970s, Coal, Gold, Toys, BusSv).
  For Study 4 the monthly file is the return source (target). The daily file is used only
  for daily-based characteristics, so this difference does not leak into targets.
  Daily-based features of thin industries will differ somewhat from monthly-based ones.

## (b) Feature availability, first full feature year and sample counts

Convention: a decision is made at month end t. A window of L months is the inclusive
window t-L+1..t of months whose data exist. Monthly-return features need the monthly
value. Daily features need every trading day of the month non-missing. The French market
factor has no missing month or day, so only the industries bind.

| feature | data | first month, earliest industry | first month, latest industry |
|---|---|---|---|
| beta, 60 months | monthly | 1931-06 | 1974-06 (Hlth) |
| momentum 12-2 (12-month window) | monthly | 1927-06 | 1970-06 |
| volatility, 12 months | daily | 1927-06 | 1970-06 |
| idiosyncratic volatility, month t | daily | 1926-07 | 1969-07 |
| max daily return, month t | daily | 1926-07 | 1969-07 |

- **First month at which all features are computable for some industries:** 1931-06
  (39 industries). With the stricter convention, where beta's 60 months are
  1926-07..1931-06 and the first decision uses them at the next month end, it is
  **1931-07**, which matches the expected "first estimation month 1931-07". A 13-month
  momentum convention (t-12..t-2) moves momentum to 1927-07; it does not bind.
- **First calendar year in which all 12 months have all features:** **1932**
  (40-41 industries per month in 1932). The same holds for target months (decision t,
  return month t+1).
- **All 49 industries have all features from 1974-06** (Hlth's 60-month beta) and never
  drop below 49 afterwards. Industries with all features, by year (min-max):
  1932 40-41, 1935 41-43, 1940 42-43, 1950 43, 1960 43, 1968 43-47, 1970 47-48,
  1973 48, 1974 48-49, 1975 onward 49.
- **Macro availability (lag one month):** the GKX-8 macro set (dp, ep, b/m, ntis, tbl, tms,
  dfy, svar) is complete from decision month 1927-01; ntis starts at 1926-12. Macro data
  therefore never binds the start; see `data-audit-macro.md`.

Sample counts. Months are target (return) months m. An industry counts in month m iff all
its features exist at decision month end m-1 and its month-m return exists.

| period (target months) | months | industry-months | industries per month |
|---|---|---|---|
| train 1932-01 .. 1974-12 | 516 | 22,316 | 40 - 49 |
| validation 1975-01 .. 1989-12 | 180 | 8,820 | 49 |
| test 1990-01 .. 2026-02 (last target month the Goyal macro data allows with a 1-month lag) | 434 | 21,266 | 49 |
| test 1990-01 .. 2026-09 (last French month; needs macro after 2025-12) | 441 | 21,609 | 49 |

The training sample is an unbalanced panel (9 industries enter late). Validation and test
are balanced at 49.

## Limitations

- The French library rewrites history with each CRSP vintage. This snapshot is the 202609
  vintage, not a real-time vintage. Industry definitions use current SIC assignments.
- Monthly and daily portfolios are not constructed identically (see (a)). Daily features of
  thin, early industries carry this construction noise.
