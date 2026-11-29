> **Archived design - never executed; kept for the record.** See [docs/INDEX.md](../../INDEX.md). (Moved to `docs/archive/` in D-128.)

# Study 4: cross-sectional allocation across the 49 French industries: protocol DRAFT, stage 1

**STATUS: DRAFT, NOT FROZEN (revision 2).** Codex review round 1: `FAIL` (3 critical / 8 major /
1 minor). Round 2: `FAIL` (1 critical / 6 major / 1 minor). The round-2 fixes are applied in this
revision and are **UNREVIEWED**: the review limit (two rounds) is reached. O1-O15 (section 15) remain
human decisions. PLAN.md section 8 proposes a simpler design for the human's choice; it changes
nothing here unless the human chooses it. Stage 1 only (D-080). Nothing in this document has been implemented, fitted, trained, frozen or
launched, and no Study 4 performance number exists. Branch `study45`. Studies 1-3 files, results and
tags are untouched. Once frozen, this protocol inherits AGENTS.md (R1-R10 and every hard stop, with the
Study 4 mappings of sections 11.4-11.5 once the human approves them). On conflict, AGENTS.md and the
frozen protocol take precedence over chat.

Markers: `[human]` = fixed by the human instruction (`docs/archive/study45/human-instruction.md`, additions
1, 2 and 4 recorded as D-080/D-081); `[inherited]` = a project value reused unchanged (source named);
`[proposed]` = a number this draft proposes where the human fixed only a method or an approximate
value; `[auto]` = a drafting choice with its reason. Every `[auto]`/`[proposed]` item that changes what
can be claimed is repeated in section 15 (open questions).

## 1. Question and hypothesis

Project question: does deep learning improve portfolio decisions versus simple rules? Studies 1-2
found no detectable gain on weekly ETF data and attributed this to scarce data and weak signal. Study 4
asks the same question on a larger cross-section: 49 value-weighted US industry portfolios, monthly,
1932 onward `[human]`.

**Hypothesis.** A conditional autoencoder (CAE; Gu, Kelly and Xiu 2021), fitted on return-based
industry characteristics and their interactions with macro state variables, predicts next-month
industry excess returns better than the best linear baseline (pooled OLS or IPCA, Kelly, Pruitt and
Su 2019), and its long-short industry portfolio has a higher Sharpe ratio. Secondary: its long-only
tilt beats 1/N. The study can fail; a positive Sharpe alone is not success `[human]`.

## 2. Data, roles and what the data can support

| item | value | source |
|---|---|---|
| Industry returns, monthly | French 49 industries, **value-weighted**, 1926-07..2026-09, 1,203 x 49, decimal simple returns, CRSP 202609 vintage | `docs/study4/data-audit-french.md` "Source and snapshot"; `data/study4/french49m/manifest.json` |
| Missing monthly cells | 2,868 sentinel cells (-99.99/-999 -> NaN): Soda, FabPr, Guns, Gold first return 1963-07 (444 each); Softw 1965-07 (468); Hlth 1969-07 (516); Rubbr 60 (48 leading + internal gap 1943-07..1944-06); Paper 36; PerSv 12 | audit "Missing codes" |
| Factors, monthly | `Mkt-RF`, `SMB`, `HML`, `RF`, 1926-07..2026-09, no missing cell | `factorsm.parquet`, same manifest |
| Industry and market, daily | `data/study2/french/industry49.parquet` (26,338 days x 49, 1926-07-01..2026-09-30, same CRSP 202609 vintage, columns identical in order to the monthly file) and `market.parquet` (`Mkt-RF`, `SMB`, `HML`, `RF`; no missing cell) | audit section (a); stage-1 read-only recount (15-27 trading days per month) |
| Monthly vs compounded daily | 56,044 comparable industry-months; median absolute difference 1.08 bp; 1.46% above 10 bp; 731 cells (1.30%) outside the exact two-decimal rounding envelope; maximum 20.74% (RlEst 1932-04). Daily RF compounded vs monthly RF: median 3.91 bp | audit section (a) |
| Daily gaps of eligible industries | 13 industry-days in 8 eligible industry-months (decision months 1933-07..1971-02, MedEq, Paper, Rubbr x3, Toys, LabEq, Softw) lie inside the holding period of section 3.2; **no daily missing value after 1974-06**; no eligible industry lacks its monthly target | stage-1 read-only recount (this revision) |
| Macro | Goyal `PredictorData2025.xlsx`, Monthly sheet, 1871-01..2025-12, sha256 `8d210b77...be872`; derived dp, ep, tms, dfy | `docs/study4/data-audit-macro.md`; `data/study4/macro/manifest.json` |
| FRED secondary | BAA, AAA, TB3MS, GS10, CPIAUCNS, CPIAUCSL to 2026-10, current vintage, **not merged** | data-audit-macro.md "Secondary source" |
| International | no international industry file is listed in the captured French index (section 13) | `docs/study4/data-audit-intl.md` |

**Roles `[auto]`.** (1) The **monthly** file supplies the predictive targets, the out-of-sample R2 and
the monthly characteristics (momentum, reversal, beta). (2) The **daily** file supplies the daily
characteristics (volatility, idiosyncratic volatility, maximum daily return) and is the **only** return
series of the portfolio ledger: every portfolio return, drift, turnover, cost and risk-free return is
built from compounded daily values (section 3). The target (a calendar month from the monthly file)
and the traded return (a one-day-shifted holding period from the daily file) are therefore different
objects by design; this is reported next to every result.

**What the data can support (carried into every report).**
- **Lagged ex-post data, not point-in-time.** The design guarantees only that no observation *dated*
  after the cutoffs of sections 3 and 4.2 enters a decision, within the stored vintages. It does not
  guarantee that a value equals what was public at the decision: the Goyal workbook is an ex-post
  vintage (modified 2026-08-18) without release-date history, and the French files are the CRSP
  202609 vintage, which rewrites history with every vintage (current SIC assignments; CRSP CIZ format
  from 2025 with monthly returns compounded from daily returns). Every Study 4 number is labelled
  "lagged ex-post data". No claim about real-time implementability beyond this is made.
- Macro caveats: (1) D12 and E12 are piecewise linear within calendar quarters, so a mid-quarter value
  already moves toward the quarter-end total (data-audit-macro.md section (c)); (2) `infl` for 2025-10
  and 2025-11 is the Sep-to-Nov CPI change split equally (no October 2025 CPI was published), so the
  value dated 2025-10 uses November CPI released in December 2025; (3) `lty` changes definition in 2022
  (Ibbotson to 2021, GS10 from 2022; median level difference 28 bp before 2022), so `tms` has a break
  inside the test period; no correction is applied `[auto]` (a splice would be a design choice informed
  by test-period data); (4) `csp` ends 2002-12 and is not used; (5) no workbook market column is used.

## 3. Timing, ledger, target and sample

### 3.1 Calendar and cutoffs

The trading calendar `TC` is the date index of the daily market file `market.parquet` (26,338 days,
1926-07-01..2026-09-30, no missing cell), bound by its manifest sha256. For calendar month `t`: `D_t` =
its last trading day; `X_t` = the first trading day of month `t+1`.

**One shared frequency-aware cutoff `[auto, R10]`.** A cutoff is a decision month `t` (written `cut(t)`),
never a bare timestamp. A single function `admits(frame, row, t)` decides whether a row is at or
before `cut(t)`, and the **same function** is used by bundle construction, the bundle reader, the
feature builder, the poison operator, the truncated copies and every test of section 12:
- **daily frames** (industry, market incl. RF): admitted iff the trading date `<= D_t`;
- **monthly frames** (French monthly industries and factors): admitted iff the **reference month**
  `<= t`, whatever day the row is stamped with (French and Goyal monthly rows are stamped at the
  calendar month end, e.g. 1989-12-31 for December 1989, which is after `D_1989-12 = 1989-12-29`);
- **macro frame** (Goyal monthly rows): admitted to a bundle iff the reference month `<= t`; the
  variable-specific lag `k_v` (section 4.2) is applied **at lookup**, not by the bundle: decision `s`
  reads exactly the value of reference month `s - k_v`.
A literal timestamp comparison (`row date <= D_t`) is forbidden for monthly and macro rows.
**December 1989 regression case (frozen test, used in P1, P4, P5):** under `cut(1989-12)` the monthly
industry, monthly factor and Goyal rows of reference month 1989-12 (stamped 1989-12-31) are
admitted; the daily row 1989-12-29 is admitted; the daily row 1990-01-02 and every monthly or macro
row of reference month 1990-01 are rejected.

The **decision cutoff** of decision month `t` is `cut(t)`. The **fit cutoff** of the refit for test
year `Y` is `C_Y = cut(Dec Y-1)` (daily rows through `D_{Dec Y-1}`, monthly and macro reference months
through Dec `Y-1`); the search fit uses `C_1990 = cut(1989-12)` (daily rows through 1989-12-29).

### 3.2 Primary timing: one-trading-day implementation lag `[auto, R10; O9]`

- **Order time.** After the close of `D_t`, the decision for month `t` is computed from inputs at or
  before the decision cutoff. It is submitted as a market-on-close order and **executes at the close of
  `X_t`**. Until that close, the previous (drifted) book is held.
- **Holding period** of decision `t`: the trading days `d` with `X_t < d <= X_{t+1}`, i.e. the second
  through last trading day of month `t+1` plus the first trading day of month `t+2`. Consecutive
  holding periods are disjoint and leave no trading day unowned: the close-to-close return of `X_{t+1}`
  belongs to the old book because the rebalance happens at that close.
- **Holding-period returns** (the single ledger series): `R^H_{i,t} = prod_{d in H_t} (1 + r_{i,d}) - 1`
  from the daily industry file; `RF^H_t = prod_{d in H_t} (1 + RF_d) - 1` from the daily `RF` column.
  Daily RF is printed at 0.01% per day; its compounding differs from the monthly RF by a median of
  3.91 bp (audit), which is disclosed and not corrected.
- **Missing data: raw versus model-ready `[auto]`.** Raw bundles (section 6) may contain the
  documented missing cells (the French sentinels mapped to NaN, section 2; missing daily values);
  bundle construction and the bundle reader do **not** reject them. Finiteness is enforced only on
  **model-ready arrays**: the 60-input (or 6-input) feature rows of eligible industries, the targets
  of training/validation/test rows, window weights, managed portfolios `x_{t+1}`, macro inputs after
  lookup, and the ledger returns `R^H` of eligible industries after the zero-fill below. A non-finite
  value in a model-ready array is a run failure (section 11.6).
- **Missing daily return of an eligible industry `[auto]`.** Eligibility (section 3.6) is decided from
  data admitted by `cut(t)` only, never from future availability. If an industry eligible at
  decision `t` has a missing daily return on a day of `H_t`, that day's return is set to 0 (carried
  at an unchanged value) and the event is counted. Recorded occurrences: 13 industry-days, all in
  decision months `<= 1971-02` (training data only; they affect only the controller's training
  loss). **Preparation stop:** a missing daily return on a day of `H_t`, or a missing monthly target
  `y_{i,t+1}`, for **any industry eligible at a validation or test decision `t`** stops the
  data-preparation unit (stated over eligible industries because no weights exist at preparation;
  none exists: no daily missing value after 1974-06 and no eligible industry lacks its target).
- **Calendar validation `[auto]`.** Before any holding period is built, the date index of every daily
  frame admitted by a cutoff must equal the prefix of `TC` up to that cutoff exactly (no missing and
  no extra date), and `TC` itself must reproduce the frozen fingerprint recorded from the stage-1
  snapshot in `configs/study4.yaml`: the number of trading days of every calendar month 1926-07..
  2026-09 and the sha256 of the ISO date list. A violation raises. Deleting a whole trading day
  (from one frame or from all) therefore cannot move `X_t`, `D_t` or a holding period silently.
- **Path boundaries.** The test path has one period per test decision month 1989-12..2026-01 (434
  periods; target months 1990-01..2026-02). The first period starts at the close of `X_{1989-12} =
  1990-01-02` with zero turnover (inherited first-period convention, identical for every strategy).
  The ledger is one continuous path across annual refits: the book of the last decision of refit `Y`
  (decision Nov `Y`) drifts until the close of `X_{Dec Y}` (first trading day of January `Y+1`) and is
  then traded into the first book of refit `Y+1`, with turnover and costs charged. The last period
  (decision 2026-01) ends at the close of `X_{2026-02} = 2026-03-02`; the daily data run to 2026-09-30.
- **Fit-cutoff rule for training paths.** Supervised targets (monthly file) of target months `<= Dec
  Y-1` end at `C_Y` and are usable. A controller training or validation period is usable only if its
  holding period ends at or before `C_Y`, i.e. decision `t <= Oct Y-1`; decision Nov `Y-1` (holding
  ends `X_{Dec Y-1}`, the first trading day of January `Y`) is excluded from that refit.

### 3.3 Predictive target `[human]`

`y_{i,t+1} = r_{i,t+1} - RF_{t+1}` from the **monthly** file: the industry's calendar-month excess
return over month `t+1`. This is the standard Gu-Kelly-Xiu target; the out-of-sample R2 (section 9) is
computed on it. Supervised models (OLS, IPCA, MLP, CAE) are trained on it. Only the controller, whose
loss is a portfolio return, trains on the ledger of section 3.2.

### 3.4 Registered descriptive sensitivity: month-end close (non-executable)

The same weights are re-evaluated with execution at the close of `D_t` and holding period `(D_t,
D_{t+1}]` (the trading days of calendar month `t+1`), compounded from the same daily file. It is
labelled **"non-executable: trades at the close whose prices are inputs"**. No model is refitted; the
controller keeps its primary-ledger fit. Descriptive only.

### 3.5 Hand-computed boundary examples (expected values for the tests of section 12)

- **E1 first test period.** Decision 1989-12: cutoff close of `D = 1989-12-29`; execution close of
  `X = 1990-01-02`; holding period 1990-01-03..1990-02-01 (21 days of January after the first, plus
  1990-02-01: 22 days). The return of 1990-01-02 belongs to the period of decision 1989-11, which is
  outside the test path.
- **E2 refit boundary.** Refit 1990 makes decisions 1989-12..1990-11. Decision 1990-11 executes at the
  close of 1990-12-03 and is held through the close of 1991-01-02. Refit 1991 (cutoff `C_1991 =
  1990-12-31`) makes decision 1990-12, executed at the close of 1991-01-02; the turnover between the
  drifted 1990-11 book and the new book is charged in the 1990-12 period.
- **E3 last period.** Decision 2026-01: cutoff close of 2026-01-30; execution close of 2026-02-02;
  holding period 2026-02-03..2026-03-02 (18 + 1 = 19 days).
- **E4 controller validation cutoff.** Refit 1990: the last usable controller validation decision is
  1989-10 (holding ends 1989-12-01 <= 1989-12-29); decision 1989-11 (ends 1990-01-02) is excluded.
- **E5 compounding.** Holding-period daily returns +1%, -2%, +3% give `R^H = 1.01 x 0.98 x 1.03 - 1 =
  0.019494`.
- **E6 missing day.** Daily returns +1%, missing, +2% for a held industry give `R^H = 1.01 x 1.00 x
  1.02 - 1 = 0.0302` and a count of 1.

### 3.6 Eligibility and recorded counts

Industry `i` is eligible at decision `t` iff (a) its monthly return exists in every month `t-59..t`;
(b) its daily return exists on every trading day of every month `t-11..t`. Eligibility uses no data
after `D_t`. Supervised training and evaluation rows also need `y_{i,t+1}` (a label; it never enters
eligibility or weights). No imputation of inputs. `N_t` = number of eligible industries.

Recorded counts (target months; the corrected audit script and an independent stage-1 recount agree;
Codex reproduced them):

| block | target months | months | industry-months | industries per month |
|---|---|---|---|---|
| train | 1932-01..1974-12 | 516 | 22,316 | 40-49 |
| validation | 1975-01..1989-12 | 180 | 8,820 | 49 |
| test (default, Goyal-limited) | 1990-01..2026-02 | 434 | 21,266 | 49 |
| test (alternative, to French end): predictive targets | 1990-01..2026-09 | 441 | 21,609 | 49 |
| test (alternative): portfolio ledger periods | 1990-01..2026-08 | 440 | 21,560 | 49 |
| reporting subperiod 1990-1999 | 1990-01..1999-12 | 120 | 5,880 | 49 |
| reporting subperiod 2000-end | 2000-01..2026-02 | 314 | 15,386 | 49 |

First decision with any eligible industry 1931-06 (39 industries); first full target year 1932
(40-41 industries); all 49 eligible from decision 1974-06. Target months 1931-07..1931-12 are not used
(training starts at the first full feature year `[human]`).

### 3.7 Test end (`[auto]` provisional default 2026-02; O1)

With the lags of section 4.2 the binding variables are the lag-1 ones (last value 2025-12), so the last
decision month is 2026-01 and the last target month 2026-02. FRED can extend only `tbl`, `AAA`, `BAA`,
`lty` and `infl`, not dp, ep, b/m, ntis or svar, so the 9-variable macro set cannot be extended with
authorised sources. A macro-free reporting horizon to 2026-09 is a separate option (O1).
**Optional-horizon ledger cap.** A decision `t` needs the close of `X_{t+1}` (first trading day of
month `t+2`). The daily snapshot ends 2026-09-30 (first September 2026 trading day 2026-09-01), so
the last executable portfolio decision is 2026-07 (holding period 2026-08-04..2026-09-01, target
month 2026-08); decision 2026-08 would need the first trading-day close of October 2026, which is
not in the snapshot. The optional macro-free **portfolio ledger is therefore capped at target month
2026-08: 440 periods** (21,560 industry-months), unless the human separately approves an October
2026 daily extension (new snapshot, hashes and audit). The **441-month predictive count** (target
months 1990-01..2026-09, R2 only, monthly file) may still be reported.

## 4. Inputs

### 4.1 Characteristics (returns only `[human]`; exact definitions `[auto]`)

At decision `t`, for eligible industry `i` (monthly `r_{i,s}`, daily `r_{i,d}`, monthly market excess
`x_s = Mkt-RF_s`, daily `x_d`, `RF_d` daily):

| name | definition | data | window |
|---|---|---|---|
| `mom` (12-2) | `prod_{s=t-11}^{t-1} (1 + r_{i,s}) - 1` | monthly | months `t-11..t-1` (skips `t`) |
| `rev` (1m) | `r_{i,t}` | monthly | month `t` |
| `vol` (12m) | sample sd (ddof 1) of all daily `r_{i,d}` in months `t-11..t` | daily | 12 months |
| `beta` (60m) | OLS slope of `r_{i,s} - RF_s` on `x_s`, `s = t-59..t` | monthly | 60 months |
| `ivol` | `sqrt(sum_d e_d^2 / (n_t - 2))`, `e_d` residuals of the within-month OLS (intercept) of `r_{i,d} - RF_d` on `x_d` | daily | month `t` (`n_t >= 15` always) |
| `maxret` | `max_d r_{i,d}` over the trading days of month `t` | daily | month `t` |

**Index note.** `mom` uses months `t-11..t-1` relative to the decision `t`, i.e. `(t+1)-12..(t+1)-2`
relative to the target month: the standard 12-2 definition. The French audit's availability table
lists the window as `t-12..t-2`; that table is superseded for the definition. The difference does not
change eligibility or any count, because the 60-month beta window binds (Codex check).

A non-finite characteristic for an eligible industry is a data error that stops the data-preparation
unit (no fallback).

**Rank standardisation** (GKX 2020), per decision month across the `N_t` eligible industries,
separately per characteristic: `c_{j,i,t} = 2 (rank_{j,i,t} - 1) / (N_t - 1) - 1`, ascending ranks
1..`N_t`, average ranks for ties (so `sum_i c_{j,i,t} = 0` and `c in [-1, 1]`). `N_t >= 39`.

### 4.2 Macro state variables: availability-date table (used by the code)

Nine variables `[human]`: dp, ep, b/m, ntis, tbl, tms, dfy, svar (GKX 2020) plus inflation.
Definitions Goyal and Welch (2008): `dp = log D12 - log Index`, `ep = log E12 - log Index`,
`tms = lty - tbl`, `dfy = BAA - AAA`; others as in the workbook (units in data-audit-macro.md). A
derived value dated `m` uses only inputs dated `m`.

**Rule.** A value dated month `m` is usable at decision `t` iff `m <= t - k_v`; the value used is
exactly the one dated `t - k_v` (no forward fill; a missing value is a data error that stops).

| v | workbook columns | value dated `m` contains | `k_v` | rule basis | last usable decision (Goyal end 2025-12) |
|---|---|---|---|---|---|
| dp | D12, Index | 12-month dividend sum interpolated toward the quarter total / month-end level | 4 `[auto]` (O4) | quarter totals public up to about `m+3` | 2026-04 |
| ep | E12, Index | 12-month earnings sum interpolated toward the quarter total | 6 `[auto]` (O4) | S&P reports up to about `m+5`; GWZ (2024) 6-month delay | 2026-06 |
| b/m | b/m | lagged DJIA book / month-end price | 1 (O4) | construction already lags book values | 2026-01 |
| tbl | tbl | monthly average 3-month T-bill yield | 1 | public at end of `m` | 2026-01 |
| tms | lty, tbl | long yield minus T-bill (break 2022) | 1 | public at end of `m` | 2026-01 |
| dfy | BAA, AAA | Moody's monthly averages | 1 | public at end of `m` | 2026-01 |
| ntis | ntis | 12-month net issues / market cap | 1 | market data at end of `m` | 2026-01 |
| svar | svar | sum of squared daily S&P returns in `m` | 1 | end of `m` | 2026-01 |
| infl | infl | CPI-U NSA change, reference month `m` | **2** `[auto]` (O3; the human wrote one month) | release about mid `m+1`; value dated 2025-10 uses November CPI released December 2025 | 2026-02 |

First decision with all nine values: 1927-01 (ntis starts 1926-12); never binding (features start
1931-06). The builder writes, for every decision `t` and variable `v`, the observation date used (the
"availability receipt"), and raises if any date exceeds `month_end(t - k_v)`. Test P2 (section 12)
checks the receipt against this table and checks that no value dated after the cutoff can enter.

**What the lags buy and do not buy.** The lags are a conservative rule applied to an ex-post vintage
without release-date history. They remove the documented interpolation and release-delay exposures
(the 2025-10 inflation value, quarter-end D12/E12) under typical publication timing; they do not
undo revisions in the vintage, and historical release dates were not verified. Inflation lag 2
departs from the human's "lagged one month"; the exact trade-off is O3.

**Macro scaling `[auto]`.** At each fit, each macro variable is z-scored with the unweighted mean and
sample sd (ddof 1) over the decision months of that fit's training rows with positive window weight,
then clipped to `[-10, 10]` (numerical guard; the clip count per fit is reported). The same statistics
are applied to the validation and test months of that fit. Written `m_t in R^9`.

### 4.3 Interaction vector (GKX 2020)

`z_{i,t} = (1, m_t) (x) c_{i,t}`: **60 inputs** = 6 characteristics + 54 interactions (order: the 6
characteristics, then the 6 times `m_1`, ..., then the 6 times `m_9`). Macro main effects are not
inputs; every model has its own intercept or bias. No industry dummies `[auto]`. **Macro-free
ablation:** `z_{i,t} = c_{i,t}` (6 inputs). Feeding the interacted vector to the CAE beta network is
an `[auto]` adaptation (GKX 2021 use characteristics only; O6); the ablation is the GKX-2021 input set.

## 5. Models

All models share inputs, blocks, windows (section 6) and refit dates. Score `shat_{i,t}` is what the
portfolio rules of section 8 sort on. **Window weights** `w_r` (section 6) are per training row (all
industry-months of a target month share its weight); rows with `w_r = 0` are not in the training set.

**M0 1/N `[human]`.** Equal weight over the `N_t` eligible industries, rebalanced monthly. No score.

**M1 Naive industry momentum `[human, addition 1]`.** `shat_{i,t} = mom_{i,t}`. No learning, window
or macro. Same portfolio rules, costs and rebalancing as every model. No R2 (not a return forecast).

**M2 Pooled OLS `[human]`.** `y_{i,t+1} = a + b' z_{i,t} + e`, 61 parameters; weighted least squares:
rows scaled by `sqrt(w_r)`, solved by `numpy.linalg.lstsq(rcond=None)` in float64. A returned rank
below 61 (numpy's default tolerance) is a failed fit. Score = `yhat`.

**M3 IPCA `[human]`** (KPS 2019, restricted `Gamma_alpha = 0`): `y_{i,t+1} = zbar_{i,t}' Gamma
f_{t+1} + e`, instruments `zbar` (`L x 1`), `Gamma` (`L x K`).
- Instrument sets `[auto]` (O5; neither is specified by the human): (I-a) `zbar = (1, c_{i,t})`,
  `L = 7`, the KPS-style characteristics-plus-constant set; (I-b) `zbar = (1, z_{i,t})`, `L = 61`, the
  inputs of OLS and the networks. A validated categorical.
- **ALS.** Factor step per target month: `f_{t+1} = A_t^{-1} Gamma' Z_t' y_{t+1}`, `A_t = Gamma' Z_t'
  Z_t Gamma`. Gamma step: `[sum_t w_t (Z_t'Z_t (x) f_{t+1} f_{t+1}')] vec(Gamma') = sum_t w_t (Z_t'
  y_{t+1} (x) f_{t+1})`. **Every linear solve** uses `numpy.linalg.solve` after checking
  `numpy.linalg.cond(A) <= 1e12` `[proposed]`; a violation is a failed fit (no pseudo-inverse fallback).
- **Initialisation.** `x_{t+1} = Z_t' y_{t+1} / N_t`; `S = sum_t w_t x_{t+1} x_{t+1}'`; `numpy.linalg.eigh(S)`
  with eigenvalues sorted descending `mu_1 >= ... >= mu_L`; `Gamma_0` = eigenvectors of the `K` largest
  eigenvalues, in descending order. ALS is equivariant to `Gamma -> Gamma A`, so only the initial
  **span** matters. **Tie at the `K` boundary `[auto]`:** let the tied block be all indices `j` with
  `|mu_j - mu_K| <= 1e-10 max(|mu_K|, 1e-300)`; if it contains an index `> K` (the `K`-dimensional
  span is not unique), `Gamma_0` = the eigenvectors of the untied indices `< min(block)`, followed by
  `K - (min(block) - 1)` vectors of the tied eigenspace obtained deterministically: project the
  canonical basis vectors `e_1, e_2, ...` (index order) onto the tied eigenspace, Gram-Schmidt them
  in that order against the vectors already chosen, skip any whose residual norm is `<= 1e-8`, and
  stop when `K` columns exist. The fit is flagged ("tied initial span") and counted.
- **Normalisation after each Gamma step** (deterministic): (1) upper Cholesky `U` of `Gamma'Gamma`;
  `Gamma <- Gamma U^{-1}`, `f <- U f`; (2) `M = sum_s w_s f_s f_s' / sum_s w_s`, `eigh(M) = V D V'`
  with `D` descending, `Gamma <- Gamma V`, `f <- V' f`; (3) sign, evaluated per factor `k` in this
  **order of precedence**: first, if `|weighted mean_k| <= 1e-12 x weighted sd_k` (this includes
  `mean_k = sd_k = 0`), the sign makes the largest-absolute entry of `Gamma_{.k}` positive (lowest row
  index on ties) and the mean rule is **not** applied; otherwise factor `k` is flipped (with its
  `Gamma` column) iff its weighted mean is negative. Tied eigenvalues of `M` (relative gap `<=
  1e-10`) leave the rotation within the tied space unidentified; the reported `Gamma` is then
  flagged (forecasts are unaffected).
- **Identification and invariance.** Predictions are invariant to any rotation `(Gamma A, A^{-1} f)`,
  so the normalisation fixes only reporting and the convergence metric. Tests check the identified
  span (`Gamma Gamma'`) and forecasts, never raw `Gamma`.
- **Convergence** `[proposed]`: max absolute change of the projection `Gamma Gamma'` `< 1e-6`; at most
  5,000 iterations **per fit**. Non-convergence with finite values: last iterate used and flagged
  (count reported). Non-finite values: failed fit.
- **Prediction:** `yhat_{i,t+1} = zbar_{i,t}' Gamma lambdahat`, `lambdahat = sum_s w_s f_s / sum_s w_s`
  over the training target months, frozen at the refit (KPS predictive fit). Score = `yhat`.

**M4 MLP `[human]`** (GKX 2020 "NN" family). `yhat = g_theta(z_{i,t})`: ReLU hidden layers, dropout
(training only), linear output, float64.
- **Global objective:** `J(theta) = sum_r w_r (y_r - yhat_r)^2 / sum_r w_r + l1 sum |theta_W|` over
  training rows (`theta_W` = weight matrices, not biases).
- **Mini-batches** `[auto]`: each epoch, rows are permuted by one `torch.Generator` seeded with the
  model seed (advanced across epochs); batches are consecutive slices of `B` rows (last batch
  smaller). Batch objective `J_B = sum_{r in B} w_r e_r^2 / (|B| wbar) + l1 sum |theta_W|`, `wbar =
  sum_r w_r / n_train` (a global constant). It is unbiased for the data term of `J` under uniform row
  sampling and is **not** normalised by the batch's own weight sum.
- AdamW (betas 0.9/0.999; weight decay on weight matrices only), gradient clipping 1.0 `[inherited]`.
- **Checkpointing:** after every epoch, unweighted validation MSE over all validation rows (eval
  mode); best epoch = lowest value, ties to the earliest epoch; patience 10, at most 200 epochs
  `[proposed]`; best weights restored.
- **Ensemble:** `yhat^ens = (1/10) sum_{s=0}^{9} yhat^{(s)}`, summed in seed order 0..9 in float64.

**M5 Conditional autoencoder (primary model) `[human]`** (GKX 2021).
- Beta network `beta_{i,t} = h_theta(z_{i,t}) in R^K` (ReLU hidden layers, linear `K`-output; with no
  hidden layer it is linear in `z`).
- Factor network: managed portfolios `x_{t+1} = (Cbar_t' Cbar_t)^{-1} Cbar_t' y_{t+1}`, `Cbar_t =
  [1, C_t]` (`N_t x 7`; the 54 interaction columns are collinear within a month), precomputed in data
  preparation with the solve rule of M3 (a violation is a data error); `f_{t+1} = W x_{t+1}` (`K x 7`,
  no bias).
- **Global objective:** `J = sum_{(i,t)} w_t (y_{i,t+1} - beta_{i,t}' f_{t+1})^2 / sum w_t + l1
  sum |theta_W|` (reconstruction; uses month-`t+1` returns; not a forecast).
- **Mini-batches of whole months** `[auto]`: training months permuted each epoch (generator as in
  M4), consecutive slices of `B_m` months (last slice smaller). With `S_t = sum_{i} w_t e_{i,t+1}^2`
  the month's weighted squared error, `m_train` the number of training months with positive weight
  and `Wbar_m = sum_r w_r / m_train` the **global mean total row weight per month** (a constant of
  the fit), the batch objective is `J_b = sum_{t in batch} S_t / (|batch months| x Wbar_m) + l1 sum
  |theta_W|`. For a batch of fixed size drawn uniformly over months its expected data term is
  `sum_t S_t / sum_r w_r`, the global row-weighted objective, also when months have unequal row
  counts; with `B_m` = all it equals `J` exactly. It is **not** normalised by the batch's own row
  count or weight sum. **Unequal-size fixture (registered test, S4-06):** two months with 40 and 49
  rows, unit weights, per-row losses 1 and 0: global value `40/89 = 0.449438`; the expectation of
  `J_b` over single-month batches is `0.5 x 40/(1 x 44.5) + 0.5 x 0 = 0.449438` (equal to 1e-12);
  the rejected per-batch-row normalisation gives `0.5 x 1 + 0.5 x 0 = 0.5`, which the test must
  distinguish.
- **Checkpoint criterion `[auto]`: validation forecast error**, `sum (y - beta' lambdahat)^2 / n_v`
  (unweighted), with `lambdahat` recomputed each epoch from the current weights as below. Reason: the
  configuration selection, the primary R2 and the portfolios all use the forecast, so the stopping
  epoch is chosen on the same quantity (GKX 2021 stop on the reconstruction objective; listed in O14).
  Ties to the earliest epoch; patience 10, at most 200 epochs; best weights restored.
- **Prediction:** `yhat_{i,t+1} = beta_{i,t}' lambdahat`, `lambdahat = sum_s w_s f_s / sum_s w_s` over
  the training target months (same rule as IPCA), frozen at the refit. Predictions are invariant to
  `(beta, f) -> (A^{-T} beta, A f)`; no normalisation is applied; the ensemble averages predictions,
  never parameters. **Ensemble** as in M4. AdamW, clipping 1.0.

**M6 Residual simplex controller `[human]`** (continuity with A1a). Weight-shared score network
`g_theta: R^60 -> R`, logits `l_{i,t}` for eligible industries. `a_t = Pi(u_t + eps (softmax_masked(l_t)
- u_t))`, anchor `u_t = 1/N_t` on eligible industries (0 elsewhere), `eps = 1.0` `[inherited]`, softmax
over eligible industries, `Pi` = `aatc.models.allocation.project_simplex` on the eligible sub-vector.
Last layer zero-initialised, so `a_t = 1/N_t` exactly at initialisation (planned test P7(c)). Loss: project
mean-variance loss `-mean(r^net) + lambda var(r^net, ddof 1) + gamma mean(T)`, **lambda = 0.5**
`[inherited: project fixed lambda, configs/study2 fixed_lambda]`, gamma 0, smoothing 1e-12, on the
training periods' chronological ledger path (section 3.2), cost 10 bp, through the project simulator
bound to 49 assets (`aatc.study2.accounting.engine(49, 49)`, `Q_t = I_49`). Ineligible industries get
weight 0 and return 0.0 (never earned). Exponential windows: `mean_w = sum w r / sum w`, `var_w =
sum w (r - mean_w)^2 / (sum w - sum w^2 / sum w)`, turnover mean weighted alike; unit weights equal
`allocation_loss` exactly (planned test, S4-07). Full-batch AdamW, clipping 1.0; early stopping on the unweighted
validation-path loss, ties to the earliest epoch, patience 50, at most 500 epochs `[proposed]`; weight
decay on `g_theta` only. Annualisation 12. **Output: an allocation**, evaluated long-only only (no R2,
no long-short). Ensemble = mean of the 10 seeds' allocations (still on the simplex).

## 6. Non-stationarity, phases and physical input bounds

- **Window set `[human]`** (a validated categorical per model): expanding (`w = 1`); rolling 30 years
  (`w = 1` for the last 360 target months of the training block, else the row is excluded);
  exponential half-life 10 or 20 years (`w = 2^{-(T_end - s)/H}`, `H = 120` or `240` months, `T_end` the
  last training target month). Validation and test metrics are unweighted.
- **Blocks at a fit** (`[auto]` GKX rolling scheme; O7). Search fit: training targets 1932-01..1974-12,
  validation targets 1975-01..1989-12. Annual refit for test year `Y` (1990..2026): training targets
  1932-01..Dec `Y-16` (then the window), validation targets Jan `Y-15`..Dec `Y-1` (early stopping only),
  predictions for the decisions Dec `Y-1`..Nov `Y` (targets of year `Y`; 2026: two decisions). The
  1990 refit equals the search split. OLS and IPCA use the same training block (their validation rows
  are unused at refits). 37 refits. A descriptive sensitivity refits OLS and IPCA on all targets up to
  Dec `Y-1` (O7). The controller uses the decision-month blocks of section 3.2 (training decisions
  `<= Nov Y-16`, validation decisions Dec `Y-16`..Oct `Y-1`).
- **Three phases, kept distinct.**
  1. *Audited metadata and data quality (stage 1, done).* The audits read the full files through
     2026-09 for counts, dates, missing codes and monthly-vs-daily differences, and this revision read
     calendar dates and missing-value positions. No return mean, Sharpe ratio, predictive statistic or
     model output was computed on any period.
  2. *Validation-only hyperparameter selection (search).* Uses only targets and inputs admitted by
     `C_1990 = cut(1989-12)` (daily rows through 1989-12-29; monthly and macro reference months
     through 1989-12). All configurations, windows, `K`, instrument sets and the best-linear
     choice are fixed here and frozen (section 7).
  3. *Annual refits with checkpoint selection on settled outcomes.* Each refit re-estimates parameters
     and selects its early-stopping epoch on the validation block Jan `Y-15`..Dec `Y-1`. From the 1991
     refit onward this block contains test-era months (1990..`Y-1`) whose outcomes are settled before
     the refit. This is a pre-declared annual update of parameters and stopping epoch, not
     hyperparameter selection; no configuration is revisited (O7 offers the alternative).
- **Physical bounds `[auto]`.** The data-preparation unit writes one input bundle per fit cutoff:
  `B_Y` (`Y` = 1990..2026) contains exactly the rows admitted by `C_Y = cut(Dec Y-1)` under the shared
  rule of section 3.1 (daily trading dates `<= D_{Dec Y-1}`; monthly and macro reference months `<=`
  Dec `Y-1`, so `B_1990` contains the December 1989 monthly and Goyal rows stamped 1989-12-31), the
  availability table and the calendar fingerprint, with sha256 per file. Raw documented missing cells
  are kept (section 3.2). Search units read only `B_1990`; refit-`Y` fit units read only `B_Y`; the
  bundle reader raises if `admits` rejects any row or if the daily index fails the calendar
  validation. Prediction units read the fitted state plus feature rows of decisions `t`, each built
  from data admitted by `cut(t)`. Eligibility and weights never read target availability (test P6). The
  evaluation unit reads test-period ledger returns only after all fits and the freeze.
- **Macro ablation `[human]`:** every model with macro inputs (M2-M6) is rerun with the macro-free
  inputs, frozen hyperparameters (input dimension 60 -> 6; IPCA uses I-a), 10 seeds. Descriptive.
- **Results by period `[human, addition 2]`:** decades 1990-1999, 2000-2009, 2010-2019, 2020-2026-02,
  and subperiods 1990-1999 and 2000-end of data. Slices of the full test path (not re-simulated; the
  first month of a slice carries the turnover from the previous month). Descriptive only.

## 7. Hyperparameter search (validation only), freeze, final ensembles

- Random search per network model: **60 configurations x 3 seeds (0, 1, 2)** `[proposed from the
  human's "~60 configurations x 3 seeds"]`, sampled once from the published space with sampler seeds
  MLP 40101, CAE 40102, controller 40103 `[auto]`; each fitted on the search split with its early
  stopping.
- **Selection criterion `[auto]`:** MLP, CAE: mean over the 3 seeds of the pooled validation R2
  (section 9) of each seed's predictions; controller: mean over seeds of the validation-path loss.
  Ties (absolute difference `<= 1e-12`): fewer parameters, then lower sample index.
- OLS: all 4 windows. IPCA: 5 `K` x 2 instrument sets x 4 windows = 40 fits. Same criterion.
- **Best linear baseline `[human]`:** OLS or IPCA, whichever selected configuration has the higher
  validation pooled R2; an exact tie selects IPCA `[auto]`.
- **Freeze.** Hyperparameters, windows, `K`, instrument set and best-linear choice are frozen after the
  search and controls, before any test-period performance statistic or model output exists. The
  walk-forward refits annually with the frozen configurations. **Final ensembles:** seeds 0-9 per
  network model `[human]`. Each fit seeds python, numpy and torch with its model seed.

**Published search spaces `[proposed]`** (U = uniform over the listed values; LU = log-uniform):

| MLP | values |
|---|---|
| hidden layers | U{(32), (32,16), (32,16,8), (64,32), (64,32,16)} |
| learning rate | LU[1e-4, 1e-2] |
| L1 penalty `l1` | LU[1e-6, 1e-3] |
| weight decay | LU[1e-6, 1e-2] |
| dropout | U{0, 0.1, 0.2} |
| batch size (industry-months) | U{1024, 4096, 16384} |
| window | U{expanding, rolling 30y, exp HL 10y, exp HL 20y} |

| CAE | values |
|---|---|
| K | U{1, 2, 3, 4, 5} |
| beta hidden layers | U{(), (32), (32,16), (32,16,8), (64,32,16)} |
| learning rate | LU[1e-4, 1e-2] |
| L1 penalty | LU[1e-6, 1e-3] |
| weight decay | LU[1e-6, 1e-2] |
| dropout (beta network) | U{0, 0.1, 0.2} |
| batch size (months) | U{32, 128, all} |
| window | U{expanding, rolling 30y, exp HL 10y, exp HL 20y} |

| Controller | values |
|---|---|
| score hidden layers | U{(), (16), (32,16)} |
| learning rate | LU[1e-4, 1e-2] |
| weight decay | LU[1e-5, 1e-1] |
| dropout | U{0, 0.1} |
| window | U{expanding, rolling 30y, exp HL 10y, exp HL 20y} |

| OLS / IPCA | values (exhaustive) |
|---|---|
| OLS window | the 4 windows |
| IPCA | K in {1..5} x instruments {I-a, I-b} x the 4 windows |

Fixed for all networks: ReLU, AdamW, clip 1.0, float64, CPU, deterministic algorithms, the
checkpoint rules of section 5.

## 8. Portfolios and accounting

All portfolios use the ledger of section 3.2 (holding-period returns `R^H`, `RF^H`). Costs: **kappa =
10 bp one-way** `[human]`; sensitivities 5 and 20 bp `[human]` (re-evaluation of the same weights; the
controller is not retrained `[auto]`). First period of a path: zero traded amount (inherited,
identical for every strategy).

**Long-only books** (tilt, 1/N, controller): the project simulator `aatc.portfolio.simulator.simulate`
bound to 49 assets (`aatc.study2.accounting.engine`), float64, one row per decision: `g_t = p_t'
R^H_t`; drift `ptilde_{t+1} = p_t (1 + R^H_t) / (1 + g_t)`; turnover `T_{t+1} = sum_i |p_{i,t+1} -
ptilde_{i,t+1}|` (traded at `X_{t+1}`); net `r_t = (1 - kappa T_t)(1 + g_t) - 1`. Capital base:
compounding wealth `W_t = prod_{s <= t} (1 + r_s)`, `W_0 = 1`.
- **Tilt `[human]`:** `w_{i,t} = (1/N_t)(1 + s_{i,t})`, `s_{i,t}` the rank score of `shat_{i,t}` by the
  formula of section 4.1 (average ranks), so `sum w = 1`, `w in [0, 2/N_t]`; all scores equal gives
  1/N. Applies to M1-M5. **Controller:** its ensemble allocation. **1/N:** `1/N_t`.

**Long-short book (`[human]` "top-minus-bottom decile"; dollar-neutral, `[auto]` conventions).**
- **Legs.** A decile of 49 is 4.9, rounded to **5 industries per leg** `[auto]` (O13). Total order
  `pi_t` over the eligible industries: score descending, exact ties by column index ascending (the
  fixed 49-column order). Long leg `L_t` = the first 5 of `pi_t`; short leg `S_t` = the last 5.
  Disjoint because `N_t >= 39 >= 10`. All scores equal: long = the 5 lowest-index eligible columns,
  short = the 5 highest. A non-finite score is a failed unit.
- **Signed holdings at reset** (decision `t`, traded at `X_t`): long notional `h^L_{i,t} = 1/5` for
  `i in L_t`; short notional `h^S_{i,t} = 1/5` for `i in S_t` (held short); gross long notional 1 and
  short notional 1 **per unit of capital, reset to target at every rebalance**.
- **Financing convention:** the spread return is `R_long - R_short`; no short rebate, no financing
  charge, no margin interest, RF not added.
- **Drift and traded notional.** At `X_{t+1}`, drifted notionals are `htilde^l_{i} = h^l_{i,t} (1 +
  R^H_{i,t})` (each industry's own gross return; the leg is **not** renormalised to 1). Traded notional
  `TN^l_{t+1} = sum_i |h^l_{i,t+1} - htilde^l_i|`, `l in {L, S}`; this counts the trade that resets each
  leg to notional 1.
- **Return:** `g^l_t = sum_i h^l_{i,t} R^H_{i,t}`; `r^LS_t = g^L_t - g^S_t - kappa (TN^L_t + TN^S_t)`.
- **Capital base:** fixed capital 1 per period (P&L is swept to a non-interest cash account; notional
  is not rescaled with cumulative P&L). Cumulative P&L `P_t = sum_{s <= t} r^LS_s`, `P_0 = 0`.
- **Hand examples** (expected values for tests): (a) every long industry gains 10%, legs unchanged:
  drifted long notionals 0.22 each (sum 1.10), reset to 0.20 each: `TN^L = 5 x 0.02 = 0.10` (the draft's
  own-value normalisation reported 0); cost `kappa x 0.10 = 0.0001` at 10 bp. (b) Every short industry
  gains 10%, legs unchanged: `TN^S = 0.10`; the spread return of that period is `0 - 0.10 = -0.10`
  before costs if the long leg is flat. (c) One long name replaced after a uniform +10%: sell 0.22,
  buy 0.20, trim four names by 0.02: `TN^L = 0.22 + 0.20 + 0.08 = 0.50`.
- Applies to M1-M5.

## 9. Metrics (exact definitions)

Over the evaluated periods `t = 1..T` (test: 434):
- **Pooled OOS R2 (Gu-Kelly-Xiu)** on the monthly-file target: `R2 = 1 - sum_{(i,t)} (y_{i,t} -
  yhat_{i,t})^2 / sum_{(i,t)} y_{i,t}^2` over all evaluated industry-months, **no demeaning**. M2-M5
  only. Validation R2 is the same formula on the validation block.
- **Sharpe:** `sqrt(12) mean(e) / sd(e, ddof 1)`; long-only `e_t = r_t - RF^H_t`; long-short
  `e_t = r^LS_t` (**RF passed as zero** to `paired_estimands`).
- **CEQ:** `12 (mean(r) - lambda var(r, ddof 1))`, `lambda = 0.5` `[inherited]`, `r` the net return
  (`r^LS` for long-short). Sharpe and CEQ are `aatc.evaluation.metrics.paired_estimands(r, rf, 12, 0.5)`.
- **Maximum drawdown:** long-only `max_t (1 - W_t / max_{s <= t} W_s)` with `W_0 = 1` included;
  long-short `max_t max_{s <= t} (P_s - P_t)` in units of the fixed capital (`P_0 = 0` included).
- **Turnover:** long-only mean `T_t`; long-short mean `TN^L_t + TN^S_t`. Also volatility, total costs;
  CAGR for long-only only (`path_metrics`).
- **Undefined statistics** (consistent with section 11.6): a zero-dispersion path makes Sharpe
  undefined (NaN, warning); a zero R2 denominator is undefined. An undefined registered estimand is
  reported as "undefined", the corresponding criterion is **not met** and a Holm slot takes p = 1. This
  is not a run failure (run failures are non-finite model outputs, section 11.6).

## 10. Estimands, success criteria and inference contract

**Primary criterion `[human]`, exactly:** the CAE 10-seed ensemble beats the best linear baseline
(section 7) in **both**:
1. test pooled OOS R2: `R2_CAE > R2_best-linear` (strict point estimate), and
2. long-short Sharpe: the paired 95% bootstrap CI of `Sharpe^LS_CAE - Sharpe^LS_best-linear` (block 6)
   excludes zero from above (lower bound > 0).

Both are required. **A positive Sharpe alone does not count as success.** No multiplicity adjustment
is applied between the two conditions: requiring both can only lower the success probability compared
with either alone. The primary is a single pre-specified joint criterion outside the Holm family.
Supplementary, descriptive for condition 1: the paired bootstrap CI of the R2 difference (months
resampled with their full cross-sections: `DeltaR2* = sum_t (SSE^lin_t - SSE^CAE_t) / sum_t SST_t`),
and a Diebold-Mariano test on `d_t = (1/N_t) sum_i [(y - yhat^lin)^2 - (y - yhat^CAE)^2]`
(`aatc.study2.forecast_evaluation.dm_test`, Bartlett HAC lag 6 `[proposed]`).

**Secondary criterion `[human]`, exactly as written: the long-only tilt beats 1/N**, read as the CAE
ensemble tilt versus 1/N on **Sharpe only** (H1): positive point estimate and Holm-adjusted p <= 0.05.
CEQ (H2) is a supplementary registered contrast, not part of the criterion (O11 offers adding it).

**Holm family (FWER 0.05 within the family, 8 slots) `[auto]` (O12), centred two-sided bootstrap p:**

| slot | contrast | endpoint | role |
|---|---|---|---|
| H1 | CAE tilt - 1/N | Sharpe | secondary criterion |
| H2 | CAE tilt - 1/N | CEQ | supplementary |
| H3 | CAE long-short - naive momentum long-short | Sharpe | addition 1 |
| H4 | CAE long-short - naive momentum long-short | CEQ | addition 1, supplementary |
| H5 | CAE long-short - best-linear long-short | CEQ | supplementary |
| H6 | MLP long-short - best-linear long-short | Sharpe | registered secondary contrast |
| H7 | controller - 1/N | Sharpe | registered secondary contrast |
| H8 | controller - 1/N | CEQ | registered secondary contrast |

An excluded, failed or unexecuted slot keeps p = 1 (family size stays 8).

**Inference contract.**
- Holm controls the familywise error at 5% **within these 8 slots only**. No study-wide FWER is
  claimed across the primary criterion, the Holm family and the descriptive outputs.
- **Momentum contrast (addition 1).** RESULTS reports, in every case, the paired 95% CI (block 6) of
  `Sharpe^LS_CAE - Sharpe^LS_momentum` and states separately (a) whether that unadjusted CI excludes
  zero and (b) the Holm decision on H3. "CAE beats the naive momentum rule" is written only when H3 has a
  positive point estimate and Holm-adjusted p <= 0.05; a CI excluding zero without a Holm rejection is
  reported as exactly that.
- **Power is unquantified.** No power analysis was done; with 434 months and 5-industry legs the
  Sharpe CIs may be wide. A non-rejection is not evidence of equality.
- Everything else is descriptive (R2/Sharpe/CEQ/drawdown/turnover for M0-M6; OLS vs IPCA; naive
  momentum vs 1/N; windows; macro ablation; decades and subperiods; costs 5/20 bp; blocks 3/12; the
  month-end-close sensitivity; the all-data linear refit; placebo percentiles; DM and R2 CI).

**Paired stationary bootstrap `[human method]`** (`aatc.evaluation.inference.stationary_indices`):
monthly blocks, mean block **6** `[proposed]`, sensitivity **3 and 12** `[proposed]`, **5,000** draws
and seed **12345** `[inherited: configs/protocol.yaml]`; one index matrix (5,000 x 434) resamples both
paths and `RF^H` (zero for long-short). `Delta*_b` = the estimand difference on resample `b`. 95% CI =
2.5% and 97.5% empirical quantiles (numpy default linear interpolation). Centred p = `(1 + #{b :
|Delta*_b - Deltahat| >= |Deltahat|}) / 5001` (minimum 1/5001). Holm: `p_(k)` ascending, adjusted
`min(1, max_{j <= k} (8 - j + 1) p_(j))` (`aatc.study2.forecast_evaluation.holm`). If any resample of
a contrast is undefined, that contrast's CI and p are "undefined", its criterion is not met and its
slot takes p = 1 (the inherited `bootstrap_pair` raises instead; Study 4 calls `stationary_indices` and
`paired_estimands` through a new thin wrapper).

**Placebo `[human method; adaptation auto]`.** 1,000 draws, seed 2026, AR(1) with `phi = 0.9` and
stationary sd 0.5 `[inherited values, configs/protocol.yaml]`. One generator `numpy.random.default_rng(2026)`
fills an array `u` of shape (1000, 434, 49) in the `ar1_innovations` order (stationary start, then
innovations sd `0.5 sqrt(1 - 0.81)`). **Adaptation:** the project resets the AR(1) state per fold;
Study 4 draws one continuous path over the 434 test decisions, because its portfolios are one
continuous ledger across annual refits. **Stream sharing:** the same array is used for every model
and rule. **Masking:** all 49 industries are eligible in the test period (recorded); an ineligible
industry would keep its draws and be ignored. **Ties:** continuous draws; the total order of section 8
applies regardless. (a) Score placebo: `u` as scores, formed into long-short and tilt books on the
primary ledger at 10 bp; reference for M1-M5. (b) Allocation placebo: `residual_allocation(1/N, u,
eps = 1)` over 49 industries; reference for the controller. Percentile = `100 x #{placebo <
observed} / 1000` (0.1-point grid). Placebo results are diagnostic (section 11.5) and descriptive;
they are not inference and give no success path. The naive-momentum percentile is reported as a
calibration of the placebo.

## 11. Controls, failure semantics and hard stops

Controls run after the search and before the freeze, on synthetic panels, with each model's
**selected configuration including its selected window** (no special expanding window, no reselection)
and one fit per model and seed on the search-split layout. They use the real pipeline from the
characteristic matrix onward (feature construction is covered by tests P1-P3).

### 11.1 Synthetic layout and random streams

Balanced: 1,130 decision months x 49 industries; decisions 0..515 train (25,284 rows), 516..695
validation (8,820), 696..1129 test (21,266). Dataset `d` with seed `s_d` uses
`children = numpy.random.SeedSequence(s_d).spawn(4)` and `rng_k = numpy.random.default_rng(children[k])`:
`k = 0` raw characteristics, shape (1130, 49, 6), standard normal, rank-standardised by section 4.1
(exact 49-point grid); `k = 1` macro: `m_0 ~ N(0, I_9)` then 1,129 innovation rows, `m_t = 0.95
m_{t-1} + sqrt(1 - 0.95^2) eta_t`; `k = 2` factor, shape (1130,); `k = 3` noise, shape (1130, 49).
Models see macro z-scored by section 4.2 (the generator uses the raw states). **Synthetic RF = 0.**
**Portfolio inputs:** the synthetic return `y_{i,t+1}` is the holding-period return of decision `t`
(no daily layer, no lag), 10 bp costs, the rules of section 8.

### 11.2 C1 positive control: known nonlinear interaction `[human: "the autoencoder must beat linear"]`

Five datasets, seeds 40201-40205 `[auto]`. `f_{t+1} ~ N(0.03, 0.04^2)`; `b_{i,t} = (c_{1,i,t}^2 - 1/3)
sign(m_{1,t}) + 0.5 c_{2,i,t}`; `y_{i,t+1} = b_{i,t} f_{t+1} + e_{i,t+1}`, `e ~ N(0, 0.05^2)`.
**Exact finite-rank oracle (registered).** With `c` on the 49-point grid, `E[c^2] = 25/72`,
`E[c^4] = 0.216893`, `E[(c_1^2 - 1/3)^2] = 0.096523`, `E[b^2] = 0.183329`, `E[y^2] = E[b^2](0.04^2 +
0.03^2) + 0.05^2 = 0.0029583`. Oracle predictive R2 with the true `b lambda`: **5.577%**; the part in the
linear span (`0.5 c_2`): **2.641%**; gap **2.936 points** (computed exactly in stage 1 with rational
arithmetic; Codex obtained the same; the continuous-uniform approximation gives 5.289% / 2.559%). The
nonlinear term is orthogonal to every linear input `(1, m) (x) c` and to the intercept.
- **Fits performed per dataset:** CAE seeds 0-2 (ensemble = mean), MLP seeds 0-2 (descriptive),
  OLS and IPCA with their selected configurations (descriptive; the gate uses the family chosen as
  best linear on real validation). No portfolios.
- **Gate (the only C1 gate):** pooled over the 5 datasets' test blocks (106,330 industry-months),
  `R2_CAE-ensemble > R2_best-linear` (strict; the same form as primary condition 1). Per-dataset
  values, the MLP and the oracle are reported. No margin and no per-dataset requirement: the human
  asked only that the autoencoder beat linear, and condition 1 of the primary uses a strict pooled
  point comparison.

### 11.3 C2 pure noise `[human: "pure noise (no gain)"]`

Twenty datasets, seeds 40301-40320. `y_{i,t+1} = f_{t+1} + e_{i,t+1}`, `f ~ N(0, 0.04^2)`, `e ~ N(0,
0.05^2)`: no cross-sectional or time-series predictability. Fits: OLS, IPCA, MLP seed 0, CAE seed 0,
controller seed 0 (single seeds, not ensembles). One-sided rule `[inherited, PROTOCOL v0.11]`: a gate
**fails** if the mean over the 20 datasets exceeds `+2 SE` (SE = sample sd, ddof 1, / sqrt(20)). Seven
gates, one per endpoint the model is used for in a registered criterion or contrast. **Which
statistic each gate uses is an open human decision (O15(b)); both sets are registered here:**

| gate | model | relative statistic (set R) | centred statistic (set C) |
|---|---|---|---|
| 1 | CAE | GKX test R2 minus best-linear GKX test R2 | `CR2(CAE) - CR2(best linear)` |
| 2 | CAE | net long-short Sharpe minus best-linear net long-short Sharpe | `SR(g^LS_CAE - g^LS_lin)` |
| 3 | CAE | net tilt Sharpe minus net 1/N Sharpe | `SR(g^tilt_CAE - g^1/N)` |
| 4 | OLS | GKX test R2 | `CR2(OLS)` |
| 5 | IPCA | GKX test R2 | `CR2(IPCA)` |
| 6 | MLP | net long-short Sharpe minus best-linear net long-short Sharpe (H6) | `SR(g^LS_MLP - g^LS_lin)` |
| 7 | controller | net Sharpe minus net 1/N Sharpe (H7) | `SR(g^ctrl - g^1/N)` |

Definitions on a dataset's test block: `CR2(a) = 2 sum_{(i,t)} y_{i,t} yhat^a_{i,t} / sum_{(i,t)}
y_{i,t}^2` (the outcome-alignment part of the GKX R2, which equals `CR2(a) - sum yhat_a^2 / sum y^2`);
`g` = the **gross-of-cost** period return computed from the target holdings of section 8 (long-short
`g^L - g^S`, long-only `p_t' y_{.,t+1}`); `SR(d) = sqrt(12) mean(d) / sd(d, ddof 1)`.
- **Set C measures spurious gain with an exact zero-centred null.** Under the C2 generator the test
  outcomes are independent of everything a model or book sees at a test decision (training and
  validation data, test-block characteristics and macro) and are sign-symmetric. Each set-C
  statistic is an odd function of the test outcomes, so its null distribution is symmetric about 0
  **whatever the shrinkage or turnover** of the models.
- **Set R is not centred.** On noise a more strongly shrunk predictor has a higher expected GKX R2
  (smaller `sum yhat^2`), and a lower-turnover book has a higher expected net Sharpe. The relative
  deltas can therefore have a positive mean without any spurious gain. Their false-fail rates are
  **unquantified**. Under set R the gates are relative performance gates, and they need the human's
  explicit approval as such.
- **Reference figures (conditional).** The per-gate figure `P(t_19 > 2) = 3.0001%` and the
  Bonferroni bound `7 x 3.0001% = 21.0007%` across the seven gates hold only **conditional on a
  normal, zero-mean per-dataset statistic**. They are reference figures, not established
  false-fail rates under either set: set C is zero-centred and symmetric but not exactly normal;
  set R is not zero-centred.
- **Undefined statistics (pinned).** Per dataset: if `sd(d) = 0` and `d` is identically 0 (the two
  books coincide), the value is 0 (no gain). Any other undefined per-dataset value (`sd(d) = 0` with
  `d` not identically 0, a zero R2 denominator, a zero-dispersion net path in set R) makes the gate
  **failed** `[auto, conservative: a control that cannot be evaluated cannot pass]`. Across datasets:
  if SE = 0, the gate fails iff the mean is `> 0`. Non-finite model outputs are run failures (section
  11.6), not control results. The C1 gate is failed if either pooled R2 is undefined.
- Whatever O15 decides, the statistics of both sets are reported for all seven gates. All other C2
  statistics are descriptive.

### 11.4 Hard stop 3: Study 4 mapping (default inherited; explicit human approval needed, O15)

- OLS or IPCA (linear) or the MLP failing an applicable gate (C2, with the statistic set chosen under
  O15(b)) is **hard stop 3**: the study stops (AGENTS.md: "Linear or MLP fails any applicable
  control").
- The CAE failing C1 or any of its C2 gates is a **stop** `[auto]` (the primary model would be
  uninterpretable; the Study 4 analogue of "no sequence model survives its applicable controls").
- The controller failing C2 is excluded and reported (H7-H8 keep p = 1).
- Excluded models are never refitted, re-seeded or re-tuned; controls are never repeated.

### 11.5 Hard stop 4: diagnostic gates with a human release decision (O8; needs explicit approval)

Two diagnostic gates only, checked on the full test path at 10 bp on the primary ledger, for the
10-seed ensembles and the deterministic linear fits (single seeds are reported, never gated):
- **G1:** annualised Sharpe gain `> 0.5` of a learned model's book over its simple-rule comparator:
  long-short books of M2-M5 versus the naive-momentum long-short; tilts of M2-M5 and the controller
  versus 1/N. (Study 4 has no static-optimal rule; momentum and 1/N take that role.)
- **G2:** placebo percentile `> 99` of the Sharpe of the same books (score placebo for M2-M5, allocation
  placebo for M6).
The draft's R2 cap and CEQ checks are dropped (not in AGENTS.md hard stop 4). The naive-momentum rule
is not gated (no learning).

**Undefined gate statistics (pinned) `[auto, conservative]`.** G1 is "undefined" if either Sharpe
ratio is undefined (section 9). G2 is "undefined" if the observed Sharpe is undefined or if any of the
1,000 placebo Sharpe ratios is undefined (the percentile reference is then incomplete). An undefined
gate is handled **as triggered** (withholding and checks below), never as passed.

**Trigger record and withholding.** Any trigger writes `BLOCKED.json` (Study 2 runner pattern) with
the label "hard stop 4 triggered", the gate, model, book, statistic, threshold and the hashes of the
inputs. This original blocked record is **preserved byte-identical**: it is never modified, moved
out of the run or deleted, and a release archives a verbatim copy beside the release record. All
evaluation outputs (every performance statistic, CI, p-value, placebo percentile other than the
tripping gate value, and RESULTS text) stay withheld, and the **primary completion receipt is not
issued** (it is the receipt that P8 requires for unsealing; test P9).

**Checks before any release (D-067 pattern, Study 2 `docs/study2/DECISIONS.md` D-067 [human,
2026-11-23] and D-071).** Coverage is complete and not selected: for **every** tripping model, every
constituent seed (0-9 for an ensemble; the single deterministic fit for OLS/IPCA) of **every** one of
the 37 refits (370 trained states per tripping network ensemble, 37 per linear model); if several
books trip, all their models are covered.
- **(a) Real-data future poisoning.** For each covered state: `Pois(C_Y, seed)` (section 12, seed
  `42001 + 37 x s + (Y - 1990)` for seed `s`, `s = 0` for linear fits) applied to the real snapshot
  copy; the refit is rerun from the bundle. **Pass** iff the bundle hashes, training and validation
  arrays, window weights, scaling statistics, the per-epoch parameter trajectory, the selected epoch
  and the final parameters are bit-identical to the stored production state (`numpy.array_equal`
  with `equal_nan=True`, `torch.equal`).
- **(b) Causal-timing audit** at every test decision (all 434; the gates use the full path). **Pass**
  iff, for every input of every covered state, the shared `admits` rule holds for the decision cutoff,
  every macro receipt equals the reference month `t - k_v` of section 4.2 and matches the independent
  workbook reading of P2, the execution date equals `X_t`, the holding period equals section 3.2, and
  the calendar validation of section 3.2 passes. Zero violations are required.
- **(c) Descriptive attribution (archived before the release decision; pinned).** Dependent variable
  `d_t` = the tripping book's net return minus its G1 comparator's net return (the naive-momentum
  long-short for long-short books, 1/N for tilts and the controller) at 10 bp on the primary ledger,
  over the 434 test periods. Two separate univariate regressions with intercept through the existing
  `aatc.evaluation.posthoc.hac_attribution(y, x, lag=6, annualization=12)` (Bartlett weights `1 -
  k/7`, no small-sample correction): `x` = the market excess return over the same holding period,
  `MKT^H_t = prod_{d in H_t} (1 + MktRF_d + RF_d) - 1 - RF^H_t` (daily market file; identical
  alignment to `R^H` and `RF^H`); and `x` = the naive-momentum net long-short return `r^LS_mom,t`.
  (c) is descriptive and never a pass/fail condition.

**Release.** Release is possible only if (a) and (b) **pass for every covered state**. If any check
fails, the outputs stay withheld permanently, the failure is reported and the study stops with that
finding. If both pass, the archived (c), the check records and their hashes go to the human, who
may release by an explicit decision recorded in the Study 4 DECISIONS file (exact human text and the
hashes of the checks). Released numbers carry the **literal label "hard stop 4 triggered;
pre-registered leak checks passed; released under the Study 4 hard stop 4 rule (O8)"**, and (c) is
published with them. No automatic release, no software bypass, no receipt fabrication and no deletion
of the blocked record are permitted. **These gates give neither inference nor a success path:** a
trigger is not evidence for or against skill, and a release changes no criterion. Expected: G2 may
trigger for any model that captures published industry momentum.

### 11.6 Failure semantics and other hard stops

- **Run failures:** a non-finite loss, prediction, weight, ledger return or value of a model-ready
  array (section 3.2; documented missing cells in raw bundles are not failures), a failed solve
  check, a failed calendar validation, or a rank-deficient OLS marks the unit failed and blocks the
  run (`BLOCKED.json`, the Study 2 runner pattern). No automatic fallback model, seed or
  configuration.
- **Preparation stops:** a missing daily return in `H_t` or a missing monthly target of an industry
  eligible at a validation or test decision (section 3.2); a non-finite characteristic of an eligible
  industry (section 4.1); a missing macro value at lookup (section 4.2).
- **Undefined statistics** on finite paths: section 9 (criterion not met, Holm p = 1).
- An empty leg cannot occur (`N_t >= 39`); if it did, it is a data error and stops.
- Other inherited hard stops: three failed genuine fixes (1); frozen tests or protocol edits after the
  freeze (2); failed downloads (5); runtime above 8 hours of one unattended run without a Study 4
  multi-session decision (6; PLAN.md section 3, O10); contradictory specification (7).

## 12. Poisoning and leakage tests (pinned)

Common rules: tests live in `tests/study2/test_s45_*.py` (D-083), offline, `tmp_path` copies only.
**Cutoffs in tests.** Every test cutoff is a decision month `t` evaluated by the shared `admits` rule of
section 3.1 (`cut(t)`); no test compares raw timestamps. The **December 1989 regression case** of
section 3.1 is a frozen test asserted in P1, P4 and P5: under `cut(1989-12)` the monthly industry,
monthly factor and Goyal rows of reference month 1989-12 (stamped 1989-12-31) are admitted, kept by
poisoning and by truncation, and read by the bundle reader without an exception; the daily row
1990-01-02 and every monthly/macro row of reference month 1990-01 are rejected.
**Poison operator** `Pois(t, seed)`: every cell **not admitted** by `cut(t)` is replaced by
`100 x N(0, 1)` draws from one `numpy.random.default_rng(seed)`, then set to NaN where `(row index +
column index) % 7 == 0` (positions in the full frame, columns in stored order). **Traversal order
(pinned):** frames in the order (1) daily industry49, (2) daily market (`Mkt-RF`, `SMB`, `HML`, `RF`),
(3) monthly industry49, (4) monthly factors, (5) macro raw workbook columns in workbook order; within
a frame rows in ascending date and, within a row, columns in stored order; only non-admitted cells
consume draws; the one generator continues across frames. A test fails on any difference
(`numpy.array_equal(..., equal_nan=True)` / `torch.equal`) **or any exception**. Fixtures:
**FX-real** = the committed snapshots; **FX-tiny** = tiny networks (MLP hidden (4); CAE hidden (4),
`K = 2`, `B_m` all; controller hidden (); max 5 epochs, patience 2; seed 0) and OLS/IPCA (`K = 2`,
I-a, expanding). Every test has a non-vacuity counter-check that must change the output.
**Seeds (pinned, no overlap with any other Study 4 seed):** P1 `40401 + j` (45 cutoffs, 40401..40445);
P2 `41001 + 40 x v + j` (360 cases, 41001..41360); P3(a) `41401 + j`; P3(b) `41411 + j`; P4(a)
`41501 + j` (fit cutoff) and `41511 + 11 x j + (q - 1)` (later decision of month `q` of year `Y`);
P4(b) `41561 + j`; P6 `41601 + j`; hard-stop-4 check (a) `42001..42370` (section 11.5). Indices `j`
count the listed cutoffs, refits or decisions in ascending date order from 0; `v` is the variable's
row index (0..8) in the table of section 4.2.

- **P1 features (FX-real).** Cutoff decisions `L1` = {1931-06, 1935-09, 1943-05, 1963-07, 1971-02,
  1974-06, 1989-11, 2026-01} plus every refit cutoff Dec 1989..Dec 2025 (8 + 37 = 45 cutoffs).
  `Pois(t)` on all inputs -> eligibility mask, raw characteristics, rank scores, raw lagged macro and
  availability receipts for all decisions `<= t` identical to the unpoisoned build. December 1989
  case: at `t = 1989-12` the assertion includes that `rev_{1989-12}` and `beta_{1989-12}` are built from
  the unpoisoned rows stamped 1989-12-31. Counter-checks on the pre-rank raw characteristic of the
  first eligible column: +0.01 on its monthly return of month `t` changes `rev_t`; +0.01 on its daily
  return of `D_t` changes `vol_t`. (Fast subset: 1989-12, 1971-02, 2026-01; full list marked `slow`.)
- **P2 macro availability (FX-real macro).** Decisions `t` in {1927-01, 1989-12, 2025-11, 2025-12,
  2026-01} united with the 37 refit cutoffs (40 distinct dates; 1989-12 and 2025-12 occur in both).
  (a) For each `v` and `t`: poisoning all values of `v` with reference month `> t - k_v` (only `v`'s
  raw columns; traversal as above) leaves raw lagged `m_t[v]` (pre-scaling, pre-clip) identical.
  Counter: +1e-3 on the value of reference month exactly `t - k_v` changes raw `m_t[v]` (tested before
  scaling, so clipping cannot defeat it). (b) **Independent source binding.** The test verifies the
  sha256 of the workbook bytes (`8d210b77...be872`, manifest), then reads the Monthly sheet's `yyyymm`
  column and the raw source columns of `v` (D12, E12, Index, b/m, tbl, lty, BAA, AAA, ntis, svar, infl)
  with its own minimal reader, **without** the production parser (an AST check asserts the test
  module imports nothing from `aatc.study4`). For every decision of the P2 list and every `v`, the
  raw inputs the builder used for `m_t[v]` must equal the independently read cells of the row whose
  `yyyymm = t - k_v`, and the receipt must equal that `yyyymm`. (c) Guards, each required to make (b)
  fail: the production frame with its index shifted one month earlier (detected at the interior
  decision 1989-12, not only at the last month); one interior backdated value (the value of reference
  month `t - k_v + 1` copied into row `t - k_v` of the production frame only, at `t = 1989-12`).
- **P3 standardisation and scaling (FX-real).** (a) Decisions {1971-02, 1989-12, 2026-01}: poisoning
  the pre-rank characteristics of all other decision months leaves rank scores at `t` identical;
  counter: swapping two industries' raw values at `t` swaps their ranks. (b) Refits 1990, 1991, 2013,
  2026: poisoning macro values at the validation and test decisions of a fit leaves its scaling
  statistics identical; counter: +1e-3 on the first training decision's raw value changes the mean.
- **P4 refit isolation (FX-real, FX-tiny; refits 1990, 1991, 2013, 2026).** (a) *Post-cutoff:*
  `Pois(Dec Y-1)` (= `C_Y`) -> bundle hashes, training and validation arrays, window weights, scaling
  statistics, per-epoch parameter trajectory, selected epoch, final parameters (state dicts, `Gamma`,
  `lambdahat`, OLS coefficients) and the prediction at decision Dec `Y-1` identical; December 1989
  case: `B_1990` built from the poisoned copy contains the unpoisoned rows of reference month
  1989-12. For each later decision `t` of year `Y` (Jan..Nov `Y`; for 2026 only Jan 2026), `Pois(t)`
  leaves the prediction at `t` identical. (b) *Train state vs checkpoint:* poisoning only
  validation-block data (monthly industry and factor reference months Jan `Y-15`..Dec `Y-1`, daily
  rows after `X_{Dec Y-16}`, macro reference months after Nov `Y-16`) leaves training arrays, window
  weights, scaling statistics, the per-epoch trajectory with early stopping disabled, and OLS/IPCA
  parameters identical; the selected epoch and restored weights may change (permitted). Counter: the
  validation-loss trajectory changes.
- **P5 search and freeze (FX-real, reduced budget: 2 configurations x seed 0 per network, max 3
  epochs; OLS 4 windows; IPCA `K` in {1, 2}, I-a, expanding).** (a) The search on the full snapshot
  and on a physically truncated copy (every row not admitted by `cut(1989-12)` deleted by the shared
  rule; the December 1989 monthly and Goyal rows stamped 1989-12-31 are **kept**, and the test asserts
  they are byte-identical in both copies) gives identical outputs: bundle hash, per-configuration
  validation metrics, selected configurations, best-linear choice (bytes of the selection JSON).
  (b) **Leaky canary across the search cutoff.** A test-only feature variant builds features with the
  cutoff `cut(1990-01)` (one month past the search cutoff) and adds `1e-6 x r_{i,s+2}` to `rev` at
  every decision `s` whose month `s+2` is admitted, so the last validation decision 1989-11 reads the
  January 1990 monthly row; on the truncated copy that row is absent and the canary adds 0. The
  per-configuration validation metrics of the two runs must **differ** (the comparison can see
  leakage that crosses the cutoff; a `t+1` canary would read December 1989 in both copies and is
  rejected as vacuous). (c) The search runner raises on a bundle containing any row not admitted by
  `cut(1989-12)` (e.g. the daily row 1990-01-02 or a monthly row of reference month 1990-01) and
  accepts the December 1989 rows.
- **P6 portfolio formation (FX-real; decisions 1989-12, 2000-06, 2026-01; all rules incl. naive
  momentum and a fixed FX-tiny controller).** (a) Perturbing (+N(0, 0.01^2) draws, seed `41601 + j`)
  and (b) deleting the monthly rows of month `t+1` and the daily rows of `H_t` (whole trading days, from
  the industry and market frames) leave eligibility, scores, leg membership, tilt weights and the
  controller allocation at `t` identical (inputs built under `cut(t)`, which admits none of those
  rows); for (b) the calendar validation of section 3.2 raises for any range that includes a deleted
  day, so the ledger cannot form the period and no execution date moves. Counter: +0.01 on month
  `t-1` changes the momentum score at `t`. Also: setting a monthly target to NaN does not change
  eligibility or weights.
- **P7 determinism and worker independence (FX-tiny).** (a) Two runs of each unit give bit-identical
  states and predictions. (b) Six units run with 1 and with 3 workers give identical output hashes
  (a planned Study 4 check; worker-count independence is not yet tested for Study 4). (c) The
  controller at initialisation equals `1/N_t` exactly for masks with 49 and 39 eligible industries.
- **P8 sealed (only if O2 chooses a sealed universe).** A new Study 4 seal module (section 13) gates
  every read by a valid Study 4 unseal receipt. Tests: a read without receipt raises; a receipt with a
  wrong freeze commit or primary-completion hash raises; a `sys.addaudithook` recorder during the
  runner dry-run and the full fast suite records no `open` under the sealed directory except by the
  seal reader after a valid receipt; an AST path-literal guard is a secondary check. If O2 = (a), the
  test asserts that no sealed directory exists.

Real-scale verification repeats at runtime (PLAN.md): `Pois(C_Y)` re-fits of refits 1990 and 2026 for
MLP seed 0, CAE seed 0, controller seed 0, OLS, IPCA (10 units) must reproduce the stored states
bit-identically; refit-1990 units for the same five models rerun with a different worker count (5
units) must reproduce them.

## 13. Sealed confirmation `[human, addition 4]`: alternatives, none chosen (O2)

**Finding.** No international industry file is listed in the captured French index (2026-11-23, 311
entries; all 31 industry entries are US). The `ftp/` directory listing is forbidden (403) and six
guessed file names returned 404, so absence from the whole library is **not** established.

- **(a) No sealed universe; the untouched 1990+ test period is the decisive test**, since the design is
  not informed by test-period performance data. Pros: no new source, vendor or format risk; no extra
  multiple testing. Cons: no independent replication; the period overlaps the literature (industry
  momentum 1999; GKX stocks to 2016); no second chance. Claims: single-universe, "not externally
  replicated".
- **(b) Listed substitutes** (listed in the captured index; not downloaded):
  - Developed ex US, Europe, Japan, Asia Pacific ex Japan sorted portfolios (size x B/M, OP, Inv, Mom;
    32 three-way sorts), monthly and daily from 1990-07 (momentum from 1990-12) to 2026-09;
  - Emerging sorts, **monthly only**, from 1989-1992;
  - International country/index value-growth files, **monthly and annual only**, 1975-2025 (vendor
    change 2006/2007).
  Feasibility limits: none are industries (sorted on characteristics, rebalanced annually);
  momentum-sorted assets embed past-return signals; the **monthly-only files cannot supply the daily
  characteristics or the daily ledger**, so they need an approved feature and ledger adaptation; the
  daily files have no pre-1990 history, so training and validation would need an approved history
  rule. Developed and North America files contain US stocks and are excluded.
- **(c) Unverified leads** (no page read; licence, history, frequency and independence unknown): MSCI
  sector or industry indices, STOXX Europe 600 supersectors, regional sector ETFs, JKP Global Factor
  Data, LSEG Datastream (subscription).
- **(d) Licensed security-level construction** of non-US industry portfolios with historical industry
  classifications (paid; unverified).

US industry variants (5-48, `[ex. Dividends]`, `[Daily]`, `[Old Specification]`) are rejected as not
independent (same CRSP stocks). **Any choice other than (a)** requires, before any download: a Study
4-specific seal module (Study 2's `aatc.study2.seal.freeze_proof` and `unseal` are hard-coded to Study 2
paths, configuration and the EWJ/EWU/EWC files), the approved adaptation rules, and the D-072-style
receipt pattern (download once, hashes/counts/dates only, unseal only after the freeze and the
completed primary run by an explicit human command).

## 14. Multiple testing, degrees of freedom, contamination, risks

Registered before any fit: one primary joint criterion; one 8-slot Holm family; everything else
descriptive. Hyperparameter selection uses only data at or before 1989-12-29 with a fixed budget
(60 x 3 per network; exhaustive grids for OLS/IPCA); annual refits re-select only the stopping epoch on
settled outcomes (section 6). No seed, window, cost level, subperiod, decade, block length or model is
selected on test data (R5). Remaining degrees of freedom are the `[auto]`/`[proposed]` items in section
15. Report all seeds, models, slots (including p = 1) and descriptive tables.

**Test-contamination statement.** The design is informed by no test-period performance data: the
stage-1 audits and this revision read test-period data only for counts, dates, missing codes,
monthly-vs-daily consistency and calendar dates. The choices are not independent of the literature
(industry momentum 1999; GKX stock samples to 2016 overlap the test period).

| risk | effect | handling |
|---|---|---|
| Thin early industries (40-49 in training) | noisier training; 13 missing daily industry-days in training holding periods | eligibility rule; rank standardisation; zero-fill counted; validation/test balanced and complete |
| Post-publication decay of momentum | weaker test signal | validated windows; subperiods (descriptive) |
| Ex-post vintages (macro and French) | inputs may carry revised information | lags; "lagged ex-post data" label; macro ablation |
| `lty`/`tms` break 2022 | input shift inside the test | disclosed, not corrected |
| Target vs ledger mismatch | R2 on calendar months, books on lagged daily periods | both stated; month-end-close sensitivity |
| Small cross-section | legs of 5; wide Sharpe CIs; power unquantified | paired bootstrap; primary needs a CI excluding zero |
| Selected CAE config without hidden layer | C1 may fail -> stop | accepted; reported |
| Hard stop 4 on known anomalies | possible stop on a genuine effect | diagnostic gates; O8 release |
| Runtime | central scenario above 8 h | PLAN.md; O10 multi-session |

## 15. Open questions for the human

- **O1 Test end.** (i) **Provisional default** target months 1990-01..2026-02 (434), limited by
  Goyal; (ii) FRED extension: impossible for dp, ep, b/m, ntis, svar; (iii) (i) plus a **separate
  macro-free reporting horizon** to 2026-09 (441 months; macro-free models only; descriptive, never a
  criterion); (iv) wait for a newer Goyal vintage (changes history; new snapshot). Recommendation: (i),
  with (iii) if approved.
- **O2 Sealed confirmation.** (a), (b), (c) or (d) of section 13. No recommendation (addition 4).
- **O3 Inflation lag.** (i) **Default 2 months** everywhere: no known look-ahead, but every decision
  uses one-month-staler inflation and the human's "lagged one month" is not followed literally; (ii) lag
  1 with a release exception: at decision 2025-11 the value dated 2025-09 is used (the value dated
  2025-10 contains November CPI released in December 2025); follows "one month" and "known at month
  end" under the monthly release schedule, whose historical dates were not verified; (iii) lag 1
  literally: one look-ahead input at test decision 2025-11. Recommendation: (i).
- **O4 dp/ep/b/m lags.** (i) **Default** dp 4, ep 6, b/m 1; (ii) all lag 1 (GKX): fresher values but the
  quarter interpolation of D12/E12 can use totals published up to about 5 months later; (iii) b/m 2.
  Recommendation: (i).
- **O5 IPCA instruments** (not specified by the human). (i) **Default** validated choice {I-a, I-b};
  (ii) I-a only (KPS-style); (iii) I-b only. Recommendation: (i).
- **O6 CAE inputs.** Interacted 60-vector (default) vs characteristics only (GKX 2021; the ablation).
- **O7 Refit data rule.** (i) **Default** GKX rolling scheme (fit on targets `<= Y-16`, stop on
  `Y-15..Y-1`, settled outcomes, all models alike; linear models then ignore 15 years; all-data linear
  sensitivity); (ii) fixed epoch counts from the search and refit on all data `<= Y-1` (no test-era
  stopping data, but no stopping). Recommendation: (i).
- **O8 Hard stop 4 for Study 4.** Approve the two diagnostic gates (G1 Sharpe gain > 0.5 vs momentum /
  1/N; G2 placebo > 99), their scope (ensembles and linear fits, 10 bp, Sharpe, primary ledger) and the
  D-067-style withholding and release procedure, or replace them. Without approval, launch is blocked.
- **O9 Execution timing.** (i) **Default** one-trading-day lag (section 3.2; executable; R10);
  (ii) month-end close primary (literature convention; non-executable; trades at the close whose
  prices are inputs). Recommendation: (i), with (ii) as the registered sensitivity.
- **O10 Compute and sessions.** CPU float64 (default) or the isolated GPU float32 environment for
  MLP/CAE; ablation with 10 or 5 seeds; approval of the later timing stage (PLAN.md section 3); a Study
  4 multi-session decision (D-040 analogue) before launch.
- **O11 Secondary criterion.** (i) **Default** Sharpe only (H1), as written; (ii) Sharpe and CEQ both
  (H1 and H2). Recommendation: (i).
- **O12 Holm family.** The 8 slots of section 10.
- **O13 Long-short legs of 5** (default) vs 4, or `round(0.1 N_t)`.
- **O14 Remaining numeric `[proposed]`/`[auto]` decisions:** search spaces and budget (60 x 3);
  patience 10/50 and maximum epochs 200/500; macro clip 10; IPCA tolerance 1e-6, iteration cap 5,000,
  condition limit 1e12, tie gap 1e-10; selection tie tolerance 1e-12; CAE checkpoint on forecast error
  (vs reconstruction); weight decay on weights only; bootstrap mean block 6 (3, 12); placebo `phi` 0.9,
  sd 0.5 reused from weekly to monthly; DM lag 6; C1 generator (`lambda` 0.03, `sigma_f` 0.04,
  `sigma_e` 0.05, AR 0.95, 5 datasets); C2 (20 datasets, +2 SE); seeds 40101-40103, 40201-40205,
  40301-40320, 40401+; zero-fill of missing daily returns; first-period zero traded amount; cost
  sensitivities without controller retraining; fixed-notional long-short capital base; undefined
  statistic -> criterion not met and Holm p = 1.
- **O15 Hard stop 3 for Study 4.** (i) **Default** inherited mapping of section 11.4 (linear or MLP
  control failure = hard stop; CAE failure = stop; controller excluded); (ii) MLP excluded instead of
  stopping. Recommendation: (i) unless the human prefers (ii).

## 16. Not done in stage 1

No feature construction code, no model, no fit, no search, no control run, no portfolio, no metric,
no bootstrap or placebo, no freeze, no launch, no timing measurement, no sealed download. Only data
acquisition, audits, a read-only recount of sample sizes, calendar dates and missing-value positions,
the exact C1 oracle (rational arithmetic) and analytic runtime arithmetic (PLAN.md). Nothing here is a
result.
