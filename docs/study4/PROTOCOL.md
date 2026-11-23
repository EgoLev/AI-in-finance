# Study 4: cross-sectional allocation across the 49 French industries: protocol DRAFT, stage 1

**STATUS: DRAFT, NOT FROZEN.** Stage 1 only (D-080): nothing in this document has been implemented,
fitted, trained, frozen or launched, and no Study 4 performance number exists. Branch `study45`.
Studies 1-3 files, results and tags are untouched. Once frozen, this protocol inherits AGENTS.md
(R1-R10 and every hard stop); on conflict, AGENTS.md and the frozen protocol take precedence over chat.

Markers: `[human]` = fixed by the human instruction (`docs/study45/human-instruction.md`, including
additions 1, 2 and 4, recorded as D-080/D-081); `[auto]` = a drafting choice with its reason, open to
review. Every `[auto]` item that changes what can be claimed is repeated in section 14 (open questions).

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

## 2. Data (recorded from the stage-1 audits, not assumed)

| item | value | source |
|---|---|---|
| Industry returns | French 49 industries, **value-weighted**, monthly, 1926-07..2026-09, 1,203 x 49, decimal simple returns, CRSP 202609 vintage | `docs/study4/data-audit-french.md` "Source and snapshot"; `data/study4/french49m/manifest.json` |
| Missing cells | 2,868 sentinel cells (-99.99/-999 -> NaN): Soda, FabPr, Guns, Gold first return 1963-07 (444 each); Softw 1965-07 (468); Hlth 1969-07 (516); Rubbr 60 (48 leading + internal gap 1943-07..1944-06); Paper 36 (first 1929-07); PerSv 12 (first 1927-07) | audit "Missing codes"; manifest `missing_code_cells_by_column` |
| Factors | `Mkt-RF`, `SMB`, `HML`, `RF`, monthly, 1926-07..2026-09, no missing cell | `factorsm.parquet` in the same manifest |
| Daily industry and market | `data/study2/french/industry49.parquet` (26,338 days x 49, 1926-07-01..2026-09-30, same CRSP 202609 vintage) and `market.parquet` (`Mkt-RF`, `SMB`, `HML`, `RF`) | audit section (a); recomputed read-only in stage 1 (shape, dates; minimum 15 and maximum 27 trading days per month) |
| Monthly vs compounded daily | median absolute difference 1.08 bp; 1.46% of comparable industry-months above 10 bp; maximum 20.74% (RlEst 1932-04); a small tail of differences beyond two-decimal rounding remains | audit section (a) (corrected figures per the Codex data review; the audit's "beyond rounding bound" shares are superseded and not used) |
| Macro | Goyal `PredictorData2025.xlsx`, Monthly sheet, 1871-01..2025-12, sha256 `8d210b77...be872`; derived dp, ep, tms, dfy | `docs/study4/data-audit-macro.md` "Primary source"; `data/study4/macro/manifest.json` |
| FRED secondary | BAA, AAA, TB3MS, GS10, CPIAUCNS, CPIAUCSL to 2026-10, current vintage, **not merged** | data-audit-macro.md "Secondary source" |
| International | **no international industry portfolios** in the French library | `docs/study4/data-audit-intl.md` "Answer" |

**Roles.** The monthly file is the only return source for targets and portfolio accounting. The daily
file is used only for the daily-based characteristics (12-month volatility, idiosyncratic volatility,
maximum daily return) `[auto]`, so the monthly/daily construction differences never enter a target.
RF for month `m` is the French monthly `RF` (identical to Goyal `Rfree`, audit "Sanity check").

**Macro caveats carried into every report.** (1) The workbook is an **ex-post vintage** (modified
2026-08-18), not real-time; values may be restated. (2) D12 and E12 are piecewise linear within
calendar quarters, so a mid-quarter value already moves toward the quarter-end total (data-audit-macro.md
section (c)). (3) `infl` for 2025-10 and 2025-11 is the Sep-to-Nov CPI change split equally (no
October 2025 CPI was published), so it uses November CPI released in December 2025. (4) `lty` changes
definition in 2022 (Ibbotson long-term yield to 2021, GS10 from 2022; median level difference 28 bp
before 2022, 26 bp over the full overlap), so `tms` has a break inside the test period; no correction
is applied `[auto]` (a splice would itself be a design choice informed by test-period data). (5) `csp`
ends 2002-12 and is not used. (6) The workbook has no `CRSPvw` column (only `CRSP_SPvw(x)`); no market
column from the workbook is used. **The design is labelled "lagged ex-post data", never "point-in-time".**

## 3. Timing, target and sample

- **Decision** at month end `t` (calendar month end of the last trading day). Every input uses data
  dated `<= t` (R1), with the macro lags of section 4.2.
- **Target** `y_{i,t+1} = r_{i,t+1} - RF_{t+1}`: the industry's monthly excess return over month
  `t+1`. `RF_{t+1}` is the one-month T-bill return of month `t+1`, known at its start.
- **Execution convention `[auto]`:** portfolios are formed at the close of month `t` and earn the
  month-`t+1` monthly return (the standard convention of the monthly literature; the monthly file has
  no open prices). This departs from the project's next-open execution rule. Information use is still
  causal (nothing after `t` enters a decision). A **registered descriptive sensitivity** imposes a
  one-trading-day implementation lag: the new portfolio earns the compounded daily return from the
  second trading day of `t+1` to its last trading day, and the old (drifted) portfolio earns the first
  trading day (daily file; industry-months with an incomplete daily month use the monthly return and are
  counted). Open question O9 asks whether this should be primary.
- **Eligibility.** Industry `i` is eligible at decision month `t` iff (a) its monthly return exists in
  every month `t-59..t`; (b) its daily return exists on every trading day of every month `t-11..t`.
  For training and evaluation, the industry-month also needs `r_{i,t+1}`. No imputation. `N_t` is the
  number of eligible industries. (This is the full-window rule of the audit, data-audit-french.md
  section (b), "Convention".)
- **Recorded counts** (target months; recomputed in stage 1 by an independent read-only script with
  the rule above and matching the corrected audit figures; the audit script itself is being fixed by
  the lead): first decision month with any eligible industry 1931-06 (39 industries); first full
  calendar year of target months 1932 (40-41 industries); all 49 eligible from decision month 1974-06.

| block | target months | months | industry-months | industries per month |
|---|---|---|---|---|
| train | 1932-01..1974-12 | 516 | 22,316 | 40-49 |
| validation | 1975-01..1989-12 | 180 | 8,820 | 49 |
| test (default, Goyal-limited) | 1990-01..2026-02 | 434 | 21,266 | 49 |
| test (alternative, to French end) | 1990-01..2026-09 | 441 | 21,609 | 49 |

  Target months 1931-07..1931-12 (39-40 industries) are not used: training starts at the first full
  feature year `[human]`.
- **Test end `[auto]` default: 2026-02**, limited by the Goyal workbook. With the lags of section 4.2 the
  binding variables are the lag-1 ones (last value 2025-12), so the last decision month is 2026-01 and
  the last target month 2026-02 (dp lag 4 and ep lag 6 bind only at decision 2026-04 and 2026-06; infl
  lag 2 at 2026-02). FRED can extend only `tbl`, `AAA`, `BAA`, `lty` and `infl`, not dp, ep, b/m, ntis
  or svar, so the 9-variable macro set cannot be extended with authorised sources. Alternatives are in
  open question O1.

## 4. Inputs

### 4.1 Characteristics (returns only `[human]`; exact definitions `[auto]`)

At decision month end `t`, for eligible industry `i` (monthly returns `r_{i,s}`, daily returns
`r_{i,d}`, monthly market excess return `x_s = Mkt-RF_s`, daily `x_d = Mkt-RF_d`, `RF_d` daily):

| name | definition | data | window |
|---|---|---|---|
| `mom` (12-2) | `prod_{s=t-11}^{t-1} (1 + r_{i,s}) - 1` (skips month `t`) | monthly | 11 months inside the 12-month eligibility window |
| `rev` (1m) | `r_{i,t}` | monthly | month `t` |
| `vol` (12m) | sample standard deviation (ddof = 1) of all daily `r_{i,d}` in months `t-11..t` | daily | 12 months, complete days |
| `beta` (60m) | OLS slope of `r_{i,s} - RF_s` on `x_s`, `s = t-59..t`: `sum (x_s - xbar)(y_s - ybar) / sum (x_s - xbar)^2` | monthly | 60 months |
| `ivol` | `sqrt(sum_d e_d^2 / (n_t - 2))`, `e_d` the residuals of the within-month OLS (with intercept) of `r_{i,d} - RF_d` on `x_d` over the `n_t` trading days of month `t` | daily | month `t` (`n_t >= 15` in every month of the file, so the guard `n_t >= 15` never binds) |
| `maxret` | `max_d r_{i,d}` over the trading days of month `t` | daily | month `t` |

Minimum-observation rule: the full window, as in the eligibility rule; any missing input month or day
makes the industry ineligible at `t` (no partial windows). A non-finite characteristic for an eligible
industry is a data error that stops the data-preparation unit (no fallback).

**Rank standardisation** (GKX 2020 convention), per decision month across the `N_t` eligible
industries, separately for each characteristic: `c_{j,i,t} = 2 (rank_{j,i,t} - 1) / (N_t - 1) - 1`,
with ascending ranks 1..`N_t` and **average ranks for ties** (so `sum_i c_{j,i,t} = 0` exactly and
`c in [-1, 1]`). `N_t >= 39` always, so the denominator is positive. The vector
`c_{i,t} = (mom, rev, vol, beta, ivol, maxret)` has 6 entries.

### 4.2 Macro state variables (9; human list `[human]`, lags `[auto]`)

The human list has **nine** variables: the eight of GKX (2020) (dp, ep, b/m, ntis, tbl, tms, dfy,
svar) plus inflation. Definitions are Goyal and Welch (2008): `dp = log D12 - log Index`,
`ep = log E12 - log Index`, `tms = lty - tbl`, `dfy = BAA - AAA`; b/m, tbl, ntis, infl, svar as in the
workbook (units in data-audit-macro.md). At decision month end `t`, variable `v` takes the value
dated `t - k_v`:

| v | dp | ep | b/m | tbl | tms | dfy | ntis | infl | svar |
|---|---|---|---|---|---|---|---|---|---|
| `k_v` | 4 | 6 | 1 | 1 | 1 | 1 | 1 | 2 | 1 |

Reasons (data-audit-macro.md section (c)): every value at most `t-1` as in GKX; dp and ep come from
quarter-interpolated 12-month sums that are public only weeks to months after the quarter; ep lag 6
matches the 6-month delay of Goyal, Welch and Zafirov (2024); b/m already uses lagged book values;
infl lag 2 covers the CPI release in month `m+1` and the 2025-10 imputation (at decision 2025-12 the
value dated 2025-10 uses November CPI, released in December 2025). **These lags are a conservative
`[auto]` rule applied to an ex-post vintage without release-date history.** Inflation lag 2 departs
from the human's "lagged one month" rule and is open question O3; dp/ep/b/m lags are O4.

**Macro scaling `[auto]`:** at each fit, each macro variable is z-scored with the mean and sample
standard deviation (ddof = 1) over the decision months of that fit's **training block** inside its
window (unweighted, also for exponential windows), then clipped to `[-10, 10]` (a numerical guard; the
number of clipped values per fit is reported). The same statistics are applied to the validation and
test months of that fit. Written `m_t in R^9`.

### 4.3 Interaction vector (GKX 2020 Kronecker construction)

`z_{i,t} = (1, m_t) (x) c_{i,t}`, the Kronecker product of the 10-vector `(1, m_t)` with the
6-vector `c_{i,t}`: **60 inputs** = 6 characteristics + 54 characteristic-by-macro interactions
(order: the 6 characteristics, then the 6 times `m_1`, ..., then the 6 times `m_9`). As in GKX, the
macro main effects are not inputs; every model has its own intercept or bias. No industry dummies
`[auto]` (the assets are the industries; dummies would turn the model into per-industry mean
forecasts). **Macro-free ablation:** `z_{i,t} = c_{i,t}` (6 inputs).

Attribution note: the Kronecker interaction design is from Gu, Kelly and Xiu (2020, RFS); the CAE paper
(GKX 2021) feeds characteristics only to the beta network. Feeding the interacted vector to the CAE
beta network is an `[auto]` adaptation to implement the human's macro-interaction requirement
(open question O6); the macro-free ablation is the GKX-2021 input set.

## 5. Models (each with the quantity it outputs)

All models share inputs, blocks, windows (section 6) and refit dates. Score `shat_{i,t}` is what the
portfolio rules of section 8 sort on.

**M0 1/N `[human]`.** Equal weight over the `N_t` eligible industries, rebalanced monthly. No score.

**M1 Naive industry momentum `[human, addition 1]`.** Score `shat_{i,t} = mom_{i,t}` (raw 12-2
momentum; ranks are identical to sorting on `c_mom`). No learning, no window, no macro. Same long-short
and long-only tilt rules, costs and rebalancing as every model. No R2 (it is not a return forecast).

**M2 Pooled OLS `[human]`.** `y_{i,t+1} = a + b' z_{i,t} + e`, 61 parameters, weighted least squares
with the window weights `w_s` of section 6 per row (every industry-month in a month gets that month's
weight), solved by `numpy.linalg.lstsq` on `sqrt(w)`-scaled rows in float64. Score = `yhat`. A
rank-deficient design is a failed fit (stop, section 11).

**M3 IPCA `[human]`** (Kelly, Pruitt and Su 2019, restricted model `Gamma_alpha = 0`):
`y_{i,t+1} = zbar_{i,t}' Gamma f_{t+1} + e`, with instruments `zbar_{i,t}` (`L x 1`) and `Gamma`
(`L x K`).
- Instruments `[auto]`, a validated categorical: (I-a) `zbar = (1, c_{i,t})`, `L = 7` (characteristics
  plus constant, the brief); (I-b) `zbar = (1, z_{i,t})`, `L = 61` (the same inputs as OLS and the
  networks). The constant enters as an instrument, not as a separate intercept; the unrestricted
  `Gamma_alpha` model is not run.
- Estimation: alternating least squares on the unbalanced panel. With `Z_t` (`N_t x L`) and `y_{t+1}`:
  factor step `f_{t+1} = (Gamma' Z_t'Z_t Gamma)^{-1} Gamma' Z_t' y_{t+1}`; Gamma step solves
  `[sum_t w_t (Z_t'Z_t (x) f_{t+1} f_{t+1}')] vec(Gamma') = sum_t w_t (Z_t' y_{t+1} (x) f_{t+1})`.
  Initialisation: the first `K` eigenvectors of `sum_t w_t x_{t+1} x_{t+1}'`, with
  `x_{t+1} = Z_t' y_{t+1} / N_t`. After each Gamma step, normalise: `Gamma' Gamma = I_K`, the factors'
  window-weighted second-moment matrix diagonal with descending entries, and each factor's weighted
  mean positive. Convergence: max absolute change of Gamma `< 1e-6`; at most 5,000 iterations.
  Non-convergence with finite values: the last iterate is used and flagged (count reported).
  Non-finite values: failed fit (section 11).
- Prediction: `yhat_{i,t+1} = zbar_{i,t}' Gamma lambdahat`, with `lambdahat` the window-weighted mean of
  the fitted factors over the training block, frozen at the refit (KPS "predictive" fit). Score = `yhat`.
- `K in {1, 2, 3, 4, 5}` and the instrument set are chosen on validation (section 7).

**M4 MLP `[human]`** (GKX 2020 "NN" family). `yhat = g_theta(z_{i,t})`: feed-forward, ReLU hidden
layers, dropout, linear output, float64. Loss: window-weighted mean squared error over training rows
plus `l1 * sum |theta|` (weights, not biases). AdamW, gradient clipping 1.0 (project setting),
mini-batches of industry-months shuffled each epoch by a `torch.Generator` seeded with the model seed.
Early stopping: validation MSE (unweighted) after every epoch; patience 10; at most 200 epochs; the
best-epoch weights are restored. Score = `yhat`.

**M5 Conditional autoencoder (primary model) `[human]`** (GKX 2021).
- Beta network: `beta_{i,t} = h_theta(z_{i,t}) in R^K` (ReLU hidden layers, linear `K`-output; with no
  hidden layer it is linear in `z`).
- Factor network: characteristic-managed portfolios
  `x_{t+1} = (Cbar_t' Cbar_t)^{-1} Cbar_t' y_{t+1}`, `Cbar_t = [1, C_t]` (`N_t x 7`), and
  `f_{t+1} = W x_{t+1}` (`W` is `K x 7`, one linear layer, no bias). The managed portfolios use the 7
  columns `(1, c)` only: the 54 interaction columns are collinear within a month (macro is constant
  across industries), so `Z_t' Z_t` would be singular.
- Training: reconstruction `yrec_{i,t+1} = beta_{i,t}' f_{t+1}` (uses month-`t+1` returns; it is not a
  forecast); loss = window-weighted MSE of `y - yrec` plus the L1 penalty; mini-batches of whole months
  (each month keeps its cross-section); AdamW, clipping 1.0; early stopping on validation
  reconstruction MSE, patience 10, at most 200 epochs, best weights restored.
- **Prediction rule:** `yhat_{i,t+1} = beta_{i,t}' lambdahat`, `lambdahat` = window-weighted mean of
  `f_s` over the training block's target months, frozen at the refit (the same rule as IPCA). Score =
  `yhat`. **Ensemble** = mean of the 10 seeds' `yhat`.
- `K in {1, ..., 5}` is part of the random search.

**M6 Residual simplex controller `[human]`** (continuity with A1a). A weight-shared score network
`g_theta: R^60 -> R` gives logits `l_{i,t} = g_theta(z_{i,t})` for eligible industries. Allocation
`a_t = Pi( u_t + eps (softmax_masked(l_t) - u_t) )`, with anchor `u_t = 1/N_t` on eligible industries
and 0 elsewhere, `eps = 1.0` (project), softmax over eligible industries only, and `Pi` the Euclidean
simplex projection `aatc.models.allocation.project_simplex` applied to the eligible sub-vector. The
last layer is zero-initialised, so at initialisation `a_t = 1/N` exactly (tested). Loss: the project
mean-variance loss `-mean(r^net) + lambda var(r^net, ddof = 1) + gamma mean(T)` with **lambda = 0.5**
`[human]`, gamma = 0 and smoothing epsilon 1e-12 (project config), on the training block's
chronological monthly path, cost 10 bp, through the project simulator bound to 49 assets
(`aatc.study2.accounting.engine(49, 49)` with identity sleeve maps `Q_t = I_49`). Ineligible
industries get weight 0 and a return of 0.0 in `R` (never earned). For exponential windows the mean,
variance and turnover mean are window-weighted
(`mean_w = sum w r / sum w`; `var_w = sum w (r - mean_w)^2 / (sum w - sum w^2 / sum w)`); with unit
weights this equals `allocation_loss` exactly (tested). Full-batch AdamW, clipping 1.0; early stopping
on the unweighted validation-path loss (exact absolute value), patience 50 epochs, at most 500 epochs,
best weights restored; weight decay on `g_theta` only. Annualisation 12. **Output: an allocation, not a
forecast.** It has no R2 and no long-short portfolio; it is evaluated as a long-only allocation only.
Ensemble = mean of the 10 seeds' allocations (a convex combination, so still on the simplex).

## 6. Non-stationarity: windows, refits and ablation

- **Window set `[human]`** (a categorical hyperparameter chosen on validation per model): expanding
  (`w_s = 1`); rolling 30 years (`w_s = 1` for the last 360 target months of the training block, else
  0); exponential half-life 10 or 20 years (`w_s = 2^{-(T_end - s)/H}`, `H = 120` or `240` months,
  `T_end` the last target month of the training block). Weights apply to training rows only; validation
  and test metrics are unweighted.
- **Blocks at a fit.** The search fit uses training targets 1932-01..1974-12 and validation targets
  1975-01..1989-12. **Annual test refit for test year `Y` (1990..2026) `[auto]`** (GKX rolling scheme):
  training block = targets from 1932-01 to Dec `Y-16` (then the window), validation block = targets
  Jan `Y-15`..Dec `Y-1` (15 years, used only for early stopping and, for networks, nothing else),
  predictions for the target months of year `Y`. The 1990 refit is therefore exactly the search split.
  All models (OLS and IPCA included) use the same training block, so every model has the same
  information. 37 refits; the 2026 refit predicts 2026-01..2026-02 only (default test end).
  A **descriptive sensitivity** refits OLS and IPCA on all targets up to Dec `Y-1` (open question O7).
- **Macro ablation `[human]`**: every model that uses macro inputs (M2-M6) is rerun with the macro-free
  inputs, keeping its frozen hyperparameters (only the input dimension changes, 60 -> 6; IPCA uses
  instrument set I-a); 10 seeds for networks. Descriptive.
- **Results by period `[human, addition 2]`**: decades 1990-1999, 2000-2009, 2010-2019,
  2020-2026-02, and subperiods 1990-1999 and 2000-end of data (after the publication of industry
  momentum, Moskowitz and Grinblatt 1999; McLean and Pontiff 2016). Sub-period metrics are computed on
  slices of the full test path (not re-simulated; the first month of a slice carries the turnover from
  the previous month). **Descriptive; never used for any selection.**

## 7. Hyperparameter search (validation only), freeze, final ensembles

- Random search per network model: **60 configurations x 3 seeds (0, 1, 2)** `[human]`, sampled once
  from the published space below with sampler seeds MLP 40101, CAE 40102, controller 40103 `[auto]`.
  Each configuration fitted on the search split with early stopping.
- **Selection criterion `[auto]`:** MLP and CAE: the mean over the 3 seeds of the pooled validation
  R2 (section 9) of that seed's predictions; controller: the mean over seeds of the validation-path
  loss. Ties (equal to 1e-12): the configuration with fewer parameters, then the lower sample index.
- OLS: all 4 windows (deterministic). IPCA: all 5 K x 2 instrument sets x 4 windows = 40 deterministic
  fits. Same criterion (validation R2).
- **Best linear baseline `[human]`:** OLS or IPCA, whichever has the higher validation pooled R2 of its
  selected configuration; an exact tie selects IPCA `[auto]`.
- **Freeze.** All hyperparameters, windows, K, the instrument set and the best-linear choice are frozen
  after validation and before any test-period target is read. The test walk-forward refits annually with
  the frozen configuration (only parameters are re-estimated). **Final ensembles:** seeds 0-9 per
  network model (`[human]` 10 seeds). Each fit seeds python, numpy and torch with its model seed.

**Published search spaces `[auto]`** (U = uniform over the listed values; LU = log-uniform):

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

Fixed for all networks: ReLU, AdamW (betas 0.9/0.999), gradient clip 1.0, float64, CPU, deterministic
algorithms, early-stopping rules of section 5.

## 8. Portfolios and accounting

All portfolios rebalance monthly at decision `t` and hold through `t+1`. Costs: **kappa = 10 bp
one-way** `[human]`; sensitivities 5 and 20 bp (re-evaluation of the same weights; the controller is
not retrained) `[auto]`. Accounting is the project simulator `aatc.portfolio.simulator.simulate`,
bound to 49 assets (`aatc.study2.accounting.engine`), float64: gross `g_t = p_t' R_t`, drift
`ptilde_t = p_{t-1} (1 + R_{t-1}) / (1 + g_{t-1})`, turnover `T_t = sum_i |p_{i,t} - ptilde_{i,t}|`
(`T = 0` in the first month of a path, the inherited convention, identical for every strategy), net
`r_t = (1 - kappa T_t)(1 + g_t) - 1`. `R` holds total monthly returns.

- **Long-short (`[human]` "top-minus-bottom decile")**: a decile of 49 is 4.9, rounded to **5
  industries per leg** `[auto]`. Long leg `L_t` = the 5 highest `shat`, short leg `S_t` = the 5 lowest,
  equal weight 1/5 within each leg; ties at a boundary broken by the fixed column order (lower index
  first) `[auto]`. Each leg is simulated as a long-only portfolio; the spread return is
  `r^LS_t = g^L_t - g^S_t - kappa (T^L_t + T^S_t)` (a zero-investment return restruck monthly with
  one unit long and one unit short). Applies to M1-M5.
- **Long-only tilt `[human]`**: `w_{i,t} = (1/N_t)(1 + s_{i,t})`, `s_{i,t}` the rank score of
  `shat_{i,t}` by the rank-standardisation formula of section 4.1 (average ranks), so
  `sum_i w = 1` exactly and `w in [0, 2/N_t]`. No free parameter. Applies to M1-M5.
- **Controller**: its ensemble allocation `a_t` directly (long-only only).
- **1/N**: `w = 1/N_t`.

## 9. Metrics (exact definitions)

Over the evaluated months `t = 1..T` (test: 434 months by default):
- **Pooled OOS R2 (GKX)**: `R2 = 1 - sum_{(i,t)} (y_{i,t} - yhat_{i,t})^2 / sum_{(i,t)} y_{i,t}^2`,
  summed over all evaluated industry-months, excess returns, **no demeaning**. Models M2-M5 only.
  Validation R2 is the same formula over the validation block.
- **Sharpe**: `sqrt(12) * mean(e) / sd(e, ddof = 1)` with `e_t = r_t - RF_t` for long-only portfolios
  and `e_t = r^LS_t` for long-short (already a zero-investment excess return).
- **CEQ**: `12 * (mean(r) - lambda var(r, ddof = 1))`, `lambda = 0.5`, `r` the net return (`r^LS` for
  long-short). These two are `aatc.evaluation.metrics.paired_estimands` with annualisation 12.
- **Maximum drawdown**: `max_t (1 - W_t / max_{s <= t} W_s)`, `W_0 = 1`, `W_t = prod (1 + r_s)`
  (`r^LS` for long-short, descriptive); **turnover**: mean `T_t` (long-short: mean of `T^L + T^S`).
  Also CAGR, volatility and total costs from `path_metrics`.
- A zero-dispersion path gives NaN with a warning (inherited); a NaN in a registered estimand makes
  that slot p = 1 and is reported.

## 10. Estimands, success criteria and inference

**Primary criterion `[human]`, exactly:** the CAE 10-seed ensemble **beats the best linear baseline**
(section 7) in **both**:
1. test pooled OOS R2: `R2_CAE > R2_best-linear` (strict point estimate), and
2. long-short Sharpe: the paired 95% bootstrap CI of `Sharpe^LS_CAE - Sharpe^LS_best-linear` excludes
   zero from above (lower bound > 0).

Both conditions are required. **A positive Sharpe alone does not count as success.** The primary is a
single pre-specified joint criterion outside the Holm family (the Study 2/3 convention), reported with
its CI and unadjusted centred p. Supplementary for condition 1 (descriptive): the paired bootstrap CI of
the R2 difference (months resampled with their full cross-sections:
`DeltaR2* = sum_t (SSE^lin_t - SSE^CAE_t) / sum_t SST_t` over the resampled months), and a
Diebold-Mariano test on `d_t = (1/N_t) sum_i [(y - yhat^lin)^2 - (y - yhat^CAE)^2]`
(`aatc.study2.forecast_evaluation.dm_test`, Bartlett HAC lag 6 `[auto]`).

**Secondary criterion `[human]`:** the long-only tilt beats 1/N. Defined `[auto]` as the **CAE
ensemble tilt** minus 1/N, with positive point estimates and Holm-adjusted p <= 0.05 on **both** H1
(Sharpe) and H2 (CEQ) below.

**Holm family (FWER 0.05, 8 slots) `[auto]`, centred two-sided bootstrap p-values:**

| slot | contrast | endpoint |
|---|---|---|
| H1 | CAE tilt - 1/N | Sharpe |
| H2 | CAE tilt - 1/N | CEQ |
| H3 | CAE long-short - naive momentum long-short (addition 1) | Sharpe |
| H4 | CAE long-short - naive momentum long-short (addition 1) | CEQ |
| H5 | CAE long-short - best-linear long-short | CEQ |
| H6 | MLP long-short - best-linear long-short | Sharpe |
| H7 | controller - 1/N | Sharpe |
| H8 | controller - 1/N | CEQ |

H1-H2 decide the secondary criterion; H3-H4 answer addition 1 ("does the CAE beat the naive momentum
rule"); H3-H8 are registered secondary contrasts and are not success criteria. An excluded, failed or
unexecuted slot keeps p = 1 (the family size stays 8). **Descriptive only:** everything else (all
tables of R2/Sharpe/CEQ/drawdown/turnover for M0-M6; OLS vs IPCA; naive momentum vs 1/N; windows;
macro ablation; decades and subperiods; cost 5/20 bp; block 3/12; the one-day-lag sensitivity; the
all-data linear refit; placebo percentiles; the DM test and R2 CI).

**Paired stationary bootstrap `[human]`** (`aatc.evaluation.inference.stationary_indices`): monthly
blocks, mean block **6**, sensitivity **3 and 12**, **5,000** draws, seed **12345**; the same index
matrix resamples both paths and RF. `Delta*_b` = the estimand difference on resample `b`. 95% CI =
the 2.5% and 97.5% percentiles of `Delta*`. Centred p = `(1 + #{b : |Delta*_b - Deltahat| >= |Deltahat|}) / 5001`.
Holm: sort p ascending, adjusted `p_(k) = min(1, max_{j <= k} (8 - j + 1) p_(j))`
(`aatc.study2.forecast_evaluation.holm`). "Beats" = positive point estimate and adjusted p <= 0.05.
Bootstrap pairing needs `aatc.evaluation.inference.bootstrap_pair` semantics with annualisation 12 and
lambda 0.5; because that function reads the Study 1 `Protocol` object, Study 4 calls
`stationary_indices` and `paired_estimands` directly with the same algebra (new thin wrapper).

**Placebo `[human]` (project approach):** 1,000 draws, seed 2026, AR(1) innovations per industry with
`phi = 0.9`, stationary sd 0.5, stationary initialisation, one path over the 434 test months
(`ar1_innovations` algebra, 49-dimensional). (a) **Score placebo**: the innovations are used as scores
`shat`, formed into long-short and tilt portfolios by section 8; reference distribution for the
long-short and tilt Sharpe/CEQ of M1-M5. (b) **Allocation placebo**: `residual_allocation(1/N, u,
eps = 1)` over 49 industries (`placebo_null` pattern); reference for the controller. Percentile =
`100 * #{placebo < observed} / 1000`. The naive-momentum percentile is reported as a calibration of
the placebo (descriptive).

## 11. Controls, failure semantics and hard stops

Controls run after the search and before the freeze, with each model's selected configuration and a
single fit on the search-split layout (train 516 / validation 180 / test 434 months, 49 industries
balanced, expanding window), on synthetic panels. They use the real pipeline from the characteristic
matrix onward (the synthetic characteristics bypass feature construction; feature construction is
covered by the poisoning tests).

**C1 Positive control: known nonlinear characteristic-by-state interaction `[human]`.** Five datasets,
seeds 40201-40205 `[auto]`. Per dataset: 1,130 months x 49 industries; 6 raw characteristics i.i.d.
N(0, 1) per industry-month, rank-standardised by section 4.1 (`c`); 9 macro states, independent AR(1)
`m_{k,t} = 0.95 m_{k,t-1} + sqrt(1 - 0.95^2) eta`, `eta ~ N(0,1)`, stationary start; one factor
`f_{t+1} ~ N(lambda, sigma_f^2)` with `lambda = 0.03`, `sigma_f = 0.04`; exposures
`b_{i,t} = (c_{1,i,t}^2 - 1/3) sign(m_{1,t}) + 0.5 c_{2,i,t}`; returns
`y_{i,t+1} = b_{i,t} f_{t+1} + e_{i,t+1}`, `e ~ N(0, 0.05^2)` i.i.d. Independent numpy streams per
dataset: 0 characteristics, 1 macro, 2 factor, 3 noise. The `(c_1^2 - 1/3) sign(m_1)` part is outside
the span of `z = (1, m) (x) c` (its cross-sectional correlation with every linear input is zero in
population), so linear models can capture only the `0.5 c_2` part. Population predictive R2 (analytic,
treating `c` as U[-1, 1]): `E[b^2] = 4/45 + 0.25/3 = 0.172`; `E[y^2] = 0.172 (0.04^2 + 0.03^2) + 0.05^2
= 0.00293`; true `b lambda`: `0.172 x 0.03^2 / 0.00293 = 5.3%`; linear part: `(0.25/3) x 0.03^2 /
0.00293 = 2.6%`.
- **Pass rules `[auto]`:** on **every** dataset, (i) CAE 3-seed ensemble (seeds 0-2) test R2 minus the
  best-linear (chosen by validation R2 on that dataset) test R2 > 0.01; (ii) MLP 3-seed ensemble the
  same; (iii) OLS and IPCA test R2 > 0.005 (they must recover the linear part: pipeline sanity).
**C2 Pure noise `[human]`.** Twenty datasets, seeds 40301-40320: the C1 layout with
`y_{i,t+1} = f_{t+1} + e_{i,t+1}`, `f ~ N(0, 0.04^2)` (zero mean, no cross-sectional or time-series
predictability), `e ~ N(0, 0.05^2)`. Every model M2-M6, model seed 0. For each model, over the 20
datasets: **fail** if mean test R2 > +2 SE, or mean long-short Sharpe > +2 SE, or mean (tilt or
controller) Sharpe minus 1/N Sharpe > +2 SE (SE = sample sd / sqrt(20); the inherited one-sided rule
of PROTOCOL v0.11).

**Failure semantics (inherited, AGENTS.md hard stop 3; no retry, no tuning to reinstate):**
- OLS, IPCA (the linear models) or MLP failing an applicable control (C1 (iii) or C2 for the linear
  models; C1 (ii) or C2 for the MLP) is **hard stop 3**: the study stops.
- The CAE failing C1 (i) or C2 is a **stop** as well `[auto]` (the primary model would be
  uninterpretable; conservative extension of hard stop 3).
- The controller failing C2 is excluded and reported (H7-H8 keep p = 1).
- Excluded models are never refitted, re-seeded or re-tuned.

**Hard stop 4 (inherited; mapping `[auto]`, open question O8).** Checked for every fitted model, every
seed and every ensemble on the test period, on Sharpe and CEQ: (i) long-only tilt or controller
`DeltaSharpe > 0.5` versus 1/N (1/N stands in for "static-optimal", which Study 4 does not have); (ii)
long-short `DeltaSharpe > 0.5` versus the naive-momentum long-short; (iii) any placebo percentile > 99%;
(iv) pooled test R2 > 0.05 `[auto plausibility bound]`. Any trigger: "hard stop 4 triggered" is
recorded, the run stops, and the registered release procedure applies (poisoning re-run on every
tripping refit, causal-timing audit of every input, release only by an explicit human decision with an
exact label, as in D-067). Expected consequence: (iii) may trigger for genuine, published industry
momentum; this is accepted as conservative and is open question O8.

**Other inherited hard stops:** three failed genuine fixes (1); frozen tests or protocol edits after the
freeze (2); failed downloads (5); runtime above 8 hours of one unattended run without human
authorisation (6; see PLAN.md section 3); contradictory specification (7). **Failed-fit handling:** a
non-finite loss, prediction, weight or metric in any unit marks the unit failed and blocks the run
(`BLOCKED.json`, the Study 2 runner pattern); there is no automatic fallback model, seed or
configuration. An empty leg (fewer than 10 eligible industries) cannot occur (`N_t >= 39`); if it did,
it is a data error and stops.

**Poisoning tests (split by cutoff; each asserts bit-identity with `numpy.array_equal`/`torch.equal`
and includes a sensitivity counter-check that perturbing the first value just inside the boundary does
change the output, so no test is vacuous).** Perturbation = replace the values by a fixed-seed random
array times 100 (seed 40401) and set some to NaN.
- **P1 features** (cutoff = each decision month in a sample of 24 plus every refit cutoff): perturb
  monthly and daily returns dated after `t` -> every characteristic and rank score at decisions `<= t`
  unchanged. Counter-check: perturbing month `t` changes `rev` at `t`.
- **P2 macro lag**: for each variable `v`, perturb values dated after `t - k_v` -> `m_t` unchanged;
  perturbing the value dated `t - k_v` changes it (the lag is exactly `k_v`).
- **P3 standardisation**: rank scores at `t` unchanged when other months are perturbed; macro z-score
  statistics of a fit unchanged when validation/test macro values are perturbed.
- **P4 training windows and refits** (every refit year `Y`): perturb all returns of target months
  `>= Y-01` and macro values dated `>= Y-01` -> the training/validation arrays, window weights,
  scaling statistics, fitted parameters (state dicts, Gamma, `lambdahat`), early-stopping epoch, and
  the predictions for January `Y` unchanged.
- **P5 search and freeze**: perturb everything after 1989-12 -> all search results, selected
  configurations, windows, K, instrument set and the best-linear choice unchanged.
- **P6 portfolio formation**: perturb returns of month `t+1` -> weights at `t` unchanged.
- **P7 trained state**: two runs of the same unit give bit-identical state dicts and predictions
  (determinism), and the controller at initialisation equals 1/N exactly.
- **P8 sealed**: no code path outside the sealed reader opens a sealed folder (AST/path guard, Study 2
  pattern), if a sealed universe is chosen.

## 12. Sealed confirmation `[human, addition 4]`: alternatives, not chosen

The French library has **no international industry portfolios** (data-audit-intl.md "Answer": 311
entries, all 31 industry entries US-only; HEAD probes for six plausible international industry file
names returned 404). Per addition 4, the alternatives are listed **without a choice**:

- **(a) No sealed universe; the untouched 1990+ test period is the decisive test**, since the design is
  not informed by test data. Pros: no new source, vendor or format risk; directly comparable with the
  design universe; no extra multiple testing. Cons: no independent replication; the period is untouched
  by this project but not by the literature (industry momentum published 1999; GKX stock samples to
  2016), so design priors may reflect published findings from part of the test period; no second
  chance if the period is unusual. *What it does to the claims:* every Study 4 claim is a single-
  universe out-of-sample claim on 1990-2026-02, labelled "not externally replicated".
- **(b) French international sorted portfolios** (Developed ex US, Europe, Japan, Asia Pacific ex Japan
  6/25 size x B/M, OP, Inv, Mom sorts and 32 three-way sorts, monthly from 1990-07, momentum sorts from
  1990-12, to 2026-09; emerging sorts from 1989-1992; country/index value-growth files 1975-2025).
  Pros: same vendor and format (parser reuse), free, non-US stocks, easy to seal by the Study 2
  pattern. Cons: not industries (a different economic object, rebalanced each June); momentum-sorted
  portfolios embed past-return signals; no pre-1990 history in the same universe (training and
  validation would have to come from the US design or a short local window); published factor-
  literature objects; country files end 2025-12 and change vendor 2006/2007. Developed and North
  America files are excluded (they contain US stocks). *What it does to the claims:* a pass would show
  transfer of the method to a different non-US cross-section, not industry rotation; it needs its own
  adaptation rules (asset count, characteristics) registered before unsealing.
- **(c) Other free international industry sources**: **none verified** (network access in stage 1 was
  limited to the French library). Unverified leads: MSCI sector or industry indices, STOXX Europe 600
  supersectors, regional sector ETFs, JKP Global Factor Data, LSEG Datastream (subscription). US 5-48
  industry variants and the 49-industry `[ex. Dividends]`/`[Daily]` files are rejected as not
  independent (the same CRSP stocks). *What it does to the claims:* the closest to an industry
  replication, but licence, history, independence and frequency are unknown and would need a separately
  authorised verification step.

Whatever is chosen, the sealed pattern applies (`aatc.study2.seal`): download once, hashes, counts and
dates only, no value inspection, unseal only after the freeze and the completed primary run by an
explicit human command with a receipt (D-072 eligibility pattern). Open question O2.

**Test-contamination statement.** The design is informed by **no test-period performance data**. The
stage-1 audits read data through 2026-09 only for counts, dates, missing codes and monthly-vs-daily
consistency statistics; no return mean, Sharpe ratio, predictive statistic or model output was
computed. The macro set follows GKX (2020) and the human list; the lags follow the audit. The choices
are not independent of the literature: industry momentum (1999) and GKX (stocks to 2016) published
results that overlap the test period, and the human specification itself follows that literature.

## 13. Multiple testing and researcher degrees of freedom

Registered before any fit: one primary joint criterion; one 8-slot Holm family; everything else
descriptive. Selection happens only on 1975-1989 validation data with a fixed budget (60 x 3 per
network; exhaustive small grids for OLS/IPCA). No seed, window, cost level, subperiod, decade, block
length or model is selected on test data (R5). Remaining degrees of freedom are the `[auto]` items in
this draft, each fixed before the freeze and listed in section 14. The window, K and instrument choices
are themselves searched on validation, so they are not free in the test. Report all seeds, all models,
all slots (including p = 1 slots) and all descriptive tables.

**Risk register.**

| risk | effect | handling |
|---|---|---|
| Thin early industries (9 enter late; training panel unbalanced, 40-49) | noisier training, construction noise in daily features of thin industries (RlEst, Coal, Gold, Toys, BusSv outliers) | eligibility rule; rank standardisation; validation/test balanced at 49 |
| Post-publication decay of industry momentum | test signal weaker than training signal; windows may matter | windows as a validated hyperparameter; subperiods 1990-1999 vs 2000-end (descriptive) |
| Macro vintage and interpolation look-ahead | macro inputs carry ex-post information | lags 4/6/2; "lagged ex-post data" label; macro ablation shows the dependence |
| `lty`/`tms` break 2022; ltr/corpr not used | shift in one input inside the test | disclosed; not corrected |
| Small cross-section (49) | long-short legs of 5; noisy Sharpe; low power | paired bootstrap; primary needs a CI excluding zero |
| Goyal end 2025-12 | test ends 2026-02 | O1 |
| Same-close execution | optimistic timing | one-day-lag sensitivity; O9 |
| Hard stop 4 on known anomalies | possible stop on a genuine effect | O8; release procedure |
| Runtime | central scenario above 8 h | PLAN.md; human-launched multi-session |
| Literature overlap with the test period | weaker out-of-sample status | section 12 statement; O2 |

## 14. Open questions for the human

- **O1 Test end.** Options: (i) **default** target months 1990-01..2026-02 (434), limited by Goyal;
  (ii) extend with FRED: impossible for dp, ep, b/m, ntis, svar (only tbl, AAA, BAA, lty, infl are on
  FRED), so the 9-variable set cannot be extended; (iii) (i) plus the macro-free ablation models run to
  2026-09 (441 months), descriptive only; (iv) wait for a newer Goyal vintage (would change history).
  Recommendation: (i), optionally with (iii).
- **O2 Sealed confirmation.** (a), (b) or (c) of section 12. No recommendation (addition 4).
- **O3 Inflation lag.** 2 months (draft; covers the release month and the 2025-10 imputation) versus
  the human's one month (GW 2008). Recommendation: 2.
- **O4 dp/ep/b/m lags.** dp 4, ep 6, b/m 1 (draft) versus all lag 1 (GKX) or b/m 2. Recommendation:
  the draft.
- **O5 IPCA instruments.** Validated choice {characteristics + constant, interacted + constant}
  (draft; a stronger baseline) versus characteristics only (the brief). Recommendation: the draft.
- **O6 CAE inputs.** Interacted 60-vector into the beta network (draft) versus characteristics only
  (GKX 2021; covered by the ablation). Recommendation: the draft.
- **O7 Refit data rule.** GKX rolling scheme (fit on targets `<= Y-16`, early stop on `Y-15..Y-1`, all
  models alike; draft) versus a fixed number of optimisation steps from validation and refit on all data
  `<= Y-1`. Recommendation: the draft, with the all-data linear sensitivity.
- **O8 Hard stop 4 mapping.** References (1/N for long-only, naive momentum for long-short), placebo
  > 99% for long-short, and the R2 > 0.05 bound. The placebo rule may stop the study on a genuine
  momentum effect. Recommendation: keep it (conservative) or have the human pre-register a long-short
  exemption with the D-067-style release procedure.
- **O9 Execution timing.** Same-close month-end convention primary (draft) or the one-trading-day lag
  primary. Recommendation: the draft (literature-comparable), lag as registered sensitivity.
- **O10 Compute.** CPU float64 (draft) or the isolated GPU float32 environment for MLP/CAE; ablation
  with 10 or 5 seeds; authorise multi-session human-launched runs (PLAN.md section 3).
- **O11 Secondary criterion.** CAE-ensemble tilt on both Sharpe and CEQ (draft) versus Sharpe only.
- **O12 Holm family.** The 8 slots of section 10.
- **O13 Long-short legs of 5 industries** for "decile" of 49 (draft) versus 4 or 10% of `N_t` rounded.
- **O14 Numerical `[auto]` items:** search spaces, early-stopping patience/epochs, macro clip 10,
  control generator parameters and pass margins (0.01, 0.005), DM lag 6, IPCA tolerance, seeds
  40101-40401.

## 15. Not done in stage 1

No feature construction code, no model, no fit, no search, no control run, no portfolio, no metric,
no bootstrap or placebo, no freeze, no launch, no sealed download. Only data acquisition, audits, a
read-only recount of sample sizes and analytic runtime arithmetic (PLAN.md). Nothing here is a result.
