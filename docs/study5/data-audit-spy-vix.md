# Study 5 — SPY / VIX data audit and simulator-parameter estimation

Scope: inputs for the deep-hedging simulators of Study 5 (short 30-trading-day ATM call on an
SPY-like underlying; GBM and Heston with calm/crisis domain randomization). **Development data
only: every number below uses observations dated ≤ 2012-12-31** (AGENTS.md R3). This is
parameter estimation, not network training.

- Script: `scripts/study45_data/estimate_sim_params.py` (no network, no training)
- Output: `results/study5/estimation.json` (all values below come from it; it also stores the
  pre-declared constants, git HEAD `cfce924…` with dirty flag `true` at run time, and input hashes)
- Tests: `tests/study2/test_s45_estimation.py` (12 unit tests, synthetic data, offline)
- Rerun: `uv run --frozen python scripts/study45_data/estimate_sim_params.py --force`

## 1. Cutoff guard

A single loader (`load_guarded`) reads each parquet file with a pyarrow row filter
`Date <= 2012-12-31`, so rows after the cutoff are never put into a frame. It then
asserts that the maximum date is ≤ cutoff, the dates strictly increase, and no values are missing.
File-level facts (row count and last date in the file) come from parquet metadata and row-group
statistics only. The JSON records `cutoff: 2012-12-31` and
`cutoff_assertion.all_used_dates_le_cutoff: true` (max used date 2012-12-31 for both series).

The poisoning test (`test_poisoning_after_cutoff_leaves_every_estimate_bit_identical`) checks
the full output of `estimate()` (every estimate, bootstrap interval, range and audit fact). It
compares the output for (a) the original synthetic files, (b) files whose post-2012 rows were
replaced by junk (negative prices, NaN dividends, NaN VIX, dates dropped from VIX after the
cutoff), and (c) files with all post-2012 rows removed. All three outputs are byte-identical
JSON. The positive control changes the VIX close on 2012-12-31 and checks that the fitted
full-window κ changes.

## 2. Source files

| | SPY | VIX |
|---|---|---|
| File | `data/snapshot/SPY.parquet` | `data/study2/risk/VIX.parquet` |
| sha256 (recomputed, matches manifest) | `ebab1e3882a6e019c02aa622f8fb0075dbc2cd3fef9665a98a5b52d0ef36504d` | `70105b38c42561c0cc79ac180589c5f425aaa118dbece1a6733a76868147b1d3` |
| Vendor / ticker | yfinance 1.8.0, `SPY`, raw prices + actions | yfinance 1.8.0, `^VIX`, Close only |
| Rows / dates in file (metadata) | 5502, 2005-01-03 … 2026-11-13 | 5504, 2005-01-03 … 2026-11-13 |
| Rows / dates used | 2013, 2005-01-03 … 2012-12-31 | 2013, 2005-01-03 … 2012-12-31 |
| Columns read | Close, Dividends, Adj Close (audit cross-check only) | Close |
| Units | USD prices; returns are decimals | **percent** (20.0 = 20 % annualized) |

Units are enforced in code: `vix_percent_to_variance` rejects values outside [1, 200] (so VIX in
decimal form, e.g. 0.2, raises) and returns v = (VIX/100)². SPY simple returns must satisfy
|R| < 1. Both checks have unit tests. VIX in the used window ranges from 9.89 (2007-01-24) to 80.86
(2008-11-20), with mean 21.50 and median 18.61, which is consistent with percent units.

## 3. Returns and dividends

SPY daily total return dated t: `R_t = (Close_t + Div_t) / Close_{t-1} − 1`
(`aatc.data.returns.close_to_close`, cash dividend credited on the ex-date), and the log return is
`x_t = log(1 + R_t)`. The first row has no return, so 2012 returns are used. There are 32 dividend
ex-dates in the window (2005-03-18 … 2012-12-21, sum USD 20.139). There are no splits and no missing values.
Cross-check only: the largest absolute daily difference against the vendor `Adj Close`
pct-change is 2.3e-4 (cause not investigated; presumably the vendor's dividend-adjustment
convention). Adj Close is not used for estimation.

There are 2 returns with |R| > 10 %: 2008-10-13 (+14.52 %) and 2008-10-28 (+11.69 %). The worst day
is 2008-10-15 (−9.84 %).

## 4. Calendar alignment and stale values

- SPY and VIX have **identical session calendars** up to the cutoff: 2013 common sessions,
  0 dates present only in SPY, 0 present only in VIX. The script raises if the calendars differ.
- There are 2 gaps over 4 calendar days, shared by both series: 2007-01-03 (market closed on 2007-01-02, the
  national day of mourning) and 2012-10-31 (Hurricane Sandy closure on Oct 29–30). An Euler step across
  such a gap is still treated as one step, dt = 1/252.
- Possibly stale values (close equal to the previous session's close):
  - SPY: 7 days (2005-01-28, 2005-08-22, 2005-11-08, 2007-12-19, 2010-08-31, 2012-07-30, 2012-10-31). The longest run is 2 equal closes.
  - VIX: 12 days. The longest run is 3 equal closes (2005-08-18/19/22).
  - Given 2-decimal quotes these are plausible genuine ties. They are not altered.
  - 2005-01-28 is unchanged in both series; it is flagged here and left as is.

## 5. Horizon overlap with a 30-trading-day option

VIX is the 30-**calendar**-day implied volatility of **S&P 500 index (SPX) options**, not SPY
options. In the used calendar, 30 calendar days contain on average 20.66 sessions (min 16, max
22). The option's 30 sessions span on average 43.5 calendar days (min 42, max 48). So VIX
covers about the first two thirds of the option's life. Treating VIX as "the" implied vol of a
30-trading-day SPY option is a proxy with three limitations:

1. the maturity does not match (≈ 21 vs 30 sessions);
2. the underlying is SPX, not SPY (SPY pays dividends, has a tracking difference and an American exercise style);
3. VIX is a model-free variance swap rate across strikes, not the ATM implied volatility, so it sits above ATM IV through the skew.

## 6. Estimation method

All constants are pre-declared in the script and copied to `constants` in the JSON:

- dt = 1/252 per session step;
- windows:
  - full: 2005-01-01..2012-12-31;
  - calm: 2005-01-01..2007-06-30 and 2010-01-01..2012-12-31, pooled;
  - crisis: 2008-01-01..2009-12-31;
- stationary bootstrap: Politis–Romano, circular, mean block length 20 sessions, seed 12345, 1000 draws, 2.5/97.5 percentiles.

**GBM.**
- Estimator: `sigma_hist = std(x, ddof=1)·√252`, with iid SE `sigma/√(2(n−1))`. Alternative: `sigma_VIX = mean(VIX)/100`.
- **The GBM simulator uses sigma_hist** (physical). sigma_VIX is kept as a sensitivity.
- The bootstrap resamples sigma_VIX from all VIX levels using its own random stream. The
  return and paired transition draws use their original stream.

**Heston.** The fit uses forward implied variance `v_t = (VIX_t/100)²` as a proxy
for latent spot variance.
- Model and fit:
  - Euler discretization: `v_{t+1} − v_t = κ(θ − v_t)dt + ξ√(v_t dt)·e_t`.
  - The fit is Gaussian quasi-ML with conditional variance ξ²v_t dt, which equals weighted least squares.
  - Divide by √v_t and run OLS of `y = Δv/√v_t` on `[1/√v_t, √v_t]` with no intercept.
- Coefficients: b1 = κθ dt and b2 = −κ dt. So `κ = −b2/dt`, `θ = −b1/b2`, `ξ = √(RSS/(n−2)/dt)`.
- Standard errors: OLS covariance plus the delta method for κ and θ; `ξ/√(2(n−2))` for ξ.
- Transitions and residual autocorrelation pairs are formed within each segment. Bootstrap
  blocks may still wrap across the pooled boundary.
- ρ is the Pearson correlation of the standardized variance innovation e_t with `x_{t+1}/√v_t`. Its SE is Fisher `(1−ρ²)/√(n−3)`.
- v0 is the mean of v_t over transition origins in the window. This is an `[auto]` choice
  for the documented starting level.
- The main κ and θ bootstrap intervals are conditional on κ > 0. The JSON separately
  reports the unconditional κ interval and the number of draws with κ ≤ 0.

**Ranges for domain randomization (per regime).**
- The point estimate is divided and multiplied by 1.25 (−20 % / +25 %) for κ, θ, ξ, v0
  and the GBM sigma.
- `[ρ−0.1, ρ+0.1]` for ρ, clipped to [−0.99, −0.1].

**Simulation assumptions.** The simulators use zero drift, zero rates, zero dividends
and zero variance risk premium (λ = 0).

Mean VIX² divided by realized variance is 1.18× in the full window, 1.50× in calm and
1.00× in crisis. Fitted θ is above realized variance in the full and calm windows. In
crisis, fitted θ is 0.1197 and realized variance is 0.1202.

## 7. Estimates

The table includes analytic SEs and bootstrap 95 % percentile intervals [p2.5, p97.5].
The κ and θ intervals are conditional on κ > 0.

| Window (sessions) | sigma_hist | sigma_VIX | κ | θ | ξ | ρ | v0 |
|---|---|---|---|---|---|---|---|
| full (2013 rows, 2012 transitions) | 0.2205 (SE 0.0035) [0.173, 0.277] | 0.2150 [0.190, 0.245] | 2.555 (SE 1.381) [0.35, 5.94] | 0.0581 (SE 0.0222) [0.036, 0.268] | 0.660 (SE 0.010) [0.50, 0.82] | −0.734 (SE 0.010) [−0.773, −0.700] | 0.0575 [0.043, 0.076] |
| calm (1381 rows, 1379 transitions) | 0.1533 (SE 0.0029) [0.129, 0.181] | 0.1760 [0.157, 0.194] | 4.719 (SE 2.037) [1.49, 9.26] | 0.0352 (SE 0.0089) [0.025, 0.074] | 0.525 (SE 0.010) [0.38, 0.67] | −0.727 (SE 0.013) [−0.773, −0.691] | 0.0352 [0.027, 0.044] |
| crisis (505 rows, 504 transitions) | 0.3470 (SE 0.0109) [0.236, 0.453] | 0.3209 [0.261, 0.387] | 3.613 (SE 3.041) [0.63, 11.35] | 0.1197 (SE 0.0635) [0.065, 0.501] | 0.942 (SE 0.030) [0.57, 1.31] | −0.759 (SE 0.019) [−0.811, −0.718] | 0.1206 [0.078, 0.173] |

Bootstrap draws with κ ≤ 0 (excluded for κ, θ): full 64/1000, calm 8/1000, crisis 112/1000.
The unconditional κ interval is [−0.93, 5.91] for full, [1.17, 9.24] for calm and
[−2.73, 11.18] for crisis. It crosses zero in the full and crisis windows.

Diagnostics:

| | Feller 2κθ ≥ ξ² | 2κθ / ξ² | half-life (sessions) | regression R² | resid. skew / excess kurt. | lag-1 ac resid / resid² |
|---|---|---|---|---|---|---|
| full | **no** | 0.68 | 68.4 | 0.0024 | 1.88 / 19.4 | −0.14 / 0.17 |
| calm | yes | 1.20 | 37.0 | 0.0049 | 2.82 / 28.1 | −0.13 / 0.26 |
| crisis | **no** (borderline) | 0.98 | 48.3 | 0.0037 | 1.30 / 10.4 | −0.14 / 0.09 |

Randomization ranges (from `ranges` in the JSON):

| | GBM sigma | κ | θ | ξ | ρ | v0 |
|---|---|---|---|---|---|---|
| calm | [0.1226, 0.1916] | [3.776, 5.899] | [0.0282, 0.0440] | [0.420, 0.657] | [−0.827, −0.627] | [0.0282, 0.0440] |
| crisis | [0.2776, 0.4338] | [2.891, 4.517] | [0.0958, 0.1496] | [0.753, 1.177] | [−0.859, −0.659] | [0.0965, 0.1508] |

## 8. Fit quality and caveats (plain statement)

- **The Heston diffusion fits the VIX² dynamics poorly.**
  - The mean-reversion drift explains < 0.5 % of daily variance changes (R² 0.002–0.005), so κ is weakly identified. Its bootstrap intervals span roughly an order of magnitude (full window 0.35–5.94), and θ inherits this weakness.
  - The standardized innovations are strongly right-skewed and fat-tailed (excess kurtosis 10–28), consistent with jumps in VIX.
  - The innovations show negative lag-1 autocorrelation (≈ −0.14), consistent with VIX mean-reverting faster than at a daily CIR rate or with microstructure noise.
  - Squared innovations are autocorrelated, so the volatility of volatility is itself time-varying.
- **The pre-declared ranges obtained by dividing and multiplying by 1.25 are narrower than the sampling uncertainty** for κ and θ in every window and for crisis ξ. They define the domain randomization. ρ is precisely estimated (≈ −0.73 to −0.76, stable across regimes), and its ±0.1 range is wider than its bootstrap interval.
- **Feller fails** for full and crisis and can fail inside the calm ranges (for example κ, θ at the lower bound and ξ at the upper bound). The Heston simulator therefore needs a positivity-preserving scheme (for example full truncation). The ranges are not adjusted for this.
- The crisis window is short (504 transitions) and dominated by the autumn of 2008. 11 % of the bootstrap draws show no mean reversion.
- The GBM physical sigma (0.2205 full) and sigma_VIX (0.2150) almost coincide over the full window. They differ by regime: calm VIX is above realized vol (0.176 vs 0.153) and crisis VIX is below it (0.321 vs 0.347).
- Naive iid SEs (sigma_VIX, v0) ignore the strong persistence of VIX and understate the uncertainty. Use the bootstrap intervals.
- The proxy limitations in §5 (SPX vs SPY, 30 calendar days vs 30 sessions, variance swap vs ATM IV) and the λ = 0 / martingale simplification in §6 apply to every Heston number.
