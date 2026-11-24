# Study 2 post-hoc additions: volatility-managed SPY (2A) and robust static anchors (2B)

# Post-hoc exploratory (not pre-registered)

Everything in this file is post-hoc, exploratory and descriptive. It was designed on 2026-11-23,
after Study 1 and the Study 2 A1a/K paths and results existed, and was motivated by course
material (QAM chapter 6 and Moreira and Muir 2017 for 2A; the QAM estimation-error remedies, Ledoit
and Wolf shrinkage, Michaud resampling, minimum variance and DeMiguel, Garlappi and Uppal for 2B).
The design was fixed and committed before any number was computed (D-076, commit 6ab146b;
`docs/plans/study2-posthoc.md`). No variant was added afterwards. Intervals are pointwise, p-values
are unadjusted and there is **no multiplicity family and no claim of significance**. No model was
trained. Nothing here modifies the registered Study 2 results (`docs/study2/RESULTS.md`), which
remain the pre-registered record. Code `scripts/study2_posthoc/`, tests `tests/study2/test_s2posthoc_*.py`,
artifacts `results/study2/posthoc/`.

Common sample: the 722 weekly A1a out-of-sample decisions (2013-01-04 to 2026-10-30; first
execution 2013-01-07, last exit 2026-11-09), made at the last trading close of each week (697
Fridays and 25 Thursdays when Friday was a holiday), next-open execution, 5 bp costs, the shared
simulator, lambda 0.5, annualization 52, rf from the saved A1a series. **A1a-derived inputs**
(dates, returns, rf, sleeve targets, the 1/N anchor path and the diagnostic static path) carry the
label *hard stop 4 triggered; pre-registered leak checks passed; released under D-067*; the
post-hoc portfolios built on them are not A1a policies and use no A1a trained model. The sample and
the frozen A1a anchor path were reproduced exactly (difference 0.0). Every table below is
post-hoc, descriptive and unadjusted, on its own as well as in context.

## 2A. Volatility-managed SPY

**Rule (one only):** annualized forecast volatility `sigma_hat = sqrt(F * 252 / 5)` from the saved
daily real-data five-session variance forecast `F` for SPY dated on the decision date (EWMA 0.94,
HAR-RV, pooled LSTM from the forecaster evaluation; none of them fed a Study 2 policy); equity weight
`w = min(1, 0.10 / sigma_hat)`, remainder in SHY, no leverage. Target 10% (the course slide
example), cap 100% equity. Every decision date had a stored forecast; none was missing, filled or
non-positive. I recomputed the HAR-RV-managed portfolio with separate code and obtained the same
Sharpe, CEQ, mean weight, cap share and turnover.

*Table 2A-1 (post-hoc, descriptive; 722 A1a-sample weeks, D-067 release label for the sample):*

| Portfolio | Sharpe | CEQ | Vol | Max DD | Mean turnover | Total costs | Mean SPY weight | Weeks at 100% cap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| EWMA-managed | 0.686 | 0.082 | 0.101 | 0.158 | 0.095 | 0.034 | 0.765 | 24.9% |
| HAR-RV-managed | 0.701 | 0.077 | 0.091 | 0.150 | 0.160 | 0.058 | 0.695 | 2.8% |
| LSTM-managed | 0.683 | 0.087 | 0.112 | 0.175 | 0.117 | 0.042 | 0.840 | 39.9% |
| SPY | 0.811 | 0.134 | 0.160 | 0.318 | 0 | 0 | 1.000 | 100% |
| 60/40 SPY:IEF | 0.794 | 0.089 | 0.096 | 0.197 | 0.008 | 0.003 | 0.600 | 0% |
| 1/N sleeve anchor (A1a, reference) | 0.800 | 0.081 | 0.084 | 0.167 | 0.064 | 0.023 | 0.526 | 0% |

*Table 2A-2 (post-hoc, descriptive, unadjusted): paired differences, block 8, 95% CI, centred p;
blocks 4 and 13 in the tables give the same signs and the same zero-inclusion pattern.*

| Contrast | dSharpe [CI], p | dCEQ [CI], p |
|---|---|---|
| EWMA minus SPY | -0.126 [-0.311, 0.050], 0.176 | -0.052 [-0.086, -0.020], 0.002 |
| HAR-RV minus SPY | -0.111 [-0.280, 0.057], 0.195 | -0.057 [-0.090, -0.024], 0.0006 |
| LSTM minus SPY | -0.129 [-0.299, 0.038], 0.128 | -0.047 [-0.077, -0.019], 0.001 |
| EWMA minus 60/40 | -0.108 [-0.354, 0.129], 0.385 | -0.007 [-0.033, 0.016], 0.570 |
| HAR-RV minus 60/40 | -0.093 [-0.320, 0.120], 0.398 | -0.012 [-0.033, 0.008], 0.256 |
| LSTM minus 60/40 | -0.112 [-0.345, 0.118], 0.352 | -0.001 [-0.029, 0.024], 0.919 |

*Table 2A-3 (post-hoc, descriptive):* Moreira-Muir style regression of the managed excess return on
SPY excess return (Newey-West/Bartlett lag 8), an application of the paper's idea with the course
slide's 10% target and 100% cap, not a replication: annualized alpha EWMA -0.5% (HAC SE 1.0
percentage points), HAR-RV -0.4% (0.9 pp), LSTM -0.7% (1.0 pp); every alpha interval (about
+/-2 SE) includes zero; betas 0.58 (0.05), 0.53 (0.04), 0.64 (0.05).

*Reading (descriptive).* In this sample the managed portfolios cut volatility and maximum drawdown
relative to SPY (0.15-0.18 vs 0.32) at a lower CEQ than SPY (the intervals exclude zero, pointwise and
unadjusted) and a lower Sharpe whose intervals include zero. Against 60/40 no difference is
distinguishable. No alpha differs from zero; the course-paper finding of positive alpha is not
reproduced here. SPY was the strongest passive asset in 2013-2026, which favours always holding it;
the managed portfolios also pay turnover costs (up to 5.8% cumulative for HAR-RV) and the
HAR-RV version's cap share is small because its forecasts are higher. This is one sample, one target
and one rule; no statement about other targets, caps or periods follows.

## 2B. Robust static anchors over sleeves A/B/C

Per annual expanding fold, training rows only (decisions whose exit precedes the test year), the same
sleeve targets and returns as A1a. Constant sleeve weights within each fold:

- **Min-variance with Ledoit-Wolf shrinkage** (2004, scaled-identity target, closed-form intensity;
  exact long-only minimum over the simplex): shrinkage intensities were small (0.038 in 2013,
  0.017 in 2026); across the 14 folds sleeve A ranged 0.171-0.259, B 0.741-0.829 and C 0-0.009
  (C was exactly zero in 10 of 14 folds and positive in 2015, 2017, 2018 and 2020).
- **Inverse volatility:** stable: A 0.359-0.380, B 0.454-0.484, C 0.157-0.167 across folds.
- **1/N:** equal weights (the A1a-derived 1/N anchor), reproduces the A1a anchor and the Study 1 equal-weight path exactly.
- **Reference, the fitted static mix:** frozen `fit_static` at lambda 0.5; it reproduces the A1a fresh
  static (`diagnostic_static-0`) and Study 1's `static_optimal` returns and allocations exactly
  (difference 0.0). Its weights move between corners (for example about (0, 1, 0) in 2013, (0, 0, 1)
  in 2026).
- **Michaud resampled mean-variance: not executed.** The rule fixed in D-076 (500 stationary-bootstrap
  resamples per fold, never reduced; stop if the timed projection exceeds about one hour) applied. One
  frozen `fit_static` on the largest fold (2026, 1,029 training rows) took about 22 s. The projection
  for 14 folds x 500 = 7,000 fits has opposite-signed assumptions, so it is an order-of-magnitude
  estimate, not a bound: the largest-fold rate applied to every fold may overstate fit time (row-scaled
  instead: 3.7 h), while perfect parallel scaling and the omission of worker overhead may understate
  wall time, and the worker memory budget came from a post-fit RSS snapshot rather than a measured
  peak. First run: 22.1 s per fit, 7 workers, about 6.1 h. Rerun from committed code: 22.5 s, 8
  workers, about 5.5 h (3.7 h row-scaled; 2.7 h row-scaled even at the configured ceiling of 11
  workers). Every variant exceeds the one-hour rule, so the stop is supported. No resample was
  fitted and no Michaud number exists. Running it would need a separate human decision.

| Anchor | Sharpe | CEQ | Vol | Max DD | Mean turnover | Total costs |
|---|---:|---:|---:|---:|---:|---:|
| Fitted static mix (reference) | 0.615 | 0.097 | 0.147 | 0.318 | 0.041 | 0.015 |
| Ledoit-Wolf min-variance | 0.616 | 0.054 | 0.063 | 0.154 | 0.053 | 0.019 |
| Inverse volatility | 0.732 | 0.067 | 0.071 | 0.154 | 0.072 | 0.026 |
| 1/N | 0.800 | 0.081 | 0.084 | 0.167 | 0.064 | 0.023 |

Each anchor minus the fitted static mix, block 8, 95% CI, centred p (unadjusted):

| Anchor | dSharpe [CI], p | dCEQ [CI], p |
|---|---|---|
| Ledoit-Wolf min-variance | +0.001 [-0.480, 0.448], 0.997 | -0.043 [-0.097, 0.014], 0.134 |
| Inverse volatility | +0.117 [-0.216, 0.453], 0.495 | -0.030 [-0.076, 0.017], 0.205 |
| 1/N | +0.185 [-0.051, 0.431], 0.136 | -0.016 [-0.053, 0.023], 0.423 |

*Tables 2B-1 and 2B-2 (post-hoc, descriptive, unadjusted; A1a-sample dates and returns, D-067 release label).*

*Reading (descriptive).* Every interval includes zero, so none of the robust anchors is
distinguishable from the fitted static mix on either endpoint. The point estimates are consistent in
direction with the estimation-error argument for Sharpe (the less estimated anchors have higher
Sharpe, 1/N the highest) and with the risk-aversion lambda 0.5 utility for CEQ (the fitted static mix,
which takes more risk, has the highest CEQ). The fitted static mix's weights jump between corners
from fold to fold while the shrunk and inverse-volatility weights are stable; this is an observed
pattern consistent with estimation error, but the comparison does not identify its cause. These
patterns are one sample and not tests of a hypothesis.

## Reproduction and provenance

`uv run --frozen python scripts/study2_posthoc/vol_managed.py` (about 15 s) and `robust_static.py`
(about 3 minutes; Michaud stops by its time rule); both refuse to overwrite without `--force`. Outputs
embed the git HEAD, dirty flag and sha256 of every input. The first runs recorded a dirty tree
because the scripts were not yet committed. The committed outputs are the reruns from the committed
code (HEAD 82e1220); they still record `dirty: true` because their own untracked output directory
was the only uncommitted path. I compared the CSV tables of the first runs and the reruns: they are
byte-identical. The JSON files differ in provenance and timing fields (for example the measured fit
duration, 22.1 s versus 22.5 s) and were not compared field by field; the first-run artifacts were
not retained in the repository.
