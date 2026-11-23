# Study 2 post-hoc additions (2A volatility-managed SPY, 2B robust static anchors)

**Post-hoc exploratory (not pre-registered).** Designed on 2026-11-23, after Study 1 results and
the Study 2 A1a/K paths exist, from course material (QAM chapter 6 / Moreira and Muir 2017 for 2A;
QAM estimation-error remedies, Ledoit-Wolf, Michaud, minimum variance, DeMiguel et al. 1/N for 2B).
Nothing here modifies the frozen Study 2 protocol, evaluation, tags or any frozen file. Every number
produced is labelled post-hoc, descriptive and kept in separate files
(`results/study2/posthoc/`, `docs/study2/POSTHOC.md`). All choices below are fixed BEFORE any
post-hoc number is computed; no variant, cap, target, window or resample count may be added or
changed after seeing results. No model is trained (the only "fitting" is the frozen Study 1 static
softmax fit and closed-form/quadratic-program estimators on training rows).

## Common conventions
- Same 722 out-of-sample weeks, decision/execution/exit dates, `rf`, costs (5 bp) and shared
  simulator (`aatc.portfolio.simulator.simulate/combine`, four assets SPY, IEF, GLD, SHY) as A1a.
  Decisions: Friday close (schedule from the frozen pipeline), execution at next open.
- Metrics from frozen `aatc.evaluation.metrics.path_metrics` (Sharpe, CEQ lambda 0.5, volatility,
  max drawdown, mean turnover, total costs, CAGR). Paired differences and CIs from frozen
  `bootstrap_pair` (block 8 registered; 4/13 sensitivity, 5000 draws, seed 12345). Centred
  p-values are reported UNADJUSTED and descriptive; there is no multiplicity family and no claim
  of confirmed significance for any post-hoc contrast.

## 2A: volatility-managed SPY (no other target, cap or rule variant)
- Inputs: the saved daily real-data forecasts of the next-five-session variance of SPY from
  `results/study2/runs/forecaster-evaluation/units/<year>/arrays.npz` (keys `SPY::dates`,
  `SPY::EWMA`, `SPY::HAR-RV`, `SPY::LSTM`), one set per method. Only the forecast dated on the
  decision date is used (made with information through that close, annual cold fit through the
  previous year end). If a decision date has no stored forecast, stop and report; never fill or
  interpolate. The saved `realized` arrays are never read for weights.
- Rule (exactly one): annualized forecast volatility
  `sigma_hat = sqrt(F * 252 / 5)` where `F` is the stored five-session variance forecast;
  equity weight `w = min(1, 0.10 / sigma_hat)`, remainder in SHY; no leverage, no shorts. Target
  10% annual volatility (course slide example), cap 100% equity. Three portfolios: EWMA, HAR-RV,
  LSTM forecasts. HAR-RV is the policy-fallback forecaster but all three are shown; no
  selection among them.
- Report per portfolio and for SPY, 60/40 (SPY:IEF), and the 1/N sleeve anchor (reference):
  Sharpe, CEQ, volatility, max drawdown, mean turnover, total costs, CAGR; **mean equity (SPY)
  weight and the share of weeks at the 100% cap** (human addition); paired differences vs SPY
  and vs 60/40 with CIs (descriptive).
- Moreira-Muir style regression: weekly managed excess return (`net - rf`) on SPY weekly excess
  return (`SPY net - rf`), Newey-West/Bartlett lag 8 via frozen
  `aatc.evaluation.posthoc.hac_attribution` (annualization 52): annualized alpha with HAC SE,
  beta with HAC SE. Descriptive only.

## 2B: robust static anchors over sleeves A/B/C
- Inputs: the frozen sleeve targets `Q[t,3,4]`, asset returns `R[t,4]`, dates, and annual
  expanding folds (2013-2026) built by the same frozen pipeline as A1a (`aatc.study2.inputs.prepare`
  / `walk.fold_masks`; training rows = decisions whose exit precedes the test year). Training rows
  only for every estimate; test-year data never enters estimation. Sleeve weekly gross return
  `s[t,k] = Q[t,k,:] . R[t,:]`.
- Anchors (long-only, fully invested across the three sleeves, constant within a fold):
  1. **Min-variance, Ledoit-Wolf**: covariance of `s` shrunk to scaled identity with the
     Ledoit-Wolf (2004) closed-form intensity (hand-implemented, hand-tested); minimize `w' S w`
     over the simplex (exact support enumeration over the three-asset simplex).
  2. **Michaud resampled** (registered loss, lambda 0.5): 500 stationary-bootstrap resamples
     (mean block 8, seed 12345 per fold) of the fold's training decision rows (same row index
     applied to `Q` and `R`); on each, the frozen `fit_static` (registered net mean-variance
     loss at lambda 0.5); the anchor is the mean of the 500 softmax allocations. The count 500
     is fixed here and is never reduced. Before the full run, one `fit_static` is timed and the
     total projected with the available workers; if the projection exceeds about 1 hour, the
     sub-task stops and reports the estimate.
  3. **Inverse-volatility**: weights proportional to 1 / sample std of `s` on training rows.
  4. **1/N**: equal sleeve weights (identical to Study 1's equal-weight benchmark; used as a
     reproduction check).
- Reference: the fitted static mix of Study 1 (`static_optimal`), reproduced by the frozen
  `fit_static` on the same training rows; its stitched net path is cross-checked against
  `results/final/weekly_returns.csv` and the A1a `diagnostic_static-0` path.
- Report the same metrics for each anchor, per-fold weights, and paired bootstrap CIs and
  unadjusted centred p for each anchor minus the fitted static mix (descriptive).

## Not done here
No new learned model, no new tuning, no change of lambda/costs, no other volatility target or
cap, no other shrinkage target or estimator, no extra resample counts.
