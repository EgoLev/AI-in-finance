# Implementation qualifications and historical review notes

These disclosures sit outside the locked design. They change no recipe, control rule,
exclusion criterion or research parameter. The original notes preceded opening
pre-test/test; the current additions follow evaluation and are labelled post-hoc.
See [RESULTS](RESULTS.md), [POSTHOC](POSTHOC.md) and [freeze-time status](STATUS.md).

## Finding 8: memory telemetry

The runner's `rss_mib` observations measure the parent process at session boundaries.
`completion.json:max_rss_mib` is the maximum of the session-end observations, not a
sampled peak across workers or the whole process tree. The locked 600 MiB per worker
is a planning assumption, not a measured peak. Existing measurements cannot establish
that every worker remained below that assumption; a future operational monitor could
record process-tree peaks without changing numerical recipes.

## Finding 10: F1 noise interpretation

Constant population volatility does not make the fitted finite-sample HAR baseline
an oracle. A forecaster can legitimately improve on it by shrinking noisy nuisance
estimates. Consequently a positive F1-vs-HAR noise contrast alone does not establish
leakage or an invalid improvement. The registered control criterion remains unchanged;
this limitation must accompany its interpretation.

## Finding 11: D-114 grid rounding

The training-data scale `rho0 = 0.0118` puts a strict one-tenth lower endpoint at
`0.00118`. The frozen grid includes `0.001`, slightly below that endpoint, through
rounding discretion. It should be described as an approximately decade-spanning
grid, rather than a literal application of a strict endpoint. Preserve the frozen
grid and report the discretion; do not retrofit a new grid after seeing results.

## Finding 12: qualifications to literal protocol claims

- The synthetic allocator controls use the frozen A1-S shrinkage penalty. Blanket
  descriptions of controls as having no penalty need this explicit A1-S exception.
- Family L passes float64 arrays to scikit-learn and uses float64 predictions and
  accounting. RandomForest internally converts feature arrays to float32; float64
  everywhere is therefore not a literal description of that estimator's internals.
- The parquet loader decodes the full input frames before phase truncation. The
  causal pipeline truncates before feature construction, fitting and scoring, but
  this does not provide physical isolation from later rows during decoding. This
  is the already disclosed D-108 limitation; future storage isolation would require
  a separately authorized data-layer change.

## Owner-reported core controls outcome

The owner reports all nine core models passed (positive pass rates 95–100%, noise
controls passed); nothing is excluded. The implementation session did not read or
modify the controls artifacts or independently recompute this outcome.

On pure noise, the owner reports neural allocators lose 0.02–0.05 CEQ relative to
1/N, while F1 and M4 lose almost nothing. Such losses combine trading costs, lost
diversification and fitting to noise; they do not isolate overfitting's cost.
F1's registered noise comparison is
forecast QLIKE against HAR, so its near-zero result should not be presented as an
allocator CEQ estimate without a separately defined portfolio. This negative-control
cost is informative even though the one-sided noise rules pass; it changes no verdict.

## Family L tuning boundaries and controls outcome (Freeze L-B)

- **Grid boundaries (known limitation, no grid extension):** On data `<= 1989`,
  Freeze L-B selected `L1` `alpha_per_obs = 10.0` (the strongest regularisation on
  the 5-point Ridge grid), `L2` `max_iter = 200`, `learning_rate = 0.03`,
  `max_leaf_nodes = 15` (a boundary corner: largest `max_iter`, largest
  `max_leaf_nodes`, smallest `learning_rate`), and `L3` `max_depth = 5`,
  `max_features = 0.33` (lower grid edge; depth is interior). By design there is no grid extension beyond
  the frozen Freeze L-A grid; the `L1` and `L2` boundary selections are documented
  as a known limitation, matching the treatment of `M1` and `M2` at 1600 epochs.
- **Degenerate `1/N` trees in `L2` tuning:** Several `L2`
  (`HistGradientBoostingRegressor`) grid configurations produced validation returns
  identical to `1/N` because the trees made zero splits under `min_samples_leaf = 100`
  and `l2_regularization = 1.0`, yielding constant cross-sectional predictions and
  therefore zero rank-tilt.
- **Controls outcome (`controls_l`, 3/3 passed):** All three Family L models passed
  both positive controls (`100%` pass rate) and noise controls (`0` rejections);
  nothing is excluded. On pure noise, Family L loses `0.017` to `0.024` CEQ vs `1/N`
  (`L1` `-0.0168`, `L2` `-0.0242`, `L3` `-0.0173` in `controls_l/verdict.json`)
  because the fixed rank-tilt rule trades on noise-fitted return rankings. This
  combined noise/trading/diversification loss is descriptive and changes no verdict.

## Current model and selection qualifications

A1 is initialized at 1/N but can concentrate near a simplex vertex. F1 starts at
HAR and uses multiplicative exponential corrections. Validation checkpoint selection
is the implementation of “early stopping”; fixed test refits do not use test losses
to stop. Recipes average single-seed validation scores, while evaluation uses a
five-seed ensemble. Conditional bootstrap CIs exclude seed dispersion; consult
`posthoc/seed_dispersion.csv`. M4 and some L2 seeds coincide rather than providing
independent fitted replications.

Selected A1 AdamW decay implies about 0.24% direct cumulative shrinkage. M1's
penalty is approximately 1 bp extra turnover cost. F1 selects the minimum 50-epoch
checkpoint. Rho alternatives are weakly ranked within about one SE of rho=0.
A1-S and M5a change multiple settings; dropout occurs only between hidden layers.
M3 drops `dp`; M4 is a 13-parameter logistic classifier with a bounded map and exactly
24/49 positive test labels per week. Family L predicts raw returns and uses a fixed
rank tilt; Ridge's common terms cancel in ranks. B2 inherits A1's finite budget and
is a fitted static benchmark (not converged), rather than a static optimum.

## HAR floor and historical RV denominator (post-hoc, training-only refits)

`posthoc/har_input_diagnostics.json` reproduces these mechanisms from committed inputs.
There are 1,905 exact-zero decision-day training cells out of 169,724 (1.122%) and
271 out of 66,444 test cells (0.408%). Squared zero returns map to log(1e-12)=-27.63.
Raising all HAR input floors to 1e-8, retaining original targets, changes the one-day
coefficient from 0.00419 to 0.00857 in fold-2000 training. No predictive-impact
estimate follows from this coefficient sensitivity alone.

Before 1972, 17 active industry-weeks contain 26 missing holding days. RV uses a
nan-omitting sum with the full holding-window denominator, downward-biased relative
to observed-day scaling where observations remain. Two all-missing windows hit the
floor: Paper on 1935-10-26 and Rubbr on 1943-06-26. No affected active cells occur in
1990–2025. Excluding those 17 training cells changes HAR smearing by -0.000388 and
the largest coefficient by 0.00298; also excluding the floor-only cell 1929-03-28 PerSv
(18 cells) gives -0.000607 and 0.00730. This measured training-input sensitivity is
small; downstream test performance was not recomputed. The frozen pipeline remains
unchanged. In `panel.py`, the missing-count array returned by `realised_variance`
is immediately allocated again and recomputed in the holding-window loop. This is
redundant/dead intermediate work; it does not change the array ultimately used.

## F1 geometric ensemble (post-hoc, saved forecasts only)

Mean log forecasts produce a geometric ensemble, whereas arithmetic forecast
averaging minimizes the sum of QLIKE losses across seeds. Saved test forecasts give
QLIKE 0.428915 geometrically and 0.428840 arithmetically, difference -0.000075;
arithmetic H2 raw p=0.488 still does not reject. Three of five individual seeds are
worse than HAR (seed mean 0.429843, sample SD 0.002411; HAR 0.428940). This tiny
measured scoring difference does not change H2. Individual forecast hashes and the
no-refit declaration are in `posthoc/f1_ensemble_diagnostics.json`.
