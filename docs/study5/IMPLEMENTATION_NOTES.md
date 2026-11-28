# Second-review implementation notes

These disclosures sit outside the locked design. They change no recipe, control rule,
exclusion criterion or research parameter. Pre-test and test results were not opened.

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
1/N, while F1 and M4 lose almost nothing. This is the measured cost of overfitting
on pure noise, under the registered accounting. F1's registered noise comparison is
forecast QLIKE against HAR, so its near-zero result should not be presented as an
allocator CEQ estimate without a separately defined portfolio. This negative-control
cost is informative even though the one-sided noise rules pass; it changes no verdict.
