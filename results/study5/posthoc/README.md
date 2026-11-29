# Study 5 post-hoc analyses

post-hoc, exploratory, unadjusted

`posthoc_manifest.json` records output provenance and hashes.

- **precision.csv**. Registered contrasts, precision, intervals and detectable effects. H2's registered interval estimates log-variance R2. The QLIKE estimate has its own normal HAC interval. H4 uses m=1 for the standalone calculation and is descriptive. Family M intervals use the percentile rule on the registered draws.
- **risk_aversion.csv**. CEQ at gamma 1, 3 and 5, exposures and arithmetic B0 volatility scaling.
- **yearly_vs_equal.csv**. Annual CEQ differences against B0, sliced from continuous paths.
- **yearly_vs_equal_summary.csv**. Year summaries and paired bootstrap intervals by subperiod.
- **pretest_vs_test.csv**. Paired CEQ and Sharpe differences by phase and their point contrasts. Raw one-sided p-values describe positive differences.
- **gross_vs_net.csv**. Same-cost comparisons against B0 and trading cost drag.
- **seed_dispersion.csv**. Individual seed and ensemble path metrics. B2 and L1 use one seed. B0 and B1 are deterministic. SD is the sample SD across seeds.
- **train_val_pretest_test.csv**. Development CEQs from the tuning subset or deterministic benchmarks, and phase CEQs from the ensemble paths. Family L train and B2 development values are unavailable.
- **f1_logvar.csv**. Pooled log-variance R2, weekly QLIKE, HAC DM and HAR reproduction.
- **f1_crash_weeks.csv**. Worst stored HAR and F1 QLIKE weeks, and signed shares of total losses and total F1-minus-HAR loss. Signed shares can be outside [0, 1].
- **h4_sensitivity.json**. Year-level t and sign sensitivities for H3 and H4.
- **family_l_mapping.csv**. Tie-free allocations at the requested and observed active counts.
- **family_l_ridge_cancellation.json**. Within-week rank invariance and active-cell-weighted prediction variance decomposition. Common and asset variance can covary across weeks.
- **b2_convergence.json**. One training fold's frozen and continued static-logit objectives. Weight summaries use training masks.

## Additional audit diagnostics

Regenerate with `python scripts/study5_posthoc.py --audit-diagnostics`. HAR input sensitivities refit OLS on fold-2000 training rows only; F1 ensemble diagnostics score saved individual forecasts without fitting and are skipped when the individual F1 units are absent. Selection/regularisation metadata uses frozen settings and saved development scores. Files: `har_input_diagnostics.json`, `f1_ensemble_diagnostics.json`, and `selection_regularisation.json`. See docs/study5/POSTHOC.md for scope and limitations.

## Development tuning curves

`tuning_curves.csv` contains saved development validation scores and available training values. Regenerate from local runs with `python scripts/study5_posthoc.py --tuning-curves`. Family L units have no epoch history. See docs/study5/POSTHOC.md for provenance.
