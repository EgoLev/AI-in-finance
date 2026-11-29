# Post-hoc diagnostics: exploratory and unadjusted

All tables in `results/study5/posthoc/` were requested after the test was opened.
They explain precision, model behavior and economic limitations. They are not new
confirmatory findings and were not used to select recipes. The directory manifest
hashes every published diagnostic and declares whether it required a refit.

Three original diagnostics refit existing estimators on training data only:
`f1_logvar.csv` reconstructs each fold's HAR OLS; `family_l_ridge_cancellation.json`
reconstructs Ridge on the embargoed training rows of folds 2000 and 2013;
`b2_convergence.json` reconstructs and continues the static B2 fit on fold-2000
training rows. HAR forecasts and Ridge weights reproduce their stored counterparts
exactly; B2's frozen-budget fit also reproduces its saved weights. No test outcomes
were used for fitting. Continuing B2 is exploratory convergence evidence, not a
replacement benchmark in the registered tables.

The additional owner-requested `har_input_diagnostics.json` performs HAR input
sensitivity refits on fold-2000 training rows only. It counts exact zero daily
returns at decision times and active cells with missing holding returns. It changes
all HAR input floors to `1e-8`, retaining the original targets; a separate refit
excludes only affected industry-week cells. `f1_ensemble_diagnostics.json` scores
saved individual F1 forecasts and their arithmetic mean; it fits nothing. The
individual F1 forecasts are absent from the ensemble-only bundle, so regenerating
this diagnostic also requires the original validated forecaster units. Their hashes
are recorded in the JSON. External Gemini audit values motivated these checks;
they are not cited as repository measurements.

`selection_regularisation.json` calculates direct AdamW shrinkage and the turnover
penalty's cost scale from frozen settings and republishes saved development rho
differences in SE units, with a source hash. It performs no fit or recipe selection.

Reproduction from the repository root, in the Family L environment:

```text
python scripts/study5_posthoc.py
python scripts/study5_posthoc.py --audit-diagnostics
```

The first command regenerates the original diagnostics and includes the declared
training-only refits. The second appends the additional diagnostics and updates the
inventory. `--refresh-precision` only migrates the existing precision CSV's labels;
it neither refits nor recomputes. H2's generic `estimate`, `se`, `ci_low`, `ci_high`
and `ci_estimand` describe HAR-minus-F1 QLIKE; its descriptive log-variance R-squared
has explicit `registered_r2_estimate` and `registered_r2_ci_*` fields. These are
different estimands, not interchangeable intervals.

Precision/MDE normal approximations condition on observed fitted paths. Bootstrap
intervals exclude seed-to-seed variance and uncertainty from selecting and fitting
recipes. `seed_dispersion.csv` supplies that separate dispersion and the effect of
ensembling. Family M contrast CIs are in `precision.csv`; the registered
`family_m_tests.csv` remains unchanged.

The 2000–2007 versus 2008–2025 split was chosen post-hoc: A1's CEQ difference against
1/N is +16.5 pp versus -3.6 pp. Pre-test raw p-values (A1-S 0.0002; Family L about
0.002–0.003) are unadjusted, and pre-test was report-only. These are descriptions of
regime dependence and decay, not significant findings. H4's sensitivity to the
resampling unit is reported in `h4_sensitivity.json`; H4 stays descriptive.

The reproduced missing-return exclusion changes the smearing factor by -0.000388
and the largest OLS coefficient by 0.00298, smaller than the external audit's rough
bounds. This is a small measured training-input sensitivity; no downstream test
performance effect was estimated. The zero-return floor roughly doubles the small
one-day HAR coefficient (0.00419 to 0.00857); its predictive impact is not established
by this diagnostic. Arithmetic F1 ensembling changes QLIKE by -0.000075 and gives
raw H2 p = 0.488, so the registered non-rejection is unchanged.
