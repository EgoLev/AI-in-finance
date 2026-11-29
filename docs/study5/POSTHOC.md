# Post-hoc diagnostics: exploratory and unadjusted

All tables in `results/study5/posthoc/` were requested after the test was opened.
They explain precision, model behavior and economic limitations. They are not new
confirmatory findings and were not used to select recipes. The directory manifest
hashes every published diagnostic and declares whether it required a refit.

`tuning_curves.csv` exports saved tuning-unit validation scores and, where available,
training values and epoch checkpoints from the local uncommitted `tuning`, `tuning_ext`,
and `tuning_l` runs. These runs are not in the repository; the committed CSV is the
reproducible artifact. The source folds cover 1980–1989 development data only. The
export performs no fitting. Family L units contain one validation score per recipe,
without epoch or training values. Values are stored to six significant digits.
Run `python scripts/study5_posthoc.py --tuning-curves --out <directory>` to regenerate
when all three local runs are available; otherwise the export is skipped and an existing
table is retained. The manifest records available source git IDs.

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
returns at decision times and active training cells with missing holding returns or
RV at the floor. It changes all HAR input floors to `1e-8`, retaining the original
targets; two separate refits exclude only affected industry-week cells (missing days
> 0, 17 cells; missing days > 0 or RV at the floor, 18 cells). `f1_ensemble_diagnostics.json` scores
saved individual F1 forecasts and their arithmetic mean; it fits nothing. The
individual F1 forecasts are absent from the ensemble-only bundle, so regenerating
this diagnostic also requires the original validated forecaster units. Their hashes
are recorded in the JSON. External Gemini audit values motivated these checks;
they are not cited as repository measurements.

`selection_regularisation.json` calculates direct AdamW shrinkage and the turnover
penalty's cost scale from frozen settings and republishes saved development rho
differences in SE units, with a source hash. It performs no fit or recipe selection.

## Reproduction

Required inputs, all committed (a clean clone suffices) except where noted:

| Output | Inputs |
|---|---|
| Base tables (`precision.csv` ... `b2_convergence.json`) | `results/study5/bundle/` (verified), `configs/`, locks, `data/study2/french`, `data/study4/macro`, `data/snapshot` |
| `har_input_diagnostics.json` | the same committed data and bundle; training-only HAR refits |
| `selection_regularisation.json` | frozen configs and `results/study5/diagnostics/rho_table/rho_table.json` (hashed with LF line endings, so Windows CRLF checkouts match the git blob) |
| `tuning_curves.csv` | original local `tuning`, `tuning_ext` and `tuning_l` units (absent in a clean clone) |
| `f1_ensemble_diagnostics.json` | additionally the original validated seed units in `results/study5/runs/forecaster/` (not in the ensemble-only bundle; absent in a clean clone) |

In a clean clone `--audit-diagnostics` writes the first two audit files and prints
`skipped f1_ensemble_diagnostics.json: requires individual F1 seed units ...`. It does not
fail. An existing committed `f1_ensemble_diagnostics.json` entry is then left untouched.

`--out DIR` writes into any new or empty directory that is not inside, and does not contain,
an input directory (bundle, `configs`, `docs`, `data`, `results/study5/runs`,
`results/study5/final*`) or the repository root. It may be outside the repository. Without
`--out` the committed `results/study5/posthoc/` is rewritten. Regenerating the base tables
in a directory that already holds audit diagnostics keeps their verified manifest entries.
Base tables take about four minutes, the audit diagnostics about half a minute.

Non-destructive verification (from the repository root; Python 3.12.14 environment as in
the [README](../../README.md#setup-python-31214--uv)). Windows (PowerShell):

```powershell
$env:PYTHONPATH = "src"
$py = ".\environments\study5-family-l\.venv\Scripts\python.exe"
& $py scripts/study5_posthoc.py --out .pytest_tmp/posthoc-check
& $py scripts/study5_posthoc.py --audit-diagnostics --out .pytest_tmp/posthoc-check
& $py scripts/study5_posthoc.py --tuning-curves --out .pytest_tmp/posthoc-check
git diff --no-index --stat results/study5/posthoc .pytest_tmp/posthoc-check
```

macOS / Linux (bash):

```bash
export PYTHONPATH=src
PY=./environments/study5-family-l/.venv/bin/python
"$PY" scripts/study5_posthoc.py --out .pytest_tmp/posthoc-check
"$PY" scripts/study5_posthoc.py --audit-diagnostics --out .pytest_tmp/posthoc-check
"$PY" scripts/study5_posthoc.py --tuning-curves --out .pytest_tmp/posthoc-check
git diff --no-index --stat results/study5/posthoc .pytest_tmp/posthoc-check
```

The scratch directory must be new or empty; delete it before repeating. The final
`git diff` prints nothing when every file is byte-identical. In a clean clone it lists only
`f1_ensemble_diagnostics.json` and `tuning_curves.csv` (both skipped), plus the manifest
and README entries that depend on them. `--refresh-precision` only migrates the existing precision CSV's labels; it neither
refits nor recomputes. H2's generic `estimate`, `se`, `ci_low`, `ci_high` and `ci_estimand`
describe HAR-minus-F1 QLIKE; its descriptive log-variance R-squared has explicit
`registered_r2_estimate` and `registered_r2_ci_*` fields. These are different estimands,
not interchangeable intervals.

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

The scan covers fold-2000 training rows only and reports two exclusion variants.
Excluding the 17 active cells with missing holding days changes the smearing factor
by -0.000388 and the largest OLS coefficient by 0.00298. Excluding the 18 cells with
missing days or RV at the floor (adding 1929-03-28 PerSv) changes them by -0.000607
and 0.00730. The 18-cell variant reproduces the external audit's values; they were
not rough approximations. These are small measured training-input sensitivities; no downstream test
performance effect was estimated. The zero-return floor roughly doubles the small
one-day HAR coefficient (0.00419 to 0.00857); its predictive impact is not established
by this diagnostic. Arithmetic F1 ensembling changes QLIKE by -0.000075 and gives
raw H2 p = 0.488, so the registered non-rejection is unchanged.
