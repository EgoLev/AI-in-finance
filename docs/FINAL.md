# Current research summary

No registered improvement was detected for the final Study 5 pipelines. Allocation
estimates are too imprecise to exclude economically meaningful gains or losses.
The earlier report is preserved byte-for-byte in [FINAL_v2.0](FINAL_v2.0.md).
Its draft-status descriptions are historical. [ITERATION](ITERATION.md) separates
development before each test from work informed by already observed results.

Study 1 tested residual controllers over ETF strategy sleeves; Study 2 changed
prediction targets and allocation anchors. Their controls, hard stops, provenance
limitations and supplementary results remain in the archive and linked reports.
Matthieu's course work explored teaching, timing, losses and regularisation on known
ETF history. Its presentation notebook retains a validation trade crossing the first
test decision and is exploratory evidence. Study 3 synthetic pretraining, the earlier
Study 4 and deep-hedging designs remain unexecuted drafts. The completed industry
Study 5 replaced the hedging draft and was informed by overlapping ETF results.

## Study 5 results and precision

H1's annual CEQ difference is +2.60 pp, with a registered interval of -5.57 to +11.03 pp.
Its adjusted p-value is 0.8008. H2 detects no QLIKE improvement over HAR; its
adjusted p-value is 0.8008. The allocation learning-curve hypothesis is also not
rejected. The tally covers four separate Holm families, without a project-wide
familywise-error claim. These are not equivalence findings.

Post-hoc H1 precision gives a first-step Holm MDE of 12.54 CEQ pp, versus 3.28 pp
for Ridge against equal weights. H2 and Family L against equal weights have finer
task-specific precision than flexible allocation contrasts. Cross-task power
comparisons require a meaningful effect size. Learning curves condition on observed
years and one fixed recipe; they do not identify scarcity versus non-stationarity.
H4 stays descriptive.

## Economics (post-hoc, exploratory, unadjusted)

A1's point CEQ is 12.38%, versus 12.95% for equal weights levered to its volatility,
without extra financing friction. Unlevered equal weights rank above A1 at higher
risk aversion. Costs consume 59.3% of A1's gross CEQ edge; at the higher registered
cost sensitivity it falls below equal weights. Individual-seed test CEQ spans
3.90%–16.09%. Conditional bootstrap intervals exclude seed and selection uncertainty.
Yearly results show regime dependence; post-hoc splits and report-only pre-test
p-values are not significant findings.

The pipelines do not isolate model class: classical estimators use a fixed
diversified rank tilt; A1 learns flexible weights. B2 is a fitted static benchmark
that did not converge within its inherited budget. Boundary checkpoints, nearly
inert selected weight decay and a small turnover penalty qualify what was tested.
A1-S and width/dropout variants change multiple settings. These registered
configurations did not demonstrate an adjusted improvement; this does not establish
a general failure of regularisation.

French research portfolios and revised macro series are ex-post vintages, with an
optimistic early-month release lag and interpolated dividend inputs. Code-level
causality does not establish point-in-time implementability. Concentration, turnover
and investability limit economic interpretation.

## Controls and provenance

Before pre-test/test, D-118 changed the failed weak-signal controls by raising the
planted signal and replacing proxy recipes with frozen recipes. Amended controls
passed; A1-dependent findings rely on this amendment. D-120 retracted the supposed
oracle power bound used to justify it. The original run was deleted and cannot be
replayed; conflicting historical M4 pass rates cannot be reconciled. Locked
protocols are freeze-time snapshots read with subsequent decisions. Passing amended
controls does not repair the original rationale.

[RESULTS](study5/RESULTS.md) contains registered tables, annual active counts/results,
economic and overfitting evidence and model qualifications. [POSTHOC](study5/POSTHOC.md)
declares the training-only HAR, Ridge and static benchmark refits; no test outcomes
were used for fitting. [LLM disclosure](LLM_USE_PROJECT.md) covers tools, models,
review and outstanding human-verification placeholders. Audits found no code-level
leakage or test-driven recipe changes; the stated limitations remain.

## Reproduction and future work

Inspecting committed tables requires no software. Re-evaluate the committed bundle
to verify provenance and rebuild tables without training: see its
[README](../results/study5/bundle/README.md) and [START_HERE](../START_HERE.md).
Use the pinned Family L environment. The Python CLI is cross-platform; PowerShell
launchers are Windows wrappers. Full retraining requires original inputs, frozen
environments and the recorded launch sequence, and takes many hours. Individual F1
seed diagnostics additionally require original forecaster units absent from the
ensemble bundle. Earlier studies have separate archive/cache requirements.

Future work, not run: stronger weight decay, logit caps/temperature, a cost-scaled
turnover penalty, a one-SE selection rule, minimum-variance/Ledoit-Wolf/momentum
comparators and sequence models. Any new analysis on the opened test is
post-hoc/exploratory; confirmation needs separately registered unseen data.
