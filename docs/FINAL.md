# Do learned rules improve weekly portfolio allocation out of sample, net of costs?

No registered improvement was detected for the final Study 5 pipelines. The earlier
ETF studies also gave no clear support for the tested controllers over their anchors.
The allocation estimates are too imprecise to exclude economically meaningful gains
or losses, so the findings do not establish equivalence.

## Headline allocation results

The table reports changes in annualized certainty-equivalent return (CEQ), net of
costs. The point estimates and intervals use the units shown in each row. The studies
differ in their universes, anchors and execution rules.

| Study | Registered contrast | ΔCEQ | 95% CI | Unit |
|---|---|---:|---|---|
| Study 1 | Transformer ensemble minus train-only static-optimal sleeve mix | +0.340 | -1.237 to +1.803 | Percentage points (pp) |
| Study 2 | A1a Transformer ensemble minus equal-weight sleeve anchor | +0.019 | -0.018 to +0.052 | Decimal return |
| Study 5 | H1, A1 allocator ensemble minus equal-weight industries | +2.60 | -5.57 to +11.03 | Percentage points (pp) |

Study 1 tested residual controllers over ETF strategy sleeves. Study 2 changed
prediction targets and allocation anchors after seeing Study 1 results. A1a triggered
a hard stop, passed the pre-registered leak checks and was released under D-067. The
K confirmation swapped in EWC under D-072 within the same historical period. The
[v2.0 summary as of `68acec8` (v2.0 plus the D-096 archive link)](FINAL_v2.0.md) records
the earlier controls, hard stops, provenance limitations and supplementary results.
Its draft-status descriptions are historical. [ITERATION](ITERATION.md) separates
development before each test from work informed by already observed results.

Matthieu's course work explored teaching, timing, losses and regularisation on known
ETF history. Its presentation notebook retains a validation trade crossing the first
test decision and is exploratory evidence. Study 3 synthetic pretraining, the earlier
Study 4 and deep-hedging designs remain unexecuted drafts. The completed industry
Study 5 replaced the hedging draft and was informed by overlapping ETF results.

## Study 5 and the course recipe

| Step | Study 5 (Gonon, n.d.) |
|---|---|
| 1 Problem | Test weekly, net-of-cost allocation gains over equal weights (DeMiguel et al., 2009) and separately test realized-variance forecast accuracy. |
| 2 Model | Pooled neural allocator, Ridge, histogram gradient boosting (Friedman, 2001) and random forest (Breiman, 2001). The separate volatility model adds a neural residual to HAR (Corsi, 2009). |
| 3 Data | Weekly decisions on French industry portfolios (French, n.d.), with lagged predictors from the Welch & Goyal macro predictor series (Welch & Goyal, 2008). |
| 4 Challenges | Noisy, changing regimes, revised inputs, transaction costs and concentrated allocations. |
| 5 Pipeline | Development-only tuning, frozen recipes, embargoed expanding-window refits and a report-only pre-test. |
| 6 Robustness | Synthetic controls, paired stationary bootstrap (Politis & Romano, 1994), Holm-adjusted tests (Holm, 1979), and cost, regime and seed diagnostics. |

The Study 5 ladder is a reduced ladder inspired by GKX (Gu, Kelly & Xiu, 2020).
Their monthly panel covered about thirty thousand US stocks and ninety-four
characteristics, with OLS, ENet, PCR, PLS, GLM, RF, GBRT and NN. Study 5 uses
weekly returns across forty-nine US industry portfolios. Its registered comparisons against 1/N use
learned rules, with market and fitted static mixes reported descriptively. A
minimum-variance optimizer with Ledoit–Wolf shrinkage remains future work (Ledoit & Wolf, 2004).
Family L projects its rank-tilted weights onto the simplex (Duchi et al., 2008), and
the neural models use AdamW (Loshchilov & Hutter, 2019).

## Study 5 results and precision

H1's adjusted p-value is 0.8008. H2 detects no QLIKE improvement over HAR. Its
adjusted p-value is 0.8008. The allocation learning-curve hypothesis is also not
rejected. The tally covers four separate Holm families, without a project-wide
familywise-error claim.

Study 5 evaluated F1 solely as a volatility forecast. The HAR benchmark uses
Duan smearing to return log-variance forecasts to variance units (Duan, 1983).
QLIKE accommodates a noisy realized-variance proxy (Patton, 2011). The registered
Diebold–Mariano comparison (Diebold & Mariano, 1995) uses Newey–West HAC standard
errors (Newey & West, 1987). F1 nests HAR, which complicates forecast inference
(Clark & McCracken, 2001). The registered normal approximation can be conservative
in that setting (Clark & West, 2007). For volatility timing, see Study 2's
[post-hoc volatility-managed SPY portfolios](study2/POSTHOC.md#2a-volatility-managed-spy)
(Moreira & Muir, 2017).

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

## Backtest overfitting

Evaluating many configurations can make a backtest look better by chance, and choices
made on development data can still overfit (Bailey et al., 2014, 2017).
The total across the committed indexes is four hundred and sixty-four tuning units.
Core `tuning` accounts for 216 fits across A1, F1 and the Family M variants, one fit per
learning-rate, weight-decay and seed combination, with several epoch checkpoints per fit.
The `tuning_ext` run's 189 fits comprise 54 longer M1 and M2 trajectories and 135 A1
fits at positive shrinkage penalties. Family L's `tuning_l` accounts for 59 fits, 5 for L1 Ridge,
36 for L2 histogram gradient boosting and 18 for L3 random forest. These are development
fits. Pre-registration fixes the test contrasts and analysis rules before test access,
Holm adjusts for multiplicity within each registered family, and synthetic noise and
planted-signal controls check for spurious gains and the ability to recover a known signal.
Forking-path risk remains, including choices made during development and changes made
between studies after seeing earlier outcomes.

## Controls and provenance

Before pre-test/test, D-118 changed the failed weak-signal controls by raising the
planted signal and replacing proxy recipes with frozen recipes. Amended controls
passed; A1-dependent findings rely on this amendment. D-120 retracted the supposed
oracle power bound used to justify it. The original run was deleted and cannot be
replayed; conflicting historical M4 pass rates cannot be reconciled. Locked
protocols are freeze-time snapshots read with subsequent decisions. Passing amended
controls does not repair the original rationale.

| Study | Training record | Evaluation and replay record |
|---|---|---|
| Study 1 | The [T10 run manifest summary](../results/t10_manifest_summary.json) marks training clean. | [Primary evaluation](../results/final/primary.json) records `evaluation_source_dirty: true`. |
| Study 2 | The [A1a training manifest](../results/study2/releases/A1a-D067/archive/raw-metadata/manifest.json) records a clean tree. | The [primary evaluation](../results/study2/evaluation/primary.json) records `git.dirty: true` and lists the changed paths. [D-075](study2/DECISIONS.md) records a numerical recomputation of selected registered results. The separate original forecaster run also reported a dirty tree and did not record its uncommitted paths. |
| Study 5 | The [walk-forward manifest](../results/study5/bundle/runs/walkforward/manifest.json) records a clean tree. | [D-121](course/DECISIONS.md) documents the bundle evaluation replay. The [handover log](history/HANDOVER_LOG.md#earlier-audit-fix-branch-summary-superseded) records byte-exact reproduction of test and pre-test evaluation files, including table manifests, from saved outputs without training. |

[RESULTS](study5/RESULTS.md) contains registered tables, annual active counts/results,
economic and overfitting evidence and model qualifications. [POSTHOC](study5/POSTHOC.md)
declares the training-only HAR, Ridge and static benchmark refits; no test outcomes
were used for fitting. [LLM disclosure](LLM_USE_PROJECT.md) covers tools, models,
and review. Team details and human sign-off are handled separately. Audits found no
code-level leakage or test-driven recipe changes; the stated limitations remain.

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

## References

- Bailey, D. H., Borwein, J. M., López de Prado, M., & Zhu, Q. J. (2014). Pseudo-mathematics and financial charlatanism: The effects of backtest overfitting on out-of-sample performance. Notices of the AMS, 61(5), 458–471.
  Explains why searching many backtests can inflate apparent performance.
- Bailey, D. H., Borwein, J. M., López de Prado, M., & Zhu, Q. J. (2017). The probability of backtest overfitting. Journal of Computational Finance, 20(4), 39–69.
  Frames the risk that a configuration selected in sample underperforms out of sample.
- Breiman, L. (2001). Random forests. Machine Learning, 45(1), 5–32.
  Provides the model class for Family L's random-forest predictor.
- Clark, T. E., & McCracken, M. W. (2001). Tests of equal forecast accuracy and encompassing for nested models. Journal of Econometrics, 105(1), 85–110.
  Motivates caution about the null distribution in the nested F1–HAR comparison.
- Clark, T. E., & West, K. D. (2007). Approximately normal tests for equal predictive accuracy in nested models. Journal of Econometrics, 138(1), 291–311.
  Gives context for the potential conservatism of the registered, unadjusted-for-nesting forecast test.
- Corsi, F. (2009). A simple approximate long-memory model of realized volatility. Journal of Financial Econometrics, 7(2), 174–196.
  Provides the multi-horizon HAR structure for the volatility benchmark.
- DeMiguel, V., Garlappi, L., & Uppal, R. (2009). Optimal versus naive diversification: How inefficient is the 1/N portfolio strategy? Review of Financial Studies, 22(5), 1915–1953.
  Motivates the equal-weight allocation anchor.
- Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. Journal of Business & Economic Statistics, 13(3), 253–263.
  Provides the forecast comparison test used for QLIKE loss differences.
- Duan, N. (1983). Smearing estimate: A nonparametric retransformation method. Journal of the American Statistical Association, 78(383), 605–610.
  Provides the training-residual smearing correction for retransformation from log variance.
- Duchi, J., Shalev-Shwartz, S., Singer, Y., & Chandra, T. (2008). Efficient projections onto the ℓ1-ball for learning in high dimensions. Proceedings of the 25th ICML, 272–279.
  Provides the simplex projection used in Study 1 residual controllers and the Study 5 Family L rank tilt.
- French, K. R. Data Library (US research returns incl. 49 industry portfolios). Tuck School of Business, Dartmouth. https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html
  Supplies the industry portfolio, market and risk-free return series.
- Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. Annals of Statistics, 29(5), 1189–1232.
  Provides the gradient boosting method underlying Family L's histogram-based implementation.
- Gonon, L. Course lecture framework for machine learning in finance (six-step recipe: Problem, Model, Data, Challenges, Pipeline, Robustness). Lecture material, university course.
  Provides the structure of the Study 5 course recipe table.
- Gu, S., Kelly, B., & Xiu, D. (2020). Empirical asset pricing via machine learning. Review of Financial Studies, 33(5), 2223–2273.
  Inspires Study 5's reduced model ladder.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. Scandinavian Journal of Statistics, 6(2), 65–70.
  Provides the multiplicity adjustment within registered test families.
- Ledoit, O., & Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices. Journal of Multivariate Analysis, 88(2), 365–411.
  Provides the covariance shrinkage estimator for the proposed Study 5 minimum-variance comparator.
- Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. ICLR 2019.
  Provides AdamW for neural training.
- Moreira, A., & Muir, T. (2017). Volatility-managed portfolios. Journal of Finance, 72(4), 1611–1644.
  Motivates the exploratory Study 2 volatility-managed SPY analysis.
- Newey, W. K., & West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. Econometrica, 55(3), 703–708.
  Provides HAC standard errors for the forecast-loss comparison.
- Patton, A. J. (2011). Volatility forecast comparison using imperfect volatility proxies. Journal of Econometrics, 160(1), 246–256.
  Motivates QLIKE when realized variance is a noisy volatility proxy.
- Politis, D. N., & Romano, J. P. (1994). The stationary bootstrap. Journal of the American Statistical Association, 89(428), 1303–1313.
  Provides the stationary bootstrap for paired weekly allocation returns.
- Welch, I., & Goyal, A. (2008). A comprehensive look at the empirical performance of equity premium prediction. Review of Financial Studies, 21(4), 1455–1508.
  Provides context for the macro predictor set and its revised vintage.
