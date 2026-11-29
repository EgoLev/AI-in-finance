# Regimes, volatility targeting and direct momentum prediction

All results use the same 151 decisions across the 2010, 2011 and 2012
validation folds. The three folds have 194, 246 and 298 training weeks
and 50, 50 and 51 validation weeks. The last validation holding exits on
31 December 2012. Metrics below average the three fold scores equally.
CAGR and drawdown are calculated within each fold. The validation blocks
are scored as separate paths. Portfolio targets use Friday information
available at the decision close, with orders filled at the next trading
open and outcomes measured through the following execution open.

The [design and decision rules](plans/course-economic-experiments.md)
were committed before running. The archive already contained a 10% SPY
overlay using saved EWMA, HAR-RV and LSTM forecasts and SHY as the
defensive allocation. That post-hoc analysis is preserved. This
experiment uses a cash leg and applies a common rule to several sleeve
portfolios, including the AI controller. The expanded study already
contained ridge and least-squares predictions of relative sleeve returns.
This experiment defines one explicit momentum-versus-other-sleeves
spread and adds logistic and neural binary predictors. The reviewed
course runner had no equivalent two-indicator regime rule. See
[archived volatility analysis](study2/POSTHOC.md) and
[earlier forecast allocation experiments](COURSE_EXPANDED_RESULTS.md).

## 1. Market states

A positive 126-day SPY trend defined the up state. The fold-specific
median annualized 63-day volatility (17.30–18.22%) divided high from low
volatility. Both classifications use values known at the decision.
The table records the chosen sleeve after applying the prespecified
minimum of 20 training weeks. Conditional return and risk statistics use
each sleeve's net results from its full chronological training path.

| Validation fold | Down, low volatility | Down, high volatility | Up, low volatility | Up, high volatility |
| --- | --- | --- | --- | --- |
| 2010 | Static fallback (12) | Momentum (71) | Passive (85) | Passive (26) |
| 2011 | Static fallback (13) | Momentum (88) | Inverse volatility (110) | Inverse volatility (35) |
| 2012 | Static fallback (12) | Momentum (109) | Inverse volatility (137) | Inverse volatility (40) |

Momentum ranked highest on net mean–variance in high-volatility down
states in all three training folds. The top sleeve in low-volatility up
states changed from passive to inverse volatility. Validation exposures
also varied, with only three high-volatility down weeks in 2012 and none
of the low-volatility down weeks in 2011 or 2012. The rule's average Sharpe
was 0.940 versus 1.205 for the unconditional fitted static mix. Its
annualized mean–variance was 6.49% versus 8.33%. The rule beat static
Sharpe in 2011 and 2012 and lost substantially in 2010 (0.384 versus
1.295). The average effect and thin regime cells failed the predefined
regime-network gate. Training observations overlap between expanding
folds. The sleeve rankings are descriptive conditional comparisons.

## 2. Volatility targeting

The 26-week estimator revalues the current decision's holdings on past
ETF returns whose exits are already complete. A holding still open on
Friday is excluded. Cash earns the same day-count-adjusted IRX rate used
for excess-return scoring. IRX is a cash proxy with no account-specific
spread or fees. The existing simulator supplies drifted weights for five
positions. Costs apply at 5 bp to ETF trades, including exposure changes,
and the cash transfer has no quoted spread. The study's first-period
initialization starts at target weights.

| Base policy | Base Sharpe | Trailing Sharpe | Forecast Sharpe | Base volatility | Trailing volatility | Forecast volatility | Mean trailing cash |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Equal sleeves | 1.162 | 1.165 | 1.162 | 7.76% | 7.73% | 7.76% | 0.71% |
| Fitted static | 1.205 | 1.226 | 1.206 | 6.76% | 6.53% | 6.75% | 1.89% |
| Momentum | 0.971 | 1.016 | 0.972 | 7.00% | 6.72% | 6.99% | 2.26% |
| Smaller Transformer | 1.451 | 1.464 | 1.451 | 7.05% | 6.84% | 7.04% | 1.96% |

The no-leverage cap means the rule can cut risk when trailing estimated
volatility exceeds 10%. It cannot raise realized volatility in an
otherwise low-volatility portfolio. The overlay held some cash on 16 of
151 Transformer decisions (1.96% mean cash), while the forecast overlay
did so on four (0.05% mean cash). The trailing Transformer improved
Sharpe by about 0.014, with lower annualized mean–variance (10.39% versus
10.58%). It also had lower average drawdown (3.37% versus 3.55%) and
ETF turnover (11.61% versus 12.62%). Exposure changes are charged on
their own trades; overall turnover can still fall when the ETF positions
are smaller.

| Forecast target portfolio | Trailing log-variance RMSE | Ridge log-variance RMSE |
| --- | ---: | ---: |
| Equal sleeves | 1.348 | 1.248 |
| Fitted static | 1.022 | 0.999 |
| Momentum | 1.051 | 1.042 |
| Smaller Transformer | 1.072 | 1.046 |

These errors use the same 47, 47 and 48 validation targets (four forward
holdings that fully exit by the validation cutoff). The final three
decisions per fold still have causal forecasts and enter the economic
comparison. Regression targets overlap, limiting their effective
sample size. Transformer weights used to fit the volatility regression
within training are reconstructed from the fitted training controller.
This is an in-sample calibration and can overfit the risk model. Validation
weights and forecasts use the previously fitted models and known returns.
The improved mean forecast errors did not translate into a material
net portfolio improvement at this target.

## 3. Predicting the relative momentum return

Predictive scores below compare the probabilities or numerical forecasts
with the gross next-holding spread. Portfolio scores account separately
for drift, turnover and ETF costs.

| Direction model | Brier loss | BCE | Accuracy | AUC |
| --- | ---: | ---: | ---: | ---: |
| Training prevalence | 0.2506 | 0.6943 | 50.94% | 0.500 |
| Logistic | 0.2482 | 0.6895 | 50.94% | 0.481 |
| Eight-unit MLP | 0.2550 | 0.7033 | 49.61% | 0.428 |

The logistic checkpoint chose zero epochs in 2010 and 2011, which
returns probability 0.5, and five epochs in 2012. The MLP's Brier loss
was worse than logistic in all three folds. It failed the seed-promotion
gate. The magnitude ridge had an average RMSE of 1.212% of weekly relative
return, versus 1.222% for the training mean. Its directional accuracy
was 50.99% versus 49.06%. The apparent improvement is small relative to
the forecast errors.

| Policy | Net Sharpe | Annual net mean | Annualized mean–variance | Volatility | Max drawdown | Weekly ETF turnover | Momentum / inverse vol / passive |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Equal sleeves | 1.162 | 9.08% | 8.77% | 7.76% | 4.17% | 5.46% | 33.3 / 33.3 / 33.3% |
| Fitted static | 1.205 | 8.57% | 8.33% | 6.76% | 3.54% | 10.29% | 69.1 / 30.9 / 0.0% |
| Unconditional momentum | 0.971 | 7.65% | 7.39% | 7.00% | 3.94% | 14.00% | 100 / 0 / 0% |
| Smaller Transformer | 1.451 | 10.84% | 10.58% | 7.05% | 3.55% | 12.62% | 58.7 / 27.1 / 14.2% |
| Regime rule | 0.940 | 6.77% | 6.49% | 7.29% | 4.83% | 10.48% | 48.2 / 41.1 / 10.7% |
| Logistic allocation | 1.164 | 9.13% | 8.81% | 7.79% | 4.19% | 5.33% | 32.5 / 33.7 / 33.7% |
| MLP allocation | 1.150 | 9.05% | 8.74% | 7.83% | 4.28% | 5.04% | 30.9 / 34.5 / 34.5% |
| Magnitude ridge allocation | 1.159 | 9.24% | 8.91% | 7.95% | 4.32% | 5.42% | 30.5 / 34.8 / 34.8% |

Logistic and magnitude ridge stayed close to equal sleeves and scored
below the Transformer on both net Sharpe and mean–variance. The MLP did
not improve prediction or the economic benchmark. The modest difference
in ridge error illustrates why predictive and financial validation are
separate.

## Lecture connection and interpretation

The HSG Deep Learning Essentials lecture pairs binary direction targets
with sigmoid and binary cross-entropy, and starts with a linear or
logistic baseline. The small tanh MLP applies its recommendations on
capacity, AdamW, dropout and restoring the early-stopping checkpoint.
Ridge gives an interpretable benchmark in a small sample. The regime
exercise makes non-stationarity visible. The overlay separates risk
sizing from forecasting the best allocation, while net-path scoring
makes transaction costs explicit. See the [course concepts](COURSE_CONCEPTS.md).

The 151 development weeks have been repeatedly examined. The findings
are descriptive and increasingly exposed to research-level overfitting.
The previously examined 2013–2026 outcomes stayed outside this work.
Any later evaluation there would be exploratory historical evidence.
The optional regime network and additional momentum MLP seeds stopped
at their predefined gates. No threshold or design was revised after the
results.

The MacBook completed this run in about 18 seconds, sequentially with
two CPU threads and resumable checkpoints. Reference validation scores
were checked against the archived matched Transformer, replaying only
the previously selected epochs to recover target weights. Run from the
repository root with `uv run python course/regularisation/course_economic.py`.
Completed local artifacts are reused.

[All economic metrics, including CAGR and asset weights](../course/regularisation/economic_results/mean_economic_metrics.csv) ·
[Per-fold economics](../course/regularisation/economic_results/economic_metrics.csv) ·
[Training state diagnostics](../course/regularisation/economic_results/training_regimes.csv) ·
[Volatility forecast errors](../course/regularisation/economic_results/volatility_forecast_metrics.csv) ·
[Momentum predictive metrics](../course/regularisation/economic_results/predictive_metrics.csv) ·
[Weekly weights and net returns](../course/regularisation/economic_results/weekly_allocations.csv) ·
[BCE checkpoint curves](../course/regularisation/economic_results/classification_checkpoint_curves.json)
