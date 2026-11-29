# Course research record

> Historical record: this predates the Study 5 industry study. See the [current summary](FINAL.md).

## Question and provenance

Can a learned weekly controller improve portfolio timing after costs by
allocating among time-series momentum, inverse volatility and passive equity,
relative to equal sleeve weights and a static mix fitted only on prior data?

The original group research is the tree imported at local commit `31a18a4`
from the upstream `main` ZIP at
`906d2748c6ac66bb5cd68fd1128a7bbc948b9faa`. This review branch restores
the upstream ancestry and replays the course commits on that verified
revision. EgoLev is the recorded Git author of the original commit sequence.
File-by-file individual contributions cannot be established from commit
metadata alone. The original architecture and results below are attributed
to the **archived group project**. The team should confirm individual credit and the course
disclosure. The archived LLM log records separately relayed Claude and Codex
contributions and outstanding human verification. The original ZIP-based foundation patch
was `f0aa593`. The subsequent course changes are visible on this branch.
See [original disclosure](LLM_USE.md) and [session history](../HANDOVER.md).

## Original method

- **Data and timing.** A frozen Yahoo Finance snapshot contains SPY, IEF,
  GLD, SHY and the `^IRX` risk-free proxy. The controller observes the final
  close of the trading week, executes at the next open and holds until the
  next scheduled execution open. Open-to-open returns credit ex-dividends
  in the interval after entry through exit. Sleeve A holds inverse-risk
  weighted ETF positions passing a 126-session momentum hurdle against SHY,
  with capped risky exposures and SHY for unused weight. Sleeve B is capped
  inverse volatility. Sleeve C holds SPY.
- **Inputs.** The registered model computes 35 causal daily features,
  including returns, momentum, realized volatility, correlations and
  shadow-sleeve features. Sequence models read the 60 sessions ending at
  the decision close. Linear and MLP read the last row. Transformations
  use past-only rolling calculations and train-only z-scores clipped to
  ±5. The 60-session sequence sits on top of longer feature lookbacks and
  therefore needs a longer raw-data warm-up.
- **Models.** A fixed allocation is optimized on each training fold.
  Linear, MLP and sequence controllers predict a market-dependent
  deviation around that anchor. The original MLP has a 32-unit hidden
  layer and dropout. The Transformer has one pre-normalized encoder
  layer, width 32, four attention heads, feedforward width 64, learned
  positions, last-token pooling and dropout 0.1. A zero-initialized
  final head starts at the static anchor. Centered softmax innovations
  and simplex projection enforce long-only weights that sum to one.
  The flattened linear model was retained. MLP-flat and LSTM failed
  their registered controls and were excluded before final evaluation.
- **Fitting and inference.** Historical calibration uses 246 training
  decisions through 2010 and 103 eligible validation decisions through
  2012. The 14 annual 2013–2026 folds use expanding training with exits
  known by the fit cutoff. Development selected AdamW learning rates,
  decays and epoch counts across three seeds. The archived evaluation
  averages allocations over ten seeds, then simulates the stitched
  path once. The objective is weekly net mean minus 0.5 times sample
  variance. Training smooths absolute turnover for differentiation.
  Evaluation uses exact turnover, 5 bp per dollar of summed ETF weight
  changes after drift and decision-date cash-proxy rates for Sharpe.
  The first observation starts at target weights. Sharpe uses sample
  standard deviation of excess returns and square-root-of-52 scaling.
  Annualized mean–variance (CEQ) uses a factor of 52. CAGR uses elapsed
  calendar time. Paired stationary bootstrap and the registered placebo
  were used in the archive. [Original protocol](PROTOCOL.md)

### Original results and related work

The frozen Friday comparison is 722 weeks, from execution on 7 January
2013 to exit on 9 November 2026. The original Transformer Sharpe was
0.647, versus 0.615 for train-fitted static, 0.800 for equal sleeves and
0.811 for SPY. Its Sharpe increment over static was +0.032 (paired 95%
interval −0.076 to +0.138). The annualized CEQ increment was +0.340
percentage points (−1.237 to +1.803). Both intervals span zero.
The registered non-neural weekday and cost sensitivities, the 2022 case
study, seed results and the exploratory v1.1 extensions remain in the
original report. [v2.0 summary as of `68acec8` (v2.0 plus the D-096 archive link)](FINAL_v2.0.md) ·
[Study 1 report](../notebooks/report.html)

The archived Study 2 changed the anchor and examined the same historical
years. A1a was released with a suspicious-result gate disclosure after
its timing and leakage checks. Its Transformer versus equal anchor
reported ΔSharpe −0.131 and annualized ΔCEQ +0.019 in decimal units,
with both intervals crossing zero. The EWC confirmation after the
data-eligibility amendment reported ΔSharpe −0.282 and mixed evidence.
The optional forecaster ranked HAR-RV above LSTM on mean QLIKE, with a
dirty-manifest limitation. Its post-hoc SPY overlay reduced drawdown and
had lower Sharpe than SPY. The robust-static post-hoc comparisons were
inconclusive. A1b/A1c were withdrawn, and Studies 3–5 stopped at the
draft or preparatory stage. This audit preserves those distinct evidence
statuses and did not re-open the sealed datasets. [Study 2 results](study2/RESULTS.md) ·
[Archived post-hoc results](study2/POSTHOC.md)

## Foundation and subsequent contributions

### Teaching notebook and split correction

The foundation notebook uses a five-feature teaching example, common
next-open ETF accounting and a rule that training exits must precede
the first raw input for the longest, 126-session evaluation lookback. The original
foundation draft assigned validation by execution year and included
the 28 December 2012 decision. Its trade exited on 7 January 2013,
after the 4 January first test decision. The correction requires its
development-validation exits by 31 December 2012. The notebook now
has 104 validation rows. The registered 35-feature workflow already
excluded the crossing trade and uses 103 validation decisions because
it additionally assigns by decision date. The teaching notebook's
stricter feature embargo and discrete fitted static grid explain its
different Sharpe (0.628 versus the frozen continuous static benchmark's
0.615). Its equal-sleeve path reproduces all 722 archived equal-sleeve
returns. [Corrected teaching notebook](../01_foundation.ipynb)

### Course experiments

Detailed configurations, fold and seed records, predictive statistics and
unsuccessful variants remain in the linked reports. The outcomes in this
table are interpreted within each experiment's own checkpoint rule and
folds.

| Experiment | Hypothesis, method and result |
| --- | --- |
| Epoch diagnostics and regularisation | A smaller network, dropout, AdamW decay and early stopping may reduce effective capacity. Logged all epochs for original and smaller Transformers, two ablations and exploratory LSTM. Halving width moved 12,771 → 4,083 parameters and improved mean restored validation loss by 4.31 bp. Removing dropout worsened the restored mean by 0.69 bp. Removing the selected decay changed it by 0.03 bp in the opposite direction. Early stopping had mixed effects, with later recoveries after some first validation minima. |
| Archived LSTM control diagnosis | Tested whether failure came from incorrect state extraction or poor optimization. State extraction matched PyTorch's last output. Higher learning rate alone still collapsed to a simplex vertex. An interior anchor let the model learn a recent cue. Moving the synthetic feature from ten sessions back to one with the same outcomes restored learning. The registered exclusion remains. Its later historical path is exploratory. |
| Smaller Transformer and value of timing | Freeze the smaller model's development-selected horizons (107/87/163 epochs for seeds 0/1/2), refit on the registered annual calendar, and compare with the original models and a constant sleeve mix made from the smaller model's earlier training-window predictions. Smaller Transformer Sharpe 0.646; archived Transformer 0.647; linear 0.642; MLP 0.638; exploratory LSTM 0.654; equal sleeves 0.800. The smaller model had 84.3% SPY exposure. Timing versus its own fixed training-average mix reduced Sharpe by 0.056 (paired interval −0.136 to +0.026), with roughly twice the turnover. |
| MacBook execution and staged budgets | Measured the sequence training kernels on real development folds, preserved sequential two-thread CPU execution, introduced bounded encoder chunks, validated exact checkpoint resume and reused completed runs. The largest attention-score matrix estimate fell from 113 MiB to 7 MiB per matrix. Metal passed a float32 probe and rejected float64, so research calculations used CPU. Encoder rematerialization and chunking keep one complete portfolio loss and change the numerical training trajectory relative to the archived runner. |
| Two-fold priority screen | One-change-at-a-time screen of restricted residual, extra turnover penalty, negative net Sharpe, twelve economic features and ridge. Initial weekly loss deltas versus reference, expressed as improvements, were −4.02, −0.26, +1.40, −7.43 and −8.82 bp. Only negative Sharpe reached three-seed validation. Its three-seed average gain was +0.08 bp against the +0.50 bp threshold. No new historical evaluation occurred. |
| Expanded three-fold screen | Compared static-anchored restriction, equal-anchored restriction, negative Sharpe, turnover penalty, reduced features, ridge, unpenalized forecast then allocate, and CNN. Prespecified Sharpe, CEQ and turnover gates; checkpoints used common net validation Sharpe. Restrictions traded lower turnover for weaker performance. The CNN took 7.2 seconds versus 25.3 for the reference, with lower Sharpe and CEQ. Only negative Sharpe qualified initially. Three-seed gain shrank to +0.058 Sharpe and +0.17 bp weekly CEQ, below the +0.10 Sharpe and +1 bp CEQ gates. No historical refits. |
| Market regimes | SPY trend and median training-decision volatility define four states. Training winners in down/high-volatility were momentum in all folds. A half-static/half-state-winner rule gave Sharpe 0.940 and annualized CEQ 6.49%, versus 1.205 and 8.33% for static. Thin cells and weaker average economics blocked the optional regime neural model. |
| Ten-percent volatility overlay | Test risk sizing independently for equal, static, momentum and Transformer. Use trailing 26 completed weeks, no leverage, actual ETF turnover charges and timed IRX cash. The trailing Transformer moved from 1.451 to 1.464 Sharpe and 7.05% to 6.84% volatility, with CEQ from 10.58% to 10.39%. Supervised log-variance ridge reduced average forecast errors for all four base portfolios with little economic impact. |
| Predict momentum directly | Compare logistic and an eight-unit regularized MLP on the direction of the next holding's relative gross momentum return, and ridge on its magnitude. Brier 0.2482 logistic, 0.2506 train prevalence and 0.2550 MLP. Magnitude ridge RMSE 1.212% versus 1.222% for the training mean. Bounded forecasts gave Sharpe 1.164, 1.150 and 1.159 versus 1.162 equal sleeves and 1.451 matched Transformer. The MLP missed its seed gate. |

[Regularisation, LSTM, MacBook and two-fold reports](COURSE_REGULARISATION.md) ·
[Expanded plan and results](COURSE_EXPANDED_RESULTS.md) ·
[Economic experiment results and all metrics](COURSE_ECONOMIC_RESULTS.md)

### HSG lecture rationale and conclusion

The pipeline illustrates chronological validation, train-only scaling and
simple baselines before high capacity. Weight decay, dropout, reduced width
and restoring the best validation checkpoint implement the lecture's
regularisation recipes. BCE with sigmoid probabilities matches a binary
economic target. Ridge is a compact alternative for noisy weekly data.
The regime test illustrates non-stationarity, and the volatility overlay
separates exposure sizing from return forecasts. Comparing probability and
variance errors separately from net portfolio results makes it possible to
see when predictive gains fail to cover costs or change decisions.
[Lecture concept mapping](COURSE_CONCEPTS.md)

Some changes improved a validation score, reduced turnover or lowered risk.
The evidence supplies no reliable economic case for adding weekly neural
timing here. The initial archive's uncertainty intervals are wide, and
follow-up comparisons reuse research periods already examined. Treat
negative findings as bounded by this universe, cost model, horizon and
samples. Repeated development decisions also create research-level
overfitting. More seeds improve optimizer stability and do not create new
market observations. The chronological 2013–2026 evaluation was the initial
Study 1 test, but it ceased to be untouched after the original results were
seen. Subsequent historical comparisons are exploratory. [Final audit](COURSE_SHARE_AUDIT.md)
