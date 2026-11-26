# Bounded momentum allocation screen on MacBook Air M2

This extends the two-stage plan to the requested priorities. It uses the
2011 and 2012 expanding validation folds (246 and 298 training weeks,
50 and 51 validation weeks). The final validation exit is 31 December 2012.
Scalers, the static anchor and ridge coefficients use data eligible for the
training cutoff. Labels end at the next scheduled execution open.

## Stage 1

Run one seed per neural configuration. Cap each trajectory at 80 epochs.
Stop after 50 epochs without improvement in the **common** validation loss
and restore the best checkpoint, including epoch zero. Use CPU float64,
two threads, sequential runs, 64-window encoder chunks and checkpoints every
ten epochs. Reuse completed fits when the settings match.

| Configuration | Change from the small Transformer reference | Approximate time for both folds |
| --- | --- | ---: |
| Reference | Small Transformer with the existing mean–variance loss | 18.4 s |
| Restricted allocation | Halve the controller's residual scale from 1.0 to 0.5, before simplex projection | 18.6 s |
| Turnover penalty | Add `0.0001 × mean weekly asset turnover` to the training objective, retaining the existing 5 bp trading cost in the simulator | 18.4 s |
| Negative Sharpe | Minimize negative annualized Sharpe of net excess returns in training, using the decision-known IRX holding return and a small variance floor | 18.5 s |
| Feature reduction | Keep 12 of 35 inputs, comprising 63- and 126-day momentum and 63-day volatility for each of the four assets | 18.9 s |
| Ridge | Fit a deterministic multi-output ridge regression on the 12 last-day inputs, then map forecasts to allocations using the same static anchor and simplex projection | under 0.01 s for the measured fits and predictions |

Ridge predicts each sleeve's next-holding gross return relative to the
cross-sleeve mean. Its squared-error objective uses mean observations and a
unit ridge penalty with an unpenalized intercept. Forecasts are divided by
0.01 before the residual softmax. The portfolio is evaluated on net returns
with the same cost model as the neural candidates. This is a prespecified
simple baseline with a different estimation objective. The feature reduction
keeps the sequence length, which preserves the attention cost. Planning
allowance is approximately two minutes at the measured rates.

Promotion uses the **exact-cost weekly mean–variance loss** with the same
risk penalty and zero explicit turnover penalty for every candidate.
Validation Sharpe and asset turnover are secondary diagnostics. A candidate
must improve loss in both folds and improve the equal-weighted mean by at
least 0.5 bp. Promote at most one candidate with the largest mean improvement.
Exact ties follow the table order. The gate is a practical screen, with
selection on this development sample.

## Stage 2

If Stage 1 passes, confirm the single candidate and the matched reference
using seeds 1 and 2 on the same development folds, reusing seed 0. Ridge is
deterministic, so reuse its two outcomes if it advances. Apply the same gate
to each fold's seed mean. Freeze configuration and per-seed horizons before
opening any test outcomes. Use the lower rounded median of the two
development checkpoint epochs as that seed's annual refit budget. Evaluate
14 walk-forward folds using chronological train-only refits and one stitched
portfolio path. Reuse matching completed fits and benchmark portfolios.

Allow 1–2 minutes for confirmation. For a neural challenger and its reference,
the measured annual scaling implies roughly 15–31 minutes total for refits
and scoring at 40–80 epochs, with a planning allowance of 35 minutes on the
passively cooled MacBook. A ridge challenger needs its deterministic annual
fit once per fold plus the matched neural reference, so plan roughly 8–16
minutes for their annual work. These are estimates from short probes, and
sustained throughput on the fanless 8 GB M2 may be lower.

The 2013–2026 test window has already been studied. Keep it outside candidate
selection and stopping. Report any subsequent walk-forward results as
exploratory historical evidence. The frozen study protocol and results remain
the original research record.
