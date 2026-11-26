# Final economic development experiments

Use the established 2010, 2011 and 2012 expanding development folds and the
same weekly decisions for every economic comparison. Use decision-close
inputs, next-open execution, exit at the following execution open, complete
training labels only and train-only scaling. Evaluate each fold separately
and average its metrics with equal weight. Keep the known 2013–2026 outcomes
outside these experiments. Re-examined development results face research-level
overfitting, and the earlier historical test window is exploratory.

## Hypotheses and designs

1. **Regimes.** A positive SPY 126-trading-day trend and SPY trailing 63-day
   realized volatility above the fold's median training-decision volatility
   define four fixed economic states. Tabulate sleeve performance within
   each training state using each sleeve's net returns and turnover from
   its complete chronological training path. Compare state sample counts,
   return, Sharpe and mean–variance. For states with at least 20 training
   observations blend 50% of the fitted unconditional static mix with 50%
   of the highest train-only state net mean–variance sleeve. Fall back to
   the unconditional static mix for smaller cells. Consider a regime neural
   model only if the simple rule improves Sharpe by at least 0.10 on average
   and in two folds without losing more than 2 bp of average weekly
   mean–variance, and all regime cells have 40 training weeks per fold.
2. **Volatility targeting.** Target 10% annualized volatility. For each
   decision use the current risky portfolio weights to reconstruct returns
   from the last 26 fully completed historical weekly ETF holding periods
   known at that decision close. Use sample volatility times the square
   root of 52. Set invested exposure to the lesser of one and target divided
   by the estimate, and put the residual in cash. A zero-risk estimate
   retains full exposure. Treat cash as a rolling decision-date IRX-based
   cash proxy, compounded over actual execution-to-exit days, matching
   the risk-free convention used for Sharpe. Cash has no quoted spread in
   the simulator. Charge 5 bp on all traded ETF dollars after drift,
   including ETF trades caused by exposure changes. Apply identical rules
   to equal sleeves, fitted static, momentum and the matched small
   Transformer. Report net outcomes, exposure, total costs and deviation
   from the 10% target. A second estimator fits two-predictor ridge on
   standardized logs of 8- and 26-week trailing portfolio variance, target
   log realized variance over four forward weekly holdings with current
   weights fixed, intercept unpenalized and ridge strength 1 in mean squared
   error units. Train labels must end inside training. Compare held-out
   realized log-variance RMSE on matched complete forward windows and
   report all overlay outcomes at the same decision dates. No estimator
   selection or target adjustment follows these diagnostics.
3. **Predict momentum.** The gross label is next-holding momentum return
   minus half the sum of the inverse-volatility and passive sleeve returns.
   Strictly positive relative return is class 1. Use the same 12 causal
   last-day momentum and volatility features as the previous economic
   reduction. Fit a deterministic logistic baseline with zero
   initialization and a one-hidden-layer MLP with eight tanh units,
   dropout 0.1 and sigmoid inference, using BCE with logits and AdamW
   (learning rate 0.01, weight decay 0.01). Cap at 80 epochs, stop after
   20 validation epochs without a BCE improvement, restore best weights
   and save state and RNG every ten epochs. Train unit-penalty ridge on
   the relative-return magnitude as the regression comparator. Benchmark
   classification against training prevalence and regression against the
   training mean. For binary probabilities p translate the forecast into
   a momentum sleeve increment 0.25 times (2p−1) around equal sleeves;
   remove half the increment from each other sleeve. For regression use
   0.25 times tanh(forecast/0.01). Apply 5 bp actual ETF trading costs
   and compare against equal sleeves, unconditional momentum, fitted
   static and the small Transformer. Report predictive metrics separately.
   Run MLP seeds 1 and 2 only if seed 0 reduces mean Brier score relative
   to logistic by at least 0.005, reduces it in at least two folds, and
   its mean economic Sharpe is within 0.05 of logistic. Do not change
   the threshold or the forecast mapping based on the results.

The existing three-fold small Transformer was measured previously. Replay
only each seed-0 reference's saved best epoch to recover target weights
needed for the overlay. Verify reproduced validation Sharpe and persist the
recovered allocations. Fit only these independent interventions, with two
CPU threads, sequential execution and resumable checkpoints for iterative
models. Deterministic rules and closed-form fits use no seed repetitions.
Report annualized return, annualized volatility, net Sharpe, annualized
net mean–variance, drawdown, turnover and sleeve and cash allocation.
