# Course follow-up plan · 26 November 2026

Authorized follow-up on the reconstructed course/foundation branch. The frozen Study 1 protocol,
calibration, control decisions and published results are reference artifacts. Save this run under
a new results directory.

- Correct the foundation notebook's validation end. Preserve its existing training lookback buffer.
  Independently verify the archived calibration dates, 60-session causal inputs, weekly open-to-open
  outcomes, and train-only scaling. For annual refits, enforce availability at the first decision
  close as well as the preceding year-end. Reuse archived allocations for unchanged folds.
- With the archived dev split, 5 bp costs, λ = 0.5, rate 0.001 and seeds 0–2, log every epoch
  through the archived 1,000-epoch ceiling. Score train and validation with dropout off and exact
  trading costs. Compare original Transformer against half-width (32 → 16 encoder, 64 → 32 FFN,
  four heads), then ablate its 0.0001 AdamW decay and 0.1 dropout separately. Use the archived
  same-rate 0.01 grid points to assess stronger decay on the original architecture.
- Apply 50-epoch patience on strict validation improvement, including epoch zero. Select between
  the two regularised architectures by mean restored validation loss; prefer smaller in a tie.
  Retain the two removal runs as diagnostics. Replay the winner with checkpoint restoration and
  freeze each seed's selected epoch for annual refits using all eligible history. Development losses
  used for selection are descriptive. A post-minimum increase in validation loss while training
  loss falls is evidence of overfitting for that trajectory.
- For LSTM, examine archived control evidence, validate state extraction, measure lag sensitivity
  and use fixed synthetic optimization probes. Run its default lr/decay on historical development
  data and freeze its early-stop epochs for a clearly labelled exploratory comparison. Keep the
  original failed eligibility gate in force.
- Once frozen, evaluate on the same weekly test dates with stitched turnover. Compare equal sleeves,
  frozen linear, MLP and original Transformer, exploratory LSTM, annual static optimum and
  passive references. Compare the selected Transformer to constant within-year sleeve mixtures
  estimated from its training-window predictions, a causal control for timing. Measure SPY
  exposure and passive sleeve weight separately, with paired stationary bootstrap intervals.
