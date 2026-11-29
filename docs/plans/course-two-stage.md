# Course follow-up compute plan

The smaller Transformer was timed on the Apple Silicon Mac with two CPU threads,
float64, one fit at a time, 64-window encoder chunks and the normal checkpoint
path. Each timed interval followed two warm-up epochs and included ten optimizer
updates, plus any scoring and checkpoint I/O in that interval.

| Benchmark case | Train weeks | Validation weeks | Seconds per epoch |
| --- | ---: | ---: | ---: |
| 2011 validation | 246 | 50 | 0.104 |
| 2012 validation | 298 | 51 | 0.126 |
| Training-only annual-refit kernel on development rows | 298 | — | 0.105 |
| Training-only annual-refit kernel at the largest annual fold size | 1,029 | — | 0.384 |

The larger probe reused development inputs and targets to measure compute at
the final annual fold size. It supplied no performance evidence. The two real
validation folds took about 3.5 seconds combined to prepare, including fitting
the training-only static anchors. The [timing record](../../course/regularisation/benchmarks/mac_arm64.json)
includes the actual exits, thread count, Torch version and snapshot fingerprint.

Run the benchmark from the repository root to reproduce the timing locally.
The command reuses its cached measurement on the same system and study design.
Give it a new `--output` path for a fresh measurement.

```bash
uv run python course/regularisation/course_benchmark.py
```

## Stage 1 · Screen one challenger

Use the smaller Transformer as the matched reference and test one change.
Set the residual scale ε to 0.5 from the reference value of 1.0. This halves
the potential learned deviation from the fold's static anchor before simplex
projection, without changing parameter count or cost assumptions. Keep the
feature sequence, architecture, dropout, decay, learning rate and loss fixed.
Use seed 0 on each of the two expanding validation folds above. Fit each scaler
and anchor only on its fold's training data. Include epoch zero, cap training at
80 epochs, stop after 50 epochs without validation improvement and restore the
best weights. Checkpoint every ten epochs.

Use the exact-cost weekly validation loss. A challenger advances only if its
restored loss is lower than the matched reference in both folds and the
equal-weighted mean improvement is at least 0.5 bp of weekly loss (0.00005).
This is a practical screening threshold. If it fails, end the experiment after
Stage 1. Neither candidate has been screened yet.

## Stage 2 · Confirm on development and then evaluate

Run seeds 1 and 2 on those same two validation folds for the challenger and
its matched reference, reusing seed 0. Apply the same gate to the seed-averaged
loss within each fold. If the challenger passes again, freeze both configurations
and their per-seed epoch counts. Use the median of that seed's two restored epochs,
rounded down. Then refit each frozen configuration once per annual fold for
each of the three seeds. Annual training uses only time-eligible data and the
frozen epoch count. No test result enters promotion or stopping. Reuse
published static and equal-sleeve paths where their specifications match.

The 14 annual test folds cover 2013–2026. Those dates have already been studied,
so this comparison is a historical follow-up. Save the Stage 1 result, the
development confirmation, and the frozen settings before evaluating the test path.

| Work | Reference | Challenger | Total with shared overhead |
| --- | ---: | ---: | ---: |
| Stage 1, two folds, one seed, up to 80 epochs | ~18 s | ~18 s | **~41 s** |
| Stage 2 development confirmation, two additional seeds | Up to ~37 s | Up to ~37 s | **~1–2 min** |
| Stage 2 annual refits, 14 folds × 3 seeds at 40–80 epochs | ~7.1–14.3 min | ~7.1–14.3 min | **~15–31 min** including fold setup and scoring |
| Entire Stage 2 if the challenger clears both gates | | | **~16–33 min** |

Stage 1 and confirmation use the measured validation rates. Annual training
time interpolates between the two measured training-only rates for each
published fold size and sums all 14 folds; 40 and 80 epochs are budgeting
scenarios. The combined budget is about 35 minutes including Stage 1 and
headroom. Notebook activity, thermal throttling and checkpoint storage can
affect wall time. The annual estimate assumes both configurations need fresh
fits. Completed fits with matching settings can be reused.

Only the timing probe has run. The proposed screening and historical evaluation
have no results yet. The existing protocol and study outputs are unchanged.
