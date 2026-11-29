# Momentum allocation regularisation · 26 November 2026

This exploratory course follow-up uses the full archived allocation code and
snapshot on the local `course/foundation` branch. The local branch was
reconstructed from the `main` ZIP (archive commit `906d2748c6ac66bb5cd68fd1128a7bbc948b9faa`)
and the team's supplied foundation mail patch. The ZIP supplies the complete tree
and published artifacts. Its upstream Git ancestry is unavailable in this workspace.
The original calibration grid, protocol lock, control exclusions and published
results under `results/final/` remain the record of Study 1. The separate allocation
presentation export was outside this branch.

## Timing and preprocessing

- The foundation notebook originally split validation on the execution year.
  The decision on Friday 28 December 2012 executed Monday 31 December and exited
  Monday 7 January 2013, after the first test decision on Friday 4 January. Its
  asset-return targets therefore used an open price unavailable at that decision.
  Validation now requires exit by 31 December 2012 and asserts that the last exit
  is earlier than the first test decision. This changes notebook validation from
  105 to 104 weeks. The notebook's existing 126-return raw-input buffer for
  training is retained. Its standalone benchmark replay uses its own five-feature
  illustration.
- The archived model code uses 35 daily features and a 60-trading-session input
  ending at the decision close. Feature lookbacks inside each daily row extend
  farther into history. A test window may reuse observable past dates. The target
  is one complete holding period from next trading-day open to the following
  execution open, including corporate distributions under the existing accounting
  rules. Its realized value becomes available at exit, and it is never an input
  to the decision. Friday holidays use the last eligible trading day of the week.
- Archived calibration first truncates all frames to 31 December 2012 and only
  scores complete targets. It had 246 training decisions (last exit 27 December
  2010) and 103 validation decisions (last exit 31 December 2012). Its validation
  starts with the first decision strictly after the development training cutoff,
  7 January 2011. This accounts for the additional one-week difference from the
  foundation notebook, which assigns validation by execution date. Its sample
  normalizer fits complete daily rows through 31 December 2010 and applies frozen
  moments and clipping to both partitions. The static anchor is fit only on
  complete training holdings.
- For all 14 Friday walk-forward folds, training targets exit by the previous
  year-end, and that cutoff and the fitted scaler are available by the first
  decision close. A target exit open can precede a decision close on the same day.
  The paths are evaluated from first execution on 7 January 2013 using the
  archived weekly execution schedule, with turnover calculated across year
  boundaries. The comparison runner checks each normalized 60-session test
  window against its exact historical rows.
- The fresh notebook ran in a Python 3.12 Jupyter kernel. Forty-two focused
  tests passed, including cached-return, feature, sleeve, calibration, training
  and walk-forward future-poisoning checks. The new monitor tests verify both
  exact restoration at epoch zero and that monitoring leaves the stochastic
  optimizer trajectory unchanged.

## Lecture methods and experiment design

The HSG AI in Finance lecture slides 53–57 cover diagnosing overfitting with
training and validation curves, smaller networks, weight decay, dropout and
restoring the minimum-validation-loss checkpoint. The archived Transformer
already used a one-layer, 32-wide encoder, 0.1 dropout and AdamW, with a
validation-selected learning rate of 0.001, weight decay of 0.0001 and a
1,000-epoch fixed horizon. AdamW applies decoupled weight decay to the residual
controller parameters, leaving the frozen static anchor alone. This is the
lecture's recommended optimizer for weight decay. Decoupled decay and a coupled
L2 loss penalty are different updates under adaptive optimization.

I rebuilt all 72 aggregate grid rows and four selected model settings from
the archived trajectories. Each matched the stored grid and locked optimizer
and epoch settings. The snapshot also passed the offline data verifier.

The follow-up lowers encoder width from 32 to 16 and feedforward width from 64
to 32, keeping four heads and identical sequence inputs. The smaller
architecture limits capacity, weight decay shrinks parameters, and dropout
discourages relying on particular activations. Separate no-decay and no-dropout
runs measure the incremental effect of those methods on the smaller network.
They use identical splits, seed set, objective, learning rate and cost.
The archived decay grid is reused for the original architecture. At lr 0.001,
raising decay from 0.0001 to 0.01 changed mean validation weekly loss from
−0.001658 to −0.001652 at 100 epochs, −0.001566 to −0.001612 at 300, and
−0.001759 to −0.001366 at 1,000. The earlier work finds mixed effects and
supports preserving the selected settings at its 1,000-epoch horizon.

The new monitor evaluates loss after every epoch, including the zero-epoch
static allocation. Both losses are measured in inference mode with the same
exact-cost objective so dropout and smoothing do not create an artificial gap.
The replay stops after 50 epochs without a strict validation improvement and
restores the best model state. Selection uses the mean restored loss across
seeds 0–2, matching the archived calibration seed set. The annual refits use
the exact selected epoch from each seed and all time-eligible training history,
with no test-data stopping or model selection. An epoch-zero selection retains
the fold's train-only static anchor. Any result on the known historical test
window is exploratory because the group has already studied that window.

## Validation results and overfitting

All 15 trajectories are recorded from epoch 0 to epoch 1,000 in
[`epoch_losses.csv`](../course/regularisation/results/epoch_losses.csv). The
[loss plot](../course/regularisation/results/epoch_losses.png) shows each seed
and the checkpoint restored by the patience rule. Lower weekly loss is better.
One basis point is 0.0001 in weekly objective units.

| Configuration | Trainable parameters | Restored epochs (seeds 0, 1, 2) | Mean loss at restored checkpoint (bp) | Mean loss at epoch 1,000 (bp) |
| --- | ---: | --- | ---: | ---: |
| Original Transformer, dropout and decay | 12,771 | 122, 85, 28 | −16.59 | −16.38 |
| Smaller Transformer, dropout and decay | 4,083 | 107, 87, 163 | **−20.90** | −21.86 |
| Smaller without decay | 4,083 | 107, 87, 213 | −20.93 | −21.27 |
| Smaller without dropout | 4,083 | 378, 73, 129 | −20.21 | −16.68 |
| Exploratory LSTM | 9,987 | 0, 117, 113 | −15.01 | −14.98 |

The zero-epoch static anchor scored −14.25 bp on validation. At the prescribed
stopping rule, shrinking the network improved mean validation loss by 4.31 bp
and removed 68% of parameters. Removing dropout worsened the smaller model's
mean by 0.69 bp at restoration and 5.18 bp at epoch 1,000. Removing decay changed
the restored mean by just 0.03 bp in the other direction. This experiment
gives little evidence for incremental benefit from the selected decay at the
early stopping horizon. The archived low decay was retained in the
prespecified regularised comparison.

For the original Transformer, training loss fell while validation loss rose
starting at epochs 123, 86 and 29 for seeds 0, 1 and 2. The first 20-epoch
average after each checkpoint also had lower training and higher validation
loss. For the smaller Transformer the corresponding divergence started at
epochs 108, 88 and 164. Overfitting appears within these runs, especially the
original seed 1, whose minimum at epoch 85 held across the entire 1,000 epochs
and whose validation loss subsequently worsened by 2.04 bp. The first
divergence was often temporary. Original seeds 0 and 2 found better
checkpoints at 984 and 840. All three smaller seeds later reached lower
validation minima. The practical 50-epoch stop improved the original
model's mean over epoch 1,000 by 0.22 bp, but worsened the smaller model's by
0.96 bp. The advantage of early stopping here is variable across runs and
architectures. An ex-post best epoch chosen from the complete trajectory
is an optimistic diagnostic.

The locked [development selection](../course/regularisation/results/selection.json)
chose the smaller Transformer among the two prespecified regularised
architectures. Its per-seed dates and horizons were fixed before historical
model evaluation. The two removal variants and the later checkpoints were
used only for validation diagnostics. Fresh original-architecture curves
match the archived selected run to about 0.001 bp at epoch 100, with larger
differences by epoch 1,000 on the local macOS ARM Torch build. The new ablation
contrasts all use the same local build. The original archive remains the
reference for its own grid and published results. An additional offline
verification ran the frozen checkpoint trainer to epoch 100 for the original
Transformer, seed 0. Its training and validation losses matched the monitor
within 10⁻¹⁵ on this machine.

## LSTM control diagnosis

Study 1 excluded the LSTM after its tiny-sample fit and sequence positive controls.
It passed the noise control. The tiny fit improved weekly loss by only
0.000000275 and the sequence control returned the same held-out Sharpe delta as
the last-day MLP (−0.000024 versus the static anchor).

The new synthetic probes reused the original fixture data, targets and draw
seeds. They verified that PyTorch's last sequence output equals the last-layer
hidden state supplied to the head. The zero-initialized final head weight
blocks a recurrent-weight gradient on the first optimization step by design.
The static anchors assigned 99.993% and 99.991% to one sleeve in the tiny and
lagged cases. Both learning rates (0.001 and 0.01) sent all observed training
allocations to the same exact simplex vertex by epoch 300, reproducing the
archived scores to numerical precision. At a vertex the projection is locally
constant in the active region.

With only the anchor changed to equal sleeves, the LSTM learned the recent
signal in the tiny control. Training loss fell from −0.001221 to −0.025365.
The same intervention failed to learn the lag-ten signal at lr 0.001 within
300 updates. A paired follow-up moved only the planted feature from lag ten
to lag one, keeping the original final token, targets, random draws, equal
anchor and optimizer. The model then reached training loss −0.025272 and
gained 14.21 synthetic held-out Sharpe points relative to its own equal-anchor
starting point. The lag-ten probe lost 0.88 points on the same comparison.
The unusually large lag-one score is expected for this deliberately strong
synthetic cue. At initialization, the hidden unit's average absolute gradient
with respect to the lag-ten token was about 0.6% of that for the final token in
both fixtures. These findings support an optimization failure at the
concentrated residual anchor and weak credit assignment to the older cue.
They establish correct state extraction and a learning path for recent
signals. These results characterize the tested LSTM and optimization settings. The changed-anchor controls are diagnostics and the
exploratory real-data LSTM remains excluded from the registered study.

## Historical comparison and economic interpretation

All 722 trades use the same 14 annual folds, from the 4 January 2013 first
decision through the 9 November 2026 final exit. Each fold combines the same
sleeves and applies 5 bp to actual asset turnover. Turnover and costs are
computed once across the stitched paths. The original policies below replay
the published allocations and match their committed weekly returns within
10⁻¹². The smaller and exploratory LSTM paths average the three development
seeds. The original archived models use ten seeds. The archived Transformer
with seeds 0–2 provides a seed-count-matched reference.

| Policy | Net Sharpe | Annualized net mean–variance objective | Max drawdown | Mean SPY exposure |
| --- | ---: | ---: | ---: | ---: |
| Equal-weight sleeves | 0.800 | 8.12% | 16.65% | 52.63% |
| Linear | 0.642 | 9.54% | 23.13% | 80.77% |
| Feedforward network | 0.638 | 9.82% | 28.23% | 81.31% |
| Exploratory LSTM | 0.654 | 10.16% | 31.32% | 80.90% |
| Annual static optimum | 0.615 | 9.70% | 31.77% | 79.71% |
| Archived Transformer | 0.647 | 10.04% | 31.77% | 82.57% |
| Archived Transformer, seeds 0–2 | 0.670 | 10.40% | 31.77% | 82.07% |
| Smaller regularised Transformer | 0.646 | 10.04% | 31.77% | 84.33% |
| Smaller Transformer's train-average sleeve mix | 0.702 | 10.34% | 27.94% | 80.83% |
| Passive SPY | 0.811 | 13.42% | 31.77% | 100.00% |
| Passive 60/40 | 0.794 | 8.89% | 19.69% | 60.00% |
| Archived risk-matched passive mix | 0.794 | 7.03% | 14.13% | 44.26% |

The static anchor already allocates 71.05% to the passive equity sleeve on
average. The archived and smaller Transformers increase that allocation to
74.38% and 77.32%. Assets held by the two other sleeves lift the smaller
Transformer's total average SPY exposure to 84.33%. Weight in one sleeve
and exposure to its ETF answer different questions.

The timing control calculates the smaller Transformer's mean predicted
sleeve weights on each fold's **training** decisions and holds that mix
through its following test year. Its asset holdings can still change with
the underlying sleeves. Mean weekly asset turnover was 8.54% with weekly
timing and 4.17% with the training-average mix. Weekly timing reduced the
point estimate of net Sharpe by 0.056 (paired 95% interval −0.136 to +0.026)
and the annualized objective by 0.30 percentage points (−1.53 to +0.86).
The 0.17-percentage-point difference in annualized arithmetic net return
came from 0.06 points less gross return and 0.11 points more trading drag.
Within this sample the estimates give no clear evidence that weekly
adjustments add economic value.

Compared with equal sleeves, the smaller Transformer raised the annualized
mean–variance objective by 1.92 percentage points, alongside a 0.154 lower
Sharpe and almost twice the drawdown. Both paired intervals include zero.
The smaller model was close to the archived ten-seed Transformer and
slightly behind its seed-matched replay. Its paired Sharpe difference
versus passive SPY was −0.165 (−0.305 to −0.049). The comparison with SPY
also reflects their different allocations and risk profiles. The 95% intervals
use 5,000 common stationary bootstrap draws with mean block length eight.
They describe the historical return paths conditional on the fitted models.

See the [full test metrics](../course/regularisation/results/test_metrics.csv),
[paired comparisons](../course/regularisation/results/test_paired_comparisons.csv),
[annual timing ledger](../course/regularisation/results/walkforward_splits.csv),
and [test manifest](../course/regularisation/results/test_manifest.json).

## Verification scope

The focused tests, including leakage and checkpoint restoration, passed.
The broader fast suite passed 370 tests with one platform skip and six
archive-related failures. Five depend on original Git commits or tags absent
from the ZIP. The sixth expects the older release README checksum, which
already differs in the untouched `main` archive. Study 1 and 2 source,
tests, archived results, data and configuration remain byte-identical to
the local main import. The follow-up code, tests and results live under
`course/regularisation/`.

## Running on a MacBook

Run from the branch root in the locked Python 3.12 environment. The default is
a three-epoch synthetic smoke run. It processes one fit at a time on CPU with
two PyTorch threads. Choose `--threads 3` or `--threads 4` for a measured comparison.
`estimate` uses the smoke timings and known fold sizes to estimate a fresh run.

```bash
uv sync --locked --all-extras
uv run python course/regularisation/course_regularisation.py
uv run python course/regularisation/course_regularisation.py estimate
uv run pytest --no-cov course/regularisation/test_course_monitor.py
```

The completed development, annual comparison and LSTM probes in
`course/regularisation/results/` are reused. For a deliberately new development
experiment, first estimate the work and select a separate output directory.

```bash
uv run python course/regularisation/course_regularisation.py estimate --output results/cache/new-course-run
uv run python course/regularisation/course_regularisation.py dev --output results/cache/new-course-run
uv run python course/regularisation/course_regularisation.py test --output results/cache/new-course-run
```

Fresh development defaults to a 300-epoch cap and stops after 50 epochs without
validation improvement. It restores the best weights during the same fit.
Annual refits use the resulting fixed epoch horizons. A course session lock
keeps fits sequential even when two course commands are launched.
Partial neural fits checkpoint model weights, optimizer, RNG and development
losses every ten epochs and at completion. Run the same command with the same
output directory and settings to resume. Completed trajectories, annual seed
fits and synthetic probes are reused. Save frequency can be changed with
`--save-every`.

The encoder processes up to 64 windows per chunk by default and recomputes
activations during the backward pass to reduce peak memory. The optimizer still
updates once per epoch using a single chronological portfolio loss across all
allocations, preserving cross-week turnover and the return variance. Chunking
changes floating-point and dropout trajectories, so new experimental settings
are recorded separately from the archived 1,000-epoch study. The paired
bootstrap reuses one index matrix across comparisons and scores 128 draws at
a time.

On the 8 GiB MacBook, Metal was visible outside the sandbox. A float32 forward
and backward pass succeeded, and Metal rejected float64. This study's models
and simulator use deterministic CPU float64. The smoke estimate was about
14 minutes for a fresh 300-epoch development cap and 57 minutes for fresh
annual fits at the archived frozen horizons, before early stopping and
cache reuse. These are coarse estimates from small sequence fits. At 64
windows, a float64 attention-score matrix is about 7 MiB before other
activations and process overhead. The previous unchunked call would use about
113 MiB per matrix at the largest fold. A two-epoch development pilot and
checkpoint-resume tests verified the new path. The archived outcome files
were reused.

For the next experiments, see the [real-fold timing benchmark and two-stage
budget](plans/course-two-stage.md). The measured times there apply to the
bounded smaller-Transformer experiment.

## M2 priority screen

The [priorities plan](plans/course-priority-screen.md) predeclared two expanding
validation folds, the common exact-cost mean–variance loss and a 0.5 bp
promotion threshold with improvement required in both folds. Short timing
probes estimated 18–19 seconds per neural policy across the two folds and
under 0.01 seconds for both ridge fits and predictions. The actual screen
took 92 seconds of sequential fit and scoring time. Fold preparation was
shared. Limiting the inputs to 12 features preserved the 60-session
attention calculation and showed no meaningful timing gain.

| Candidate | Stage 1 mean weekly loss improvement (bp) |
| --- | ---: |
| Restricted residual allocation | −4.02 |
| Extra turnover penalty | −0.26 |
| Negative net Sharpe training | +1.40 |
| Reduced features | −7.43 |
| Ridge | −8.82 |

Positive values indicate a lower validation loss than the matched reference.
The restricted policy reduced mean turnover from 8.87% to 5.98% in 2011
and from 15.07% to 10.48% in 2012, alongside higher validation loss.

Only the negative-Sharpe configuration passed Stage 1. The two extra seeds
took 74 additional seconds and reused the Stage 1 seed. Averaging over three
seeds, its score improved by 2.12 bp in 2012 and worsened by 1.96 bp in 2011.
The mean improvement was 0.08 bp, below the predeclared 0.5 bp threshold.
Mean per-seed validation Sharpe increased from 1.60 to 1.69 in 2011 and from
1.10 to 1.25 in 2012. The two objectives therefore gave different evidence
for the same policy. The candidate failed development confirmation. The
runner froze no annual epoch counts and performed no historical refits.
The 2013–2026 historical outcomes were outside both stages.

Run from the repository root. The commands reuse completed local fits and
continue partial neural fits from their last checkpoint.

```bash
uv run python course/regularisation/course_candidate_benchmark.py
uv run python course/regularisation/course_candidate_screen.py
uv run python course/regularisation/course_candidate_screen.py --confirm
```

[Candidate timings](../course/regularisation/benchmarks/mac_m2_candidates.json) ·
[Stage 1 result](../course/regularisation/priority_results/screening.json) ·
[Three-seed confirmation](../course/regularisation/priority_results/confirmation.json)

The [expanded allocation screen](COURSE_EXPANDED_RESULTS.md) records the
eight independent candidates, timed probes, prespecified multi-metric
gates and three-seed confirmation. No candidate qualified for a new
walk-forward comparison.

The [final economic experiments](COURSE_ECONOMIC_RESULTS.md) compare a
train-only regime rule, 10% cash overlays and direct momentum prediction
on the same three development folds.

**LLM use.** Codex drafted and executed the follow-up, patched the notebook,
implemented the monitored trainer and comparative replay, and checked the
splits, checkpoint restoration and archived returns. Team verification can use
the commands and artifacts above.
