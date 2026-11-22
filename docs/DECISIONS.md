# Decision Log

Lightweight architecture/research decision records. Newest last. Each entry is immutable once
**Accepted**; to change a decision, add a new entry that supersedes it.

Format: `D-NNN · date · status (Proposed | Accepted | Superseded by D-xxx) · decision · rationale · consequences`.
Entries the agent adds when it resolves an ambiguity on its own (AGENTS.md R10) are marked `[auto]`.

---

**D-001 · 2026-11-19 · Accepted · Expanding-window walk-forward (2013 → cutoff) is the primary evaluation.**
Rationale: a single 2021–2026 test (~5.9 years) cannot detect realistic Sharpe differences between highly
correlated policies; walk-forward roughly doubles out-of-sample length and mirrors deployment.
Consequences: annual refits of the normalizer, static-optimal and every learned model.

**D-002 · 2026-11-19 · Accepted · Primary benchmark is static-optimal (same loss, refit per fold), not equal weight.**
Rationale: separates the static-tilt effect (EW vs static) from the timing effect (static vs dynamic).
Without it, a model that only learned a bond tilt from the 2006–2020 bond bull market looks like "AI".

**D-003 · 2026-11-19 · Accepted · Sleeves redesigned (v3): A = time-series momentum, B = inverse-vol, C = 100 % SPY.**
Rationale: v2 sleeves were all ≥ 40 % SHY and two of them were momentum-gated equity beta.
Consequence: A equals B whenever all three assets are active and no cap binds; the controller effectively
chooses (i) equity level and (ii) trend filter on/off. Report the `q_A == q_B` frequency.

**D-004 · 2026-11-19 · Accepted · Learned controllers are residual policies `z = b* + g_θ(x)`, with zero-initialized last layer and weight decay on g_θ only.**
Rationale: softmax(0) = equal weight, so plain regularization would shrink models toward EW rather than
toward the benchmark, which would contaminate the timing comparison. With residuals, any deviation from
static-optimal is learned timing.

**D-005 · 2026-11-19 · Accepted · Primary linear and MLP baselines use last-day features; flattened 60-day variants are secondary.**
Rationale: the last-day vector already contains the 21/63/126-day indicators. Flattened inputs (2,100
dimensions) on ~350–1,000 training weeks would make the "simple" baselines the most overfit models.

**D-006 · 2026-11-19 · Accepted · Mean-variance loss with λ fixed by a target-volatility rule on dev data; CEQ is co-primary with Sharpe.**
Rationale: direct Sharpe optimization is unstable on short noisy sequences; CEQ is exactly what the loss
optimizes (DeMiguel, Garlappi & Uppal 2009 evaluate with Sharpe, CEQ and turnover).
Target volatility 10 % accepted on 2026-11-20.

**D-007 · 2026-11-19 · Accepted · γ (extra turnover penalty) = 0 in the primary experiment.**
Rationale: costs are already deducted inside net returns; one fewer hyperparameter.

**D-008 · 2026-11-19 · Accepted · Vectorized float64 simulator, full-batch training, one simulator for training and evaluation.**
Rationale: post-trade weights equal the target, so drift and turnover depend only on (p_{t−1}, R_{t−1}, p_t)
and can be computed for all weeks at once. This removes the sequential training loop and the risk of two
inconsistent accounting implementations.

**D-009 · 2026-11-19 · Accepted · Seed-ensemble (mean allocation over seeds 0–9) is the primary learned model; fixed epochs from dev calibration; no early stopping in walk-forward.**
Rationale: per-fold early stopping on ~1 year of validation selects noise; ensembling reduces variance.

**D-010 · 2026-11-19 · Accepted · Total returns are built from raw prices plus dividends; vendor Adj Close only for cross-checks.**
Rationale: open-to-open execution needs open prices with explicit dividend handling; vendor adjustment
conventions can change silently.

**D-011 · 2026-11-19 · Accepted · Sleeve A sends excess above the 60 % cap to SHY (no redistribution); sleeve B redistributes by water-filling.**
Rationale: keeps A defensive when few assets trend and makes A differ from B more often.

**D-012 · 2026-11-19 · Accepted · Placebo null (random AR(1) timing around b*) and a paired stationary bootstrap are the inference tools.**
Rationale: the placebo gives an empirical noise floor for ΔSharpe in this exact setup; the paired bootstrap
preserves the dependence between policy and benchmark.

**D-013 · 2026-11-19 · Accepted · The data snapshot is committed to git with sha256 hashes.**
Rationale: yfinance is unofficial and adjusted histories change; graders must be able to reproduce
without network access.

**D-014 · 2026-11-19 · Accepted · Weekday robustness: required for non-neural policies, optional for neural retraining.**
Rationale: rebalance timing luck mostly lives in the sleeves themselves; neural retraining for five weekdays
multiplies compute by five.

**D-015 · 2026-11-20 · Accepted · Spec-driven agent workflow.**
Decision: the documents (PROTOCOL, TEST_PLAN, AGENTS, TASKS, this log) are the spec; chat instructions
never override them. Work is sliced into small tasks T00–T13. For the critical core (schedule, simulator,
features) tests with hand-computed expected values are committed **before** the implementation and are
frozen afterwards. Rationale: agents follow detailed written specs well and guess intent badly; tests can
only be the judge if the judge cannot be edited by the implementer.

**D-016 · 2026-11-20 · Accepted · Full autopilot.**
Decision: one agent executes T00–T13 end to end on `main`, committing and pushing after every task, and
stops only on the hard stops in AGENTS.md. Human gates are replaced by mechanical safeguards: frozen test
commits; an automated, rule-based protocol freeze (T08) committed and tagged before any out-of-sample run;
hard stops on failed positive controls and on results that look too good to be true; an automated
spot-check test; and `[auto]` decision entries for every ambiguity resolved by the agent.
Rationale: the earlier human-gated, sandboxed workflow caused more friction than safety on Windows.
Consequence: the team should still read the `[auto]` entries and the final results before presenting.

**D-017 · 2026-11-20 · Accepted · Windows-safe tooling.**
Decision: uv cache inside the repo (`[tool.uv] cache-dir = ".uv-cache"`); pytest's `tmp_path` overridden
with workspace-local directories created with the default mode; pytest cache provider disabled; no
pre-commit hooks and no CI workflow. Rationale: Python 3.12.4+ on Windows gives 0o700 directories an
owner-only ACL that sandboxed processes cannot access, and every extra tool is one more failure point.
Quality gates are ruff format, ruff check, mypy --strict and pytest, run by the agent after every step.

**D-018 · 2026-11-20 · Accepted · [auto] Explicit smoothing and simulator result conventions.**
The unspecified smooth absolute value is `sqrt(x*x + epsilon*epsilon)` with epsilon from the
protocol. The first week's turnover remains exactly zero. Evaluation always uses exact absolute
values. `costs` is the wealth fraction `kappa * turnover`; `wealth` contains the initial unit value
followed by each period-end value. Rationale: preserves the mandated first-period accounting,
converges to exact turnover, and makes return and wealth indexing explicit without altering design.

**D-019 · 2026-11-20 · Accepted · [auto] Sample variance and failed degenerate inputs.**
Use ddof=1 for weekly loss, CEQ, volatility and Sharpe estimates, consistently with the explicit
sample-volatility sleeve convention. Undefined/zero sleeve volatility raises instead of adding an
unregistered floor. Static optimization and subsequent learned fits use one CPU thread for fast,
deterministic small full batches. Risk-matched passive weights are solved against the shared
simulator on dev decisions and are recorded with lambda calibration. No OOS values enter this fit.

**D-020 · 2026-11-20 · Accepted · [auto] Feature warmup and normalizer availability.**
Fit fold normalization on complete daily feature rows at or before train end, with sample std;
constant training columns use scale 1. Preserve warmup NaNs and reject incomplete sequence windows.
Shadow features use every sufficiently warmed-up decision, even when its exit is not yet known;
its target is used only on strictly later days. Rationale: prevents a feature availability rule from
depending on future execution/exit dates and preserves truncation invariance at snapshot boundaries.

**D-021 · 2026-11-20 · Accepted · [auto] Reuse causal returns inside guarded views.**
MarketData computes daily raw-price total returns once with the shared returns module. DataView
exposes only bounded copies of these series. Its raw history slices share the privately owned,
immutable market storage; all public accessors still copy. This removes repeated frame copies and
identical return arithmetic while retaining bit-identical poisoning/truncation checks. Use the
equivalent log-index expression for shadow drawdown to avoid overflow on deliberately poisoned
future data. No feature, signal window, statistic or research parameter changes.

**D-022 · 2026-11-20 · Accepted · [auto] Seed determinism and control scope.**
The zero-initialized linear models have no stochastic layers, so changing their seed cannot change
their fit. Test different-seed differences on models with randomly initialized hidden layers;
test same-seed identity on every model. Controls use fixed synthetic generators, the existing
optimizer/model design and the largest pre-registered epoch candidate. Expensive controls and
training-poisoning tests are marked slow and run explicitly. The 20-dataset noise control exercises
the linear timing pathway (the optional real-data feature permutation remains an evaluation check).

**D-018 · 2026-11-20 · Accepted · [auto] Turnover smoothing and output conventions.**
The unspecified smooth absolute function is sqrt(x² + epsilon²), with the first turnover forced to
zero. This is differentiable and converges to exact accounting without changing evaluation costs.
Simulator wealth contains the initial value 1 followed by cumulative net growth. Schedule rows keep
unavailable execution/exit dates as NaT and mark them unevaluable rather than inventing future dates.

**D-023 · 2026-11-20 · Accepted · T06 diagnosis classified (c); preserve the blocker.**
The user authorized a source-preserving synthetic diagnostic replay before protocol freeze.
The signal survives ordering and a train-only normalization/clipping audit; the direct-lag linear
oracle has OOS delta Sharpe +3.2433654317648593. Batch independence, eval mode, trainable nonzero
positions and gradient connectivity pass. All registered Transformer checkpoints retain negligible
timing variation. The static starting allocation is 99.9911 % in one sleeve; weak upstream gradients
and diffuse attention support poor learning under the fixed design, rather than a demonstrated
implementation or control defect. Classification is exactly (c), limited to this fixed control.
No source, initializer, generator, threshold, architecture, optimizer or protocol change is made;
in particular the allowed normal(0,0.02) initializer is not selected based on control performance.
Evidence and the complete checkpoint table live in docs/plans/T06-diagnosis.md and its linked JSON.
The user-requested full control file (without fail-fast) and fast suite are final verification only;
T06 remains blocked and T07 is not authorized to start while the sequence control fails.

**D-024 · 2026-11-20 · Accepted · Human-authorized v0.10 allocation-space amendment; supersedes D-004.**
The human rejects D-023's classification (c) as final and identifies a design defect: the synthetic
sequence anchor is [0.99991136,0.00003853,0.00005010], so the former residual softmax has a nearly
vanishing Jacobian. Evidence: docs/plans/T06-diagnosis.md (preserved unchanged). All learned models
and placebo policies now use `Π(a* + epsilon*(softmax(g or u)-1/3))`, epsilon 1.0, with sort-based
Euclidean simplex projection (Duchi et al. 2008). Same-fold a* is frozen, the output head remains
zero-initialized, and only g receives weight decay. Static fitting and the lambda rule are unchanged.
This amendment is **decided before any OOS data; control unchanged** (OOS here means real research
data; all inspected held-out outcomes so far are synthetic controls). The prior diagnostic evidence
and D-023 remain historical records; the human-authorized design-defect interpretation supersedes
that classification. Step A is mandatory; Step B, normal(0,0.02) learned-position initialization,
is authorized in advance only if Step A still fails the sequence control. No other changes or
retries are authorized. Required-step and verification results will be recorded below after execution.

Step A completed: 5 passed, 4 failed in 1013.85 s, including the sequence control (Transformer and
MLP both delta Sharpe -0.000024052067797042387), Transformer/MLP-flat overfit and the two-sided noise
criterion. Near-anchor sensitivity is restored to 0.471404520791, but acceptance still fails.
This triggers the predeclared Step B: learned positions now initialize normal(0,0.02), with
`models.transformer.pos_init_std: 0.02` in protocol/config and an initialization-scale regression.
The diagnosis measured positional RMS 0.99 versus content RMS 0.12. Step A evidence is archived in
scripts/diagnostics/t06_v010_step_a.json; no further fix is authorized after this Step B execution.

Step B final: all nine unchanged controls executed once in disjoint process groups (seven overfit/
last-day checks, sequence, noise), **7 passed, 2 failed**. Sequence Transformer delta Sharpe is
**2.084977977774355** versus MLP **-0.000024052067797042387**; Transformer overfit loss improves to
**-0.014859334998012102**. Both A and conditional B were needed for the sequence pass. MLP-flat
overfit remains **-0.004177698780949755** versus static **-0.004177423331876596**; noise mean is
**-0.08609723114106867**, SE **0.03604284218823668**, outside the unchanged two-sided ±2 SE bound.
Those failures prevent T06 completion even though sequence now passes. Step B evidence is in
scripts/diagnostics/t06_v010_step_b.json and docs/plans/T06-amendment.md. Final fast suite: 145 passed
in 49.26 s; targeted model/projection/init/gradient tests: 24 passed. Lambda rerun remains 0.5,
byte-identical. No other fixes or retries, no frozen-judge edits and no real OOS evaluation.
Keep BLOCKED and stop before T07, as explicitly required by the human's final A/B branch.

**D-025 · 2026-11-20 · Accepted · v0.11 human amendment: one-sided noise criterion.**
Decided before any OOS data (real research data). Fail only if mean synthetic OOS delta Sharpe >
+2 SE, matching the stated leakage purpose. Keep the existing mean -0.08609723114106867 and SE
0.03604284218823668 as the finding "overfitting cost on pure noise", not a result to rerun for a
pass. Rationale: docs/COURSE_CONCEPTS.md concepts 1, 2 and 4 (noise, validation, regularisation).

**D-026 · 2026-11-20 · Accepted · v0.11 human amendment: exclude MLP-flat without fixing it.**
Decided before any OOS data. Supersedes D-005's inclusion of this secondary model: its overfit
sanity check fails. Preserve its failure, diagnose exact simplex-vertex share and projection
Jacobian rank at training end, and retain Linear-flat as the flattened-input check. No repair or
attempt to regain admission. Rationale: docs/COURSE_CONCEPTS.md concept 5 step 2 and concept 6.

**D-027 · 2026-11-20 · Accepted · v0.11 human amendment: control failures exclude models.**
Decided before any OOS data. Any learned model failing an applicable control is excluded and
reported. Hard stop only for Linear/MLP failure or no sequence model surviving all its applicable
controls including sequence positive. This replaces AGENTS hard stop 3 and clarifies that optional
synthetic noise failures follow exclusion rather than a contradictory blanket hard stop 4.
Rationale: docs/COURSE_CONCEPTS.md concepts 2, 5 and 6; do not tune failures away.

**D-028 · 2026-11-20 · Accepted · v0.11 human amendment: report vertex concentration.**
Decided before any OOS data. T11 reports the share of OOS weeks exactly at a simplex vertex for
every learned model, with excluded-model rows explicitly unavailable. Rationale:
docs/COURSE_CONCEPTS.md concepts 1 and 7; expose saturation/concentration rather than hide it.

**D-029 · 2026-11-20 · Accepted · v0.11 human amendment: per-model optimizer/checkpoint grid.**
Decided before any OOS data. T07 evaluates lr {1e-2,1e-3,1e-4} × weight decay {1e-4,1e-2} and
epoch checkpoints {100,300,1000} on the existing fixed dev split, seeds 0–2, selected by mean
validation loss only. One 1000-epoch trajectory per setting/seed, joblib configurations in parallel,
one torch thread per worker. Weight decay 1e-2 was PyTorch's AdamW default; in this residual design
decay shrinks g towards zero and hence pulls the policy towards static, directly limiting timing.
Rationale: docs/COURSE_CONCEPTS.md concepts 3–5; fixed-window early stopping and ensembling.

**D-030 · 2026-11-20 · Accepted · v0.11 human amendment: LSTM candidate.**
Decided before any OOS data. Add one-layer batch-first LSTM hidden 32 over [60,35], last hidden
state, Linear32→32/ReLU/Dropout0.1/Linear32→3, zero output head, allocation-space residual,
no positional encoding. It enters only if overfit, sequence and noise controls pass. Shape,
static-init, gradients, batch independence and 9,987-parameter tests are required. Rationale:
docs/COURSE_CONCEPTS.md concept 8 and the course's sequence/baseline comparison.

**D-031 · 2026-11-20 · Accepted · v0.11 human amendment: post-calibration controls once.**
Decided before any OOS data. After T07 rerun the entire control file once using each model's
selected lr/decay/epochs, before T08. Apply D-027, record exclusions, never choose the runner-up
or repeat to seek admission. Rationale: docs/COURSE_CONCEPTS.md concepts 2, 5 and 6. T13 references
the verbatim course document and explains all eight concepts where used.

**D-032 · 2026-11-20 · Accepted · [auto] Conservative mechanics of v0.11.**
Decided before any OOS data or new validation results. Exact calibration ties choose fewer epochs,
larger decay, then smaller lr. Previously excluded models cannot reenter; if Transformer is excluded,
its primary estimands stay unavailable rather than promoting LSTM. Four joblib workers (one torch
thread each) bound resource use without changing research parameters. Optional-model control tests
retain raw failures and test the exclusion gate; they are not skipped/xfail. The final gate requires
the last-day baselines and a surviving sequence model. MLP-flat diagnosis uses its single mandated
overfit fit, avoiding a duplicate fit. Preserve the incoming stale M0 handover in
docs/plans/T06-v011-incoming-handover.md and reconcile HANDOVER from committed history/chat, as the
human explicitly requested. Rationale: docs/COURSE_CONCEPTS.md concepts 2, 4–6 and AGENTS R10.
The too-good-to-be-true OOS threshold concerns real research OOS, as already required by the
synthetic positives' predefined >0.5 success threshold; this clarification does not change that
threshold or authorize selecting real OOS results.

v0.11 T06 verification: one full file run, **12 tests passed in 1451.85 s**, with raw failed-model
outcomes retained by the exclusion tests/gate. MLP-flat has exact vertex share 1.0 (30/30) and all
30 end-of-training projection Jacobian ranks 0, confirming the dead projection region for this fit.
LSTM fails overfit (loss -0.004177698780949755 versus static -0.004177423331876596) and sequence
(ties MLP at -0.000024052067797042387), so it is excluded without repair or retry. Its noise mean
-0.1042242811100175, SE 0.07969408262740277, passes one-sided. Transformer sequence reproduces
+2.084977977774355. Linear noise reproduces the retained overfitting-cost finding exactly. Admitted
models: Linear, MLP, Transformer, Linear-flat; exclusions: MLP-flat and LSTM. Full raw evidence and
source/config provenance: results/controls/t06.json. YAML/Appendix exclusions are updated mechanically
after this report. T07 may calibrate only the four admitted models; no real OOS data was used.

**D-033 · 2026-11-20 · Accepted · [auto] T07 timing, checkpoint and resume mechanics.**
Decided before any OOS data and before the numerical validation grid. Static anchor fits the same
complete-sequence dev-train decisions as the controllers; normalization uses complete daily rows
through train end. Validation loss uses exact turnover; only gradient training uses smoothing, as
already specified. Checkpoint eval/no-grad preserves optimizer state and RNG; separate-prefix tests
verify exact equivalence. Immutable per-trajectory JSON records permit matching-input/config/source/
Torch-version resume after interruption and refuse changed provenance or overwrite. Every registered
seed/checkpoint is retained. These implement v0.11; no grid, metric, seed or timing parameter changes.
Rationale: docs/COURSE_CONCEPTS.md concepts 2, 4–6 and AGENTS R10.

**D-034 · 2026-11-20 · Accepted · Human amendment: CPU worker count and independence.**
CPU only, float64, one torch thread per joblib process. Requested N=11 unless total RAM is below
16 GB, then N=6. This Windows host reports 16,780,496,896 usable physical bytes (15.628 GiB) and
16 GiB installed. [auto] Conservatively interpret the memory threshold in Windows binary units
against usable physical RAM, initially N=6. The human then requested 8/10 if safe: measured
517-520 MiB peak working set per worker, with 5.745 GiB free RAM. Choose **N=8** with more memory
reserve than 10; measure larger walk-forward folds before launching the full pool. Record actual worker count,
thread count, dtype and device in each new run manifest/evidence archive. Results must not depend
on worker count; T09's synthetic mini walk-forward must compare one and two workers bit for bit.
GPU rejected: consumer-GPU float64 is slow, this small workload has launch overhead, and CUDA
determinism would break the CPU reproducibility contract. This is an execution amendment only;
no model, objective, data split, seed or search-grid changes.

At the request, T07 calibration was active with 70/72 trajectories saved. Existing records are
individual exclusive JSON files, but not atomic publications; the strict resume signature includes
the full configuration (including n_jobs) and source. Following the human's explicit unsafe-resume
fallback, leave this run on four workers until completion rather than interrupt it, alter saved
evidence or weaken provenance. All following jobs use N=8. Verify a saved cheap Linear trajectory
under the new setup for exact numerical equality, without overwriting or selecting another result.

**D-035 · 2026-11-20 · Accepted · Human follow-up: maximize CPU workers within RAM.**
Supersedes D-034's fixed eight for future pools. Before the final T08 freeze commit/tag and any real
OOS evaluation, the human requested maximizing worker count by available RAM. Use a ceiling of 11,
one torch thread, CPU/float64. [auto] Reserve 1 GiB for the system, budget measured worker peak plus
25% headroom, choose the largest fitting integer pool, and record the full memory plan. Measured
reference peak is 520 MiB for 246 training rows; conservatively model 256 MiB process overhead plus
the remaining allocation proportional to fold rows. Re-measure larger real-fold peaks in T09 and
reduce the pool if needed; never change research settings. Insufficient RAM for even one budgeted
worker raises a clear resource error rather than launching an unsafe pool. The operational ceiling
is recorded before final freeze/lock publication. The original calibration (four) and successful
T07 controls (eight) remain immutable and are not repeated to seek admission. Unit tests require
the maximal pool under a supplied memory budget and bitwise worker-count independence; T09 also
tests full synthetic mini-walk-forward equivalence.

**D-036 · 2026-11-20 · Accepted · Protocol frozen v1.0 (T08).**
Before any real OOS evaluation, mechanically copy lambda .5 and loss-selected training values:
Linear lr .01/wd .01/100 epochs; MLP .01/.01/1000; Transformer .001/.0001/1000;
Linear-flat .001/.0001/100. Exclusions remain MLP-flat (overfit) and LSTM (overfit/sequence).
Selections: results/calibration/{lambda.json,epochs.json}; T07 calibrated gate passed once
(12 tests/365.91 s), all raw outcomes in results/controls/t07.json. No runner-up or failed-model
repair. D-035's operational RAM ceiling/rule was recorded before final publication. Raw-byte
SHA256: f185880f943fedd5fd583e6ded6407b745af73a7ac963a1000f7b790615133f9; tag protocol-freeze.
From this commit no protocol/YAML/lock edits are allowed.

Full T08 suite: 193 passed/393.73 s; fast 161 passed/16.38 s; format/lint/strict mypy pass.
The required full suite repeated already successful selected settings as freeze verification,
not to seek admission; results/controls/t08.json records full-suite wall scope and nine workers.
Every raw metric is bit-identical to T07's eight-worker result. Draft/global-default unit fixtures
were adapted to explicit draft/selected-optimizer contracts; frozen core judges unchanged.

**D-037 · 2026-11-20 · Accepted · [auto] Immutable walk-forward publication and timing.**
T09 publishes complete seed/fold arrays and JSON by atomic exclusive hard link from a sibling
cache staging directory, never overwriting a result. Resume verifies clean source SHA, frozen
protocol hash, full data hash and exact effective configuration, skips completed seeds/folds,
and checks repeated metadata/arrays for equality. The immutable launch manifest records the first
actual pool and references subsequent per-fold worker/memory records. Its wall time is explicitly
pending until immutable per-command/fold timing records and completion.json exist; final completion
reports actual command/preparation plus stitching time rather than modifying the launch manifest.
This reconciles R8's immutable artifacts with a run assembled by multiple CLI commands. Test folds
are assigned by execution year, including late-December holdings whose exit is in the following
year. Stitch all targets first, then simulate once; never restart turnover at fold boundaries.
Synthetic CLI mode explicitly records its three-fold/two-seed/two-epoch fixture design and cannot
be confused with a real run. No frozen research file is changed.

**D-038 · 2026-11-20 · Accepted · Initial synthetic mini golden (T09).**
Create tests/golden/mini_metrics.json once via the explicit --update-golden option. Deterministic
synthetic seed 713 and the documented mini design generate 20 policy paths; retain mean/std weekly
net return, final wealth and mean turnover from the single simulator. Compare absolute 1e-9,
never loosen tolerance; changes require a new decision and explicit flag. The same complete mini
must have bit-identical allocations with one/two workers, including ensemble arithmetic and
immutable partial/full resume. This records synthetic accounting, never a favorable real result.

**D-039 · 2026-11-20 · Accepted · [auto] Runtime extrapolation before real timing.**
Before T09's scratch fold, fix the resource-only extrapolation: all-seed mean time per model,
scale with purged training-row count, schedule the registered model/seed order on RAM-bounded
worker slots. Scale measured per-worker memory above 256 MiB process overhead with rows, bounded
below by D-035's profile estimate. Use no more available RAM than the measured first-fold budget.
Scale non-worker overhead with rows, add measured preparation time per command and a 25% timing
margin. Sum all 14 fold estimates; >8 hours is AGENTS hard stop 6. No OOS returns, Sharpe, seed
performance or alternative setting enters the estimate. Record actual peak memory and per-fold
worker budgets; the estimate may stop the study, never change its frozen training design.

T09 verification: clean source 3894da2, scratch run 20261120T181513865292Z_3894da2, one real
fold completed in 1694.1814065 s using three RAM-bounded workers. All 40 seed timing/peak records
and launch/command metadata are archived in results/runtime_probe.json. The single predefined
extrapolation is 35.24090156 h, exceeding eight hours; hard stop 6 honored, T10-T13 unstarted.
results/runtime_estimate.json preserves the full expanding-row/resource table. No OOS metric or
alternative research setting was inspected/selected; the frozen protocol is unchanged.

**D-040 · 2026-11-20 · Accepted · [human] T09 hard stop 6 resolved for T10 only.**
The human lifts the eight-hour execution limit for T10 and authorizes a full walk-forward over
multiple human-launched sessions on this machine. T09 is done: implementation/mini acceptance
passed, and its runtime stop was correctly raised, then explicitly resolved by the human.
The 35.24090156-hour estimate was RAM-bound at 3.616 GiB free, not a reason to change research.
CPU, float64, one torch thread per worker and the frozen RAM rule remain: ceiling eleven,
one GiB system reserve and 25% per-worker headroom. Apply the existing T09 measured-peak/row
estimator to live free RAM at each T10 fold start. No GPU, float32, reduced seeds/epochs/folds,
new probe, calibration, model change, frozen protocol/YAML/lock edit or frozen-test change.

Execution-only implementation: `aatc t10` creates the sole production run or resumes its same
run_id; a process-held lock prevents concurrent sessions and releases automatically on exit.
Complete seed/fold files remain exclusively and atomically published. Ignore abandoned staging
files; redo unfinished jobs, verify hashes and skip completed outputs. Record immutable per-session
start/end/host/RAM and per-fold worker plans. For an uncatchable crash, recovery records the
detection time and an explicitly unknown end time, never inventing a wall duration. Progress is
printed and appended as UTF-8 under results/cache/. The ASCII PowerShell launcher holds only a
temporary sleep-inhibition request, restores it in finally and requires Enter below 6 GiB free.

Counterfactual 4/6/8/10/12-GiB estimates reuse runtime_probe.json and runtime_estimate.json with
the original estimator. Only its hypothetical launch/free-RAM budget changes; original measured
workers, seed times, peak, training rows, non-worker overhead and 25% time margin are retained.
Each scenario assumes that RAM remains available at every fold start. Original evidence is
unchanged, and the human authorization supersedes D-039's initial-RAM cap for these T10 resource
scenarios only. Actual execution still samples live RAM each fold.

Immediately after fold 2013, before any 2014 fit, compare every model/seed allocation's dtype,
shape and raw C-order bytes with scratch run 20261120T181513865292Z_3894da2. Record SHA256 of
the raw arrays and stop clearly on any mismatch; compute no performance metric for this check.
The agent prepares/tests/commits/pushes the launcher and then stops without launching real T10.
Only after the human says "T10 finished" may the agent verify all fold/model/seed/hash coverage
and the 2013 check, record run_id, mark T10 done/tag m5 and resume T11-T13 autopilot.

**D-041 · 2026-11-20 · Accepted · [human] T10 status and process-lifetime additions.**
The human requests a read-only ASCII/PowerShell 5.1 status script, explicit single-instance/stale
lock handling and whole-worker-tree cleanup on Ctrl+C/window close. Execution only; no frozen
research file or numerical training behavior changes. `t10_status.ps1` reads validated overall/
per-fold counts, active OS leases/PID creation identity, known session duration and saved-measurement
ETA; it does not create or clear state. Uncatchable crash time remains explicitly unknown.

The Windows supervisor holds a non-inheritable kill-on-close Job Object. Create the controller
suspended, assign it before resuming, and prohibit breakaway; every descendant, including loky
resource trackers, belongs to the job. Ctrl+C/Break, console close and the explicit -Stop kernel
event terminate that job. If the supervisor is killed without a Python finally, Windows closes
its sole job handle and kills the descendants. Remaining counts/resume instructions are printed;
the console-close callback also copies its message to ignored cache before the window disappears.
A forcibly killed process cannot print; the read-only status command supplies the next check.

A separate OS-held launcher lease prevents concurrent supervisors; the original controller lease
remains authoritative for direct CLI starts. Persistent lease files are never deleted (avoids a
two-inode race). Only a new lease owner may replace stale launcher metadata, after checking host,
PID and OS creation time and refusing an active controller or live prior owner. A reused PID is
neither trusted nor killed. -Stop signals the validated owner's random kernel event, never a PID
from stale metadata. Log/cache/session records remain execution metadata; immutable run arrays
are retained for same-run resume. Real T10 remains human-launched after these additions are tested,
committed and pushed; T11 still waits for "T10 finished" and completeness/reproducibility checks.

**D-042 · 2026-11-22 · Accepted · [auto] Evaluation arithmetic where unspecified.**
Recorded before inspecting OOS performance. Use sample variance/std (ddof=1), matching training;
CAGR uses actual calendar span (365.25 days/year), IRX uses the explicit protocol 365-day exponent.
Sortino uses mean excess return over RMS of negative excess returns over all weeks, annualized
by sqrt(52); drawdown includes initial wealth 1. Total costs means sum of proportional weekly cost
fractions, not a counterfactual terminal-wealth attribution. Exposures are mean target asset weights;
allocation std is sample std. Report ensemble and individual-seed exact vertices separately.
Bootstrap resamples rf with the paired returns; it never creates artificial calendar intervals.
Placebo begins each fold with a draw from its stated stationary Gaussian distribution, resets the
AR process at folds, and retains continuous portfolio drift across them. Percentile is the empirical
weak CDF (fraction of null deltas <= observed, times 100); both primary percentiles and every
saved OOS policy's delta Sharpe vs static are subject to hard stop 4. These are accounting and
conservative reporting choices, not research-parameter changes. No frozen document is edited.

**D-043 · 2026-11-22 · Accepted · [auto] Isolate synthetic calibration test RAM.**
The T11 fast suite exposed an existing synthetic calibration-writer test reading live desktop RAM;
with only 1,101,455,360 bytes free it correctly could not budget one production worker. Supply a
fixed synthetic RAM budget in this non-frozen unit test, as T10 fixtures already do. The worker
capacity/resource-error tests remain in place. No production resource rule, research setting,
acceptance threshold or frozen test is changed; real calibration is never repeated.

**D-044 · 2026-11-22 · Accepted · [auto] Registered weekday and case-study mechanics.**
Reuse Friday outputs without any repeated fit. For Monday–Thursday, retain the same complete-feature
availability rule as primary, fit static only on purged historical exits for each execution-year
fold, keep all weekday observations and use the fixed annualization 52 and actual-day IRX. Monday
holidays can skip decisions and lengthen holdings under the frozen schedule; counts are reported,
not equalized or selected. Report execution-year subset metrics from the full continuous path,
including the actual turnover at the first observation of each year. The fixed 2022 case similarly
uses execution-year membership. B-to-A summaries give first/last targets and all weekly move counts,
without choosing a favorable subperiod; case plots place realized wealth at exits. This implements
the required sensitivities and does not change the frozen protocol or use OOS data for tuning.

**D-045 · 2026-11-22 · Accepted · [auto] Fix order-dependent test logging configuration.**
The first T13 full suite passed all controls, numerical resume/byte/hash checks and core coverage,
but two non-frozen interruption tests failed only when asserting INFO text in their cache log.
They assigned logger.level directly, leaving isEnabledFor's cached result from preceding tests.
Use caplog.set_level (the logging API), explicitly warm the disabled INFO cache first and keep
the existing file-content assertion. No production code or numerical output changes. Preserve
the first full-run control archive (238 passed, 2 failed, 745.56 s), rerun the order-dependent
subset and then the required complete suite. This repairs test isolation without weakening a judge
or retrying a control to reinstate an excluded model; exclusions remain frozen.

**D-046 · 2026-11-22 · Accepted · [auto] Final artifact line-ending portability.**
The final packaging audit found five generated T11 CSVs using pandas' Windows CRLF default,
while Git correctly committed LF under the unchanged .gitattributes. Raw working-copy hashes
would therefore fail in a fresh checkout. Explicitly emit LF CSVs, assert LF in the synthetic
writer regression, and normalize generated final text to LF before publishing its raw-byte
inventory. Existing CSV content is byte-identical to Git after newline normalization; no number
or research result is recalculated. Immutable raw-run artifacts and their raw-byte hashes remain
unchanged. This is artifact packaging, not a new statistical convention or weaker hash check.

**D-047 · 2026-11-22 · Accepted · [human] v1.1 final polish.**
The human authorizes five ordered stages: saved-Friday-path exploratory analyses, paper-style
report and offline exports, expanded LLM disclosure, a presentation kit without slides, and an
offline fresh-clone reproduction check plus README polish. All additions are labeled
"Post-hoc exploratory (not pre-registered)". Preserve the frozen design, primary estimands,
stored results, existing final artifacts and v1.0 tag. No research training, new learned-model
fits, tuning or T10 execution. New computations belong in new modules/scripts with hand-checked
tests. Run quality gates, commit and push after each stage; finish with v1.1. Record any hard
stop, skip that stage and continue independent stages. Human tasks remain explicitly identified.

**D-048 · 2026-11-22 · Accepted · [auto] Append-only polish and operational scope.**
Preserve every v1.0 final-artifact byte and existing numerical source module. New derived files
live under results/final/posthoc/; supplemental inventories cover additions without replacing the
original inventory. Update its non-frozen coverage test to require both inventories while retaining
every original digest assertion. The explicitly requested notebook, README and living documentation
may change; the original final documentation snapshots remain intact. Git pushes are the explicit
exception to the task's network restriction; the fresh clone is local and uv installation offline.
Required fast-suite synthetic fixture exercises are software verification, not new research fits;
do not run slow training controls or any research fitting command. Strict mypy also covers new
analysis modules. Descriptive intensity ranks are not the registered performance-placebo
percentiles governed by hard stop 4; retain and report both without changing its performance gate.
Newey-West uses Bartlett weights through lag eight and the uncorrected sandwich (no small-sample
multiplier); annualize intercept and its SE by 52, leaving slope and its SE unchanged. Fold-mean
targets use all that fold's saved OOS allocations and continuous stitched turnover, never a fit.
Training anchor diagnostics replay the saved constant anchor on its original purged training
decisions, with initial turnover zero; OOS diagnostics retain continuous-path turnover. Weekly
case move counts compare adjacent observations within the case year, matching the existing summary.

**D-049 · 2026-11-22 · Note · [auto] Duplicate D-018 identifier.**
The second D-018 is a duplicate number inherited from the kit merge. Both entries are retained
verbatim; references should identify the entry by its title as well as its number. Neither entry
is deleted or renumbered. For the new report, numerical prose is generated from artifact selectors
and checked against a claim registry. Existing v1.0 tables and documentation snapshots remain
available verbatim in the appendix. The report is a post-hoc editorial revision, and distinguishes
registered results from every new exploratory analysis. No installed offline PDF tool was found
(pandoc/TeX/browser on PATH, nbconvert/playwright/reportlab unavailable); supply standalone HTML
with embedded images and browser print-to-PDF instructions, without installing software.

**D-050 · 2026-11-22 · Accepted · [auto] Supplementary release portability.**
Stage 4's Git publication revealed Windows CRLF in newly generated SVGs, while checkout preserves
LF. Normalize only these new presentation SVGs before hashing; assert LF and compare working
bytes with committed bytes. No original result or final artifact changes. Extend report-only
verification to the separate post-hoc and presentation inventories. Disable notebook execution
timing metadata and remove old timing metadata: wall-clock cell metadata is not research evidence
and otherwise causes meaningless byte changes on report-only execution. Historical T10 timing
remains untouched. A fresh local clone uses the parent repository's existing uv cache by explicit
cache path, without copying caches, external downloads or access to raw runs. Record the tested
source commit and command outcomes, then remove only the validated .repro_check child directory.
