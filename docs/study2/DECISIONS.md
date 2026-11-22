# Study 2 decisions

This separate log preserves the Study 1 v1.1 documentation and export hashes.

**D-051 · 2026-11-22 · Accepted · [human] A1 stage 1 only.**
Create branch study2 from Study 1 v1.1. Draft the A1 protocol and S00–S10 plan, acquire a separate
hashed VIX snapshot and sealed EFA/EEM acquisition, estimate runtime from saved T09/T10 timing
metadata, and enforce leakage boundaries with tests. No research training, calibration, new
walk-forward, test-period performance statistics, freeze or unseal in this stage. Commit/push
study2, then stop for human review. Preserve Study 1 protocol, results, tests, numerical behavior
and tags. A1a changes only the anchor to equal sleeve weights; primary A1b additionally adds
causal HAR risk forecasts, decision-known VIX and a SHY sleeve. Explicit design leakage disclosure
and sealed confirmation are mandatory. This instruction overrides the historical main-only and
autopilot-through-completion rules for this separate, unfrozen study. Network acquisition and
branch push are explicitly authorized. No access to Study 1 fitted objects in Study 2 computation.

**D-052 · 2026-11-22 · Draft · [auto] Conservative stage boundaries.**
Keep Study 2 code/data/docs/tests in new paths; append no Study 1 decision/disclosure file because
its export inventory fixes those bytes. Reuse source/configuration, not learned state. The offline
runtime estimator may read the explicitly requested committed runtime_probe/runtime_estimate and
T10 manifest-summary timing metadata, outside the prohibited raw-run/final paths; it selects no
research setting. Any A-versus-A1 final-table reader is confined to a later, explicit comparison
entry point, absent in stage 1. Download staging may handle vendor frames once to serialize and
record hashes, counts and date bounds; sealed acquisition performs no descriptive/value analysis.
After sealing, production read APIs deny access before a verified freeze plus explicit unseal.
Hashing reads opaque bytes, not observations. A software seal is an auditable access boundary,
not protection against a human deliberately bypassing it through the filesystem.
Required legacy fast-suite synthetic tests are software verification, not new Study 2 training;
do not run slow learned-model control/training suites. Future trained-parameter poisoning checks
are mandatory before freeze; stage 1 may test only synthetic preprocessing/initialization guards.

**D-053 · 2026-11-22 · Draft · [auto] Fully stated mechanics, no outcome selection.**
Daily-only data cannot supply intraday realized variance. Propose squared close-to-close log-total
returns as the HAR variance proxy, fixed daily/weekly/monthly windows 1/5/22 and next-five-session
variance target, OLS with intercept and nonnegative forecasts, followed by the inherited normalizer.
Historical training forecasts use only settled-label expanding prefixes; test forecasts freeze
full-training coefficients. This is a conservative written design choice, not an OOS comparison.
Human review must approve the proxy terminology and target before continuation. At a uniform anchor
with epsilon one the residual algebra reduces to softmax; projection-boundary saturation is removed
but numerical/logit saturation remains possible. Preserve the lambda rule through a fresh diagnostic
static fit; a fixed-anchor-volatility rule would tie at every lambda and be meaningless. Diagnostic
static fits are also retained freshly for the inherited ladder/suspicious-result guard, never as
controller anchors. Cross-variant CEQ uses A1b's common frozen lambda on both paths, avoiding a
comparison of different utilities. E1/E2 inherit it unchanged. The draft lists exactly eleven
secondary pairs/two endpoints (Holm 22), and proposes a separate four-endpoint confirmation family
with an explicitly conservative support criterion. All these details remain draft, requiring review.
The additional risk control isolates the bundled information/action capability, not risk-feature
causality alone; daily generation details must be approved/hand-tested before any control training.

**D-054 · 2026-11-22 · Draft · [auto] Resource-only dimensional extrapolation.**
Use saved T09 model/seed time means and training-row metadata, plus T10 RAM/session metadata only.
No fitted object or final result table is read. Scale work by the maximum input/output/parameter
ratio and memory above the measured process base by the worst ratio; preserve RAM reserves,
worker ceiling, recorded job ordering and 25% time margin. Include both Study 1's selected-epoch
assumption and the all-upper-grid assumption, neither an A1 setting selection; add a disclosed,
unmeasured one-minute preparation allowance per A1b fold. Show several constant-RAM cases, current
RAM and historical T10 RAM, with explicit uncertainty. These are planning heuristics, not measured
bounds. The inherited eight-hour stop is not lifted; the human's ~ten-hour request is a planning
trigger for listing options. Multi-night execution needs explicit new authorization; fewer epochs
would be a pre-freeze design amendment. No option is chosen and no new timing/training probe runs.

**D-055 · 2026-11-22 · [auto] Windows temporary Git fixture cleanup.**
The first synthetic seal tests passed; their second run exposed Git's read-only object files
preventing the inherited tmp_path fixture from removing those new temporary repositories.
Mark only files in the new test's own temporary .git writable after its synthetic commit; do not
change the shared fixture, any Study 1 test or the real repository .git. Restore writable flags on
the already-created, containment-checked Study 2 fixture directories before rerunning. No acceptance
assertion, seal requirement or research input changes.
