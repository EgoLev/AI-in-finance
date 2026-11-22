# Study 2 decisions

This separate log preserves the Study 1 v1.1 documentation and export hashes.

**D-052 · 2026-11-22 · Accepted · [human] Revised A1 stage 1.**
Revise the unfrozen ladder to A1a/A1b/A1c. A1b uses a pooled one-layer hidden-32 LSTM
volatility forecaster, with EWMA/HAR benchmarks and a pre-freeze synthetic-control HAR fallback.
Acquire French daily market/49-industry data and additional ETFs in separate hashed snapshots.
Audit then reclassify EFA/EEM as primary A1c data; replace their confirmation role with sealed
EWJ/EWU/EWC, changing sleeve C only. Add capped multi-horizon momentum/inverse-volatility breadth
in A1c. Freeze the whole design together; A1c is conditional on A1a/A1b freeze and launch by
2026-11-28. Estimate all controller/forecaster/confirmation runtimes; confirmation may use Linear
and Transformer seeds 0–4 based solely on runtime. Include the specified exclusions and leakage
guards. No training, test-period statistics, freeze or confirmation unseal now. Commit/push
study2 and stop for human review. This supersedes the earlier HAR-primary/E1/E2 design and the
sealed-folder instructions for EFA/EEM only, after the required audit.

Identifier note: the earlier stage used D-052 [auto] below. It is retained as a historical duplicate
number, not silently renumbered. D-052 [human], titled "Revised A1 stage 1", is authoritative.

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

**D-052 · 2026-11-22 · Historical duplicate · [auto] Conservative stage boundaries.**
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

**D-056 · 2026-11-22 · Draft · [auto] Revised causal forecasts and review defaults.**
D-052 [human] supersedes the historical E1/E2 design and HAR-primary choices above. Keep original
35 feature columns/legacy shadows even for A1c; append nine risk forecasts plus VIX (45 inputs).
Only K sleeve C changes; A/B still contain SPY/EFA/EEM, and risk features remain the nine primary
ETFs. This is a limited transfer test, not wholesale universe replacement. Each annual forecaster
fits from scratch, with next-five labels settled before the forecast year. Historical policy-training
features require annual prefix cross-fitting too; full-fold in-sample predictions would leak labels.
Hash-keyed causal prediction caching requires cold equivalence and never warm-starts fitted state.
Propose the five returns-only features, numerical floor, forecaster optimizer/checkpoint recipe,
nonlinear GJR-GARCH control and QLIKE/DM/Holm48 definitions written in the draft; none was trained
or chosen empirically. New A1c cap/scale/volatility-window values remain null pending the explicit
27-point dev-only equal-anchor loss rule; human horizons and inherited 21-day month are fixed.
This additional dev selection and the limited long-only TSMOM adaptation need human review.
For A1c's synthetic risk control, replicate the three independent risky streams into three
three-asset baskets, retaining four controller outputs and the original three-stream risk
problem; do not accidentally test ten outputs or dilute variance through nine independent streams.
Primary A1b remains unchanged; add exactly A1c–A1b and A1c–anchor to secondary Holm26. K uses a
separate six-endpoint family/support rule, pending approval. Do not imply simultaneous CI coverage.

**D-057 · 2026-11-22 · Completed · [auto] Data reclassification and acquisition scope.**
Before moving EFA/EEM, inspect both prior branch commits, original acquisition/seal code, tests,
runtime metadata and absent freeze/unseal receipts. Record hashes/source provenance in
reclassification.json, then move unchanged opaque bytes with validated repository containment.
Evidence supports prior metadata-only handling; do not claim proof against unlogged external
access. Keep historical sealed manifest/policy. Acquire breadth ETFs and K separately; K remains
unopened after serialization/hash/count/date metadata. Parse official French first/value-weighted
daily block, verify schema, percent conversion and sentinel replacement with hand tests, preserve
ZIP hashes. Missing-code counts are requested data-format checks, not economic test statistics.
French vintage starts 1926 and ends September 2026; missing industries are not filled. DBC's later
inception requires full warmup; no calendar selection or performance was inspected. Current-vintage
revisions remain an explicit limitation. No external literature review or outside download was used.

**D-058 · 2026-11-22 · Draft · [auto] Resource estimates and permitted K reduction.**
Keep earlier timing/RAM scaling, adding a conservative portfolio-asset ratio for ten/eleven-asset
simulation. Estimate LSTM from Transformer example-epoch time times explicit forward MAC ratio,
five/ten/thirty epochs and recurrent-kernel factors .5/1/4, serial one-thread CPU. These factors are
scenarios, not measured bounds. Count only French dates and metadata-derived ETF weekdays;
overcount missing windows. Include 22 annual fits or 217 repeated cold prefixes per variant,
14 real-fold subtotal, and separate K forecast recomputation/cache options. The intermediate
ten-epoch case is an illustration, not a selected forecaster setting. No new fit or timing probe.
Full three-market K controllers exceed ten hours; D-052 explicitly permits the runtime-only choice
Linear+Transformer/seeds0–4, which is recorded now, before freeze. No primary reduction, HAR choice
from runtime or other execution option is selected. Eight-hour execution stop still needs human
resolution. Deadline means local end of 2026-11-28 with genuine A1a/A1b launch receipts. Miss it:
A1c/K remain registered but unexecuted. Controls/dev calibration cost remains excluded/unmeasured.

**D-059 · 2026-11-22 · [auto] Fast-suite fixture cost.**
The first complete revision suite passed all 256 tests but took 78.53 seconds, exceeding the
repository's 60-second fast-suite target. Consolidate the new seal tampering cases into one
temporary real Git freeze, restoring every synthetic proof/file byte before each fault. Keep
all eight fault cases and no-decoder assertions, including changed-other-market and unexecuted
A1c. No Study 1/frozen test changes, skips, relaxed assertions or production caching. Rerun and
record the final timing; fewer collected tests reflects grouped cases, not removed coverage.
The grouped run passed 249 tests in 70.50 seconds; duration profiling showed legacy tensor/worker
tests dominated remaining cost. Apply process-local OMP_NUM_THREADS=1 and MKL_NUM_THREADS=1
before the final pytest process, matching the study's one-thread CPU convention. This changes
no global setting, frozen test, numerical implementation, tolerance or dataset. Record its
actual duration rather than implying either earlier run met the target.
Final process-local-thread run: all 249 passed in 71.71 seconds. The one-thread session fixture
already sets torch threads, so these environment overrides did not improve the suite. The
60-second timing target remains unmet on this host; report that limitation explicitly, without
changing Study 1 tests/numerics, disabling coverage or claiming a performance pass. All required
assertions and command exit checks passed. Human review is the authorized end of stage 1.
