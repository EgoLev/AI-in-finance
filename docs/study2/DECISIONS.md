# Study 2 decisions

This separate log preserves the Study 1 v1.1 documentation and export hashes.

**D-077 · 2026-11-23 · [auto] Post-hoc results recorded; Michaud not executed; test relocation.**
2A and 2B were run exactly as fixed in D-076 and are reported in docs/study2/POSTHOC.md under the
heading "Post-hoc exploratory (not pre-registered)". The Michaud sub-task stopped by the D-076 time
rule: the timed projection (largest-fold rate about 22 s per fit_static, 7,000 fits; first run
7 workers about 6.1 h, rerun 8 workers about 5.5 h, row-scaled 3.7 h; an order-of-magnitude
estimate with opposite-signed assumptions, not a bound) is far above the one-hour limit, so no resample was fitted, the count 500 was not
reduced, and no Michaud number exists; running it would require a separate human decision. The
evaluation and post-hoc tests were first placed under new tests/study2_eval and tests/study2_posthoc;
the existing Study 1 preservation test (tests/study2/test_feasibility_and_preservation.py) requires
tests/ outside tests/study2 to equal v1.1, so they were moved to tests/study2/test_s2*.py (the
preservation test is unchanged). The D-075 integrity snapshot predates this move.

**D-076 · 2026-11-23 · [auto] Post-hoc exploratory (not pre-registered): fixed design BEFORE compute.**
Under the human final-phase instruction, two course-motivated post-hoc analyses, no training, are
fixed here before any such number exists; full specification in docs/plans/study2-posthoc.md.
2A: volatility-managed SPY from the saved daily real-data EWMA/HAR-RV/LSTM five-session variance
forecasts, one rule only (annualized vol sqrt(F*252/5); equity weight min(1, 0.10/vol), rest SHY),
Friday decisions at the existing decision dates, next-open execution, 5 bp, shared simulator;
metrics vs SPY and 60/40, HAC lag-8 regression on SPY excess returns, and (human addition) the mean
equity weight and the share of weeks at the 100% cap, descriptive. 2B: expanding-fold training-only
robust anchors over sleeves A/B/C: Ledoit-Wolf min-variance, Michaud resampled (500 stationary-
bootstrap resamples, block 8, seed 12345 per fold, frozen fit_static at lambda 0.5; the count is
fixed and never reduced; if the timed projection exceeds about 1 hour the Michaud sub-task stops and
reports the estimate), inverse-volatility and 1/N, versus Study 1's fitted static mix. All
inference is descriptive, unadjusted, labelled post-hoc, kept in separate files
(results/study2/posthoc/, docs/study2/POSTHOC.md); no variant may be added after seeing results.
Also: docs/governance/agentic-research.md is a documentation draft from repository evidence only.
The push guard (cc-setup push.py) requires both *.key and *.pem ignore patterns; the human
authorized only *.key, so *.pem is not added by the agent and the push waits for the human.

**D-075 · 2026-11-23 · [auto] Registered Study 2 evaluation, executed from saved paths only.**
Executed under the human final-phase instruction (hard-stop and labeling rules unchanged). New
decision numbers continue after D-074. Evaluation code lives in scripts/study2_eval/ (outside
frozen src/, the D-073 pattern), imports only unchanged frozen metric/bootstrap/placebo/Holm/DM
functions and reads only hash-verified saved outputs; no training, no new sealed data. Holm-26 is
applied exactly as D-066/D-068 state: only slot 2 (A1a Transformer minus the matched Study 1
seeds 0-4 ensemble, recomputed from saved allocations) is inferential, the other 24 endpoint
slots are p=1, the ladder, passive and 10-seed comparisons are descriptive. K uses its separate
two-endpoint Holm family; the section 9 "all three markets" support wording is read as the one
market actually run. Every A1a number carries the D-067 release label; every K number states
the D-072 EWC substitution. An independent numpy-only recomputation reproduces the registered
artifacts (max difference 2.4e-17). Integrity audit disclosures: forecaster manifest dirty flag
and post-freeze changes under tests/study2 (D-070/D-071/D-073/D-074 tests; test_seal.py per D-074).
Results: docs/study2/RESULTS.md; artifacts results/study2/evaluation/. Tag study2-results is
created on the commit that includes the Codex Phase 1 review fixes (docs/review/codex-phase1.md;
a tag is never moved); no frozen file or tag is altered.

**D-074 · 2026-11-23 · [auto] Eligibility receipts and explicit confirmation I/O binding.**
Under D-072 [human], candidate decoding follows a durable per-market eligibility-only receipt
after freeze/released A1a and the recorded human decision. Check EWU once, then EWC only after
a failed EWU verdict; preserve every verdict and original EWJ failure/unseal. Reuse the exact
c4db684 launcher verify_frames and inherited checks, retaining only pass/fail and corporate
actions. Internal TR computations required by those integrity checks are not retained or
reported as return/performance statistics. No market is selected from their numeric values.
EWC is the first eligible candidate. Frozen code hardcodes the confirmation input slot as EWJ;
do not edit it. An explicit new I/O binding maps only that legacy C slot to approved EWC,
leaving primary SPY context/A/B, all fitting/numerics/simulator/gates and the original Windows
supervisor untouched. Two I/O references get the receipt-guarded reader, with the same binding
installed in spawned workers. The original runner's pool uses only that worker initializer.
Every planned unit (including independent first-fold references) records actual ticker/asset
order, legacy slot and binding/selection/launcher hashes; its existing signature pins these
for resume. The pinned launcher path now requires --ticker, with source hashes recorded in
selection.json. EWJ is rejected without a decoder; neither failed market is checked again.
Only the supervisor's controller entry points to the binding; its process-tree, stop/resume,
RAM-worker and sleep behavior are unchanged. This is preparation, not a K launch. The old
freeze/tag/thresholds and existing EWJ unseal receipt remain unchanged; no new data is acquired.
The non-frozen live seal-access test now follows the human-created valid EWJ receipt: its
decoder is mocked, and EWJ must pass all original proofs while the frozen reader must still
deny EWU/EWC. Existing absent/forged/premature/tampered receipt tests remain unchanged.

**D-072 · 2026-11-23 · Accepted · [human] K substitution by data eligibility only.**
Recorded before any EWU/EWC observation is read. EWJ's acquired Stock Splits column contains
2016-11-07 ratio 0.25 (1-for-4 reverse split), and the failed inherited gate is genuine.
The launcher correctly aliases the EWJ frame as SPY for validation; no wrong-column/ticker
defect was found. EWJ is ineligible, its failure/unseal evidence and data stay unchanged, and
it is never retried. Explicitly open EWU and run exactly the inherited checks, recording only
pass/fail and corporate-action evidence; if it fails, open/check EWC. Select the first eligible
market in that order, without return/performance statistics or any research tuning. If both
fail, report K as registered but not executable. Any eligible K retains the A1a design,
Linear/Transformer and seeds 0-4; prepare only the pinned study2_launch_K.py path with an
explicit recorded ticker. Do not launch K. No data repair, split handling, relaxed check,
frozen protocol/config/source/tag edit, A1a evaluation or optional forecast task is authorized.
Exact human instruction: evidence/K-D072-human.json. This requested human number coexists
with the earlier D-072 [auto] worker-handoff entry; neither is deleted or renumbered.

**D-067 release · 2026-11-23 · Accepted · [human] Release A1a after the passed checks.**
The human reviewed checks (a) and (b): all 14 folds and 140 trained states passed, along with
the causal input checks. Explicitly release withheld A1a under the exact label
"hard stop 4 triggered; pre-registered leak checks passed; released under D-067", and publish
the existing check (c) with it. Publish stitched paths and the primary completion receipt;
archive the original raw run and BLOCKED evidence without modifying or deleting either.
No A1a evaluation, new inference, unseal or K launch is authorized. Commit/push study2 and stop.
The exact human text and diagnostic hash are recorded in
evidence/a1a-D067-release-authorization.json. Earlier withholding entries remain historical.

**D-073 · 2026-11-23 · [auto] Append-only publication separate from evaluation.**
The frozen finish_walk combines stitching with new metrics/placebo/bootstrap computation and
writes inside the raw run; the human requested release/stitching without evaluation and an
untouched raw run. Use a new standalone publication script outside frozen source, importing
only the unchanged reader, stitching/simulator and integrity functions. Publish in
results/study2/releases/A1a-D067/, with a verbatim BLOCKED/metadata archive, prior diagnostics,
explicit human authorization and hashes. Issue the genuine primary completion receipt pointing
to this released summary, with evaluation_computed:false and evaluation_status:pending.
Completion means verified fitting/stitching plus the human-resolved gate, not completed
statistical evaluation. The original frozen suspicious gate remains failed in the archive;
no raw DONE/summary/stitched file is added. No primary CI, new statistic, placebo generation,
training, source/config/protocol/tag change or seal opening. The receipt retains the frozen
schema and must pass primary_proof without reading confirmation data. Its ignored canonical
path gets an identical committed archival copy; do not alter ignore rules or force-add runs.

**D-072 · 2026-11-23 · [auto] Execution-only diagnostic worker handoff.**
The human requested more workers if RAM permits. Available RAM now permits a larger pool
under the unchanged 25% headroom/1 GiB reserve/11-worker cap. The original private diagnostic
pool had a fixed size of one. Stop only that coordinator and its verified descendants after
the completed 2022 fold checkpoint; preserve all ten completed folds and never recompute a
completed check. Continue only the remaining four diagnostic folds with a fresh RAM sample.
No production relaunch/resume, control retry, release, unseal or K action. Any unpublished
boundary work is discarded, never treated as complete. Original production evidence stays
hash-identical. Record both diagnostic execution phases and the handoff separately from the
production session. Hash comparison verifies every numerical diagnostic function and the
poison seed/HAC lag are unchanged; only checkpoint/orchestration code is extended. Tests
retain failed completed checkpoints rather than retrying them and reject partial checkpoints.

**D-071 · 2026-11-23 · [auto] D-067 diagnostic coverage and fixed attribution convention.**
The saved A1a BLOCKED record identifies hard stop 4 on full stitched-policy CEQ placebo ranks,
not individual fold scores. Conservatively check every 2013-2026 fold for MLP and Transformer,
all seeds 0-4, including non-individually-tripping ensemble constituents (140 trained states).
Reconstruct clean training inputs from frozen source/data, poison every available numeric
observation after each fold's training end, and compare poisoned refits against saved production
state, without a clean policy rerun or any production finalization/release. Verify all 35 inputs
at every OOS decision by prefix truncation plus the causal sleeve and execution checks.
For requested diagnostic HAC attribution, reuse the existing tested Study 1 descriptive function:
Bartlett lag 8, annualization 52, unchanged next-open simulator/costs, and the registered IRX
alignment. This choice comes from the existing written conventions, never from result selection.
Include all ten recorded tripping policies, without selection. Do not change the frozen gate,
source, controls or protocol; do not launch/resume A1a, release results, unseal or start K.

**D-067 · 2026-11-23 · Accepted · [human] Full audit acceptance before research launch.**
Human declaration: recorded before any Study 2 run and before any Study 2 test-period statistic
exists. The earlier D-066-authorized 2013 scratch is preserved in the record: it fitted models
and saved reference arrays/timing, with `performance_computed:false`; no full research
walk-forward or test-period performance statistic was produced. This decision precedes those
research launches and outcomes. Merge audit-claude-full (27b7189), adding only
docs/audit-claude-full.md and scripts/audit_claude_full/. Preserve the independent audit bytes;
do not execute its scripts as part of this documentation task.

M1 accepted: the placebo is centred on the 1/N anchor, so an economically explainable tilt may
trip hard stop 4. This is an explanation to investigate, not a presumption of validity or a
change to the frozen gate. For any A1a or K trip, retain withheld outputs and the original
BLOCKED evidence. Before release:
(a) perform real-data future poisoning for every tripping fold: alter all data after that
fold's training end; training arrays, normalizers and trained parameters must be bit-identical;
(b) check causal timing of every input at the tripping decisions, including quote availability,
decision close and next-open execution;
(c) report a HAC regression of that policy's weekly return difference versus the 1/N anchor on
SPY weekly excess returns, plus its average sleeve weights and comparison with SPY and 60/40.
Retain full implicated-policy/fold coverage; no selective checking or retuning.
If (a) and (b) pass, the human releases the withheld results, with (c) shown and the exact label
"hard stop 4 triggered; pre-registered leak checks passed; released under D-067".
If either fails, results stay withheld and the failure is reported. K may proceed only after
release of a blocked A1a result. A K trip follows the same checks and human release procedure.
This decision provides no automatic release, receipt fabrication, BLOCKED deletion, or software
bypass; it does not implement a release path or alter a frozen threshold.

M2 accepted: data/snapshot/manifest.json has a frozen working-tree hash dependent on CRLF;
fresh clones or re-checkouts with LF fail closed. All Study 2 runs remain on this host,
LAPTOP-N7STKSEP, in this verified checkout. Do not normalize or re-checkout that manifest.
Reproduction-path repair is deferred until after the runs and must be documented as an erratum,
preserving original freeze provenance. This human restriction supersedes D-069's portability
guidance; no data, hash, source or freeze is changed now.

M3 accepted: scripts/study2_launch_K.py was added after freeze under D-070 and is pinned by
commit c4db684. Launch/resume K only through that script, never run_study2.ps1 -Step K.
The script is outside the freeze; its inherited-data preflight and latched failure must not be
bypassed. Source/gate wiring fixes are deferred; no new tag or freeze record is created.

All 17 minor findings m1-m17 are accepted as the post-run cleanup/disclosure list in HANDOVER,
including their qualifications. No frozen research choice is reopened. In particular, m6 is
already specified by frozen PROTOCOL section 0: the saved Study 1 seeds 0-4 ensemble is the
matched A comparison, with its ten-seed reference retained; final evaluation must label both.
No such comparison is computed here. Existing artifacts-D066.json remains the historical
c4db684 inventory, not a current hash assertion for subsequently updated mutable documents.
Commit/push study2 after documentation checks; do not launch or unseal anything, then stop.

Numbering note: the earlier D-067 [auto] dated 2026-11-22 below remains intact. This human
entry deliberately uses the requested duplicate number; refer to D-067 [human, 2026-11-23]
for audit handling/release. Its explicit human instructions supersede conflicting auto guidance.

**D-070 · 2026-11-23 · [auto] Post-freeze confirmation integrity preflight.**
Final review found that the frozen K path checked calendar/endpoints but did not invoke the
inherited whole-snapshot schema/corporate-action/TR acceptance after opening a new asset.
Add a separate human entry scripts/study2_launch_K.py: first the existing sealed reader proves
freeze/A1a/explicit unseal; then unchanged verify_market validates EWJ in the equity slot;
only on success does it invoke the frozen K supervisor. A failed data check is latched and
stops before fitting, with no repair, adjustment or replacement. Status/stop remain read-only.
This enforces the already registered after-unseal acceptance rule; no new research parameter,
frozen numerical file, protocol, test or tag changes. Hash the supplemental execution script
in the new D-066 artifact inventory and record it in the final Git commit. Synthetic constant-
price hand cases pass; calendar and stock-split faults are rejected. No actual EWJ observation
is decoded during preparation. Use the guarded K command in HANDOVER/LAUNCH, not a bare backend.

**D-069 · 2026-11-23 · [auto] Passed freeze prerequisites and execution-only portability.**
Selected-setting corrected controls passed 28/28 once: all unit verdicts true; Transformer
sequence deltaSharpe1.505529 versus MLP-0.323823; Linear noise mean-0.905042, SE0.138005.
No control retry or runner-up. Preserve canonical public gate exports and their immutable
producer hashes; other Windows machines need no calibration/control fitted objects to launch
the frozen design. Historical raw risk handlers remain withdrawn and execution authorization
denies them; no repaired/rerun A1b is hidden behind a software test.

Every real run requires explicit HumanLaunch; agent scratch is the sole real-fold exception.
Profile each architecture first, then maximize the known-shape RAM pool, with one torch thread.
K includes its own independent first-fold reference on its run host. A1a needs a local scratch
and host-bound runtime receipt; transferring partial runs between machines remains forbidden.
Future manifests record actual policy/calibration seeds, package/Python versions and runtime
host; the old generic calibration header is retained with its verified per-unit seed correction.
Status is read-only and missing session ends remain lower bounds. Freeze binds source, data
manifests and canonical passed gates. Independent scratch computes no OOS performance metric.

Format/lint/strict mypy57 and source guard pass; latest fast suite283 passed/54 deselected
in28.86s plus new full synthetic completion test passed. Five supervisor stop/resume/worker
identity cases passed against stable final numerical handlers in171.36s. New A1a/K trained-state
poisoning passed (all four architectures). Study1/frozen tests and independent audit bytes stay
unchanged. Full final gates follow the scratch/runtime documentation. Freeze/tag is authorized;
no human walk-forward or unseal has been launched by the agent.

**D-068 · 2026-11-22 · [auto] Prerequisite evidence and future launch boundaries.**
Corrected A1a inherited controls passed once, 28/28; all unit verdicts true, sequence Transformer
16.261900 versus MLP -0.878368; Linear noise mean -0.905042, SE 0.138005. Preserve new namespace
and old evidence. Dev-only calibration runs from committed 9307103; its numerical calibration,
policy, normalization and accounting code stays unchanged while independent launch modules are
prepared. New launch source is not used to choose calibration settings. Fixed lambda 0.5;
registered post-selection controls run once, with the corrected scaling and selected settings.

Executed primary is A1a Transformer minus its equal-three anchor, inherited Sharpe/CEQ/bootstrap;
A1a-minus-A retains its secondary family slot, withdrawn slots p=1. Other A1a ladder tables are
descriptive; do not repurpose withdrawn inferential slots. New evaluation imports are reviewed
pure metrics/bootstrap/placebo definitions, never result readers. K reuses A1a preparation and
changes only C plus one accounting return column; no risk input or cash sleeve. Validate its
calendar after explicit unseal, never choose a favorable intersection. First-fold comparison
checks all numeric arrays/state/normalizers exactly before later jobs; hard stop 4 retains
both Sharpe and CEQ placebo-percentile checks, including individual seeds conservatively.

The optional forecast cost bound from the full measured 32.25-second dev unit is 0.353299h
(21.2min), using 14 annual fits, date-span ratio100/84, 25% margin and 600s setup/scoring allowance;
no real test values inform eligibility. Initial full fast suite 279 passed/53 deselected in
99.69s while six Transformer calibration jobs competed for CPU: assertions pass, 90s target
is unmet in this contended run. Repeat final gates after research workers stop; do not weaken
or exclude tests. Warnings from read-only pandas boolean masks are harmless indexing; copies
preserve exact values and avoid the warning in the new fold path.

**D-067 · 2026-11-22 · [auto] D-066 conservative implementation details.**
Fixed lambda 0.5 takes precedence over the superseded lambda search; the unchanged T07 optimizer/
checkpoint grid and calibration seeds remain. Optional forecast Holm family is 12: three primary
ETFs x two loss functions x two competitors versus HAR. No pooled/universe endpoint is selected
after outcomes. Corrected controls use controls-A1a-D066, never mutate the old completed units.
Normalize independently generated synthetic training rows through the original production
Normalizer, then freeze/clip held-out rows. A new hand regression caught a step-name parsing
error before any corrected control fit; corrected parsing preserves the exact A1a dimensions.
The imported audit scripts are historical evidence and retain their exact committed bytes;
their local Ruff discovery configuration excludes them from formatting/lint, leaving all new
production scripts/source/tests covered. This is not a test exclusion or a numerical change.

**D-066 · 2026-11-22 · Accepted · [human] Audit acceptance and narrowed execution.**
Merge study2-audit-claude (d469a7c) into study2, documentation and scripts/audit_claude only.
Accept docs/study2/audit-claude.md: no forecaster software defect; the -7.5066 synthetic QLIKE
gap reflects 10 optimizer steps versus about 975 in real dev training, with an unstandardized
target. Never interpret that gap as LSTM skill; cite sufficient-budget diagnostics and oracle
headroom about +0.026 QLIKE. HAR fallback stands. At lambda 0.5 the loss-optimal risk oracle
fails on the registered datasets (+0.0015 CEQ; Monte Carlo pass probability about 0.22), while
the learned A1b already has perfect synthetic VIX information and acts opposite the oracle
in 14/20 datasets. Retain the audit's qualification: near-anchor oracle rules can pass; this
is inadequate power for the loss-optimal rule, not mathematical impossibility for every rule.

Before freeze, using synthetic evidence only: withdraw A1b and dependent A1c, retaining both
as registered, not executed. Lambda remains 0.5. Execute only A1a, all four models/seeds 0–4,
plus sealed K on the A1a design, C=EWJ, Linear/Transformer seeds 0–4; EWU/EWC stay sealed.
Optional, newly registered secondary: primary ETF 2013–2026 forecast accuracy only, EWMA/HAR/
LSTM with original dev-selected budget, QLIKE and log-MSE, DM versus HAR with Holm; execute
only if measured projected cost <=2h, never feed forecasts to a policy.

Fix software deviations: train-only z-score/clip control inputs exactly as production, and
aggregate every unit verdict. Rerun corrected A1a inherited controls once; any failure stops.
Then dev-only A1a calibration, revised whole-design freeze/tag study2-freeze, one independent
A1a scratch fold, measured runtime/RAM estimate and T10-style human launch preparation.
K explicit unseal only after A1a completes. Remove the previous active BLOCKED section once
this revision is recorded; preserve historical evidence. Do not launch real walk-forwards.
Finish gates, commit/push study2 and exact human commands/runtime/RAM notes in HANDOVER, stop.

**D-064 · 2026-11-22 · BLOCKED · [auto] Required Linear risk gate.**
All20 registered datasets1000–1019 finished once with the fixed HAR fallback. A1a mean annual
deltaCEQ0.018073497582882236, SE0.024845587880423032 passes <=+2SE. A1b mean
0.03287649192362197, SE0.03897374461768631 does not exceed +2SE0.07794748923537262:
required Linear risk control fails. Preserve all units, dataset-level outcomes, provenance and
session times; stop research immediately per D-060 and AGENTS hard stop3. No repair, retry,
runner-up, model substitution, new calibration, freeze/tag, scratch or real launch follows.
Read-only replay of saved allocations/returns/sleeves through the original accounting reproduced
every delta bit-exactly (maximum error0, zero fits); no partial output was used. All supervisors/
workers are stopped and locks released. Commit the blocked state/evidence after quality gates.
Remaining implementation, policy calibration, resource gate and launch prep are explicitly
unfinished because this mandatory gate failed; no launch-ready claim or manufactured freeze.

**D-063 · 2026-11-22 · [auto] Completed initial gates and predeclared HAR choice.**
Initial A1a/A1b inherited controls passed once; preserve every unit and all20 noise datasets in
the separate evidence exports. Dev-only forecaster checkpoint scoring is daily; stride5 applies
training only, corrected before the first real dev fit. Dev selection chose5 epochs. The first
20-epoch GPU fit took28.031s, projecting0.05326h total kernel/fit cost under the disclosed date/
window method; setup/I/O uncertainty remains. No controller runtime gate is resolved by this.
The20-dataset nonlinear GARCH LSTM control failed: mean EWMA-minus-LSTM QLIKE improvement
-7.50661, SE0.0262492. Apply the explicit pre-registered HAR-RV fallback; do not retry, tune or
re-admit the LSTM. This is the sole explicit forecaster-failure exception under D-060.
For the registered risk control, precompute OLS predictor/settled-target rows once, then use
exact prefix least squares in training and freeze coefficients at train end for test forecasts.
Hand tests compare it to the existing HAR implementation and future-poison its training prefix.
Keep all20 dataset seeds1000–1019,20 warmup/256 scored/160 train weeks, raw independent legacy
noise, decision-known VIX, conditional-mean correction, lambda.5 and thresholds unchanged.
Test required models in ladder order, Linear first; each model's aggregate must satisfy both
A1a mean deltaCEQ<=+2SE and A1b>+2SE. A failed policy gate stops immediately, no repairs/retries.
Save each variant's synthetic OOS targets/returns/sleeves for read-only replay without refitting.

**D-062 · 2026-11-22 · [auto] Before-control checks and inherited epoch rule.**
The original docs/plans/t06.md explicitly requires the largest registered epoch candidate for
initial controls. Use1000 for every initial policy-control trajectory, not the later Study1
selected100-epoch Linear/Linear-flat values. Initial lr.001/decay.01 come from frozen protocol
section8. This resolves the written-spec ambiguity before any new research control is run;
no outcome-based choice or failed-control retry. Post-calibration controls use the newly selected
settings once as registered. The conservative step envelope remains below2h.
Windows long temporary paths initially broke atomic session publication; add extended-length
path support without weakening the path/resume test. One subsequent comparison was invalidated
by changing the synthetic workload while its earlier run was active; rerun all cases against
the final workload and preserve the distinction from research controls. Actual forecaster/policy
fits now supply the synthetic interrupt/resume outputs, not placeholder arithmetic. No real
walk-forward or research-control outcome was produced during those software checks.

**D-061 · 2026-11-22 · [auto] Conservative D-060 implementation boundaries.**
Private globals bind the original combine/simulate/loss code objects to new dimensions, with
no original module mutation or duplicated accounting body; test exact old behavior and hand
new-dimension accounting. Reviewed pure architecture/seeding/loss imports are allowed, never
Study1 fitted objects. The dedicated primary-data reader verifies fixed snapshot hashes and
cannot reach sealed directories; the dedicated own-artifact reader verifies namespace/hashes
and disallows pickle. Update scanner allowlists only for these reviewed boundaries.
Initial synthetic controls retain frozen generator streams/thresholds and pre-calibration
lr.001/decay.01; replace the controller anchor consistently with uniform targets. Control dataset
seeds and calibration seeds remain registered; five policy seeds apply real runs. Forecaster
failure invokes only the explicitly retained pre-freeze HAR fallback; any policy-control failure
stops without repair/retry. Stage1 timing evidence remains historical and verified against its
committed source/config version, never overwritten to look like a measured Stage2 estimate.
The CUDA environment has its own project/lock/venv; default pyproject/lock hashes stay identical.
One fit at a time on the4GB GPU is a VRAM constraint in addition to the system-RAM worker rule.
Old A1c cap/scale search is removed by the human; fixed63-day vol inherits the existing window.
Risk control still tests the combined capability, not a causal claim about forecasting alone.
No real walk-forward or unseal is authorized. Do not manufacture a freeze if gates remain pending.

**D-060 · 2026-11-22 · Accepted · [human] Stage 2 implementation and launch preparation.**
The complete human instruction is preserved verbatim in D-060-human.md and is incorporated
here by reference. It supersedes the prior seed count, forecaster series/precision/sampling/
checkpoint cap, K design, A1c parameters/deadline, runtime authority and fast-suite timing target.
All Study 2 policy runs use seeds0–4; lean forecaster uses market+10 industries+primary ETFs,
every fifth window, <=20 epochs, float32 with optional isolated deterministic CUDA12.4 or CPU
fallback. Controllers/calibration/simulator remain CPU float64 and Study1's environment unchanged.
K is A1b C=EWJ only, forecaster inference without retraining; EWU/EWC remain sealed/unused.
A1c uses fixed cap.25 momentum/inverse-vol defaults, optional human launch after A1a/A1b/K.
The branch fast-suite target is90s, with no weakened tests. Human-launched multi-session runs
may exceed8h, each run stays on one machine with complete hardware/software provenance.
Implement interruptible atomic/resumable launchers for every long step, measured RAM rules,
synthetic resume/worker identity, controls/poisoning, dev calibration, then freeze only if gates
pass. No real walk-forward launch by agent. Pre-freeze steps expected>2h go to HUMAN ACTION.
Measured forecaster total>4h or mandatory runs>40h at10GiB is a stop/report, no design changes.
Any failed control stops without repair/retry. Prepare exact human commands, commit/push study2,
then stop. Reading the explicitly attached instruction outside the workspace is authorized;
all implementation/data/environment changes stay inside this repository.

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
