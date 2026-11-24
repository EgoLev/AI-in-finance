# Revised A1 implementation and acceptance plan — S00–S10

## D-066 execution plan (current)

The previous D-064 active stop is resolved by explicit human withdrawal of A1b/A1c, not by
repairing their failed control. Both are registered, not executed; lambda remains 0.5.
Accepted independent evidence: audit-claude.md. Exact implementation checklist:
docs/plans/study2-d066.md. No real walk-forward launch by the agent.

| Step | Acceptance |
|---|---|
| Audit/scope | Merge only independent docs/audit scripts; preserve their bytes; record D-066; retain failed evidence. |
| Corrected A1a controls | Train-only production normalization; aggregate every unit verdict; one new immutable controls-A1a-D066 run, stop on any failure. |
| A1a dev calibration | Registered lr/decay/epoch grid and seeds 0–2; lambda fixed 0.5; no post-2012 computation or fitted Study 1 reuse; complete candidate/tie record. |
| Selected-setting controls | Corrected production path once at selected settings; any failure stops. |
| Production/seal acceptance | A1a three sleeves/35 inputs; K changes C to EWJ only, no risk/cash features; scratch identity, causal folds, atomic stop/resume and workers; A1a-only completion required for explicit K unseal. |
| Revised freeze | Passed evidence, populated settings, committed hashes/lock, tag study2-freeze; A1b/A1c withdrawn, independent optional forecast design retained. |
| Scratch/runtime | One independent A1a fold; measure times/RAM, extrapolate A1a+K at live/10 GiB RAM without changing settings; preserve 40h gate. |
| Human launch preparation | Exact A1a start/stop/resume/status, then explicit unseal + K, optional independent forecast evaluation only at measured projected cost <=2h; commit/push and stop. |

The earlier sections below are historical and cannot authorize withdrawn runs or override D-066.

**D-066 completed:** corrected inherited28/28; complete dev grid72/72; selected controls28/28;
software/causality/resume gates; frozen source253abc4 and tagstudy2-freeze89cf82c; independent
2013 scratch21/21 with hashes/common inputs verified, no OOS performance statistic. Runtime
A1a+K2.746627h at10GiB passes40h; optional forecast0.353299h passes2h and remains unexecuted.
Exact human commands are in HANDOVER and LAUNCH.md. No real walk-forward or unseal was started.
Current task ends after final quality/publication; no automatic next training action.

## Historical Stage2 execution under D-060

**BLOCKED under D-064: required Linear risk gate failed.** Initial A1a/A1b inherited controls,
dev forecaster checkpoint selection and the nonlinear forecaster control were executed once;
the latter fixed the pre-registered HAR fallback. Linear risk testing then completed20 datasets,
failed A1b's mean-deltaCEQ>+2SE criterion, and stopped all research. No repair/retry or subsequent
calibration, freeze, scratch or real launch. See HANDOVER and evidence/risk-linear*.json.
The sections below describe completed foundation or pending work, not permission to continue.

Human review is complete. D-060-human.md and the normative protocol revision replace the
stage1-only stop, ten policy seeds,49-industry/30-epoch forecaster, three-market A1c-based K,
A1c parameter search/deadline and60-second target. Study1 stays untouched. Never launch a real
walk-forward. Freeze only after measured actual prerequisite evidence, not this plan.

Current order: source/hand/poisoning tests and synthetic supervisor acceptance; initial controls
A1a/A1b once; lean forecaster dev checkpoints and nonlinear control (HAR fallback if failed);
causal development forecast bank; risk controls/actual end-to-end poisoning; dev-only policy
calibration and post-selection controls; full freeze; scratch/resource gates; human launch prep.
Any failed policy control stops immediately without repair/retry. Every expected>2h prerequisite
is HUMAN ACTION; measured forecaster>4h or mandatory controller projection>40h is a stop/report.
The old table below is historical scope, not authorization to execute superseded steps.

Completed implementation so far: isolated CUDA environment/two-fit identity, ten-industry snapshot,
dimension-bound original accounting, fresh three/four-output policies, lean causal pooled sampler,
forecaster fit/benchmarks, data/input/sleeve scaffolding, atomic long-step engine/Windows supervisor
and initial control handlers. Actual control evidence and later handlers remain pending until
the earlier gates pass. This is not yet a launch-ready release or a frozen protocol.

---

## Historical D-052 plan

**Stage 1 only; stop for human review. D-052 [human].** This draft plan does not authorize its
execution. No training, real timing probe, test-period statistics, freeze or K unseal in this stage.
Study 1 v1.1 stays untouched. Current outputs: protocol/config draft, separate data snapshots,
dated EFA/EEM audit/reclassification, non-training guards/tests, operational runtime estimates.

Every future task: short plan, new-code hand tests, format/lint/strict mypy/fast suite, leakage
scanner, Study 1 preservation/frozen-test checks, decision/session entry, commit/push study2.
New research outputs only in immutable `results/study2/`; use the shared simulator by import.

| Task | Work | Acceptance checks |
|---|---|---|
| S00 — Data/protection | Verify original/new hashes; review D-052 audit and dated EFA/EEM relocation. French market/49 value-weighted industries, VIX and nine risky ETF sources; protect K. | Old byte hashes unchanged; French percent/sentinels/block tests; date-only acquisition audit; DBC full warmup; causal VIX alignment; missing/no calendar coverage fails, never silently repairs. K decoder spy must deny absent freeze/unseal. |
| S01 — Risk forecaster/features | Implement one-layer hidden32 pooled LSTM, five returns-based inputs/60 days, settled next5 log-variance target, per-year prefix cross-fitting and train-only normalizers. EWMA.94/HAR benchmarks; 39/45 inputs. | Hand windows/targets/floors/QLIKE/MSE/DM-HAC4 tests; all targets settled before cutoff; missing gaps never bridged; stream batches; fixed feature order; yearly weights frozen OOS. Source scan rejects Study1 fitted objects. Forecast cache only after cold equivalence. |
| S02 — Sleeves/anchor | D=SHY; A1a/b legacy A/B/C; A1c four-horizon volatility-scaled long-only A and capped inverse-vol B over nine ETFs. Uniform residual anchor, dimension-aware fresh models. | Hand excess-return signals/ties/caps/zero-vol/cash/holidays; shared-simulator accounting; exact uniform zero-head init; unchanged legacy35/shadows; no warm starts; K changes C only with eleven-asset accounting and unchanged inputs. Candidate sleeve parameters remain unset until S05 dev rule. |
| S03 — Controls | Inherited controls adapted to A1a/b/c, additional risk/cash and independent noise controls; forecaster nonlinear-GARCH-vs-EWMA control specified once. | Test generator reveal timing and mean-zero GARCH; required policy failures stop, optional failures exclude. Forecaster synthetic failure invokes pre-registered HAR fallback before freeze, never retries. No real-data fallback. Keep every dataset/model outcome. |
| S04 — Full leakage/resource checks | Actual production LSTM/each policy trained-parameter future poisoning; original HAR/normalizer checks; post-dev poison; one/two-worker equivalence. | Bit-identical parameters, normalizers, training arrays and coefficients under future poison; entire pooled French+ETF future poisoned. Dev selection invariant after2012. Run deferred slow trained-state test only in this later authorized stage. Guard all fitted/source boundaries and memory streaming. |
| S05 — Dev calibration | A1c sleeve 27-point rule on <=2012 first; each variant's fresh lambda/T07 grid separately. Forecaster 5/10/30 checkpoint selection on 2011–2012; fixed other settings. Final selected-setting controls once. | Log all dev points/seeds/ties, no Sharpe selection; dev fit end2010/labels settled; no 2013+ selection. Freeze synthetic-pass LSTM or failed-control HAR outcome, no runner-up rescue. Include measured dev throughput in runtime re-estimate, not a new OOS fit. |
| S06 — Whole-ladder freeze | Human approves draft/fallback/parameters/families/runtime resolution; freeze all variants+K together before any research run/pretraining. | All controls/poisoning pass; settings populated; Git protocol/config hashes/ancestry proof; K still sealed; Study1 tags/tests untouched. Record A1c eligibility rule and local Nov28 deadline; future launcher receipts must prove both mandatory genuine starts before cutoff. |
| S07 — Mandatory A1a | Full 14-fold/four-candidate/ten-seed walk-forward, fresh fits, no old state. | All required jobs/manifests/hashes, seed targets and continuous stitching independently verified. All results kept; suspicious result guards stop affected analysis. No A1a-driven A1b choice. |
| S08 — Mandatory A1b, conditional A1c | A1b full run with chosen pre-freeze forecaster. A1c full run only after both mandatory runs complete and their freeze/launch deadline receipts qualify. | Same 560-job coverage per admitted four-model design, 39/45 feature contracts, CPU/float64/RAM/thread provenance, causal forecast provenance and cash accounting. If deadline missed, immutable unexecuted A1c/K record, no agent deadline extension. |
| S09 — Evaluation | Primary A1b–anchor, fixed Holm26 secondaries, separate forecast Holm48, all model/seed tables, placebo, timing/tilt, vertices/cash/2022. Final A comparison reader isolated here only. | Hand metrics/paired-bootstrap/Holm missing-endpoint tests; exact date/IRX pairing; A1b common cross-variant CEQ utility; Study1 committed final hash check; hard stop4 intact. Primary-completion UTC receipt binds final new artifact and freeze. No K read. |
| S10 — K confirmation | After explicit human command, open all three K files; same A1c code/settings except C=EWJ/EWU/EWC. Linear+Transformer seeds0–4 selected from runtime before freeze. | Freeze/completion/receipt/file proofs verified before every decode; exact calendar/actions validation after unseal; no universe choices/repair/calibration. Holm6 Transformer–anchor endpoints, Linear diagnostic; preserve all outcomes, narrow C-only interpretation. If A1c unexecuted, K likewise. |

## Launcher/status and timing

Reuse reviewed atomic publication, process leases, RAM budgeting and Windows Job Object/sleep
inhibition concepts through **new Study 2 wrappers**. Do not call old `aatc t10` or old status:
they bind Study 1 paths/source guards/scratch outputs. Original launcher/status files stay intact.
Separate namespaced locks/logs/manifests for A1a/b/c, forecaster prefixes and K markets, atomic
completion/resume signatures, per-session times and lower-bound handling for lost timing. No
old fitted allocations may support scratch checks. Verify cold independent synthetic mini and
worker equivalence. No launch occurs in stage 1; multi-night execution requires later authorization.

## Review before continuation

- Approve pooled input/target/annual cross-fitting and forecaster recipe/control; current-vintage
  French limitations and daily variance proxies remain material.
- Approve the dev-only sleeve parameter selection rule and limited long-only TSMOM adaptation;
  all selected A1c values are still null. It adds dev selection beyond policy calibration.
- Approve Holm26/48/6 families, common CEQ utility, fresh diagnostic static role and conservative
  K support rule; K changes C only and leaves other global-equity exposures intact.
- Resolve runtime hard stop explicitly for this study. FEASIBILITY.md covers controller,
  forecaster banks/cold recomputation and confirmation. No multi-night, reduced primary epochs,
  cache reuse or hardware option has been selected. Only authorized K seed/model reduction is set.
- Decide whether the Nov28 genuine-launch condition remains feasible; no outcome can change it.
- Full learned-state causality, synthetic controls, calibration and exact primary data validation
  are pending. Approval of a draft is not authorization to open K or launch a research run.
