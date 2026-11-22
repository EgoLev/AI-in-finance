# LLM-use disclosure
# Post-hoc exploratory (not pre-registered): v1.1 disclosure extension

## Claude (Opus 5.5, claude.ai)

Post-hoc exploratory (not pre-registered): expanded disclosure for the v1.1 editorial release.
The human relayed and approved Claude's texts before passing them to the repository agent.
This records the human-provided attribution; the repository does not contain an independently
verified export of the claude.ai conversation.

Claude contributed:

- Red-team review of research proposals v2/v3.
- The project kit: AGENTS, TASKS, PROTOCOL defaults, TEST_PLAN and setup instructions.
- T06 diagnosis requests and the v0.10 and v0.11 protocol-amendment texts, relayed and approved
  before the relevant pre-freeze changes.
- The COURSE_CONCEPTS.md text used to connect the study to the course material.
- D-034/D-035 worker-count and RAM-budget requests.
- D-040/D-041 T10 runtime resolution, multi-session execution and launcher requirements.
- The final report review and the instructions for this v1.1 final-polish task.

These contributions shaped design, diagnosis, execution requirements and editorial review.
Claude did not independently verify the stored run through the repository tools in this session.
The human approved the relayed requests; approval is distinct from independent numerical replication.

## Codex v1.1 work

Codex (GPT-6) generated the new post-hoc analysis module and tests, separate artifacts, revised
artifact-only report, numerical-claims audit and offline HTML exporter. It also prepares the
presentation kit, README and local offline reproduction check requested in D-047. Per-stage checks
and their outcomes are recorded in HANDOVER.md. No research training, new learned-model fits or
post-OOS tuning are authorized for this release. Original results and numerical source are guarded
by their v1.0 hashes. Synthetic fast-suite fixtures exercise software only.

The local fresh-clone check passed with an offline locked uv installation, report-only notebook
execution and HTML export, with no raw run present; its command logs and tested source SHA are
archived in results/final/posthoc/fresh_clone.json. Presentation files contain figures and text,
not an authored slide deck. No offline PDF tool was installed, so browser printing is documented.

## Team verification

[FILL IN: member names, which calculations and source files each member independently checked,
what was reproduced on another machine, any discrepancies, and the date of verification.]

The placeholders do not imply completed human verification. Before submission, the team should
review the numerical claims, interpretation, auto decisions, disclosure and course requirements,
and accept responsibility for the final work.


Compiled from HANDOVER.md session records. Human authors remain responsible for research claims, protocol amendments and course submission.

## 2026-11-22 · T13 report and final review · Codex / GPT-6

Codex / GPT-6 generated report builder/notebook, reproduction and
  hash-inventory scripts, report tests, README, final documentation and LLM-use compilation. Verified
  against committed primary/robustness tables, artifact hashes, headless execution, static import
  restrictions, causal/frozen-source audit, full/fast suites and repository quality gates. The
  human clarified deliberate T10 stops; no accidental crash or specific unobserved stop time is inferred.

## 2026-11-22 · T12 robustness and 2022 case · Codex / GPT-6

Codex / GPT-6 generated sensitivity writer, CLI switch, tests,
  plan and all tables/figures. Verified hand cost/concentration cases, purged anchors under poisoning,
  Friday identity, complete counts and hard-stop guards; 2022 interpretation is descriptive.

## 2026-11-22 · T11 primary evaluation · Codex / GPT-6

Codex / GPT-6 generated metrics/inference/writer/CLI, synthetic
  tests, plan, tables and figures; verified against hand calculations, paired resampling invariants,
  source provenance/hash checks and strict stop thresholds. Numerical results are reported neutrally.

## 2026-11-22 · T10 independent completion audit · Codex / GPT-6

Codex / GPT-6 generated independent audit script, plan, provenance
  archive and handover; verified with SHA256, dtype/shape/raw bytes, exact array comparisons,
  continuous simulator replay, chronology and session/log evidence. Human later clarified the
  three losses were deliberate stops to turn off the laptop; exact end times remain unknown.

## 2026-11-20 · T10 launcher additions (D-041) · Codex / GPT-6

Codex / GPT-6 generated status/supervisor code, process/status tests and docs;
  verified with native kernel process trees, immutable result snapshots and quality gates.

## 2026-11-20 · T09 human resolution / T10 execution preparation · Codex / GPT-6

Codex / GPT-6 generated execution code, tests, launcher, plan and documentation;
  verified against synthetic uninterrupted allocations, saved resource measurements and quality gates.

## 2026-11-20 · T09 runtime BLOCKED · Codex / GPT-6

Codex / GPT-6 generated walk-forward, tests/golden, resource
  estimate and evidence archive; verified deterministic full mini, poisoning, atomic resume,
  exact simulator accounting and quality gates, then recorded actual timing and honored the stop.

## 2026-11-20 · T09 implementation (real runtime gate pending) · Codex / GPT-6

Codex / GPT-6 generated runner, CLI, atomic I/O, resource timing
  estimator and tests/golden/plan; verified with future poisoning, accounting comparison, exact
  worker equality, immutable hashes, guard failures and required quality gates.

## 2026-11-20 · T08 freeze and RAM-maximized workers · Codex / GPT-6

Codex / GPT-6 generated freeze, execution helper/tests and
  documentation; verified hash, full suite, original grid/source provenance, bitwise controls
  across worker counts and self-review. Human authorized worker maximization; calibration still
  uses pre-2013 data and predefined mean-loss selection only.

## 2026-11-20 · T07 calibration, calibrated controls and worker amendment · Codex / GPT-6

Codex / GPT-6 generated calibration runner/tests, export/audit
  scripts, worker metadata/regression and documentation; verified numerical prefix/RNG equality,
  future poisoning, independent grid aggregation, bitwise worker replay and prescribed quality gates.

## 2026-11-20 · T07 implementation (numerical run pending) · Codex / GPT-6

Codex / GPT-6 generated runner, checkpoint helper, tests and plan;
  verified with prefix/RNG equality, future poisoning, exhaustive-grid/tie cases, immutable-cache
  tests and quality gates. Human supplied the v0.11 search design and course rationale.

## 2026-11-20 · T06 v0.11 resolution · Codex / GPT-6

Codex / GPT-6 generated implementation, schema/spec updates,
  tests, plans and evidence archive; the human supplied the course text and amendment decisions.
  Verified against exact static init, gradients, batch independence, counts, simulator controls,
  independent projection oracle/gradcheck, model-exclusion tests and the prescribed quality gates.

## 2026-11-20 · T06 v0.10 amendment BLOCKED · Codex / GPT-6

Codex / GPT-6 generated the amendment, implementation, regression
  tests, plan and evidence archive; verified with independent active-set enumeration, autograd
  gradcheck, simulator-loss gradients, unchanged synthetic controls, dev-only calibration and
  prescribed quality gates. Human authorized the design amendment and conditional positional fix.

## 2026-11-20 · T06 diagnosis BLOCKED · Codex / GPT-6

Codex / GPT-6 generated diagnostic/export scripts, evidence
  tables/plot and analysis; verified with exact replay, oracle, structural/value checks, full controls,
  fast suite and static analysis. Optimization-conditioning explanation is an inference from these
  measurements, not a claim of universal architectural inability.

## 2026-11-20 · T06 BLOCKED · Codex / GPT-6

Codex / GPT-6 generated implementation, fixed synthetic controls,
  unit/leakage tests and plan; verified architecture/training properties and recorded the failed
  sequence experiment without altering its judge. T00–T05 complete; T06 incomplete; T07–T13 untouched.

## 2026-11-20 · T05 step 2 · Codex / GPT-6

Codex / GPT-6 generated code and extra guard tests; verified all
  feature families with independent frozen hand values and bit-identical leakage tests.

## 2026-11-20 · T05 step 1 · Codex / GPT-6

Codex / GPT-6 generated test-first specifications and hand values;
  verified the canary detects next-day leakage and the production APIs fail before implementation.

## 2026-11-20 · T04 · Codex / GPT-6

Codex / GPT-6 generated code, tests, diagnostics and plan;
  verified with protocol examples, property/poisoning tests, independent raw-price spot calculations
  and full prescribed dev calibration.

## 2026-11-20 · T03 · Codex / GPT-6

Codex / GPT-6 generated implementation and rejection tests;
  independently frozen loop/share judges and hand arithmetic verified the implementation.

## 2026-11-20 · T02 · Codex / GPT-6

Codex / GPT-6 generated independent references, tests, stubs and
  plan; checked hand arithmetic and observed failures before freezing the judge.

## 2026-11-20 · T01 · Codex / GPT-6

Codex / GPT-6 generated code, synthetic/real validation tests and
  plan; verified against hand arithmetic, tampering/retry tests and downloaded snapshot checks.

## 2026-11-20 · T00 · Codex / GPT-6

Codex / GPT-6 generated implementation, fixtures, tests and plan;
  verified with value assertions, future-access rejection tests and the quality gates above.

## 2026-11-20 · kit v2 · Claude (Opus 5.5) + team

Claude (Opus 5.5) wrote the kit from the team's proposal v3 and red-team reviews; the team
  reviewed the design decisions.

## Verification and scope

No independent human replication is implied by agent checks. Recorded tests, frozen judges and immutable provenance identify what was verified. The human supplied the course text, accepted protocol amendments and launched/stopped the production T10 sessions. No result was selected by model, seed, weekday or cost.
