# Agentic AI in quantitative research: a model-risk governance case

*Phase 2 governance write-up (final research phase, 2026-11-23); drafted by a Claude Code sub-agent from repository evidence, updated and fact-checked by the lead agent, and reviewed read-only by Codex (`docs/review/codex-phase2.md`). Not yet reviewed by the human team.*

Scope. This note describes the repository as a case of agentic AI (LLM coding agents) doing
quantitative research under model-risk controls. It is written for a university course on AI
in finance and for a model-risk reader. It uses repository evidence only. Sections 1-5 and 8
were drafted from branch `study2` at commit `27dd4b0` (2026-11-23); the lead agent updated the
run-status statements and added entry E12 after the registered evaluation (commits `be920bb`,
`0b8d396`). It deliberately reports **no Study 2 performance figures**; they are in
`docs/study2/RESULTS.md`. Where the repository does not show something, the text says so. Sentences marked
*Interpretation* are the author's reading, not recorded facts.

Citation keys (full paths are listed at the end):

| Key | File | Key | File |
|---|---|---|---|
| AG | AGENTS.md | HO | HANDOVER.md |
| D1 | docs/DECISIONS.md (Study 1) | D2 | docs/study2/DECISIONS.md |
| P1 | docs/PROTOCOL.md | P2 | docs/study2/PROTOCOL.md |
| TK | docs/TASKS.md | TP | docs/TEST_PLAN.md |
| AU2 | docs/study2/audit-claude.md | AUF | docs/audit-claude-full.md |
| DIAG | docs/study2/a1a-block-diagnosis.md | REL | docs/study2/a1a-D067-release.md |
| ELIG | docs/study2/K-D072-eligibility.md | LLM | docs/LLM_USE.md |

## 1. Setting and design

**Research question.** Study 1 tests whether learned controllers (Linear, MLP, Transformer and
variants) that reweight three fixed strategy sleeves over SPY/IEF/GLD/SHY beat a static-optimal
mix out of sample, in an expanding annual walk-forward over 2013-2026 (P1 sections 1, 7 and 10;
D1 D-001, D-002). Study 2 (branch `study2`) runs A1a, an equal-weight-anchor variant, plus a
sealed cross-market confirmation K (P2, "D-066 normative revision"). Study 1 is complete (tags
`v1.0`, `v1.1`; HO "Project complete"). Study 2 A1a was released under D-067 with evaluation
pending at that time; K was prepared for EWC and later run by the human (E11-E12; HO).

**Agentic workflow.** AG is the operating policy for every agent tool ("Codex, Claude Code,
Copilot, Cursor"). It requires a fixed reading order, ordered tasks T00-T13 (TK), a per-task
loop (plan, implement, acceptance checks, self-review, commit, HANDOVER update) and seven hard
stops. Ambiguity is resolved by "the most conservative reading" and logged as an `[auto]`
decision (AG R10). D1 D-016 replaced human gates with mechanical safeguards ("full autopilot"):
frozen test commits, a rule-based protocol freeze before any out-of-sample (OOS) run, hard stops
and `[auto]` entries. It also states that the team "should still read the `[auto]` entries".
Quality gates (ruff, mypy --strict, pytest) are run by the agent; there is no CI (D1 D-017).
For Study 2 the human replaced autopilot-to-completion with staged work and explicit stops for
human review (D2 D-051 [human]: "overrides the historical main-only and
autopilot-through-completion rules").

**Roles as recorded.** The HANDOVER session log attributes almost all implementation, testing
and documentation to "Codex / GPT-6" (HO session log; LLM). The project kit (AG, TK, P1
defaults, TP) was written by "Claude (Opus 5.5)" with the team (HO "kit v2"; LLM). Protocol
amendment texts and several human requests were drafted by Claude in claude.ai and relayed
and approved by the human (LLM, "Claude (Opus 5.5, claude.ai)"). Independent audits ran on
separate branches: AU2 by "Claude (Sonnet 5.5)". AUF by "Claude (independent session)" with
"three read-only helper agents", whose weight-bearing findings were re-verified by the auditor
(AUF header). Humans launch real runs, release blocked results and authorize amendments
(Section 4).

**Pre-registration.** P1 was frozen as v1.0 at T08 on 2026-11-20, "before any real OOS
evaluation". The lock hash is `f185880f...615133f9` and the tag is `protocol-freeze` (commit
`1a9b57b`) (P1 header; D1 D-036). T08 only copies the dev-calibrated values mechanically
(TK T08). After the freeze, editing the protocol, YAML or lock is forbidden (AG R4).
Calibration uses data up to 2012-12-31 only (AG R3). AUF B2 verified this for Study 2. Study
2 froze its D-066 protocol: `configs/study2/protocol.lock`, `docs/study2/freeze.json`, frozen
numerical source `253abc4`, tag `study2-freeze` at `89cf82c` (P2 header; HO; D2 D-069).

**Frozen tests.** The schedule/simulator tests (T02, commit `c6f429d`) and the feature tests
(T05, commit `4e2ae9d`) were committed before their implementations. They must never change.
This is checked with `git diff --diff-filter=MD` before each commit (AG "Frozen tests"; HO
"Frozen test commits"; D1 D-015). AUF A7 found that diff empty through `v1.1`.

**Time-guarded data access.** Per-decision code reads market data only through
`DataView` (`market.view(until=d)`). Any later access raises `LookAheadError` (AG R1-R2;
`src/aatc/data/view.py`; `tests/leakage/test_dataview_guard.py`). Vectorized features must pass
future-poisoning tests: features, sleeves, normalizers and trained parameters must be
bit-identical when data after a cut-off are perturbed. A deliberately leaky canary feature must
be caught ("This tests the tests") (TP section 3; `tests/leakage/`). Study 2 extends poisoning
to trained states of every architecture before freeze (P2 section 8; D2 D-069).

**Sealed confirmation data and receipts.** Study 2 confirmation ETFs were acquired once, only
for serialization, hashing and counts/dates. Normal readers deny access until there is a
committed freeze, a completed primary result and an explicit, timestamped human unseal receipt.
The receipt binds file, manifest and completion hashes, and each read revalidates Git ancestry
(P2 section 8; D2 D-052 [auto]). The repository states that the seal is "an auditable access
boundary, not protection against a human deliberately bypassing it" (D2 D-052 [auto]; P2
section 8; AUF m3).

**Immutable runs, manifests and hashes.** Runs are never modified (AG R8). Every run writes a
manifest with git SHA, dirty flag, protocol hash, data hash, versions, seeds and wall time. Outputs are
published by atomic exclusive link, and resume verifies source, protocol and data hashes
(D1 D-037). The data snapshot is committed with SHA-256 hashes (D1 D-013). Study 2 publication
adds hash inventories and verbatim archives of blocked evidence
(REL "Hashes and validation"; `results/study2/releases/A1a-D067/hashes.json`).

**One simulator.** Training losses, baselines, placebo and evaluation all call
`aatc.portfolio.simulator`. Independent implementations exist only in `tests/reference/`
(AG R6; D1 D-008). Study 2 rebinds the original code objects to new dimensions rather than
copying the accounting code (D2 D-061). The A1a release publisher imports the unchanged shared
simulator (REL "Integrity and scope").

## 2. Chronology of hard stops and escalations

Each entry gives the trigger, the rule, the evidence, the resolution and who decided.
"Agent" means an `[auto]` or agent-applied rule. "Human" means a decision marked human in the
logs.

**E1 - Study 1 T06 sequence positive control (2026-11-20).** *Trigger:* in the synthetic
sequence control, the Transformer did not beat the last-day MLP. *Rule:* AG hard stop 3.
*Evidence:* HO "T06 BLOCKED"; commit `07938f9`. *Resolution:* the agent stopped with no
tuning or retry (HO "T06 BLOCKED": "Hard stop 3 applied immediately"). The user then authorized a source-preserving diagnostic.
The agent classified the failure as (c), "weak sequence learning ... no demonstrated fixable
defect", and kept the blocker (D1 D-023; `docs/plans/T06-diagnosis.md`; commit `bab99b1`).
*Decided by:* the agent applied the stop; the human authorized the diagnostic and its disposition.

**E2 - v0.10 amendment, still blocked (2026-11-20).** The human rejected classification (c)
and identified a design defect: the near-vertex synthetic anchor makes the softmax residual's
Jacobian nearly vanish. The human authorized an allocation-space residual with simplex
projection (Step A). If Step A failed, a predeclared Step B (positional initialization) would
follow (D1 D-024). Step A failed. After Step B, the sequence control passed, but the MLP-flat
overfit check and the then two-sided noise criterion failed. T06 stayed blocked (D1 D-024;
HO "T06 v0.10 amendment BLOCKED"; commit `bf3140b`). *Decided by:* human ("Human-authorized").
LLM records that Claude drafted these amendment texts and the human approved them.

**E3 - v0.11 amendments and exclusions (2026-11-20).** The human authorized seven amendments
(D1 D-025 to D-031). The main ones: the noise control became one-sided (fail only if the mean
is above +2 SE); a failed optional model is excluded, not repaired, replacing AG hard stop 3's
wording; an LSTM candidate was added; controls are rerun once after calibration. Outcome:
MLP-flat was excluded (overfit) and LSTM was excluded (overfit and sequence). Linear, MLP,
Transformer and Linear-flat were admitted (D1 D-032; `results/controls/t06.json`; commit
`afc801d`). The post-calibration gate passed once with no further exclusions (D1 D-036; HO T07).
*Decided by:* human, each recorded as "decided before any OOS data (real research data)".

**E4 - T09 runtime, hard stop 6 (2026-11-20).** The runtime estimator was committed before
any real timing (D1 D-039 [auto]). One real scratch fold then projected 35.24 hours, above the
eight-hour limit (HO archived "BLOCKED - T09 hard stop 6"; `results/runtime_estimate.json`;
commit `73da92d`). *Resolution:* D1 D-040 [human] lifted the limit for T10 only and kept every
research setting. The agent prepared and tested a resumable launcher, then stopped. The human
launched T10 and later reported "T10 finished". The agent then verified all 560 jobs, the hashes
and the fold-2013 byte comparison (HO "Project complete"; commit `d9cfc0d`). Three T10
sessions ended early. The human stated these were deliberate laptop shutdowns; exact stop
times remain unknown (HO "T10 deliberate stops"). *Decided by:* agent stop; human resolution.

**E5 - Study 1 suspicious-result check (T11/T12).** Hard stop 4 was evaluated and did not
trigger for any saved path (HO "Key numbers", T11 entry; HO tasks table, row T12). It is listed because the same gate
later tripped in Study 2.

**E6 - Study 2 runtime authority (2026-11-22).** Draft resource estimates noted that the
inherited eight-hour stop was not lifted for Study 2 and needed human resolution (D2 D-054,
D-058 [auto]). D2 D-060 [human] allowed human-launched multi-session runs and set new stop
thresholds: forecaster above 4 h, or mandatory runs above 40 h at 10 GiB. It also forbade
agent launches of real walk-forwards. *Decided by:* human.

**E7 - GARCH forecaster control failure, HAR fallback (2026-11-22).** *Trigger:* the
20-dataset nonlinear GARCH control failed for the LSTM volatility forecaster. *Rule:* the
pre-registered fallback to HAR-RV, "the sole explicit forecaster-failure exception" (D2 D-052
[human], D-060 [human], D-063 [auto]). *Evidence:* `docs/study2/evidence/forecaster-control.json`;
HO "Study 2 mandatory Linear risk hard stop". *Resolution:* fallback applied, no retry. AU2
later found no software defect. The gap reflects about 10 optimizer steps versus about 975 in
dev training. D2 D-066 [human] accepted that the gap must never be read as LSTM skill, and the
HAR fallback stood. *Decided by:* the agent applied the pre-registered rule; the human accepted
the audit.

**E8 - Required Linear risk control, D-064 (2026-11-22).** *Trigger:* the registered criteria
required that A1a not exceed +2 SE and that A1b exceed +2 SE. A1b's mean delta-CEQ did not
exceed +2 SE. *Rule:* D2 D-060 and AG hard stop 3. *Evidence:*
`results/study2/runs/risk-linear/BLOCKED.json` (reason "registered risk CEQ criteria:
A1a<=+2SE, A1b>+2SE; no retries"); `docs/study2/evidence/risk-linear.json` and
`risk-linear-replay.json`. A read-only replay reproduced every delta bit-exactly (D2 D-064
[auto]); commit `233f8ef`. *Resolution:* no repair, retry or substitution. After the AU2 audit,
D2 D-066 [human] withdrew A1b and the dependent A1c ("registered, not executed"). It narrowed
execution to A1a and K and ordered two software deviations fixed: train-only control
normalization and aggregation of every unit verdict. The corrected controls were rerun once
(HO "D-066 audit merge"). *Decided by:* agent stop; human resolution. AUF m17 records that the
withdrawal followed the failure.

**E9 - Post-freeze K data preflight (2026-11-23).** A final review found that the frozen K
path did not run the inherited whole-snapshot data checks on a newly opened asset. The agent
added a separate guarded launcher, `scripts/study2_launch_K.py`, with a latched failure (D2
D-070 [auto]). AUF flagged it as major finding M3 (Section 3).

**E10 - A1a hard stop 4, released under D-067 (2026-11-23).** *Trigger:* the A1a production
run (real runs require an explicit human launch, D2 D-069) used source `27872fe`, the commit
that records D-067 acceptance. It ran
one session, 08:19:31-09:19:22 UTC (DIAG). The finalizer flagged ten policy/endpoint entries
(MLP and Transformer seeds and ensembles, CEQ endpoint) with placebo percentiles strictly above
99% (DIAG table). *Rule:* AG hard stop 4. *Evidence:* `results/study2/runs/A1a/BLOCKED.json`
(`passed:false`, reason "hard stop 4; retain all outputs, do not continue or unseal"). DIAG
notes that the raised exception text, "aggregate control failed", is generic and misleading. A
later restart attempt was rejected by the existing-block latch. *Resolution:* the handling
procedure had been pre-committed in D2 D-067 [human] before launch (Section 3, M1). The
diagnosis (commit `3513b19`; D2 D-071 [auto] full coverage; D-072 [auto] worker handoff at the
human's request) found:
(a) real-data future poisoning: all 14 folds and 140 trained states were byte-identical;
(b) causal timing of every input: all 722 decisions passed;
(c) HAC exposure attribution: reported, not a gate (DIAG;
`docs/study2/evidence/a1a-D067-diagnostics.json`).
The human then released A1a with the exact label **"hard stop 4 triggered; pre-registered leak
checks passed; released under D-067"** (D2 "D-067 release" [human];
`docs/study2/evidence/a1a-D067-release-authorization.json`). Publication was append-only and
computed no evaluation (D2 D-073 [auto]; REL; commit `b5f3375`). The original gate stays
failed in the archive (REL "Integrity and scope"). *Decided by:* agent stop and diagnosis;
human release.

**E11 - K split checks and the EWC substitution (2026-11-23).** *Trigger:* the human unsealed
EWJ (12:21:52 UTC) and launched K. The guarded preflight failed with "unexpected stock split:
SPY" because EWJ is aliased to the SPY validation label. It then raised "hard stop: sealed
confirmation data failed inherited checks" (`docs/study2/evidence/K-D072-human.json`, request
text; ELIG). *Diagnosis:* the agent found a genuine 1-for-4 reverse split on 2016-11-07 and no
launcher or mapping defect (`results/study2/eligibility/D072/EWJ-corporate-action.json`).
*Resolution:* D2 D-072 [human] was recorded before any EWU/EWC data were decoded. EWJ is
ineligible and is never retried. EWU is checked once, and then EWC only if EWU fails. The first
market passing the unchanged inherited checks is selected, using no return or performance
statistic. EWU failed on a 1-for-2 reverse split on 2016-11-07 (12:33:51 UTC). EWC passed
(12:34:17 UTC) (`EWU-verdict.json`, `EWC-verdict.json`, `selection.json` in
`results/study2/eligibility/D072/`). D2 D-074 [auto] added eligibility receipts and an explicit
I/O binding. K was prepared for EWC (`launch-plan.json`, written before launch:
`launched:false`; commit `27dd4b0`); the human then launched it, and K completed 165/165 units
with no gate or BLOCKED file (E12). *Decided by:* human. ELIG calls this a "post-freeze human amendment", not an
original pre-registered rule (see Section 8).

**E12 - Registered evaluation, integrity audit and independent review (2026-11-23).** *Trigger:*
all Study 2 runs were complete (A1a released, K 165/165, forecaster 14/14), so the registered
evaluation was computed from saved paths only, under the human's final-phase instruction (D2
D-075 [auto]; `docs/study2/RESULTS.md`). *Controls applied:* a read-only integrity audit
(`results/study2/evaluation/integrity.json`: 93 of 96 checks passed; the three failures are a
forecaster manifest recorded dirty at launch and post-freeze changes under `tests/study2`, both
disclosed in RESULTS section 2); a numpy-only recomputation that imports nothing from the
package (agreement with registered artifacts to at most 2.4e-17); and a read-only review by a
different model (Codex), recorded verbatim in `docs/review/codex-phase1.md`. *Outcome:* Codex's
verdict was FAIL, on two critical findings (an audit claim about a digest that had not been
recorded at run time, and two displayed values that did not reproduce at the printed precision),
plus overclaims about what was registered. All findings were accepted and fixed; no inferential
result changed (RESULTS.md; commit `0b8d396`). *Decided by:* agent computation and fixes; Codex
review; the human decides on any further steps. *Interpretation:* this is the intended use of an
independent reviewer: it caught mistakes that the producing agent and its sub-agents had not.

**Other recorded issues (not hard stops).** The fast-suite time target was missed and recorded
rather than hidden (D2 D-059; HO session logs). Two non-frozen logging tests failed in the first
T13 full suite. Their setup was fixed and no control was retried (D1 D-045). A calibration run
was left on four workers rather than resumed unsafely (D1 D-034).

## 3. Independent audits and their findings

**AU2: audit of the two failed Study 2 controls** (branch `study2-audit-claude` from
`233f8ef`, merged as `d469a7c`). *Scope:* synthetic data and dev data up to 2012 only. No 2013+
statistic, unseal or source change (AU2 header). *Findings:* no leakage and no accounting or
alignment error in either control. The forecaster failure is "an optimisation-budget artefact"
of the registered recipe. The risk control has low power at lambda 0.5: the loss-optimal oracle
passes with probability about 0.10-0.22 on synthetic data (AU2 section 0). Other findings:
control inputs were not normalized as in production; the aggregate `passed` flag ignored the
overfit and last-day unit verdicts; the synthetic VIX is an oracle for the holding week's
volatility (AU2 section 3). *Handling:* D2 D-066 [human] accepted the audit and kept its
qualification ("inadequate power for the loss-optimal rule, not mathematical impossibility").
It fixed the two software deviations, withdrew A1b/A1c and kept the HAR fallback. The audit
diagnostics "cannot reinstate a failed model or select a new budget" (P2 header).

**AUF: full audit, Study 1 published and Study 2 pre-launch** (branch `audit-claude-full` from
`c4db684`, merged as `27b7189`). *Scope:* recomputation of Study 1 from the raw snapshot and saved
run, and a code/control/leakage/launcher review of Study 2. It did not launch, unseal or compute
any Study 2 2013+ statistic (AUF header). *Findings:* 0 critical, 3 major, 17 minor.
"Study 1 stands": returns, schedule, sleeves, accounting, metrics and bootstrap CI were
reproduced exactly, the placebo within Monte-Carlo error, and no leakage was found (AUF A1-A7).
For Study 2, the code matches the frozen protocol and the recorded controls reproduce
bit-for-bit (AUF B1-B7). Majors:
- **M1:** hard stop 4 is likely to trip on a successful run, because the placebo is centred on
  the 1/N anchor.
- **M2:** the frozen hash of `data/snapshot/manifest.json` depends on CRLF bytes, so a fresh
  clone fails closed.
- **M3:** the K launch gate lives in an unfrozen, bypassable script.

The minors group into: provenance (m1 and m15 dirty-tree evidence, m2, m12); the software seal
(m3, m4); missing final-comparison code (m5, m6); statistical caveats (m7 deterministic Linear
seeds, m8 noisy calibration at grid edges, m9 weak sequence gate, m16 lambda at grid edge);
scratch-fold disclosure (m10); tooling (m11, m13, m14); and design history (m17) (AUF section 5).
The audit lists what it could not verify, including real K eligibility (AUF section 6).
*Handling:* D2 D-067 [human] accepted all findings before the production research launches (the D-066-authorised 2013 scratch had already fitted models and saved reference arrays and timing, with `performance_computed:false`, as D-067 records):
- M1: keep outputs withheld; before any human release, run checks (a) poisoning of every
  tripping fold and (b) causal timing, and report (c) attribution; release only by the human,
  with the exact label.
- M2: all runs stay on one host and checkout; reproduction repair is deferred to a post-run
  erratum.
- M3: launch K only through the script pinned at `c4db684`.
- m1-m17: listed for post-run cleanup and disclosure (HO "Full-audit minor findings").

*Interpretation:* M1 anticipated the trip in E10, and the release procedure existed before the
run. That ordering is what separates a pre-committed review from an after-the-fact override.

## 4. Human decisions versus agent decisions

| Decision | Recorded as | What it changed |
|---|---|---|
| D1 D-023 | user-authorized diagnostic | Synthetic T06 diagnosis; blocker preserved |
| D1 D-024 | "Human-authorized" v0.10 | Allocation-space residual; conditional Step B |
| D1 D-025-D-031 | "v0.11 human amendment" | One-sided noise rule; exclusions; LSTM candidate; calibration grid; controls once |
| D1 D-034, D-035 | human amendment / follow-up | CPU worker count within a RAM budget; no research change |
| D1 D-040, D-041 | [human] | T09 runtime stop lifted for T10 only; launcher/status requirements |
| D1 D-047 | [human] | v1.1 post-hoc polish, labelled "not pre-registered" |
| D2 D-051 | [human] | Opened Study 2 stage 1; overrode main-only/autopilot rules |
| D2 D-052 | [human] | Revised A1a/A1b/A1c ladder, sealed EWJ/EWU/EWC, HAR fallback |
| D2 D-060 | [human] | Stage 2 implementation; seeds 0-4; new runtime authority; no agent launch |
| D2 D-066 | [human] | Accepted AU2; withdrew A1b/A1c; narrowed to A1a + K |
| D2 D-067 | [human] | Accepted AUF; pre-committed M1 checks, M2/M3 restrictions |
| D2 D-067 release | [human] | Released blocked A1a under the exact label; evaluation not authorized |
| D2 D-072 | [human] | Ordered eligibility-only K substitution (EWU, then EWC) |

The `[auto]` entries (for example D1 D-018 to D-022, D-032, D-033, D-037, D-039, D-042 to D-046,
D-048 to D-050;
D2 D-053 to D-059, D-061 to D-064, D-068 to D-071, D-073, D-074) implement conventions, record
stops or narrow scope conservatively. None of them lifts a stop or releases a result. Several
decision numbers are duplicated: D1 D-018 twice (D1 D-049); D2 D-052, D-067 and D-072 each have
an `[auto]` and a human entry, kept deliberately. D2 has no D-065 entry.

**Documents beat chat.** "The documents are the spec; chat messages never override them"
(AG; D1 D-015). In practice, human chat instructions were first written into the record, often
verbatim, and then executed. Examples: `docs/study2/D-060-human.md` (D2 D-060), the release
authorization JSON and `K-D072-human.json`. Human decisions recorded this way did override AG
text: D1 D-027 replaced the wording of hard stop 3, and D2 D-051 overrode the main-only and
autopilot rules.

**"Agents review; humans release."** This phrase is the author's summary; the repository has no
such sentence. The supporting rules are: no real walk-forward is launched by an agent (D2 D-060;
D-069: "Every real run requires explicit HumanLaunch; agent scratch is the sole real-fold
exception"); D-067 provides "no automatic release, receipt fabrication, BLOCKED deletion, or
software bypass"; and unsealing needs an explicit human command (P2 section 8). Agents and LLM
auditors diagnose and recommend; the release and launch steps carry a human decision record.

## 5. LLM roles and disclosure

| Actor (as recorded) | Generated | Verified / how | Source |
|---|---|---|---|
| Claude (Opus 5.5) + team | Kit v2: AG, TK, P1 defaults, TP, setup | Toolchain checked by kit author; team reviewed design | HO "kit v2"; LLM |
| Claude (Opus 5.5, claude.ai), relayed | Red-team reviews; v0.10/v0.11 amendment texts; course concepts; D-034/D-035 and D-040/D-041 requests; v1.1 instructions | Human approval; "approval is distinct from independent numerical replication" | LLM |
| Codex / GPT-6 | Nearly all code, tests, plans, evidence exports and docs, T00-T13 and Study 2 | Hand-computed tests, frozen judges, poisoning, hash/byte checks, quality gates (per session) | HO session log; LLM |
| Claude (Sonnet 5.5) | AU2 audit and scripts | Independent recomputation (marked [F]/[I]) | AU2 |
| Claude (independent session) + 3 helper agents | AUF audit and scripts | Auditor re-verified weight-bearing agent findings | AUF |
| Claude Code lead + Opus/Sonnet sub-agents | Final phase: `scripts/study2_eval/`, `scripts/study2_posthoc/`, RESULTS.md, POSTHOC.md, this note's first draft | Lead re-verified key numbers; numpy-only recomputation; Codex phase reviews | HO; `docs/review/` |
| Codex (gpt-6.2-sol, read-only) | Phase reviews | Recomputed numbers independently; findings fixed or answered | `docs/review/codex-phase*.md` |

Disclosure gaps: the Claude section of LLM is a "human-provided attribution". The repository
has no export of the claude.ai conversation (LLM). The "Team verification" section is still an
unfilled placeholder (LLM; HO "Study 1 human to-do"). LLM was compiled at Study 1 T13/v1.1;
Study 2 LLM use appears in the HO session entries (attributed to Codex / GPT-6 up to the human
runs) and in the audit headers. For the final research phase, HO records that Claude Code
(Opus/Sonnet sub-agents under a lead agent) wrote `scripts/study2_eval/`, `scripts/study2_posthoc/`
and the first governance draft, that the lead re-verified key numbers against saved artifacts,
and that Codex reviewed each phase read-only (`docs/review/`). This note was drafted by an AI
coding agent (Claude Code) from repository files and has not been checked by the human team.

## 6. Mapping to FINMA Guidance 08/2024 themes

The theme names follow the course's list. The mapping is the author's, not FINMA's. The FINMA
text is not in the repository, and no paragraph of it is cited or quoted.

| Theme | Control in this repository | Evidence | Residual gap |
|---|---|---|---|
| Robustness | Synthetic positive/negative controls; walk-forward OOS; cost, block, seed and weekday sensitivities; 2022 case; K transfer test | TP sections 7-8; P1 10.4-10.5; P2 sections 7, 9 | No forward-looking stress scenarios; K is "not independent future-time evidence" (P2 section 1); m9 weak sequence gate |
| Correctness | Test-first frozen judges; independent reference simulators; spot-check test; golden file; tolerances that are never loosened; external recomputation | AG "Frozen tests", "Testing rules"; `tests/reference/`; `tests/slow/test_spot_checks.py`; AUF A1-A6 | No CI (D1 D-017); evaluation ran on a dirty tree (AUF A9, m15) |
| Explainability | Exact vertex-share reporting; exposures and 2022 allocation case; HAC attribution for tripped policies | D1 D-028, D-044; DIAG check (c); REL | Neural controllers are not interpreted mechanistically; attribution is descriptive |
| Bias (statistical) | No look-ahead (R1/R2); dev-only tuning (R3); no cherry-picking (R5); placebo and "too good to be true" stop | AG; P1 section 11; D2 D-067 | Study 2 was designed after Study 1 results (P2 section 1); amendments followed observed synthetic failures (E2-E3, E8); demographic fairness does not apply to this data |
| Data | Committed hashed snapshot; total returns from raw prices plus dividends; inherited schema, split and calendar checks; sealed data | D1 D-010, D-013; ELIG; P2 sections 3, 8 | Vendor data are unofficial or current-vintage (D1 D-013; D2 D-057); CRLF manifest (M2) |
| Governance | Written policy and precedence; hard stops; `[auto]`/human decision log; independent audits; human launch and release; LLM disclosure | AG; D1; D2; AU2; AUF; LLM | Small team, no separate second line; the auditor model family also drafted the kit and amendments (LLM); duplicate decision IDs; team verification unfilled |

## 7. Mapping to the course recipe, step 6 (robustness)

The definition of step 6 used here (out-of-sample tests, stress scenarios, sanity checks) comes
from the brief for this note. The repository's own course summary lists a different "tuning
recipe" whose step 6 is a small hyperparameter search (`docs/COURSE_CONCEPTS.md`, concept 5).

- **Walk-forward OOS:** annual expanding folds 2013-2026, refit per fold, purged training
  exits and one continuous stitched simulation (P1 10.1-10.2; D1 D-037; AUF A2).
- **Synthetic controls:** overfit (the model must fit a small sample), last-day positive,
  sequence positive, pure-noise negative (TP sections 7-8; D1 D-022, D-025). In Study 2 also
  the Linear risk control and the nonlinear GJR-GARCH forecaster control (P2 sections 4 and 7;
  D2 D-063, D-064). Evidence: `results/controls/t06.json`, `t07.json`; `docs/study2/evidence/`.
- **Placebo:** 1,000 AR(1) random policies around the anchor, with percentile ranks used by
  hard stop 4 (P1 10.4; D1 D-042; DIAG).
- **Cost and block sensitivities:** costs at 2 and 10 bp without retraining; bootstrap block
  lengths 4 and 13 (P1 10.4-10.5; `results/final/cost_sensitivity.csv`,
  `results/final/confidence_intervals.csv`, `results/final/robustness.json`).
- **2022 stress case:** a fixed, pre-registered case year with allocations, exposures and the
  B-to-A shift (P1 10.5; D1 D-044; `results/final/case2022_*`). This is a historical case, not
  a hypothetical scenario.
- **Leakage and future-poisoning tests:** `tests/leakage/` (features, sleeves, normalizer,
  training, walk-forward, calibration, canary); Study 2 trained-state poisoning (D2 D-069) and
  real-data poisoning of all 140 A1a states (DIAG check (a)).
- **Independent recomputation:** frozen reference simulators (`tests/reference/`); T10
  completion audit (`scripts/diagnostics/verify_t10.py`; HO); bit-exact D-064 replay; AU2 and
  AUF recomputations; worker-count invariance (D1 D-034, D-035).

## 8. Limitations and caveats

1. **Design after seeing Study 1.** "A1 was designed after seeing Study 1's 2013-2026 test
   results. Its evidence on 2013-2026 is weaker" (P2 section 1; AUF m17).
2. **Pre-freeze amendments after observed control failures.** The v0.10/v0.11 changes,
   including the one-sided noise rule, came after synthetic control failures. They came before
   any real OOS data (D1 D-024, D-025). The A1b/A1c withdrawal followed the failed risk control
   (D2 D-066).
3. **Post-freeze amendments.** K now uses EWC under D-072 [human]. D-066 had stated "EWU/EWC
   stay sealed", and the historical K rule said "fail rather than replace a universe" (P2
   section 9). ELIG labels the substitution a post-freeze human amendment. The guarded K
   launcher and the EWC binding lie outside the freeze (M3; D2 D-070, D-074).
4. **Same-host runs and the CRLF manifest.** Study 2 runs are bound to one host and checkout
   because the frozen manifest hash fails on LF checkouts (M2; D2 D-067).
5. **The seal is software, not encryption.** Receipts can be forged by hand. The sealed files
   are tracked in Git (AUF m3; D2 D-052 [auto]).
6. **Provenance gaps.** Dirty trees for some evidence and for Study 1 evaluation (AUF m1, m2,
   m15, A9). Unknown T10 stop times (HO). A partly misleading exception message (DIAG).
7. **Human approval versus verification.** Several "human" texts were LLM-drafted and approved,
   not independently replicated (LLM). Team verification is not yet recorded.
8. **Study 2 inference is limited.** The registered evaluation exists (RESULTS.md) but rests on
   an A1a result released after hard stop 4 and on a K market substituted after the freeze; both
   are disclosed wherever the numbers appear. Reviewer independence is partial: the producing
   agents, the auditors and the reviewer are all LLMs; human decisions gate launches and releases, and the human team has not yet verified the results.
9. **Tooling.** Repository-wide Ruff still reports findings in the unchanged imported audit
   scripts. The fast-suite time target was missed in several sessions (HO session logs; D2
   D-059).

## Files cited

AGENTS.md; HANDOVER.md; docs/DECISIONS.md; docs/study2/DECISIONS.md; docs/PROTOCOL.md;
docs/study2/PROTOCOL.md; docs/TASKS.md; docs/TEST_PLAN.md; docs/COURSE_CONCEPTS.md;
docs/LLM_USE.md; docs/audit-claude-full.md; docs/study2/audit-claude.md;
docs/study2/a1a-block-diagnosis.md; docs/study2/a1a-D067-release.md;
docs/study2/K-D072-eligibility.md; docs/study2/RESULTS.md; docs/review/codex-phase1.md;
results/study2/evaluation/integrity.json; docs/study2/D-060-human.md; docs/study2/freeze.json;
docs/plans/T06-diagnosis.md; docs/study2/evidence/{forecaster-control, risk-linear,
risk-linear-replay, a1a-D067-diagnostics, a1a-D067-release-authorization, K-D072-human}.json;
results/study2/runs/A1a/BLOCKED.json; results/study2/runs/risk-linear/BLOCKED.json;
results/study2/eligibility/D072/{EWJ-corporate-action, EWU-verdict, EWC-verdict, selection,
launch-plan}.json; results/study2/releases/A1a-D067/hashes.json;
results/controls/{t06, t07}.json; results/runtime_estimate.json;
results/final/{cost_sensitivity.csv, confidence_intervals.csv, robustness.json, case2022_*}; configs/study2/protocol.lock; src/aatc/data/view.py; tests/leakage/;
tests/reference/; tests/slow/test_spot_checks.py; scripts/diagnostics/verify_t10.py;
scripts/study2_launch_K.py. Git commits and tags as cited in the text.
