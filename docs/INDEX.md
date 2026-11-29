# Documentation Index

Complete map of current and archived documentation across the project. All Study 1, Study 2,
and Study 5 locked protocols are preserved as freeze-time snapshots.

The [results inventory](../results/README.md) maps study outputs and explains the frozen evidence guard.

STEP 0b (D-126) updates the D-118/D-120 chronology, v2.0 label, references,
attribution, results, course and launch wording, and post-hoc output inventory.
The current FINAL summary includes the research question, study and six-step tables,
overfitting and provenance; its claims registry and test exclude references and citation years.

---

## Current Grader-Facing Entry Points

| Document | Purpose |
|---|---|
| [`02_final_report.html`](../02_final_report.html) / [`02_final_report.ipynb`](../02_final_report.ipynb) | **Main report** (course six-step recipe; every number and figure computed from committed files, offline, no retraining) |
| [`README.md`](../README.md) | Main project overview, headline findings, setup, reproduction levels, testing, and key references |
| [`START_HERE.md`](../START_HERE.md) | Step-by-step quick-start commands for inspection, bundle re-evaluation, post-hoc diagnostics, and tests |
| [`docs/FINAL.md`](FINAL.md) | Current all-study executive summary (Study 1, Study 2, Matthieu's course work, and Study 5) |
| [`docs/ITERATION.md`](ITERATION.md) | Chronological research narrative separating pre-test development from post-hoc exploration |
| [`docs/LLM_USE_PROJECT.md`](LLM_USE_PROJECT.md) | Project-wide LLM-use disclosure across all studies and agents, with the team and human-verification statement (current declaration; the root `llm_use.md` and `docs/LLM_USE.md` are hash-locked archives) |
| [`docs/INDEX.md`](INDEX.md) | This documentation map |
| [`docs/ARCHITECTURE.md`](ARCHITECTURE.md) | Package layout, data flow, CLI/launchers, locks, bundle design, and test suite architecture |
| [`CHANGELOG.md`](../CHANGELOG.md) | Release history (`v1.0`, `v1.1`, `v2.0`, upcoming `v3.0`) with decision IDs |
| [`HANDOVER.md`](../HANDOVER.md) | Concise current release-candidate status and verification summary |

---

## Study 5 (French 49 Industries, 1926–2025 — Current Main Study)

| Document | Status | Purpose |
|---|---|---|
| [`docs/study5/RESULTS.md`](study5/RESULTS.md) | Current | Complete confirmatory (`0/17` Holm-adjusted), descriptive, annual, and post-hoc Study 5 report |
| [`docs/study5/POSTHOC.md`](study5/POSTHOC.md) | Current | Scope, definitions, and reproduction commands for `results/study5/posthoc/` exploratory diagnostics |
| [`docs/study5/STATUS.md`](study5/STATUS.md) | Current | Guide to reading locked freeze-time protocol snapshots alongside D-118, D-120, D-122, and D-123 |
| [`docs/study5/D-118-correction.md`](study5/D-118-correction.md) | Current | D-120 retraction of the `exact_ceq_simplex` power-upper-bound rationale for the D-118 control amendment |
| [`docs/study5/RUNTIME.md`](study5/RUNTIME.md) | Current | Measured wall times for all official Study 5 runs, post-hoc scripts, and the fast test suite |
| [`docs/study5/IMPLEMENTATION_NOTES.md`](study5/IMPLEMENTATION_NOTES.md) | Current | Implementation qualifications (`rho` rounding, RSS telemetry, `float32` RF, control noise costs, F1/HAR notes) |
| [`docs/study5/PROTOCOL.md`](study5/PROTOCOL.md) | **Locked snapshot** | Freeze B + D-118 core Study 5 protocol (SHA-256 locked in `configs/study5.lock`) |
| [`docs/study5/PROTOCOL_FAMILY_L.md`](study5/PROTOCOL_FAMILY_L.md) | **Locked snapshot** | Freeze L-B classical ML Family L protocol (SHA-256 locked in `configs/study5_family_l.lock`) |
| [`docs/study5/PLAN.md`](study5/PLAN.md) | Historical | Original pre-execution Study 5 implementation plan (superseded CLI notes flagged in top banner) |
| [`results/study5/bundle/README.md`](../results/study5/bundle/README.md) | Current | Instructions for clean-clone byte-exact verification and re-evaluation from the 18.4 MB bundle |
| [`results/study5/posthoc/README.md`](../results/study5/posthoc/README.md) | Current | Inventory and exploratory labelling of `results/study5/posthoc/` outputs |
| [`scripts/maintenance/local_cleanup.ps1`](../scripts/maintenance/local_cleanup.ps1) | Current | Local cleanup of caches, raw runs and review leftovers: dry run by default, `-Apply`, verified `-BackupPath` backups; see the owner merge plan in `HANDOVER.md` |
| [`results/README.md`](../results/README.md), [`results/study5/README.md`](../results/study5/README.md) | Current | Inventory of every results folder, the study it belongs to and which folders are local-only caches (D-128) |
| [`results/study5/posthoc/tuning_curves.csv`](../results/study5/posthoc/tuning_curves.csv) | Current | Development-fold tuning curves (validation/train value per epoch) exported read-only from the local tuning runs; used by the final report |
| [`docs/course/DECISIONS.md`](course/DECISIONS.md) | Current | Decision log `D-096` through `D-125` covering branch `egor/continue` and `egor/audit-fixes` |

---

## Study 1 (ETF Sleeves, 2013–2026 — Frozen Archive `v1.0` / `v1.1`)

| Document | Status | Purpose |
|---|---|---|
| [`notebooks/report.html`](../notebooks/report.html) | **Locked archive** | Offline standalone executed Study 1 report (`v1.1`, hash-locked in `docs/release_v1_1.json`) |
| [`notebooks/report.ipynb`](../notebooks/report.ipynb) | **Locked archive** | Executed Study 1 Jupyter notebook (`v1.1`, hash-locked; never execute in place) |
| [`docs/PROTOCOL.md`](PROTOCOL.md) | **Locked archive** | Frozen Study 1 protocol (`v1.0`, hash-locked in `configs/protocol.lock`) |
| [`docs/DECISIONS.md`](DECISIONS.md) | **Locked archive** | Study 1 decision log (`D-001`–`D-047`, hash-locked in `docs/release_v1_1.json`) |
| [`docs/LLM_USE.md`](LLM_USE.md) | **Locked archive** | Study 1 `v1.1` LLM disclosure (superseded for the full project by `docs/LLM_USE_PROJECT.md`) |
| [`llm_use.md`](../llm_use.md) | **Locked archive** | Root Study 1 `v1.1` LLM summary (hash-locked; see `docs/LLM_USE_PROJECT.md` for full project) |
| [`docs/TASKS.md`](TASKS.md) | Historical | Study 1 T00–T13 task specification |
| [`docs/TEST_PLAN.md`](TEST_PLAN.md) | Historical | Study 1 test specification |
| [`docs/COURSE_CONCEPTS.md`](COURSE_CONCEPTS.md) | Historical | Course concept mapping supplied during Study 1 |
| [`docs/presentation/slides_outline.md`](presentation/slides_outline.md) | **Guarded archive** | Study 1 `v1.1` slide outline (11 slides + 18 figures in `docs/presentation/`) |
| [`docs/presentation/qa_prep.md`](presentation/qa_prep.md) | **Guarded archive** | Study 1 `v1.1` oral presentation Q&A notes |

---

## Study 2 (`1/N` Anchor A1a, Sealed Canada K, Daily Vol Forecaster — Frozen Archive `v2.0`)

| Document | Status | Purpose |
|---|---|---|
| [`docs/FINAL_v2.0.md`](FINAL_v2.0.md) | Archived | v2.0 summary as of `68acec8` (v2.0 plus the D-096 archive link) |
| [`docs/study2/RESULTS.md`](study2/RESULTS.md) | Archived | Study 2 registered evaluation report (A1a, K = EWC, daily HAR vs LSTM forecaster, integrity) |
| [`docs/study2/POSTHOC.md`](study2/POSTHOC.md) | Archived | Study 2 post-hoc analyses (2A volatility-managed SPY, 2B robust static anchors) |
| [`docs/study2/PROTOCOL.md`](study2/PROTOCOL.md) | **Locked archive** | Study 2 frozen protocol (`D-066`, hash-locked in `docs/study2/freeze.json`) |
| [`docs/study2/DECISIONS.md`](study2/DECISIONS.md) | Archived | Study 2 decision log (`D-048`–`D-080`) |
| [`docs/synthesis.md`](synthesis.md) | Archived | Study 1 + Study 2 synthesis against Prof. Gonon's 6-step recipe |
| [`docs/audit-claude-full.md`](audit-claude-full.md) | Archived | Independent Study 1 + pre-launch Study 2 leakage/control audit |
| [`docs/study2/audit-claude.md`](study2/audit-claude.md) | Archived | Independent Study 2 failed-controls audit (`D-066`) |
| [`docs/study2/a1a-D067-release.md`](study2/a1a-D067-release.md) | Archived | Human release record for A1a after hard stop 4 and leakage checks (`D-067`) |
| [`docs/study2/a1a-block-diagnosis.md`](study2/a1a-block-diagnosis.md) | Archived | Technical diagnosis of the A1a hard-stop trigger |
| [`docs/study2/K-D072-eligibility.md`](study2/K-D072-eligibility.md) | Archived | Sealed market eligibility audit selecting EWC over split-failing EWJ/EWU (`D-072`) |
| [`docs/study2/FEASIBILITY.md`](study2/FEASIBILITY.md) | Archived | Study 2 runtime/memory feasibility analysis |
| [`docs/study2/PLAN.md`](study2/PLAN.md) | Archived | Study 2 implementation plan |
| [`docs/study2/LAUNCH.md`](study2/LAUNCH.md) | Historical | Study 2 pre-launch Windows run instructions |
| [`docs/study2/STAGE2_RUNTIME.md`](study2/STAGE2_RUNTIME.md) | Historical | Study 2 stage-2 runtime projections |
| [`docs/study2/D-060-human.md`](study2/D-060-human.md) | Historical | Human resolution record for Study 2 `D-060` |
| [`docs/study2/history/STAGE1_HANDOVER.md`](study2/history/STAGE1_HANDOVER.md) | Historical | Study 2 stage-1 review handover |

---

## Matthieu's Course Work (`course/foundation`)

| Document | Status | Purpose |
|---|---|---|
| [`docs/course/WHAT_MATTHIEU_DID.md`](course/WHAT_MATTHIEU_DID.md) | Current | Independent summary and leakage audit of all `course/foundation` experiments |
| [`tests/integration/test_final_report_notebook.py`](../tests/integration/test_final_report_notebook.py) | Current | Checks saved outputs of the report and executes it from a clean checkout without the local runs (slow marker, about 35 s, also run in CI) |
| [`01_foundation.ipynb`](../01_foundation.ipynb) | Working notebook | Teaching notebook with 126-day buffered splits and Study 1 baseline verification |
| [`docs/COURSE_HANDOFF.md`](COURSE_HANDOFF.md) | Historical | Classmate handover for the `course/foundation` branch |
| [`docs/COURSE_RESEARCH.md`](COURSE_RESEARCH.md) | Historical | Pre-Study-5 course research record (Experiments A–E) |
| [`docs/COURSE_REGULARISATION.md`](COURSE_REGULARISATION.md) | Historical | Course regularisation experiment write-up |
| [`docs/COURSE_ECONOMIC_RESULTS.md`](COURSE_ECONOMIC_RESULTS.md) | Historical | Course economic-screen experiment write-up |
| [`docs/COURSE_EXPANDED_RESULTS.md`](COURSE_EXPANDED_RESULTS.md) | Historical | Course expanded multi-metric screen write-up |
| [`docs/COURSE_SHARE_AUDIT.md`](COURSE_SHARE_AUDIT.md) | Historical | Course numerical-replay quality-control audit |
| [`docs/COURSE_TRANSFER.md`](COURSE_TRANSFER.md) | Historical | Git-ancestry transfer record from ZIP checkout |
| [`course/regularisation/README.md`](../course/regularisation/README.md) | Historical | Index of saved course regularisation scripts and artifacts |
| [`course/presentation_export/README.md`](../course/presentation_export/README.md) | Archived | README and validation-boundary caveat for `02_allocation_project.ipynb` |
| [`course/presentation_export/RESEARCH_LOG.md`](../course/presentation_export/RESEARCH_LOG.md) | Archived | Exploratory research log for Matthieu's presentation notebook |

---

## Archived Unexecuted Designs (Studies 3, 4, and Earlier Deep-Hedging Study 5)

| Document | Status | Purpose |
|---|---|---|
| [`docs/archive/study3/PROTOCOL.md`](archive/study3/PROTOCOL.md) & [`PLAN.md`](archive/study3/PLAN.md) & [`DECISIONS.md`](archive/study3/DECISIONS.md) | Archived draft | Study 3 (A2 synthetic pretraining) — design only, not executed |
| [`docs/archive/study4/PROTOCOL.md`](archive/study4/PROTOCOL.md) & [`PLAN.md`](archive/study4/PLAN.md) | Archived draft | Study 4 (conditional autoencoder on 49 industries) — design only, not executed |
| [`docs/study4/data-audit-french.md`](study4/data-audit-french.md), [`data-audit-macro.md`](study4/data-audit-macro.md), [`data-audit-intl.md`](study4/data-audit-intl.md) | Archived draft | Stage-1 data audits reused by Study 5 |
| [`docs/archive/study45/DECISIONS.md`](archive/study45/DECISIONS.md) & [`human-instruction.md`](archive/study45/human-instruction.md) | Archived draft | Decision log (`D-081`–`D-095`) and human scope instructions for Study 4/5 drafts |
| [`docs/archive/study5-deep-hedging/PROTOCOL.md`](archive/study5-deep-hedging/PROTOCOL.md), [`PLAN.md`](archive/study5-deep-hedging/PLAN.md), [`data-audit-spy-vix.md`](archive/study5-deep-hedging/data-audit-spy-vix.md), [`codex-study5.md`](archive/study5-deep-hedging/codex-study5.md) | Archived draft | Superseded deep-hedging Study 5 draft archived under `D-096` |
| [`docs/archive/study1-kit/README.md`](archive/study1-kit/README.md) & [`setup.ps1`](archive/study1-kit/setup.ps1) | Archived | Superseded Study 1 Windows bootstrapper moved during `v3.0` cleanup |

---

## Governance, Maintenance, Reviews, Plans & History

| Document / Directory | Purpose |
|---|---|
| [`docs/governance/AGENTS.md`](governance/AGENTS.md) | Full autonomous-agent operating policy and research-integrity rules (`R1`–`R10`) |
| [`docs/governance/agentic-research.md`](governance/agentic-research.md) | Case study of the multi-agent research workflow across Studies 1–2 |
| [`docs/maintenance/release-cleanup.md`](maintenance/release-cleanup.md) | Complete 1,080-file release inventory, cleanup actions, hygiene scans, and naming standard |
| [`docs/maintenance/prune-report.md`](maintenance/prune-report.md) | Earlier Phase B repository size and blob-history audit |
| [`docs/history/HANDOVER_LOG.md`](history/HANDOVER_LOG.md) | Complete chronological session handover archive moved out of root `HANDOVER.md` |
| [`docs/review/`](review/codex-final.md) | Independent read-only Codex review transcripts (`codex-phase1` through `codex-final`) |
| [`docs/plans/`](plans/audit-text.md) | 37 task-level implementation and review plans (T00–T13, Study 2, course, audit) |
| [`docs/final_claims.json`](final_claims.json) | Machine-checked numeric claim registry verified by `tests/integration/test_final_claims.py` |
