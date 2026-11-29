# Project-wide LLM disclosure

This current declaration supplements the hash-preserved [earlier disclosure](LLM_USE.md).
It covers code, documentation, designs, debugging and reviews across the project.
Attributions below combine repository session logs and the owner's account; model
names are reported labels, not independently authenticated provider logs.

| Phase | Tools/models and contribution | Evidence and review status |
|---|---|---|
| Original research / Study 1 | Claude chat (claude.ai; recorded as Opus 5.5) supplied proposal reviews, the project kit, protocol and runtime amendment requests, and report wording. Codex implemented and tested the pipeline, calibration, evaluation and editorial releases. | The earlier disclosure records human-relayed Claude instructions and automated checks. The full chat export is unavailable; its model attribution is owner-reported. |
| Study 2 and preparatory designs | Codex generated implementations, tests, design drafts and integrity reviews. Claude Sonnet 5.5 conducted the D-066 audit; a separate Claude session (version not recorded) conducted the full audit accepted under D-067. Claude Code led Opus/Sonnet sub-agents on `study2_eval`, `study2_posthoc`, Study 2 RESULTS and POSTHOC, synthesis, FINAL v2.0 and the agentic-research draft. | [Agentic research](governance/agentic-research.md), [historical handover](history/HANDOVER_LOG.md) and [phase reviews](review/) distinguish work and reviews. The dirty forecaster manifest limitation remains disclosed in the archived summary. |
| Matthieu / course work | Matthieu directed 14 commits authored “Codex”; the author string records tool use, not an independent human author. Codex helped with notebooks, experiments, explanations and review. | The course research log and presentation export retain saved evidence, including the known validation boundary issue. The human member for this phase is Matthieu Alfter, who directed the work, ran the screens on their own machine and reviewed the results; see [Team](#team-and-responsibilities). |
| Study 5 design and implementation | Claude Code and Codex contributed design, implementation and review. Gemini in Antigravity (version not recorded) conducted the D-118 audit, produced the oracle script and implemented the amendment; implemented D-119 Family L and its isolated environment; addressed D-120; ran the official evaluation and authored the original RESULTS. The owner reports Claude Opus in Antigravity (version not recorded) reviewed the Phase B evaluation on 2026-11-29, and Gemini contributed D-124 release engineering. | [Historical handover](history/HANDOVER_LOG.md) and [decisions D-118–D-120 and D-124](course/DECISIONS.md) document the work; the repository record does not independently establish the owner-reported Opus review or Gemini's D-124 attribution. |
| Cross-phase Codex reviews | `gpt-6.2-sol` reviewed Study 2 phases and the final report; `gpt-6.1-terra` fact-checked a course note read-only, reporting its review incomplete. Codex Astra (exact model ID not recorded, high reasoning) implemented Study 5 A1-S. `gpt-6-luna` hit a quota limit and did no work. Other sessions say Codex or GPT-6 without an exact version. | [Phase and final reviews](review/) and [historical handover](history/HANDOVER_LOG.md) record these labels. Model labels do not imply independent research replication. |
| Current audit fixes | Codex / GPT-6 implemented provenance, bundle and post-hoc code, diagnostics and tests; Claude Code integrated and reviewed work where recorded. Three Study 5 red-team audits were conducted by Codex, Claude Code and Gemini (versions not recorded). The owner reports final examinations by Codex, Claude Code Opus and Gemini (versions not recorded). Gemini's external read-only audit motivated HAR-input and F1-ensemble checks; its unpublished numbers were reproduced before publication. | [D-121–D-125](course/DECISIONS.md), [historical handover](history/HANDOVER_LOG.md) and [HANDOVER](../HANDOVER.md) record fixes and checks; the repository record does not independently establish all final examinations or every integration attribution. Training-only diagnostic refits are declared in the post-hoc inventory. No new neural training, test-period fitting or test-driven recipe selection was performed. |
| D-126 text corrections | Codex (version not recorded; commit `49c1f7a` co-author) corrected chronology, references, AI attribution and report wording. | [D-126](course/DECISIONS.md) records the corrections and claim checks. |
| D-127 team declaration | AI agent (tool/version not recorded) drafted the team roles and human-verification statement from recorded work. | [D-127](course/DECISIONS.md) distinguishes recorded approvals from independent human verification. |
| D-128 archive and navigation | AI agent (tool/version not recorded) moved unexecuted drafts, corrected navigation and exported saved tuning curves without fitting. | [D-128](course/DECISIONS.md) records the moves and artifact checks. |
| D-129 final report and release tooling | AI agent (tool/version not recorded) generated the final notebook/HTML, its execution test, CI changes and local cleanup tooling. | [D-129](course/DECISIONS.md) and the commit history record automated verification; the owner executed cleanup on 2026-11-29 and the tool was removed under D-130. |
| Final examinations and D-130 corrections | The owner reports final examinations by Codex, Claude Code Opus and Gemini (versions not recorded). Codex (version not recorded) verified the reported defects and corrected the confirmed release-candidate issues. | [D-130](course/DECISIONS.md) records this round; examinations are AI reviews, not independent human verification. |

Review used code inspection, frozen-source and result hashes, leakage/poisoning tests,
stored-output re-evaluation, artifact-to-claim checks and agent red-team reports.
These checks test specified properties; they do not prove point-in-time data
availability, investment feasibility or a complete absence of mistakes. Multiple
LLM reviews are not multiple independent human verifications. No unrecorded human
review is claimed.

## Team and responsibilities

**Egor Levashenko** (GitHub `EgoLev`), project lead.
Defined the research questions and the continuation Study 1 → Study 2 → Study 5. Made and approved every `[human]` decision in the [decision log](course/DECISIONS.md): study scope and freezes, keeping Matthieu's ideas as Study 5 family M, adding the classical-ML ladder, the D-118 post-failure control amendment and the runtime decisions. Designed and orchestrated the multi-agent workflow (implementing agent versus independent reviewers, red-team audits, final examinations). Launched the registered Study 1, Study 2 and Study 5 training, control, pre-test and test runs on their own hardware and monitored it. Reviewed agent reports, control verdicts, tuning tables, receipts and results before approving each next step, and decided what to accept, fix, document or defer after each audit.

**Matthieu Alfter.**
Identified the train/validation overlap caused by the 126-day lookback and introduced the buffered split. Investigated overfitting with per-epoch train/validation curves. Designed and ran the regularisation, priority, expanded and economic screens (turnover penalty, Sharpe loss, regimes, direction classifier, dropout/size) on their own machine. Built `01_foundation.ipynb` and the course presentation export. These ideas became Study 5 family M. The 14 commits authored “Codex” are Matthieu's work: Matthieu directed Codex to write them, so the author string records the tool.

**AI tools wrote most of the code and much of the text of this repository under the team's direction, as documented phase by phase in the table above. The team takes responsibility for all content.**

## Human verification

The record supports only the following human verification: approval of each decision and next step; inspection of control verdicts, tuning tables, receipts and status outputs; reading and challenging agent reports; and commissioning independent audits and acting on their findings. The repository does not document manual recomputation of results or line-by-line human review of the code. Correctness checks rest on automated tests, hash and lock checks, and independent AI reviews, which are not independent human verification.

## Records not available

Some chat exports and exact model versions are not preserved; the table above says “version not recorded” or “owner-reported” where this applies. No unrecorded attribution is claimed.

## Optional sign-off

- Egor Levashenko, date: ______
- Matthieu Alfter, date: ______
