# Project-wide LLM disclosure

This current declaration supplements the hash-preserved [earlier disclosure](LLM_USE.md).
It covers code, documentation, designs, debugging and reviews across the project.
Attributions below combine repository session logs and the owner's account; model
names are reported labels, not independently authenticated provider logs.

| Phase | Tools/models and contribution | Evidence and review status |
|---|---|---|
| Original research / Study 1 | Claude chat (claude.ai; recorded as Opus 5.5) supplied proposal reviews, the project kit, protocol and runtime amendment requests, and report wording. Codex implemented and tested the pipeline, calibration, evaluation and editorial releases. | The earlier disclosure records human-relayed Claude instructions and automated checks. The full chat export is unavailable; its model attribution is owner-reported. |
| Study 2 and preparatory designs | Codex generated implementations, tests, design drafts and integrity reviews. Claude Sonnet 5.5 conducted the D-066 audit; a separate Claude session (version not recorded) conducted the full audit accepted under D-067. Claude Code led Opus/Sonnet sub-agents on `study2_eval`, `study2_posthoc`, Study 2 RESULTS and POSTHOC, synthesis, FINAL v2.0 and the agentic-research draft. | [Agentic research](governance/agentic-research.md), [historical handover](history/HANDOVER_LOG.md) and [phase reviews](review/) distinguish work and reviews. The dirty forecaster manifest limitation remains disclosed in the archived summary. |
| Matthieu / course work | Matthieu directed 14 commits authored “Codex”; the author string records tool use, not an independent human author. Codex helped with notebooks, experiments, explanations and review. | The course research log and presentation export retain saved evidence, including the known validation boundary issue. [Human name and verification scope: TO BE COMPLETED.] |
| Study 5 design and implementation | Claude Code and Codex contributed design, implementation and review. Gemini in Antigravity (version not recorded) conducted the D-118 audit, produced the oracle script and implemented the amendment; implemented D-119 Family L and its isolated environment; addressed D-120; ran the official evaluation and authored the original RESULTS. The owner reports Claude Opus in Antigravity (version not recorded) reviewed the Phase B evaluation on 2026-11-29, and Gemini contributed D-124 release engineering. | [Historical handover](history/HANDOVER_LOG.md) and [decisions D-118–D-120 and D-124](course/DECISIONS.md) document the work; the repository record does not independently establish the owner-reported Opus review or Gemini's D-124 attribution. |
| Cross-phase Codex reviews | `gpt-6.2-sol` reviewed Study 2 phases and the final report; `gpt-6.1-terra` fact-checked a course note read-only, reporting its review incomplete. Codex Astra (exact model ID not recorded, high reasoning) implemented Study 5 A1-S. `gpt-6-luna` hit a quota limit and did no work. Other sessions say Codex or GPT-6 without an exact version. | [Phase and final reviews](review/) and [historical handover](history/HANDOVER_LOG.md) record these labels. Model labels do not imply independent research replication. |
| Current audit fixes | Codex / GPT-6 implemented provenance, bundle and post-hoc code, diagnostics and tests; Claude Code integrated and reviewed work where recorded. Three Study 5 red-team audits were conducted by Codex, Claude Code and Gemini (versions not recorded). The owner reports final examinations by Codex, Claude Code Opus and Gemini (versions not recorded). Gemini's external read-only audit motivated HAR-input and F1-ensemble checks; its unpublished numbers were reproduced before publication. | [D-121–D-125](course/DECISIONS.md), [historical handover](history/HANDOVER_LOG.md) and [HANDOVER](../HANDOVER.md) record fixes and checks; the repository record does not independently establish all final examinations or every integration attribution. Training-only diagnostic refits are declared in the post-hoc inventory. No new neural training, test-period fitting or test-driven recipe selection was performed. |

Review used code inspection, frozen-source and result hashes, leakage/poisoning tests,
stored-output re-evaluation, artifact-to-claim checks and agent red-team reports.
These checks test specified properties; they do not prove point-in-time data
availability, investment feasibility or a complete absence of mistakes. Multiple
LLM reviews are not multiple independent human verifications. No unrecorded human
review is claimed.

**Team declaration to complete before submission:**

- [TEAM MEMBERS AND RESPONSIBILITIES: TO BE COMPLETED BY THE TEAM.]
- [HUMAN VERIFICATION: name, date, files/results personally checked, commands run,
  unresolved concerns and sign-off: TO BE COMPLETED.]
- [MISSING TOOL/MODEL ATTRIBUTIONS OR CHAT RECORDS: TO BE CONFIRMED BY THE TEAM.]
