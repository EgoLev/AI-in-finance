# Project-wide LLM disclosure

This current declaration supplements the hash-preserved [earlier disclosure](LLM_USE.md).
It covers code, documentation, designs, debugging and reviews across the project.
Attributions below combine repository session logs and the owner's account; model
names are reported labels, not independently authenticated provider logs.

| Phase | Tools/models and contribution | Evidence and review status |
|---|---|---|
| Original research / Study 1 | Claude chat (claude.ai; recorded as Opus 5.5) supplied proposal reviews, the project kit, protocol and runtime amendment requests, and report wording. Codex implemented and tested the pipeline, calibration, evaluation and editorial releases. | The earlier disclosure records human-relayed Claude instructions and automated checks. The full chat export is unavailable; its model attribution is owner-reported. |
| Study 2 and preparatory designs | Codex generated implementations, tests, design drafts and integrity reviews; Claude chat contributed design/review instructions. | Decision logs, receipts and saved reports distinguish executed work from drafts. The dirty forecaster manifest limitation remains disclosed in the archived summary. |
| Matthieu / course work | Matthieu directed 14 commits authored “Codex”; the author string records tool use, not an independent human author. Codex helped with notebooks, experiments, explanations and review. | The course research log and presentation export retain saved evidence, including the known validation boundary issue. [Human name and verification scope: TO BE COMPLETED.] |
| Study 5 design and implementation | Claude Code, including Opus and Sonnet sub-agents, and Codex helped write/review design, code, tests, launchers and documentation. Gemini / Antigravity contributed reviews and work including Family L and the control-amendment discussion. The owner also reports Opus in Antigravity. | Decisions and review documents preserve changes and disagreements. [Exact Opus-in-Antigravity version, dates and task attribution: TO BE COMPLETED; not independently established by the repository.] |
| Cross-phase Codex reviews | Recorded session labels include GPT-6, GPT-6.1 Terra, GPT-6 Sol and Astra (high reasoning). A Luna invocation encountered a quota limit and is not credited with completed work. Exact provider versions are unavailable where logs only say “Codex.” | Model labels do not imply independent research replication. Session logs and review artifacts identify completed tasks where available. |
| Current audit fixes | Codex / GPT-6 implemented provenance/bundle/post-hoc diagnostics, disclosure and text fixes, claims coverage and tests. Gemini's external read-only audit motivated HAR-input and F1-ensemble checks; its unpublished numbers were reproduced before publication. | Automated lint, typing, fast tests, locks and claims checks are recorded in HANDOVER. Training-only diagnostic refits are declared in the post-hoc inventory. No new neural training, test-period fitting or test-driven recipe selection was performed. |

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
