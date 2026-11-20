# HANDOVER

Living status document. The agent reads it at the start of every session and updates it after
every task. A fresh thread must be able to resume from this file alone.
If the agent hits a hard stop, it puts a `## ⛔ BLOCKED` section at the very top of this file.

---

## Current state

- **Last updated:** 2026-11-20 by setup (kit v2)
- **Next task:** T00 — Foundation (see `docs/TASKS.md`)
- **Protocol:** pre-registered v0.9, not frozen (frozen automatically in T08)
- **Data snapshot:** not downloaded yet (T01)
- **Latest run_id:** —

## Tasks

| Task | Title | Status | Commit | Notes |
|---|---|---|---|---|
| T00 | Foundation | todo | | |
| T01 | Data | todo | | |
| T02 | Schedule + simulator: tests first | todo | | frozen test commit |
| T03 | Schedule + simulator: implementation | todo | | |
| T04 | Sleeves, static policies, dev diagnostics, λ | todo | | |
| T05 | Features + normalizer (test-first) | todo | | frozen test commit |
| T06 | Models, trainer, controls | todo | | |
| T07 | Epoch calibration | todo | | |
| T08 | Protocol freeze | todo | | tag protocol-freeze |
| T09 | Walk-forward implementation | todo | | runtime estimate |
| T10 | Walk-forward real run | todo | | run_id |
| T11 | Primary evaluation | todo | | |
| T12 | Robustness + 2022 case study | todo | | |
| T13 | Report, reproducibility, final review | todo | | tag v1.0 |

## Frozen test commits

| Task | Commit | Test files |
|---|---|---|
| T02 | | |
| T05 | | |

## Key numbers (filled as they become available)

- Sample start date (T05):
- Control results (T06):
- λ and epochs (T04, T07, frozen in T08):
- Runtime estimate (T09) / actual wall time (T10):
- Primary estimates, neutral wording (T11):

## Open issues (non-blocking)

- none

---

## Session log (append-only, newest first)

<!-- Template — one entry per task or session

### YYYY-MM-DD · Txx · <agent/model>
- **Done:**
- **Files changed:**
- **Verification:** exact commands + results
- **Decisions:** D-NNN (mark [auto] ones)
- **LLM use (course declaration):** tool + model · what it generated · what was verified and how
-->

### 2026-11-20 · kit v2 · Claude (Opus 5.5) + team
- **Done:** kit v2 for full-autopilot execution: AGENTS.md, docs/TASKS.md, PROTOCOL (defaults accepted),
  TEST_PLAN, DECISIONS D-001…D-017, pre-made pyproject/conftest/smoke test/protocol.yaml, setup.ps1.
- **Verification:** toolchain validated by the kit author (ruff, mypy, pytest, dependency resolution);
  `setup.ps1` re-runs the checks on the target machine.
- **LLM use:** Claude (Opus 5.5) wrote the kit from the team's proposal v3 and red-team reviews; the team
  reviewed the design decisions.
