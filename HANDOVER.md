# HANDOVER

Living status document. **Read at the start of every session; update at the end of every session.**
Humans and agents both write here. Keep "Current state" and "Next action" short and true;
history goes into the session log (append-only, newest first).

---

## Current state

- **Last updated:** 2026-11-20 by `<name>` (human)
- **Phase:** Specification complete (proposal v3 + `docs/PROTOCOL.md` draft v0.9). **No code yet.**
- **Protocol:** DRAFT, not frozen. `[CONFIRM]` items are still open (see Open questions).
- **Data snapshot:** not downloaded.
- **Branch:** `main` (empty scaffold expected after M0).
- **Health:** n/a

## Next action (exact)

> Run Codex prompt **M0 — Scaffold** from `docs/CODEX_PROMPTS.md` on branch `m0-scaffold`.

## Milestones

| ID | Milestone | Target date | Status | Branch | Reviewed by |
|---|---|---|---|---|---|
| M0 | Scaffold, config, DataView, CI | 2026-11-20 | todo | m0-scaffold | |
| M1 | Data download, snapshot, verify, calendar, returns (reference pattern) | 2026-11-21 | todo | m1-data | |
| M2a | Schedule + simulator: **tests + reference implementations first** (human checks expected values) | 2026-11-21 | todo | m2a-sim-tests | |
| M2b | Schedule + simulator: implementation until M2a tests pass (tests frozen) | 2026-11-22 | todo | m2b-sim-impl | |
| M3 | Sleeves, EW / static-optimal / passive, dev diagnostics, λ calibration | 2026-11-23 | todo | m3-sleeves | |
| M4a | Features + normalizer (test-first checkpoint, canary) | 2026-11-24 | todo | m4a-features | |
| M4b | Models, residual wrapper, trainer, controls | 2026-11-25 | todo | m4b-models | |
| M4c | Epoch calibration (dev only) | 2026-11-25 | todo | m4c-epochs | |
| **GATE** | **Human: freeze protocol (fill λ + epochs, `frozen: true`, `aatc protocol lock`, tag `protocol-freeze`)** | 2026-11-26 | todo | main | all |
| M5 | Walk-forward runner + full run | 2026-11-28 | todo | m5-walkforward | |
| M6a | Primary evaluation: metrics, bootstrap, placebo, ladder table | 2026-11-29 | todo | m6a-eval | |
| M6b | Robustness (κ, weekdays, seeds, concentration) + 2022 case study | 2026-11-30 | todo | m6b-robustness | |
| M7 | Report notebook, README, LLM-use appendix | 2026-12-03 | todo | m7-report | |
| — | Slides, rehearsal, final submission | 2026-12-06 | todo | — | |

Cut order if late (from the bottom): universe sensitivity → neural weekday retraining → flattened
variants → feature-permutation control. **Never cut:** data/simulator tests, leakage tests,
static-optimal, seed-ensemble, bootstrap + placebo.

## Open questions / blockers

1. **[CONFIRM]** Data cutoff 2026-11-13 (PROTOCOL §2).
2. **[CONFIRM]** Sleeve A: excess above the cap goes to SHY (PROTOCOL §5, D-011).
3. **[CONFIRM]** γ = 0 (PROTOCOL §8, D-007).
4. **[CONFIRM]** λ target volatility 10 % (PROTOCOL §9, D-006).
5. Who runs `aatc data download` (Codex sandbox may have no network)? → `<name>`.
6. Ask Prof. Gonon at the feedback session: is the notebook-report format fine with results loaded
   from `results/final/` (training not re-run inside the notebook)?

## Known issues

- none yet

## How to verify the current state

```bash
uv sync --all-extras
uv run pytest -m "not slow" -q
uv run ruff check . && uv run mypy src
uv run aatc data verify            # after M1
```

## Human review checklist (per milestone, before merge)

- [ ] Diff read in full for `data/`, `portfolio/`, `features/`, `walkforward.py`
- [ ] Tests listed in TEST_PLAN for the touched modules exist and are meaningful (not just "runs")
- [ ] No research number hard-coded outside `config.py`
- [ ] No access to post-2012 data in any dev-only path
- [ ] Session-log entry complete (incl. LLM-use fields)
- [ ] M2a: every hand-computed expected value checked by a human before M2b starts
- [ ] M2b: no M2a test was modified (`git diff m2a-sim-tests -- tests/` is empty); gap-attribution test understood
- [ ] M3: hand spot-check of sleeve weights for 2008-10-10, 2020-03-20, 2022-06-17
- [ ] M4a: canary test fails when the leak is present (try it once by hand)
- [ ] M4b: positive/negative controls behave as expected

---

## Session log (append-only, newest first)

<!-- Template — copy for every session

### YYYY-MM-DD · <milestone> · <agent/model or human name>
- **Goal:**
- **Done:**
- **Files changed:**
- **Verification:** commands run + results (e.g. `pytest -m "not slow"`: 142 passed)
- **Decisions made:** (link D-NNN)
- **Open questions raised:**
- **Next action:**
- **LLM use (for the course declaration):** tool + model · what it generated · what a human reviewed or changed
-->

### 2026-11-20 · Spec v1.1 · humans + Claude (Opus 5.5)
- **Goal:** apply spec-driven-development practices (Spec → Context → Plan → Small tasks → Tests → Review).
- **Done:** AGENTS.md: "documents are the spec", Environment (Windows/LF), patterns to copy, test-first
  for the critical core, plan required for schedule/strategies, ceremony matched to risk.
  CODEX_PROMPTS.md: M2 split into test-first M2a + implementation M2b; M4 split into M4a/M4b/M4c;
  M6 split into M6a/M6b; usage rules ("change the spec, not the chat"). Added `.gitattributes`, `CLAUDE.md`.
- **Decisions made:** D-015.
- **Next action:** M0.
- **LLM use:** Claude (Opus 5.5) proposed and wrote the changes; the team reviews them.

### 2026-11-20 · Spec · humans + Claude (Opus 5.5)
- **Goal:** prepare the repository kit for agent-driven implementation.
- **Done:** AGENTS.md, HANDOVER.md, docs/PROTOCOL.md (draft v0.9), docs/TEST_PLAN.md,
  docs/DECISIONS.md, docs/CODEX_PROMPTS.md.
- **Verification:** n/a (documents only).
- **Decisions made:** D-001 … D-014.
- **Open questions raised:** see the list above.
- **Next action:** M0.
- **LLM use:** Claude (Opus 5.5) drafted the kit from the team's proposal v3 and a red-team review;
  the team must review and confirm every `[CONFIRM]` item.
