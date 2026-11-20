# Autopilot mode

Autopilot lets one Codex thread execute several tasks from `docs/CODEX_PROMPTS.md` in sequence.
It stops only at **hard stops** — the points where a human must check something before work may continue.
Manual mode (one task per thread) remains valid; both follow AGENTS.md.

## Segments and human checkpoints

| Segment | Branch | Tasks, in order | Prerequisite | Ends with (human checkpoint) |
|---|---|---|---|---|
| S1 | `auto/s1` | M0 → M1 → M2a | kit committed on `main` | **Stop 1:** data snapshot present? M2a expected values checked by a human |
| S2 | `auto/s2` | M2b → M3 → M4a (step 1 only: tests) | S1 merged; snapshot committed | **Stop 2:** sleeve spot-checks, dev report, λ, feature tests approved |
| S3 | `auto/s3` | M4a (step 2) → M4b → M4c | S2 merged | **Stop 3 = GATE:** controls, epochs, `[CONFIRM]` items, protocol freeze by humans |
| S4 | `auto/s4` | M5 → M6a → M6b → M7 | protocol frozen and tagged `protocol-freeze` | **Stop 4:** final review, golden file approval, report notebook |

Within a segment, every "wait for my go" in a task prompt is replaced by the plan-file rule below.
Every explicit STOP inside a task is honored **only** where it coincides with a checkpoint in this table,
plus the hard stops below.

## Autopilot rules (for the agent)

For each task of the segment, in order:

0. **Skip finished tasks:** if HANDOVER.md marks the task as done (e.g. M0 completed in manual mode),
   only re-run its acceptance checks; if they pass, go to the next task; if not, hard stop.
1. **Re-read** AGENTS.md (at least "Research-integrity rules"), HANDOVER.md and the task's prompt block in
   `docs/CODEX_PROMPTS.md`. Do not rely on memory of earlier tasks in this thread.
2. **Plan to file:** write the plan to `docs/plans/<task>.md` (files, functions, tests, risks) and check it
   against PROTOCOL.md and TEST_PLAN.md. In autopilot this replaces "wait for my go".
3. **Implement** the task exactly as its prompt says. Nothing more (no scope creep).
4. **Verify:** run the task's acceptance checks. Fix failures; at most 3 fix attempts per failing check.
5. **Self-review** the task's diff with the checklist of the Review prompt; fix every blocker.
6. Record the task's proposed commit(s) under 'Pending commits' in HANDOVER.md; never run git write commands.
7. Continue with the next task of the segment.

Never run tasks outside the segment. Never merge, push, tag, or edit `configs/protocol.lock`.

## Hard stops

Stop immediately, write a **STOP REPORT** at the top of HANDOVER.md (template below), and end the turn if:

- the segment is complete;
- an acceptance check still fails after 3 attempts;
- continuing would require modifying a test approved at an earlier stop, editing the protocol,
  weakening a tolerance, or skipping/xfail-ing a test;
- the protocol is ambiguous or contradictory (AGENTS.md R10);
- network access or a human-only action is required and not available
  (exception in S1: if `aatc data download` cannot run, record the exact command, skip the slow tests,
  and continue with M2a, which needs only synthetic data);
- a positive control fails (M4b), or any result looks too good to be true
  (e.g. ΔSharpe > 0.5 or a placebo percentile > 99 %);
- M5: after the implementation and the synthetic mini run pass, stop before the real run; the human
  commits (walkforward refuses a dirty tree), then the run continues in a new thread;
- M5: the estimated full walk-forward runtime exceeds **4 hours** on this machine
  (below that, the full run is pre-authorized).

## STOP REPORT template (top of HANDOVER.md)

```markdown
## ⛔ STOP REPORT — <segment> — <date>
- **Reason:** segment complete | check failing | needs human action | ambiguity | suspicious result
- **Tasks done:** <ids + proposed commits>
- **Tasks not done:** <ids>
- **Human must check before the next segment:**
  1. <file or command> — <what to verify>
- **Commands the human must run:** <exact commands, e.g. data download>
- **Test summary:** fast <n passed/failed>, slow <n passed/failed/skipped>, ruff, mypy
- **Open questions:** <list>
```

## Starting a segment (human)

```powershell
git checkout main
git pull
git checkout -b auto/s1          # s2, s3, s4 for later segments
```

Then open a **new Codex thread** and paste the segment prompt below.

## Segment prompt (paste into a new thread; change the segment id)

```text
AUTOPILOT — segment S1.

Read AGENTS.md, HANDOVER.md and docs/AUTOPILOT.md first. We are on branch auto/s1.
Execute the tasks listed for S1 in docs/AUTOPILOT.md, in order, following the
"Autopilot rules" for each task and the "Hard stops" exactly. The task prompts are the
blocks in docs/CODEX_PROMPTS.md. Record proposed commits in HANDOVER.md; never run git write commands.
When you stop, write the STOP REPORT at the top of HANDOVER.md and end with
a short summary of the report.
```

For **S3**, add this line: `M4a step 1 (the tests) was approved at Stop 2; start with M4a step 2.`

## What the human does at each stop

1. Run the commands under 'Pending commits', then clear that section.
2. Read the STOP REPORT and run every command it lists (e.g. `uv run aatc data download`, then commit the snapshot).
3. Run the checks yourself: `uv run pytest -q; uv run ruff check .; uv run mypy src`.
4. Verify that approved tests were not modified in this segment (must print nothing):
   `git diff --diff-filter=M --name-only main auto/sN -- tests/`
5. Run the **Review prompt** from CODEX_PROMPTS.md in a fresh thread on `auto/sN`; fix blockers in that
   thread or a new one.
6. Do the checkpoint-specific checks (HANDOVER.md "Human review checklist"); at Stop 3 do the GATE.
7. Merge and push:
   `git checkout main; git merge --no-ff auto/sN; git push`
