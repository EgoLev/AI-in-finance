# A1a blocked-run diagnosis only

1. Inspect immutable BLOCKED, sessions, progress, completion/gate evidence and runner/finalizer
   source without invoking execute/finalize or any launcher. Identify the actual gate first.
2. The recorded gate is hard stop 4 (CEQ placebo percentile >99). Under D-067, check all 14
   stitched folds for both implicated models and every seed, including ensemble constituents.
   Compare poisoned-input refits with saved production state; never re-run the production walk.
3. Check every OOS decision's 35-feature window by prefix truncation and its sleeve/date timing.
   Reuse the existing HAC attribution (Bartlett lag 8) and shared simulator for the requested
   diagnostic regressions and mean exposures. No primary result release or completion receipt.
4. Test new diagnostic helpers on hand cases, verify original evidence unchanged, run quality
   checks, write docs/study2/a1a-block-diagnosis.md, update HANDOVER, commit/push study2, stop.

Acceptance completed: all 14 folds/140 states passed future poisoning, all 722 decisions passed
causal-input and independent sleeve/IRX timing checks; all ten requested HAC regressions and
exposure tables saved in new evidence. Human-requested RAM handoff preserved ten completed
folds and used four workers for the final four, without changing numerical checks or repeating
a completed fold. Original evidence/frozen files remain unchanged; no result release or K action.
296 fast tests and strict mypy pass; scoped Ruff passes, with the unchanged independent audit's
eight formatting failures/76 lint findings explicitly retained as the existing full-gate limitation.
All 35 derived report-table rows were checked against full-precision evidence. Commit/push and stop.
