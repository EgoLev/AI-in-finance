# Roadmap (A → Z)

Deadline: **6.12.2026, end of day**. This is the only planning document; updated at every STOP.

## Phase A: setup (branch `setup` → PR into `new_project`)
- [x] Recon (STOP 1): cell → module mapping, regression references, early-stopping proposal
- [x] Skeleton: worktree, archive notebook, `.gitignore`, `requirements.txt`, protocol and step configs
- [x] Core + tests (data, folds, backtest, metrics, models, train; tests 1–7)
- [x] Orchestration (tune, ladder, evaluate, final_test, run.py, scripts/run.ps1)
- [x] Docs (README, PROTOCOL, DECISIONS, report skeleton, CI)
- [x] Audit by Codex and Gemini
- [x] Fixes after audit and protocol amendment (ladder L0-L10, 50 configurations)
- [x] STOP 2 report, PR `setup` → `new_project`
- [x] PR merged into `new_project` (PR #3)
- [ ] Housekeeping (PR `housekeeping` into `new_project`): cleanup after the readiness audit; check when merged
- [x] Nested-validation amendment after the three-way review of 366cf3b (PR #4)

## Phase B: ladder (run by Egor outside VS Code with `scripts/run.ps1`)
For each step: estimate → run → review the standard outputs → keep/revert decision → commit the step summary.
- [ ] L0 1/N floor
- [ ] L1 linear, one momentum feature
- [ ] L2 start year of the training sample (1996 / 1985 / 1975)
- [ ] L3 four momentum features
- [ ] L4 cross-sectional normalisation (rank vs zscore)
- [ ] L5 + volatility
- [ ] L6 MLP
- [ ] L7 market-state features (skipped as not applicable if the champion is linear)
- [ ] L8 rebalancing frequency (retrained)
- [ ] L9 seed ensemble (skipped as not applicable if the champion is linear)
- [ ] L10 smoothing overlay α (post-hoc, last; deterministic grid 0, 0.05, …, 1.0)

## Phase C: final
- [ ] Update `docs/LLM_USAGE.md` (rows for Phase B and C)
- [ ] Freeze the champion (spec, hyperparameters, number of updates)
- [ ] T: run once with `--final` (including retraining at each cost level and the bootstrap)
- [ ] Record the results

## Phase D: deliverables (6.12.2026)
- [ ] `notebooks/report.ipynb`: 6-step structure from Lecture 1, the three ladder limitations, the exploration-phase summary; HTML (and PDF) export
- [ ] Slides (one slide from `results/ladder.png`)
- [ ] LLM-use declaration (final version of `docs/LLM_USAGE.md`)
- [ ] Final README
- [ ] Final tidy-up and repo check (stale worktrees, results)
- [ ] Submission

## Open decisions
- Make the new project the default branch (rename plan agreed with the team) and tag.
