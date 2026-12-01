# Roadmap (A → Z)

Deadline: **6.12.2026, end of day**. This is the only planning document; updated at every STOP.

## Phase A: setup (branch `setup` → PR into `new_project`)
- [x] Recon (STOP 1): cell → module mapping, regression references, early-stopping proposal
- [x] Skeleton: worktree, archive notebook, `.gitignore`, `requirements.txt`, protocol and step configs
- [x] Core + tests (data, folds, backtest, metrics, models, train; tests 1–7)
- [x] Orchestration (tune, ladder, evaluate, final_test, run.py, scripts/run.ps1)
- [x] Docs (README, PROTOCOL, DECISIONS, report skeleton, CI)
- [ ] Audit by Codex and Gemini
- [ ] Fixes after audit
- [ ] STOP 2 report, PR `setup` → `new_project`
- [ ] PR merged into `new_project`

## Phase B: ladder (run by Egor outside VS Code with `scripts/run.ps1`)
For each step: estimate → run → review the standard outputs → keep/revert decision → commit the step summary.
- [ ] L0 1/N floor
- [ ] L1 linear, one momentum feature
- [ ] L2 four momentum features
- [ ] L3 + volatility
- [ ] L4 MLP
- [ ] L5 smoothing overlay
- [ ] L6 rebalancing frequency
- [ ] L7 seed ensemble

## Phase C: final
- [ ] Freeze the champion (spec, hyperparameters, number of updates)
- [ ] T: run once with `--final` (including retraining at each cost level and the bootstrap)
- [ ] Record the results

## Phase D: deliverables (6.12.2026)
- [ ] `notebooks/report.ipynb`: 6-step structure from Lecture 1, the two ladder limitations, the exploration-phase summary; HTML (and PDF) export
- [ ] Slides (one slide from `results/ladder.png`)
- [ ] LLM-use declaration
- [ ] Final README
- [ ] Final tidy-up and repo check (stale worktrees, results)
- [ ] Merge into `main` and tag
- [ ] Submission

## Open decisions
- Optional steps (not frozen): (a) longer training history, `start_year ∈ {1996, 1975, 1950, 1927}`, right after L1; (b) cross-sectional normalisation (`rank`/`zscore`), after the momentum-features step; (c) market-state features, right before the MLP step. Supported by config keys; inserting one needs a dated protocol amendment.
- Merge of the final state into `main`.
