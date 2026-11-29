# Current Handover — Release Candidate (`egor/audit-fixes` -> `v3.0`, 2026-11-29)

- **Branch:** `egor/audit-fixes` (ready for owner PR into `main` and `v3.0` tag; `main` and all tags untouched).
- **Research status:** All registered Study 5 runs (`controls`, `controls_l`, `pretest`, `forecaster`, `walkforward`, `learning_curve`) and evaluations (`results/study5/final/`, `results/study5/final_pretest/`, `results/study5/bundle/`, `results/study5/posthoc/`) are complete and frozen. No new neural training or test-period fitting was run.
- **Audit & disclosure status:** D-121/D-122/D-123 audit fixes, evaluation bundle, post-hoc diagnostics, and release cleanup are complete. All Gemini findings are addressed in the current disclosure, including explicit limits where evidence is unavailable; this refers to the recorded follow-up, not independent human verification.
- **Documentation & release cleanup:** Tracked-file inventory and cleanup report in [`docs/maintenance/release-cleanup.md`](docs/maintenance/release-cleanup.md); full documentation map in [`docs/INDEX.md`](docs/INDEX.md); architecture guide in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md); release history in [`CHANGELOG.md`](CHANGELOG.md); full agent policy moved to [`docs/governance/AGENTS.md`](docs/governance/AGENTS.md).
- **LLM disclosure:** [`docs/LLM_USE_PROJECT.md`](docs/LLM_USE_PROJECT.md) records tools/models across all phases; team names, human verification sign-off, and Opus-in-Antigravity attribution placeholders remain explicitly marked for completion by the team before course submission.
- **Quality gates:** Verified via `ruff format --check`, `ruff check`, `mypy src`, fast `pytest -m "not slow"`, `pytest course/regularisation`, both Study 5 lock checks, `tests/integration/test_final_claims.py`, and `python -m aatc.study5 bundle-verify` (plus fresh-clone verification). Note that the historical `< 60 s` fast-suite target is retired (`docs/study5/RUNTIME.md`).

## Historical branch/session summaries

The complete chronological session log (Study 1 T00–T13, Study 2, Matthieu's course work, Study 5 development, controls, and audit sessions) is preserved verbatim in [`docs/history/HANDOVER_LOG.md`](docs/history/HANDOVER_LOG.md).
