# Changelog

All notable releases and research milestones of this project, keyed to recorded decision IDs
(`docs/DECISIONS.md`, `docs/study2/DECISIONS.md`, `docs/archive/study45/DECISIONS.md`, `docs/course/DECISIONS.md`).

---

v3.0.1 — CI-only fix (Ubuntu mypy platform, CI terminal formatting); no code, data or result changes

## [v3.0] — Release Candidate (`egor/audit-fixes`, upcoming tag on `main`)

- **Local cleanup and merge plan (D-128 era):** `scripts/maintenance/local_cleanup.ps1` (dry run by default; `-Apply`; `-BackupPath` with verified zip backups; refuses on a dirty `git status`, a missing backup folder, tracked files, registered worktrees or venvs) and the ordered owner merge plan in `HANDOVER.md` (push, PR, CI, merge, `v3.0` tag, archive tags, worktree removal, branch deletion, cleanup, fresh-clone check).
- **Final report (D-129):** `02_final_report.ipynb` (executed, 13 figures, six-step course recipe, only committed artifacts, 15 s) and `02_final_report.html` at the repository root; `tests/integration/test_final_report_notebook.py` checks the saved outputs (fast suite) and executes it from a clean checkout without `results/study5/runs` (slow, about 35 s, added to the Windows CI job).
- **Structure and navigation (D-128):** Added top-level and Study 5 results inventories and a study-by-study repository map; moved the never-executed Study 3, Study 4 and Study 4-5 design documents to `docs/archive/` (link targets in `docs/INDEX.md` and `docs/FINAL_v2.0.md` updated, nothing else changed in that summary).
- **Tuning curves (D-128):** `results/study5/posthoc/tuning_curves.csv` (training/validation values per epoch for every development tuning unit, read-only export from the local `tuning`, `tuning_ext` and `tuning_l` runs, development folds 1980–1989 only), listed in `posthoc_manifest.json`; `scripts/study5_posthoc.py --tuning-curves`.
- **Team and AI-use declaration (D-127):** `docs/LLM_USE_PROJECT.md` and a README Team section state the roles of Egor Levashenko and Matthieu Alfter, that AI tools wrote most of the code and much of the text under their direction, and what human verification the record supports; all placeholders in current documents removed (hash-locked archives unchanged).
- **STEP 0b (D-126):** Corrected D-118/D-120 timing, the v2.0 summary label, attribution and results; added references to the current summary and Study 5 results. Restructured FINAL around the research question, study comparison, six-step recipe, overfitting and provenance; updated the claims registry and test so references and citation years are not claims. Clarified course, status and launch wording and listed all post-hoc outputs.

### Study 5: Pooled 49-Industry Allocation, HAR-Residual Volatility Forecasting & Classical ML Ladder
- **Pre-registered core design (`D-096`–`D-106`, Freeze A):** Archived deep-hedging Study 5 draft (`D-096`), launched pooled French 49-industry study (`1926–2025`, 26 test years `2000–2025`, 252-day embargo, close-to-close 1-trading-day lag, `D-101`), added Matthieu-inspired Family M variants (`M1`–`M5b`, `D-102`), and locked Freeze A after two Codex and three Claude review rounds (`D-103`–`D-106`).
- **Pre-1990 tuning & Freeze B (`D-109`–`D-117`):** Ran `tuning` (216 units) and `tuning_ext` (189 units: 1600-epoch extension for `M1`/`M2` per `D-109`/`D-110`, `rho` shrinkage grid per `D-111`–`D-114`), added post-`tuning_ext` secondary arm `A1-S` (`rho = 0.01`, `D-115`/`D-116`), and applied Freeze B (`D-117`).
- **Control amendment & rationale retraction (`D-118`, `D-120`):** After 7 of 8 allocators failed initial `IC = 0.05` controls, applied owner-approved post-failure amendment `D-118` (`planted_ic = 0.10`, uniform Freeze B control recipes, manifest/session provenance hardening) before `1990–2025` opened; later retracted the `exact_ceq_simplex` power-upper-bound framing in `D-120` (`docs/study5/D-118-correction.md`). All 9 core models passed amended `controls` (`360/360`).
- **Secondary Classical ML Family L (`D-119`):** Added isolated `environments/study5-family-l/` (exact root `uv.lock` version parity), independent Freeze L-A / L-B lock (`configs/study5_family_l.lock`), Ridge (`L1`), HistGradientBoosting (`L2`), Random Forest (`L3`) with fixed rank-tilt allocation (`tau = 4.0`). All 3 passed `controls_l` (`120/120`).
- **Official pre-test & test execution (`fbf254e`):** Completed `pretest` (`570/570`, 2.17 h, zero hard stops), `forecaster` (`130/130`, 2.9 min), `walkforward` (`1,352/1,352`, 6.29 h), and `learning_curve` (`1,040/1,040`, 39.6 min). Official evaluation (`results/study5/final/`, `final_pretest/`): `0/17` confirmatory hypotheses rejected after Holm adjustment (`H1` `ΔCEQ = +2.60 pp`, `p_Holm = 0.8008`; `H2` `ΔQLIKE = +0.000024`, `p_Holm = 0.8008`; `H3` slope `-0.00309`, `p_Holm = 0.8008`).

### Audit Fixes, Reproducibility Bundle & Release Engineering (`D-121`–`D-125`)
- **Evaluation bundle & provenance (`D-121`):** Added hermetic RAM probe + short-hash temp dirs (`tests/conftest.py`), full consumed-run provenance validation in `tables.run_evaluation`, hashed table manifests, and the 18.4 MB hashed evaluation bundle (`results/study5/bundle/`, `bundle-verify`, `bundle-evaluate`) enabling byte-exact clean-clone reproduction without training.
- **Post-hoc exploratory diagnostics (`D-121`–`D-123`):** Added `scripts/study5_posthoc.py` and `results/study5/posthoc/` (precision/MDE, `γ = 1/3/5` risk aversion, levered `1/N`, gross vs net drag, seed dispersion, train/val/pre-test/test matrix, `F1` smeared vs unsmeared log-variance R² & crash weeks, `L1` Ridge macro cancellation, training-only `B2` convergence, HAR input sensitivity, `F1` arithmetic vs geometric ensemble).
- **Documentation & disclosure overhaul (`D-122`–`D-124`):** Archived `docs/FINAL_v2.0.md`, published current `docs/FINAL.md`, `docs/ITERATION.md`, `docs/LLM_USE_PROJECT.md`, `docs/study5/POSTHOC.md`, `docs/study5/STATUS.md`, `docs/INDEX.md`, `docs/ARCHITECTURE.md`, `CHANGELOG.md`, `docs/maintenance/release-cleanup.md`; archived `setup.ps1`, `AGENTS.md`, and `HANDOVER_LOG.md`; added Study 5 docstrings and GitHub Actions CI workflow (`.github/workflows/ci.yml`).
- **Post-hoc robustness & reproduction hardening (`D-125`):** `scripts/study5_posthoc.py` now accepts `--out` in any clean scratch directory outside the input directories (base and `--audit-diagnostics`), base regeneration keeps existing manifest entries, and `--audit-diagnostics` runs on a clean clone (HAR input and selection diagnostics from committed data; the F1 ensemble diagnostic is skipped with a message unless `results/study5/runs/forecaster` exists). `rho_table.json` is hashed with LF line endings so Windows and git-blob hashes agree. `har_input_diagnostics.json` scans training rows only and reports both the 17-cell (missing days > 0) and 18-cell (missing days or RV at floor) variants. `weekly_qlike` validates active targets and forecast domain; registered outputs are unchanged. Copy-paste Windows and macOS/Linux commands (Python 3.12.14) in `README.md`, `START_HERE.md`, `results/study5/bundle/README.md` and `docs/study5/POSTHOC.md`; bundle README and manifest hashes updated (no data file changed). The claims test now checks per-line token order.
- **Course foundation integration (`D-098`–`D-100`):** Integrated Matthieu's `course/foundation` work (`01_foundation.ipynb`, `course/regularisation/`, `course/presentation_export/`), documented `docs/course/WHAT_MATTHIEU_DID.md`, hardened Study 1/2 evidence preservation guards (`D-098`), and resolved fresh-clone Study 2 seal issues (`D-099`, `D-100`).

---

## [v2.0] — 2026-11-24 (Tag `v2.0`, commit `c8a569b`, `D-048`–`D-095`)

- Completed Study 2 (`A1a` `1/N`-anchor ETF allocation under `D-067` release after hard stop 4 and leakage checks; sealed Canada `K = EWC` confirmation under `D-072`; daily `HAR-RV` vs `LSTM` volatility forecaster; `A1b`/`A1c` withdrawn after failed risk controls `D-064`/`D-066`).
- Added Study 2 post-hoc analyses (`2A` volatility-managed SPY, `2B` robust static anchors), independent numpy recomputation, and integrity audit (`93/96` checks, disclosing `dirty: true` forecaster manifest).
- Recorded unexecuted design drafts for Study 3, Study 4, and deep-hedging Study 5, and froze `docs/FINAL.md` + `docs/final_claims.json` (`D-095`).

---

## [v1.1] — 2026-11-22 (Tag `v1.1`, `561e09c`, `D-042`–`D-047`)

- Added post-hoc exploratory Study 1 benchmark expansion (`SPY`, `60/40`, risk-matched `SPY/SHY`, `1/N`), offline HTML report export (`notebooks/report.html`), presentation figures (`docs/presentation/`), numerical claims audit, and hash-locked release inventory (`docs/release_v1_1.json`) without modifying any `v1.0` results.

---

## [v1.0] — 2026-11-22 (Tag `v1.0`, `0a60467`, `D-001`–`D-041`)

- Initial pre-registered Study 1 release (`T00`–`T13`): weekly ETF sleeve controllers (`Linear`, `MLP`, `Transformer`, `Linear-flat`; `MLP-flat`/`LSTM` excluded by controls) over `SPY/IEF/GLD/SHY` (`2013–2026`, 722 weeks, 10 seeds, float64 simulator, stationary bootstrap + placebo null). No significant gain over static-optimal (`ΔSharpe +0.032`, 95% CI `[-0.076, +0.138]`; `ΔCEQ +0.340 pp`, 95% CI `[-1.237, +1.803]`).
