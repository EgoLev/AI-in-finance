# Release Cleanup & Repository Inventory Report (`egor/audit-fixes` -> `v3.0`)

Baseline commit: `b560d9e` · Tracked files before cleanup: **1080** · Total tracked size: **64.41 MB**.

This report audits every tracked file, documents cleanup actions, archival moves, `.gitignore` hardening, hygiene scans (secrets, personal paths, large binaries, line endings, broken links, placeholders), consistent naming conventions, and local leftover cleanup commands for the owner.

---

## 1. Directory Totals (Baseline `b560d9e`)

| Directory | Tracked Files | Size (MB) | Role |
|---|---:|---:|---|
| `(root)` | 12 | 0.45 | Entry-point docs, foundation notebook, lock/config files, ignore/attributes |
| `configs` | 8 | 0.02 | Frozen protocol YAML and lock files (Study 1, Study 2, Study 5, Family L) |
| `course` | 61 | 4.82 | Matthieu's course work (`course/regularisation/`, `course/presentation_export/`) |
| `data` | 48 | 12.67 | Committed verified parquet/zip snapshots and SHA-256 manifests |
| `docs` | 148 | 5.97 | Protocols, decisions, results, reviews, governance, plans, Study 1 presentation archive |
| `environments` | 5 | 0.37 | Pinned isolated environments (`study2-forecaster`, `study5-family-l`) |
| `notebooks` | 2 | 4.65 | Hash-locked Study 1 v1.1 executed report notebook and offline HTML |
| `results` | 479 | 33.10 | Registered results (`final/`, `study2/`, `study5/final*`), Study 5 bundle, post-hoc tables |
| `scripts` | 103 | 1.05 | CLI/launcher wrappers, lock/freeze helpers, Study 2/5 evaluation, independent audits |
| `src` | 83 | 0.66 | Core `aatc` package (Study 1, Study 2, Study 5) |
| `tests` | 131 | 0.65 | Automated test suites (unit, property, leakage, reference, integration, Study 2/5, slow) |

---

## 2. Cleanup Actions, Archival Moves & Preserved Files

### Removed Tracked Junk (Unreferenced, Zero Lock/Test Impact)

| Removed Path | Size | Reason |
|---|---:|---|
| `docs/plans/.gitkeep` | 0 B | Empty placeholder in `docs/plans/`, which already contains 37 tracked plan files; zero references in tests, locks, manifests, or docs. |

### Superseded Files Moved to Archive / Governance / History (Non-Locked Only)

| Original Path | New Path | Reason & Reference Updates |
|---|---|---|
| `setup.ps1` | `docs/archive/study1-kit/setup.ps1` | Original Study 1 Windows kit v2 bootstrapper, superseded by `README.md` and `START_HERE.md` `uv sync` instructions. Kept in archive with a README banner (`docs/archive/study1-kit/README.md`). Historical docstring mention in locked `tests/test_smoke.py` requires no change. |
| `HANDOVER.md` (lines 37–1881) | `docs/history/HANDOVER_LOG.md` | Moved 1,845 lines of superseded session logs out of repo root into `docs/history/HANDOVER_LOG.md`, leaving a concise current-status `HANDOVER.md` that preserves the markers verified by `tests/study5/test_s5_review_documentation.py`. |
| `AGENTS.md` (full operating manual) | `docs/governance/AGENTS.md` | Moved full autonomous-agent operating policy to `docs/governance/AGENTS.md` and left a short root pointer in `AGENTS.md` so `CLAUDE.md` (`@AGENTS.md`) and all historical links remain valid. |

### Files Audited and Explicitly Kept

- `scripts/audit_claude_full/log_b_*.txt` (4 files): Explicitly cited by `docs/audit-claude-full.md:7` and preserved verbatim under Study 2 D-067 (`docs/study2/DECISIONS.md:148`).
- `results/study2/releases/A1a-D067/archive/raw-metadata/progress.log`: Hash-locked inside the immutable A1a release archive.
- `docs/archive/study3/`, `docs/archive/study4/`, `docs/archive/study45/`: Unexecuted archived designs, moved from `docs/study3/`, `docs/study4/` and `docs/study45/` in D-128; the links in `docs/FINAL_v2.0.md` and `docs/INDEX.md` were updated (link targets only). `docs/study4/data-audit-*` stay in place because `scripts/study45_data/verify_intl.py` writes there.
- `docs/plans/*` (37 files) and `docs/review/*` (5 files): Historical audit trail of task plans and independent read-only Codex reviews.
- `course/regularisation/results/curves/*.json` (15 files): Matthieu's saved per-epoch experiment curves; preserved intact pending classmate confirmation.
- All locked files and registered results: `configs/protocol.lock`, `configs/study5*.yaml`, `configs/study5*.lock`, `docs/study5/PROTOCOL*.md`, `docs/study5/oracle-power-D118.json`, `docs/study2/freeze.json`, `pyproject.toml`, `uv.lock`, `results/final/`, `results/study2/`, `results/study5/final*/`, `results/study5/bundle/` — **untouched**.

---

## 3. `.gitignore` Hardening & Local Untracked Leftovers

### `.gitignore` Additions

Added the following ignore rules to root `.gitignore` (preserving every Study 1/2/5 evidence-directory guard test):
- `.wt/` (local git worktree directory)
- `environments/*/.venv/` (isolated environment virtualenvs)
- `*.bak`, `*.swp`, `*.swo`, `.cursor/` (editor backup/swap/IDE metadata)
- `results/study5/runs/`, `results/study5/cache/`, `results/study5/scratch/` (also guarded in `results/study5/.gitignore` with `!/bundle/runs/`)

### Untracked Local Leftovers to Delete Manually (Owner Commands)

Superseded by [`scripts/maintenance/local_cleanup.ps1`](../../scripts/maintenance/local_cleanup.ps1) (D-128 era) and the ordered command list in the "Owner merge plan" of [`HANDOVER.md`](../../HANDOVER.md). The script classifies every local leftover as `DELETE` (regenerable caches, `__pycache__`, `.pytest_tmp`, `.uv-cache`, standalone clones left in `.wt`), `BACKUP-THEN-DELETE` (raw runs in `results/study5/runs`, `results/runs`, `results/cache`, Study 2 local runs, review leftovers) or `KEEP` (`.venv`, `environments\*\.venv`, tracked files, `.git`). It is a dry run by default, refuses to run on a dirty `git status`, never uses `--force`, and with `-Apply -BackupPath <existing folder>` zips and verifies each `BACKUP-THEN-DELETE` item (file by file, SHA-256) before removing it. Registered worktrees (`.wt/cdiag`, `.wt/ext`, `.wt/rho`, `..\AI-in-finance-L`) are removed with `git worktree remove` (no `--force`) as listed in the merge plan.

---

## 4. Security, Path, Binary, EOL, Link & Placeholder Hygiene Scan

- **Secrets scan:** **0 hits** across all 1,080 tracked files (no API keys, GitHub tokens, AWS keys, or private keys).
- **Personal paths & hostnames:** **0 hits in active source code (`src/`, `tests/`, `scripts/study5*`) or current docs (`README.md`, `START_HERE.md`, `docs/FINAL.md`, `docs/ITERATION.md`, `docs/study5/RESULTS.md`, `docs/INDEX.md`, `docs/ARCHITECTURE.md`, `CHANGELOG.md`).** Remaining historical hits live strictly inside immutable Study 1/2 evidence JSONs (`"host": "LAPTOP-N7STKSEP"`), archived Codex reviews (`docs/review/codex-final.md`, `docs/archive/study5-deep-hedging/codex-study5.md`), historical handover/plan logs (`docs/history/HANDOVER_LOG.md`, `docs/plans/T06-v011-incoming-handover.md`), and `results/final/posthoc/fresh_clone.json` (hash-locked).
- **Large binaries (> 1 MB):** `data/study2/french/49_Industry_Portfolios_Daily_CSV.zip` (3.98 MB), `results/study2/releases/A1a-D067/stitched.npz` (2.92 MB), `notebooks/report.ipynb` (2.54 MB), `results/final/exposures.csv` (2.49 MB), `notebooks/report.html` (2.11 MB), `data/study2/french/industry49.parquet` (2.10 MB), `results/final/allocations.csv` (1.83 MB). All are required committed data, hash-locked archives, or reproducibility artifacts.
- **Line endings (`.gitattributes`):** **0 CRLF files in git index** (`* text=auto eol=lf`). Fourteen files on the local Windows working copy had `w/crlf` while stored as `i/lf` in git (`configs/protocol.lock`, 8 `results/dev/*.csv`, 5 `results/study5/diagnostics/**`). Clean clones check out 100% LF cleanly. *(Note: `selection_regularisation.json` hashes `rho_table.json` as CRLF on this host; noted in audit records — left untouched here so registered/post-hoc hashes are not silently churned without a dedicated decision.)*
- **Broken Markdown links:** **0 broken links in any current document.** Six broken relative links in `docs/study2/history/STAGE1_HANDOVER.md` (`docs/study2/...` instead of `../...`) were fixed. Historical Codex review logs (`docs/review/codex-final.md`, `docs/archive/study5-deep-hedging/codex-study5.md`) retain their verbatim `<C:/...>` citations as archived review transcripts.
- **`TODO` / `FIXME` / `[FILL IN]` scan:** **0 code `TODO`/`FIXME`/`XXX` markers.** The current documents contain no such placeholders (D-127); the only hits are in the hash-locked Study 1 v1.1 archives (`docs/LLM_USE.md`, `llm_use.md`, `notebooks/report.ipynb`, `results/final/posthoc/{claims,editorial}.json`).

---

## 5. Consistent Naming & Unit Conventions

- **Studies:** `Study 1` (ETF sleeves 2013–2026, v1.0/v1.1), `Study 2` (1/N anchor A1a, sealed Canada K, daily vol forecaster, v2.0), `Matthieu / course work` (`course/regularisation`, `01_foundation.ipynb`, `course/presentation_export/`), `Study 5` (French 49 industries 1926–2025, v3.0). `Study 3`, `Study 4`, and the earlier deep-hedging `Study 5` are always labelled **archived design drafts (not executed)**.
- **Models (Study 5):** `B0` (`1/N` equal weight), `B1` (value-weighted market, zero cost), `B2` (fitted static benchmark, not converged), `L1` (Ridge), `L2` (HistGradientBoosting / HGBR), `L3` (Random Forest / RF), `A1` (pooled MLP), `A1-S` (shrunk pooled MLP, CSV/code identifier `A1S`), `F1` (HAR-residual volatility MLP), `M1`–`M5b` (Family M variants).
- **Decisions:** Sequential `D-001` through `D-124` (`docs/DECISIONS.md` for Study 1, `docs/study2/DECISIONS.md` for Study 2, `docs/archive/study45/DECISIONS.md` for Study 4/5 drafts, `docs/course/DECISIONS.md` for `D-096`–`D-124`).
- **Units:** Annualized CEQ differences are explicitly tagged as **decimal** (`+0.0260`) or **percentage points (`pp`)** (`+2.60 pp`); CEQ levels as decimal (`0.1238`) or percent (`12.38%`).

---

## 6. Complete Tracked-File Inventory (Baseline `b560d9e`, All 1,080 Files)

| Path | Bytes | Purpose |
|---|---:|---|
| `.gitattributes` | 75 | Repository line-ending and binary policy (LF enforced) |
| `.gitignore` | 445 | Repository ignore rules for caches, runs, environments, and worktrees |
| `01_foundation.ipynb` | 42458 | Course teaching notebook (buffered splits and Study 1 baseline verification) |
| `AGENTS.md` | 13143 | Root pointer to agent operating instructions (moved to docs/governance/AGENTS.md) |
| `CLAUDE.md` | 117 | Claude Code pointer to AGENTS.md |
| `HANDOVER.md` | 159204 | Current-status handover summary (long history moved to docs/history/HANDOVER_LOG.md) |
| `README.md` | 6864 | Study 1 v1.1 release archive (hash-locked in docs/release_v1_1.json) |
| `START_HERE.md` | 2814 | Quick-start reproduction guide (inspect / bundle / post-hoc / retrain) |
| `configs/protocol.lock` | 66 | Study 1 frozen protocol configuration and lock |
| `configs/protocol.yaml` | 2525 | Study 1 frozen protocol configuration and lock |
| `configs/study2/protocol.lock` | 65 | Study 2 protocol configuration and lock |
| `configs/study2/protocol.yaml` | 6072 | Study 2 protocol configuration and lock |
| `configs/study5.lock` | 2825 | Study 5 frozen protocol/Family L configuration and lock |
| `configs/study5.yaml` | 7594 | Study 5 frozen protocol/Family L configuration and lock |
| `configs/study5_family_l.lock` | 1440 | Study 5 frozen protocol/Family L configuration and lock |
| `configs/study5_family_l.yaml` | 1420 | Study 5 frozen protocol/Family L configuration and lock |
| `course/presentation_export/02_allocation_project.ipynb` | 320845 | Matthieu course presentation export (archived exploratory notebook + log) |
| `course/presentation_export/README.md` | 1657 | Matthieu course presentation export (archived exploratory notebook + log) |
| `course/presentation_export/RESEARCH_LOG.md` | 14065 | Matthieu course presentation export (archived exploratory notebook + log) |
| `course/presentation_export/requirements.txt` | 125 | Matthieu course presentation export (archived exploratory notebook + log) |
| `course/regularisation/README.md` | 2314 | Matthieu course regularisation code, tests, and saved experiment artifacts |
| `course/regularisation/benchmarks/mac_arm64.json` | 1801 | Matthieu course regularisation code, tests, and saved experiment artifacts |
| `course/regularisation/benchmarks/mac_m2_candidates.json` | 1597 | Matthieu course regularisation code, tests, and saved experiment artifacts |
| `course/regularisation/course_benchmark.py` | 5448 | Matthieu course regularisation code, tests, and saved experiment artifacts |
| `course/regularisation/course_candidate_benchmark.py` | 10045 | Matthieu course regularisation code, tests, and saved experiment artifacts |
| `course/regularisation/course_candidate_screen.py` | 10253 | Matthieu course regularisation code, tests, and saved experiment artifacts |
| `course/regularisation/course_economic.py` | 17127 | Matthieu course regularisation code, tests, and saved experiment artifacts |
| `course/regularisation/course_economic_models.py` | 8750 | Matthieu course regularisation code, tests, and saved experiment artifacts |
| `course/regularisation/course_evaluation.py` | 16537 | Matthieu course regularisation code, tests, and saved experiment artifacts |
| `course/regularisation/course_expanded.py` | 13815 | Matthieu course regularisation code, tests, and saved experiment artifacts |
| `course/regularisation/course_expanded_annual.py` | 9423 | Matthieu course regularisation code, tests, and saved experiment artifacts |
| `course/regularisation/course_lstm.py` | 4961 | Matthieu course regularisation code, tests, and saved experiment artifacts |
| `course/regularisation/course_monitor.py` | 6581 | Matthieu course regularisation code, tests, and saved experiment artifacts |
| `course/regularisation/course_regularisation.py` | 10594 | Matthieu course regularisation code, tests, and saved experiment artifacts |
| `course/regularisation/course_resources.py` | 5534 | Matthieu course regularisation code, tests, and saved experiment artifacts |
| `course/regularisation/economic_results/classification_checkpoint_curves.json` | 3629 | Matthieu course regularisation code, tests, and saved experiment artifacts |
| `course/regularisation/economic_results/economic_metrics.csv` | 17099 | Matthieu course regularisation code, tests, and saved experiment artifacts |
| `course/regularisation/economic_results/manifest.json` | 1044 | Matthieu course regularisation code, tests, and saved experiment artifacts |
| `course/regularisation/economic_results/mean_economic_metrics.csv` | 5829 | Matthieu course regularisation code, tests, and saved experiment artifacts |
| `course/regularisation/economic_results/predictive_metrics.csv` | 1186 | Matthieu course regularisation code, tests, and saved experiment artifacts |
| `course/regularisation/economic_results/reference_allocations.json` | 93984 | Matthieu course regularisation code, tests, and saved experiment artifacts |
| `course/regularisation/economic_results/training_regimes.csv` | 5126 | Matthieu course regularisation code, tests, and saved experiment artifacts |
| `course/regularisation/economic_results/volatility_forecast_metrics.csv` | 1233 | Matthieu course regularisation code, tests, and saved experiment artifacts |
| `course/regularisation/economic_results/weekly_allocations.csv` | 283837 | Matthieu course regularisation code, tests, and saved experiment artifacts |
| `course/regularisation/expanded_results/confirmation.json` | 8496 | Matthieu course regularisation code, tests, and saved experiment artifacts |
| `course/regularisation/expanded_results/fold_metrics.csv` | 6335 | Matthieu course regularisation code, tests, and saved experiment artifacts |
| `course/regularisation/expanded_results/screening.json` | 19218 | Matthieu course regularisation code, tests, and saved experiment artifacts |
| `course/regularisation/priority_results/confirmation.json` | 3617 | Matthieu course regularisation code, tests, and saved experiment artifacts |
| `course/regularisation/priority_results/screening.json` | 5383 | Matthieu course regularisation code, tests, and saved experiment artifacts |
| `course/regularisation/results/curves/lstm_0.json` | 118527 | Matthieu course regularisation code, tests, and saved experiment artifacts |
| `course/regularisation/results/curves/lstm_1.json` | 118472 | Matthieu course regularisation code, tests, and saved experiment artifacts |
| `course/regularisation/results/curves/lstm_2.json` | 118503 | Matthieu course regularisation code, tests, and saved experiment artifacts |
| `course/regularisation/results/curves/original_0.json` | 118028 | Matthieu course regularisation code, tests, and saved experiment artifacts |
| `course/regularisation/results/curves/original_1.json` | 118487 | Matthieu course regularisation code, tests, and saved experiment artifacts |
| `course/regularisation/results/curves/original_2.json` | 118047 | Matthieu course regularisation code, tests, and saved experiment artifacts |
| `course/regularisation/results/curves/smaller_0.json` | 118494 | Matthieu course regularisation code, tests, and saved experiment artifacts |
| `course/regularisation/results/curves/smaller_1.json` | 118033 | Matthieu course regularisation code, tests, and saved experiment artifacts |
| `course/regularisation/results/curves/smaller_2.json` | 117782 | Matthieu course regularisation code, tests, and saved experiment artifacts |
| `course/regularisation/results/curves/smaller_no_decay_0.json` | 118558 | Matthieu course regularisation code, tests, and saved experiment artifacts |
| `course/regularisation/results/curves/smaller_no_decay_1.json` | 118039 | Matthieu course regularisation code, tests, and saved experiment artifacts |
| `course/regularisation/results/curves/smaller_no_decay_2.json` | 117839 | Matthieu course regularisation code, tests, and saved experiment artifacts |
| `course/regularisation/results/curves/smaller_no_dropout_0.json` | 118514 | Matthieu course regularisation code, tests, and saved experiment artifacts |
| `course/regularisation/results/curves/smaller_no_dropout_1.json` | 118064 | Matthieu course regularisation code, tests, and saved experiment artifacts |
| `course/regularisation/results/curves/smaller_no_dropout_2.json` | 117952 | Matthieu course regularisation code, tests, and saved experiment artifacts |
| `course/regularisation/results/dev_summary.csv` | 2375 | Matthieu course regularisation code, tests, and saved experiment artifacts |
| `course/regularisation/results/epoch_losses.csv` | 938473 | Matthieu course regularisation code, tests, and saved experiment artifacts |
| `course/regularisation/results/epoch_losses.png` | 479523 | Matthieu course regularisation code, tests, and saved experiment artifacts |
| `course/regularisation/results/lstm_diagnostics.json` | 12509 | Matthieu course regularisation code, tests, and saved experiment artifacts |
| `course/regularisation/results/selection.json` | 10250 | Matthieu course regularisation code, tests, and saved experiment artifacts |
| `course/regularisation/results/test_allocations.csv` | 676095 | Matthieu course regularisation code, tests, and saved experiment artifacts |
| `course/regularisation/results/test_manifest.json` | 478 | Matthieu course regularisation code, tests, and saved experiment artifacts |
| `course/regularisation/results/test_metrics.csv` | 3726 | Matthieu course regularisation code, tests, and saved experiment artifacts |
| `course/regularisation/results/test_paired_comparisons.csv` | 1658 | Matthieu course regularisation code, tests, and saved experiment artifacts |
| `course/regularisation/results/test_weekly_returns.csv` | 225672 | Matthieu course regularisation code, tests, and saved experiment artifacts |
| `course/regularisation/results/walkforward_splits.csv` | 1234 | Matthieu course regularisation code, tests, and saved experiment artifacts |
| `course/regularisation/test_course_economic.py` | 3483 | Matthieu course regularisation code, tests, and saved experiment artifacts |
| `course/regularisation/test_course_monitor.py` | 7851 | Matthieu course regularisation code, tests, and saved experiment artifacts |
| `data/snapshot/GLD.parquet` | 260969 | Study 1 frozen ETF + ^IRX parquet snapshot and SHA-256 manifest |
| `data/snapshot/IEF.parquet` | 220339 | Study 1 frozen ETF + ^IRX parquet snapshot and SHA-256 manifest |
| `data/snapshot/IRX.parquet` | 60588 | Study 1 frozen ETF + ^IRX parquet snapshot and SHA-256 manifest |
| `data/snapshot/SHY.parquet` | 157288 | Study 1 frozen ETF + ^IRX parquet snapshot and SHA-256 manifest |
| `data/snapshot/SPY.parquet` | 280983 | Study 1 frozen ETF + ^IRX parquet snapshot and SHA-256 manifest |
| `data/snapshot/manifest.json` | 1267 | Study 1 frozen ETF + ^IRX parquet snapshot and SHA-256 manifest |
| `data/study2/breadth/DBC.parquet` | 179826 | Study 2 / Study 5 acquired market and French industry datasets + manifests |
| `data/study2/breadth/LQD.parquet` | 216663 | Study 2 / Study 5 acquired market and French industry datasets + manifests |
| `data/study2/breadth/TLT.parquet` | 241930 | Study 2 / Study 5 acquired market and French industry datasets + manifests |
| `data/study2/breadth/VNQ.parquet` | 238783 | Study 2 / Study 5 acquired market and French industry datasets + manifests |
| `data/study2/breadth/manifest.json` | 1155 | Study 2 / Study 5 acquired market and French industry datasets + manifests |
| `data/study2/french/49_Industry_Portfolios_Daily_CSV.zip` | 4177116 | Study 2 / Study 5 acquired market and French industry datasets + manifests |
| `data/study2/french/F-F_Research_Data_Factors_daily_CSV.zip` | 178326 | Study 2 / Study 5 acquired market and French industry datasets + manifests |
| `data/study2/french/industry49.parquet` | 2205016 | Study 2 / Study 5 acquired market and French industry datasets + manifests |
| `data/study2/french/manifest.json` | 3658 | Study 2 / Study 5 acquired market and French industry datasets + manifests |
| `data/study2/french/market.parquet` | 348814 | Study 2 / Study 5 acquired market and French industry datasets + manifests |
| `data/study2/french10/10_Industry_Portfolios_Daily_CSV.zip` | 934949 | Study 2 / Study 5 acquired market and French industry datasets + manifests |
| `data/study2/french10/industry10.parquet` | 632849 | Study 2 / Study 5 acquired market and French industry datasets + manifests |
| `data/study2/french10/manifest.json` | 1468 | Study 2 / Study 5 acquired market and French industry datasets + manifests |
| `data/study2/primary_global/EEM.parquet` | 225050 | Study 2 / Study 5 acquired market and French industry datasets + manifests |
| `data/study2/primary_global/EFA.parquet` | 232390 | Study 2 / Study 5 acquired market and French industry datasets + manifests |
| `data/study2/primary_global/manifest.json` | 806 | Study 2 / Study 5 acquired market and French industry datasets + manifests |
| `data/study2/risk/VIX.parquet` | 64967 | Study 2 / Study 5 acquired market and French industry datasets + manifests |
| `data/study2/risk/manifest.json` | 493 | Study 2 / Study 5 acquired market and French industry datasets + manifests |
| `data/study2/sealed/AGENTS.md` | 1350 | Study 2 / Study 5 acquired market and French industry datasets + manifests |
| `data/study2/sealed/manifest.json` | 712 | Study 2 / Study 5 acquired market and French industry datasets + manifests |
| `data/study2/sealed_k/AGENTS.md` | 1056 | Study 2 / Study 5 acquired market and French industry datasets + manifests |
| `data/study2/sealed_k/EWC.parquet` | 206711 | Study 2 / Study 5 acquired market and French industry datasets + manifests |
| `data/study2/sealed_k/EWJ.parquet` | 203823 | Study 2 / Study 5 acquired market and French industry datasets + manifests |
| `data/study2/sealed_k/EWU.parquet` | 192946 | Study 2 / Study 5 acquired market and French industry datasets + manifests |
| `data/study2/sealed_k/manifest.json` | 933 | Study 2 / Study 5 acquired market and French industry datasets + manifests |
| `data/study2/unseal.json` | 674 | Study 2 / Study 5 acquired market and French industry datasets + manifests |
| `data/study4/french49m/49_Industry_Portfolios_CSV.zip` | 489861 | Study 4 / Study 5 French monthly and Welch-Goyal macro datasets + manifests |
| `data/study4/french49m/F-F_Research_Data_Factors_CSV.zip` | 13078 | Study 4 / Study 5 French monthly and Welch-Goyal macro datasets + manifests |
| `data/study4/french49m/factorsm.parquet` | 33921 | Study 4 / Study 5 French monthly and Welch-Goyal macro datasets + manifests |
| `data/study4/french49m/industry49m.parquet` | 375123 | Study 4 / Study 5 French monthly and Welch-Goyal macro datasets + manifests |
| `data/study4/french49m/manifest.json` | 3804 | Study 4 / Study 5 French monthly and Welch-Goyal macro datasets + manifests |
| `data/study4/macro/PredictorData2025.xlsx` | 485064 | Study 4 / Study 5 French monthly and Welch-Goyal macro datasets + manifests |
| `data/study4/macro/fred_AAA.csv` | 20806 | Study 4 / Study 5 French monthly and Welch-Goyal macro datasets + manifests |
| `data/study4/macro/fred_BAA.csv` | 20885 | Study 4 / Study 5 French monthly and Welch-Goyal macro datasets + manifests |
| `data/study4/macro/fred_CPIAUCNS.csv` | 25112 | Study 4 / Study 5 French monthly and Welch-Goyal macro datasets + manifests |
| `data/study4/macro/fred_CPIAUCSL.csv` | 17782 | Study 4 / Study 5 French monthly and Welch-Goyal macro datasets + manifests |
| `data/study4/macro/fred_GS10.csv` | 14222 | Study 4 / Study 5 French monthly and Welch-Goyal macro datasets + manifests |
| `data/study4/macro/fred_TB3MS.csv` | 17881 | Study 4 / Study 5 French monthly and Welch-Goyal macro datasets + manifests |
| `data/study4/macro/fred_secondary.parquet` | 44270 | Study 4 / Study 5 French monthly and Welch-Goyal macro datasets + manifests |
| `data/study4/macro/goyal_monthly.parquet` | 175084 | Study 4 / Study 5 French monthly and Welch-Goyal macro datasets + manifests |
| `data/study4/macro/goyal_monthly_derived.parquet` | 67030 | Study 4 / Study 5 French monthly and Welch-Goyal macro datasets + manifests |
| `data/study4/macro/manifest.json` | 6457 | Study 4 / Study 5 French monthly and Welch-Goyal macro datasets + manifests |
| `docs/COURSE_CONCEPTS.md` | 3324 | Matthieu course handover, research record, transfer, and audit docs |
| `docs/COURSE_ECONOMIC_RESULTS.md` | 10084 | Matthieu course handover, research record, transfer, and audit docs |
| `docs/COURSE_EXPANDED_RESULTS.md` | 4492 | Matthieu course handover, research record, transfer, and audit docs |
| `docs/COURSE_HANDOFF.md` | 3570 | Matthieu course handover, research record, transfer, and audit docs |
| `docs/COURSE_REGULARISATION.md` | 22088 | Matthieu course handover, research record, transfer, and audit docs |
| `docs/COURSE_RESEARCH.md` | 13200 | Matthieu course handover, research record, transfer, and audit docs |
| `docs/COURSE_SHARE_AUDIT.md` | 13229 | Matthieu course handover, research record, transfer, and audit docs |
| `docs/COURSE_TRANSFER.md` | 1739 | Matthieu course handover, research record, transfer, and audit docs |
| `docs/DECISIONS.md` | 42029 | Study 1 v1.1 release archive (hash-locked in docs/release_v1_1.json) |
| `docs/FINAL.md` | 5384 | Project-level summary, protocol, claims registry, or disclosure document |
| `docs/FINAL_v2.0.md` | 12870 | Project-level summary, protocol, claims registry, or disclosure document |
| `docs/ITERATION.md` | 4646 | Project-level summary, protocol, claims registry, or disclosure document |
| `docs/LLM_USE.md` | 10186 | Study 1 v1.1 release archive (hash-locked in docs/release_v1_1.json) |
| `docs/LLM_USE_PROJECT.md` | 3859 | Project-level summary, protocol, claims registry, or disclosure document |
| `docs/PROTOCOL.md` | 17852 | Project-level summary, protocol, claims registry, or disclosure document |
| `docs/TASKS.md` | 14415 | Project-level summary, protocol, claims registry, or disclosure document |
| `docs/TEST_PLAN.md` | 15619 | Project-level summary, protocol, claims registry, or disclosure document |
| `docs/archive/study5-deep-hedging/PLAN.md` | 19712 | Archived superseded research design or historical kit file |
| `docs/archive/study5-deep-hedging/PROTOCOL.md` | 65918 | Archived superseded research design or historical kit file |
| `docs/archive/study5-deep-hedging/codex-study5.md` | 14481 | Archived superseded research design or historical kit file |
| `docs/archive/study5-deep-hedging/data-audit-spy-vix.md` | 12348 | Archived superseded research design or historical kit file |
| `docs/audit-claude-full.md` | 24609 | Project-level summary, protocol, claims registry, or disclosure document |
| `docs/course/DECISIONS.md` | 47074 | Branch decisions log (D-096+) and Matthieu course work audit |
| `docs/course/WHAT_MATTHIEU_DID.md` | 19376 | Branch decisions log (D-096+) and Matthieu course work audit |
| `docs/final_claims.json` | 39020 | Project-level summary, protocol, claims registry, or disclosure document |
| `docs/governance/agentic-research.md` | 34041 | Agentic workflow case study and governance documentation |
| `docs/maintenance/prune-report.md` | 20085 | Repository maintenance, prune, and release-cleanup reports |
| `docs/plans/.gitkeep` | 0 | Empty placeholder in non-empty docs/plans/ directory (removed as tracked junk) |
| `docs/plans/T00.md` | 511 | Task-level implementation and review plans (T00-T13, Study 2, course, audit) |
| `docs/plans/T01.md` | 574 | Task-level implementation and review plans (T00-T13, Study 2, course, audit) |
| `docs/plans/T02.md` | 565 | Task-level implementation and review plans (T00-T13, Study 2, course, audit) |
| `docs/plans/T03.md` | 516 | Task-level implementation and review plans (T00-T13, Study 2, course, audit) |
| `docs/plans/T04.md` | 686 | Task-level implementation and review plans (T00-T13, Study 2, course, audit) |
| `docs/plans/T05.md` | 652 | Task-level implementation and review plans (T00-T13, Study 2, course, audit) |
| `docs/plans/T06-amendment.md` | 6899 | Task-level implementation and review plans (T00-T13, Study 2, course, audit) |
| `docs/plans/T06-diagnosis.md` | 10150 | Task-level implementation and review plans (T00-T13, Study 2, course, audit) |
| `docs/plans/T06-v011-incoming-handover.md` | 12116 | Task-level implementation and review plans (T00-T13, Study 2, course, audit) |
| `docs/plans/T06-v011.md` | 4305 | Task-level implementation and review plans (T00-T13, Study 2, course, audit) |
| `docs/plans/T06.md` | 1003 | Task-level implementation and review plans (T00-T13, Study 2, course, audit) |
| `docs/plans/T07.md` | 4830 | Task-level implementation and review plans (T00-T13, Study 2, course, audit) |
| `docs/plans/T08.md` | 1774 | Task-level implementation and review plans (T00-T13, Study 2, course, audit) |
| `docs/plans/T09.md` | 3251 | Task-level implementation and review plans (T00-T13, Study 2, course, audit) |
| `docs/plans/T10-launcher.md` | 2351 | Task-level implementation and review plans (T00-T13, Study 2, course, audit) |
| `docs/plans/T10-verification.md` | 783 | Task-level implementation and review plans (T00-T13, Study 2, course, audit) |
| `docs/plans/T10.md` | 2594 | Task-level implementation and review plans (T00-T13, Study 2, course, audit) |
| `docs/plans/T11.md` | 963 | Task-level implementation and review plans (T00-T13, Study 2, course, audit) |
| `docs/plans/T12.md` | 1098 | Task-level implementation and review plans (T00-T13, Study 2, course, audit) |
| `docs/plans/T13.md` | 967 | Task-level implementation and review plans (T00-T13, Study 2, course, audit) |
| `docs/plans/audit-text.md` | 533 | Task-level implementation and review plans (T00-T13, Study 2, course, audit) |
| `docs/plans/course-economic-experiments.md` | 5157 | Task-level implementation and review plans (T00-T13, Study 2, course, audit) |
| `docs/plans/course-expanded-screen.md` | 4557 | Task-level implementation and review plans (T00-T13, Study 2, course, audit) |
| `docs/plans/course-priority-screen.md` | 4263 | Task-level implementation and review plans (T00-T13, Study 2, course, audit) |
| `docs/plans/course-regularisation.md` | 2484 | Task-level implementation and review plans (T00-T13, Study 2, course, audit) |
| `docs/plans/course-two-stage.md` | 4541 | Task-level implementation and review plans (T00-T13, Study 2, course, audit) |
| `docs/plans/study2-K-D072-eligibility.md` | 1684 | Task-level implementation and review plans (T00-T13, Study 2, course, audit) |
| `docs/plans/study2-a1a-D067-release.md` | 1453 | Task-level implementation and review plans (T00-T13, Study 2, course, audit) |
| `docs/plans/study2-a1a-block-diagnosis.md` | 1753 | Task-level implementation and review plans (T00-T13, Study 2, course, audit) |
| `docs/plans/study2-d066.md` | 1173 | Task-level implementation and review plans (T00-T13, Study 2, course, audit) |
| `docs/plans/study2-d067.md` | 778 | Task-level implementation and review plans (T00-T13, Study 2, course, audit) |
| `docs/plans/study2-posthoc.md` | 5569 | Task-level implementation and review plans (T00-T13, Study 2, course, audit) |
| `docs/plans/study2-stage1-revision.md` | 500 | Task-level implementation and review plans (T00-T13, Study 2, course, audit) |
| `docs/plans/study2-stage1.md` | 750 | Task-level implementation and review plans (T00-T13, Study 2, course, audit) |
| `docs/plans/study2-stage2.md` | 690 | Task-level implementation and review plans (T00-T13, Study 2, course, audit) |
| `docs/plans/v1.1.md` | 908 | Task-level implementation and review plans (T00-T13, Study 2, course, audit) |
| `docs/presentation/artifacts.json` | 1878 | Study 1 v1.1 release archive (hash-locked in docs/release_v1_1.json) |
| `docs/presentation/case2022.png` | 703173 | Study 1 v1.1 presentation figures, outline, and Q&A archive (guarded) |
| `docs/presentation/case2022.svg` | 37632 | Study 1 v1.1 presentation figures, outline, and Q&A archive (guarded) |
| `docs/presentation/design.png` | 368805 | Study 1 v1.1 presentation figures, outline, and Q&A archive (guarded) |
| `docs/presentation/design.svg` | 11370 | Study 1 v1.1 presentation figures, outline, and Q&A archive (guarded) |
| `docs/presentation/ladder.png` | 213252 | Study 1 v1.1 presentation figures, outline, and Q&A archive (guarded) |
| `docs/presentation/ladder.svg` | 26013 | Study 1 v1.1 presentation figures, outline, and Q&A archive (guarded) |
| `docs/presentation/placebo.png` | 316489 | Study 1 v1.1 presentation figures, outline, and Q&A archive (guarded) |
| `docs/presentation/placebo.svg` | 40625 | Study 1 v1.1 presentation figures, outline, and Q&A archive (guarded) |
| `docs/presentation/primary.png` | 195310 | Study 1 v1.1 presentation figures, outline, and Q&A archive (guarded) |
| `docs/presentation/primary.svg` | 13971 | Study 1 v1.1 presentation figures, outline, and Q&A archive (guarded) |
| `docs/presentation/qa_prep.md` | 4892 | Study 1 v1.1 presentation figures, outline, and Q&A archive (guarded) |
| `docs/presentation/slides_outline.md` | 5373 | Study 1 v1.1 presentation figures, outline, and Q&A archive (guarded) |
| `docs/presentation/static_anchor.png` | 352466 | Study 1 v1.1 presentation figures, outline, and Q&A archive (guarded) |
| `docs/presentation/static_anchor.svg` | 38373 | Study 1 v1.1 presentation figures, outline, and Q&A archive (guarded) |
| `docs/presentation/transformer_heatmap.png` | 225510 | Study 1 v1.1 presentation figures, outline, and Q&A archive (guarded) |
| `docs/presentation/transformer_heatmap.svg` | 25439 | Study 1 v1.1 presentation figures, outline, and Q&A archive (guarded) |
| `docs/presentation/wealth.png` | 768949 | Study 1 v1.1 presentation figures, outline, and Q&A archive (guarded) |
| `docs/presentation/wealth.svg` | 172818 | Study 1 v1.1 presentation figures, outline, and Q&A archive (guarded) |
| `docs/presentation/weekday_static.png` | 233617 | Study 1 v1.1 presentation figures, outline, and Q&A archive (guarded) |
| `docs/presentation/weekday_static.svg` | 13814 | Study 1 v1.1 presentation figures, outline, and Q&A archive (guarded) |
| `docs/release_v1_1.json` | 1210 | Project-level summary, protocol, claims registry, or disclosure document |
| `docs/release_v1_1_audit.json` | 867 | Study 1 v1.1 release archive (hash-locked in docs/release_v1_1.json) |
| `docs/review/codex-final.md` | 8112 | Independent read-only Codex review records |
| `docs/review/codex-phase1.md` | 9201 | Independent read-only Codex review records |
| `docs/review/codex-phase2.md` | 11934 | Independent read-only Codex review records |
| `docs/review/codex-phase3.md` | 8903 | Independent read-only Codex review records |
| `docs/review/codex-phase4.md` | 18069 | Independent read-only Codex review records |
| `docs/study2/D-060-human.md` | 6799 | Study 2 protocol, decisions, evidence archives, and registered results |
| `docs/study2/DECISIONS.md` | 44032 | Study 2 protocol, decisions, evidence archives, and registered results |
| `docs/study2/FEASIBILITY.md` | 13876 | Study 2 protocol, decisions, evidence archives, and registered results |
| `docs/study2/K-D072-eligibility.md` | 8589 | Study 2 protocol, decisions, evidence archives, and registered results |
| `docs/study2/LAUNCH.md` | 10209 | Study 2 protocol, decisions, evidence archives, and registered results |
| `docs/study2/PLAN.md` | 12143 | Study 2 protocol, decisions, evidence archives, and registered results |
| `docs/study2/POSTHOC.md` | 9967 | Study 2 protocol, decisions, evidence archives, and registered results |
| `docs/study2/PROTOCOL.md` | 30891 | Study 2 protocol, decisions, evidence archives, and registered results |
| `docs/study2/RESULTS.md` | 20413 | Study 2 protocol, decisions, evidence archives, and registered results |
| `docs/study2/STAGE2_RUNTIME.md` | 5811 | Study 2 protocol, decisions, evidence archives, and registered results |
| `docs/study2/a1a-D067-release.md` | 9333 | Study 2 protocol, decisions, evidence archives, and registered results |
| `docs/study2/a1a-block-diagnosis.md` | 18679 | Study 2 protocol, decisions, evidence archives, and registered results |
| `docs/study2/artifacts-D066.json` | 2411 | Study 2 protocol, decisions, evidence archives, and registered results |
| `docs/study2/audit-claude.md` | 28288 | Study 2 protocol, decisions, evidence archives, and registered results |
| `docs/study2/evidence/A1a-calibration.json` | 126629 | Study 2 protocol, decisions, evidence archives, and registered results |
| `docs/study2/evidence/K-D072-human.json` | 2195 | Study 2 protocol, decisions, evidence archives, and registered results |
| `docs/study2/evidence/a1a-D067-diagnostics.json` | 226308 | Study 2 protocol, decisions, evidence archives, and registered results |
| `docs/study2/evidence/a1a-D067-release-authorization.json` | 1271 | Study 2 protocol, decisions, evidence archives, and registered results |
| `docs/study2/evidence/controls-A1a-D066.json` | 33133 | Study 2 protocol, decisions, evidence archives, and registered results |
| `docs/study2/evidence/controls-A1a-selected.json` | 36406 | Study 2 protocol, decisions, evidence archives, and registered results |
| `docs/study2/evidence/controls-A1a.json` | 31372 | Study 2 protocol, decisions, evidence archives, and registered results |
| `docs/study2/evidence/controls-A1b.json` | 31423 | Study 2 protocol, decisions, evidence archives, and registered results |
| `docs/study2/evidence/forecaster-calibration.json` | 9858 | Study 2 protocol, decisions, evidence archives, and registered results |
| `docs/study2/evidence/forecaster-control.json` | 18934 | Study 2 protocol, decisions, evidence archives, and registered results |
| `docs/study2/evidence/risk-linear-replay.json` | 1959 | Study 2 protocol, decisions, evidence archives, and registered results |
| `docs/study2/evidence/risk-linear.json` | 18762 | Study 2 protocol, decisions, evidence archives, and registered results |
| `docs/study2/evidence/scratch-A1a.json` | 25420 | Study 2 protocol, decisions, evidence archives, and registered results |
| `docs/study2/evidence/scratch-verification.json` | 752 | Study 2 protocol, decisions, evidence archives, and registered results |
| `docs/study2/feasibility.json` | 549617 | Study 2 protocol, decisions, evidence archives, and registered results |
| `docs/study2/freeze.json` | 8977 | Study 2 protocol, decisions, evidence archives, and registered results |
| `docs/study2/hardware.json` | 1045 | Study 2 protocol, decisions, evidence archives, and registered results |
| `docs/study2/history/STAGE1_HANDOVER.md` | 7080 | Study 2 protocol, decisions, evidence archives, and registered results |
| `docs/study2/reclassification.json` | 1811 | Study 2 protocol, decisions, evidence archives, and registered results |
| `docs/study2/runtime-D066.json` | 1988 | Study 2 protocol, decisions, evidence archives, and registered results |
| `docs/archive/study3/DECISIONS.md` | 1902 | Study 3 synthetic-pretraining design draft (archived, not executed) |
| `docs/archive/study3/PLAN.md` | 12481 | Study 3 synthetic-pretraining design draft (archived, not executed) |
| `docs/archive/study3/PROTOCOL.md` | 19554 | Study 3 synthetic-pretraining design draft (archived, not executed) |
| `docs/archive/study4/PLAN.md` | 17559 | Study 4 / Study 4-5 design draft and data audits (archived, not executed) |
| `docs/archive/study4/PROTOCOL.md` | 82409 | Study 4 / Study 4-5 design draft and data audits (archived, not executed) |
| `docs/study4/data-audit-french.md` | 9448 | Study 4 / Study 4-5 design draft and data audits (archived, not executed) |
| `docs/study4/data-audit-intl-listing.json` | 151903 | Study 4 / Study 4-5 design draft and data audits (archived, not executed) |
| `docs/study4/data-audit-intl.md` | 11859 | Study 4 / Study 4-5 design draft and data audits (archived, not executed) |
| `docs/study4/data-audit-macro.md` | 13795 | Study 4 / Study 4-5 design draft and data audits (archived, not executed) |
| `docs/archive/study45/DECISIONS.md` | 9046 | Study 4 / Study 4-5 design draft and data audits (archived, not executed) |
| `docs/archive/study45/human-instruction.md` | 7113 | Study 4 / Study 4-5 design draft and data audits (archived, not executed) |
| `docs/study5/D-118-correction.md` | 3009 | Study 5 frozen protocols, D-118/D-120 records, results, post-hoc, and runtime docs |
| `docs/study5/IMPLEMENTATION_NOTES.md` | 8232 | Study 5 frozen protocols, D-118/D-120 records, results, post-hoc, and runtime docs |
| `docs/study5/PLAN.md` | 8353 | Study 5 frozen protocols, D-118/D-120 records, results, post-hoc, and runtime docs |
| `docs/study5/POSTHOC.md` | 4071 | Study 5 frozen protocols, D-118/D-120 records, results, post-hoc, and runtime docs |
| `docs/study5/PROTOCOL.md` | 53753 | Study 5 frozen protocols, D-118/D-120 records, results, post-hoc, and runtime docs |
| `docs/study5/PROTOCOL_FAMILY_L.md` | 7339 | Study 5 frozen protocols, D-118/D-120 records, results, post-hoc, and runtime docs |
| `docs/study5/RESULTS.md` | 39875 | Study 5 frozen protocols, D-118/D-120 records, results, post-hoc, and runtime docs |
| `docs/study5/RUNTIME.md` | 1791 | Study 5 frozen protocols, D-118/D-120 records, results, post-hoc, and runtime docs |
| `docs/study5/STATUS.md` | 1160 | Study 5 frozen protocols, D-118/D-120 records, results, post-hoc, and runtime docs |
| `docs/study5/oracle-power-D118.json` | 13195 | Study 5 frozen protocols, D-118/D-120 records, results, post-hoc, and runtime docs |
| `docs/synthesis.md` | 12375 | Project-level summary, protocol, claims registry, or disclosure document |
| `environments/study2-forecaster/.gitignore` | 7 | Pinned Study 2 forecaster environment configuration |
| `environments/study2-forecaster/pyproject.toml` | 390 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `environments/study2-forecaster/uv.lock` | 129075 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `environments/study5-family-l/pyproject.toml` | 3459 | Pinned Study 5 Family L Python 3.12 environment (pyproject.toml + uv.lock) |
| `environments/study5-family-l/uv.lock` | 255325 | Pinned Study 5 Family L Python 3.12 environment (pyproject.toml + uv.lock) |
| `llm_use.md` | 1062 | Study 1 v1.1 release archive (hash-locked in docs/release_v1_1.json) |
| `notebooks/report.html` | 2208030 | Study 1 v1.1 release archive (hash-locked in docs/release_v1_1.json) |
| `notebooks/report.ipynb` | 2666971 | Study 1 v1.1 release archive (hash-locked in docs/release_v1_1.json) |
| `pyproject.toml` | 2254 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `results/calibration/epochs.json` | 83898 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/grid.csv` | 10040 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/lambda.json` | 2049 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/manifest.json` | 1154 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/selected.md` | 707 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/linear_flat_lr1e-02_wd1e-02_seed0.json` | 541 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/linear_flat_lr1e-02_wd1e-02_seed1.json` | 541 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/linear_flat_lr1e-02_wd1e-02_seed2.json` | 541 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/linear_flat_lr1e-02_wd1e-04_seed0.json` | 540 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/linear_flat_lr1e-02_wd1e-04_seed1.json` | 540 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/linear_flat_lr1e-02_wd1e-04_seed2.json` | 540 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/linear_flat_lr1e-03_wd1e-02_seed0.json` | 541 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/linear_flat_lr1e-03_wd1e-02_seed1.json` | 541 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/linear_flat_lr1e-03_wd1e-02_seed2.json` | 541 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/linear_flat_lr1e-03_wd1e-04_seed0.json` | 543 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/linear_flat_lr1e-03_wd1e-04_seed1.json` | 543 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/linear_flat_lr1e-03_wd1e-04_seed2.json` | 543 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/linear_flat_lr1e-04_wd1e-02_seed0.json` | 543 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/linear_flat_lr1e-04_wd1e-02_seed1.json` | 543 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/linear_flat_lr1e-04_wd1e-02_seed2.json` | 543 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/linear_flat_lr1e-04_wd1e-04_seed0.json` | 542 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/linear_flat_lr1e-04_wd1e-04_seed1.json` | 542 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/linear_flat_lr1e-04_wd1e-04_seed2.json` | 542 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/linear_lr1e-02_wd1e-02_seed0.json` | 535 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/linear_lr1e-02_wd1e-02_seed1.json` | 535 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/linear_lr1e-02_wd1e-02_seed2.json` | 535 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/linear_lr1e-02_wd1e-04_seed0.json` | 538 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/linear_lr1e-02_wd1e-04_seed1.json` | 538 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/linear_lr1e-02_wd1e-04_seed2.json` | 538 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/linear_lr1e-03_wd1e-02_seed0.json` | 537 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/linear_lr1e-03_wd1e-02_seed1.json` | 537 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/linear_lr1e-03_wd1e-02_seed2.json` | 537 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/linear_lr1e-03_wd1e-04_seed0.json` | 540 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/linear_lr1e-03_wd1e-04_seed1.json` | 540 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/linear_lr1e-03_wd1e-04_seed2.json` | 540 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/linear_lr1e-04_wd1e-02_seed0.json` | 539 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/linear_lr1e-04_wd1e-02_seed1.json` | 539 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/linear_lr1e-04_wd1e-02_seed2.json` | 539 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/linear_lr1e-04_wd1e-04_seed0.json` | 539 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/linear_lr1e-04_wd1e-04_seed1.json` | 539 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/linear_lr1e-04_wd1e-04_seed2.json` | 539 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/mlp_lr1e-02_wd1e-02_seed0.json` | 532 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/mlp_lr1e-02_wd1e-02_seed1.json` | 532 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/mlp_lr1e-02_wd1e-02_seed2.json` | 533 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/mlp_lr1e-02_wd1e-04_seed0.json` | 535 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/mlp_lr1e-02_wd1e-04_seed1.json` | 535 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/mlp_lr1e-02_wd1e-04_seed2.json` | 534 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/mlp_lr1e-03_wd1e-02_seed0.json` | 534 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/mlp_lr1e-03_wd1e-02_seed1.json` | 533 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/mlp_lr1e-03_wd1e-02_seed2.json` | 535 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/mlp_lr1e-03_wd1e-04_seed0.json` | 537 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/mlp_lr1e-03_wd1e-04_seed1.json` | 536 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/mlp_lr1e-03_wd1e-04_seed2.json` | 535 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/mlp_lr1e-04_wd1e-02_seed0.json` | 534 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/mlp_lr1e-04_wd1e-02_seed1.json` | 535 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/mlp_lr1e-04_wd1e-02_seed2.json` | 537 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/mlp_lr1e-04_wd1e-04_seed0.json` | 538 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/mlp_lr1e-04_wd1e-04_seed1.json` | 538 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/mlp_lr1e-04_wd1e-04_seed2.json` | 537 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/transformer_lr1e-02_wd1e-02_seed0.json` | 544 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/transformer_lr1e-02_wd1e-02_seed1.json` | 540 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/transformer_lr1e-02_wd1e-02_seed2.json` | 543 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/transformer_lr1e-02_wd1e-04_seed0.json` | 544 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/transformer_lr1e-02_wd1e-04_seed1.json` | 544 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/transformer_lr1e-02_wd1e-04_seed2.json` | 545 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/transformer_lr1e-03_wd1e-02_seed0.json` | 541 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/transformer_lr1e-03_wd1e-02_seed1.json` | 544 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/transformer_lr1e-03_wd1e-02_seed2.json` | 538 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/transformer_lr1e-03_wd1e-04_seed0.json` | 543 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/transformer_lr1e-03_wd1e-04_seed1.json` | 544 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/transformer_lr1e-03_wd1e-04_seed2.json` | 544 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/transformer_lr1e-04_wd1e-02_seed0.json` | 542 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/transformer_lr1e-04_wd1e-02_seed1.json` | 545 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/transformer_lr1e-04_wd1e-02_seed2.json` | 544 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/transformer_lr1e-04_wd1e-04_seed0.json` | 544 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/transformer_lr1e-04_wd1e-04_seed1.json` | 547 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/trajectories/transformer_lr1e-04_wd1e-04_seed2.json` | 545 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/calibration/worker_replay.json` | 1298 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/controls/t06.json` | 11660 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/controls/t07.json` | 13310 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/controls/t08.json` | 12438 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/controls/t13-first-full.json` | 13758 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/controls/t13.json` | 13758 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/dev/correlations.csv` | 268 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/dev/diagnostics.json` | 105 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/dev/holdings_overlap.csv` | 143 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/dev/returns_weekday_0.csv` | 34339 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/dev/returns_weekday_1.csv` | 37952 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/dev/returns_weekday_2.csv` | 38188 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/dev/returns_weekday_3.csv` | 38177 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/dev/returns_weekday_4.csv` | 38238 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/dev/sleeve_weights.png` | 149150 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/dev/weekday_diagnostics.csv` | 2158 | Study 1 development, calibration, and synthetic-control evidence (guarded) |
| `results/final/allocations.csv` | 1923666 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/allocations_linear_ensemble.png` | 176699 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/allocations_linear_flat_ensemble.png` | 187034 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/allocations_mlp_ensemble.png` | 198643 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/allocations_static_optimal.png` | 49250 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/allocations_transformer_ensemble.png` | 186029 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/artifacts.json` | 5204 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/case2022_allocations_linear_ensemble.csv` | 2394 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/case2022_allocations_linear_ensemble.png` | 43029 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/case2022_allocations_static_optimal.csv` | 3855 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/case2022_allocations_static_optimal.png` | 42208 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/case2022_allocations_transformer_ensemble.csv` | 2645 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/case2022_allocations_transformer_ensemble.png` | 44126 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/case2022_exposures_linear_ensemble.csv` | 2874 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/case2022_exposures_linear_ensemble.png` | 44489 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/case2022_exposures_static_optimal.csv` | 4950 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/case2022_exposures_static_optimal.png` | 43834 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/case2022_exposures_transformer_ensemble.csv` | 3175 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/case2022_exposures_transformer_ensemble.png` | 45469 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/case2022_returns.csv` | 7350 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/case2022_shifts.csv` | 365 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/case2022_wealth.png` | 213592 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/concentration.csv` | 5932 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/concentration_weeks.csv` | 27016 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/confidence_intervals.csv` | 3927 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/confidence_intervals.md` | 4563 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/cost_sensitivity.csv` | 22337 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/course_concepts.md` | 3324 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/decisions.md` | 37793 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/exposures.csv` | 2613376 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/fold_metrics.csv` | 142946 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/ladder.csv` | 19319 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/ladder.md` | 22047 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/llm_use.md` | 7453 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/placebo.csv` | 43474 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/placebo.png` | 43871 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/posthoc/analysis.json` | 860 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/posthoc/artifacts.json` | 2234 | Study 1 v1.1 release archive (hash-locked in docs/release_v1_1.json) |
| `results/final/posthoc/attribution.csv` | 367 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/posthoc/benchmark_cis.csv` | 2522 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/posthoc/benchmarks.csv` | 3612 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/posthoc/case2022.csv` | 352 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/posthoc/claims.json` | 5080 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/posthoc/decisions.md` | 42029 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/posthoc/design.png` | 145623 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/posthoc/editorial.json` | 605 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/posthoc/fold_mean_path.csv` | 90304 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/posthoc/fresh_clone.json` | 5247 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/posthoc/heatmap_linear_ensemble.png` | 56651 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/posthoc/heatmap_linear_flat_ensemble.png` | 57882 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/posthoc/heatmap_mlp_ensemble.png` | 58377 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/posthoc/heatmap_static_optimal.png` | 50083 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/posthoc/heatmap_transformer_ensemble.png` | 57419 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/posthoc/llm_use.md` | 10186 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/posthoc/placebo_intensity.csv` | 65637 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/posthoc/static_anchor.csv` | 2176 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/posthoc/timing_tilt.csv` | 2069 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/posthoc/wealth.csv` | 159602 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/posthoc/wealth.png` | 354701 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/primary.json` | 2582 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/primary_point_estimates.json` | 130 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/robustness.json` | 1540 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/seed_distribution.csv` | 2277 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/study_context.json` | 118207 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/verification.json` | 1656 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/wealth.csv` | 709173 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/wealth.png` | 168275 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/weekday_0_returns.csv` | 134171 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/weekday_1_returns.csv` | 148282 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/weekday_2_returns.csv` | 148305 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/weekday_3_returns.csv` | 148283 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/weekday_4_returns.csv` | 148115 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/weekday_anchors.csv` | 6976 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/weekdays.csv` | 8150 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/final/weekly_returns.csv` | 844262 | Study 1 registered and v1.1 post-hoc evaluation artifacts (guarded) |
| `results/runtime_estimate.json` | 6695 | Study 1 walk-forward manifest summary |
| `results/runtime_probe.json` | 12273 | Study 1 walk-forward manifest summary |
| `results/study2/.gitignore` | 51 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/eligibility/D072/EWC-unseal.json` | 928 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/eligibility/D072/EWC-verdict.json` | 481 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/eligibility/D072/EWJ-corporate-action.json` | 679 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/eligibility/D072/EWU-unseal.json` | 928 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/eligibility/D072/EWU-verdict.json` | 569 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/eligibility/D072/archive/EWJ-failed-check.json` | 84 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/eligibility/D072/archive/EWJ-unseal.json` | 674 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/eligibility/D072/hashes.json` | 1012 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/eligibility/D072/human-decision.json` | 2195 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/eligibility/D072/launch-plan.json` | 122519 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/eligibility/D072/selection.json` | 921 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/evaluation/K.json` | 38390 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/evaluation/README.md` | 1268 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/evaluation/diagnostics.json` | 81334 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/evaluation/forecaster.json` | 30939 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/evaluation/independent_check.json` | 94504 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/evaluation/integrity.json` | 698464 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/evaluation/primary.json` | 46481 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/evaluation/secondary.json` | 78290 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/evaluation/tables/case2022_A1a.csv` | 3067 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/evaluation/tables/case2022_K.csv` | 1735 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/evaluation/tables/case2022_weekly_A1a.csv` | 58764 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/evaluation/tables/case2022_weekly_K.csv` | 31654 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/evaluation/tables/contrasts.csv` | 41679 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/evaluation/tables/diagnostics_A1a.csv` | 9118 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/evaluation/tables/diagnostics_K.csv` | 5329 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/evaluation/tables/fold_mean_tilt_A1a.csv` | 46793 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/evaluation/tables/fold_mean_tilt_K.csv` | 24896 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/evaluation/tables/forecaster_annual.csv` | 6679 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/evaluation/tables/forecaster_scores.csv` | 465 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/evaluation/tables/forecaster_tests.csv` | 1839 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/evaluation/tables/holm26.csv` | 2479 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/evaluation/tables/levels_A1a.csv` | 13858 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/evaluation/tables/levels_K.csv` | 5809 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/evaluation/tables/placebo_percentiles.csv` | 2418 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/evaluation/tables/timing_tilt_A1a.csv` | 37025 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/evaluation/tables/timing_tilt_K.csv` | 19447 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/posthoc/README.md` | 1040 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/posthoc/robust_static.json` | 36601 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/posthoc/robust_static_tables/contrasts.csv` | 4640 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/posthoc/robust_static_tables/fold_weights.csv` | 15263 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/posthoc/robust_static_tables/levels.csv` | 2320 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/posthoc/vol_managed.json` | 20973 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/posthoc/vol_managed_tables/contrasts.csv` | 5598 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/posthoc/vol_managed_tables/hac.csv` | 637 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/posthoc/vol_managed_tables/levels.csv` | 2021 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/posthoc/vol_managed_tables/weekly.csv` | 282095 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/primary_complete.json` | 618 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/releases/A1a-D067/archive/D067-diagnostics.json` | 226308 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/releases/A1a-D067/archive/raw-metadata/BLOCKED.json` | 30948 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/releases/A1a-D067/archive/raw-metadata/FIRST_FOLD.json` | 61 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/releases/A1a-D067/archive/raw-metadata/manifest.json` | 67733 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/releases/A1a-D067/archive/raw-metadata/owner.json` | 304 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/releases/A1a-D067/archive/raw-metadata/progress.log` | 49941 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/releases/A1a-D067/archive/raw-metadata/sessions/610ad3e9ed484c77b44c2841374030b0/end.json` | 125 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/releases/A1a-D067/archive/raw-metadata/sessions/610ad3e9ed484c77b44c2841374030b0/start.json` | 131 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/releases/A1a-D067/archive/raw-metadata/supervisor.lock` | 1 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/releases/A1a-D067/authorization.json` | 1271 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/releases/A1a-D067/check-c.json` | 9848 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/releases/A1a-D067/hashes.json` | 1731 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/releases/A1a-D067/primary_complete.json` | 618 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/releases/A1a-D067/raw-inventory.json` | 79073 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/releases/A1a-D067/stitched.npz` | 3056716 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study2/releases/A1a-D067/summary.json` | 28824 | Study 2 registered evaluation, post-hoc tables, and A1a release archive (guarded) |
| `results/study5/.gitignore` | 37 | Study 5 directory ignore rule or archived deep-hedging parameter estimate |
| `results/study5/bundle/.gitattributes` | 15 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/README.md` | 1926 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/bundle_manifest.json` | 33594 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2013_s0.npz` | 5277 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2013_s1.npz` | 5277 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2013_s2.npz` | 5278 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2013_s3.npz` | 5274 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2013_s4.npz` | 5279 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2014_s0.npz` | 5279 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2014_s1.npz` | 5273 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2014_s2.npz` | 5285 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2014_s3.npz` | 5276 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2014_s4.npz` | 5282 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2015_s0.npz` | 5276 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2015_s1.npz` | 5283 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2015_s2.npz` | 5273 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2015_s3.npz` | 5281 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2015_s4.npz` | 5276 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2016_s0.npz` | 5281 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2016_s1.npz` | 5271 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2016_s2.npz` | 5283 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2016_s3.npz` | 5270 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2016_s4.npz` | 5272 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2017_s0.npz` | 5275 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2017_s1.npz` | 5277 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2017_s2.npz` | 5287 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2017_s3.npz` | 5276 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2017_s4.npz` | 5277 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2018_s0.npz` | 5274 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2018_s1.npz` | 5290 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2018_s2.npz` | 5274 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2018_s3.npz` | 5270 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2018_s4.npz` | 5279 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2019_s0.npz` | 5271 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2019_s1.npz` | 5276 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2019_s2.npz` | 5274 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2019_s3.npz` | 5291 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2019_s4.npz` | 5288 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2020_s0.npz` | 5276 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2020_s1.npz` | 5283 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2020_s2.npz` | 5275 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2020_s3.npz` | 5277 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2020_s4.npz` | 5284 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2021_s0.npz` | 5286 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2021_s1.npz` | 5272 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2021_s2.npz` | 5285 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2021_s3.npz` | 5287 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2021_s4.npz` | 5273 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2022_s0.npz` | 5282 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2022_s1.npz` | 5267 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2022_s2.npz` | 5291 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2022_s3.npz` | 5287 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2022_s4.npz` | 5280 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2023_s0.npz` | 5276 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2023_s1.npz` | 5263 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2023_s2.npz` | 5285 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2023_s3.npz` | 5283 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2023_s4.npz` | 5275 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2024_s0.npz` | 5278 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2024_s1.npz` | 5276 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2024_s2.npz` | 5289 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2024_s3.npz` | 5271 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2024_s4.npz` | 5266 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2025_s0.npz` | 5280 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2025_s1.npz` | 5281 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2025_s2.npz` | 5284 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2025_s3.npz` | 5284 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/etf/A1_states__2025_s4.npz` | 5276 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/outputs/forecaster/F1__all.npz` | 1006565 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/outputs/learning_curve/A1__10.npz` | 502080 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/outputs/learning_curve/A1__20.npz` | 499321 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/outputs/learning_curve/A1__40.npz` | 490870 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/outputs/learning_curve/A1__5.npz` | 509246 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/outputs/learning_curve/F1__10.npz` | 1006526 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/outputs/learning_curve/F1__20.npz` | 1006355 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/outputs/learning_curve/F1__40.npz` | 1006472 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/outputs/learning_curve/F1__5.npz` | 1006598 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/outputs/pretest/A1S__all.npz` | 195899 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/outputs/pretest/A1__all.npz` | 196911 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/outputs/pretest/B2__all.npz` | 7303 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/outputs/pretest/F1__all.npz` | 386837 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/outputs/pretest/L1__all.npz` | 27699 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/outputs/pretest/L2__all.npz` | 40601 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/outputs/pretest/L3__all.npz` | 52122 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/outputs/pretest/M1__all.npz` | 196988 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/outputs/pretest/M2__all.npz` | 196896 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/outputs/pretest/M3__all.npz` | 197770 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/outputs/pretest/M4__all.npz` | 373966 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/outputs/pretest/M5a__all.npz` | 193001 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/outputs/pretest/M5b__all.npz` | 201316 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/outputs/walkforward/A1S__all.npz` | 510610 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/outputs/walkforward/A1__all.npz` | 492217 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/outputs/walkforward/B2__all.npz` | 16612 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/outputs/walkforward/L1__all.npz` | 68646 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/outputs/walkforward/L2__all.npz` | 182220 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/outputs/walkforward/L3__all.npz` | 126179 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/outputs/walkforward/M1__all.npz` | 501240 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/outputs/walkforward/M2__all.npz` | 512578 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/outputs/walkforward/M3__all.npz` | 511083 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/outputs/walkforward/M4__all.npz` | 971145 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/outputs/walkforward/M5a__all.npz` | 504923 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/outputs/walkforward/M5b__all.npz` | 524749 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/runs/controls/completion.json` | 342 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/runs/controls/manifest.json` | 742 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/runs/controls/sessions/b0e3667f26264dd9a273f894fbcf6fa0/end.json` | 175 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/runs/controls/sessions/b0e3667f26264dd9a273f894fbcf6fa0/start.json` | 332 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/runs/controls/units_index.json` | 92783 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/runs/controls/verdict.json` | 2002 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/runs/controls/verdict_meta.json` | 175 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/runs/controls_l/completion.json` | 342 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/runs/controls_l/manifest.json` | 1402 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/runs/controls_l/sessions/9852d90fe09948f38d83f5a0cdaec9f5/end.json` | 175 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/runs/controls_l/sessions/9852d90fe09948f38d83f5a0cdaec9f5/start.json` | 332 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/runs/controls_l/units_index.json` | 30903 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/runs/controls_l/verdict.json` | 665 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/runs/controls_l/verdict_meta.json` | 635 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/runs/forecaster/completion.json` | 344 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/runs/forecaster/manifest.json` | 1290 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/runs/forecaster/sessions/786fbe77d6984f31b7af1e948123837f/end.json` | 177 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/runs/forecaster/sessions/786fbe77d6984f31b7af1e948123837f/start.json` | 333 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/runs/forecaster/units_index.json` | 33023 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/runs/learning_curve/completion.json` | 346 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/runs/learning_curve/manifest.json` | 1290 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/runs/learning_curve/sessions/99af575ed3b840ba8be38e04c3ea6fd7/end.json` | 179 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/runs/learning_curve/sessions/99af575ed3b840ba8be38e04c3ea6fd7/start.json` | 334 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/runs/learning_curve/units_index.json` | 262863 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/runs/pretest/completion.json` | 344 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/runs/pretest/manifest.json` | 1939 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/runs/pretest/receipt.json` | 1281 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/runs/pretest/sessions/bea8d88ca97a4bc58974275f97a4526f/end.json` | 177 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/runs/pretest/sessions/bea8d88ca97a4bc58974275f97a4526f/start.json` | 333 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/runs/pretest/units_index.json` | 144933 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/runs/tuning/manifest.json` | 796 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/runs/tuning/sessions/8e1f85adfa334ca0b4f84d8f16e8aa72/end.json` | 128 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/runs/tuning/sessions/8e1f85adfa334ca0b4f84d8f16e8aa72/start.json` | 125 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/runs/tuning/sessions/b7312fc012904a93960596cf085be0bc/end.json` | 124 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/runs/tuning/sessions/b7312fc012904a93960596cf085be0bc/start.json` | 125 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/runs/tuning/units_index.json` | 35769 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/runs/tuning_ext/manifest.json` | 796 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/runs/tuning_ext/sessions/f2199a51faa94e8bb98b8f6fc2c44ace/end.json` | 128 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/runs/tuning_ext/sessions/f2199a51faa94e8bb98b8f6fc2c44ace/start.json` | 125 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/runs/tuning_ext/units_index.json` | 51258 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/runs/tuning_l/completion.json` | 342 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/runs/tuning_l/manifest.json` | 1939 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/runs/tuning_l/sessions/c80fe486643544268c2dd2478bf9eabb/end.json` | 175 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/runs/tuning_l/sessions/c80fe486643544268c2dd2478bf9eabb/start.json` | 332 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/runs/tuning_l/units_index.json` | 15580 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/runs/walkforward/completion.json` | 347 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/runs/walkforward/manifest.json` | 1940 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/runs/walkforward/sessions/09cf5b9d326f4510b21f02e7990091eb/end.json` | 180 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/runs/walkforward/sessions/09cf5b9d326f4510b21f02e7990091eb/start.json` | 335 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/runs/walkforward/units_index.json` | 343801 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/seeds/pretest/A1.npz` | 88916 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/seeds/pretest/A1S.npz` | 98799 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/seeds/pretest/B2.npz` | 9205 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/seeds/pretest/L1.npz` | 9089 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/seeds/pretest/L2.npz` | 16003 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/seeds/pretest/L3.npz` | 41158 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/seeds/pretest/M1.npz` | 93749 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/seeds/pretest/M2.npz` | 95365 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/seeds/pretest/M3.npz` | 98362 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/seeds/pretest/M4.npz` | 20580 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/seeds/pretest/M5a.npz` | 94972 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/seeds/pretest/M5b.npz` | 88813 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/seeds/walkforward/A1.npz` | 220387 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/seeds/walkforward/A1S.npz` | 256563 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/seeds/walkforward/B2.npz` | 22160 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/seeds/walkforward/L1.npz` | 21833 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/seeds/walkforward/L2.npz` | 104729 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/seeds/walkforward/L3.npz` | 105334 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/seeds/walkforward/M1.npz` | 232891 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/seeds/walkforward/M2.npz` | 249030 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/seeds/walkforward/M3.npz` | 253359 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/seeds/walkforward/M4.npz` | 51753 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/seeds/walkforward/M5a.npz` | 246678 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/seeds/walkforward/M5b.npz` | 216584 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/bundle/tuning/tuning_subset.json` | 5912 | Study 5 hashed evaluation bundle for no-training clean-clone reproduction |
| `results/study5/diagnostics/boundary/boundary.json` | 11851 | Study 5 pre-test development diagnostics (boundary, concentration, rho scale/table) |
| `results/study5/diagnostics/concentration/concentration.json` | 29028 | Study 5 pre-test development diagnostics (boundary, concentration, rho scale/table) |
| `results/study5/diagnostics/concentration/concentration.txt` | 2388 | Study 5 pre-test development diagnostics (boundary, concentration, rho scale/table) |
| `results/study5/diagnostics/rho_scale/rho_scale.json` | 5416 | Study 5 pre-test development diagnostics (boundary, concentration, rho scale/table) |
| `results/study5/diagnostics/rho_table/rho_table.json` | 3461 | Study 5 pre-test development diagnostics (boundary, concentration, rho scale/table) |
| `results/study5/estimation.json` | 16009 | Study 5 directory ignore rule or archived deep-hedging parameter estimate |
| `results/study5/final/etf_continuity.csv` | 629 | Study 5 registered test (2000-2025) official tables and hashed manifest |
| `results/study5/final/family_l.json` | 780 | Study 5 registered test (2000-2025) official tables and hashed manifest |
| `results/study5/final/family_l_tests.csv` | 1955 | Study 5 registered test (2000-2025) official tables and hashed manifest |
| `results/study5/final/family_m.json` | 1486 | Study 5 registered test (2000-2025) official tables and hashed manifest |
| `results/study5/final/family_m_m3_regimes.csv` | 381 | Study 5 registered test (2000-2025) official tables and hashed manifest |
| `results/study5/final/family_m_tests.csv` | 1765 | Study 5 registered test (2000-2025) official tables and hashed manifest |
| `results/study5/final/h1.json` | 494 | Study 5 registered test (2000-2025) official tables and hashed manifest |
| `results/study5/final/h2.json` | 407 | Study 5 registered test (2000-2025) official tables and hashed manifest |
| `results/study5/final/h3.json` | 1102 | Study 5 registered test (2000-2025) official tables and hashed manifest |
| `results/study5/final/h3_table.csv` | 4687 | Study 5 registered test (2000-2025) official tables and hashed manifest |
| `results/study5/final/h4.json` | 1135 | Study 5 registered test (2000-2025) official tables and hashed manifest |
| `results/study5/final/h4_table.csv` | 4812 | Study 5 registered test (2000-2025) official tables and hashed manifest |
| `results/study5/final/hard_stops.json` | 4680 | Study 5 registered test (2000-2025) official tables and hashed manifest |
| `results/study5/final/ladder_summary.csv` | 2180 | Study 5 registered test (2000-2025) official tables and hashed manifest |
| `results/study5/final/primary_holm.json` | 363 | Study 5 registered test (2000-2025) official tables and hashed manifest |
| `results/study5/final/secondary.json` | 1375 | Study 5 registered test (2000-2025) official tables and hashed manifest |
| `results/study5/final/secondary_by_year.csv` | 41419 | Study 5 registered test (2000-2025) official tables and hashed manifest |
| `results/study5/final/secondary_cost_sensitivity.csv` | 6199 | Study 5 registered test (2000-2025) official tables and hashed manifest |
| `results/study5/final/secondary_subperiods.csv` | 3354 | Study 5 registered test (2000-2025) official tables and hashed manifest |
| `results/study5/final/secondary_summary.csv` | 1831 | Study 5 registered test (2000-2025) official tables and hashed manifest |
| `results/study5/final/summary.json` | 3934 | Study 5 registered test (2000-2025) official tables and hashed manifest |
| `results/study5/final/tables_manifest.json` | 7128 | Study 5 registered test (2000-2025) official tables and hashed manifest |
| `results/study5/final_pretest/family_l.json` | 717 | Study 5 registered pre-test (1990-1999) descriptive tables and hashed manifest |
| `results/study5/final_pretest/family_l_tests.csv` | 1969 | Study 5 registered pre-test (1990-1999) descriptive tables and hashed manifest |
| `results/study5/final_pretest/family_m.json` | 1331 | Study 5 registered pre-test (1990-1999) descriptive tables and hashed manifest |
| `results/study5/final_pretest/family_m_m3_regimes.csv` | 381 | Study 5 registered pre-test (1990-1999) descriptive tables and hashed manifest |
| `results/study5/final_pretest/family_m_tests.csv` | 1711 | Study 5 registered pre-test (1990-1999) descriptive tables and hashed manifest |
| `results/study5/final_pretest/h1.json` | 491 | Study 5 registered pre-test (1990-1999) descriptive tables and hashed manifest |
| `results/study5/final_pretest/h2.json` | 401 | Study 5 registered pre-test (1990-1999) descriptive tables and hashed manifest |
| `results/study5/final_pretest/h3.json` | 63 | Study 5 registered pre-test (1990-1999) descriptive tables and hashed manifest |
| `results/study5/final_pretest/h4.json` | 63 | Study 5 registered pre-test (1990-1999) descriptive tables and hashed manifest |
| `results/study5/final_pretest/hard_stops.json` | 1912 | Study 5 registered pre-test (1990-1999) descriptive tables and hashed manifest |
| `results/study5/final_pretest/ladder_summary.csv` | 2168 | Study 5 registered pre-test (1990-1999) descriptive tables and hashed manifest |
| `results/study5/final_pretest/primary_holm.json` | 273 | Study 5 registered pre-test (1990-1999) descriptive tables and hashed manifest |
| `results/study5/final_pretest/secondary.json` | 1325 | Study 5 registered pre-test (1990-1999) descriptive tables and hashed manifest |
| `results/study5/final_pretest/secondary_by_year.csv` | 15973 | Study 5 registered pre-test (1990-1999) descriptive tables and hashed manifest |
| `results/study5/final_pretest/secondary_cost_sensitivity.csv` | 6138 | Study 5 registered pre-test (1990-1999) descriptive tables and hashed manifest |
| `results/study5/final_pretest/secondary_summary.csv` | 1819 | Study 5 registered pre-test (1990-1999) descriptive tables and hashed manifest |
| `results/study5/final_pretest/summary.json` | 3425 | Study 5 registered pre-test (1990-1999) descriptive tables and hashed manifest |
| `results/study5/final_pretest/tables_manifest.json` | 4812 | Study 5 registered pre-test (1990-1999) descriptive tables and hashed manifest |
| `results/study5/posthoc/README.md` | 2453 | Study 5 post-hoc exploratory diagnostics and hashed manifest |
| `results/study5/posthoc/b2_convergence.json` | 2881 | Study 5 post-hoc exploratory diagnostics and hashed manifest |
| `results/study5/posthoc/f1_crash_weeks.csv` | 6294 | Study 5 post-hoc exploratory diagnostics and hashed manifest |
| `results/study5/posthoc/f1_ensemble_diagnostics.json` | 18134 | Study 5 post-hoc exploratory diagnostics and hashed manifest |
| `results/study5/posthoc/f1_logvar.csv` | 3244 | Study 5 post-hoc exploratory diagnostics and hashed manifest |
| `results/study5/posthoc/family_l_mapping.csv` | 334 | Study 5 post-hoc exploratory diagnostics and hashed manifest |
| `results/study5/posthoc/family_l_ridge_cancellation.json` | 4783 | Study 5 post-hoc exploratory diagnostics and hashed manifest |
| `results/study5/posthoc/gross_vs_net.csv` | 4443 | Study 5 post-hoc exploratory diagnostics and hashed manifest |
| `results/study5/posthoc/h4_sensitivity.json` | 2727 | Study 5 post-hoc exploratory diagnostics and hashed manifest |
| `results/study5/posthoc/har_input_diagnostics.json` | 3563 | Study 5 post-hoc exploratory diagnostics and hashed manifest |
| `results/study5/posthoc/posthoc_manifest.json` | 3855 | Study 5 post-hoc exploratory diagnostics and hashed manifest |
| `results/study5/posthoc/precision.csv` | 5305 | Study 5 post-hoc exploratory diagnostics and hashed manifest |
| `results/study5/posthoc/pretest_vs_test.csv` | 7132 | Study 5 post-hoc exploratory diagnostics and hashed manifest |
| `results/study5/posthoc/risk_aversion.csv` | 7956 | Study 5 post-hoc exploratory diagnostics and hashed manifest |
| `results/study5/posthoc/seed_dispersion.csv` | 16120 | Study 5 post-hoc exploratory diagnostics and hashed manifest |
| `results/study5/posthoc/selection_regularisation.json` | 677 | Study 5 post-hoc exploratory diagnostics and hashed manifest |
| `results/study5/posthoc/train_val_pretest_test.csv` | 2790 | Study 5 post-hoc exploratory diagnostics and hashed manifest |
| `results/study5/posthoc/yearly_vs_equal.csv` | 6791 | Study 5 post-hoc exploratory diagnostics and hashed manifest |
| `results/study5/posthoc/yearly_vs_equal_summary.csv` | 2128 | Study 5 post-hoc exploratory diagnostics and hashed manifest |
| `results/t10_manifest_summary.json` | 28905 | Study 1 walk-forward manifest summary |
| `scripts/audit_claude/assemble_report.py` | 732 | Independent Study 2 failed-controls audit scripts and outputs |
| `scripts/audit_claude/forecaster_audit.py` | 14295 | Independent Study 2 failed-controls audit scripts and outputs |
| `scripts/audit_claude/forecaster_dev_check.py` | 5204 | Independent Study 2 failed-controls audit scripts and outputs |
| `scripts/audit_claude/make_tables.py` | 7583 | Independent Study 2 failed-controls audit scripts and outputs |
| `scripts/audit_claude/out/forecaster_audit.json` | 32084 | Independent Study 2 failed-controls audit scripts and outputs |
| `scripts/audit_claude/out/forecaster_dev_check.json` | 4152 | Independent Study 2 failed-controls audit scripts and outputs |
| `scripts/audit_claude/out/risk_audit.json` | 32130 | Independent Study 2 failed-controls audit scripts and outputs |
| `scripts/audit_claude/out/risk_power_grid.json` | 67359 | Independent Study 2 failed-controls audit scripts and outputs |
| `scripts/audit_claude/out/tables.md` | 9346 | Independent Study 2 failed-controls audit scripts and outputs |
| `scripts/audit_claude/report_template.md` | 19226 | Independent Study 2 failed-controls audit scripts and outputs |
| `scripts/audit_claude/risk_audit.py` | 18433 | Independent Study 2 failed-controls audit scripts and outputs |
| `scripts/audit_claude/risk_power_grid.py` | 1964 | Independent Study 2 failed-controls audit scripts and outputs |
| `scripts/audit_claude/ruff.toml` | 156 | Independent Study 2 failed-controls audit scripts and outputs |
| `scripts/audit_claude_full/a_study1_leakage.py` | 4142 | Independent Study 1 + pre-launch Study 2 audit scripts, outputs, and cited logs |
| `scripts/audit_claude_full/a_study1_recompute.py` | 14481 | Independent Study 1 + pre-launch Study 2 audit scripts, outputs, and cited logs |
| `scripts/audit_claude_full/a_study1_robustness.py` | 6910 | Independent Study 1 + pre-launch Study 2 audit scripts, outputs, and cited logs |
| `scripts/audit_claude_full/b_controls_rerun.py` | 7390 | Independent Study 1 + pre-launch Study 2 audit scripts, outputs, and cited logs |
| `scripts/audit_claude_full/b_dev_anchor_loss.py` | 1748 | Independent Study 1 + pre-launch Study 2 audit scripts, outputs, and cited logs |
| `scripts/audit_claude_full/b_launcher_synthetic.py` | 5579 | Independent Study 1 + pre-launch Study 2 audit scripts, outputs, and cited logs |
| `scripts/audit_claude_full/b_poison_real_dev.py` | 3536 | Independent Study 1 + pre-launch Study 2 audit scripts, outputs, and cited logs |
| `scripts/audit_claude_full/b_study1_five_seed.py` | 2321 | Independent Study 1 + pre-launch Study 2 audit scripts, outputs, and cited logs |
| `scripts/audit_claude_full/log_b_attribute.txt` | 2604 | Independent Study 1 + pre-launch Study 2 audit scripts, outputs, and cited logs |
| `scripts/audit_claude_full/log_b_launcher.txt` | 696 | Independent Study 1 + pre-launch Study 2 audit scripts, outputs, and cited logs |
| `scripts/audit_claude_full/log_b_poison.txt` | 1464 | Independent Study 1 + pre-launch Study 2 audit scripts, outputs, and cited logs |
| `scripts/audit_claude_full/log_b_reproduce.txt` | 9684 | Independent Study 1 + pre-launch Study 2 audit scripts, outputs, and cited logs |
| `scripts/audit_claude_full/out_a_leakage.json` | 3610 | Independent Study 1 + pre-launch Study 2 audit scripts, outputs, and cited logs |
| `scripts/audit_claude_full/out_a_robustness.json` | 4863 | Independent Study 1 + pre-launch Study 2 audit scripts, outputs, and cited logs |
| `scripts/audit_claude_full/out_a_study1.json` | 6263 | Independent Study 1 + pre-launch Study 2 audit scripts, outputs, and cited logs |
| `scripts/audit_claude_full/out_b_controls_attribute.json` | 3109 | Independent Study 1 + pre-launch Study 2 audit scripts, outputs, and cited logs |
| `scripts/audit_claude_full/out_b_controls_reproduce.json` | 11144 | Independent Study 1 + pre-launch Study 2 audit scripts, outputs, and cited logs |
| `scripts/audit_claude_full/out_b_dev_anchor_loss.json` | 1311 | Independent Study 1 + pre-launch Study 2 audit scripts, outputs, and cited logs |
| `scripts/audit_claude_full/out_b_launcher_synthetic.json` | 695 | Independent Study 1 + pre-launch Study 2 audit scripts, outputs, and cited logs |
| `scripts/audit_claude_full/out_b_poison_real_dev.json` | 1610 | Independent Study 1 + pre-launch Study 2 audit scripts, outputs, and cited logs |
| `scripts/audit_claude_full/out_b_study1_five_seed.json` | 904 | Independent Study 1 + pre-launch Study 2 audit scripts, outputs, and cited logs |
| `scripts/build_report.py` | 18568 | Project verification, reproduction, or Study 1/2 helper script |
| `scripts/check_course_share.py` | 14279 | Project verification, reproduction, or Study 1/2 helper script |
| `scripts/diagnostics/archive_calibration.py` | 3501 | Study 1 diagnostic, calibration, and control archiving scripts |
| `scripts/diagnostics/archive_controls.py` | 2083 | Study 1 diagnostic, calibration, and control archiving scripts |
| `scripts/diagnostics/estimate_walkforward.py` | 2267 | Study 1 diagnostic, calibration, and control archiving scripts |
| `scripts/diagnostics/render_t06_attention.py` | 1915 | Study 1 diagnostic, calibration, and control archiving scripts |
| `scripts/diagnostics/summarize_calibration.py` | 2400 | Study 1 diagnostic, calibration, and control archiving scripts |
| `scripts/diagnostics/t06_amendment_results.py` | 3733 | Study 1 diagnostic, calibration, and control archiving scripts |
| `scripts/diagnostics/t06_attention.csv` | 2885 | Study 1 diagnostic, calibration, and control archiving scripts |
| `scripts/diagnostics/t06_attention.png` | 111352 | Study 1 diagnostic, calibration, and control archiving scripts |
| `scripts/diagnostics/t06_controls.json` | 1479 | Study 1 diagnostic, calibration, and control archiving scripts |
| `scripts/diagnostics/t06_sequence.json` | 39214 | Study 1 diagnostic, calibration, and control archiving scripts |
| `scripts/diagnostics/t06_sequence.py` | 11730 | Study 1 diagnostic, calibration, and control archiving scripts |
| `scripts/diagnostics/t06_v010_step_a.json` | 6389 | Study 1 diagnostic, calibration, and control archiving scripts |
| `scripts/diagnostics/t06_v010_step_b.json` | 7111 | Study 1 diagnostic, calibration, and control archiving scripts |
| `scripts/diagnostics/verify_t10.py` | 8902 | Study 1 diagnostic, calibration, and control archiving scripts |
| `scripts/diagnostics/verify_worker_replay.py` | 3084 | Study 1 diagnostic, calibration, and control archiving scripts |
| `scripts/export_report.py` | 5055 | Project verification, reproduction, or Study 1/2 helper script |
| `scripts/final_inventory.py` | 1163 | Project verification, reproduction, or Study 1/2 helper script |
| `scripts/final_review.py` | 6384 | Project verification, reproduction, or Study 1/2 helper script |
| `scripts/fresh_clone_check.py` | 3202 | Project verification, reproduction, or Study 1/2 helper script |
| `scripts/polish_release.py` | 3600 | Project verification, reproduction, or Study 1/2 helper script |
| `scripts/polish_report.py` | 27648 | Project verification, reproduction, or Study 1/2 helper script |
| `scripts/posthoc_analysis.py` | 8578 | Project verification, reproduction, or Study 1/2 helper script |
| `scripts/posthoc_inventory.py` | 1193 | Project verification, reproduction, or Study 1/2 helper script |
| `scripts/presentation_kit.py` | 25424 | Project verification, reproduction, or Study 1/2 helper script |
| `scripts/reproduce.py` | 5535 | Project verification, reproduction, or Study 1/2 helper script |
| `scripts/run_report.py` | 1265 | Project verification, reproduction, or Study 1/2 helper script |
| `scripts/run_study2.ps1` | 684 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `scripts/run_study5.ps1` | 2687 | Study 5 lock, freeze, diagnostic, launcher, and post-hoc scripts |
| `scripts/run_t10.ps1` | 3458 | Project verification, reproduction, or Study 1/2 helper script |
| `scripts/study2_K_binding.py` | 7785 | Project verification, reproduction, or Study 1/2 helper script |
| `scripts/study2_K_eligibility.py` | 7708 | Project verification, reproduction, or Study 1/2 helper script |
| `scripts/study2_archive_step.py` | 1618 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `scripts/study2_audit_risk_stop.py` | 3125 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `scripts/study2_d067_causal_supplement.py` | 3750 | Project verification, reproduction, or Study 1/2 helper script |
| `scripts/study2_diagnose_a1a.py` | 24205 | Project verification, reproduction, or Study 1/2 helper script |
| `scripts/study2_eval/evaluate.py` | 55715 | Study 2 evaluation, integrity, recomputation, and post-hoc scripts |
| `scripts/study2_eval/independent_check.py` | 16358 | Study 2 evaluation, integrity, recomputation, and post-hoc scripts |
| `scripts/study2_eval/integrity.py` | 33856 | Study 2 evaluation, integrity, recomputation, and post-hoc scripts |
| `scripts/study2_feasibility.py` | 25586 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `scripts/study2_freeze_record.py` | 3231 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `scripts/study2_gpu_probe.py` | 2408 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `scripts/study2_guard_audit.py` | 4228 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `scripts/study2_launch_K.py` | 1727 | Project verification, reproduction, or Study 1/2 helper script |
| `scripts/study2_posthoc/robust_static.py` | 24789 | Study 2 evaluation, integrity, recomputation, and post-hoc scripts |
| `scripts/study2_posthoc/vol_managed.py` | 15489 | Study 2 evaluation, integrity, recomputation, and post-hoc scripts |
| `scripts/study2_reclassify.py` | 4425 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `scripts/study2_release_a1a.py` | 14388 | Project verification, reproduction, or Study 1/2 helper script |
| `scripts/study2_runtime.py` | 6414 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `scripts/study2_runtime_estimate.py` | 4647 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `scripts/study45_data/acquire_french_monthly.py` | 19483 | Study 4 / Study 5 data acquisition and verification scripts |
| `scripts/study45_data/acquire_macro.py` | 22692 | Study 4 / Study 5 data acquisition and verification scripts |
| `scripts/study45_data/estimate_sim_params.py` | 25568 | Study 4 / Study 5 data acquisition and verification scripts |
| `scripts/study45_data/verify_intl.py` | 17809 | Study 4 / Study 5 data acquisition and verification scripts |
| `scripts/study5_boundary_diagnosis.py` | 8391 | Study 5 lock, freeze, diagnostic, launcher, and post-hoc scripts |
| `scripts/study5_concentration_diagnosis.py` | 20793 | Study 5 lock, freeze, diagnostic, launcher, and post-hoc scripts |
| `scripts/study5_family_l_lock.py` | 8766 | Study 5 lock, freeze, diagnostic, launcher, and post-hoc scripts |
| `scripts/study5_freeze_b.py` | 2977 | Study 5 lock, freeze, diagnostic, launcher, and post-hoc scripts |
| `scripts/study5_freeze_l.py` | 5025 | Study 5 lock, freeze, diagnostic, launcher, and post-hoc scripts |
| `scripts/study5_lock.py` | 11628 | Study 5 lock, freeze, diagnostic, launcher, and post-hoc scripts |
| `scripts/study5_oracle_power.py` | 12598 | Study 5 lock, freeze, diagnostic, launcher, and post-hoc scripts |
| `scripts/study5_posthoc.py` | 3573 | Study 5 lock, freeze, diagnostic, launcher, and post-hoc scripts |
| `scripts/study5_rho_scale.py` | 4855 | Study 5 lock, freeze, diagnostic, launcher, and post-hoc scripts |
| `scripts/study5_rho_table.py` | 3822 | Study 5 lock, freeze, diagnostic, launcher, and post-hoc scripts |
| `scripts/study5_runtime.py` | 7483 | Study 5 lock, freeze, diagnostic, launcher, and post-hoc scripts |
| `scripts/sync_polish_docs.py` | 467 | Project verification, reproduction, or Study 1/2 helper script |
| `scripts/t10_runtime.py` | 14940 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `scripts/t10_status.ps1` | 1924 | Project verification, reproduction, or Study 1/2 helper script |
| `setup.ps1` | 3308 | Superseded Study 1 Windows bootstrapper (archived to docs/archive/study1-kit/setup.ps1) |
| `src/aatc/__init__.py` | 337 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `src/aatc/cli.py` | 5036 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `src/aatc/config.py` | 8444 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `src/aatc/data/__init__.py` | 47 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `src/aatc/data/calendar.py` | 2369 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `src/aatc/data/development.py` | 698 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `src/aatc/data/returns.py` | 2058 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `src/aatc/data/snapshot.py` | 5454 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `src/aatc/data/verify.py` | 5049 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `src/aatc/data/view.py` | 7633 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `src/aatc/evaluation/__init__.py` | 47 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `src/aatc/evaluation/calibration.py` | 9297 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `src/aatc/evaluation/development.py` | 6443 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `src/aatc/evaluation/inference.py` | 3913 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `src/aatc/evaluation/metrics.py` | 2721 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `src/aatc/evaluation/posthoc.py` | 4458 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `src/aatc/evaluation/primary.py` | 12825 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `src/aatc/evaluation/robustness.py` | 17797 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `src/aatc/execution.py` | 2467 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `src/aatc/features/__init__.py` | 77 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `src/aatc/features/daily.py` | 3587 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `src/aatc/features/normalizer.py` | 1408 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `src/aatc/features/sequences.py` | 1394 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `src/aatc/models/__init__.py` | 47 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `src/aatc/models/allocation.py` | 2048 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `src/aatc/models/eligibility.py` | 1537 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `src/aatc/models/residual.py` | 5693 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `src/aatc/models/static.py` | 3015 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `src/aatc/portfolio/__init__.py` | 74 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `src/aatc/portfolio/simulator.py` | 3087 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `src/aatc/schedule.py` | 1954 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `src/aatc/strategies/__init__.py` | 45 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `src/aatc/strategies/sleeves.py` | 4079 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `src/aatc/study2/__init__.py` | 73 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `src/aatc/study2/accounting.py` | 1637 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `src/aatc/study2/artifacts.py` | 2369 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `src/aatc/study2/authorization.py` | 966 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `src/aatc/study2/calibration.py` | 4412 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `src/aatc/study2/data.py` | 5523 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `src/aatc/study2/forecast_evaluation.py` | 8974 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `src/aatc/study2/forecast_guards.py` | 2242 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `src/aatc/study2/forecaster.py` | 7370 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `src/aatc/study2/french.py` | 7926 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `src/aatc/study2/inputs.py` | 9528 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `src/aatc/study2/policy.py` | 5041 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `src/aatc/study2/production.py` | 11775 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `src/aatc/study2/risk.py` | 5508 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `src/aatc/study2/risk_control.py` | 6469 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `src/aatc/study2/runner.py` | 14152 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `src/aatc/study2/seal.py` | 8263 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `src/aatc/study2/status.py` | 2723 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `src/aatc/study2/walk.py` | 7698 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `src/aatc/study2/workflow.py` | 23070 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `src/aatc/study5/__init__.py` | 47 | Study 5 core package (panel, folds, models, losses, trainer, runner, bundle, eval, post-hoc) |
| `src/aatc/study5/__main__.py` | 331 | Study 5 core package (panel, folds, models, losses, trainer, runner, bundle, eval, post-hoc) |
| `src/aatc/study5/bundle.py` | 36502 | Study 5 core package (panel, folds, models, losses, trainer, runner, bundle, eval, post-hoc) |
| `src/aatc/study5/cli.py` | 4550 | Study 5 core package (panel, folds, models, losses, trainer, runner, bundle, eval, post-hoc) |
| `src/aatc/study5/config.py` | 11282 | Study 5 core package (panel, folds, models, losses, trainer, runner, bundle, eval, post-hoc) |
| `src/aatc/study5/controls.py` | 16385 | Study 5 core package (panel, folds, models, losses, trainer, runner, bundle, eval, post-hoc) |
| `src/aatc/study5/evaluate.py` | 57586 | Study 5 core package (panel, folds, models, losses, trainer, runner, bundle, eval, post-hoc) |
| `src/aatc/study5/family_l.py` | 28301 | Study 5 core package (panel, folds, models, losses, trainer, runner, bundle, eval, post-hoc) |
| `src/aatc/study5/family_l_config.py` | 7740 | Study 5 core package (panel, folds, models, losses, trainer, runner, bundle, eval, post-hoc) |
| `src/aatc/study5/folds.py` | 6505 | Study 5 core package (panel, folds, models, losses, trainer, runner, bundle, eval, post-hoc) |
| `src/aatc/study5/har.py` | 5941 | Study 5 core package (panel, folds, models, losses, trainer, runner, bundle, eval, post-hoc) |
| `src/aatc/study5/inference.py` | 4841 | Study 5 core package (panel, folds, models, losses, trainer, runner, bundle, eval, post-hoc) |
| `src/aatc/study5/losses.py` | 2463 | Study 5 core package (panel, folds, models, losses, trainer, runner, bundle, eval, post-hoc) |
| `src/aatc/study5/models.py` | 4663 | Study 5 core package (panel, folds, models, losses, trainer, runner, bundle, eval, post-hoc) |
| `src/aatc/study5/panel.py` | 13013 | Study 5 core package (panel, folds, models, losses, trainer, runner, bundle, eval, post-hoc) |
| `src/aatc/study5/posthoc.py` | 56761 | Study 5 core package (panel, folds, models, losses, trainer, runner, bundle, eval, post-hoc) |
| `src/aatc/study5/provenance.py` | 4861 | Study 5 core package (panel, folds, models, losses, trainer, runner, bundle, eval, post-hoc) |
| `src/aatc/study5/runner.py` | 14672 | Study 5 core package (panel, folds, models, losses, trainer, runner, bundle, eval, post-hoc) |
| `src/aatc/study5/runs.py` | 29270 | Study 5 core package (panel, folds, models, losses, trainer, runner, bundle, eval, post-hoc) |
| `src/aatc/study5/simulator.py` | 579 | Study 5 core package (panel, folds, models, losses, trainer, runner, bundle, eval, post-hoc) |
| `src/aatc/study5/synthetic.py` | 7831 | Study 5 core package (panel, folds, models, losses, trainer, runner, bundle, eval, post-hoc) |
| `src/aatc/study5/tables.py` | 15332 | Study 5 core package (panel, folds, models, losses, trainer, runner, bundle, eval, post-hoc) |
| `src/aatc/study5/tasks.py` | 23409 | Study 5 core package (panel, folds, models, losses, trainer, runner, bundle, eval, post-hoc) |
| `src/aatc/study5/trainer.py` | 8333 | Study 5 core package (panel, folds, models, losses, trainer, runner, bundle, eval, post-hoc) |
| `src/aatc/study5/tuning.py` | 7658 | Study 5 core package (panel, folds, models, losses, trainer, runner, bundle, eval, post-hoc) |
| `src/aatc/study5/units.py` | 3348 | Study 5 core package (panel, folds, models, losses, trainer, runner, bundle, eval, post-hoc) |
| `src/aatc/training/__init__.py` | 70 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `src/aatc/training/loss.py` | 1155 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `src/aatc/training/trainer.py` | 5473 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `src/aatc/walkforward.py` | 50355 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
| `tests/conftest.py` | 4794 | Study 1 unit, property, leakage, reference, integration, golden, and slow tests |
| `tests/golden/mini_metrics.json` | 3587 | Study 1 unit, property, leakage, reference, integration, golden, and slow tests |
| `tests/integration/test_controls.py` | 7822 | Study 1 unit, property, leakage, reference, integration, golden, and slow tests |
| `tests/integration/test_evaluation.py` | 5098 | Study 1 unit, property, leakage, reference, integration, golden, and slow tests |
| `tests/integration/test_final_claims.py` | 7932 | Study 1 unit, property, leakage, reference, integration, golden, and slow tests |
| `tests/integration/test_polish_disclosure.py` | 865 | Study 1 unit, property, leakage, reference, integration, golden, and slow tests |
| `tests/integration/test_polish_reproduction.py` | 5829 | Study 1 unit, property, leakage, reference, integration, golden, and slow tests |
| `tests/integration/test_posthoc_artifacts.py` | 3470 | Study 1 unit, property, leakage, reference, integration, golden, and slow tests |
| `tests/integration/test_presentation.py` | 2213 | Study 1 unit, property, leakage, reference, integration, golden, and slow tests |
| `tests/integration/test_report.py` | 2721 | Study 1 unit, property, leakage, reference, integration, golden, and slow tests |
| `tests/integration/test_report_claims.py` | 3299 | Study 1 unit, property, leakage, reference, integration, golden, and slow tests |
| `tests/integration/test_robustness.py` | 2950 | Study 1 unit, property, leakage, reference, integration, golden, and slow tests |
| `tests/integration/test_t10_processes.py` | 6082 | Study 1 unit, property, leakage, reference, integration, golden, and slow tests |
| `tests/integration/test_t10_routing.py` | 1834 | Study 1 unit, property, leakage, reference, integration, golden, and slow tests |
| `tests/integration/test_t10_sessions.py` | 7473 | Study 1 unit, property, leakage, reference, integration, golden, and slow tests |
| `tests/integration/test_walkforward_mini.py` | 5473 | Study 1 unit, property, leakage, reference, integration, golden, and slow tests |
| `tests/leakage/test_cached_returns.py` | 1123 | Study 1 unit, property, leakage, reference, integration, golden, and slow tests |
| `tests/leakage/test_calibration_poisoning.py` | 2286 | Study 1 unit, property, leakage, reference, integration, golden, and slow tests |
| `tests/leakage/test_dataview_guard.py` | 3424 | Study 1 unit, property, leakage, reference, integration, golden, and slow tests |
| `tests/leakage/test_dev_guard.py` | 1222 | Study 1 unit, property, leakage, reference, integration, golden, and slow tests |
| `tests/leakage/test_feature_poisoning.py` | 2099 | Study 1 unit, property, leakage, reference, integration, golden, and slow tests |
| `tests/leakage/test_sleeve_poisoning.py` | 1212 | Study 1 unit, property, leakage, reference, integration, golden, and slow tests |
| `tests/leakage/test_training_poisoning.py` | 2340 | Study 1 unit, property, leakage, reference, integration, golden, and slow tests |
| `tests/leakage/test_walkforward_poisoning.py` | 1478 | Study 1 unit, property, leakage, reference, integration, golden, and slow tests |
| `tests/property/test_accounting.py` | 3272 | Study 1 unit, property, leakage, reference, integration, golden, and slow tests |
| `tests/property/test_strategy_props.py` | 958 | Study 1 unit, property, leakage, reference, integration, golden, and slow tests |
| `tests/reference/__init__.py` | 66 | Study 1 unit, property, leakage, reference, integration, golden, and slow tests |
| `tests/reference/loop_simulator.py` | 1066 | Study 1 unit, property, leakage, reference, integration, golden, and slow tests |
| `tests/reference/share_simulator.py` | 1398 | Study 1 unit, property, leakage, reference, integration, golden, and slow tests |
| `tests/slow/test_real_calendar.py` | 434 | Study 1 unit, property, leakage, reference, integration, golden, and slow tests |
| `tests/slow/test_real_schedule.py` | 918 | Study 1 unit, property, leakage, reference, integration, golden, and slow tests |
| `tests/slow/test_snapshot.py` | 1414 | Study 1 unit, property, leakage, reference, integration, golden, and slow tests |
| `tests/slow/test_spot_checks.py` | 2903 | Study 1 unit, property, leakage, reference, integration, golden, and slow tests |
| `tests/study2/test_K_eligibility_binding.py` | 9326 | Study 2 and repository preservation/guard tests |
| `tests/study2/test_a1a_block_diagnostics.py` | 6993 | Study 2 and repository preservation/guard tests |
| `tests/study2/test_a1a_human_release.py` | 10904 | Study 2 and repository preservation/guard tests |
| `tests/study2/test_acquisition.py` | 2207 | Study 2 and repository preservation/guard tests |
| `tests/study2/test_d066_authorization.py` | 921 | Study 2 and repository preservation/guard tests |
| `tests/study2/test_d066_barrier.py` | 2939 | Study 2 and repository preservation/guard tests |
| `tests/study2/test_d066_calibration.py` | 1061 | Study 2 and repository preservation/guard tests |
| `tests/study2/test_d066_completion.py` | 3839 | Study 2 and repository preservation/guard tests |
| `tests/study2/test_d066_confirmation_data.py` | 1504 | Study 2 and repository preservation/guard tests |
| `tests/study2/test_d066_controls.py` | 1843 | Study 2 and repository preservation/guard tests |
| `tests/study2/test_d066_forecasts.py` | 1594 | Study 2 and repository preservation/guard tests |
| `tests/study2/test_d066_status.py` | 1170 | Study 2 and repository preservation/guard tests |
| `tests/study2/test_d066_walk.py` | 5090 | Study 2 and repository preservation/guard tests |
| `tests/study2/test_feasibility_and_preservation.py` | 18486 | Study 2 and repository preservation/guard tests |
| `tests/study2/test_freeze_amendment_d100.py` | 1794 | Study 2 and repository preservation/guard tests |
| `tests/study2/test_revision_guards.py` | 5763 | Study 2 and repository preservation/guard tests |
| `tests/study2/test_risk_control_generator.py` | 2610 | Study 2 and repository preservation/guard tests |
| `tests/study2/test_risk_guards.py` | 4730 | Study 2 and repository preservation/guard tests |
| `tests/study2/test_runner_resume.py` | 3555 | Study 2 and repository preservation/guard tests |
| `tests/study2/test_s2eval_evaluate.py` | 3105 | Study 2 and repository preservation/guard tests |
| `tests/study2/test_s2eval_integrity.py` | 4164 | Study 2 and repository preservation/guard tests |
| `tests/study2/test_s2posthoc_robust_static.py` | 5351 | Study 2 and repository preservation/guard tests |
| `tests/study2/test_s2posthoc_vol_managed.py` | 3603 | Study 2 and repository preservation/guard tests |
| `tests/study2/test_s45_data_parsers.py` | 15219 | Study 2 and repository preservation/guard tests |
| `tests/study2/test_s45_estimation.py` | 8997 | Study 2 and repository preservation/guard tests |
| `tests/study2/test_s45_intl.py` | 9294 | Study 2 and repository preservation/guard tests |
| `tests/study2/test_seal.py` | 8360 | Study 2 and repository preservation/guard tests |
| `tests/study2/test_seal_fresh_clone.py` | 1895 | Study 2 and repository preservation/guard tests |
| `tests/study2/test_source_boundary.py` | 1580 | Study 2 and repository preservation/guard tests |
| `tests/study2/test_stage2_core.py` | 7475 | Study 2 and repository preservation/guard tests |
| `tests/study2/test_stage2_pipeline_poison.py` | 2434 | Study 2 and repository preservation/guard tests |
| `tests/study2/test_stop_evidence.py` | 1688 | Study 2 and repository preservation/guard tests |
| `tests/study5/conftest.py` | 603 | Study 5 unit, leakage, lock, provenance, bundle, and post-hoc tests |
| `tests/study5/test_s5_a1s.py` | 6539 | Study 5 unit, leakage, lock, provenance, bundle, and post-hoc tests |
| `tests/study5/test_s5_boundary_diagnosis.py` | 1521 | Study 5 unit, leakage, lock, provenance, bundle, and post-hoc tests |
| `tests/study5/test_s5_bundle.py` | 10802 | Study 5 unit, leakage, lock, provenance, bundle, and post-hoc tests |
| `tests/study5/test_s5_bundle_tracked.py` | 679 | Study 5 unit, leakage, lock, provenance, bundle, and post-hoc tests |
| `tests/study5/test_s5_concentration_diagnosis.py` | 1854 | Study 5 unit, leakage, lock, provenance, bundle, and post-hoc tests |
| `tests/study5/test_s5_config.py` | 2877 | Study 5 unit, leakage, lock, provenance, bundle, and post-hoc tests |
| `tests/study5/test_s5_controls.py` | 16598 | Study 5 unit, leakage, lock, provenance, bundle, and post-hoc tests |
| `tests/study5/test_s5_evaluate.py` | 37395 | Study 5 unit, leakage, lock, provenance, bundle, and post-hoc tests |
| `tests/study5/test_s5_evaluate_r2.py` | 5363 | Study 5 unit, leakage, lock, provenance, bundle, and post-hoc tests |
| `tests/study5/test_s5_evaluation_provenance.py` | 14085 | Study 5 unit, leakage, lock, provenance, bundle, and post-hoc tests |
| `tests/study5/test_s5_family_l.py` | 36815 | Study 5 unit, leakage, lock, provenance, bundle, and post-hoc tests |
| `tests/study5/test_s5_family_l_env.py` | 1261 | Study 5 unit, leakage, lock, provenance, bundle, and post-hoc tests |
| `tests/study5/test_s5_family_l_lock.py` | 7340 | Study 5 unit, leakage, lock, provenance, bundle, and post-hoc tests |
| `tests/study5/test_s5_final_fixes.py` | 7807 | Study 5 unit, leakage, lock, provenance, bundle, and post-hoc tests |
| `tests/study5/test_s5_folds.py` | 6939 | Study 5 unit, leakage, lock, provenance, bundle, and post-hoc tests |
| `tests/study5/test_s5_freeze_b.py` | 1912 | Study 5 unit, leakage, lock, provenance, bundle, and post-hoc tests |
| `tests/study5/test_s5_freeze_l_provenance.py` | 8657 | Study 5 unit, leakage, lock, provenance, bundle, and post-hoc tests |
| `tests/study5/test_s5_har.py` | 2323 | Study 5 unit, leakage, lock, provenance, bundle, and post-hoc tests |
| `tests/study5/test_s5_inference.py` | 3757 | Study 5 unit, leakage, lock, provenance, bundle, and post-hoc tests |
| `tests/study5/test_s5_lock.py` | 8635 | Study 5 unit, leakage, lock, provenance, bundle, and post-hoc tests |
| `tests/study5/test_s5_losses.py` | 2160 | Study 5 unit, leakage, lock, provenance, bundle, and post-hoc tests |
| `tests/study5/test_s5_memory_gate.py` | 642 | Study 5 unit, leakage, lock, provenance, bundle, and post-hoc tests |
| `tests/study5/test_s5_models.py` | 2388 | Study 5 unit, leakage, lock, provenance, bundle, and post-hoc tests |
| `tests/study5/test_s5_oracle_power.py` | 3115 | Study 5 unit, leakage, lock, provenance, bundle, and post-hoc tests |
| `tests/study5/test_s5_panel.py` | 6492 | Study 5 unit, leakage, lock, provenance, bundle, and post-hoc tests |
| `tests/study5/test_s5_panel_guards.py` | 4599 | Study 5 unit, leakage, lock, provenance, bundle, and post-hoc tests |
| `tests/study5/test_s5_panel_hash.py` | 3090 | Study 5 unit, leakage, lock, provenance, bundle, and post-hoc tests |
| `tests/study5/test_s5_panel_leakage.py` | 3122 | Study 5 unit, leakage, lock, provenance, bundle, and post-hoc tests |
| `tests/study5/test_s5_posthoc.py` | 17049 | Study 5 unit, leakage, lock, provenance, bundle, and post-hoc tests |
| `tests/study5/test_s5_provenance.py` | 2728 | Study 5 unit, leakage, lock, provenance, bundle, and post-hoc tests |
| `tests/study5/test_s5_reporting_review.py` | 3868 | Study 5 unit, leakage, lock, provenance, bundle, and post-hoc tests |
| `tests/study5/test_s5_review_documentation.py` | 958 | Study 5 unit, leakage, lock, provenance, bundle, and post-hoc tests |
| `tests/study5/test_s5_rho.py` | 3836 | Study 5 unit, leakage, lock, provenance, bundle, and post-hoc tests |
| `tests/study5/test_s5_runner.py` | 13910 | Study 5 unit, leakage, lock, provenance, bundle, and post-hoc tests |
| `tests/study5/test_s5_runs.py` | 26332 | Study 5 unit, leakage, lock, provenance, bundle, and post-hoc tests |
| `tests/study5/test_s5_runtime_scripts.py` | 4501 | Study 5 unit, leakage, lock, provenance, bundle, and post-hoc tests |
| `tests/study5/test_s5_simulator.py` | 2353 | Study 5 unit, leakage, lock, provenance, bundle, and post-hoc tests |
| `tests/study5/test_s5_synthetic.py` | 8509 | Study 5 unit, leakage, lock, provenance, bundle, and post-hoc tests |
| `tests/study5/test_s5_tasks.py` | 19011 | Study 5 unit, leakage, lock, provenance, bundle, and post-hoc tests |
| `tests/study5/test_s5_tasks_r2.py` | 4191 | Study 5 unit, leakage, lock, provenance, bundle, and post-hoc tests |
| `tests/study5/test_s5_trainer.py` | 4518 | Study 5 unit, leakage, lock, provenance, bundle, and post-hoc tests |
| `tests/study5/test_s5_tuning_ext.py` | 6910 | Study 5 unit, leakage, lock, provenance, bundle, and post-hoc tests |
| `tests/test_protocol_lock.py` | 2785 | Study 1 unit, property, leakage, reference, integration, golden, and slow tests |
| `tests/test_smoke.py` | 555 | Study 1 unit, property, leakage, reference, integration, golden, and slow tests |
| `tests/unit/test_allocation.py` | 4698 | Study 1 unit, property, leakage, reference, integration, golden, and slow tests |
| `tests/unit/test_calibration.py` | 6316 | Study 1 unit, property, leakage, reference, integration, golden, and slow tests |
| `tests/unit/test_config.py` | 2518 | Study 1 unit, property, leakage, reference, integration, golden, and slow tests |
| `tests/unit/test_data.py` | 9594 | Study 1 unit, property, leakage, reference, integration, golden, and slow tests |
| `tests/unit/test_eligibility.py` | 1621 | Study 1 unit, property, leakage, reference, integration, golden, and slow tests |
| `tests/unit/test_feature_validation.py` | 1428 | Study 1 unit, property, leakage, reference, integration, golden, and slow tests |
| `tests/unit/test_features.py` | 7133 | Study 1 unit, property, leakage, reference, integration, golden, and slow tests |
| `tests/unit/test_metrics.py` | 4240 | Study 1 unit, property, leakage, reference, integration, golden, and slow tests |
| `tests/unit/test_models.py` | 4485 | Study 1 unit, property, leakage, reference, integration, golden, and slow tests |
| `tests/unit/test_posthoc.py` | 3185 | Study 1 unit, property, leakage, reference, integration, golden, and slow tests |
| `tests/unit/test_returns.py` | 2646 | Study 1 unit, property, leakage, reference, integration, golden, and slow tests |
| `tests/unit/test_schedule.py` | 2834 | Study 1 unit, property, leakage, reference, integration, golden, and slow tests |
| `tests/unit/test_simulator.py` | 4910 | Study 1 unit, property, leakage, reference, integration, golden, and slow tests |
| `tests/unit/test_simulator_validation.py` | 1628 | Study 1 unit, property, leakage, reference, integration, golden, and slow tests |
| `tests/unit/test_static_loss.py` | 2721 | Study 1 unit, property, leakage, reference, integration, golden, and slow tests |
| `tests/unit/test_strategies.py` | 3108 | Study 1 unit, property, leakage, reference, integration, golden, and slow tests |
| `tests/unit/test_t10_execution.py` | 17177 | Study 1 unit, property, leakage, reference, integration, golden, and slow tests |
| `tests/unit/test_tmp_path_names.py` | 714 | Study 1 unit, property, leakage, reference, integration, golden, and slow tests |
| `tests/unit/test_training_settings.py` | 1127 | Study 1 unit, property, leakage, reference, integration, golden, and slow tests |
| `tests/unit/test_walkforward_guards.py` | 5226 | Study 1 unit, property, leakage, reference, integration, golden, and slow tests |
| `tests/unit/test_workers.py` | 2403 | Study 1 unit, property, leakage, reference, integration, golden, and slow tests |
| `uv.lock` | 240976 | Study 2 frozen source/config (hash-locked in docs/study2/freeze.json) |
