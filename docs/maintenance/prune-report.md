# Prune report (branch `egor/continue`, 2026-11-27)

Measured on commit `e15c743` plus the uncommitted phase-B guard changes. Method: `git ls-files`, file
sizes on disk, `git rev-list --objects --all | git cat-file --batch-check`, and `git grep -F` for each
path and file name in `tests`, `src`, `scripts`, the claim and lock files, notebooks, course code and docs.
"References" counts files that mention the path or its file name, so it can over-count; it never
under-counts a literal mention. A file generated under a computed name (a loop writing
`{variant}_{seed}.json`) shows as unreferenced.

## 1. Result in five lines

- The repository is small: `.git` is 31 MB (27 MB pack), 732 tracked files total 47.51 MB,
  history holds 1118 blobs of 73.38 MB uncompressed (29.42 MB packed).
- History does not dominate the size, so no history rewrite and no slim submission repository is needed.
- Of the 90 files of 100 KB or more, 74 are hash-locked (manifests, `freeze.json`,
  `release_v1_1.json`, `hashes.json`), read by a test or script, or cited by a document. The other 16
  (the 15 curve files and one post-hoc CSV, section 5) have no literal reference in the repository.
- Junk tracked by git: one file, `results/study2/releases/A1a-D067/archive/raw-metadata/progress.log`,
  inside the hash-locked A1a release archive. Kept.
- Nothing was deleted in phase B. Three items are listed for your decision (section 5); all three are proposed as "keep".

## 2. Directory totals (tracked bytes)

| Directory | Tracked size |
|---|---:|
| `data/study2` | 10.49 MB |
| `results/final` | 9.99 MB |
| `results/study2` | 5.44 MB |
| `notebooks` | 4.88 MB |
| `course/regularisation` | 4.72 MB |
| `docs/presentation` | 3.77 MB |
| `data/study4` | 1.81 MB |
| `docs/study2` | 1.36 MB |
| `data/snapshot` | 0.98 MB |
| `.` | 0.44 MB |
| `results/dev` | 0.34 MB |
| `course/presentation_export` | 0.34 MB |
| `src/aatc` | 0.32 MB |
| `docs/study4` | 0.29 MB |

## 3. Files of 100 KB or more (90 files)

| Path | Size | Purpose | Referenced by (file count) | Proposal |
|---|---:|---|---|---|
| `data/study2/french/49_Industry_Portfolios_Daily_CSV.zip` | 4177 KB | Study 2 acquired market data (hash-locked in per-folder manifests and freeze.json) | src:1 | keep |
| `results/study2/releases/A1a-D067/stitched.npz` | 3057 KB | Study 2 released A1a archive (hash-locked) | tests:2, src:1, scripts:6, docs:4 | keep |
| `notebooks/report.ipynb` | 2667 KB | Study 1 report; hash-locked in docs/release_v1_1.json, read by tests | tests:3, scripts:5, claims/locks:1, docs:5 | keep |
| `results/final/exposures.csv` | 2613 KB | Study 1 final tables and figures; read by tests, report and course scripts | src:1, scripts:2, notebooks:1, course:1 | keep |
| `notebooks/report.html` | 2208 KB | Study 1 report; hash-locked in docs/release_v1_1.json, read by tests | tests:1, scripts:2, claims/locks:1, course:2, docs:6 | keep |
| `data/study2/french/industry49.parquet` | 2205 KB | Study 2 acquired market data (hash-locked in per-folder manifests and freeze.json) | scripts:1, docs:3 | keep |
| `results/final/allocations.csv` | 1924 KB | Study 1 final tables and figures; read by tests, report and course scripts | tests:2, src:1, scripts:6, notebooks:1, course:3, docs:3 | keep |
| `course/regularisation/results/epoch_losses.csv` | 938 KB | Teammate: course experiment outputs (cited by docs/COURSE_*.md) | scripts:1, course:2, docs:2 | keep |
| `data/study2/french10/10_Industry_Portfolios_Daily_CSV.zip` | 935 KB | Study 2 acquired market data (hash-locked in per-folder manifests and freeze.json) | src:1 | keep |
| `results/final/weekly_returns.csv` | 844 KB | Study 1 final tables and figures; read by tests, report and course scripts | tests:2, src:1, scripts:6, notebooks:3, course:1, docs:2 | keep |
| `docs/presentation/wealth.png` | 769 KB | Slide images and sources listed in artifacts.json / slides_outline.md | src:2, scripts:3, notebooks:1, docs:2 | keep |
| `results/final/wealth.csv` | 709 KB | Study 1 final tables and figures; read by tests, report and course scripts | src:1, scripts:2, notebooks:1 | keep |
| `docs/presentation/case2022.png` | 703 KB | Slide images and sources listed in artifacts.json / slides_outline.md | docs:2 | keep |
| `results/study2/evaluation/integrity.json` | 698 KB | Study 2 registered evaluation outputs (cited by final_claims) | scripts:1, claims/locks:1, docs:4 | keep |
| `course/regularisation/results/test_allocations.csv` | 676 KB | Teammate: course experiment outputs (cited by docs/COURSE_*.md) | scripts:1, course:1 | keep |
| `data/study2/french10/industry10.parquet` | 633 KB | Study 2 acquired market data (hash-locked in per-folder manifests and freeze.json) | src:2 | keep |
| `docs/study2/feasibility.json` | 550 KB | Study 2 evidence and feasibility records (hash-locked / test inputs) | tests:1, scripts:1, claims/locks:1, docs:3 | keep |
| `data/study4/french49m/49_Industry_Portfolios_CSV.zip` | 490 KB | Study 4 stage-1 data (French monthly, Welch & Goyal (2008)); read by tests and the Study 5 plan | tests:2, scripts:2, docs:3 | keep |
| `data/study4/macro/PredictorData2025.xlsx` | 485 KB | Study 4 stage-1 data (French monthly, Welch & Goyal (2008)); read by tests and the Study 5 plan | tests:1, docs:2 | keep |
| `course/regularisation/results/epoch_losses.png` | 480 KB | Teammate: course experiment outputs (cited by docs/COURSE_*.md) | course:2, docs:1 | keep |
| `data/study4/french49m/industry49m.parquet` | 375 KB | Study 4 stage-1 data (French monthly, Welch & Goyal (2008)); read by tests and the Study 5 plan | tests:1, scripts:2, claims/locks:1, docs:2 | keep |
| `docs/presentation/design.png` | 369 KB | Slide images and sources listed in artifacts.json / slides_outline.md | scripts:2, notebooks:1, docs:2 | keep |
| `results/final/posthoc/wealth.png` | 355 KB | Study 1 final tables and figures; read by tests, report and course scripts | src:2, scripts:3, notebooks:1, docs:2 | keep |
| `docs/presentation/static_anchor.png` | 352 KB | Slide images and sources listed in artifacts.json / slides_outline.md | docs:2 | keep |
| `data/study2/french/market.parquet` | 349 KB | Study 2 acquired market data (hash-locked in per-folder manifests and freeze.json) | src:1, scripts:1, docs:3 | keep |
| `course/presentation_export/02_allocation_project.ipynb` | 320 KB | Teammate: earlier presentation notebook (kept with caveat) | docs:1 | keep |
| `docs/presentation/placebo.png` | 316 KB | Slide images and sources listed in artifacts.json / slides_outline.md | src:1, scripts:2, notebooks:1, docs:2 | keep |
| `course/regularisation/economic_results/weekly_allocations.csv` | 284 KB | Teammate: course experiment outputs (cited by docs/COURSE_*.md) | scripts:1, course:1, docs:1 | keep |
| `results/study2/posthoc/vol_managed_tables/weekly.csv` | 282 KB | Study 2 post-hoc tables (labelled exploratory) | none found | keep (no references; cheap) |
| `data/snapshot/SPY.parquet` | 281 KB | Study 1 frozen ETF snapshot (hash-locked, sha256 in manifest.json) | tests:2, scripts:1, notebooks:1, docs:3 | keep |
| `data/snapshot/GLD.parquet` | 261 KB | Study 1 frozen ETF snapshot (hash-locked, sha256 in manifest.json) | notebooks:1, docs:1 | keep |
| `data/study2/breadth/TLT.parquet` | 242 KB | Study 2 acquired market data (hash-locked in per-folder manifests and freeze.json) | docs:1 | keep |
| `uv.lock` | 241 KB | Dependency lock (frozen source in freeze.json) | scripts:2, claims/locks:1, docs:8 | keep |
| `data/study2/breadth/VNQ.parquet` | 239 KB | Study 2 acquired market data (hash-locked in per-folder manifests and freeze.json) | docs:1 | keep |
| `docs/presentation/weekday_static.png` | 234 KB | Slide images and sources listed in artifacts.json / slides_outline.md | scripts:1, docs:2 | keep |
| `data/study2/primary_global/EFA.parquet` | 232 KB | Study 2 acquired market data (hash-locked in per-folder manifests and freeze.json) | docs:2 | keep |
| `results/study2/releases/A1a-D067/archive/D067-diagnostics.json` | 226 KB | Study 2 released A1a archive (hash-locked) | scripts:2, claims/locks:1, docs:4 | keep |
| `docs/study2/evidence/a1a-D067-diagnostics.json` | 226 KB | Study 2 evidence and feasibility records (hash-locked / test inputs) | scripts:2, docs:3 | keep |
| `course/regularisation/results/test_weekly_returns.csv` | 226 KB | Teammate: course experiment outputs (cited by docs/COURSE_*.md) | scripts:1, course:1 | keep |
| `docs/presentation/transformer_heatmap.png` | 226 KB | Slide images and sources listed in artifacts.json / slides_outline.md | docs:2 | keep |
| `data/study2/primary_global/EEM.parquet` | 225 KB | Study 2 acquired market data (hash-locked in per-folder manifests and freeze.json) | docs:2 | keep |
| `data/snapshot/IEF.parquet` | 220 KB | Study 1 frozen ETF snapshot (hash-locked, sha256 in manifest.json) | notebooks:1, docs:1 | keep |
| `data/study2/breadth/LQD.parquet` | 217 KB | Study 2 acquired market data (hash-locked in per-folder manifests and freeze.json) | docs:1 | keep |
| `results/final/case2022_wealth.png` | 214 KB | Study 1 final tables and figures; read by tests, report and course scripts | src:1, scripts:2, notebooks:1 | keep |
| `docs/presentation/ladder.png` | 213 KB | Slide images and sources listed in artifacts.json / slides_outline.md | docs:2 | keep |
| `data/study2/sealed_k/EWC.parquet` | 207 KB | Study 2 acquired market data (hash-locked in per-folder manifests and freeze.json) | tests:2, scripts:1, docs:2 | keep |
| `data/study2/sealed_k/EWJ.parquet` | 204 KB | Study 2 acquired market data (hash-locked in per-folder manifests and freeze.json) | tests:2, docs:2 | keep |
| `results/final/allocations_mlp_ensemble.png` | 199 KB | Study 1 final tables and figures; read by tests, report and course scripts | notebooks:1 | keep |
| `docs/presentation/primary.png` | 195 KB | Slide images and sources listed in artifacts.json / slides_outline.md | docs:2 | keep |
| `data/study2/sealed_k/EWU.parquet` | 193 KB | Study 2 acquired market data (hash-locked in per-folder manifests and freeze.json) | tests:1, scripts:1, docs:2 | keep |
| `results/final/allocations_linear_flat_ensemble.png` | 187 KB | Study 1 final tables and figures; read by tests, report and course scripts | notebooks:1 | keep |
| `results/final/allocations_transformer_ensemble.png` | 186 KB | Study 1 final tables and figures; read by tests, report and course scripts | notebooks:1 | keep |
| `data/study2/breadth/DBC.parquet` | 180 KB | Study 2 acquired market data (hash-locked in per-folder manifests and freeze.json) | docs:1 | keep |
| `data/study2/french/F-F_Research_Data_Factors_daily_CSV.zip` | 178 KB | Study 2 acquired market data (hash-locked in per-folder manifests and freeze.json) | src:1 | keep |
| `results/final/allocations_linear_ensemble.png` | 177 KB | Study 1 final tables and figures; read by tests, report and course scripts | notebooks:1 | keep |
| `data/study4/macro/goyal_monthly.parquet` | 175 KB | Study 4 stage-1 data (French monthly, Welch & Goyal (2008)); read by tests and the Study 5 plan | tests:1, scripts:1, docs:1 | keep |
| `docs/presentation/wealth.svg` | 173 KB | Slide images and sources listed in artifacts.json / slides_outline.md | docs:1 | keep |
| `results/final/wealth.png` | 168 KB | Study 1 final tables and figures; read by tests, report and course scripts | src:2, scripts:3, notebooks:1, docs:2 | keep |
| `results/final/posthoc/wealth.csv` | 160 KB | Study 1 final tables and figures; read by tests, report and course scripts | src:1, scripts:2, notebooks:1 | keep |
| `data/snapshot/SHY.parquet` | 157 KB | Study 1 frozen ETF snapshot (hash-locked, sha256 in manifest.json) | notebooks:1, docs:1 | keep |
| `docs/study4/data-audit-intl-listing.json` | 152 KB | Other tracked file | scripts:1, docs:1 | keep |
| `results/dev/sleeve_weights.png` | 149 KB | Other tracked file | src:1 | keep |
| `results/final/weekday_2_returns.csv` | 148 KB | Study 1 final tables and figures; read by tests, report and course scripts | notebooks:1 | keep |
| `results/final/weekday_3_returns.csv` | 148 KB | Study 1 final tables and figures; read by tests, report and course scripts | notebooks:1 | keep |
| `results/final/weekday_1_returns.csv` | 148 KB | Study 1 final tables and figures; read by tests, report and course scripts | notebooks:1 | keep |
| `results/final/weekday_4_returns.csv` | 148 KB | Study 1 final tables and figures; read by tests, report and course scripts | notebooks:1 | keep |
| `results/final/posthoc/design.png` | 146 KB | Study 1 final tables and figures; read by tests, report and course scripts | scripts:2, notebooks:1, docs:2 | keep |
| `results/final/fold_metrics.csv` | 143 KB | Study 1 final tables and figures; read by tests, report and course scripts | src:1, scripts:4, notebooks:1, course:1, docs:1 | keep |
| `results/final/weekday_0_returns.csv` | 134 KB | Study 1 final tables and figures; read by tests, report and course scripts | notebooks:1 | keep |
| `environments/study2-forecaster/uv.lock` | 129 KB | Dependency lock (frozen source in freeze.json) | scripts:2, claims/locks:1, docs:8 | keep |
| `HANDOVER.md` | 127 KB | Other tracked file | scripts:2, notebooks:1, course:1, docs:16 | keep |
| `docs/study2/evidence/A1a-calibration.json` | 127 KB | Study 2 evidence and feasibility records (hash-locked / test inputs) | scripts:1, docs:3 | keep |
| `results/study2/eligibility/D072/launch-plan.json` | 123 KB | Other tracked file | scripts:1, docs:2 | keep |
| `course/regularisation/results/curves/smaller_no_decay_0.json` | 119 KB | Teammate: per-epoch curves of experiment A (15 files; aggregated in epoch_losses.csv) | none found | keep; ask |
| `course/regularisation/results/curves/lstm_0.json` | 119 KB | Teammate: per-epoch curves of experiment A (15 files; aggregated in epoch_losses.csv) | none found | keep; ask |
| `course/regularisation/results/curves/smaller_no_dropout_0.json` | 119 KB | Teammate: per-epoch curves of experiment A (15 files; aggregated in epoch_losses.csv) | none found | keep; ask |
| `course/regularisation/results/curves/lstm_2.json` | 119 KB | Teammate: per-epoch curves of experiment A (15 files; aggregated in epoch_losses.csv) | none found | keep; ask |
| `course/regularisation/results/curves/smaller_0.json` | 118 KB | Teammate: per-epoch curves of experiment A (15 files; aggregated in epoch_losses.csv) | none found | keep; ask |
| `course/regularisation/results/curves/original_1.json` | 118 KB | Teammate: per-epoch curves of experiment A (15 files; aggregated in epoch_losses.csv) | none found | keep; ask |
| `course/regularisation/results/curves/lstm_1.json` | 118 KB | Teammate: per-epoch curves of experiment A (15 files; aggregated in epoch_losses.csv) | none found | keep; ask |
| `results/final/study_context.json` | 118 KB | Study 1 final tables and figures; read by tests, report and course scripts | tests:1, scripts:4, claims/locks:1, notebooks:1, docs:3 | keep |
| `course/regularisation/results/curves/smaller_no_dropout_1.json` | 118 KB | Teammate: per-epoch curves of experiment A (15 files; aggregated in epoch_losses.csv) | none found | keep; ask |
| `course/regularisation/results/curves/original_2.json` | 118 KB | Teammate: per-epoch curves of experiment A (15 files; aggregated in epoch_losses.csv) | none found | keep; ask |
| `course/regularisation/results/curves/smaller_no_decay_1.json` | 118 KB | Teammate: per-epoch curves of experiment A (15 files; aggregated in epoch_losses.csv) | none found | keep; ask |
| `course/regularisation/results/curves/smaller_1.json` | 118 KB | Teammate: per-epoch curves of experiment A (15 files; aggregated in epoch_losses.csv) | none found | keep; ask |
| `course/regularisation/results/curves/original_0.json` | 118 KB | Teammate: per-epoch curves of experiment A (15 files; aggregated in epoch_losses.csv) | none found | keep; ask |
| `course/regularisation/results/curves/smaller_no_dropout_2.json` | 118 KB | Teammate: per-epoch curves of experiment A (15 files; aggregated in epoch_losses.csv) | none found | keep; ask |
| `course/regularisation/results/curves/smaller_no_decay_2.json` | 118 KB | Teammate: per-epoch curves of experiment A (15 files; aggregated in epoch_losses.csv) | none found | keep; ask |
| `course/regularisation/results/curves/smaller_2.json` | 118 KB | Teammate: per-epoch curves of experiment A (15 files; aggregated in epoch_losses.csv) | none found | keep; ask |
| `scripts/diagnostics/t06_attention.png` | 111 KB | Other tracked file | scripts:1, docs:2 | keep |

Proposal key: **keep** = referenced, hash-locked or cited; **keep; ask** = no code reads it, so it is
the only kind of file that could go (asked in section 5). "Move to a GitHub Release asset with sha256"
was considered for the four files above 2 MB (French 49 zip, `stitched.npz`, `report.ipynb`,
`exposures.csv`) and rejected: each is referenced by a lock or a test, so a fresh clone would fail
without it, and together they are about 12 MB of a 47 MB tree.

## 4. Largest blobs in history (top 20)

| Size | On disk (packed) | Path at that blob |
|---:|---:|---|
| 4.18 MB | 4.18 MB | `data/study2/french/49_Industry_Portfolios_Daily_CSV.zip` |
| 3.06 MB | 1.60 MB | `results/study2/releases/A1a-D067/stitched.npz` |
| 2.67 MB | 1.38 MB | `notebooks/report.ipynb` |
| 2.67 MB | 0.00 MB | `notebooks/report.ipynb` |
| 2.67 MB | 0.00 MB | `notebooks/report.ipynb` |
| 2.67 MB | 0.00 MB | `notebooks/report.ipynb` |
| 2.61 MB | 0.77 MB | `results/final/exposures.csv` |
| 2.21 MB | 1.33 MB | `notebooks/report.html` |
| 2.21 MB | 0.00 MB | `notebooks/report.html` |
| 2.21 MB | 0.00 MB | `notebooks/report.html` |
| 2.21 MB | 2.05 MB | `data/study2/french/industry49.parquet` |
| 2.20 MB | 0.00 MB | `notebooks/report.html` |
| 2.20 MB | 1.50 MB | `notebooks/report.ipynb` |
| 1.92 MB | 0.47 MB | `results/final/allocations.csv` |
| 0.94 MB | 0.30 MB | `course/regularisation/results/epoch_losses.csv` |
| 0.93 MB | 0.93 MB | `data/study2/french10/10_Industry_Portfolios_Daily_CSV.zip` |
| 0.84 MB | 0.15 MB | `results/final/weekly_returns.csv` |
| 0.77 MB | 0.71 MB | `docs/presentation/wealth.png` |
| 0.71 MB | 0.21 MB | `results/final/wealth.csv` |
| 0.70 MB | 0.64 MB | `docs/presentation/case2022.png` |

The same file appears several times when it changed (for example `notebooks/report.ipynb`); git
stores most revisions as small deltas, which is why the packed size is far below the sum.

## 5. Needs your decision

1. **Teammate's 15 curve files** `course/regularisation/results/curves/*.json` (1.7 MB, about 118 KB
   each). No code reads them by name; they are the raw per-epoch data behind `epoch_losses.csv`
   (938 KB) and the overfitting plots. Proposal: keep (they back the claims in
   `WHAT_MATTHIEU_DID.md` section 5; removal saves 1.7 MB of 47 MB).
2. **`results/study2/posthoc/vol_managed_tables/weekly.csv`** (282 KB, labelled post-hoc, no
   reference). Proposal: keep; it is the table behind the post-hoc volatility-managed result.
3. **`progress.log`** in the released A1a archive: part of a hash-locked archive. Proposal: keep.

## 6. Ignored files on this disk (not in the repository)

`.coverage`, `.hypothesis/`, `.mypy_cache/`, `.pytest_tmp/`, `.ruff_cache/`, `.uv-cache/`, `.venv/`,
`environments/study2-forecaster/.venv/`, `results/cache/`, `results/runs/` (about 9.8 MB, immutable
by rule R8), `results/study2/runs/`, and several `__pycache__/` folders. They are already ignored by
`.gitignore`, are not pushed and do not appear in a clone. Not deleted: they regenerate, and
`results/runs` must never be touched.

## 7. Constraints found that affect later phases

- `docs/study2/freeze.json` lists 72 frozen execution sources, among them `pyproject.toml`,
  `src/aatc/study2/seal.py`, `src/aatc/cli.py` and `src/aatc/__init__.py`. Editing any of them makes the
  Study 2 freeze proof fail, so Study 5 code must live in new modules and the course tests cannot be
  added to `testpaths` in `pyproject.toml` (run `uv run pytest course/regularisation` separately).
- A fresh clone fails four seal tests because of a line-ending hash in `freeze.json` (D-099, open).
