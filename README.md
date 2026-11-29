# AI in Finance — Does Deep Learning Improve Weekly Portfolio Allocation & Volatility Forecasting?

**HSG Course Project ("AI in Finance", Prof. Lukas Gonon)** · **Status:** Release candidate (`v3.0`, branch `egor/audit-fixes`, all registered studies complete) · **License:** All rights reserved — course project.

**Team:** Egor Levashenko (GitHub `EgoLev`, project lead) and Matthieu Alfter — see [Team](#team).

---

## Research Question & Headline Answer

**Question:** Can neural portfolio allocators and volatility forecasters improve out-of-sample, net-of-cost performance over simple diversified benchmarks (`1/N`, static mixes, `HAR-RV`) and classical ML (`Ridge`, `HistGradientBoosting`, `Random Forest`) in noisy, non-stationary weekly equity panels — and does scaling from 4 ETFs (2005–2026 history, 2013–2026 test) to 49 industries (1926–2025 history, 2000–2025 test) overcome data scarcity?

**Headline answer:** **No robust net-of-cost allocation gain was demonstrated across Studies 1, 2, or 5 (`0/17` confirmatory Study 5 hypotheses rejected after Holm adjustment).**
- **Study 5 (French 49 industries, `2000–2025`, `1,356` weeks, `κ = 5 bp`, `λ = 0.5` / `γ = 1`):**
  - **Primary H1 (`A1` MLP vs `B0` `1/N`, CEQ):** `+2.60 pp` (`+0.0260` decimal, 95% CI `-5.57` to `+11.03 pp`, `p = 0.2669`, `p_Holm = 0.8008`, not rejected; `ΔSharpe = -0.017`). Estimates are wide (`MDE = 12.54 pp` at first Holm step), so this is not an equivalence proof.
  - **Primary H2 (`F1` HAR-residual MLP vs `HAR`, weekly QLIKE):** `HAR 0.42894 vs F1 0.42892, HAR − F1 = +0.000024` (HAC SE `0.00346`, `p = 0.4972`, `p_Holm = 0.8008`, not rejected). Estimated detection threshold (`MDE = 0.01028`, ~`2.4%` of HAR loss; conditional local-normal diagnostic). Descriptive `R²_OOS(log variance) = +0.0580` compares against Duan-smeared `HAR` and flips to `-0.1489` against unsmeared OLS `HAR`.
  - **Primary H3 (Allocator learning-curve slope):** `-0.00309` per training-history doubling (`p = 0.3629`, `p_Holm = 0.8008`, not rejected).
  - **Secondary families (`S`, `M`, `L`):** `0/2` Family S (`A1-S` vs `1/N` `+3.41 pp`, `p_Holm = 0.1608`), `0/6` Family M, `0/6` Family L (`L1` Ridge `+1.01 pp`, `L2` HGBR `+0.30 pp`, `L3` RF `+0.93 pp`, all `p_Holm >= 0.8122`; `A1` vs `L1`–`L3` all `p_Holm = 1.0`).
  - **Post-hoc economics (`results/study5/posthoc/`):** `A1`'s point CEQ edge is accompanied by extreme concentration (`67.9%` mean max single-industry weight, `33.1%` vol, `1.471/wk` turnover) under `γ = 1`: volatility-scaled `1/N` (`12.95%`) matches `A1` (`12.38%`), unlevered `1/N` and `L1` rank above `A1` at `γ = 3` (`5.91%` / `6.96%` vs `1.41%`) and `γ = 5` (`2.04%` / `3.13%` vs `-9.55%`), and `5 bp` costs consume `59.3%` of `A1`'s gross edge (`A1 < 1/N` at `10 bp`).
  - **Provenance disclosure (D-118 / D-120):** Before opening `1990–2025`, 7 of 8 allocators failed initial `IC = 0.05` synthetic controls; `D-118` raised `planted_ic` to `0.10` and switched to frozen recipes, and `D-120` retracted the initial `exact_ceq_simplex` power-bound justification (`docs/study5/D-118-correction.md`). All `A1`-dependent confirmatory tests rely on that amended control.
- **Studies 1 & 2 (`2013–2026` ETFs) and Matthieu's course work:** Neither residual ETF controllers (Study 1 `v1.0`/`v1.1`), `1/N`-anchored controllers / sealed Canada confirmation `K = EWC` / daily LSTM forecaster (Study 2 `v2.0`), nor buffered-split course experiments (`course/foundation`) demonstrated a robust net-of-cost gain over simple benchmarks. Study 2’s registered forecast tests favour LSTM over HAR on log-variance MSE for SPY and GLD, while favouring HAR on QLIKE.

**Main report:** [`02_final_report.html`](02_final_report.html) (rendered) / [`02_final_report.ipynb`](02_final_report.ipynb) (executed notebook, offline, about 15 s). **Start reading:** [`docs/FINAL.md`](docs/FINAL.md) · [`docs/study5/RESULTS.md`](docs/study5/RESULTS.md) · [`docs/ITERATION.md`](docs/ITERATION.md) · [`docs/study5/POSTHOC.md`](docs/study5/POSTHOC.md) · [`docs/INDEX.md`](docs/INDEX.md) · [`START_HERE.md`](START_HERE.md)

---

## Repository Map

Study 1 is the v1/v2 baseline; Study 2 extends it. Studies 3 and 4 are unexecuted
designs, as is the older deep-hedging Study 5 design. The current Study 5 is the
French-industry study. `01_foundation.ipynb` is Matthieu Alfter's teaching and
foundation notebook. The main report entry point is `02_final_report.ipynb` with its rendered copy `02_final_report.html`: it follows the six-step course recipe with the figures computed from committed files only (no retraining, no network).

| Study | Code | Configs | Docs | Results |
|---|---|---|---|---|
| 1 | [`src/aatc/`](src/aatc/__init__.py) | [`configs/protocol.yaml`](configs/protocol.yaml) | [`docs/PROTOCOL.md`](docs/PROTOCOL.md), [`notebooks/report.html`](notebooks/report.html), [`docs/FINAL_v2.0.md`](docs/FINAL_v2.0.md) | [`results/final/`](results/final/artifacts.json) |
| 2 | [`src/aatc/study2/`](src/aatc/study2/) | [`configs/study2/`](configs/study2/) | [`docs/study2/`](docs/study2/) | [`results/study2/`](results/study2/evaluation/integrity.json) |
| 3–4 | Design only | None | [`Study 3`](docs/archive/study3/PROTOCOL.md), [`Study 4`](docs/archive/study4/PROTOCOL.md) | Not executed |
| 5 (deep hedging) | Design only | None | [`archived design`](docs/archive/study5-deep-hedging/PROTOCOL.md) | [`development estimates`](results/study5/estimation.json) |
| 5 (French industries) | [`src/aatc/study5/`](src/aatc/study5/) | [`configs/study5.yaml`](configs/study5.yaml) | [`docs/study5/`](docs/study5/RESULTS.md) | [`results/study5/`](results/study5/README.md) |

| Path | Role |
|---|---|
| [`docs/FINAL.md`](docs/FINAL.md), [`docs/ITERATION.md`](docs/ITERATION.md) | Current all-study executive summary and pre-test vs post-hoc iteration chronology |
| [`docs/study5/RESULTS.md`](docs/study5/RESULTS.md), [`POSTHOC.md`](docs/study5/POSTHOC.md), [`STATUS.md`](docs/study5/STATUS.md) | Official Study 5 confirmatory/descriptive report, post-hoc diagnostics, and freeze-snapshot notes |
| [`docs/INDEX.md`](docs/INDEX.md), [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), [`CHANGELOG.md`](CHANGELOG.md) | Complete documentation map, code/data architecture, and `v1.0`–`v3.0` release history |
| [`docs/LLM_USE_PROJECT.md`](docs/LLM_USE_PROJECT.md) | **Project-wide AI/LLM-use disclosure** (tools/models across all phases, team and human-verification statement) |
| [`docs/course/DECISIONS.md`](docs/course/DECISIONS.md), [`WHAT_MATTHIEU_DID.md`](docs/course/WHAT_MATTHIEU_DID.md) | Study 5 / branch decision log (`D-096`–`D-130`) and audit of Matthieu's `course/foundation` work |
| [`configs/`](configs/study5.yaml) | Frozen protocols & SHA-256 locks: Study 1 (`protocol.*`), Study 2 (`study2/`), Study 5 (`study5*.yaml`, `study5*.lock`) |
| [`src/aatc/`](src/aatc/__init__.py) | Core package (`study5/`, frozen `study2/`, and Study 1 modules) |
| [`environments/study5-family-l/`](environments/study5-family-l/pyproject.toml) | Pinned Python `3.12.14` environment for Study 5 + Family L (exact shared-package parity with root `uv.lock`) |
| [`results/study5/final/`](results/study5/final/tables_manifest.json), [`final_pretest/`](results/study5/final_pretest/tables_manifest.json), [`posthoc/`](results/study5/posthoc/README.md) | Committed Study 5 test (22 files), pre-test (18 files), and post-hoc exploratory tables |
| [`results/study5/bundle/`](results/study5/bundle/README.md) | Hashed 18.4 MB evaluation bundle for clean-clone byte-exact re-evaluation without training |
| [`data/`](data/snapshot/manifest.json) | Committed verified snapshots (`snapshot/`, `study2/`, `study4/`) with SHA-256 manifests |
| [`02_final_report.html`](02_final_report.html), [`02_final_report.ipynb`](02_final_report.ipynb) | **Main report**: six-step course recipe, 13 figures computed from committed files, offline; tested by `tests/integration/test_final_report_notebook.py` |
| [`01_foundation.ipynb`](01_foundation.ipynb), [`course/`](course/regularisation/README.md) | Teaching notebook (buffered splits) and Matthieu's course experiments + archived presentation export |
| [`docs/FINAL_v2.0.md`](docs/FINAL_v2.0.md), [`notebooks/report.html`](notebooks/report.html), [`results/final/`](results/final/artifacts.json), [`results/study2/`](results/study2/evaluation/integrity.json) | v2.0 summary as of `68acec8` (v2.0 plus the D-096 archive link), archived results and executed Study 1 report |
| [`docs/governance/AGENTS.md`](docs/governance/AGENTS.md), [`docs/maintenance/release-cleanup.md`](docs/maintenance/release-cleanup.md), [`docs/history/HANDOVER_LOG.md`](docs/history/HANDOVER_LOG.md) | Governance policy (`R1`–`R10`), tracked-file cleanup audit, and historical handover log |

The Study 5 ladder is a reduced ladder inspired by Gu, Kelly & Xiu (2020), who used about 30,000 monthly US stocks, 94 characteristics, and OLS/ENet/PCR/PLS/GLM/RF/GBRT/NN. Study 5 uses 49 industries and weekly data. Its macro predictor context follows Welch & Goyal (2008); its volatility benchmark uses HAR (Corsi, 2009) and smearing (Duan, 1983), and its equal-weight benchmark follows DeMiguel et al. (2009).

---

## Setup (Python `3.12.14` + `uv`)

Install [Git](https://git-scm.com/) and [uv](https://docs.astral.sh/uv/) (Python `3.12.14` is managed automatically by `uv`). Open a terminal at the repository root.

### Windows (PowerShell)

```powershell
# Study 5 + Family L pinned environment (recommended — covers all tests, Study 5, bundle, and course checks)
uv sync --project environments/study5-family-l --locked
$env:PYTHONPATH = "src"
.\environments\study5-family-l\.venv\Scripts\python.exe --version

# Optional: root Study 1 / course environment
uv sync --locked --all-extras
```

### macOS / Linux (Bash)

```bash
# Study 5 + Family L pinned environment
uv sync --project environments/study5-family-l --locked
export PYTHONPATH=src
./environments/study5-family-l/.venv/bin/python --version

# Optional: root Study 1 / course environment
uv sync --locked --all-extras
```

*(Add `--offline` to `uv` commands when packages are already cached locally.)*

---

## Three Levels of Reproduction

| Level | Goal | Fits models? | Time | Commands (from repository root, `PYTHONPATH=src`) |
|---|---|---|---|---|
| **1. Inspect** | Read committed tables and reports | No | Instant | Open [`docs/FINAL.md`](docs/FINAL.md), [`docs/study5/RESULTS.md`](docs/study5/RESULTS.md), `results/study5/final*/`, `results/study5/posthoc/`, [`notebooks/report.html`](notebooks/report.html) |
| **2. Re-evaluate from bundle (byte-exact)** | Verify all 177 bundle hashes + locks and rebuild all 22 test & 18 pre-test tables without training | No | ~30 s | `bundle-verify`, then `bundle-evaluate --phase test` and `--phase pretest` (copy-paste commands below) |
| **3. Full historical retraining** | Re-run tuning, controls, pre-test, and test walks from committed parquet snapshots | Yes | ~11.6 h wall (measured) | Cross-platform CLI: `python -m aatc.study5 run <stage>` (`tuning` → `tuning_ext` → `tuning_l` → `controls` 2.28 h → `controls_l` 6.3 min → `pretest` 2.17 h → `forecaster` 2.9 min → `walkforward` 6.29 h → `learning_curve` 39.6 min). Windows wrapper: `.\scripts\run_study5.ps1 -Run <stage>`. See [`docs/study5/RUNTIME.md`](docs/study5/RUNTIME.md). |

### Level 2 and post-hoc: copy-paste commands

Run from the repository root. `uv` installs and selects Python `3.12.14`; the commands then
call the pinned environment's interpreter explicitly (no activation needed).

**Windows (PowerShell):**

```powershell
uv python install 3.12.14
uv sync --project environments/study5-family-l --locked --python 3.12.14
$env:PYTHONPATH = "src"
$py = ".\environments\study5-family-l\.venv\Scripts\python.exe"
& $py --version   # must print Python 3.12.14
& $py -m aatc.study5 bundle-verify --bundle results/study5/bundle
& $py -m aatc.study5 bundle-evaluate --phase test --out .pytest_tmp/bundle-test
& $py -m aatc.study5 bundle-evaluate --phase pretest --out .pytest_tmp/bundle-pretest
# Exploratory post-hoc diagnostics into a clean scratch directory (does not touch results/)
& $py scripts/study5_posthoc.py --out .pytest_tmp/posthoc-check
& $py scripts/study5_posthoc.py --audit-diagnostics --out .pytest_tmp/posthoc-check
```

**macOS / Linux (bash or zsh):**

```bash
uv python install 3.12.14
uv sync --project environments/study5-family-l --locked --python 3.12.14
export PYTHONPATH=src
PY=./environments/study5-family-l/.venv/bin/python
"$PY" --version   # must print Python 3.12.14
"$PY" -m aatc.study5 bundle-verify --bundle results/study5/bundle
"$PY" -m aatc.study5 bundle-evaluate --phase test --out .pytest_tmp/bundle-test
"$PY" -m aatc.study5 bundle-evaluate --phase pretest --out .pytest_tmp/bundle-pretest
# Exploratory post-hoc diagnostics into a clean scratch directory (does not touch results/)
"$PY" scripts/study5_posthoc.py --out .pytest_tmp/posthoc-check
"$PY" scripts/study5_posthoc.py --audit-diagnostics --out .pytest_tmp/posthoc-check
```

- `--out` directories must be new or empty. Delete `.pytest_tmp/bundle-test`, `.pytest_tmp/bundle-pretest` and `.pytest_tmp/posthoc-check` before repeating a command.
- **Post-hoc diagnostics (declared training-only HAR/Ridge/B2 refits, ~1-2 min):** `--audit-diagnostics` works in a clean clone; it skips `f1_ensemble_diagnostics.json` (with a message) unless the raw `results/study5/runs/forecaster/` units, absent from the ensemble bundle, are present. See [`docs/study5/POSTHOC.md`](docs/study5/POSTHOC.md) for the exact inputs and how to compare the scratch output with the committed files.
- **Cross-platform note:** `python -m aatc.study5` and `scripts/check_course_share.py` are cross-platform (Windows, macOS, Linux); `.ps1` launchers and `scripts/*_runtime.py` are Windows-only process/sleep wrappers.

---

## Testing & Verification Gates

Run with the pinned Family L Python (`PYTHONPATH=src`, replace `python` with `.\environments\study5-family-l\.venv\Scripts\python.exe` on Windows or `./environments/study5-family-l/.venv/bin/python` on macOS/Linux):

```bash
python -m ruff format --check .
python -m ruff check .
python -m mypy src
python scripts/study5_lock.py --check
python scripts/study5_family_l_lock.py --check
python -m aatc.study5 bundle-verify --bundle results/study5/bundle
python scripts/check_course_share.py
python -m pytest -q --no-cov tests/integration/test_final_claims.py
python -m pytest -q --no-cov course/regularisation
python -m pytest -m "not slow" -q --no-cov
```

- **Note on course tests:** `course/regularisation` (`13` tests) is run separately because frozen `pyproject.toml` (`docs/study2/freeze.json`) keeps `testpaths = ["tests"]`.
- **Note on CI:** `.github/workflows/ci.yml` executes the full gate suite on `windows-latest` and the cross-platform suite on `ubuntu-latest` (excluding the two Windows-only supervisor test files).

---

## Team

| Member | Role and contribution |
|---|---|
| **Egor Levashenko** (GitHub `EgoLev`), project lead | Defined the research questions and the continuation Study 1 → Study 2 → Study 5. Made and approved every `[human]` decision in the [decision log](docs/course/DECISIONS.md) (study scope and freezes, keeping Matthieu's ideas as Study 5 family M, adding the classical-ML ladder, the D-118 post-failure control amendment, runtime decisions). Designed and orchestrated the multi-agent workflow (an implementing agent versus independent reviewers, red-team audits, final examinations). Launched the registered Study 1, Study 2 and Study 5 training, control, pre-test and test runs on their own hardware and monitored them. Reviewed agent reports, control verdicts, tuning tables, receipts and results before approving each next step, and decided what to accept, fix, document or defer after each audit. |
| **Matthieu Alfter** | Identified the train/validation overlap caused by the 126-day lookback and introduced the buffered split. Investigated overfitting with per-epoch train/validation curves. Designed and ran the regularisation, priority, expanded and economic screens (turnover penalty, Sharpe loss, regimes, direction classifier, dropout/size) on their own machine. Built [`01_foundation.ipynb`](01_foundation.ipynb) and the course presentation export. These ideas became Study 5 family M. The 14 commits attributed to the author “Codex” are Matthieu's work: Matthieu directed Codex to write them, so the author string records the tool, not a separate person. |

**AI use.** AI tools wrote most of the code and much of the text of this repository under the
team's direction, as documented phase by phase in [`docs/LLM_USE_PROJECT.md`](docs/LLM_USE_PROJECT.md)
(the current declaration; the root `llm_use.md` and `docs/LLM_USE.md` are hash-locked earlier
archives). The team takes responsibility for all content.

**Human verification.** The record supports the following: human approval of each decision and next
step, inspection of control verdicts, tuning tables, receipts and status outputs, reading and
challenging agent reports, and commissioning independent audits and acting on their findings. It
does not document manual recomputation of results or line-by-line human review of the code.
Correctness checks rest on automated tests, hash and lock checks, and independent AI reviews, which
are not independent human verification.

---

## Project Status, Conventions & AI-Use Disclosure

- **Consistent naming:** `Study 1` (ETF sleeves `v1.0`/`v1.1`), `Study 2` (`1/N` anchor + sealed `EWC` + daily vol forecaster `v2.0`), `Matthieu / course work` (`course/foundation`), `Study 5` (French 49 industries + Family L `v3.0`). `Study 3`, `Study 4`, and deep-hedging `Study 5` are **archived unexecuted designs**. Study 5 models: `B0`–`B2`, `L1`–`L3`, `A1`, `A1-S` (code ID `A1S`), `F1`, `M1`–`M5b`. Annualized CEQ is explicitly tagged as decimal (`+0.0260`) or percentage points (`+2.60 pp`).
- **Locked protocols:** [`docs/study5/PROTOCOL.md`](docs/study5/PROTOCOL.md) and [`PROTOCOL_FAMILY_L.md`](docs/study5/PROTOCOL_FAMILY_L.md) are freeze-time snapshots; read them alongside [`docs/study5/STATUS.md`](docs/study5/STATUS.md) and [`docs/course/DECISIONS.md`](docs/course/DECISIONS.md).
- **AI/LLM-use disclosure:** See [`docs/LLM_USE_PROJECT.md`](docs/LLM_USE_PROJECT.md) for full tool/model attribution across all phases (including Matthieu's 14 `Codex`-authored commits) and the team and human-verification statement. This is the current declaration; the root `llm_use.md` and `docs/LLM_USE.md` are hash-locked earlier archives.

---

## References

- Bailey, D. H., Borwein, J. M., López de Prado, M., & Zhu, Q. J. (2014). Pseudo-mathematics and financial charlatanism: The effects of backtest overfitting on out-of-sample performance. Notices of the AMS, 61(5), 458–471.
- Bailey, D. H., Borwein, J. M., López de Prado, M., & Zhu, Q. J. (2017). The probability of backtest overfitting. Journal of Computational Finance, 20(4), 39–69.
- Breiman, L. (2001). Random forests. Machine Learning, 45(1), 5–32.
- Clark, T. E., & McCracken, M. W. (2001). Tests of equal forecast accuracy and encompassing for nested models. Journal of Econometrics, 105(1), 85–110.
- Clark, T. E., & West, K. D. (2007). Approximately normal tests for equal predictive accuracy in nested models. Journal of Econometrics, 138(1), 291–311.
- Corsi, F. (2009). A simple approximate long-memory model of realized volatility. Journal of Financial Econometrics, 7(2), 174–196.
- DeMiguel, V., Garlappi, L., & Uppal, R. (2009). Optimal versus naive diversification: How inefficient is the 1/N portfolio strategy? Review of Financial Studies, 22(5), 1915–1953.
- Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. Journal of Business & Economic Statistics, 13(3), 253–263.
- Duan, N. (1983). Smearing estimate: A nonparametric retransformation method. Journal of the American Statistical Association, 78(383), 605–610.
- Duchi, J., Shalev-Shwartz, S., Singer, Y., & Chandra, T. (2008). Efficient projections onto the ℓ1-ball for learning in high dimensions. Proceedings of the 25th ICML, 272–279.
- French, K. R. Data Library (US research returns incl. 49 industry portfolios). Tuck School of Business, Dartmouth. https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html
- Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. Annals of Statistics, 29(5), 1189–1232.
- Gonon, L. Course lecture framework for machine learning in finance (six-step recipe: Problem, Model, Data, Challenges, Pipeline, Robustness). Lecture material, university course.
- Gu, S., Kelly, B., & Xiu, D. (2020). Empirical asset pricing via machine learning. Review of Financial Studies, 33(5), 2223–2273.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. Scandinavian Journal of Statistics, 6(2), 65–70.
- Ledoit, O., & Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices. Journal of Multivariate Analysis, 88(2), 365–411.
- Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. ICLR 2019.
- Moreira, A., & Muir, T. (2017). Volatility-managed portfolios. Journal of Finance, 72(4), 1611–1644.
- Newey, W. K., & West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. Econometrica, 55(3), 703–708.
- Patton, A. J. (2011). Volatility forecast comparison using imperfect volatility proxies. Journal of Econometrics, 160(1), 246–256.
- Politis, D. N., & Romano, J. P. (1994). The stationary bootstrap. Journal of the American Statistical Association, 89(428), 1303–1313.
- Welch, I., & Goyal, A. (2008). A comprehensive look at the empirical performance of equity premium prediction. Review of Financial Studies, 21(4), 1455–1508.

---

## Archive: Study 1 (`v1.0` / `v1.1`), Study 2 (`v2.0`) & Course Foundation

The [v2.0 summary as of `68acec8` (v2.0 plus the D-096 archive link)](docs/FINAL_v2.0.md), [executed Study 1 HTML report](notebooks/report.html), [teaching notebook](01_foundation.ipynb), and [course handover](docs/COURSE_HANDOFF.md) / [course research record](docs/COURSE_RESEARCH.md) remain preserved on this branch.

Study 1 (`v1.0`, 722 weeks, January 2013 – November 2026) primary contrast: Transformer minus static-optimal Sharpe `+0.032` (95% CI `-0.076` to `+0.138`), annualized CEQ `+0.340 pp` (interval spanning zero). The archived Study 1 `v1.1` expanded benchmark table is labelled **Post-hoc exploratory (not pre-registered)**:

| Policy | Net Sharpe | Annualized CEQ | CAGR |
| --- | ---: | ---: | ---: |
| SPY / sleeve C | 0.8114 | 13.423% | 14.391% |
| 60/40 SPY/IEF | 0.7941 | 8.886% | 9.317% |
| Risk-matched SPY/SHY | 0.7940 | 7.032% | 7.306% |
| Equal sleeves | 0.8004 | 8.122% | 8.483% |
| Static-optimal | 0.6152 | 9.703% | 10.212% |
| Linear ensemble | 0.6418 | 9.535% | 10.027% |
| MLP ensemble | 0.6377 | 9.820% | 10.340% |
| Transformer ensemble | 0.6472 | 10.043% | 10.587% |
| Linear-flat ensemble | 0.6479 | 9.657% | 10.163% |

- **Study 1 report reproduction (disposable checkout only):** `uv run --locked python scripts/reproduce.py --report-only` re-executes the archived Study 1 notebook (can rewrite the tracked hash-locked notebook, so run only in a disposable copy); `scripts/reproduce.py --from-snapshot` is the multi-hour Study 1 full training job.
- **Course smoke test:** `uv run --locked python course/regularisation/course_regularisation.py smoke`.
- **Archived unexecuted designs:** Study 3 ([`docs/archive/study3/`](docs/archive/study3/PROTOCOL.md)), Study 4 ([`docs/archive/study4/`](docs/archive/study4/PROTOCOL.md)), and deep-hedging Study 5 ([`docs/archive/study5-deep-hedging/`](docs/archive/study5-deep-hedging/PROTOCOL.md)).

---

*All rights reserved — course project.*
