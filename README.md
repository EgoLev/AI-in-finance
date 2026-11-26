# AI in Finance · course foundation

Open [01_foundation.ipynb](01_foundation.ipynb) first. The notebook contains the data checks, strategy rules, worked trade, validation calendar and benchmark results. Prices, weights and fees are visible in the same document. The five model inputs are ready for the linear and neural-network experiments described in its last section.

**Run locally.** Use VS Code's Python and Jupyter extensions. From the repository root, create a Python 3.12 environment and install `numpy pandas pyarrow ipykernel`. Select that kernel, open the notebook and choose **Run All**. Both the original snapshots and the reference returns are already in the repository.

## Earlier group research

# Adaptive AI Trading Strategy Controller (AATC)

HSG "AI in Finance" group project (HS 2026).

## Start here (v2.0, frozen for presentation)

| Read | Path |
|---|---|
| One-page summary of everything (Study 1, Study 2, post-hoc, synthesis, limitations, future work) | [`docs/FINAL.md`](docs/FINAL.md) |
| Study 1 report (executed notebook; standalone offline HTML) | [`notebooks/report.ipynb`](notebooks/report.ipynb), [`notebooks/report.html`](notebooks/report.html) |
| Study 2 registered evaluation (A1a, K = EWC, forecaster; integrity section) | [`docs/study2/RESULTS.md`](docs/study2/RESULTS.md) |
| Synthesis with the course recipe | [`docs/synthesis.md`](docs/synthesis.md) |

Studies 3-5 are **registered design drafts, not executed** (human decision D-095, project frozen
for presentation): [Study 3](docs/study3/PROTOCOL.md), [Study 4](docs/study4/PROTOCOL.md),
[Study 5](docs/study5/PROTOCOL.md). They stopped at the draft and preparatory stage (Studies 4-5
include data audits and development-only parameter estimates; no model was trained and no
performance evaluated), and their latest revisions were not re-reviewed after fixes. They are future
work, not results.

**Reproduction notes.** Nothing needs retraining to check the reported numbers. After
`uv sync --all-extras`, `uv run python scripts/reproduce.py --report-only` re-executes the Study 1
report from the committed artifacts (seconds to a minute; no raw run, no download), and
`uv run pytest tests/integration/test_final_claims.py -q` matches the registered numeric tokens in
`docs/FINAL.md` to their committed artifacts (values and coverage; interval endpoint pairing was
reviewed by hand). The committed tables and this test suffice to check the reported numbers without
retraining. Rerunning the Study 2 evaluation scripts under `scripts/study2_eval/` is a separate
matter: they read the original gitignored A1a, K and forecaster run archives (and the saved Study 1
run), which a fresh clone does not contain. Full retraining is a separate, human-launched,
many-hour command described below.

This frozen course experiment asks whether learned weekly allocation among momentum, inverse
volatility and passive-equity sleeves adds value beyond a train-only optimized static mix.
The Transformer ensemble's primary Sharpe increment is +0.03197 with a paired confidence interval
spanning zero; greater complexity did not demonstrate a detectable improvement. SPY and equal-weight
sleeves had higher historical Sharpe than the optimized static mix. The **v1.1 final polish** adds
**Post-hoc exploratory (not pre-registered)** diagnostics and presentation material; the frozen
protocol, primary estimands, original result bytes and v1.0 tag are preserved.

**Question.** Does a neural controller that allocates weekly among three fixed rule-based strategy
sleeves (time-series momentum, inverse volatility, passive equity) on SPY / IEF / GLD / SHY add
out-of-sample value through *timing*, beyond an optimized static mix of the same sleeves, net of costs?

**Method.** Expanding-window walk-forward evaluation 2013 → 2026, a complexity ladder
(equal weight → static-optimal → linear → MLP → Transformer), one vectorized portfolio simulator for
training and evaluation, paired stationary bootstrap and a placebo null for inference.
The research design is pre-registered in [`docs/PROTOCOL.md`](docs/PROTOCOL.md).

## Setup (Windows, PowerShell)

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1
```

Requires `git` and `uv`. The script installs the environment and checks the toolchain.

## Repository guide

| Path | Purpose |
|---|---|
| `AGENTS.md` | rules for AI coding agents |
| `HANDOVER.md` | current project state and session log |
| `docs/PROTOCOL.md` | pre-registered research protocol |
| `docs/TASKS.md` | ordered implementation tasks T00–T13 |
| `docs/TEST_PLAN.md` | required tests |
| `docs/DECISIONS.md` | decision log |
| `src/aatc/` | guarded data, sleeves, controllers, shared simulator and evaluation |
| `configs/protocol.yaml` / `.lock` | frozen machine-readable design and hash |
| `data/snapshot/` | committed offline prices, dividends and manifest |
| `results/final/` | original immutable report artifacts and SHA256 inventory |
| `results/final/posthoc/` | separately labeled v1.1 additions and supplemental inventory |
| `results/runs/` | immutable raw training archives (gitignored) |
| `notebooks/report.ipynb` / `.html` | executed paper and standalone offline export |
| `docs/presentation/` | nine PNG/SVG figures, slide outline and examiner preparation |
| `docs/LLM_USE.md` / `llm_use.md` | human-relayed LLM contributions; team verification pending |

## Results

The frozen Friday study contains 722 holding periods (first execution 2013-01-07, last exit
2026-11-09). Transformer ensemble minus static-optimal:

| Estimand | Estimate | 95% paired bootstrap CI, mean block 8 | Placebo percentile |
|---|---:|---:|---:|
| ΔSharpe | +0.03197 | [-0.07570, +0.13755] | 86.5% |
| Annualized ΔCEQ | +0.33985 percentage points | [-1.23689, +1.80260] percentage points | 97.5% |

Both intervals include zero. Equal weight has higher Sharpe than static-optimal, while static
has higher CEQ; the training objective is mean-variance loss. No binary accept/reject claim is made.
Costs, all five non-neural weekdays, all ten seeds and all folds are retained. The 2022 case shows
no Transformer B-to-A shift. MLP-flat and LSTM remain excluded for their recorded control failures.

Main saved-Friday paths, net of registered costs. This expanded presentation is
**Post-hoc exploratory (not pre-registered)**; CEQ is annualized and EW means equal sleeve weights.

| Policy | Sharpe | Annualized CEQ | CAGR |
|---|---:|---:|---:|
| SPY / sleeve C | 0.8114 | 13.423% | 14.391% |
| 60/40 SPY/IEF | 0.7941 | 8.886% | 9.317% |
| Risk-matched SPY/SHY | 0.7940 | 7.032% | 7.306% |
| EW sleeves | 0.8004 | 8.122% | 8.483% |
| Static-optimal | 0.6152 | 9.703% | 10.212% |
| Linear ensemble | 0.6418 | 9.535% | 10.027% |
| MLP ensemble | 0.6377 | 9.820% | 10.340% |
| Transformer ensemble | 0.6472 | 10.043% | 10.587% |
| Linear-flat ensemble | 0.6479 | 9.657% | 10.163% |

Source: [expanded table](results/final/posthoc/benchmarks.csv), copied from the preserved
[original ladder](results/final/ladder.csv). All additional intervals and diagnostics are in
[posthoc/](results/final/posthoc/); the fold-mean decomposition uses OOS weights and is not tradable.

![Saved Friday net wealth including passive benchmarks](docs/presentation/wealth.png)

Read the executed [report notebook](notebooks/report.ipynb), [ladder](results/final/ladder.md),
[confidence intervals](results/final/confidence_intervals.md), [decisions](docs/DECISIONS.md) and
[LLM-use disclosure](docs/LLM_USE.md). The notebook reads `results/final/` only and never trains.

The revised paper is also available as [standalone HTML](notebooks/report.html), with embedded
figures and no online assets. The v1.1 additions are **Post-hoc exploratory (not pre-registered)**.
No offline PDF exporter was installed. To create a PDF, open the HTML in your browser, press
Ctrl+P, select **Save as PDF**, enable background graphics, choose landscape for wide appendix
tables if needed, inspect the preview and save. The HTML itself works offline.
The [v1.1 export inventory](docs/release_v1_1.json) hashes the executed report, HTML and living
documentation; its nested inventories retain original, post-hoc and presentation artifact hashes.

## Reproduction from the committed snapshot

Install the locked environment once with `uv sync --all-extras`. No market download is needed.
One offline command verifies snapshot/protocol/final SHA256 inventories and executes the report:

```powershell
uv run python scripts/reproduce.py --report-only
```

This executes the notebook and rebuilds its standalone HTML, verifying both original and
supplemental inventories. It needs no raw run and makes no research fits. For a fully cached
offline environment use `uv sync --all-extras --offline`, then
`uv run --offline python scripts/reproduce.py --report-only`. A fresh-clone check is recorded
separately in `results/final/posthoc/fresh_clone.json`, including the tested source commit.
The local fresh-clone check passed at `b057dd0`: offline locked installation and report-only
execution both succeeded without a raw run or downloads, and the clone was removed afterward.
Installation took 12.08 seconds and report-only execution 30.06 seconds on this machine; these
are single observed timings, not performance guarantees.

Full numerical reproduction is a separate, explicit **human-launched** command on a clean tree:

```powershell
uv run python scripts/reproduce.py --from-snapshot
```

This can take many hours. It runs the frozen 14-fold/4-model/10-seed study from the snapshot,
creates a new immutable `results/runs/<run_id>/`, writes analysis under
`results/cache/reproduction/<run_id>/final/`, compares every regenerated CSV with the committed
study (absolute tolerance 1e-9), then executes the committed report. It does not download data,
repeat calibration, retry excluded models or overwrite original results. CPU/float64/one torch
thread per worker and the RAM-bounded pool apply. For a stopped reproduction, keep the source
unchanged and append `--resume <run_id>` to the same command. An unclosed process can leave an
unknown duration; complete atomic seed outputs are retained. Do not run the old T10 launcher at
the final source SHA: its historical resume guard correctly requires its original source commit.

The original production run is `20261120T214021068584Z_3b073a5`, trained at clean source
`3b073a59c7b0afb897f54fefe292b00b28b3e10a`. Raw runs are gitignored; retain the local run archive
for raw allocation inspection. [Its committed manifest summary](results/t10_manifest_summary.json)
preserves provenance, sessions, completeness and the independent byte/hash audit. Three deliberate
human stops before laptop shutdown have unknown exact end times; observed session wall time is
at least 9.009839 hours. The 24h 41m 49s calendar span includes downtime and is not compute time.

Runtime/hardware: the original Windows laptop had 16 GiB installed RAM (15.628 GiB usable).
All research ran on CPU in float64 with one torch thread per worker; live RAM bounds the pool,
with a ceiling of eleven, system reserve and worker headroom. The measured original session time
above is a lower bound, not a forecast for another machine. Report-only execution takes seconds
after installation; fresh training takes many hours. No new research training was run for v1.1.
Fresh full reproduction does not claim to recreate the historical scratch run or its session times;
the original study's fold-2013 byte comparison is preserved in the audit summary.

Quality checks:

```powershell
uv run pytest -q
uv run ruff format --check .
uv run ruff check .
uv run mypy src
```

The full suite includes frozen accounting/leakage judges, synthetic mini worker equivalence and
registered controls. Known failed optional candidates remain exclusions; tests do not repair them.
Optional universe changes, neural weekday retraining and feature permutation were not performed.

## Course regularisation follow-up

The [course research log](docs/COURSE_REGULARISATION.md) records the corrected
validation boundary, epoch curves, LSTM control diagnosis and the historical
comparison. See the [study plan](docs/plans/course-regularisation.md) for the
validation-only selection rule.
