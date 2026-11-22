# Adaptive AI Trading Strategy Controller (AATC)

HSG "AI in Finance" group project (HS 2026).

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

Read the executed [report notebook](notebooks/report.ipynb), [ladder](results/final/ladder.md),
[confidence intervals](results/final/confidence_intervals.md), [decisions](docs/DECISIONS.md) and
[LLM-use disclosure](docs/LLM_USE.md). The notebook reads `results/final/` only and never trains.

The revised paper is also available as [standalone HTML](notebooks/report.html), with embedded
figures and no online assets. The v1.1 additions are **Post-hoc exploratory (not pre-registered)**.
No offline PDF exporter was installed. To create a PDF, open the HTML in your browser, press
Ctrl+P, select **Save as PDF**, enable background graphics, choose landscape for wide appendix
tables if needed, inspect the preview and save. The HTML itself works offline.

## Reproduction from the committed snapshot

Install the locked environment once with `uv sync --all-extras`. No market download is needed.
One offline command verifies snapshot/protocol/final SHA256 inventories and executes the report:

```powershell
uv run python scripts/reproduce.py --report-only
```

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
