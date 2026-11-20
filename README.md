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

Reproduction instructions and results are completed in task T13.
