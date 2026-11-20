# Adaptive AI Trading Strategy Controller

HSG AI in Finance group project. The experiment asks whether market-dependent allocation
among three fixed strategy sleeves adds value beyond an optimized static mix, after costs.
A correct, reproducible experiment is the objective; a negative result is valid.

Start with [HANDOVER.md](HANDOVER.md) for current status, [docs/PROTOCOL.md](docs/PROTOCOL.md)
for the research design, and [AGENTS.md](AGENTS.md) for contribution rules.

## Setup

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). From the repository root:

```powershell
uv sync --all-extras
uv run aatc --help
```

The first sync resolves dependencies and creates `uv.lock`; commit that file for reproducibility.
Subsequent syncs use it. PyTorch uses CPU wheels on Windows/Linux and the default index on macOS.
Dependencies include yfinance, but only the future `aatc data download` command may call it.
Tests use synthetic fixtures and never need network access.

## Development checks

```powershell
uv run pytest -m "not slow" -q
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run pre-commit run --all-files
```

Install local commit hooks with `uv run pre-commit install` when working outside the sandbox.
Fast tests enforce 90% branch-aware coverage for `aatc.data` at M0. Extend coverage targets
to the other core modules in AGENTS.md as they are implemented.

## Commands

Only protocol locking is implemented at M0. Other commands exit with a milestone message:

```powershell
uv run aatc data download
uv run aatc data verify
uv run aatc sleeves report --dev-only
uv run aatc calibrate lambda --dev-only
uv run aatc calibrate epochs --dev-only
uv run aatc protocol lock
uv run aatc walkforward
uv run aatc evaluate --run <run_id>
```

The protocol is a draft. A human completes calibration and confirmation before setting
`frozen: true` and running `aatc protocol lock`. The lock command hashes the exact YAML bytes
into the sibling `configs/protocol.lock`; it never edits or freezes the YAML itself.
For a separate protocol file, use `aatc protocol lock --config path/to/protocol.yaml`.

## Guarded market access

```python
view = market.view(until="2010-01-08")
close_window = view.window("SPY", "Close", n=3)
latest_row = view["SPY"].iloc[-1]
historical_rows = view["SPY"].loc["2010-01-04":"2010-01-08"]
```

Views include the decision close. Explicit future rows, date bounds, positional indices,
and slice bounds raise `LookAheadError`. Positional indexing is relative to the visible
history; open-ended slices include only that history. Pandas results are detached copies.
Non-trading decision boundaries use the latest available trading day; windows require
exactly the requested number of historical rows. Strategy code must use a view, never the
full `MarketData.frames` snapshot export.

## Repository layout

- `configs/`: canonical protocol and, after the human freeze gate, its hash lock.
- `src/aatc/`: package, config schema, time-guarded data containers, and CLI.
- `tests/`: offline unit and leakage tests; later milestones add simulator and integration tests.
- `docs/`: protocol, required tests, decisions, and milestone prompts.
- `data/snapshot/`: committed market snapshot, introduced in M1.
- `results/runs/`: immutable, ignored experiment runs; `results/final/`: committed report artifacts.
