# AI in Finance: weekly industry allocation

HSG course "AI in Finance" (HS 2026), Egor Levashenko and Matthieu Alfter. Question: can a model using only past industry returns improve on a weekly equal-weight allocation across the 49 Kenneth French U.S. industries after trading costs?

The work is organised as a ladder of steps L0 to L10. Each step changes exactly one thing in the current best model and is tuned with the same budget. The rules are frozen in [docs/PROTOCOL.md](docs/PROTOCOL.md) and [configs/protocol.yaml](configs/protocol.yaml). Planning: [docs/ROADMAP.md](docs/ROADMAP.md). Decisions: [docs/DECISIONS.md](docs/DECISIONS.md). Use of AI tools: [docs/LLM_USAGE.md](docs/LLM_USAGE.md).

## Install

Python 3.12 is required. From the repository root, create the environment explicitly with 3.12:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
```

Linux and macOS: `python3.12 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple`, and use `.venv/bin/python` wherever `.venv\Scripts\python` appears below.

## Tests

```powershell
.venv\Scripts\python -m pytest -q
```

The tests include a regression test that reproduces the numbers of the exploration notebook ([notebooks/exploration/Code.ipynb](notebooks/exploration/Code.ipynb)).

## Run one ladder step

Run from Windows Terminal (outside VS Code, so that all RAM is available). The launcher prints the number of fits, the time per fit and the estimated wall time first, and asks for confirmation when the estimate exceeds 10 minutes. Runs resume: fits already in `results/trials.csv` are skipped.

```powershell
.\scripts\run.ps1 -Step L1      # estimate, confirm if > 10 min, run, evaluate, decide
.\scripts\run.ps1 -Status       # progress per step and the current champion
.\scripts\run.ps1 -Stop         # stop a running job
```

Without the launcher: `.venv\Scripts\python run.py --step L1 [--dry-run] [--estimate] [--status] [--workers auto]`. A dry run (2 configurations, 1 seed, 1 fold) writes to the git-ignored `results/dryrun/`. A step that cannot affect the current champion (for example market-state features with a linear champion) is refused before tuning and recorded as "not applicable".

The final test (2021 to 2025) runs once: `.venv\Scripts\python run.py --step T --final`. It writes `results/final/LOCK` and refuses a second run. `.venv\Scripts\python run.py --step T --rehearse` runs the same pipeline on development data only (output in `results/dryrun/final/`).

## Report

```powershell
.venv\Scripts\python -m jupyter nbconvert --execute --to html notebooks/report.ipynb
```

## Where to start reading

The code in `src/aif/` reads best in this order, each module builds on the ones before it:

1. `data.py`: frozen ZIP, weekly calendar, features, availability mask, train-only standardiser.
2. `folds.py`: purged walk-forward folds with embargo, the legacy split, the final split.
3. `models.py`: shared linear score and MLP, zero output layer so training starts at 1/N, masked softmax.
4. `backtest.py`: drift, turnover, costs, rebalancing every k weeks, smoothing overlay (numpy engine and the identical differentiable torch engine).
5. `train.py`: full-batch AdamW with early stopping on the validation loss.
6. `ladder.py`: champion/challenger rules, one-change check, no-op guard, decisions.
7. `evaluate.py`: the standard outputs of every step.
8. `tune.py`: random search, resumable trial records, worker pool.
9. `final_test.py`: the one-time test, cost retraining, bootstrap and the pre-registered reading.

`run.py` is the command-line entry point; `tests/` mirrors the modules (start with `test_regression_notebook.py`).

## Layout

| Path | Content |
| --- | --- |
| `src/aif/` | data, folds, backtest, metrics, models, train, tune, ladder, evaluate, final_test |
| `configs/` | frozen protocol and one file per ladder step |
| `results/` | `trials.csv` (one row per fit), `ladder.csv`, `ladder.png`, `<step>/` step summaries |
| `docs/` | protocol, decisions, roadmap, exploration log, LLM usage |
| `notebooks/` | `report.ipynb` and the archived exploration notebook |
| `data/` | frozen French ZIP (SHA-256 checked in code) |

## Status

Phase A (infrastructure) done pending the merge; Phase B (ladder runs) not started. See the roadmap.
