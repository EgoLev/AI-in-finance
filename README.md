# AI in Finance: weekly industry allocation

**Authors:** Matthieu Alfter, Egor Levashenko
**Course:** "AI in Finance", University of St. Gallen (HSG), HS 2026

## Summary

Can a model that uses only past industry returns beat a weekly equal-weight (1/N) allocation across the 49 Kenneth French U.S. industry portfolios after trading costs? We trained models whose shared score is turned into portfolio weights by a softmax. We chose them with a pre-registered, nested, time-respecting validation ladder on 1996–2020, then evaluated the selected model once on 2021–2025. The objective is the annualized certainty-equivalent return (CE, risk aversion 3), net of 5 bp per dollar traded. In iteration 1, the selected model was a linear raw-momentum score (L1). It did not beat 1/N on 2021–2025: the verdict was "no out-of-sample edge". Iteration 2 used a separate protocol and selected volatility-scaled 26-week momentum (L2). L2 beat iteration 2's raw-momentum model by 76 bp per year on the development folds, but it also trailed 1/N on 2021–2025. **Answer: no.** Neither selected model beat equal weight out of sample, and both paired 90% bootstrap intervals for the difference include zero.

## Key results

Final evaluation, 2021–2025 (260 weeks). Annualized net CE at 5 bp per dollar traded:

| Policy | Annual net CE | Difference vs 1/N, 90% bootstrap interval |
| --- | --- | --- |
| Equal weight (1/N) | **9.09%** | |
| Iteration 1 champion: L1, raw momentum (linear) | **8.81%** | −0.28 pp [−2.06, +1.51] |
| Iteration 2 champion: L2, volatility-scaled 26-week momentum (linear, λ = 0) | **7.40%** | −1.69 pp [−5.00, +1.73] |
| Top-third 26-week momentum, equal weight (report-only reference benchmark, not selected by the protocol) | 11.30% | |

- **Development (iteration 2):** five outer folds, 2006–2020, mean annual net CE at 5 bp. L2 scored 5.57%, L1 4.81% and 1/N 4.64%. L2 gained **+76 bp** per year over raw momentum, won 4 of 5 paired folds and had a paired t-statistic of 2.69. These folds were also used for selection, so the gain is optimistic.
- **T26 (iteration 2):** January–September 2026, 38 weeks. L2 scored 5.15% and 1/N 7.72%, a difference of −2.57 pp [−10.69, +5.32]. It is reported descriptively only, because 38 weeks give the test very low power.
- **Interpretation:** 2021–2025 had already been examined in iteration 1, so iteration 2's T result is a secondary evaluation. See [docs/DECISIONS.md](docs/DECISIONS.md) for the pre-registered reading.

## Repository structure

| Path | Content |
| --- | --- |
| `src/aif/` | library: data, folds, backtest, metrics, models, train, tune, ladder, evaluate, manifest, runlock, final test, iteration-2 reporting |
| `run.py` | command-line entry point (steps, estimate, status, dry runs, final evaluations) |
| `scripts/` | `run.ps1` (Windows launcher for iteration 1), `null_far.py` (false-acceptance rate of the keep rule on a pure-noise challenger) |
| `configs/` | frozen iteration-1 protocol and step files; `configs/iter2/` for iteration 2 |
| `data/` | frozen Kenneth French 49-industry daily ZIP (SHA-256 checked in code) |
| `results/` | iteration-1 outputs: `trials.csv`, `ladder.csv/png`, `manifest.json`, per-step tables, `final/` (2021–2025) |
| `results_iter2/` | iteration-2 outputs: as above plus `champion_coefficients.csv`, `start_year_robustness.csv`, `null_far.csv`, `final/` (T) and `final_T26/` (T26) |
| `notebooks/report.ipynb` | the report; it reads only saved results |
| `notebooks/exploration/Code.ipynb` | archived exploration notebook (kept unchanged as history) |
| `docs/PROTOCOL.md` | the frozen research protocol (both iterations) |
| `docs/DECISIONS.md` | decisions, ladder decisions and dated protocol amendments |
| `docs/Log.md` | decision log of the exploration phase |
| `tests/` | pytest suite, one file per module plus a regression test against the exploration notebook |
| `.github/workflows/ci.yml` | CI: the test suite on Ubuntu and Windows |

## Install

Python 3.12 is required. Use a git clone, not a ZIP download, because results record the `git_commit`. From the repository root:

```powershell
# Windows (PowerShell)
uv venv .venv --python 3.12 --seed --prompt aif      # or: py -3.12 -m venv .venv --prompt aif
.venv\Scripts\python -m pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
```

```sh
# Linux and macOS
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
```

On Linux and macOS, use `.venv/bin/python` wherever `.venv\Scripts\python` appears below. `run.py` stops at startup if Python is not 3.12 or if numpy, pandas or torch differ from `requirements.txt`. Do not reuse an old `.venv`.

## Reproduce

### Safe commands (read-only or write only to git-ignored folders)

```powershell
# Full test suite, including the regression test that reproduces the exploration notebook's numbers
.venv\Scripts\python -m pytest -q

# Rebuild the report from the saved results (writes notebooks/report.html)
.venv\Scripts\python -m nbconvert --execute --to html notebooks/report.ipynb

# Ladder status and current champion
.venv\Scripts\python run.py --status
.venv\Scripts\python run.py --protocol v2 --status

# Fit-count and wall-time estimate for a step
.venv\Scripts\python run.py --step L1 --estimate
.venv\Scripts\python run.py --protocol v2 --step L2 --estimate --workers 4

# Miniature dry runs (write only to results/dryrun/ or results_iter2/dryrun/)
.venv\Scripts\python run.py --step L1 --dry-run
.venv\Scripts\python run.py --protocol v2 --all --dry-run --workers 1

# Rehearsal of the iteration-1 final pipeline on the 2018-20 development block (writes only to results/dryrun/final/)
.venv\Scripts\python run.py --step T --rehearse
```

### Full pipeline (already run; results are committed)

The committed `results/` and `results_iter2/` folders hold the complete outputs. You do not need to re-run anything to check the reported numbers. Real runs need committed, unmodified code, and `results/manifest.json` / `results_iter2/manifest.json` bind every result to the commit, the source-tree hash, the protocol hash, the data SHA-256 and the package versions. A mismatch is refused unless a dated entry under "Protocol amendments" in `docs/DECISIONS.md` names the new manifest id.

- **Iteration 1 ladder:** `.\scripts\run.ps1 -Step L0`, then L1, L2 and so on, or `.venv\Scripts\python run.py --step <Lx>`. `-Status` and `-Stop` show progress and stop a run. Each step must follow a decided earlier step. Runs resume from `results/trials.csv`.
- **Iteration 2 ladder:** `.venv\Scripts\python run.py --protocol v2 --step <Lx> --workers 4` for L0 to L9. Then run `--protocol v2 --robustness` and `scripts/null_far.py --protocol v2 --replicates 20`. Raw fitted models are git-ignored and must stay on disk between commands, because the v2 evaluation replays them.
- Training runs a long time on a CPU. Run it from a terminal outside the editor.

### Locked final evaluations (do not re-run)

The final evaluations ran once. Each one writes a `LOCK` file in its output folder and refuses a second run. They also refuse to run without the exact confirmation phrase:

| Evaluation | Command | Output |
| --- | --- | --- |
| Iteration 1, 2021–2025 | `run.py --step T --final --confirm "RUN FINAL TEST"` | `results/final/` |
| Iteration 2, T (2021–2025) | `run.py --protocol v2 --step T --final --confirm "RUN ITER2 T ALREADY SEEN"` | `results_iter2/final/` |
| Iteration 2, T26 (2026, 38 weeks) | `run.py --protocol v2 --step T26 --final --confirm "RUN ITER2 T26 INDICATIVE"` | `results_iter2/final_T26/` |

## Where the results are

- **Iteration 1:** `results/`, frozen by the tag `iter1-final` (commit `bd6ef6f`).
- **Iteration 2:** `results_iter2/`, frozen by the tag `iter2-final` (commit `8b6333e`).
- **Submitted state:** the tag `submission` marks the repository as submitted.
- **Report:** `notebooks/report.ipynb`, section "Iteration 1" for `results/` and section "Iteration 2" for `results_iter2/`.

## Method in brief

- **Validation:** nested and time-respecting walk-forward. Five expanding outer blocks (2006–2020) are each scored once. All selection (early stopping or the update count, configuration search, strategy parameters) uses inner blocks inside each outer training window, with a 4-week embargo. Details are in [docs/PROTOCOL.md](docs/PROTOCOL.md).
- **Ladder:** each step changes one thing in the current champion and has the same tuning budget. A challenger is kept only if its mean paired outer difference is at least 10 bp per year, it wins at least 3 of 5 folds and its paired t-statistic is at least 1.0.
- **Null check:** the keep rule accepted a pure-noise feature 0 of 20 times. The false-acceptance rate is 0% (95% Wilson interval 0–16.1%).

The code in `src/aif/` reads best in this order: `data.py` → `folds.py` → `models.py` → `backtest.py` → `train.py` → `ladder.py` → `evaluate.py` → `tune.py` → `manifest.py` → `final_test.py` (and `final_v2.py`, `v2_reporting.py` for iteration 2) → `runlock.py`. `tests/` mirrors the modules. Start with `test_regression_notebook.py`.

## Known limitations

- **Selection bias:** the outer blocks 2006–2020 are reused across ladder steps, so the champion's development score is optimistic. In addition, iteration 2 came after iteration 1 had already seen 2021–2025, so its T result is secondary.
- **Power:** five years of weekly returns give limited statistical power. An inconclusive result does not establish that the true edge is zero. The 38-week T26 period is descriptive only.
- **Data:** one vintage of the French data (CRSP 202609, revised over time, not point-in-time) with SIC-based industry assignment. Industry portfolios are not directly investable, so 5 bp is optimistic. The ZIP has no risk-free rate, so the Sharpe ratio is a return/volatility ratio.
- **Exploration notebook:** the archived notebook parses the whole daily table, including the test years, before it slices at 2020-12-31. The ladder code loads test years only with `--final`.
- **Guards:** the final-test guards (LOCK, confirmation phrase, manifest) prevent accidental re-runs, not deliberate misuse. The launcher tests run on Windows only.

## Documentation

- [docs/PROTOCOL.md](docs/PROTOCOL.md): frozen protocol for both iterations
- [docs/DECISIONS.md](docs/DECISIONS.md): decisions and dated protocol amendments, including the pre-registered reading of T and T26
- [docs/Log.md](docs/Log.md): exploration-phase decision log
