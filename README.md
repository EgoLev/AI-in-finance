# AI in Finance: weekly industry allocation

HSG course "AI in Finance" (HS 2026), Egor Levashenko and Matthieu Alfter. Question: can a model using only past industry returns improve on a weekly equal-weight allocation across the 49 Kenneth French U.S. industries after trading costs?

The work is organised as a ladder of steps L0 to L10. Each step changes exactly one thing in the current best model and is tuned with the same budget. The rules are frozen in [docs/PROTOCOL.md](docs/PROTOCOL.md) and [configs/protocol.yaml](configs/protocol.yaml). Planning: [docs/ROADMAP.md](docs/ROADMAP.md). Decisions: [docs/DECISIONS.md](docs/DECISIONS.md). Use of AI tools: [docs/LLM_USAGE.md](docs/LLM_USAGE.md).

## Install

Python 3.12 is required, and the code needs a git checkout (clone), not a ZIP download: results record the `git_commit` (and `git_dirty`), with `no-git` as a fallback when git is unavailable. From the repository root, create the environment explicitly with 3.12:

```powershell
uv venv .venv --python 3.12 --seed --prompt aif
.venv\Scripts\python -m pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
```

Alternative to `uv venv`: `py -3.12 -m venv .venv --prompt aif`. It fails if Python 3.12 is managed by uv and not registered with the `py` launcher; then use the uv command. Never reuse an old `.venv`: delete and recreate it. The prompt should show `(aif)`.

`scripts\run.ps1` needs `.venv\Scripts\python.exe` (there is no fallback to the PATH), and `run.py` stops at startup if Python is not 3.12 or if numpy, pandas or torch differ from `requirements.txt`.

Linux and macOS: `python3.12 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple`, and use `.venv/bin/python` wherever `.venv\Scripts\python` appears below.

## Tests

```powershell
.venv\Scripts\python -m pytest -q
```

The tests include a regression test that reproduces the numbers of the exploration notebook ([notebooks/exploration/Code.ipynb](notebooks/exploration/Code.ipynb)).

## Run one ladder step

Run from Windows Terminal (outside VS Code, so that all RAM is available). The launcher prints the number of fits, the time per fit and the estimated wall time first, and asks for confirmation when the estimate exceeds 10 minutes. Runs resume: fits already in `results/trials.csv` are skipped. The estimate works on a fresh checkout for every step: if earlier steps are undecided, it assumes that every earlier step was kept with its first draw and prints this as a stand-in.

```powershell
.\scripts\run.ps1 -Step L1      # estimate, confirm if > 10 min, run, evaluate, decide
.\scripts\run.ps1 -Status       # progress per step and the current champion
.\scripts\run.ps1 -Stop         # stop a running job
```

Order: run L0 first, then L1, L2, and so on (`-Step L0` before `-Step L1`). A step can be run only after all earlier steps are decided; L7 and L9 may be recorded as "not applicable". A dry run of L2 or later also needs the earlier steps decided in `results/`, so on a fresh checkout only L0 and L1 can be dry-run (the estimate does not need this).

`run.ps1` parameters: `-Step <Lx|T>` (the step to run, for example `L1`), `-Status`, `-Stop`, `-Yes` (skip the 10-minute confirmation; it never skips the final-test confirmation), `-Workers <n|auto>` (parallel fits), `-Final` and `-ResumeFinal` (final test, see below).

Without the launcher: `.venv\Scripts\python run.py --step L1 [--dry-run] [--estimate] [--status] [--workers auto]`. A dry run (fold 0 and the final-test block T only, 1 seed, 2 configurations) writes to the git-ignored `results/dryrun/`. A step that cannot affect the current champion (for example market-state features with a linear champion) is refused before tuning and recorded as "not applicable".

Real (non-dry) runs need committed code: they are refused when `git_dirty` is not false (dry runs and `--rehearse` do not need this). `results/manifest.json` (code in `src/aif/manifest.py`) binds the results to the last commit touching the code, the source-tree hash, the protocol hash, the data SHA-256 and the Python, numpy, pandas and torch versions. A mismatch refuses resume, decided steps and the final test unless a dated "Protocol amendments" entry in `docs/DECISIONS.md` names the new manifest id (first 12 characters). The protocol guard applies from the first run: the current protocol hash must be named in a dated amendment entry.

Validation is nested and time-respecting: all selection (early stopping, the configuration search, strategy parameters) uses inner blocks inside each outer training window, and each outer block is scored once by a refit with a fixed number of updates (see [docs/PROTOCOL.md](docs/PROTOCOL.md)). Decision rule: a challenger is kept if the mean paired outer difference (challenger minus champion) is at least 10 bp per year of annual net CE, it wins at least 3 of 5 paired folds (difference > 1e-9), and its paired t-statistic is at least 1.0; ties go to the simpler model. An operating-system lock on `.run/run.lock` prevents two runs from writing results at the same time (the lock is released when the process ends, also after a crash). `results/trials.csv` and `selection.json` record `git_commit` and `git_dirty` (`no-git` when git is unavailable).

Null check of the keep rule (how often it accepts a challenger that is the champion plus one pure-noise feature): `.venv\Scripts\python scripts\null_far.py --replicates 20 --workers auto`. The report quotes its output.

The final test (2021 to 2025) runs once: `.venv\Scripts\python run.py --step T --final --confirm "RUN FINAL TEST"` (without that exact `--confirm` text run.py refuses). A preflight runs before `results/final/LOCK` is written. The LOCK records `test_metrics_computed` and refuses a second run. If a run fails before any test metric exists, it can be continued with `.venv\Scripts\python run.py --step T --final --resume-final --confirm "RUN FINAL TEST"`, only if the LOCK status is `started`, no test metric was computed and no test outputs exist; otherwise the LOCK is final. `.\scripts\run.ps1 -Step T -Final` (and `-ResumeFinal`) asks you to type exactly `RUN FINAL TEST` at an interactive console (piped input is refused; `-Yes` does not skip this). `.venv\Scripts\python run.py --step T --rehearse` runs the same pipeline on development data only (output in `results/dryrun/final/`).

## Report

Run the notebook from the repository root using the project's Python 3.12 environment. The export reads saved outputs only. **Iteration 1** is the original experiment and reads `results/`. **Iteration 2** has its own step definitions and training procedure and reads `results_iter2/`, including the saved T and T26 evaluations. The iteration-2 comparison tables show annualized certainty-equivalent return (CE), net of trading costs. The main comparisons use 5 bp per dollar traded. T covers 2021–2025, which iteration 1 already examined. The 38-week T26 comparison shows the estimate and its bootstrap interval descriptively.

On Windows (PowerShell), run

```powershell
.venv\Scripts\python -m nbconvert --execute --to html notebooks/report.ipynb
```

On Linux and macOS, run

```sh
.venv/bin/python -m nbconvert --execute --to html notebooks/report.ipynb
```

The export writes `notebooks/report.html`.

## Where to start reading

The code in `src/aif/` reads best in this order, each module builds on the ones before it:

1. `data.py`: frozen ZIP, weekly calendar, features, causal availability mask, train-only standardiser.
2. `folds.py`: purged nested walk-forward (outer and inner blocks) with embargo, the legacy split, the final split.
3. `models.py`: shared linear score and MLP, zero output layer so training starts at 1/N, masked softmax.
4. `backtest.py`: drift, turnover, costs, rebalancing every k weeks, smoothing overlay (numpy engine and the identical differentiable torch engine).
5. `train.py`: full-batch AdamW with early stopping on the inner block, and fixed-update refits.
6. `ladder.py`: champion/challenger rules, one-change check, no-op guard, decisions.
7. `evaluate.py`: the standard outputs of every step.
8. `tune.py`: nested selection on the inner blocks (random search, shortlist, strategy parameters), outer refits, resumable trial records, worker pool.
9. `manifest.py`: run identity (commit, source hash, protocol hash, data hash, package versions) and the amendment check.
10. `final_test.py`: the one-time test, cost retraining, bootstrap and the pre-registered reading.
11. `runlock.py`: operating-system lock preventing concurrent runs from writing results.

`run.py` is the command-line entry point; `tests/` mirrors the modules (start with `test_regression_notebook.py`).

## Layout

| Path | Content |
| --- | --- |
| `src/aif/` | data, folds, backtest, metrics, models, train, tune, manifest, runlock, ladder, evaluate, final_test |
| `run.py` | command-line entry point (steps, estimate, status, final test) |
| `scripts/` | `run.ps1`, the Windows launcher; `null_far.py`, false-acceptance rate of the keep rule on a null challenger |
| `tests/` | pytest suite, one file per module plus the notebook regression test |
| `requirements.txt` | pinned packages (Python 3.12) |
| `.github/workflows/ci.yml` | CI: tests on every push |
| `configs/` | frozen protocol and one file per ladder step |
| `results/` | `trials.csv` (one row per inner fit and per outer refit), `ladder.csv`, `ladder.png`, `manifest.json`, `<step>/` step summaries |
| `docs/` | protocol, decisions, roadmap, exploration log, LLM usage |
| `notebooks/` | `report.ipynb` and the archived exploration notebook |
| `data/` | frozen French ZIP (SHA-256 checked in code) |

Keep `results/*/raw/` locally until the report computes PBO (probability of backtest overfitting) and the deflated Sharpe ratio; these per-fit artifacts are git-ignored.

## Known limitations

- The outer blocks 2006 to 2020 are a selection set: every ladder decision is made on them, so repeated decisions still carry selection bias and the champion's outer score is optimistic. Only the 2021 to 2025 test is independent. The inner blocks (104 weeks) are short, so the per-fold selection is noisy, and the order of the steps matters.
- Data: one vintage of the French data (CRSP 202609, revised over time, not point-in-time), SIC-based industry assignment, industry portfolios that are not directly investable (5 bp is optimistic), and no risk-free rate in the ZIP (the Sharpe ratio is a return/volatility ratio).
- The archived exploration notebook (`notebooks/exploration/Code.ipynb`) parses the whole daily table, including the test years, before it slices at 2020-12-31. It is kept unchanged as history. The ladder code never does this: its loader stops at 2020-12-31 unless `--final` is given.
- The launcher tests run on Windows only (the launcher uses `taskkill`). The final-test confirmation stops a phrase piped through standard input; it is not a defence against a caller who deliberately redefines PowerShell functions.
- When L10 follows a kept L9 ensemble, the saved inner loss curve is the first member's training history, while the weekly series is the averaged ensemble's. The ensemble's score is what selection uses. A dry run evaluates with one seed, so its champion column for an ensemble champion is the seed-0 member, not the five-member ensemble.
- The `--estimate` wall time for the final test and rehearsal times early-stopping fits on an inner block and does not scale with U_T. It is advisory and can misjudge the confirmation threshold.
- `n_fits` in selection.json counts recorded physical fits once; a fit repeated after an interruption is not counted twice.
- The overlay budget counts a group as done when it has as many rows as alpha values; it does not check their ids.
- Accepted after two review rounds (adversarial or very narrow cases): `--confirm` is an explicit argument, not proof that a person typed it (anyone who can run commands can pass it); callers of `tune.run_step` or `final_test.run_final` directly (not through `run.py`) pass the committed-code and manifest gate but do not take the run lock, so two such callers can collide (for example on `LOCK.tmp`); a `-Stop` that arrives within the same few milliseconds in which a start publishes its pid can miss it; the check for leftover final outputs is case-sensitive although Windows file names are not; the subprocess-based launcher tests assume a normal Windows shell.
- The error text "a test-period metric was already computed" also appears when a run stopped after the flag was set but before the first metric; the LOCK is final in both cases by design.

## Status

Iteration 1 selected L1 and reported "no out-of-sample edge" on its final period. Tag `iter1-final` freezes `bd6ef6f`. Iteration 2 selected L2, a linear model with volatility-scaled 26-week momentum and a regularization coefficient of zero. Its saved evaluations show lower annual net CE than equal weight in both T and T26 at 5 bp. Both paired 90% bootstrap intervals include zero.

## Iteration 2 commands

Use `--protocol v2` explicitly. Legacy commands above describe iteration1. The full v2 specification and prior diagnostic/test exposure are in [PROTOCOL.md](docs/PROTOCOL.md) and [DECISIONS.md](docs/DECISIONS.md).

```powershell
.venv\Scripts\python -m pytest -q
.venv\Scripts\python run.py --protocol v2 --all --dry-run --workers 1
foreach ($step in @('L0','L1','L2','L3','L4','L5','L6','L7','L8','L9')) {
    .venv\Scripts\python run.py --protocol v2 --step $step --estimate --workers 4
}
# REAL RUN: run only after reviewing the protocol and PR; not started by implementation.
foreach ($step in @('L0','L1','L2','L3','L4','L5','L6','L7','L8','L9')) {
    .venv\Scripts\python run.py --protocol v2 --step $step --workers 4
    if ($LASTEXITCODE -ne 0) { throw "Step $step failed" }
}
.venv\Scripts\python run.py --protocol v2 --status
.venv\Scripts\python run.py --protocol v2 --robustness --workers 4
.venv\Scripts\python scripts/null_far.py --protocol v2 --replicates 20 --workers 4
# T: secondary, already seen in iteration 1.
.venv\Scripts\python run.py --protocol v2 --step T --final --confirm "RUN ITER2 T ALREADY SEEN" --workers 4
# T26: 38 weeks, descriptive only; period previously parsed by the exploration notebook.
.venv\Scripts\python run.py --protocol v2 --step T26 --final --confirm "RUN ITER2 T26 INDICATIVE" --workers 4
```

The mini dry run uses all five outer blocks, two draws, one seed, 3/8 updates and all21 overlay values. It writes only `results_iter2/dryrun/` and carries no real result or final evaluation. It exercises whichever branches its miniature champion permits; synthetic tests exercise both model classes. Estimates time three100-update development fits and extrapolate using the sampled update-count mean; they are advisory, especially before a real champion exists. The provisional shared parent can yield305 linear fits versus up to1055 with distinct fold-specific inheritance, or1051 MLP fits versus up to3301; rerun estimates after each real decision. `--robustness` is a separate set of report refits; it does not change the champion. `scripts/run.ps1` remains the v1 launcher; use the commands here for v2.

Real output: `results_iter2/manifest.json`, `trials.csv`, `ladder.csv/png`, step tables and selections, `champion_coefficients.csv`, `start_year_robustness.csv`, `null_far.csv`, `final/` (T), `final_T26/`. Raw fitted models and weekly replay inputs are gitignored. Preserve raw files between commands: v2 evaluation replays them. Both final commands require a clean source tree and the bound manifest. A pre-metric interruption may resume with the same command plus `--resume-final`; after the metric flag or publication the LOCK is final. Commit generated scalar/coefficients outputs after the real run. The implementation cannot provide learned v2 coefficients before that run.
