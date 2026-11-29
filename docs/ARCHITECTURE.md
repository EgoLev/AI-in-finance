# Repository Architecture

This document describes the package layout, end-to-end data and evaluation flow, CLI and
launcher architecture, cryptographic lock/provenance/bundle design, and automated test suite.

The [results inventory](../results/README.md) maps output directories to studies and identifies
local ignored caches and runs.

The main report, [`02_final_report.ipynb`](../02_final_report.ipynb) (rendered as `02_final_report.html`), only reads committed artifacts (`results/final`, `results/study2`, `results/study5/{final,final_pretest,posthoc,bundle}`, `course/regularisation`, `data/`) and imports short code excerpts from `src/aatc`; it never reads the ignored `results/study5/runs`. `tests/integration/test_final_report_notebook.py` executes it from a clean checkout.

STEP 0b (D-126) corrects D-118/D-120 timing, the v2.0 summary label,
attribution and results; adds references, course/status/launch wording and the post-hoc
output inventory; and restructures FINAL with the research question, study and six-step
tables, overfitting and provenance. The claims registry and test exclude references and
citation years.

---

## 1. Package Layout (`src/aatc/`)

```text
src/aatc/
├── __init__.py                 # Package version and Study 1 asset/sleeve constants
├── config.py                   # Study 1 Pydantic protocol schema and SHA-256 lock helper
├── cli.py                      # Study 1 Typer CLI (data, sleeves, calibrate, protocol, evaluate)
├── schedule.py                 # Weekly decision/entry/exit trading calendar
├── execution.py                # RAM-bounded worker-count selection and resource helpers
├── walkforward.py              # Study 1 walk-forward runner, atomic publication, cross-platform lock
├── data/                       # Study 1 snapshot downloader, SHA-256 verification, causal views, returns
├── features/                   # Study 1 daily indicators, fold-fixed normalizer, sequence builder
├── strategies/                 # Study 1 rule-based sleeves (A momentum, B inv-vol, C passive SPY)
├── models/                     # Study 1 residual controllers (Linear, MLP, Transformer, static, simplex)
├── portfolio/
│   └── simulator.py            # Shared float64 exact-cost portfolio simulator (reused across Studies 1, 2, 5)
├── training/                   # Study 1 losses and deterministic AdamW trainer
├── evaluation/                 # Study 1 metrics, stationary bootstrap, primary/robustness/post-hoc tables
├── study2/                     # Frozen Study 2 modules (hash-locked in docs/study2/freeze.json):
│                               #   accounting, artifacts (atomic os.link), authorization, calibration,
│                               #   data, forecast_evaluation (DM/Holm), forecaster, french, inputs,
│                               #   policy, production, risk, risk_control, runner, seal, status, walk, workflow
└── study5/                     # Study 5 pooled 49-industry study + Family L classical ML ladder:
    ├── config.py               # Validated core Study 5 YAML schema + Freeze A/B lock verification
    ├── family_l_config.py      # Validated Family L YAML schema + Freeze L-A/L-B lock verification
    ├── panel.py                # Causal weekly panel builder (French 49 + market + lagged Welch & Goyal macro)
    ├── folds.py                # 252-day embargoed expanding-window folds, fold-fixed standardization, M3/M4 targets
    ├── har.py                  # Pooled HAR-RV OLS with industry intercepts, Duan smearing, and EWMA benchmark
    ├── models.py               # PooledMLP, Allocator (A1, M1–M5b), StaticLogits (B2), ForecasterNet (F1)
    ├── losses.py               # Differentiable CEQ, shrinkage penalty, turnover penalty, neg-Sharpe, QLIKE, BCE
    ├── simulator.py            # Thin wrapper binding Study 1's frozen simulator to 49 industries (R6)
    ├── trainer.py              # Deterministic full-batch float64 AdamW trainer, checkpointing, ensembling
    ├── synthetic.py            # Synthetic positive and pure-noise control panel generator (D-118)
    ├── controls.py             # Core and Family L synthetic control evaluation and verdict publication
    ├── family_l.py             # Ridge (L1), HGBR (L2), RandomForest (L3), fixed rank-tilt allocator, tuning_l/controls_l
    ├── tasks.py                # Unit dispatchers for tuning, tuning_ext, pretest, forecaster, walkforward, learning_curve
    ├── units.py                # Atomic exclusive-link UnitStore (staging -> fsync -> os.link)
    ├── provenance.py           # Run manifest, session telemetry, completion records, and unit-stamp verification
    ├── runner.py               # Resumable parallel joblib worker pool with clean-tree & RAM guards
    ├── runs.py                 # Named run factories and upstream prerequisite gates (controls -> pretest -> test)
    ├── tuning.py               # Deterministic pre-1990 recipe selection (Freeze B) and boundary diagnostics
    ├── inference.py            # Paired stationary bootstrap, within-year learning-curve bootstrap, Holm, DM
    ├── evaluate.py             # Complete evaluation engine (H1–H4, Families S/M/L, hard stops, ladder, ETF check)
    ├── tables.py               # Validated evaluation runner writing atomic CSV/JSON tables and hashed manifests
    ├── bundle.py               # Hashed evaluation bundle exporter, verifier, and offline BundleSource reader
    ├── posthoc.py              # Post-hoc exploratory diagnostics (precision/MDE, risk aversion, seeds, F1/B2/L1)
    └── cli.py                  # Cross-platform Study 5 Typer CLI (run, pretest-receipt, status, stop, bundle-*)
```

---

## 2. End-to-End Study 5 Data & Evaluation Flow

```mermaid
flowchart LR
    Raw["Committed Parquet Data\n(French 49 + Market + Macro + ETFs)\nSHA-256 verified"] --> Panel["panel.py\nCausal weekly panel\n(D_w close -> D_w+1 close)"]
    Panel --> Folds["folds.py\n252-day embargoed folds\nFold-fixed standardization"]
    Folds --> Tune["Pre-1990 Tuning\n(tuning, tuning_ext, tuning_l)\n<= 1989 only"]
    Tune --> Freeze["Freeze B + Freeze L-B\n(study5.lock + study5_family_l.lock)"]
    Freeze --> Controls["Synthetic Controls\n(controls + controls_l)\nverdict.json gates"]
    Controls --> Pretest["Pre-test (1990-1999)\n570 units -> receipt.json"]
    Pretest --> TestRuns["Official Test Runs (2000-2025)\nforecaster (130), walkforward (1352),\nlearning_curve (1040)"]
    TestRuns --> Bundle["bundle.py\nHashed 18.4 MB Bundle\n(results/study5/bundle/)"]
    TestRuns --> Eval["tables.py / evaluate.py\nRegistered Tables + Hashed Manifests\n(results/study5/final* )"]
    Bundle --> Eval
    Bundle --> Posthoc["posthoc.py\nExploratory Diagnostics\n(results/study5/posthoc/)"]
```

Key architectural invariants:
- **Zero look-ahead:** Trailing features strictly use `<= D_w` close; execution enters at `D_w + 1` close; every expanding training fold obeys `exit_day < decision_day[eval_0] - 252`.
- **Single shared simulator (R6):** Study 5 binds directly to Study 1's frozen float64 `aatc.portfolio.simulator.simulate` via `aatc.study5.simulator.get_simulator`.
- **Atomic unit publication:** Every finished unit writes to a hidden `.tmp` file, calls `os.fsync`, and publishes exclusively via `os.link` (`src/aatc/study2/artifacts.py`), guaranteeing interrupted runs never leave partial arrays.

---

## 3. CLI & Launchers (Cross-Platform vs Windows Wrappers)

- **Cross-platform Python CLI (`python -m aatc.study5`, works on Windows, macOS, and Linux):**
  - `run <name>` — run/resume a registered Study 5 stage (`tuning`, `tuning_ext`, `tuning_l`, `controls`, `controls_l`, `pretest`, `forecaster`, `walkforward`, `learning_curve`)
  - `pretest-receipt` — validate pre-test outputs and write `receipt.json`
  - `status <name>` / `stop <name>` — read-only progress inspection and graceful halt
  - `bundle-verify --bundle results/study5/bundle` — verify all 177 bundle file digests, dual locks, control verdicts, pretest receipt, and provenance records
  - `bundle-evaluate --phase {test|pretest} --out <dir>` — rebuild `results/study5/final*` byte-for-byte from the committed bundle without training
- **Post-hoc CLI (`scripts/study5_posthoc.py`):** regenerates exploratory diagnostics in `results/study5/posthoc/` from the committed bundle and panel inputs (with declared training-only HAR/Ridge/B2 refits).
- **Windows PowerShell wrappers (`scripts/run_study5.ps1`, `scripts/study5_runtime.py`, plus historical Study 1/2 wrappers `run_t10.ps1`, `run_study2.ps1`, `t10_runtime.py`, `study2_runtime.py`):** add Windows Job Object process-tree cleanup and `SetThreadExecutionState` sleep inhibition for multi-hour local runs. Not required for bundle verification, re-evaluation, or running the cross-platform CLI on macOS/Linux.

---

## 4. Locks, Provenance & Bundle Design

1. **Dual-lock separation (D-119):**
   - Core Study 5 lock (`configs/study5.lock`): pins `configs/study5.yaml` + `docs/study5/PROTOCOL.md` (Freeze A → Freeze B → D-118 amendment, preserving all 6 historical lock entries and proving `training.tuned` / `training.a1s` stayed unchanged).
   - Family L lock (`configs/study5_family_l.lock`): pins `configs/study5_family_l.yaml` + `docs/study5/PROTOCOL_FAMILY_L.md` (Freeze L-A → Freeze L-B) without altering core hashes or requiring a core controls rerun.
   - Isolated Family L environment (`environments/study5-family-l/pyproject.toml` + `uv.lock`): adds `scikit-learn` while constraining every shared package (`numpy`, `pandas`, `scipy`, `torch`, `pydantic`, `joblib`, etc.) to the exact version in root `uv.lock` (verified by `tests/study5/test_s5_family_l_env.py`), keeping `docs/study2/freeze.json` untouched.
2. **Unit & run provenance:** Every official run records an immutable `manifest.json` (`git_sha`, `dirty`, `scratch`, lock digests, data digests, package versions, env lock hash), per-session `start.json`/`end.json`, `completion.json`, and per-unit `(git_sha, lock_sha256)` stamps. `tables.run_evaluation` validates every consumed run before emitting tables.
3. **Evaluation bundle (`results/study5/bundle/`, 18.4 MB):** Stores ensemble outputs, per-seed return/turnover series, tuning subset, run provenance manifests/completions/unit indexes, and `bundle_manifest.json` (SHA-256 of every file). Allows any clean clone to reproduce all 22 test files and 18 pre-test files byte-for-byte without the gitignored multi-gigabyte `results/study5/runs/` directory.

---

## 5. Test Suite Structure

| Suite | Command | Scope |
|---|---|---|
| **Fast project suite (`815` tests)** | `pytest -m "not slow" -q --no-cov` | All unit, property, leakage, reference, integration, Study 2, and Study 5 tests (hermetic RAM probe + short-hash temp dirs via `tests/conftest.py`, D-121) |
| **Course suite (`13` tests)** | `pytest course/regularisation -q --no-cov` | Matthieu's course regularisation & split tests (separate from `pyproject.toml` `testpaths = ["tests"]` to preserve `docs/study2/freeze.json`) |
| **Preservation & claims guards** | `tests/integration/test_polish_reproduction.py`, `test_final_claims.py`, `tests/study2/test_feasibility_and_preservation.py` | Enforces Study 1 `v1.1` inventory (`docs/release_v1_1.json`), Study 2 evidence preservation (`D-098`–`D-125`), Study 2 `freeze.json`, and 118 automated numeric claim checks (`docs/final_claims.json`) |
| **Slow tests (`56` deselected)** | `pytest -m slow` | Real-snapshot end-to-end checks and heavier synthetic/reproducibility probes |
