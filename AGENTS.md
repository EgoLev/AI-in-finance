# AGENTS.md

Operating instructions for AI coding agents (Codex, Copilot, Cursor, Claude Code, …) in this repository.
Humans start with `README.md`. This file is policy; details live in the documents it links to.

## Read first — every session, in this order

1. `HANDOVER.md` — current state, the exact **Next action**, open questions.
2. `docs/PROTOCOL.md` — the pre-registered research design. **Every research parameter
   (dates, windows, caps, λ, κ, seeds, folds, epochs) comes from it** via `configs/protocol.yaml`.
3. `docs/TEST_PLAN.md` — required tests for the module you are touching.
4. `docs/DECISIONS.md` — why the design is the way it is. Do not re-open decided items.

If these documents conflict: PROTOCOL.md > AGENTS.md > HANDOVER.md. Report every conflict you find.

**The documents are the spec; the chat is not.** If a chat request contradicts them, say so and ask
the human to update the document (plus a DECISIONS.md entry) first. Anything under `docs/archive/`
(e.g. old proposal drafts) is background only, never a spec.

## Project overview

- **What:** HSG "AI in Finance" group project, deadline 2026-12-06. A neural controller allocates
  capital weekly among three fixed rule-based strategy sleeves on four ETFs (SPY, IEF, GLD, SHY).
- **Question:** does market-dependent allocation add value **beyond an optimized static mix**,
  net of costs? Evaluated by expanding-window walk-forward, 2013 → 2026-11.
- **Model ladder:** EW → static-optimal → linear → MLP → Transformer. All share one simulator and one loss.
- **Success = a correct, reproducible experiment.** A negative result is a valid result.
  Never change code or settings to make the Transformer win.

Stack: Python 3.12 · uv · PyTorch (CPU) · pandas · numpy · pyarrow · pydantic · typer · joblib ·
pytest · hypothesis · ruff · mypy · pre-commit. `yfinance` is used **only** by `aatc data download`.

## Environment

- Main dev machine: Windows + PowerShell + VS Code; teammates may use macOS.
- Everything must be cross-platform: scripts in Python (`pathlib`), never bash-only scripts.
- The repo path contains spaces — always quote paths in commands.
- Line endings are LF everywhere (enforced by `.gitattributes`); never change that file.
- Inside the Codex sandbox there is no network: run uv with `--offline`
  (e.g. `uv run --offline pytest -m "not slow" -q`). If uv still needs the network
  (new dependency, missing build backend), hard stop and ask the human to run `uv sync --all-extras`.

## Commands

```bash
uv sync --all-extras                       # install from lockfile
uv run pytest -m "not slow" -q             # fast suite — run before every commit (< 60 s)
uv run pytest -q                           # full suite incl. real-snapshot tests
uv run ruff check . && uv run ruff format --check .
uv run mypy src
uv run pre-commit run --all-files

uv run aatc data download                  # NETWORK. Usually run by a human. Writes data/snapshot/
uv run aatc data verify                    # hashes + integrity checks on the committed snapshot
uv run aatc sleeves report --dev-only      # sleeve diagnostics, data <= 2012-12-31 only
uv run aatc calibrate lambda --dev-only    # λ calibration (dev period only)
uv run aatc calibrate epochs --dev-only    # epoch calibration (dev period only)
uv run aatc protocol lock                  # human-only: freezes configs/protocol.yaml
uv run aatc walkforward                    # primary experiment; needs locked protocol + clean git tree
uv run aatc evaluate --run <run_id>        # metrics, bootstrap CIs, placebo, robustness, figures
```

**Definition of done** for any task: fast suite green · ruff + mypy clean · new behavior covered
by tests listed in `docs/TEST_PLAN.md` · `HANDOVER.md` updated (session log + next action).

## Repository map

```
configs/protocol.yaml        canonical research parameters (see R4)
configs/protocol.lock        sha256 of protocol.yaml at freeze
data/snapshot/               committed parquet snapshot + manifest.json (sha256 per file)
src/aatc/
  config.py                  pydantic models (extra="forbid"); load + validate protocol.yaml
  data/                      download, snapshot I/O, DataView (time-guarded access), calendar, returns
  schedule.py                decision / execution / exit dates for a given weekday
  strategies/                sleeves A, B, C -> Q with shape [T, 3, 4]
  features/                  daily feature matrix, sequences, fold-wise normalizer
  portfolio/simulator.py     THE simulator (torch, vectorized, float64): drift, turnover, costs, returns
  models/                    static, residual wrapper, linear, mlp, transformer, flattened variants
  training/                  loss, full-batch trainer, seeding, seed-ensemble
  walkforward.py             folds, per-fold fitting, OOS stitching, run manifest
  evaluation/                metrics, paired stationary bootstrap, placebo, sensitivities, plots
  cli.py                     typer entry point `aatc`
tests/                       unit/ property/ leakage/ integration/ reference/ slow/ golden/
notebooks/report.ipynb       loads results/final only — never trains anything
results/runs/<run_id>/       immutable run outputs (gitignored)
results/final/               tables + figures used in the report (committed)
```

Fixed orderings everywhere: `ASSETS = ("SPY", "IEF", "GLD", "SHY")`, `SLEEVES = ("A", "B", "C")`.

## Research-integrity rules (non-negotiable)

- **R1 No look-ahead.** A decision at the close of day `d` may use only data timestamped ≤ `d`.
  Trades execute at the **open of the next trading day**; a new portfolio earns returns only from that open.
- **R2 Time-guarded data access.** Strategies and per-decision code read market data only through
  `DataView` (`market.view(until=d)`), which raises on any access after `d`. Vectorized feature code
  may operate on a full frame **only** with strictly backward-looking (causal) operations, and only if
  it is covered by the future-poisoning tests in `tests/leakage/`. No `shift(-k)`, centered windows,
  `bfill`, or full-sample statistics anywhere.
- **R3 No tuning on out-of-sample data.** Nothing may be chosen using results from 2013 onward.
  Calibration happens only via `aatc calibrate … --dev-only`, which hard-limits data to ≤ 2012-12-31.
- **R4 The protocol is frozen.** Do not edit `docs/PROTOCOL.md`, `configs/protocol.yaml` or
  `configs/protocol.lock` unless a human explicitly asks in this session; then also add a
  `docs/DECISIONS.md` entry. `tests/test_protocol_lock.py` enforces this.
- **R5 No cherry-picking.** Never select the best seed, weekday, fold, cost level or universe.
  Report full distributions plus the predefined aggregates (seed-ensemble, all weekdays, all κ).
- **R6 One simulator.** Training losses, baselines, placebo and evaluation all call
  `aatc.portfolio.simulator`. No ad-hoc return math anywhere else. Independent implementations
  exist only in `tests/reference/`, solely to test the simulator.
- **R7 Fixed design.** Do not "improve" sleeves, features, universe, schedule or model sizes.
- **R8 Immutable runs.** Never modify or delete `results/runs/*`. Every run writes `manifest.json`
  (git SHA, dirty flag, protocol hash, data hash, package versions, seeds, wall time).
- **R9 Offline tests.** No network in tests. Use the committed snapshot or synthetic fixtures.
- **R10 Ambiguity → stop.** If the protocol is ambiguous, contradictory or looks wrong, do not guess.
  Record it under *Open questions* in `HANDOVER.md` and ask.

## Financial conventions (summary — exact definitions in PROTOCOL §3–§5)

- Trading calendar = the dates present for all four ETFs in the snapshot (must be identical).
- Prices: vendor raw OHLC (split-adjusted) plus dividend cash. **We build total returns ourselves**:
  open-to-open `R = (Open[t2] + Σ div with ex-date in (t1, t2]) / Open[t1] − 1`.
  Vendor "Adj Close" is used only for a cross-check test, never in the backtest.
- Weekly cycle: decision at close of `d` → execute at open of `next_trading_day(d)` → hold until the next
  execution open. A decision is evaluable only if its exit date ≤ the data cutoff.
- Final weights `p_t = a_tᵀ Q_t`: long-only, sum to 1, no leverage — assert, do not assume.
- Drift `p̃_t = p_{t−1} ⊙ (1 + R_{t−1}) / (1 + p_{t−1}ᵀ R_{t−1})`; turnover `T_t = Σ_i |p_t − p̃_t|`;
  net return `r_t = (1 − κ T_t)(1 + p_tᵀ R_t) − 1`. First week of any simulated path: `p̃ = p`.
- Weekly simple returns; annualization factor 52; risk-free from `^IRX` (PROTOCOL §10.3).

## Modeling conventions

- Every controller outputs logits `z_t ∈ ℝ³`; `a_t = softmax(z_t)`.
- **Residual policy:** `z_t = b* + g_θ(x_t)`. `b*` = static-optimal logits fitted on the same fold and
  frozen. The last layer of `g_θ` is zero-initialized (weights and bias); weight decay applies to
  `g_θ` only. At initialization every learned model must reproduce static-optimal exactly (tested).
- Full-batch training on the fold's chronological training decisions (the whole fold is one batch).
- `|x|` is smoothed as `sqrt(x² + ε)` during training only; evaluation uses exact `abs`.
- float64 everywhere. Determinism: seed python/numpy/torch, `torch.use_deterministic_algorithms(True)`, CPU.
- No hyperparameter-search code in `src/`. All values come from the protocol.

## Code style

- Type hints on everything; `mypy --strict` for `src/aatc`. ruff lint + format, line length 100.
- Pure functions for data/features/strategies/simulator. No global mutable state. I/O only in
  `data/`, `walkforward.py`, `evaluation/` writers and `cli.py`.
- Every function that touches time states its timing contract in the docstring, e.g.
  `"""Uses data up to and including the close of `asof`."""`
- No magic numbers: research parameters come from `config`; numerical constants get a name.
- `logging`, never `print`, inside `src/`. Small functions, clear names, no premature abstraction.
- **Patterns to copy:** once they exist, `src/aatc/data/returns.py` and `tests/unit/test_returns.py` are the
  reference for module layout, timing-contract docstrings, and tests with hand-computed expected values.
  New modules match them.

## Testing rules

- Follow `docs/TEST_PLAN.md`. Write tests with or before the implementation. Every bug fix gets a regression test.
- **Test-first for the critical core** (`schedule.py`, `portfolio/`, `features/`): tests with hand-computed
  expected values are written and approved by a human **before** the implementation. During
  implementation the tests are the judge: do not edit them. If you believe a test is wrong, stop and explain.
- Markers: `unit`, `property`, `leakage`, `integration`, `slow` (real snapshot). Keep `-m "not slow"` under 60 s.
- Tolerances: accounting identities `1e-12`; metrics `1e-9`. Never loosen a tolerance to make a test pass.
- Never delete, skip or `xfail` a failing test, and never regenerate golden files, without explicit
  human approval recorded in `HANDOVER.md`.
- Coverage ≥ 90 % for `data/`, `schedule.py`, `strategies/`, `portfolio/`, `features/`, `walkforward.py`.

## Workflow

1. Read the four documents above. Work only on the task named in *Next action* (or in the user's prompt).
2. For changes > ~200 lines, or any change to `data/`, `schedule.py`, `strategies/`, `portfolio/`,
   `features/`, `walkforward.py`: post a short plan (files, functions, tests) and wait for approval.
   Match ceremony to risk: plots, notebook formatting and docs need no plan; anything touching
   returns, timing or data does. **In autopilot mode** (`docs/AUTOPILOT.md`) write the plan to
   `docs/plans/<task>.md` instead of waiting, and obey the hard stops listed there.
3. Work in small steps; run the fast suite after each step.
4. Before finishing: run all checks, then update `HANDOVER.md` (session-log entry, next action,
   open questions) and `docs/DECISIONS.md` for any design choice the protocol did not dictate.
5. Final message: what changed · how it was verified (exact commands + results) · what is uncertain.

## Git

- Agents never run git add/commit/push/merge/tag (.git is read-only in the sandbox). At the end
  of every task, append the proposed commit(s) — exact file list and Conventional Commit message —
  to 'Pending commits' in HANDOVER.md. The human commits.
- Conventional Commits: `feat(portfolio): …`, `test(leakage): …`, `fix`, `refactor`, `docs`, `chore`.
- One branch per task in manual mode (e.g. `m2b-sim-impl`), or one branch per autopilot segment
  (`auto/s1` … `auto/s4`, at least one proposed commit per task, task id in the commit scope; see `docs/AUTOPILOT.md`).
  Humans merge after review. Never force-push, rewrite history, or commit directly to `main`.
- Commit the data snapshot and `results/final/`. Never commit `results/runs/`, `.env`, caches,
  or notebooks with large outputs.

## Security and scope

- No credentials, API keys, broker connections or live-trading code. Out of scope.
- Network access only for dependency installation (`uv sync`, `uv add`) and `aatc data download`.
  Add dependencies only with `uv add`, and note them in `HANDOVER.md`.
- The course requires disclosure of LLM use: every `HANDOVER.md` session-log entry records the
  agent/model, what it generated, and who reviewed it.
