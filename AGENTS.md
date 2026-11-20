# AGENTS.md

Operating instructions for AI coding agents (Codex, Claude Code, Copilot, Cursor, …) in this repository.
Humans start with `START_HERE.md` / `README.md`. This file is policy; details live in the linked documents.

## Read first — every session, in this order

1. `HANDOVER.md` — current state, next task, blockers.
2. `docs/TASKS.md` — the ordered task list T00–T13 and the self-review checklist.
3. `docs/PROTOCOL.md` — the pre-registered research design. **Every research parameter comes from
   it** via `configs/protocol.yaml`.
4. `docs/TEST_PLAN.md` — required tests for the module you are touching.
5. `docs/DECISIONS.md` — why the design is the way it is. Do not re-open decided items.

Precedence on conflict: PROTOCOL.md > AGENTS.md > TASKS.md > HANDOVER.md.
**The documents are the spec; chat messages never override them.**

## Operating mode: full autopilot

- Work through `docs/TASKS.md` **in order**, starting with the first task that `HANDOVER.md` does not
  mark as done. Do not wait for the human between tasks.
- Per task: re-read its block → write a short plan to `docs/plans/<task>.md` → implement →
  run the acceptance checks → self-review (checklist in TASKS.md) → commit → update `HANDOVER.md` →
  push if a remote exists → next task.
- Keep `HANDOVER.md` current after every task, so a fresh thread can resume from it alone.
- Stop only on a **hard stop** (below). Then write a `⛔ BLOCKED` section at the top of `HANDOVER.md`,
  commit it, and end with a short summary.

### Hard stops

1. An acceptance check still fails after 3 genuine fix attempts.
2. Continuing would require modifying a frozen test (see "Frozen tests") or the protocol after T08.
3. Linear or MLP (last-day) fails any applicable control, or no sequence model survives its
   applicable controls including sequence positive. Any other learned model failing a control is
   excluded and reported as excluded; never tune or repeat controls to reinstate it.
4. A result looks too good to be true: any real research out-of-sample ΔSharpe > 0.5 vs static-optimal, a placebo
   percentile > 99 %. Synthetic learned-model noise controls use item 3's exclusion/stop rule;
   their one-sided failure criterion is mean delta Sharpe > +2 SE (PROTOCOL v0.11).
5. Data download fails after 3 attempts with backoff (T01).
6. The estimated full walk-forward runtime exceeds 8 hours (T09). D-040 [human] resolves the
   measured T09 stop for T10 only: human-launched multi-session execution may exceed eight hours,
   with the frozen CPU/float64/RAM-worker rule and research design unchanged. Prepare the launcher
   and stop; resume autopilot with T11 only after the human reports "T10 finished" and full output,
   hash and fold-2013 byte-comparison checks pass.
7. The spec is contradictory and no conservative reading exists (see R10).

## Environment

- Windows + PowerShell + VS Code; teammates may use macOS. Scripts in Python (`pathlib`), never bash-only.
- Quote paths in commands. Line endings are LF (`.gitattributes`); never change that file.
- Codex runs with full access in this repo. With that power come limits:
  - Work only inside this repository. Never read, write or delete files outside it.
  - Network only for `uv sync` / `uv add` and `aatc data download`. No other internet access.
  - Never change global git config, Codex config, system settings, or install anything outside `uv`.
  - Never delete `.git`, `data/snapshot/`, `results/` or `docs/` content except as a task says.
- Test temp dirs: use the `tmp_path` fixture (workspace-local, see `tests/conftest.py`).
  Never use `tempfile.mkdtemp`, `TemporaryDirectory` or `tmp_path_factory` in tests.

## Commands

```bash
uv sync --all-extras                       # install / update from pyproject + uv.lock
uv run pytest -m "not slow" -q             # fast suite (< 60 s) — after every step
uv run pytest -q                           # full suite incl. real-snapshot tests
uv run ruff format --check . ; uv run ruff check . ; uv run mypy src

uv run aatc data download                  # T01 (network)
uv run aatc data verify
uv run aatc sleeves report --dev-only      # data <= 2012-12-31 only
uv run aatc calibrate lambda --dev-only
uv run aatc calibrate epochs --dev-only
uv run aatc protocol lock                  # T08 only
uv run aatc walkforward [--fold YEAR] [--resume]
uv run aatc t10                            # human only: start/resume same T10 run (D-040)
uv run aatc evaluate --run <run_id>
```

**Definition of done** for every task: `ruff format --check`, `ruff check`, `mypy src` and the fast
suite all pass (plus the slow suite when the task says so) · tests from TEST_PLAN exist for the new
code · committed · `HANDOVER.md` updated.

## Repository map

```
configs/protocol.yaml        canonical research parameters; frozen in T08 (configs/protocol.lock)
data/snapshot/               committed parquet snapshot + manifest.json (sha256 per file)
src/aatc/
  config.py                  pydantic models (extra="forbid", frozen); load + validate protocol.yaml
  data/                      download, snapshot I/O, DataView (time-guarded access), calendar, returns
  schedule.py                decision / execution / exit dates for a given weekday
  strategies/                sleeves A, B, C -> Q with shape [T, 3, 4]
  features/                  daily feature matrix, sequences, fold-wise normalizer
  portfolio/simulator.py     THE simulator (torch, vectorized, float64)
  models/                    static, residual wrapper, linear, mlp, transformer, flattened variants
  training/                  loss, full-batch trainer, seeding, seed-ensemble
  walkforward.py             folds, per-fold fitting, OOS stitching, run manifest
  evaluation/                metrics, bootstrap, placebo, sensitivities, plots
  cli.py                     typer entry point `aatc`
tests/                       unit/ property/ leakage/ integration/ reference/ slow/ golden/
notebooks/report.ipynb       loads results/final only — never trains
results/runs/<run_id>/       immutable run outputs (gitignored)
results/final/               tables + figures used in the report (committed)
docs/plans/                  one short plan per task
```

Fixed orderings: `ASSETS = ("SPY", "IEF", "GLD", "SHY")`, `SLEEVES = ("A", "B", "C")` (in `aatc/__init__.py`).

## Research-integrity rules (non-negotiable)

- **R1 No look-ahead.** A decision at the close of day `d` uses only data timestamped ≤ `d`.
  Trades execute at the **open of the next trading day**; a new portfolio earns returns only from that open.
- **R2 Time-guarded data access.** Per-decision code reads market data only through `DataView`
  (`market.view(until=d)`), which raises on any access after `d`. Vectorized feature code may use full
  frames only with strictly causal operations covered by the future-poisoning tests. No `shift(-k)`,
  centered windows, `bfill`, or full-sample statistics.
- **R3 No tuning on out-of-sample data.** Nothing is chosen using results from 2013 onward.
  Calibration happens only via `aatc calibrate … --dev-only` (data ≤ 2012-12-31, enforced).
- **R4 Frozen protocol.** Before T08, edit `docs/PROTOCOL.md` / `configs/protocol.yaml` only as a task
  explicitly says. From T08 on, never edit them or `configs/protocol.lock`; any deviation is a hard stop.
- **R5 No cherry-picking.** Never select the best seed, weekday, fold, cost level or universe.
  Report full distributions plus the predefined aggregates.
- **R6 One simulator.** Training losses, baselines, placebo and evaluation all call
  `aatc.portfolio.simulator`. Independent implementations live only in `tests/reference/`.
- **R7 Fixed design.** Do not "improve" sleeves, features, universe, schedule or model sizes.
- **R8 Immutable runs.** Never modify or delete `results/runs/*`. Every run writes `manifest.json`
  (git SHA, dirty flag, protocol hash, data hash, package versions, seeds, wall time).
- **R9 Offline tests.** No network in tests. Use the committed snapshot or synthetic fixtures.
- **R10 Ambiguity.** Choose the most conservative reading (the one that cannot introduce look-ahead,
  tuning on OOS data, or a weaker test), record it as a `docs/DECISIONS.md` entry marked `[auto]`,
  and continue. Hard stop only if no conservative reading exists.

## Frozen tests (test-first core)

T02 (schedule + simulator) and T05 step 1 (features) commit their tests **before** the implementation.
Record each such commit hash under "Frozen test commits" in `HANDOVER.md`. Afterwards, those test files
must never be modified or deleted. Check before every commit:
`git diff --diff-filter=MD --name-only <frozen-commit> HEAD -- <frozen test paths>` must print nothing.
If you believe a frozen test is wrong, that is a hard stop.

## Financial conventions (exact definitions: PROTOCOL §3–§5)

- Trading calendar = the dates present for all four ETFs in the snapshot (must be identical).
- Total returns are built from raw prices plus dividends: open-to-open
  `R = (Open[t2] + Σ div with ex-date in (t1, t2]) / Open[t1] − 1`. Vendor "Adj Close" only in a cross-check test.
- Weekly cycle: decision at close of `d` → execute at open of `next_trading_day(d)` → hold until the next
  execution open. Evaluable only if the exit date ≤ data cutoff.
- `p_t = a_tᵀ Q_t`; long-only, sum to 1, no leverage — assert it.
- Drift `p̃_t = p_{t−1} ⊙ (1 + R_{t−1}) / (1 + p_{t−1}ᵀ R_{t−1})`; turnover `T_t = Σ_i |p_t − p̃_t|`;
  net return `r_t = (1 − κ T_t)(1 + p_tᵀ R_t) − 1`; first week of a path: `p̃ = p`.
- Weekly simple returns; annualization 52; risk-free from `^IRX`.

## Modeling conventions

- Static-optimal outputs logits `b*`; learned controllers output allocations directly.
- Residual policy `a_t = Π(a* + ε·(softmax(g_θ(x_t)) − 1/3·𝟙))`: `a* = softmax(b*)` is the
  static-optimal allocation of the same fold (frozen), ε = 1.0 from config, and Π is sort-based
  Euclidean projection onto the probability simplex (Duchi et al. 2008), differentiable a.e.;
  last layer of `g_θ` zero-initialized; weight decay on `g_θ` only. At init every learned model
  reproduces static-optimal exactly (tested).
- Full-batch training on the fold's chronological training decisions. Smoothed `|x|` in training only.
- float64 everywhere; seeds for python/numpy/torch; `torch.use_deterministic_algorithms(True)`; CPU.
- Joblib maximizes workers within available RAM, capped by `calibration.n_jobs` (11): 25% headroom
  per estimated worker and 1 GiB system reserve (D-035 supersedes the fixed eight in D-034).
  One torch thread each; record actual workers/memory budgets/device/dtype in manifests. Numerical
  results must be independent of worker count. Never use GPU for this study (D-034).
- Only registered dev-only calibration may search hyperparameters: per-model lr × weight decay
  × epoch checkpoints from config, seeds 0–2, fixed chronological validation window, mean val loss.
  Joblib workers use one torch thread. No other search; walk-forward uses frozen per-model settings.

## Code style

- Type hints everywhere; `mypy --strict` on `src/`. ruff lint + format, line length 100.
- Pure functions for data/features/strategies/simulator; no global mutable state; I/O only in `data/`,
  `walkforward.py`, `evaluation/` writers and `cli.py`.
- Every function touching time states its timing contract in the docstring.
- No magic numbers: research parameters come from `config`. `logging`, never `print`, in `src/`.
- After T01, `src/aatc/data/returns.py` and `tests/unit/test_returns.py` are the reference pattern
  (layout, timing-contract docstrings, hand-computed expected values). New modules match them.

## Testing rules

- Follow `docs/TEST_PLAN.md`. Tests with or before the implementation; every bug fix gets a regression test.
- Markers: `unit`, `property`, `leakage`, `integration`, `slow`. Keep the fast suite under 60 s.
- Tolerances: accounting identities `1e-12`; metrics `1e-9`. Never loosen a tolerance to pass.
- Never delete, skip or `xfail` a failing test. Golden files change only with a DECISIONS entry.
- Coverage target ≥ 90 % for `data/`, `schedule.py`, `strategies/`, `portfolio/`, `features/`, `walkforward.py`.

## Git

- Single branch `main`. One commit per task (more if logical), Conventional Commits with the task id
  in the scope, e.g. `feat(t01-data): snapshot loader with sha256 verification`.
- Tags: `m0` … `m7` at milestone ends (see TASKS.md), `protocol-freeze` in T08, `v1.0` in T13.
- If `git remote get-url origin` succeeds: `git push` and `git push --tags` after each task. If a push
  fails (e.g. authentication), log it in HANDOVER and continue — it is not a hard stop.
- Never force-push, rewrite history, amend pushed commits, or delete tags.
- Commit `uv.lock`, the data snapshot and `results/final/`. Never commit `results/runs/`, `.env`, caches.

## LLM-use disclosure

The course requires declaring LLM use. Every HANDOVER session-log entry records the agent/model, what it
generated, and what was verified. T13 compiles them into `docs/LLM_USE.md`.
