# Study 5 implementation plan (interfaces for the parallel tasks)

**Historical implementation plan.** The registered evaluation is complete. Current
results and limitations are in [RESULTS](RESULTS.md), with exploratory work in
[POSTHOC](POSTHOC.md). Commands and future-tense tasks below record the earlier
development plan; they are not authorization to resume training or tune on the
opened test. Locked protocols are freeze-time snapshots; see [STATUS](STATUS.md).

Not part of the frozen protocol (`PROTOCOL.md` + `configs/study5.yaml` are). This file fixes module boundaries so that
independent tasks can be written in parallel and merged. Everything lives in NEW files: `src/aatc/study5/`, `tests/study5/`,
`scripts/run_study5.ps1`, `scripts/study5_runtime.py`. Never edit a module listed in `docs/study2/freeze.json`
(all of `src/aatc/*.py` today, `pyproject.toml`, `uv.lock`, `scripts/t10_runtime.py`, `scripts/run_study2.ps1`).

## Rules for every module
- float64 CPU torch/numpy, one thread per worker, deterministic algorithms, seeds for python/numpy/torch.
- No research literal in `src/aatc/study5/*.py` other than `config.py`: the test `tests/test_protocol_lock.py` rejects bare
  `126`, `63`, `0.60`, `5e-4` even in comments. Parameters come from `StudyConfig` (below) or function arguments.
- Every function that touches time states its timing contract in the docstring (R1/R2). No `shift(-k)`, centered windows,
  `bfill`, or full-sample statistics.
- `logging`, not `print`. Type hints; `mypy --strict` on `src/`. Ruff line length 100.
- Tests in `tests/study5/`, markers `unit` / `leakage` / `integration`; `tmp_path` fixture only; offline; fast (< 30 s per file).

## Modules and signatures

`config.py` (the only file allowed to hold research literals; none expected)
- `class StudyConfig(FrozenModel)`: pydantic model of `configs/study5.yaml` (`extra="forbid"`, frozen), one nested model per
  section; `load_config(path="configs/study5.yaml") -> StudyConfig`; `config_sha256(path) -> str`;
  `check_lock(config_path, protocol_path, lock_path) -> None` (raises if the sha256 of PROTOCOL.md + study5.yaml differs from the lock).

`panel.py` (data pipeline; pure functions over DataFrames, I/O only in `load_inputs`)
- `load_inputs(config, root) -> Inputs` (industries, market, macro frames; sha256 checked against the manifests).
- `build_panel(inputs, config) -> Panel`. `Panel` is a frozen dataclass of numpy arrays, T = decision weeks, N = 49:
  `decision_day:int[T]`, `exec_day:int[T]`, `exit_day:int[T]` (positions in the trading calendar), `decision_date: datetime64[T]`,
  `year:int[T]`, `n_days:int[T]` (days in the holding window), `industries: tuple[str, ...]`,
  `active: bool[T,N]` (from data <= decision day only), `ret: float64[T,N]` (holding-window return, 0 where inactive or missing),
  `missing_count:int[T]`, `rf: float64[T]`, `mkt: float64[T]`, `x_asset: float64[T,N,7]` (rank-scaled to [-0.5,0.5], 0 inactive),
  `x_market_raw: float64[T,2]`, `x_macro_raw: float64[T,3]` (lagged), `har_raw: float64[T,N,3]` (log of 1/5/22-day mean squared
  return, floored), `rv: float64[T,N]` (realised weekly variance, floored, scaled by 5/n_days), `rv_scale`, `macro_month: int[T]`.
- `build_panel_from_frames(industries_df, market_df, macro_df, config) -> Panel` is the same function without I/O (used by tests
  and by the synthetic controls).
- Features follow PROTOCOL section 5 exactly; the future-poisoning test must show that replacing all data after a cutoff by random
  numbers or NaN leaves every row with `decision_day <= cutoff` bit-identical.

`folds.py`
- `allowed_rows(panel, first_decision_row: int, embargo_days: int, size_weeks: int | None) -> np.ndarray[int]`: training rows whose
  `exit_day` is before `decision_day[first_decision_row] - embargo_days`; `size_weeks` keeps the last `size_weeks` of them.
- `fold_plan(panel, config, phase) -> list[Fold]` with `Fold(year, train_rows, eval_rows)` for phase in {"tuning", "pretest", "test"}.
- `FoldStats` (fit on training rows: mean/sd of market, macro, HAR terms, regime medians), `fit_stats(panel, rows)`.
- `alloc_inputs(panel, rows, stats, variant) -> torch.Tensor[len(rows), N, F]` (F = 12; 13 for M3) and
  `forecaster_inputs(panel, rows, stats) -> Tensor[len(rows), N, 15]`; `mask(panel, rows) -> Tensor[len(rows), N] bool`.

`simulator.py`
- `get_simulator(n_assets) -> Callable`: the ORIGINAL `aatc.portfolio.simulator.simulate` rebound to `n_assets` through
  `aatc.study2.accounting.engine(n_assets, 1)[1]` (R6; no copy of the formulas). Signature of the bound function:
  `simulate(p[T,N], R[T,N], kappa, smooth_eps=None) -> SimResult` (net_returns, gross_returns, turnover, costs,
  pre_trade_weights, wealth); zero weights allowed for inactive assets, R must be finite. Test against `tests/reference/loop_simulator.py`.

`losses.py`
- `mean_variance(net, lam) `, `neg_sharpe(net, rf, eps)`, `turnover_penalised(net, turnover, lam, gamma)`, `qlike(rv, h, floor)`,
  `bce_logits(...)`; all return scalars from SimResult / tensors.

`models.py`
- `PooledMLP(in_dim, hidden, dropout)` with zero-initialised last layer; `softmax_allocation(scores, mask, epsilon)`;
  `Allocator(kind)` for `A1, M1, M2, M3, M4, M5a, M5b` exposing `weights(x, mask) -> Tensor[T,N]` and `training_loss(x, mask, R, rf)`;
  `StaticLogits(n)` (B2, masked softmax); `ForecasterNet(in_dim, hidden)` with `h_net = h_har * exp(g(z))`.

`trainer.py`
- `fit(model, train_batch, recipe, seed, checkpoints) -> dict[int, StateDict]` full-batch AdamW, clip, checkpoints at the epochs of
  the grid along one trajectory; `Recipe(lr, weight_decay, epochs)`.
- `select_recipe(...)` for the tuning (validation objective = exact-cost `-CEQ` for allocators, QLIKE for the forecaster).

`har.py`
- `fit_har(rows data...) -> HarModel` (pooled OLS, industry intercepts, smearing), `har_forecast(model, har_raw) -> variance`,
  `ewma_forecast(returns, decay, ...)`.

`inference.py` (array-only)
- `percentile_p(draws, direction)`, `paired_delta_bootstrap(r_a, r_b, indices, lam, annualization)`, `slope_statistic(delta_by_year_size,
  log2_years)`, `slope_bootstrap(...)`, `holm(p_values)`, `dm_one_sided(d, lag)` (wraps `aatc.study2.forecast_evaluation.dm_test`),
  `ceq(r)`, `sharpe(r, rf)`.

`units.py` / `runner.py` / `runtime`
- `Unit(run, task, fold, size, seed)`, `plan_units(run, config, panel) -> list[Unit]`, `run_unit(unit, ctx) -> dict[str, ndarray]`;
  outputs `results/study5/runs/<run_id>/units/<task>/<fold>/<size>_s<seed>.npz`, written atomically via
  `aatc.walkforward.RunStore` (staging, fsync, `os.link`), a finished unit is skipped on resume, a fold writes `complete.json`.
- `python -m aatc.study5 <command>`: `tuning`, `controls`, `forecaster`, `walkforward`, `learning_curve` (each `--resume`, `--workers`,
  `--first-fold-only`, `--scratch`), `status`, `evaluate`. Workers: `aatc.execution.choose_workers` with `runtime.worker_peak_mib`.
- `scripts/study5_runtime.py` (supervisor: Job Object kill-on-close, launcher lock, stop event, Ctrl+C) reusing `WindowsJob`, `kernel`,
  `owner_alive` from `scripts/t10_runtime.py`; `scripts/run_study5.ps1 -Run <name> [-Stop] [-Status]` (clean git tree required,
  preflight RAM, sleep inhibition via `SetThreadExecutionState`).

`synthetic.py`, `controls.py`
- `make_panel(kind, seed, config) -> Panel` for `noise` / `planted_alloc` / `planted_var` (PROTOCOL section 10 generator), and the
  control runner that applies the pass/fail rules to A1, F1 and the six variants.

`evaluate.py`
- Assemble paths from unit outputs, compute H1-H3, family M, secondary tables and the figures; write `results/study5/final/*`.

## Work packages (parallel where possible)
1. T0 data and config (Astra, high): `config.py`, `panel.py`, `folds.py` + leakage/lag/compounding/embargo tests.
2. T1 simulator wrapper, losses and inference (Terra, medium): array-only, tested against the loop reference and by hand.
3. T2 HAR and EWMA (Terra, medium): array-only.
4. T3 launcher and runner framework (Terra, medium): generic units, status, stop, resume, supervisor, ps1, tests with synthetic units.
5. After T1 merges: T4 models and trainer (Astra or Terra high); after T0, T2, T4: T5 unit wiring and tuning, T6 evaluation, T7 controls.
Claude Code reviews every task (correctness, timing, leakage, tests) before merging into `egor/continue`.
