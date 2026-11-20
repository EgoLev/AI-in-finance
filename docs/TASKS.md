# Tasks T00–T13 (execute in order)

The agent executes these tasks one after another without waiting for the human (AGENTS.md
"Operating mode"). Each task lists what to read, what to build, and the acceptance checks.
"Checks" always means: `uv run ruff format --check .`, `uv run ruff check .`, `uv run mypy src`,
`uv run pytest -m "not slow" -q` — all passing.

## Self-review checklist (run on your own diff before every commit)

1. R1–R10 (AGENTS.md): look-ahead, DataView bypass, post-2012 data in dev paths, protocol edits,
   cherry-picking, a second return calculation, run mutation, network in tests.
2. Timing: decision vs execution vs exit off-by-one; dividends at interval boundaries; `shift()`
   direction; rolling windows that include a future row.
3. Tests: everything TEST_PLAN requires for the touched modules exists and checks values, not just
   "it runs"; frozen tests untouched (AGENTS.md "Frozen tests").
4. No research number hard-coded outside `config.py`; float64 kept; deterministic.
5. Nothing implemented that the task did not ask for.

---

## T00 — Foundation  · tag `m0`

Pre-made by the kit: `pyproject.toml`, `uv.lock`, `src/aatc/__init__.py`, `tests/conftest.py`
(`tmp_path` override), `tests/test_smoke.py`, `configs/protocol.yaml`, `.gitignore`, `.gitattributes`.
Do not restructure them; extend them.

1. `src/aatc/config.py`: pydantic v2 models mirroring `configs/protocol.yaml` (extra="forbid", frozen,
   tuples for sequences), `load_protocol(path)`, `protocol_sha256(path)` (sha256 of the raw bytes).
2. `src/aatc/data/view.py`: `MarketData` (per-ticker frames + trading calendar) and `DataView` from
   `market.view(until=date)`. Every accessor returns data ≤ `until`; any request beyond raises
   `LookAheadError`; `window(ticker, field, n)` returns the last n rows ending at `until`.
3. `src/aatc/cli.py` (typer): the full command tree from AGENTS.md "Commands". Implement
   `aatc protocol lock` (refuse unless `frozen: true`; then write the sha256 to `configs/protocol.lock`).
   Every other command exits with "not implemented (task Txx)".
4. `tests/conftest.py`: add the `synthetic_market(seed)` fixture and the `poison_after` helper
   (TEST_PLAN §0). Keep the existing `tmp_path` override unchanged.
5. Tests: `tests/unit/test_config.py`, `tests/leakage/test_dataview_guard.py`, `tests/test_protocol_lock.py`
   (TEST_PLAN §3, §11). Use `tmp_path` for any file the tests write.

Accept: checks pass; `uv run aatc --help` shows the command tree.

## T01 — Data  · tag `m1`

Read PROTOCOL §2–§4, TEST_PLAN §1–§2.

1. `aatc data download`: for SPY, IEF, GLD, SHY and ^IRX, `yfinance.Ticker(t).history(start,
   end=cutoff + 1 day, auto_adjust=False, actions=True)`; tz-naive date index; keep Open, High, Low,
   Close, Adj Close, Volume, Dividends, Stock Splits (^IRX: Close). Write `data/snapshot/{ticker}.parquet`
   (`^IRX` → `IRX.parquet`) and `manifest.json` (UTC time, yfinance version, rows, first/last date,
   sha256 per file). Refuse to overwrite without `--force`. Retry 3× with exponential backoff.
2. Snapshot loader verifying hashes → `MarketData`.
3. `data/calendar.py` (identical calendars across ETFs; `next_trading_day`) and `data/returns.py`
   (close-to-close and open-to-open total returns, log versions; vectorized; timing contracts). Make
   `returns.py` + `tests/unit/test_returns.py` exemplary: they are the reference pattern.
4. `aatc data verify`: all checks of TEST_PLAN §1 and the closures of §2; non-zero exit on failure.
5. Tests of TEST_PLAN §1–§2 (unit on synthetic data; slow on the snapshot).
6. **Run** `uv run aatc data download`, then `uv run aatc data verify`, and commit the snapshot.

Accept: checks pass; `uv run pytest -q` (incl. slow) passes; snapshot committed.

## T02 — Schedule + simulator: tests first

Read PROTOCOL §3–§4, §10.2; TEST_PLAN §2–§4; DECISIONS D-008. This task writes the judge, not the code.

1. API stubs raising `NotImplementedError`:
   `schedule.py`: `build_schedule(calendar, weekday)` (decision, execution, exit, evaluable) and
   `holding_period_returns(market, schedule) -> R[T, 4]`;
   `portfolio/simulator.py`: `combine(alloc[T,3], Q[T,3,4]) -> p[T,4]` and
   `simulate(p, R, kappa, smooth_eps=None) -> SimResult(net_returns, gross_returns, turnover, costs,
   pre_trade_weights, wealth)`.
2. Fully implement `tests/reference/loop_simulator.py` (plain loop over weights) and
   `tests/reference/share_simulator.py` (shares + cash, costs paid in cash).
3. All tests of TEST_PLAN §2 (schedule) and §4 (simulator), incl. gap attribution and hypothesis
   differential tests. Handcrafted expected values with the arithmetic written in a comment.
4. Show the new tests fail only with `NotImplementedError` and the two references agree to 1e-12.
5. Commit (`test(t02-sim): …`). Record the commit hash and the list of these test files under
   "Frozen test commits" in HANDOVER.md.

Accept: ruff + mypy pass; references agree; new tests red only because of the stubs.
(The fast suite is allowed to be red **only** for these tests in this task.)

## T03 — Schedule + simulator: implementation  · tag `m2`

Implement `schedule.py` and `portfolio/simulator.py` (torch, float64, fully vectorized, no Python loop
over time) until every T02 test passes. Formulas: AGENTS.md "Financial conventions".
Frozen-test check (AGENTS.md) must print nothing.

Accept: checks pass; differential tests agree to 1e-12.

## T04 — Sleeves, static policies, dev diagnostics, λ calibration  · tag `m3`

Read PROTOCOL §5, §7.1, §8–§9; TEST_PLAN §5; DECISIONS D-003, D-011.

1. `strategies/`: sleeves A, B, C exactly as PROTOCOL §5 (per decision, via DataView); `Q[T,3,4]`.
   Start with the worked examples of §5 as tests.
2. Static policies: EW; passive references (SPY, 60/40 SPY/IEF, risk-matched SPY/SHY per §7.1).
3. `training/loss.py`: `L = -mean(r) + λ·var(r) + γ·mean(T)` using the simulator only.
4. Static-optimal fit (3 logits, Adam lr 0.05, 3,000 full-batch steps, no weight decay).
5. `aatc sleeves report --dev-only` (≤ 2012-12-31, enforced): per-sleeve stats, correlations, holdings
   overlap, fraction of weeks with `q_A == q_B`, weight-over-time plots, dev dispersion across the
   five weekdays for EW and each sleeve → `results/dev/` (committed).
6. `aatc calibrate lambda --dev-only` (PROTOCOL §9) → `results/calibration/lambda.json` (committed).
   Do not edit protocol.yaml.
7. Tests of TEST_PLAN §5, sleeve poisoning tests (§3), dev-only guards, and the automated spot-check
   (TEST_PLAN §13).

Accept: checks + slow suite pass.

## T05 — Features + normalizer (test-first)

Read PROTOCOL §6; TEST_PLAN §3, §6.

Step 1: write only the tests — hand-computed values per feature family on a small synthetic series,
the shadow-return off-by-one test, shapes, normalizer tests, feature/normalizer poisoning tests, and
the canary test. Show they fail for the right reason. Commit (`test(t05-features): …`) and record it
under "Frozen test commits".
Step 2: implement `features/`: 35 causal daily features, sequences [N,60,35], last-day vectors, fold-wise
normalizer (fit ≤ train end, z-score, clip ±5), computed sample start. Frozen-test check must print nothing.

Accept: checks pass; sample start date recorded in HANDOVER.

## T06 — Models, trainer, controls

Read PROTOCOL §7–§8; TEST_PLAN §7–§8; DECISIONS D-004, D-005, D-009.

1. `models/`: allocation-space residual wrapper per PROTOCOL v0.11 (frozen a*, zero last layer); g variants
   linear, mlp, transformer (pre-LN, learned positional embedding, last-token pooling), linear_flat,
   mlp_flat and LSTM — exactly PROTOCOL §7. Log parameter counts. MLP-flat is excluded, retained
   only for its failed sanity check and vertex/projection-Jacobian diagnosis.
2. `training/`: full-batch trainer (AdamW, weight decay on g only, grad clip, fixed epochs, smoothed
   turnover), deterministic seeding, seed-ensemble (mean allocation).
3. Tests of TEST_PLAN §7–§8 (overfit check, both positive controls, negative control) and the training
   poisoning test (§3). Record control results (numbers) in HANDOVER.

A model failing any applicable control is excluded and reported. Hard stop only if Linear or MLP
fails or no sequence model passes its applicable controls including sequence positive. Never retry
to seek admission. Noise fails only for mean delta Sharpe > +2 SE. Record negative noise fitting cost.

## T07 — Epoch calibration  · tag `m4`

`aatc calibrate epochs --dev-only` exactly as PROTOCOL §9 → `results/calibration/epochs.json`
(committed): per eligible model lr {1e-2,1e-3,1e-4} × weight_decay {1e-4,1e-2}, seeds 0–2,
epochs {100,300,1000} as checkpoints of one 1000-epoch trajectory per configuration/seed. Select
mean dev-val loss on the fixed split, never Sharpe. Parallelize configurations with joblib, one
torch thread per worker. Test the dev-only guard and checkpoint-prefix equivalence. Run once;
record the full table. Then run the complete control file once with the selected parameters,
record further exclusions using T06's rule, without trying another configuration to regain admission.

## T08 — Protocol freeze (automated, mechanical)  · tag `protocol-freeze`

The values are fixed by the pre-registered rules of PROTOCOL §9; this task only records them.

1. Require T07's post-calibration controls and exclusion gate first. Copy λ from `lambda.json`,
   per-model lr/weight-decay and epochs from `epochs.json`, and the final pre-freeze exclusions
   into `configs/protocol.yaml`;
   set `version: "1.0"` and `frozen: true`. Change nothing else.
2. `docs/PROTOCOL.md`: set the status line to "FROZEN v1.0" and fill the freeze record
   (date, λ, epochs, "tag protocol-freeze"). Mirror the values in Appendix A.
3. `uv run aatc protocol lock`; run the full suite (`uv run pytest -q`).
4. DECISIONS entry "Protocol frozen" with the values. Commit `chore(t08-protocol): freeze protocol v1.0`,
   tag `protocol-freeze`, push with tags.

From here on R4 applies: no edits to the protocol, ever.

## T09 — Walk-forward implementation

Read PROTOCOL §10.1–§10.2; TEST_PLAN §9, §11.

1. `walkforward.py` + `aatc walkforward`: folds per §10.1; per fold fit normalizer, static-optimal b*,
   every learned model × seed (joblib); store per-fold allocations under
   `results/runs/<run_id>/folds/<year>/`; `--fold YEAR` runs one fold; `--resume <run_id>` runs missing
   folds and, when all exist, stitches every policy (EW, static-optimal, passive, each model per seed
   and seed-ensemble) and simulates the full OOS path once at κ = 5 bp.
2. `run_id = <UTC timestamp>_<short sha>`; `manifest.json` per R8. Refuse to run when the protocol is
   not frozen, the lock hash mismatches, the git tree is dirty, or (on resume) the SHA / protocol hash
   differ from the manifest.
3. `--synthetic` mini run for tests; tests of TEST_PLAN §9, §11; create the golden file once and add a
   DECISIONS entry for it. Compare allocations bit for bit with one and two workers; actual worker
   count, one torch thread per worker, CPU and float64 must appear in every run manifest (D-034).
4. Commit. Then time fold 2013 on real data (in a scratch run_id) and extrapolate the full runtime;
   record the estimate in HANDOVER. Estimate > 8 h is a hard stop.

## T10 — Walk-forward real run  · tag `m5`

Execution amendment D-040 [human]: on a clean tree the human runs `scripts/run_t10.ps1` from plain
PowerShell. Its one `aatc t10` command starts/resumes the same run_id and skips completed jobs;
multiple sessions and more than eight hours are explicitly authorized for T10 only. Resample RAM
each fold under the frozen CPU/float64/one-thread/ceiling-eleven rule. Verify fold-2013 raw seed
allocations against the original scratch run before 2014; then finish all folds and stitching.
The preparation agent tests/commits/pushes the launcher and stops without launching real T10.
After the human writes "T10 finished", verify every fold/model/seed, artifact hashes and the 2013
check; record run_id, wall time and manifest summary in HANDOVER, mark done/tag m5, then T11-T13.

## T11 — Primary evaluation

Read PROTOCOL §1, §10.3–§10.4; TEST_PLAN §10.

`evaluation/` + `aatc evaluate --run <run_id>`: metrics (§10.3, Sharpe with ^IRX, CEQ with frozen λ);
paired stationary bootstrap for ΔSharpe and ΔCEQ (Transformer-ensemble vs static-optimal = primary; all
adjacent ladder pairs; block lengths 4/8/13); placebo null and percentiles (§10.4). Write
`results/final/`: ladder table (CSV + Markdown), CI table, placebo histogram, wealth curves. Tests of
TEST_PLAN §10. Report the primary estimates in neutral language in HANDOVER. For every learned
model report the share of OOS weeks exactly on a simplex vertex. List excluded models with reasons
and unavailable metrics; do not promote a replacement to primary.

## T12 — Robustness and 2022 case study  · tag `m6`

Extend `aatc evaluate`: κ ∈ {2, 10} bp re-simulation from saved allocations; weekday robustness for
non-neural policies (all five weekdays); individual-seed distribution; concentration (top/bottom 5
weeks); exposures; allocation heatmaps; 2022 case study figures (sleeve returns, allocations, any B → A
shift, exposures for Transformer-ensemble vs static-optimal vs linear). All into `results/final/`.

## T13 — Report, reproducibility, final review  · tags `m7`, `v1.0`

1. `notebooks/report.ipynb`, loading `results/final/` only: question, data, sleeves, models, protocol
   and integrity measures, results (ladder, CIs, placebo), robustness, 2022 case study, limitations,
   deviations (from DECISIONS, incl. every `[auto]` entry), reproduction. Execute it headless with
   nbclient (`scripts/run_report.py`) and commit it with outputs. Reference docs/COURSE_CONCEPTS.md
   and explain concepts 1–8 where used, including the recorded pure-noise overfitting cost/exclusions.
2. `README.md`: one-command reproduction from the committed snapshot; results summary.
3. `docs/LLM_USE.md`: compile the LLM-use fields of all HANDOVER session-log entries.
4. Final review: run the self-review checklist over the whole repository; run `uv run pytest -q`; fix
   blockers; list remaining minor findings in HANDOVER.
5. Commit, tag `m7` and `v1.0`, push with tags. Set HANDOVER "Next task" to "none — project complete".
