# Test Plan

The goal of the suite is to make the three expensive failures **impossible to miss**:
look-ahead leakage, wrong portfolio accounting, and results that come from noise.
A green suite should mean the experiment is trustworthy, not just that the code runs.

Markers: `unit` · `property` (hypothesis) · `leakage` · `integration` (synthetic data) · `slow` (real snapshot).
Fast suite = `pytest -m "not slow"`, under 60 s.

---

## 0. Shared fixtures (`tests/conftest.py`)

- `synthetic_market(seed)`: four assets, ~4 years of trading days, deterministic GBM closes,
  opens with overnight gaps, monthly dividends on two assets, a few weekday holidays (including a
  Friday holiday and a Monday holiday). Same schema as the real snapshot.
- `real_snapshot`: loads `data/snapshot/` (slow tests only; skip with a clear message if missing).
- `tmp_path` (pre-made override in the kit): workspace-local temp dir under `.pytest_tmp/`. Tests must use it
  for files; never `tempfile.mkdtemp`, `TemporaryDirectory` or `tmp_path_factory` (D-017).
- `poison_after(market, t_star, seed)`: copy of the market where every value after `t_star`
  (prices, dividends, IRX) is replaced by random garbage of the same dtype and shape.

## 1. Data integrity — `tests/unit/test_returns.py`, `tests/slow/test_snapshot.py`

| Test | Checks |
|---|---|
| `test_snapshot_hashes` (slow) | sha256 of every parquet equals `manifest.json` |
| `test_schema_and_types` | columns, dtypes, tz-naive sorted unique dates |
| `test_identical_calendars` (slow) | all four ETFs share exactly the same dates |
| `test_ohlc_sanity` | low ≤ open, close ≤ high; prices > 0; dividends ≥ 0 |
| `test_no_splits` (slow) | split column all zero, else fail loudly |
| `test_gld_no_dividends` (slow) | GLD dividend column all zero |
| `test_open_to_open_tr_handcrafted` | ex-dividend inside / at end / outside the interval; no double count |
| `test_close_to_close_tr_handcrafted` | dividend on ex-date added exactly once |
| `test_tr_crosscheck_adjclose` (slow) | our cumulative close-to-close TR vs vendor Adj Close: < 0.10 %/yr |
| `test_extreme_returns_flagged` (slow) | daily TR beyond ±20 % (IEF, SHY) or ±30 % (SPY, GLD) reported |
| `test_irx_staleness` | forward-fill stretch > 5 days is flagged |

## 2. Calendar and schedule — `tests/unit/test_schedule.py`, `tests/slow/test_real_calendar.py`

- Every decision date is a trading day; at most one decision per ISO week; execution = next trading day;
  exit = next execution; `exit > execution > decision`.
- Friday-holiday week → decision on Thursday; Monday-holiday week with k = 0 → week skipped.
- Evaluability: last decision whose exit ≤ cutoff is the last evaluable one.
- **Real closures absent from the calendar (slow):** 2007-01-02, 2012-10-29, 2012-10-30, 2018-12-05,
  2025-01-09, and every Good Friday in range. Each Good-Friday week has a Thursday decision.
- Property: for every weekday k, decisions are strictly increasing and never fall on a weekend.

## 3. Look-ahead protection — `tests/leakage/` (the most important group)

| Test | Checks |
|---|---|
| `test_dataview_guard` | `view(until=d)` raises on any access after `d` (rows, `.loc`, `.iloc`, slices) |
| `test_future_poisoning_features` | features for all dates ≤ t* are **bit-identical** on clean vs `poison_after(t*)` data, for several t* (incl. a dividend ex-date and a holiday) |
| `test_future_poisoning_sleeves` | `Q` for decisions ≤ t* identical on clean vs poisoned data |
| `test_future_poisoning_normalizer` | fold normalizer stats identical when everything after train end is poisoned |
| `test_future_poisoning_training` | same seed → identical trained parameters and identical allocations for decisions ≤ t* when data after the fold's train end is poisoned |
| `test_truncation_invariance` | outputs on data truncated at t* equal outputs on full data, for dates ≤ t* |
| `test_fold_purge` | no training decision in fold Y has exit > last trading day of Y−1 |
| `test_fold_disjoint` | no decision appears in both train and test of a fold; test executions lie in year Y |
| `test_dev_only_guard` | `calibrate --dev-only` and `sleeves report --dev-only` raise on access to dates > 2012-12-31 |
| **`test_canary_leak_is_detected`** | a deliberately leaky feature (uses the next day's close) **must** be flagged by the poisoning detector. This tests the tests. |

## 4. Simulator and accounting — `tests/unit/test_simulator.py`, `tests/property/`, `tests/reference/`

Reference implementations (tests only): `reference/loop_simulator.py` (plain-Python loop over weights)
and `reference/share_simulator.py` (explicit share counts and cash, costs paid in cash).

| Test | Checks |
|---|---|
| `test_buy_and_hold_equivalence` | constant 100 % asset, κ = 0 → wealth equals the product of open-to-open TRs (1e-12) |
| `test_differential_loop` (property) | vectorized torch simulator == loop reference for random weights/returns/κ (1e-12) |
| `test_differential_shares` (property) | vectorized == share-based reference (1e-12) |
| `test_gap_attribution` | asset jumps +50 % between close(d) and open(e); the **old** portfolio earns the jump, the new one does not |
| `test_turnover_cases` | unchanged target → T = 0 after drift-neutral returns; 100 % A → 100 % B gives T = 2 and cost 2κ |
| `test_first_week_zero_turnover` | first period has T = 0 |
| `test_weights_valid` (property) | p ≥ 0, Σp = 1 for any valid a and Q |
| `test_cost_monotonic` (property) | wealth is non-increasing in κ |
| `test_scale_invariance` | initial wealth scaling does not change returns |
| `test_smooth_vs_exact` | smoothed turnover → exact as ε → 0; difference < 1e-6 at ε = 1e-12 away from 0 |
| `test_gradients_flow` | `d loss / d a_t` is finite and non-zero for all t |
| `test_stitching_equivalence` | simulating stitched fold allocations == simulating the concatenated sequence |

## 5. Strategy sleeves — `tests/unit/test_strategies.py`, `tests/property/test_strategy_props.py`

- Worked examples from PROTOCOL §5 (exact numbers).
- A: S = ∅ → 100 % SHY; one, two, three active assets; cap with excess to SHY.
- B: water-filling never leaves a weight > 0.60 and preserves the raw ordering; weights sum to 1.
- C constant. All sleeves long-only and sum to 1 (property over random vols/momenta).
- Determinism: same inputs → same outputs; ties in momentum handled deterministically.
- `test_a_equals_b_diagnostic`: the diagnostic counts exactly the weeks where all three are active and
  no cap binds.

## 6. Features — `tests/unit/test_features.py`

- Each feature against a hand-computed value on a small synthetic series.
- Shadow sleeve return on day t uses `q(d⁻)` with d⁻ < t strictly (off-by-one test).
- Sequence tensor shape [N, 60, 35]; the last row equals the last-day vector.
- No NaN after the computed sample start; NaN before it is masked out, never filled with future values.
- Normalizer: fit/transform round trip; clip at ±5; stats depend only on rows ≤ train end.

## 7. Models — `tests/unit/test_models.py`

- Output shapes; allocations are finite, nonnegative and sum to 1.
- **Residual init:** at init every learned model outputs exactly static-optimal allocations.
- Euclidean simplex projection: known values, feasible identity/idempotence, random inputs against
  brute-force active-set enumeration, and gradcheck away from active-set boundaries.
- Near the synthetic saturated anchor (logits [5.63,-4.53,-4.27]), allocation/logit Jacobian norm
  at init is at least 0.1; simulator loss gives finite, nonzero gradients to g's output layer.
- Optimizer param groups: weight decay applies to g_θ only; `b*` is frozen (no grad).
- Determinism: same seed → identical parameters after N steps; different seeds → different parameters.
- Parameter counts match PROTOCOL §7 (computed, logged, asserted within ±1 %).
- Transformer learned positions initialize with mean near zero and std near configured 0.02,
  remaining nonzero and trainable (predeclared v0.10 Step B).
- Gradient flows to every trainable parameter.

## 8. Training sanity and controls — `tests/integration/test_controls.py`

These are the "does the machine work at all" experiments, run on synthetic data where the truth is known.

- **Overfit check:** on ~30 synthetic weeks, the loss of every admitted learned model drops well below static-optimal
  (proves the optimization pipeline works; Gonon DL Essentials, tuning recipe step 2).
- **Positive control (last-day signal):** one sleeve's next-week return depends on an observable last-day
  feature. Linear and MLP must reach OOS ΔSharpe vs static-optimal > 0.5.
- **Positive control (sequence signal):** the signal sits in a feature value 10 days before the decision and
  is absent from the last-day vector. The Transformer must beat the last-day MLP. If it cannot, the sequence
  pathway is broken. Test both Transformer and LSTM versus the same last-day MLP; failing models
  are excluded. At least one sequence model must survive all its applicable controls.
- **Negative control (pure noise):** returns independent of the features over 20 synthetic datasets.
  Fail only if mean OOS ΔSharpe > +2 SE. A clear positive mean signals leakage. A negative mean
  measures the overfitting cost on pure noise and is reported. Apply to Linear and the new LSTM.
- **Exclusion gate:** any model failing an applicable control is excluded with its raw failure
  recorded, without skip/xfail or repeated attempts. Hard stop only for Linear/MLP failure or no
  surviving sequence model. Previously excluded MLP-flat stays excluded; its single overfit run
  records exact vertex share and every end-of-training projection Jacobian rank, without a fix.
- LSTM unit tests: shape, static init, all-parameter gradient flow, eval batch independence and
  parameter count 9,987; recurrence is one layer, batch_first, hidden 32, no positional embedding.
- T07: checkpoint-prefix identity, unchanged RNG across eval, exhaustive registered optimizer grid,
  deterministic conservative tie-breaking, joblib workers with one torch thread, dev-only guard and
  training/normalizer future poisoning. Run the whole control file once again with the calibrated
  per-model settings before T08, apply the exclusion gate, never select another config to seek a pass.
- **Feature-permutation control** (real data, optional, evaluation stage): permute feature rows across time
  within each fold. Performance must fall to the placebo level.

## 9. Walk-forward — `tests/integration/test_walkforward_mini.py`

- Mini run on synthetic data (3 folds, 2 seeds, tiny epochs) completes and writes all artifacts.
- Static-optimal is refit per fold (b* differs across folds on synthetic data with a regime change).
- `manifest.json` contains git SHA, dirty flag, protocol hash, data hash, versions, seeds, wall time.
- `aatc walkforward` refuses to run when `frozen: false`, when the lock hash mismatches, or when the git
  tree is dirty (git calls mocked).
- Seed-ensemble allocation equals the mean of the individual-seed allocations.
- Synthetic mini walk-forward allocations must be bit-identical with one and two joblib workers;
  each worker uses one torch thread, CPU and float64. Manifests record the actual worker count.
- T10 execution (D-040): interrupt a synthetic mini mid-fold with Ctrl+C/MemoryError; resume the
  same run_id, skip completed seed fits and obtain byte-identical final allocations to an
  uninterrupted run. Ignore abandoned staging files; validate hashes before skipping folds.
  Synthetic execution tests supply a deterministic RAM budget so unrelated desktop applications
  cannot affect the fixture, while production pools always sample live RAM.
- Verify exclusive session locking, start/end/host/RAM/worker records, crash recovery with an
  explicitly unknown end time, saved-measurement RAM scenarios and persistent progress. A raw
  fold-2013 allocation byte mismatch must stop before any 2014 output, including on resume.
  Test read-only preflight/status never starts fitting; launcher is ASCII/PowerShell 5.1 and uses
  temporary sleep inhibition with finally cleanup. No real T10 launch during preparation.
- D-041: native Windows tests with synthetic sleeper trees verify Ctrl+C/event stop, killed-owner
  cleanup (no orphan descendants/resource trackers), duplicate-launch refusal and stale-state
  recovery, including PID reuse protection. Read-only status must preserve every result byte and
  modification time, report overall/per-fold counts, active state, elapsed time and rough ETA.
  Both PowerShell entry points are ASCII and parse with Windows PowerShell 5.1.

## 10. Metrics and inference — `tests/unit/test_metrics.py`, `tests/slow/test_bootstrap_coverage.py`

- Sharpe, Sortino, CAGR, max drawdown and CEQ on hand-computed series. Example: wealth
  [1.0, 1.2, 0.9, 1.1] → max drawdown 25 %.
- Zero-variance series → NaN with a logged warning (not inf, not a crash).
- Paired bootstrap of identical series → ΔSharpe CI exactly [0, 0].
- Bootstrap is deterministic with its seed; the average block length is close to the configured mean.
- Coverage (slow, optional): on simulated AR(1) pairs with a known ΔSharpe, the 95 % CI covers the truth in
  roughly 90–97 % of 200 simulations.
- Placebo: reproducible with its seed; u has stationary sd ≈ 0.5; placebo allocations are valid.
- Report exact simplex-vertex share per learned model's OOS path; excluded model rows give reasons
  and unavailable metrics, with no replacement primary estimand.

## 11. Reproducibility and protocol — `tests/integration/test_reproducibility.py`, `tests/test_protocol_lock.py`

- Mini walk-forward run twice → identical allocation hashes.
- **Golden regression:** metrics of the synthetic mini run are compared with `tests/golden/mini_metrics.json`
  (1e-9). Updating it requires `pytest --update-golden` and a `docs/DECISIONS.md` entry explaining why.
- `protocol.yaml` validates against the schema (unknown or missing keys fail).
- When `frozen: true`: sha256(protocol.yaml) == `configs/protocol.lock`.
- No research constant is hard-coded: a grep test fails on known literals (126, 63, 0.60, 5e-4) inside
  `src/aatc/` outside `config.py`.

## 12. Static analysis and CI

- `ruff check`, `ruff format --check`, `mypy --strict src/aatc`, pre-commit hooks (ruff, end-of-file,
  trailing whitespace, check-yaml, no large files except the snapshot).
- Optional GitHub Actions workflow: `uv sync` + fast suite + ruff + mypy on every push.
- Coverage report (`pytest-cov`); fail under 90 % for the modules listed in AGENTS.md.

## 13. Automated spot-check and optional human review

- **`test_spot_check_dates` (slow):** for the Fridays 2008-10-10, 2020-03-20 and 2022-06-17, recompute
  sleeve A and B weights and the holding-period return with a deliberately naive, independent
  implementation inside the test (plain Python loops over raw snapshot prices and dividends, no project
  code except the snapshot loader) and compare with the production code (1e-12). This replaces a manual
  spreadsheet check. It checks weights and arithmetic only, never performance.
- **Frozen tests:** before every commit after T02/T05, `git diff --diff-filter=MD --name-only
  <frozen-commit> HEAD -- <frozen test paths>` prints nothing (AGENTS.md "Frozen tests").
- **Optional human review at the end (recommended before the presentation):** sleeve weights over time,
  `q_A == q_B` frequency, allocation heatmaps, wealth curves, one full `manifest.json`, and every
  `[auto]` entry in `docs/DECISIONS.md`.
