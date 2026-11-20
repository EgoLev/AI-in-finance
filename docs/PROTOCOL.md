# Research Protocol (Pre-registration) — Adaptive AI Trading Strategy Controller

**Status: FROZEN v1.0 — T08, 2026-11-20; before any real OOS evaluation.**

Freeze record:
date `2026-11-20` · λ `0.5` · tag `protocol-freeze`

| Admitted model | lr | Weight decay | Epochs |
|---|---:|---:|---:|
| Linear | 0.01 | 0.01 | 100 |
| MLP | 0.01 | 0.01 | 1000 |
| Transformer | 0.001 | 0.0001 | 1000 |
| Linear-flat | 0.001 | 0.0001 | 100 |

Excluded before freeze: MLP-flat (overfit), LSTM (overfit and sequence). Mechanical selections:
results/calibration/{lambda.json,epochs.json}; post-calibration gate: results/controls/t07.json.

Defaults marked *(default)* were accepted by the team on 2026-11-20. λ and per-model lr, weight decay
and epochs were set mechanically by §9. The protocol is never edited after freeze (AGENTS.md R4).
`configs/protocol.yaml` (Appendix A) is the machine-readable source of truth; this document explains it.

---

## 1. Question and estimands

**Question.** Does a Transformer controller add net out-of-sample value through market-dependent
allocation among three fixed strategy sleeves, beyond an optimized static mix of the same sleeves?

**Primary estimands** (walk-forward OOS 2013-01-01 → cutoff, Friday schedule, κ = 5 bp):

- **ΔSharpe** = Sharpe(Transformer seed-ensemble) − Sharpe(static-optimal), net, annualized.
- **ΔCEQ** = CEQ(Transformer seed-ensemble) − CEQ(static-optimal), net, annualized, same λ as training.

Each is reported as point estimate · 95 % paired stationary-bootstrap CI · percentile within the
placebo null (§10.4). No binary accept/reject language.

**Secondary.** Every adjacent pair of the ladder EW → static-optimal → linear → MLP → Transformer,
with the same statistics. Flattened-input variants (§7.3) are reported as secondary checks.

## 2. Data

- Tickers: SPY, IEF, GLD, SHY. Risk-free proxy: `^IRX`.
- Source: `yfinance.Ticker(t).history(start, end, auto_adjust=False, actions=True)`;
  index converted to tz-naive calendar dates. `end` is exclusive → pass cutoff + 1 day.
- Range: 2005-01-01 → cutoff **2026-11-13** inclusive. *(default)*
- Snapshot: `data/snapshot/{ticker}.parquet` + `manifest.json` (UTC download time, yfinance
  version, rows, first/last date, sha256 per file). Committed to git. All code reads only the snapshot.
- Stock splits: none expected in range. Any non-zero split ⇒ `aatc data verify` fails (hard stop).

## 3. Calendar, schedule, timing

- Trading days: the date index of the four ETFs. All four must be identical, otherwise fail.
- `^IRX` is aligned to trading days and forward-filled (a known past value). A stale stretch of
  more than 5 trading days is flagged in `data verify`.
- **Schedule for weekday k** (0 = Mon … 4 = Fri): within each ISO week, the decision date `d` is the
  last trading day whose weekday ≤ k. Weeks without such a day are skipped.
  Primary k = 4 (Friday), i.e. the last trading day of each week.
- Execution date `e(d)` = next trading day after `d`; trade at its **open**.
  Exit date = execution date of the next decision. Holding-period return uses Open[e] → Open[exit].
- A decision is **evaluable** iff its exit date ≤ cutoff.

## 4. Returns

- Close-to-close total return on day t: `(Close[t] + Div[t]) / Close[t−1] − 1`, where `Div[t]`
  is the cash dividend whose ex-date is t.
- Open-to-open total return between trading days t1 < t2:
  `(Open[t2] + Σ Div[s] for s in (t1, t2]) / Open[t1] − 1`.
- Log total return = `log(1 + TR)`.
- Cross-check (tests only): cumulative close-to-close TR vs vendor Adj Close;
  |annualized difference| < 0.10 % per year per ticker.

## 5. Strategy sleeves (fixed)

Each sleeve maps the information at decision close `d` to target weights `q_k(d)` over ASSETS
(long-only, sum 1). Shared inputs at `d`:

- `mom126_i` = Π(1 + close-to-close TR) − 1 over the 126 trading days ending at `d`.
- `σ63_i` = sample std (ddof = 1) of daily log close-to-close TR over the 63 trading days ending at `d`.

**A — Time-series momentum.** Eligible E = {SPY, IEF, GLD}.
Active set S = {i ∈ E : mom126_i > mom126_SHY}.

- If S = ∅ → 100 % SHY.
- Else raw `w_i = (1/σ63_i) / Σ_{j∈S} (1/σ63_j)` for i ∈ S; then `w_i ← min(w_i, 0.60)`;
  `SHY = 1 − Σ w_i`. Excess above the cap goes to SHY, **no redistribution**. *(default)*

**B — Inverse volatility.** Over E, always invested, SHY = 0.
Raw `w_i ∝ 1/σ63_i`; cap 0.60 by water-filling: repeat {clip weights above 0.60 to 0.60;
redistribute the excess to uncapped assets in proportion to their raw weights} until no weight > 0.60.

**C — Passive equity.** 100 % SPY.

Worked examples (used as unit tests):

- A, S = {SPY} → SPY 0.60, SHY 0.40.
- A, S = {SPY, IEF} with raw (SPY 0.20, IEF 0.80) → SPY 0.20, IEF 0.60, SHY 0.20.
- B, raw (0.70, 0.20, 0.10) → (0.60, 0.2666…, 0.1333…).

**Dev-period diagnostics** (≤ 2012-12-31 only): return, volatility, Sharpe, max drawdown, turnover per
sleeve; pairwise correlations; holdings overlap; fraction of weeks with `q_A == q_B` (max-abs diff < 1e-12).

## 6. Features (F = 35 daily columns; the value on day t uses data ≤ t)

Per asset (SPY, IEF, GLD, SHY), 6 × 4 = 24:
`r1` daily log TR · `mom21`, `mom63`, `mom126` log TR over the window ·
`vol21`, `vol63` annualized std of daily log TR (× √252).

Cross-asset, 5:
`corr63_SPY_IEF`, `corr63_SPY_GLD`, `corr63_IEF_GLD` (daily log TR) ·
`rel63_SPY_IEF = mom63_SPY − mom63_IEF` · `rel63_SPY_GLD = mom63_SPY − mom63_GLD`.

Sleeve shadow, 6: the shadow daily return of sleeve k on day t is `Σ_i q_{k,i}(d⁻) · r_cc_{i,t}`,
where d⁻ is the latest decision date strictly before t. Features: `smom63_k` (63-day log shadow return)
and `sdd126_k` (drawdown of the shadow index from its trailing 126-day maximum), k ∈ {A, B, C}.

- **Sequence input** for decision d: the L = 60 daily rows ending at d → tensor [60, 35].
- **Last-day input**: the row at d → [35].
- The first decision with a complete window defines the sample start. It is computed, not chosen
  (expected around 2006-Q2).
- **Normalization:** per-feature mean/std from daily rows ≤ the fold's train end; z-score; clip [−5, 5].

## 7. Models

### 7.1 Non-learned and static

- **EW:** a = (1/3, 1/3, 1/3).
- **Static-optimal:** three free logits b, same loss as §8, fit per fold; Adam lr 0.05,
  3,000 full-batch steps, init 0, no weight decay.
- **Passive references** (outside the ladder): 100 % SPY; 60/40 SPY/IEF; risk-matched SPY/SHY, where
  the SPY weight is chosen on dev data so that its dev volatility equals static-optimal's dev volatility.
  All are rebalanced weekly in the same simulator at the same κ.

### 7.2 Learned controllers (allocation-space residual policies)

For every learned model, `a_t = Π(a* + ε·(softmax(g_θ(x_t)) − 1/3·𝟙))`, where
`a* = softmax(b*)` is the frozen static-optimal allocation fitted on the same fold and ε = 1.0.
Π is Euclidean projection onto the probability simplex using the sort-based algorithm of
Duchi et al. (2008), differentiable almost everywhere. Static-optimal fitting is unchanged.
This human-authorized v0.10 amendment addresses saturation of the former logit-space residual;
see D-024 and docs/plans/T06-diagnosis.md. It was decided before any real OOS data was used.

| Model | g_θ | Input | Params (F = 35) |
|---|---|---|---|
| Linear | Linear(35→3) | last day | 108 |
| MLP | Linear(35→32) · ReLU · Dropout 0.1 · Linear(32→3) | last day | 1,251 |
| Transformer | Linear(35→32) + learned positional embedding (60×32) → 1 pre-LN encoder layer (d = 32, 4 heads, ff = 64, dropout 0.1) → last token → Linear(32→32) · ReLU · Linear(32→3) | sequence | ≈ 12.8 k |
| LSTM | 1-layer LSTM(35→32, batch_first) → last hidden state → Linear(32→32) · ReLU · Dropout 0.1 · Linear(32→3), no positional encoding | sequence | 9,987 |

The final layer of g_θ is zero-initialized (weights and bias). Parameter counts are computed and logged by code.
After Step A failed the unchanged sequence control, the predeclared Step B initializes learned
positional embeddings with N(0, 0.02²), `pos_init_std: 0.02` (GPT-2 convention). This is the only
additional change authorized; widths, heads, layers, dropout, pooling and training settings stay fixed.

### 7.3 Secondary (flattened sequence input)

Linear-flat: Linear(2100→3), retained as the flattened-input check. MLP-flat:
Linear(2100→8) · ReLU · Linear(8→3), **excluded from the study** after its overfit sanity-check
failure; preserve its architecture only for diagnosis and historical evidence. Record the exact
vertex share and projection Jacobian ranks at the end of its existing fixed overfit experiment.

### 7.4 Control eligibility (human-authorized v0.11)

Any learned model failing any applicable control is excluded and reported with its failure.
Hard stop only if Linear or MLP (last-day) fails, or no sequence model survives its applicable
controls including sequence positive. Retain failed results; do not retry or change configuration
to regain admission. MLP-flat remains excluded. LSTM must pass overfit, sequence positive and
20-dataset noise controls to enter. Linear retains the 20-dataset noise control. Noise failure is
one-sided: mean synthetic OOS delta Sharpe > +2 SE. A negative mean is reported as the overfitting
cost on pure noise. Existing negative noise results are retained, not rerun to seek a pass.
Apply this rule after T06 and once after T07 calibration, before T08. A previously excluded model
cannot reenter through another control run. No model is excluded or promoted using real OOS results.

## 8. Training

- Loss over the fold's training decisions (chronological, one full batch):
  `L = −mean(r) + λ·var(r) + γ·mean(T)`, where r = weekly net returns from the simulator at κ = 5 bp.
  **γ = 0**, because costs are already inside r. *(default)*
- λ comes from §9. The same λ is used for all models and for CEQ.
- AdamW, per-model lr/weight decay/epochs from §9; before calibration only, controls use the
  existing lr 1e-3 and weight decay 1e-2. Weight decay applies to g_θ only; gradient-norm clip 1.0.
  No early stopping during walk-forward.
- Turnover smoothing ε = 1e-12, training only.
- Seeds 0–9 for every learned model and fold. **Primary = seed-ensemble**: mean of a_t across the 10 seeds.
- float64, CPU, deterministic algorithms.

## 9. Dev-period calibration (once, then frozen; data ≤ 2012-12-31 only)

- **λ:** grid {0.5, 1, 2, 4, 8, 16, 32, 64}. Fit static-optimal on all dev decisions and pick the λ whose
  static-optimal annualized net volatility is closest to **10 %** (ties → larger λ). *(default target)*
- **Training calibration:** per eligible model class; dev-train = decisions with exit ≤ 2010-12-31;
  dev-val = decisions in 2011–2012 with exit ≤ 2012-12-31; seeds 0–2. Exhaustively evaluate
  lr ∈ {1e-2,1e-3,1e-4} × weight_decay ∈ {1e-4,1e-2} × E ∈ {100,300,1000}, selecting mean dev-val
  **loss** (never Sharpe). Epochs are checkpoints of one 1000-epoch run per optimizer setting/seed;
  this is early stopping on a fixed, pre-specified validation window. Eval disables dropout, does not
  advance RNG, and training resumes without resetting optimizer state. Normalizer and static anchor
  fit dev-train only. Parallelize configurations with joblib, one torch thread per worker.
  Execution amendments D-034/D-035: CPU/float64, at most eleven workers, actual pool maximized
  from available RAM with 25% headroom per estimated worker and 1 GiB system reserve. Record
  worker/thread/device/dtype and memory budgets in manifests. Results are worker-count independent.
  The already active T07 grid finished with four workers under the explicit safe-resume exception.
  Exact ties choose fewer epochs, larger weight decay, then smaller lr (conservative, decided before
  any validation result). Record every configuration/seed/checkpoint. Rerun the entire control file
  once with selected settings before T08; apply §7.4, never try the runner-up to regain eligibility.
- Output goes to `results/calibration/`; task T08 copies the values into `protocol.yaml` and freezes it.

## 10. Walk-forward and evaluation

### 10.1 Folds

For Y = 2013 … 2026:

- **train** = evaluable decisions with exit ≤ last trading day of Y−1 (this purges weeks that cross the boundary);
- **test** = decisions executed in year Y with exit ≤ cutoff.

The normalizer, b* and all learned models are refit per fold.

### 10.2 Out-of-sample path

Stitch each policy's test allocations across folds in date order, then simulate the entire 2013 → cutoff
path once (continuous drift; first week zero turnover). This applies to every policy, including EW and passive.

### 10.3 Metrics (net, weekly, annualized)

- `Sharpe = mean(r − rf) / std(r − rf) · √52`, with `rf_t = (1 + IRX[d]/100)^(days(e → exit)/365) − 1`.
- `CEQ = 52 · (mean(r) − λ·var(r))`.
- Also: CAGR, volatility, max drawdown, Sortino, average turnover, total costs, average exposure per asset,
  allocation std per sleeve, and concentration (contribution of the top and bottom 5 weeks of the
  paired return difference).
- For every learned model, report the share of OOS weeks exactly at a simplex vertex. Excluded
  models are listed with reasons and unavailable metrics. If Transformer is excluded, its primary
  estimands are unavailable; another sequence model is never promoted to primary.

### 10.4 Inference

- **Paired stationary bootstrap** (Politis–Romano) on weekly (model, benchmark) return pairs; mean block
  8 weeks (sensitivity 4 and 13); 5,000 draws; percentile 95 % CI for ΔSharpe and ΔCEQ; RNG seed 12345.
- **Placebo null:** per fold, 1,000 random policies
  `a_t = Π(a* + ε·(softmax(u_t) − 1/3·𝟙))`, using the same allocation map and ε = 1.0 as §7.2;
  `u_t = φ u_{t−1} + σ ε_t`,
  φ = 0.9, σ = 0.5·√(1 − φ²) (stationary sd 0.5), ε ~ N(0, I₃), RNG seed 2026. Report the percentile of
  the Transformer's ΔSharpe and ΔCEQ within the placebo distribution. A variant matched ex post to the
  Transformer's allocation volatility may be shown only if labeled descriptive.

### 10.5 Robustness (predefined; all results reported)

- Costs: re-evaluate at κ ∈ {2, 10} bp without retraining.
- Weekday: non-neural policies (sleeves, EW, static-optimal, passive) for all five weekdays (required);
  neural retraining per weekday optional.
- Seeds: distribution of individual-seed results next to the ensemble.
- Universe (optional, time permitting): IEF → TLT; drop GLD. Needs a snapshot extension; sensitivity only.
- 2022 case study: sleeve returns, allocations (in particular any B → A shift), exposures, compared with
  static-optimal and the linear controller.

## 11. Reporting rules

All models, folds, seeds, weekdays and κ levels are reported. No metric, period, seed or universe is
selected after seeing out-of-sample results. Every deviation from this protocol is listed in the report with its date.
The report references docs/COURSE_CONCEPTS.md and explains concepts 1–8 where used, including the
negative pure-noise overfitting cost, control exclusions and fixed-window training calibration.

---

## Appendix A — `configs/protocol.yaml`

```yaml
version: "1.0"
frozen: true

data:
  tickers: [SPY, IEF, GLD, SHY]
  risk_free_ticker: "^IRX"
  start: "2005-01-01"
  cutoff: "2026-11-13"
  snapshot_dir: data/snapshot
  max_irx_stale_days: 5

assets: [SPY, IEF, GLD, SHY]
sleeves_order: [A, B, C]

schedule:
  primary_weekday: 4            # 0=Mon ... 4=Fri
  robustness_weekdays: [0, 1, 2, 3, 4]

sleeves:
  momentum_window: 126
  vol_window: 63
  cap: 0.60
  a_eligible: [SPY, IEF, GLD]
  a_excess_to: SHY
  b_eligible: [SPY, IEF, GLD]
  b_cap_method: waterfill

features:
  lookback_days: 60
  mom_windows: [21, 63, 126]
  vol_windows: [21, 63]
  corr_window: 63
  rel_window: 63
  shadow_mom_window: 63
  shadow_dd_window: 126
  annualize_daily: 252
  zscore_clip: 5.0

costs:
  kappa_bps_primary: 5
  kappa_bps_sensitivity: [2, 10]

training:
  lambda: 0.5                   # mechanically selected on the dev period, then frozen
  lambda_grid: [0.5, 1, 2, 4, 8, 16, 32, 64]
  target_vol_annual: 0.10
  gamma: 0.0
  optimizer: adamw
  lr: 1.0e-3
  weight_decay: 1.0e-2
  optimizers:
    linear: {lr: 1.0e-2, weight_decay: 1.0e-2}
    mlp: {lr: 1.0e-2, weight_decay: 1.0e-2}
    transformer: {lr: 1.0e-3, weight_decay: 1.0e-4}
    linear_flat: {lr: 1.0e-3, weight_decay: 1.0e-4}
    mlp_flat: null
    lstm: null
  lr_grid: [1.0e-2, 1.0e-3, 1.0e-4]
  weight_decay_grid: [1.0e-4, 1.0e-2]
  grad_clip_norm: 1.0
  epochs: {linear: 100, mlp: 1000, transformer: 1000, linear_flat: 100, mlp_flat: null, lstm: null}
  epoch_grid: [100, 300, 1000]
  smooth_abs_eps: 1.0e-12
  seeds: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
  static_optimal: {lr: 0.05, steps: 3000}
  dtype: float64

models:
  excluded: [mlp_flat, lstm]
  residual: {space: allocation, epsilon: 1.0, projection: euclidean_simplex}
  mlp: {hidden: 32, dropout: 0.1}
  transformer: {d_model: 32, n_heads: 4, ff: 64, n_layers: 1, dropout: 0.1,
                pooling: last, norm_first: true, positional: learned, pos_init_std: 0.02}
  mlp_flat: {hidden: 8}
  lstm: {hidden: 32, n_layers: 1, batch_first: true, dropout: 0.1}

calibration:
  dev_end: "2012-12-31"
  dev_train_end: "2010-12-31"
  calib_seeds: [0, 1, 2]
  n_jobs: 11                   # execution ceiling; actual pool bounded by available RAM (D-035)

walkforward:
  first_test_year: 2013
  last_test_year: 2026

evaluation:
  annualization: 52
  bootstrap: {method: stationary, mean_block: 8, block_sensitivity: [4, 13], draws: 5000, seed: 12345}
  placebo: {n: 1000, phi: 0.9, stationary_sd: 0.5, seed: 2026}
  concentration_top_k: 5
  case_study_year: 2022
```
