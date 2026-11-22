# Study 2 — independent audit of the two failed synthetic controls (Claude)

Branch `study2-audit-claude`, from `origin/study2` @ `233f8ef`. Auditor: Claude (Sonnet 5.5), working
independently of the Codex implementation. Nothing in `src/`, `tests/`, `configs/`, `docs/study2/*` (other
than this file), `results/` or any protocol/decision file was changed. All audit code is in
`scripts/audit_claude/`; raw outputs are in `scripts/audit_claude/out/*.json`; every table below is
generated from those JSON files by `make_tables.py` / `assemble_report.py`.

Scope used: synthetic data (GARCH seeds 2000–2019, risk seeds 1000–1019, plus fresh seeds for Monte Carlo)
and development data ≤ 2012-12-31. No 2013+ statistic was computed, no unseal, no freeze, no network, no CUDA
(all re-fits on the default CPU `.venv`, torch 2.15.0+cpu). Study 2 results under `results/study2/` were only read.

Convention: **[F]** = verified fact (I recomputed it, or the code/data say it); **[I]** = interpretation.

## 0. Summary

| Control | Classification | One-line reason |
|---|---|---|
| 1. LSTM forecaster (−7.5066, SE 0.0262) | **(b), with a strong qualifier — no software defect found.** Scaling, alignment, QLIKE order and EWMA units are all correct. The number is an optimisation-budget artefact of the registered recipe (10 AdamW steps), not a measurement of LSTM forecasting skill. | LSTM output is still at its initial value (≈0 ⇒ forecast "94 % variance over 5 days") against a target ≈ 2·10⁻⁴; median forecast/target ratio ≈ 6 500. |
| 2. Linear risk control (A1b +0.0329, SE 0.0390) | **(a) at the registered λ = 0.5, with a qualification; plus (c) learned-policy noise.** | The loss-optimal oracle has expected gain ≈ +0.6 %/yr and passes the registered gate with probability ≈ 0.10–0.22. A near-anchor oracle can pass (0.71–0.85) but only with a ≈ 0.4–0.5 %/yr edge, ≈ 15× below the bar (2 SE = 7.8 %/yr) a Linear policy with per-dataset SD 17 %/yr sets for itself. |

[F] I found **no leakage and no accounting or alignment error** in either control (details in §3). [F] The generator
makes volatility predictable and returns unpredictable, as registered. The failures are properties of the
control designs, not of the data pipeline.

---

## 1. Task A — nonlinear-GARCH LSTM forecaster control

### 1.1 End-to-end trace of target and forecast definitions

All references are to `study2` @ `233f8ef`.

| Step | Definition | Where | Checked how |
|---|---|---|---|
| Data | GJR-GARCH(1,1), Gaussian z, ω=2e-6, α=.05, β=.85, γ=.10, h₀ = ω/(1−α−β−γ/2); 1000 burn-in dropped; 2500 train + 1000 test days | `workflow.py:242-258` | Independent re-implementation is **byte-equal** to the repo series for all 20 seeds [F] |
| Predictors at day t | `[r, |r|, r², mean₅(r²), mean₂₂(r²)]`, rows t−59…t, standardised with *training-window* mean/std, clip ±5 | `forecaster.py:37-42`, `:70-92`, `:94-101` | Causal by construction (rolling windows end at t) |
| Target at day t | `log(max(Σₖ₌₁⁵ r²ₜ₊ₖ, 1e-12))` — the **5-day sum** of squared daily returns, in log | `forecaster.py:74,77` | Independent target equals repo target to rtol 1e-12 on all 20 × 995 test windows [F] |
| Model output | `head(h_T)` ≙ log of the 5-day sum; forecast = `exp(output)` — same units as target | `forecaster.py:105-113`; `workflow.py:281` | — |
| Benchmark | EWMA(0.94) daily variance v_t updated with r_t; forecast `5·v_t` — 5-day-sum units, matches target | `forecaster.py:177-185`; `workflow.py:274,283` | Median forecast/target for EWMA = 1.18 vs oracle 1.23 ⇒ scale is right [F] |
| Loss | `QLIKE(y,f) = ρ − ln ρ − 1`, ρ = y/f (realised first, forecast second) | `forecaster.py:169-174` | Argument order is the standard one; independent QLIKE reproduces the numbers [F] |
| Statistic | mean over test days of `QLIKE(EWMA) − QLIKE(LSTM)`; test days = date > train_end (995 per dataset, all targets settled); gate: mean over datasets > 2 SE | `workflow.py:276-287`, `:433-445` | Independent computation: −7.506611 (SE 0.026249); repo handler re-run on CPU: −7.506611; stored CUDA run: −7.506611. All 20 per-dataset values agree to 1.8e-8 [F] |
| Training | AdamW lr 1e-3, wd 1e-4, batch 256, clip 1, **unstandardised log-target**, `epochs` = 5 | `forecaster.py:131-157`; `workflow.py:69,266-267` | My loop replicating `fit_volatility` yields a bit-identical state_dict to the repo's on all 20 datasets [F] |

[F] No unit/scale mismatch (5-day sum vs daily variance, log vs level), no un-inverted normalisation, no target
misalignment and no argument-order error exists in this path. The normaliser touches only the inputs, never
the target.

### 1.2 Results against the same realised target

<<T-A1>>

<<T-A2>>

[F] The oracle (true conditional variance, own derivation: `E_t Σ r²_{t+k}` with persistence α+β+γ/2 = 0.95) is
the best forecaster by QLIKE and log-MSE; HAR-RV beats EWMA; EWMA, HAR and oracle forecasts are centred on
the target (median ratio 1.2 because the ratio of a noisy target is right-skewed). The registered-recipe LSTM
forecasts the 5-day variance ≈ 6 500× too high at the median.

### 1.3 Why: the LSTM is still at its initial output after 10 steps

<<T-A5>>

[F] In the registered recipe the 483 training windows form 2 batches per epoch, so "5 epochs" = **10 optimiser
steps**; the mean predicted log-variance moves from +0.03 to −0.06 while the mean target is −8.8. The test
MSE (77.0) is essentially the squared level gap (≈ 8.8² = 77.4). A forecast of exp(−0.06) ≈ 0.94 against a target
≈ 2·10⁻⁴ gives QLIKE ≈ 8.8 − 1 ≈ 7.8, which is the measured 7.81. [F] With the same code but 100–200 steps the
model reaches the target level (mean prediction −8.84 at epoch 100) and test QLIKE ≈ 0.31–0.34.

[F] Where "5 epochs" came from: the dev calibration fits 49 904 real windows = 195 steps/epoch, so 5 epochs ≈ 975
steps; the checkpoint grid {5, 10, 20} was chosen for that fit (`workflow.py:172-239`, config
`forecaster_epoch_grid`). `forecaster_control` re-uses `selected_epochs` unchanged (`workflow.py:69`) on
483 windows, i.e. **≈ 97× fewer optimiser steps**. PROTOCOL §4 ("Same LSTM recipe/dev-selected epochs") and the
D-060 text ("at most 20 epochs") prescribe epochs, not steps, so the code follows the written spec; the spec
itself is what makes the control degenerate.

### 1.4 What if the budget were adequate? (diagnostics, not retries)

<<T-A4>>

[F] With enough steps the LSTM reaches the right scale (mean per-dataset median ratio 0.88–0.97). [F] In none of my variants does
it beat EWMA: best are −0.041 (300 epochs) and −0.024 (output bias initialised at the training-target mean,
20 epochs); 1000 epochs overfits (−0.197). [F] The headroom of this control is small: a perfect forecaster
gains only +0.026 QLIKE over EWMA, HAR +0.016 (SE 0.003) — so passing needs a gain above ≈ +0.01. [I] An adequately
trained single-series LSTM on 2 500 days probably still fails this gate, so the HAR-RV fallback is likely the
right outcome — but for a different reason than the reported −7.5, which should not be quoted as evidence that
"the LSTM forecasts 7.5 QLIKE units worse than EWMA". The variants are a coarse, non-exhaustive probe (one seed per
dataset, one learning rate).

### 1.5 The production forecaster is not degenerate (dev data only)

<<T-A6>>

[F] I reloaded the saved dev checkpoints (`forecaster-calibration`), and re-scored them on 2011–2012 with my own
EWMA/HAR/target code: the saved QLIKEs (0.3986/0.4429/0.4163) are reproduced exactly. The real-data LSTM is
correctly scaled (median f/y 0.87–1.82) — the scale failure is specific to the synthetic control. [F] On this
dev window the 5-epoch LSTM (QLIKE 0.399) is *worse* than EWMA (0.385) and HAR (0.368); the 5→10→20 sequence is
non-monotone and rests on 3 assets × 497 overlapping days. [I] The selection of 5 epochs is a noisy pick, and the
HAR fallback is not contradicted by dev data either.

### 1.6 Classification (Task A)

**(b) genuine underperformance with correct scaling — but of the registered *recipe*, not of the LSTM, and
without any software defect.** The reported statistic is dominated by the optimisation budget:
epochs carried over from a 49 904-window fit to a 483-window fit, an unstandardised target at −8.8 with a head
that starts near 0 (`forecaster.py:106-107`, `:131-157`). No file/line contains a defect; the minimal evidence is
T-A5 (10 steps, mean prediction −0.06 vs target −8.8) and the bit-identical reproduction of repo, CPU and stored
CUDA numbers.

---

## 2. Task B — Linear risk control (A1a / A1b)

### 2.1 What the control is (as registered and as coded)

PROTOCOL §7 and `risk_control.py:61-113`: 3 iid risky assets, weekly log-vol 0.004 (low) or 0.08 (high),
state persistence 0.9, conditional simple mean 0.001/week (both states), cash 0.0001/week; 276 weeks, first 20
warm-up, 160 training and **96 test** weeks; λ = 0.5. A1a = 3 identity sleeves (35 noise features); A1b = 4 sleeves
(3 risky + cash) with 35 noise features + 3 HAR volatility forecasts + one synthetic VIX; Linear, 1000 full-batch
epochs. Statistic: `52 × (loss(anchor) − loss(learned))` on the test weeks (`risk_control.py:141-144`), loss =
`−mean(net) + λ·var(net, ddof=1) + γ·turnover` (`loss.py:9-17`; γ = 0, 5 bp costs). Gate: A1b mean > 2 SE.

### 2.2 Independent verification of the generator, accounting and stored result

<<T-B1>>

[F] My own generator reproduces the repo's daily log-returns/states/quotes **byte for byte** for all 20 seeds. [F]
Returns are unpredictable (slope on lagged return t = −0.38; on holding-week σ t = −0.56; on previous-week σ
t = −1.29; mean 0.00098 vs 0.00089 in low/high state). [F] Volatility is predictable: |r| vs true σ correlation 0.66,
lag-1 autocorrelation of |r| 0.56, the registered HAR forecast correlates 0.67 with the holding-week σ on the
test periods, and the synthetic VIX equals the holding-week σ exactly (`risk_control.py:77-78`: the day before
a holding week already shows that week's σ). [F] My own accounting (independent NumPy simulator and loss) equals the
repo's bound `engine(4,4)` loss on a test path to 0.0, and recomputing `A1a/A1b` deltas from the stored
allocation/return arrays gives mean 0.018073 / 0.032876, SE 0.024846 / 0.038974 (max |difference| to the stored per-dataset
values 8e-17). The registered numbers and the replay claim are correct.

### 2.3 Oracle policy: delta CEQ vs the 1/N anchor

The oracle knows the true holding-week state, holds cash fraction `c_low` / `c_high` accordingly and splits the rest
equally across the (identical) risky assets. Rules: *loss-optimal* = grid argmin of the registered loss on 1 500
independent fresh datasets (grid step 0.02); *hindsight* = argmin on the 20 registered test periods (upper bound,
overfits); *train-selected* = argmin on the 20 registered training periods; *state-blind* = best constant cash.
"MC" = 1 000 fresh groups of 20 datasets (weekly-shortcut generator; equal in law to the daily one).

<<T-B2>>

[F] At the registered λ = 0.5 the loss-optimal oracle gains **0.0015 (SE 0.0056)** on the registered datasets
(mean/SE = 0.26 — fails) with an expected gain of ≈ 0.006 per year and P(pass) = **0.22**. [F] The state-blind
rule is worth nothing in expectation (−0.0002): all gain comes from state-contingent exposure. [F] The
loss-optimal rule's SD per dataset (0.023) is mostly from the high-vol state where it differs from the anchor.
[F] The pass probability is hypersensitive to the rule, because the criterion rewards *low variance of the
difference to the anchor*, not skill:

<<T-B3>>

[F] A rule that is all-in in the low-vol state and equals the anchor's 25 % cash in the high-vol state is
almost noise-free (SD 0.009) and has P(pass) 0.71 (grid) / 0.85 (train-selected, which passes the registered 20:
0.0049, SE 0.0015, ratio 3.3). [F] At λ = 5 the oracle passes with probability ≈ 0.998–1.0 (mean 0.139, SE 0.028),
λ = 2 ≈ 0.55–0.66, λ = 1 ≈ 0.18–0.36. Information only, as requested.
[I] The control becomes informative only at large λ; at the registered 0.5 the exploitable edge (risk-timing
between 0.004 and 0.08 weekly vol, when the premium is 0.001 and the penalty `λ·var` is tiny in the low state) is
~0.4–0.6 %/yr.

### 2.4 The learned Linear policy

<<T-B4>>

[F] Replay of the repo's `fit_policy` reproduces the stored A1a/A1b numbers exactly (bit-for-bit deltas).
[F] Per-dataset SD of the learned A1b delta is **0.174** (SE 0.039) vs the oracle's 0.006–0.023: the learned policy
is 8–30× noisier. Z-scoring all inputs (−0.002), using only the 4 risk features (0.039), only the VIX feature
(0.019), or raw risk features (0.021) all fail by the same margin; no variant changes the picture. [F] The stored
allocations show why:

<<T-B5>>

[F] In 14/20 datasets the learned A1b holds **zero cash in high-vol weeks** and ≈ 10 % in low-vol weeks (correlation
−0.9…−1.0): the opposite sign of the oracle's rule — the model reads sampling noise of ~80 high-vol training weeks
(SD ≈ 0.005 weekly vs a premium of 0.0009) as signal. [F] It also concentrates the three identical risky assets
(mean max single weight 0.61 vs 0.33 neutral); two datasets (1001, 1007) have 68 and 50 of 96 weeks at a vertex
(`max weight > 0.99`), consistent with the *unnormalised* VIX column (values up to 57.7) saturating the
softmax. [I] Normalisation is not the cause: the z-scored variant is no better.

### 2.5 Classification (Task B)

**(a) at the registered λ = 0.5, with the qualification in the next sentence; (c) for the A1b failure itself.**
The control is not reliably passable by the loss-optimal oracle (P = 0.22; registered-20 mean/SE 0.26). It *is*
passable by a hand-picked, near-anchor oracle (P 0.71–0.85) — but then the edge is ≈ 0.4–0.5 %/yr. A learned Linear
policy has its own SE ≈ 0.04 and would need a mean > 0.078; even with the oracle's expected edge its P(pass) is a
few percent [I, normal approximation: z = (0.078 − 0.005)/0.039 ≈ 1.9]. Observed mean/SE for A1b is 0.84. **(b)
does not hold** (the oracle does not "pass clearly" at 0.5). [I] A1b's failure is therefore the expected outcome of
this design at λ = 0.5, n = 160 training weeks, and carries little information about whether the production
A1b pipeline works. The A1a gate (mean ≤ 2 SE) is satisfied vacuously: the equal-weight anchor *is* the A1a
oracle (three iid assets, no cash), so its delta is 0 by construction; a noisy learner crosses +2 SE with
probability of order 3 % [I, t-test under the null].

---

## 3. Task C — other findings

Facts first, interpretation marked.

1. **[F] VIX feature is an oracle for the holding week's σ** (`risk_control.py:77-78,99`; PROTOCOL §7 says so).
   The learned policy therefore *has* the information and still fails (§2.4). [I] The control tests estimation
   noise, not information access.
2. **[F] Control inputs are not normalised** (`risk_control.py:99-113`: raw HAR √forecasts ≈ 0.004–0.08, raw VIX
   2.9–57.7, noise features N(0, 0.1)), whereas the production path z-scores and clips (`inputs.py:210-214`,
   and PROTOCOL §4 "followed by the inherited normalizer"). Diagnostic: normalising changes nothing material
   (A1b −0.0022 vs +0.0329, both within noise). [I] A deviation from the real pipeline, not the cause of the failure; the
   two near-vertex datasets suggest it can saturate the softmax.
3. **[F] Epochs are carried across sample sizes** (§1.3): `workflow.py:69` ↔ `forecaster_control`.
4. **[F] Aggregate `passed` for `controls-A1a/A1b` ignores the overfit and last-day unit verdicts**
   (`workflow.py:461-478` uses only the sequence gate and the noise gate; the per-unit flags are set at
   `:375-378`). All 12 per-unit flags (4 overfit + 2 last-day, per variant) are `True` in the stored units (overfit loss gain 0.019–0.024 > 0.001; last-day
   Linear/MLP ΔSharpe 11.1/16.3 and 10.1/15.5 > 0.5), so no gate was missed — but `DONE.json: passed: true` is not
   the full registered conjunction.
5. **[F] The "CEQ" delta is `52 × Δ(−mean + λ·var)`** with λ var rather than λ/2·var (`loss.py:15`), consistent
   with the registered Study 1 loss; the oracle analysis in §2.3 uses the same definition. [I] Not an error, but
   "CEQ" is a loose name.
6. **[F] The three risky assets are iid** in the control, so any non-equal weighting is pure estimation noise; the
   learned A1b puts a mean 0.61 of the portfolio in its largest asset (§2.4).
7. **[F] Accounting, causality and replay: nothing wrong found.** `prefix_har` freezes coefficients at the training end
   with labels settled (`risk_control.py:30-58`, checked against the generator); the forecaster `Pool` truncates
   with `.loc[:until]` before features and targets, uses only settled windows and the training normaliser for
   test windows (`forecaster.py:55-92`; `workflow.py:268-273`); both failure replays are exact.
8. **[F] GPU vs CPU:** all 20 forecaster-control values from the stored CUDA run are reproduced by my CPU run to
   1.8e-8.

## 4. What I could not verify / limits

- I did not run or audit the CUDA path, MLP/Transformer risk controls (never run), the production annual cross-fitting,
  the sealing code, French/ETF loaders beyond the dev-data check, or any real 2013+ result.
- `forecaster_dev_check.py` calls the repo loader, which reads the full parquet files and truncates to 2012-12-31 before
  any computation (asserted: max date ≤ 2012-12-31). No 2013+ statistic was computed, but the rows were in memory.
- Oracle power numbers use a weekly-shortcut generator for fresh datasets (Z ~ N(0,1) weekly); equality in law with
  the registered daily-sum generator is analytic and its moments were checked on 500 daily-sum datasets, not
  proved by an independent power run of the daily generator.
- The oracle rule class (two cash fractions by state, equal risky split) is my choice; other rules (e.g. asset-wise
  tilts) cannot gain in expectation here since the assets are iid, but I did not search beyond this class.
- P(pass) for a *learned* policy was not estimated by Monte Carlo (cost); the §2.5 figure is a normal approximation.
- The forecaster budget diagnostics are a coarse probe (one seed per dataset, fixed lr/batch); they do not prove the
  LSTM cannot pass under any recipe.
- The audit scripts are not ruff/mypy-clean (≈80 style findings, mostly line length / unused `noqa`); they were run exactly as committed and are not part of the study code.
- I did not re-derive the unit-test content of `tests/study2` beyond what is needed to compare behaviour.

## 5. Reproduction

```
.venv/Scripts/python.exe scripts/audit_claude/forecaster_audit.py      # ~1 h, single thread
.venv/Scripts/python.exe scripts/audit_claude/forecaster_dev_check.py
.venv/Scripts/python.exe scripts/audit_claude/risk_audit.py            # ~30 min
.venv/Scripts/python.exe scripts/audit_claude/risk_power_grid.py
.venv/Scripts/python.exe scripts/audit_claude/make_tables.py
.venv/Scripts/python.exe scripts/audit_claude/assemble_report.py
```
