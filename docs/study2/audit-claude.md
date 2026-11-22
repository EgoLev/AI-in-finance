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

### T-A1 QLIKE and log-MSE vs the same realized 5-day target (20 datasets, 995 test windows each)
| Forecaster | mean QLIKE | SE | mean log-MSE | SE |
|---|---:|---:|---:|---:|
| Oracle (true conditional variance) | 0.2751 | 0.0050 | 0.6867 | 0.0136 |
| EWMA 0.94 | 0.3014 | 0.0064 | 0.7143 | 0.0158 |
| HAR-RV (1/5/22 OLS, fit on training only) | 0.2855 | 0.0058 | 0.7082 | 0.0125 |
| LSTM, registered recipe (5 epochs) | 7.8080 | 0.0249 | 78.3311 | 0.4329 |

### T-A2 forecast / realized-target ratio, pooled over 20 x 995 windows
| Forecaster | p05 | p25 | median | p75 | p95 |
|---|---:|---:|---:|---:|---:|
| oracle | 0.403 | 0.763 | 1.231 | 2.083 | 5.2 |
| ewma | 0.363 | 0.709 | 1.178 | 2.051 | 5.1 |
| har | 0.389 | 0.763 | 1.240 | 2.125 | 5.2 |
| lstm5 | 1693.235 | 3759.665 | 6484.223 | 11441.750 | 29123.2 |

[F] The oracle (true conditional variance, own derivation: `E_t Σ r²_{t+k}` with persistence α+β+γ/2 = 0.95) is
the best forecaster by QLIKE and log-MSE; HAR-RV beats EWMA; EWMA, HAR and oracle forecasts are centred on
the target (median ratio 1.2 because the ratio of a noisy target is right-skewed). The registered-recipe LSTM
forecasts the 5-day variance ≈ 6 500× too high at the median.

### 1.3 Why: the LSTM is still at its initial output after 10 steps

### T-A5 LSTM losses per epoch, dataset 2000, registered recipe (483 windows = 2 batches/epoch)
| epoch | optimizer steps | train MSE(log var) | test MSE(log var) | test QLIKE | mean predicted log-var |
|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 79.541 | 78.692 | 7.830 | 0.033 |
| 2 | 4 | 79.138 | 78.287 | 7.807 | 0.010 |
| 3 | 6 | 78.729 | 77.873 | 7.784 | -0.013 |
| 4 | 8 | 78.310 | 77.447 | 7.760 | -0.037 |
| 5 | 10 | 77.878 | 77.004 | 7.735 | -0.063 |

Same dataset, same code, longer (diagnostic):
| epoch | steps | train MSE | test MSE | test QLIKE | mean pred log-var |
|---:|---:|---:|---:|---:|---:|
| 10 | 20 | 75.302 | 74.289 | 7.579 | -0.218 |
| 20 | 40 | 61.093 | 58.273 | 6.591 | -1.206 |
| 30 | 60 | 37.458 | 35.213 | 4.878 | -2.922 |
| 50 | 100 | 13.920 | 12.985 | 2.543 | -5.295 |
| 80 | 160 | 1.985 | 1.648 | 0.484 | -7.836 |
| 100 | 200 | 0.772 | 0.675 | 0.344 | -8.840 |
| 150 | 300 | 0.638 | 0.608 | 0.305 | -8.811 |
| 200 | 400 | 0.633 | 0.613 | 0.310 | -8.811 |
| 300 | 600 | 0.617 | 0.623 | 0.317 | -8.808 |

Target: mean train log-target -8.816; mean realized 5-day target 2.07e-04.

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

### T-A4 diagnostic budgets (NOT retries; all 20 datasets; improvement = QLIKE(EWMA)-QLIKE(LSTM))
| Variant | mean improvement | SE | LSTM QLIKE | LSTM log-MSE | mean of per-dataset median(f/y) |
|---|---:|---:|---:|---:|---:|
| registered: 5 epochs (10 steps) | -7.5066 | 0.0262 | 7.8080 | 78.3311 | 6484 (pooled median) |
| ep20 | -6.4343 | 0.0190 | 6.7357 | 60.4888 | 2173.278 |
| ep100 | -0.1397 | 0.0216 | 0.4411 | 0.7296 | 0.876 |
| ep300 | -0.0407 | 0.0068 | 0.3421 | 0.6599 | 0.959 |
| ep1000 | -0.1972 | 0.0209 | 0.4986 | 0.9015 | 0.968 |
| bias_init_ep5 | -0.1223 | 0.0195 | 0.4237 | 0.7251 | 0.911 |
| bias_init_ep20 | -0.0243 | 0.0048 | 0.3257 | 0.6292 | 0.935 |

Headroom: EWMA - oracle QLIKE = 0.0263 (SE 0.0026); EWMA - HAR = 0.0159 (SE 0.0028).

[F] With enough steps the LSTM reaches the right scale (mean per-dataset median ratio 0.88–0.97). [F] In none of my variants does
it beat EWMA: best are −0.041 (300 epochs) and −0.024 (output bias initialised at the training-target mean,
20 epochs); 1000 epochs overfits (−0.197). [F] The headroom of this control is small: a perfect forecaster
gains only +0.026 QLIKE over EWMA, HAR +0.016 (SE 0.003) — so passing needs a gain above ≈ +0.01. [I] An adequately
trained single-series LSTM on 2 500 days probably still fails this gate, so the HAR-RV fallback is likely the
right outcome — but for a different reason than the reported −7.5, which should not be quoted as evidence that
"the LSTM forecasts 7.5 QLIKE units worse than EWMA". The variants are a coarse, non-exhaustive probe (one seed per
dataset, one learning rate).

### 1.5 The production forecaster is not degenerate (dev data only)

### T-A6 real dev data (<= 2012-12-31) with the saved calibration checkpoints; validation 2011-2012, SPY/IEF/GLD, 497 days each
| model | QLIKE equal-asset | SPY | IEF | GLD | median f/y SPY | IEF | GLD |
|---|---:|---:|---:|---:|---:|---:|---:|
| lstm5 | 0.3986 | 0.363 | 0.334 | 0.499 | 1.04 | 1.82 | 1.18 |
| lstm10 | 0.4429 | 0.436 | 0.322 | 0.571 | 0.87 | 1.75 | 0.98 |
| lstm20 | 0.4163 | 0.376 | 0.301 | 0.572 | 0.91 | 1.63 | 1.09 |
| ewma | 0.3852 | 0.442 | 0.280 | 0.433 | 1.15 | 1.30 | 1.41 |
| har | 0.3678 | 0.398 | 0.280 | 0.426 | 1.48 | 1.42 | 1.63 |
| const | 1.0391 | 1.322 | 0.718 | 1.077 | 0.70 | 3.81 | 0.70 |

Training windows 49904, steps/epoch 195, mean log-target -8.236.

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

### T-B1 generator checks (500 independent daily-sum datasets unless noted)
- quote_is_holding_week_sigma: True
- independent_equals_repo: True
- empirical_stay_prob: 0.9006618181818182
- share_high_state: 0.49815942028985505
- mean_weekly_return_low_state: 0.0009839747513964339
- mean_weekly_return_high_state: 0.0008915111818295629
- sd_weekly_return_low_state: 0.004005406120145204
- sd_weekly_return_high_state: 0.08022470254974146
- return_on_lag_return: {'slope': -0.0005918226766889437, 't': -0.38007915053665353}
- return_on_holding_week_sigma: {'slope': -0.00130342022488104, 't': -0.5611108923245254}
- return_on_prev_week_sigma: {'slope': -0.0029879882411083807, 't': -1.2863049905193533}
- corr_sq_return_with_holding_sigma_sq: 0.4385170941999615
- corr_abs_return_with_holding_sigma: 0.6619899082918164
- lag1_autocorr_abs_return: 0.5590744692824658
- R2_sq_return_on_sigma_sq: 0.1922972419055779
- HAR_vs_holding_sigma_corr_mean_over_20_test_sets: 0.6696184568614473
- HAR_mean_forecast_high_vs_low_state: [0.06666881441254423, 0.04436397324628015]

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

### T-B2 oracle A1b policy (cash fraction rule c_low/c_high by true holding-week state; risky split equally)
Registered 20 datasets, 96 test weeks. MC = 1000 fresh groups of 20 datasets.
| lambda | rule | (c_low,c_high) | mean dCEQ (reg-20) | SE | mean/SE | passes >2SE | MC E[d] | MC SD/dataset | MC P(pass) |
|---:|---|---|---:|---:|---:|:--:|---:|---:|---:|
| 0.5 | loss-optimal (pop., 1500 datasets) | (0.0, 0.38) | 0.0015 | 0.0056 | 0.26 | no | 0.0059 | 0.0226 | 0.224 |
| 0.5 | hindsight on the 20 test sets | (0.0, 0.0) | 0.0068 | 0.0108 | 0.63 | no | -0.0005 | 0.0434 | 0.028 |
| 0.5 | selected on 20 training periods | (0.0, 0.22) | 0.0049 | 0.0015 | 3.32 | yes | 0.0042 | 0.0060 | 0.853 |
| 0.5 | state-blind constant cash | (0.04, 0.04) | 0.0060 | 0.0091 | 0.66 | no | -0.0002 | 0.0365 | 0.030 |
| 1.0 | loss-optimal (pop., 1500 datasets) | (0.0, 0.7) | 0.0050 | 0.0192 | 0.26 | no | 0.0182 | 0.0778 | 0.177 |
| 1.0 | hindsight on the 20 test sets | (0.0, 0.48) | 0.0079 | 0.0097 | 0.82 | no | 0.0143 | 0.0398 | 0.363 |
| 1.0 | selected on 20 training periods | (0.0, 0.6) | 0.0071 | 0.0149 | 0.48 | no | 0.0171 | 0.0605 | 0.250 |
| 1.0 | state-blind constant cash | (0.52, 0.52) | -0.0011 | 0.0116 | -0.10 | no | 0.0060 | 0.0470 | 0.084 |
| 2.0 | loss-optimal (pop., 1500 datasets) | (0.0, 0.84) | 0.0346 | 0.0247 | 1.40 | no | 0.0478 | 0.1027 | 0.550 |
| 2.0 | hindsight on the 20 test sets | (0.0, 0.74) | 0.0358 | 0.0204 | 1.75 | no | 0.0459 | 0.0855 | 0.664 |
| 2.0 | selected on 20 training periods | (0.0, 0.8) | 0.0354 | 0.0230 | 1.54 | no | 0.0473 | 0.0958 | 0.596 |
| 2.0 | state-blind constant cash | (0.76, 0.76) | 0.0228 | 0.0216 | 1.05 | no | 0.0328 | 0.0899 | 0.370 |
| 5.0 | loss-optimal (pop., 1500 datasets) | (0.0, 0.94) | 0.1390 | 0.0283 | 4.91 | yes | 0.1408 | 0.1276 | 0.998 |
| 5.0 | hindsight on the 20 test sets | (0.0, 0.9) | 0.1396 | 0.0267 | 5.23 | yes | 0.1401 | 0.1211 | 0.999 |
| 5.0 | selected on 20 training periods | (0.0, 0.92) | 0.1394 | 0.0275 | 5.07 | yes | 0.1406 | 0.1243 | 0.999 |
| 5.0 | state-blind constant cash | (0.9, 0.9) | 0.1246 | 0.0275 | 4.54 | yes | 0.1245 | 0.1233 | 0.996 |

[F] At the registered λ = 0.5 the loss-optimal oracle gains **0.0015 (SE 0.0056)** on the registered datasets
(mean/SE = 0.26 — fails) with an expected gain of ≈ 0.006 per year and P(pass) = **0.22**. [F] The state-blind
rule is worth nothing in expectation (−0.0002): all gain comes from state-contingent exposure. [F] The
loss-optimal rule's SD per dataset (0.023) is mostly from the high-vol state where it differs from the anchor.
[F] The pass probability is hypersensitive to the rule, because the criterion rewards *low variance of the
difference to the anchor*, not skill:

### T-B3 power map, lambda 0.5 (c_low = 0 row; 1000 groups x 20 datasets)
| c_high | E[d] | SD/dataset | P(mean > 2SE) |
|---:|---:|---:|---:|
| 0.0 | -0.0003 | 0.0431 | 0.035 |
| 0.1 | 0.0021 | 0.0260 | 0.062 |
| 0.2 | 0.0039 | 0.0091 | 0.484 |
| 0.3 | 0.0051 | 0.0090 | 0.714 |
| 0.4 | 0.0058 | 0.0259 | 0.174 |
| 0.5 | 0.0060 | 0.0430 | 0.095 |
| 0.6 | 0.0056 | 0.0602 | 0.067 |
| 0.7 | 0.0046 | 0.0774 | 0.054 |
| 0.8 | 0.0031 | 0.0946 | 0.044 |
| 0.9 | 0.0011 | 0.1118 | 0.032 |
| 1.0 | -0.0015 | 0.1291 | 0.027 |

Best-power rule by lambda (grid step 0.1): lambda 0.5: (0.0,0.3) E=0.0051 SD=0.0090 P=0.714; lambda 1.0: (0.0,0.3) E=0.0071 SD=0.0089 P=0.938; lambda 2.0: (0.0,0.3) E=0.0111 SD=0.0089 P=1.000; lambda 5.0: (0.0,0.3) E=0.0231 SD=0.0102 P=1.000

[F] A rule that is all-in in the low-vol state and equals the anchor's 25 % cash in the high-vol state is
almost noise-free (SD 0.009) and has P(pass) 0.71 (grid) / 0.85 (train-selected, which passes the registered 20:
0.0049, SE 0.0015, ratio 3.3). [F] At λ = 5 the oracle passes with probability ≈ 0.998–1.0 (mean 0.139, SE 0.028),
λ = 2 ≈ 0.55–0.66, λ = 1 ≈ 0.18–0.36. Information only, as requested.
[I] The control becomes informative only at large λ; at the registered 0.5 the exploitable edge (risk-timing
between 0.004 and 0.08 weekly vol, when the premium is 0.001 and the penalty `λ·var` is tiny in the low state) is
~0.4–0.6 %/yr.

### 2.4 The learned Linear policy

### T-B4 learned Linear controllers on the same 20 datasets (refits with repo fit_policy; diagnostics)
| variant | mean dCEQ | SE | mean/SE | SD/dataset |
|---|---:|---:|---:|---:|
| repo_A1a | 0.0181 | 0.0248 | 0.73 | 0.1111 |
| repo_A1b | 0.0329 | 0.0390 | 0.84 | 0.1743 |
| zscore_all_A1b | -0.0022 | 0.0374 | -0.06 | 0.1671 |
| risk_only_zscore_A1b | 0.0389 | 0.0396 | 0.98 | 0.1771 |
| vix_only_zscore_A1b | 0.0187 | 0.0423 | 0.44 | 0.1892 |
| risk_only_raw_A1b | 0.0206 | 0.0498 | 0.41 | 0.2226 |

Independent replay of the stored allocations: A1a: mean 0.018073, SE 0.024846, max|diff vs stored| 8.3e-17; A1b: mean 0.032876, SE 0.038974, max|diff vs stored| 5.6e-17

[F] Replay of the repo's `fit_policy` reproduces the stored A1a/A1b numbers exactly (bit-for-bit deltas).
[F] Per-dataset SD of the learned A1b delta is **0.174** (SE 0.039) vs the oracle's 0.006–0.023: the learned policy
is 8–30× noisier. Z-scoring all inputs (−0.002), using only the 4 risk features (0.039), only the VIX feature
(0.019), or raw risk features (0.021) all fail by the same margin; no variant changes the picture. [F] The stored
allocations show why:

### T-B5 what the stored A1b allocations do (test weeks, by true state)
| seed | mean cash, low-vol weeks | mean cash, high-vol weeks | corr(cash, high-vol) | mean max single-asset weight | weeks with max weight > 0.99 |
|---:|---:|---:|---:|---:|---:|
| 1000 | 0.091 | 0.000 | -0.96 | 0.60 | 0 |
| 1001 | 0.103 | 0.000 | -0.99 | 0.82 | 68 |
| 1002 | 0.046 | 0.000 | -0.98 | 0.62 | 0 |
| 1003 | 0.123 | 0.266 | 0.56 | 0.50 | 0 |
| 1004 | 0.047 | 0.000 | -0.96 | 0.55 | 0 |
| 1005 | 0.106 | 0.000 | -0.97 | 0.59 | 0 |
| 1006 | 0.081 | 0.000 | -0.87 | 0.70 | 0 |
| 1007 | 0.127 | 0.000 | -0.98 | 0.73 | 50 |
| 1008 | 0.126 | 0.488 | 0.80 | 0.48 | 0 |
| 1009 | 0.107 | 0.226 | 0.58 | 0.58 | 0 |
| 1010 | 0.112 | 0.000 | -0.99 | 0.65 | 0 |
| 1011 | 0.091 | 0.000 | -0.96 | 0.58 | 0 |
| 1012 | 0.149 | 0.569 | 0.78 | 0.46 | 0 |
| 1013 | 0.061 | 0.000 | -0.97 | 0.64 | 0 |
| 1014 | 0.066 | 0.000 | -0.94 | 0.70 | 0 |
| 1015 | 0.150 | 0.397 | 0.44 | 0.58 | 0 |
| 1016 | 0.144 | 0.430 | 0.68 | 0.50 | 0 |
| 1017 | 0.095 | 0.000 | -0.94 | 0.59 | 0 |
| 1018 | 0.105 | 0.000 | -0.94 | 0.59 | 0 |
| 1019 | 0.069 | 0.000 | -0.96 | 0.68 | 0 |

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
