# Synthesis: Studies 1 and 2 against the course recipe

Neutral, evidence-based summary. Every number is traced to an artifact. Status labels:
**Study 1** (v1.0/v1.1): pre-registered, frozen at `protocol-freeze`, full walk-forward 2013-2026.
**Study 2**: registered evaluation of A1a and confirmation K in `docs/study2/RESULTS.md`;
A1a numbers carry the label *hard stop 4 triggered; pre-registered leak checks passed; released
under D-067*; K numbers carry *sleeve C = EWC under D-072 (EWJ and EWU failed the split check; EWC
passed; selection by data eligibility only)*. Study 2 was designed after seeing Study 1, so its
2013-2026 evidence is weaker; the protocol names K as the decisive confirmation.
**Post-hoc** items come from `docs/study2/POSTHOC.md` and are not pre-registered.

The six-step recipe used below (1 problem, 2 model, 3 data including quantity, 4 challenges:
noise, non-stationarity, overfitting, 5 training and pipeline, 6 robustness) and the two course
points (deep learning excels with plentiful or simulable data and high signal-to-noise; it struggles
with scarce, noisy, non-stationary data) were supplied for this task. They are not in the repository,
whose own `docs/COURSE_CONCEPTS.md` numbers a different tuning recipe (its step 6 is a small
hyperparameter search). Mapping the studies to the supplied recipe is this document's own reading.

## 1. Main numbers

| Quantity (2013-2026, 722 OOS weeks, 5 bp, lambda 0.5) | Value | Source |
|---|---|---|
| Study 1: Transformer 10-seed ensemble minus static optimal | dSharpe +0.032 [-0.076, 0.138]; dCEQ +0.003 [-0.012, 0.018]; placebo percentiles 86.5 / 97.5 | `results/final/primary.json` |
| Study 1 levels: equal sleeves / fitted static / Transformer | Sharpe 0.800 / 0.615 / 0.647 | `results/final/ladder.csv`; `docs/study2/RESULTS.md` section 5 |
| A1a (D-067 label): Transformer minus 1/N anchor | dSharpe -0.131 [-0.373, 0.121], p 0.303; dCEQ +0.019 [-0.018, 0.052], p 0.297 | RESULTS section 3 |
| A1a Transformer minus Study 1 Transformer (Holm-26 slot 2) | dSharpe +0.004, dCEQ -0.004; Holm p 1.0 both | RESULTS section 5 |
| K (EWC, D-072): Transformer minus K anchor | dSharpe -0.282 [-0.532, 0.022], Holm-2 p 0.096; dCEQ -0.019 [-0.061, 0.016], p 0.335; verdict mixed/no support | RESULTS section 6 |
| Forecasters, equal-asset QLIKE (lower is better) | HAR-RV 0.413, EWMA 0.433, LSTM 0.520; LSTM has lower log-MSE than HAR on SPY and GLD | RESULTS section 7 |
| Post-hoc: vol-managed SPY vs SPY | Sharpe 0.68-0.70 vs 0.81; max drawdown 0.15-0.18 vs 0.32; no HAC alpha distinguishable from 0 | POSTHOC 2A |
| Post-hoc: robust static anchors vs fitted static | all 95% CIs include 0; 1/N has the highest Sharpe (0.800), the fitted static the highest CEQ (0.097); Michaud not executed (about 5.5-6 h projected) | POSTHOC 2B |

## 2. The six steps, for both studies

| Step | Study 1 | Study 2 | Evidence |
|---|---|---|---|
| 1. Problem | Do learned controllers that reweight three fixed sleeves (A/B/C over SPY, IEF, GLD, SHY) beat a fitted static mix after costs, out of sample? | Does the same control problem improve when the anchor is the interior 1/N mix (A1a) and does a cross-market sleeve-C swap transfer (K)? | `docs/PROTOCOL.md`; `docs/study2/PROTOCOL.md` D-066 |
| 2. Model | Linear, MLP, Transformer, Linear-flat (MLP-flat and LSTM excluded by controls); residual policy around a frozen anchor, zero-initialized last layer, simplex projection; baseline sizes 108 / 1,251 / 12,771 / 6,303 parameters (35 inputs, 3 sleeves) | Same models and anchor change; an LSTM volatility forecaster evaluated separately (HAR-RV fallback for policies) | `docs/study2/feasibility.json` `baseline_parameters`; D-063 |
| 3. Data, including quantity | Daily ETF total returns 2005-2026, about 350 weekly training decisions in the first (2013) fold growing to about 1,000 by 2026; 722 OOS weeks | Same data; K swaps sleeve C; forecaster evaluated on about 3,480 daily scores per asset | HANDOVER (351 training rows, 2013 scratch); `results/study2/posthoc/robust_static.json` (1,029 rows, 2026); RESULTS section 7 |
| 4. Challenges | Noise: placebo and noise control. Non-stationarity: expanding annual folds, 2022 case. Overfitting: synthetic noise control mean dSharpe -0.086 (SE 0.036), calibration on 2011-2012 only | A1a noise control, Linear: mean -0.905 (SE 0.138); the fitted static mix moves between corner allocations from fold to fold (POSTHOC 2B) | HANDOVER Key numbers; D-068/D-069; POSTHOC |
| 5. Training and pipeline | Full-batch, float64, deterministic CPU, seeds 0-9, annual refits, one shared simulator, frozen tests, immutable runs | Seeds 0-4; human-launched supervised runs; sealed confirmation with receipts; independent numpy recomputation | AGENTS.md; `docs/governance/agentic-research.md`; RESULTS section 10 |
| 6. Robustness | Placebo (1,000 AR(1) draws), cost 2/10 bp, block 4/13, weekday paths, 2022 case, leakage and poisoning tests | Placebo and hard stop 4 (tripped for A1a and was reviewed), block sensitivities, K transfer test, integrity audit (93/96) and Codex review | `results/final/`; RESULTS sections 2-4 |

## 3. The course points against the evidence

**Where deep learning is said to excel (plentiful or simulable data, high signal-to-noise).** The
synthetic positive controls fit this description: with simulated data and a built-in signal the
Transformer beat the last-day MLP on the sequence control (Study 1: dSharpe +2.085 against -0.000024,
`results/controls/t06.json`; A1a, selected settings: +1.506 against -0.324, D-069), and the models fit
a small sample in the overfit control. Qualification: the Study 1 sequence control first failed and
was passed only after human design amendments made before any real out-of-sample data (D1 D-023 to
D-031), so it shows the architecture can learn a simulated sequence signal, not that the controls
were passed on the first design.

**Where it is said to struggle (scarce, noisy, non-stationary data).** The real problem fits that
description, and the observed results are consistent with it, without proving the cause:
- *Scarcity.* The first fold trains about 350 weekly decisions; the Transformer has 12,771 parameters
  at baseline, more than 30 per training row. Learned controllers did not beat simple anchors:
  Study 1's Transformer is statistically indistinguishable from the static mix (dSharpe +0.032,
  interval includes zero) and A1a's from 1/N (dSharpe -0.131, interval includes zero).
- *Noise.* The synthetic pure-noise controls show an overfitting cost (Study 1 -0.086 dSharpe,
  A1a Linear -0.905). On real data the A1a placebo gate tripped: ten CEQ placebo-percentile entries
  exceeded the 99th percentile, with the placebo centred on 1/N so that any tilt from 1/N can trip
  it; the tilt itself did not improve outcomes (A1a primary above; HAC beta to SPY of 0.35 for the
  Transformer, descriptive).
- *Non-stationarity.* The fitted static mix changes by fold (post-hoc 2B), and the K market,
  where A1a-style transfer was tested, shows the Transformer below its anchor (dSharpe -0.282; mixed/no
  support). One market swap is a narrow test.
- *Forecasting.* The LSTM did not beat HAR-RV on QLIKE for any of three ETFs (Holm-12), yet beat it on
  log-MSE for SPY and GLD: the ranking depends on the loss, and a historical synthetic gap (-7.5066)
  was diagnosed as an optimizer-budget artefact, not as evidence about LSTM skill (D-066).

**Simple versus complex.** The simple anchors are hard to beat in this sample: 1/N has Sharpe 0.800
against 0.615 for the fitted static mix and 0.669 for the A1a Transformer, in line with the
estimation-error literature (DeMiguel et al. 2009), though the intervals include zero for the
anchor-versus-model contrasts that were registered. The post-hoc robust anchors point the same way
(less estimated anchors have higher Sharpe) but none is distinguishable from the fitted static mix.

## 4. What the evidence does not show

- It does not show that deep learning cannot add value in finance: one asset set (four ETFs and
  three sleeves), one 2013-2026 period, weekly horizon, five to ten seeds, and unregistered
  alternatives (other targets, data, longer histories, more samples) remain open.
- Absence of significance is not evidence of equivalence; the registered contrasts have wide
  intervals (about +/-0.25 in Sharpe).
- Study 2 was designed after seeing Study 1, A1a was released after a tripped hard stop, and K uses
  a market substituted after the freeze; these limit how much weight the 2013-2026 evidence carries.
- The post-hoc analyses are descriptive and unadjusted; the Michaud sub-task was not run.
- The course mapping is the author's reading; the recipe definitions were supplied for this task.

## 5. Where the evidence is strong

Process evidence is strong and reproducible: frozen protocols and hashes, pre-declared hard stops that
actually triggered and were handled in the open, independent audits, an independent numpy-only
recomputation that matches the registered artifacts, and a second-model review of each phase
(`docs/governance/agentic-research.md`, `docs/review/`). These support confidence in the numbers
reported, not in any claim that the learned controllers outperform.

## Files cited
`docs/study2/RESULTS.md`; `docs/study2/POSTHOC.md`; `docs/study2/PROTOCOL.md`;
`docs/study2/DECISIONS.md`; `docs/study2/feasibility.json`; `docs/governance/agentic-research.md`;
`docs/COURSE_CONCEPTS.md`; `results/final/primary.json`; `results/final/ladder.csv`;
`results/controls/t06.json`; `results/study2/evaluation/`; `results/study2/posthoc/`; HANDOVER.md.
