# Synthesis: Studies 1 and 2 against the course recipe

Neutral, evidence-based summary. Every number is traced to an artifact. Status labels:

- **Study 1 (v1.0/v1.1).** The protocol and primary evaluation were pre-registered and frozen at
  `protocol-freeze` (the v0.10/v0.11 control amendments were made before any real out-of-sample data,
  see section 3). Version v1.1 added post-hoc polish that is labelled as such.
- **Study 2.** Registered evaluation of A1a and the confirmation K in `docs/study2/RESULTS.md`. A1a
  numbers carry the label *hard stop 4 triggered; pre-registered leak checks passed; released under
  D-067*. K numbers carry *sleeve C = EWC under D-072 (EWJ and EWU failed the split check; EWC passed;
  selection by data eligibility only)*. Study 2 was designed after seeing Study 1, so its 2013-2026
  evidence is weaker; the protocol names sealed K as the decisive confirmation, and K tests a sleeve-C
  substitution in the same historical period, not new time.
- **Post-hoc.** Items from `docs/study2/POSTHOC.md` are exploratory, descriptive and unadjusted.

The six-step recipe used below (1 problem, 2 model, 3 data including quantity, 4 challenges: noise,
non-stationarity, overfitting, 5 training and pipeline, 6 robustness) and the two course points (deep
learning excels with plentiful or simulable data and high signal-to-noise; it struggles with scarce,
noisy, non-stationary data) were supplied for this task. They are not in the repository, whose own
`docs/COURSE_CONCEPTS.md` numbers a different tuning recipe (its step 6 is a small hyperparameter
search). Mapping the studies to the supplied recipe is this document's own reading.

## 1. Main numbers

Registered inference is marked **[registered]**; everything else is descriptive. Sample: 722 weekly
out-of-sample decisions 2013-2026, 5 bp, lambda 0.5.

| Quantity | Value | Status | Source |
|---|---|---|---|
| Study 1: Transformer 10-seed ensemble minus fitted static mix | dSharpe +0.032 [-0.076, 0.138]; dCEQ +0.003 [-0.012, 0.018]; placebo percentiles 86.5 / 97.5 | [registered] Study 1 primary; intervals include zero | `results/final/primary.json` |
| Study 1 levels (Sharpe): equal sleeves / fitted static / Transformer 10-seed | 0.800 / 0.615 / 0.647 | descriptive | `results/final/ladder.csv`; RESULTS section 5 |
| A1a (D-067 label): Transformer 5-seed minus 1/N anchor | dSharpe -0.131 [-0.373, 0.121], p 0.303; dCEQ +0.019 [-0.018, 0.052], p 0.297 | [registered] Study 2 primary; neither endpoint significant | RESULTS section 3 |
| A1a Transformer 5-seed minus the matched Study 1 Transformer 5-seed ensemble (seeds 0-4) (Holm-26 slot 2) | dSharpe +0.004, dCEQ -0.004; Holm-26 p 1.0 for both | [registered] | RESULTS section 5 |
| K (EWC, D-072): Transformer 5-seed minus K anchor | dSharpe -0.282 [-0.532, 0.022], Holm-2 p 0.096; dCEQ -0.019 [-0.061, 0.016], p 0.335; verdict mixed/no support | [registered] K family | RESULTS section 6 |
| Forecast tests (daily; separate from the weekly controllers) | LSTM worse than HAR-RV on QLIKE for all three ETFs (Holm-12 adjusted p 0.025, 7e-19, 1.5e-4); better on log-MSE for SPY and GLD, worse for IEF | [registered] Holm-12 tests | RESULTS section 7 |
| Forecast levels, equal-asset QLIKE (lower is better) | HAR-RV 0.413, EWMA 0.433, LSTM 0.520 | descriptive aggregate | RESULTS section 7 |
| Post-hoc 2A: vol-managed SPY vs SPY (A1a-sample inputs, D-067 label) | Sharpe 0.68-0.70 vs 0.81; max drawdown 0.15-0.18 vs 0.32; no HAC alpha distinguishable from 0 | post-hoc, descriptive, unadjusted | POSTHOC 2A |
| Post-hoc 2B: robust static anchors vs fitted static (A1a-sample inputs, D-067 label) | all 95% CIs include 0; 1/N has the highest Sharpe (0.800), the fitted static the highest CEQ (0.097); Michaud not executed (about 5.5-6.1 h projected) | post-hoc, descriptive, unadjusted | POSTHOC 2B |

## 2. The six steps, for both studies

| Step | Study 1 | Study 2 | Evidence |
|---|---|---|---|
| 1. Problem | Do learned weekly controllers that reweight three fixed sleeves (A/B/C over SPY, IEF, GLD, SHY) beat a fitted static mix after costs, out of sample? | Does the same control problem change when the anchor is the interior 1/N mix (A1a: four controllers, seeds 0-4)? Does the sleeve-C swap transfer (K: Linear and Transformer)? Neither policy used a risk forecast | `docs/PROTOCOL.md`; `docs/study2/PROTOCOL.md` D-066 |
| 2. Model | Linear, MLP, Transformer, Linear-flat (MLP-flat and LSTM excluded by controls); residual policy around a frozen anchor with zero-initialized last layer and simplex projection; baseline sizes 108 / 1,251 / 12,771 / 6,303 parameters (35 inputs, 3 sleeves) | Same controllers with the equal-weight anchor. Separately, a daily volatility forecaster (EWMA, HAR-RV, pooled LSTM) was evaluated as a secondary result; the registered HAR-RV fallback applied to the withdrawn risk-input design (A1b, with dependent A1c, withdrawn after the Linear risk-control failure, D-064/D-066) | `docs/study2/feasibility.json` `baseline_parameters`; D-063, D-066 |
| 3. Data, including quantity | Daily ETF total returns from 2005; about 350 weekly training decisions in the first (2013) fold, 1,029 by 2026; 722 OOS weeks | Same weekly data for the controllers. The forecaster is a different pipeline: 51,315 (2013 fold) to 60,471 (2026 fold) pooled training windows of daily series, scored on 3,484 daily dates per ETF | HANDOVER (351 rows); `results/study2/runs/A1a/units/2026-transformer-0/complete.json` (1,029 rows); forecaster unit receipts; RESULTS section 7 |
| 4. Challenges | Noise and overfitting: synthetic pure-noise control for Linear, mean dSharpe -0.086 (SE 0.036). Non-stationarity: expanding annual folds, a fixed 2022 case year. Calibration: optimizer and epoch settings chosen on a 2011-2012 validation window after fitting on earlier development data; lambda chosen on all development decisions (data to 2012 only) | A1a noise control for Linear: mean -0.905 (SE 0.138). The fitted static mix moves between corner allocations from fold to fold (POSTHOC 2B), compatible with estimation error or changing regimes | `results/controls/t06.json`; `docs/PROTOCOL.md` section 9; D-068/D-069 |
| 5. Training and pipeline | Full-batch, float64, deterministic CPU, seeds 0-9, annual refits, one shared simulator, frozen tests, immutable runs | Seeds 0-4; human-launched supervised runs on one host; sealed confirmation with receipts; independent numpy recomputation of selected evaluation results | AGENTS.md; `docs/governance/agentic-research.md`; RESULTS section 10 |
| 6. Robustness | Placebo (1,000 AR(1) draws), cost 2/10 bp, block 4/13, weekday paths, 2022 case, leakage and poisoning tests | Placebo and hard stop 4 (tripped for A1a, then reviewed), block sensitivities, K transfer test, integrity audit (93 of 96 checks), Codex reviews of Phases 1-3 | `results/final/`; RESULTS sections 2-4; `docs/review/` |

## 3. The course points against the evidence

**Where deep learning is said to excel (plentiful or simulable data, high signal-to-noise).** The
synthetic positive controls fit this description: with simulated data and a built-in signal the
Transformer beat the last-day MLP on the sequence control (Study 1: dSharpe +2.085 against -0.000024,
`results/controls/t06.json`; A1a, selected settings: +1.506 against -0.324, D-069), and the models fit
a small sample in the overfit control. Qualification: the Study 1 sequence control first failed
(hard stop 3). It passed after the conditional positional-initialization step of the human-authorized
v0.10 amendment (D-024), and the v0.11 amendments (D-025 to D-031) settled the remaining control
rules, exclusions and calibration, all before any real out-of-sample data. This shows the architecture
can learn a simulated sequence signal, not that the controls were passed on the first design.

**Where it is said to struggle (scarce, noisy, non-stationary data).** The real problem fits that
description, and the results are compatible with it, without identifying the cause:

- *Scarcity.* The first fold trains on about 350 weekly decisions, and the baseline Transformer has
  12,771 parameters (about 36 per training row). In the registered tests, the Study 1 Transformer
  improved on the static mix in point estimate on both endpoints (dSharpe +0.032, dCEQ +0.003), and the
  A1a Transformer was lower than 1/N on Sharpe (-0.131) and higher on CEQ (+0.019). In every case the
  interval includes zero, so the tests did not establish improvement or deterioration; they also do not
  establish equivalence.
- *Noise.* The synthetic pure-noise controls show an overfitting cost for Linear (Study 1 -0.086
  dSharpe, SE 0.036; A1a -0.905, SE 0.138). On real data the A1a placebo gate tripped on ten CEQ
  placebo-percentile entries above the 99th percentile; the placebo is centred on 1/N, so a tilt away
  from 1/N can trip it (D-067 M1). The Transformer's HAC beta to SPY excess returns was 0.35
  (descriptive); that regression does not isolate the effect of the tilt.
- *Non-stationarity.* The fitted static mix changes by fold (post-hoc 2B), which is compatible with
  estimation error or changing regimes. In K, the Transformer is below its anchor on both endpoints
  (dSharpe -0.282, dCEQ -0.019; mixed/no support); one sleeve-C swap in the same period is a narrow test.
- *Forecasting.* The LSTM did not beat HAR-RV on QLIKE for any of three ETFs (Holm-12) yet beat it on
  log-MSE for SPY and GLD: the ranking depends on the loss. A historical synthetic gap (-7.5066) was
  diagnosed as an optimizer-budget artefact, not as evidence about LSTM skill (D-066). The forecaster
  was trained on far more windows (51,315-60,471 pooled daily windows) than the weekly controllers had
  rows, so scarcity does not apply to it in the same way.

**Simple versus complex.** 1/N has Sharpe 0.800, against 0.615 for the fitted static mix and 0.669 for
the A1a Transformer (descriptive levels), in line with the estimation-error literature (DeMiguel et
al. 2009) as a pattern, not as a test: the registered interval for the A1a Transformer against 1/N
includes zero. The post-hoc robust anchors point the same way (less estimated anchors have higher
Sharpe) but none is distinguishable from the fitted static mix.

## 4. What the evidence does not show

- It does not show that deep learning cannot add value in finance: one asset set (four ETFs and three
  sleeves), one 2013-2026 period, a weekly horizon and five to ten seeds; other targets, data and
  longer histories were not tested.
- Absence of significance is not evidence of equivalence. The registered 95% intervals have half-widths
  of about 0.11 (Study 1 primary, Sharpe), 0.16 (matched Study 1 comparison), 0.25 (A1a primary) and
  0.28 (K), so effects of those sizes cannot be excluded.
- Study 2 was designed after seeing Study 1; A1a was released after a tripped hard stop; K uses a
  market substituted after the freeze (D-072) and tests a sleeve-C swap in the same period.
- The post-hoc analyses are descriptive and unadjusted; the Michaud sub-task was not run.
- The course mapping is this document's reading of recipe definitions supplied for the task.

## 5. Where the evidence is strong

Process evidence is strong: frozen protocols and hashes; pre-declared hard stops that triggered and
were handled in the open; independent audits; an independent numpy-only recomputation that reproduced
selected registered evaluation results from the saved outputs; an integrity audit with 93 of 96
checks passing and two disclosed issues (the forecaster manifest recorded a dirty tree at launch, and
post-freeze changes under `tests/study2`); and read-only Codex reviews of Phases 1 and 2 (and this
phase), recorded in `docs/review/`. Study 2 runs are bound to one host and checkout (D-067 M2). These
support confidence in the reported numbers, not any claim that the learned controllers outperform.

## Files cited
`docs/study2/RESULTS.md`; `docs/study2/POSTHOC.md`; `docs/study2/PROTOCOL.md`;
`docs/study2/DECISIONS.md`; `docs/study2/feasibility.json`; `docs/governance/agentic-research.md`;
`docs/review/codex-phase1.md`, `codex-phase2.md`, `codex-phase3.md`; `docs/COURSE_CONCEPTS.md`;
`docs/PROTOCOL.md`; `results/final/primary.json`; `results/final/ladder.csv`;
`results/controls/t06.json`; `results/study2/evaluation/`; `results/study2/posthoc/`; HANDOVER.md.
