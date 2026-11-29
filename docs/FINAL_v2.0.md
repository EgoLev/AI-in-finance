# Final summary: does deep learning improve weekly portfolio allocation?

Single grader-facing summary of the project (frozen for presentation, v2.0). Registered numeric
tokens below are matched to their committed artifacts by `tests/integration/test_final_claims.py`
(registry: `docs/final_claims.json`; it checks values and token coverage, not the pairing of
interval endpoints, which was reviewed by hand). Nothing here was newly computed. Status labels used throughout:
**pre-registered** (frozen protocol, evaluated as frozen), **descriptive** (reported, not
registered inference), **post-hoc** (chosen after seeing results; unadjusted), **draft, not
executed** (design only).

## 1. Research question

Does a neural controller that reweights three fixed rule-based strategy sleeves each week (A
time-series momentum, B inverse volatility, C passive equity) over SPY, IEF, GLD and SHY add
out-of-sample value beyond a simple or train-only optimized anchor, net of costs? Course context:
deep learning is said to excel with plentiful or simulable data and a high signal-to-noise ratio,
and to struggle with scarce, noisy, non-stationary data. Weekly ETF allocation is the second
kind of problem, so the project is a test of that claim, not a search for a winning model.

## 2. Study 1 (v1.0 and v1.1)

**Design (pre-registered, frozen at tag `protocol-freeze`).** Expanding-window walk-forward with
annual refits over 2013-2026 (14 folds, 722 weekly decisions), Linear, MLP, Transformer and
Linear-flat residual controllers around a frozen train-only static-optimal mix (last layer
zero-initialized, simplex projection, mean-variance training loss with lambda 0.5), 10 seeds, 5 bp
costs, one shared float64 CPU simulator, paired stationary bootstrap (mean block 8) and a placebo
null. MLP-flat and LSTM were excluded by their recorded control failures. Protocol:
[`docs/PROTOCOL.md`](PROTOCOL.md). Report: [`notebooks/report.html`](../notebooks/report.html).

**Primary result (pre-registered).** Transformer 10-seed ensemble minus the static-optimal mix:
ΔSharpe +0.032 (95% CI -0.076 to +0.138, placebo percentile 86.5) and annualized ΔCEQ +0.340
percentage points (95% CI -1.237 to +1.803, placebo percentile 97.5). Both intervals include zero,
so no improvement was detected; this is not evidence of equivalence.

**Levels (descriptive, Sharpe).** Equal sleeves 0.800, fitted static mix 0.615, Transformer
ensemble 0.647, SPY 0.811. Simple benchmarks have higher Sharpe than the optimized static mix.

**Controls (pre-registered gates).** Synthetic pure noise: Linear ΔSharpe -0.086 (SE 0.036), an
overfitting cost. Synthetic sequence signal: the Transformer improved by +2.085 against -0.000024
for the last-day MLP, after the human-authorized v0.10/v0.11 control amendments made before any
real out-of-sample data (D-024 to D-031).

**Predefined versus post-hoc.** The non-neural weekday sensitivity and the 2022 case study were
predefined robustness analyses in the frozen Study 1 protocol. The v1.1 extensions (extra
benchmarks, additional diagnostics, presentation material) are post-hoc, exploratory and labelled
so in `results/final/posthoc/`.

## 3. Study 2 (A1a, K, forecaster)

Study 2 was designed after seeing Study 1's 2013-2026 results, so its evidence on that period is
weaker; the sealed confirmation K was named the decisive test. Registered evaluation:
[`docs/study2/RESULTS.md`](study2/RESULTS.md); artifacts `results/study2/evaluation/`.

**A1a** (equal-weight 1/N anchor, Linear/MLP/Transformer/Linear-flat, seeds 0-4). Label:
**hard stop 4 triggered; pre-registered leak checks passed; released under D-067.** The frozen
suspicious-result gate tripped on ten CEQ placebo-percentile entries above the 99th percentile;
the human released the paths after future-poisoning checks (14 folds, 140 trained states) and
input-timing checks (722 decisions) passed. The placebo is centred on 1/N, so a tilt away from 1/N
can trip it.

| Pre-registered contrast (A1a, D-067 label) | Difference | 95% CI | Note |
|---|---|---|---|
| Transformer minus 1/N anchor, Sharpe | -0.131 | -0.373 to +0.121 | p 0.303 |
| Transformer minus 1/N anchor, CEQ | +0.019 | -0.018 to +0.052 | p 0.297 |
| Transformer minus matched Study 1 Transformer (seeds 0-4), Sharpe | +0.004 | -0.146 to +0.178 | Holm-26 p 1.0 |
| Transformer minus matched Study 1 Transformer (seeds 0-4), CEQ | -0.004 | -0.027 to +0.020 | Holm-26 p 1.0 |

Neither primary endpoint is significant, and the intervals include zero. CEQ is annualized and in decimal units, not percentage points.

**K (confirmation).** Label: **sleeve C = EWC under D-072**. The frozen protocol named EWJ. EWJ
(split 2016-11-07, ratio 0.25) and EWU (split 2016-11-07, ratio 0.5) failed the inherited split
check; EWC passed. Selection used data eligibility only, no performance statistic. This is a
post-freeze human amendment and tests a sleeve-C swap in the same historical period, not new time.
Transformer minus the K anchor: ΔSharpe -0.282 (95% CI -0.532 to +0.022, Holm-2 p 0.096), ΔCEQ
-0.019 (95% CI -0.061 to +0.016, Holm-adjusted p 0.335). Registered verdict: **mixed/no support**.

**Forecaster sub-result (secondary; no policy used it).** The pre-freeze nonlinear-GARCH control
failed, so the registered HAR-RV fallback applied. Daily QLIKE, equal-asset average (lower is
better): HAR-RV 0.413, EWMA 0.433, LSTM 0.520. The LSTM is worse than HAR-RV on QLIKE for all
three ETFs (Holm-12 p 0.025, 6.7e-19, 1.5e-4) but better on log-MSE for SPY and GLD, so the
ranking depends on the loss. An earlier synthetic gap (-7.5066) was an optimizer-budget artefact
(about 10 against about 975 steps), not evidence about the LSTM.

**Withdrawn: A1b and dependent A1c** (risk-forecast inputs). A1b failed the required Linear risk
control on the registered synthetic datasets (D-064), and the independent audit showed that control
had inadequate power for a loss-optimal risk rule at lambda 0.5 (D-066). Both were registered, not
executed; their Holm slots carry p = 1 and no A1b/A1c number exists.

**Integrity.** The integrity audit passed 93 of 96 checks; the three disclosed failures concern the
forecaster manifest (see section 7) and `tests/study2` (D-074). An independent numpy-only
recomputation (by a sub-agent of the same AI workflow, not a human team check) reproduced the A1a
primary contrast, the K contrast and the forecaster scores and tests (maximum difference 2.4e-17
for the Diebold-Mariano tests, 0.0 for levels and K). It does not cover every registered contrast.

## 4. Post-hoc analyses (exploratory, descriptive, unadjusted)

Source: [`docs/study2/POSTHOC.md`](study2/POSTHOC.md); A1a-sample inputs under the D-067 label.

- **2A volatility-managed SPY** (its inputs are the saved daily forecasts from the forecaster run
  whose manifest is `dirty: true`, see section 7) has Sharpe 0.68 to 0.70 against 0.81 for SPY and a lower maximum
  drawdown (0.15 to 0.18 against 0.32); no HAC alpha is distinguishable from zero.
- **2B robust static anchors:** all 95% CIs against the fitted static mix include zero; 1/N has the
  highest Sharpe (0.800) and the fitted static mix the highest CEQ (0.097). The Michaud resampled
  anchor was not executed (projected 5.5 to 6.1 hours exceeded the one-hour rule).

## 5. Synthesis with the course recipe

Detail and sources: [`docs/synthesis.md`](synthesis.md). The six-step recipe and the two course
points were supplied for this task; the mapping is our own reading.

| Step | Finding |
|---|---|
| 1 Problem | Weekly reweighting of three fixed sleeves vs a static or 1/N anchor, net of costs |
| 2 Model | Residual controllers (linear, MLP, Transformer) that start exactly at the anchor |
| 3 Data | About 350 weekly training rows in the first fold, 1,029 by 2026: scarce for 12,771 Transformer parameters |
| 4 Challenges | Noise and overfitting visible in the synthetic controls; the fitted mix changes by fold (an observation: estimation error or changing regimes) |
| 5 Pipeline | Frozen protocols, hashes, immutable runs, shared simulator, leakage and poisoning tests |
| 6 Robustness | Placebo, cost and block sensitivities, K transfer, integrity audit, independent recomputation |

Where deep learning is said to excel, our synthetic controls agree (a built-in signal is learned);
where it is said to struggle, the real-data results are compatible with that, without identifying
the cause. In the registered real-data allocation contrasts, complexity did not demonstrate a
detectable gain over the simple anchors; that is not evidence of equivalence, since the intervals
are wide.

## 6. Governance and the agentic workflow

LLM agents (Codex, Claude Code) wrote and reviewed most of the code under one policy file
([`AGENTS.md`](../AGENTS.md): ordered tasks, seven hard stops, frozen tests, conservative reading of
ambiguity logged as `[auto]` decisions). Controls that mattered: frozen protocol with hashes,
hard stops that triggered and were handled in the open (hard stop 3 in Study 1, hard stop 4 in
A1a), human-only launches of long runs, sealed confirmation data with receipts, independent audits,
and read-only Codex reviews recorded in `docs/review/`. Case study:
[`docs/governance/agentic-research.md`](governance/agentic-research.md). LLM contributions and the
verification status: [`docs/LLM_USE.md`](LLM_USE.md).

## 7. Limitations

- One asset set, one period, weekly horizon, five to ten seeds; other data and targets untested.
- Absence of significance is not equivalence; the registered intervals are wide.
- Study 2 was designed after seeing Study 1; A1a was released after a tripped hard stop; K used a
  substituted market (D-072) in the same historical period.
- **Forecaster manifest `dirty: true`.** The forecaster-evaluation manifest recorded an uncommitted
  tree at launch. Two separate facts: its recorded source hashes equal the frozen sources, and the
  exact uncommitted paths were not recorded (unknown). The limitation covers the provenance of the
  forecast scores and of the post-hoc 2A portfolios, which use those saved forecasts as inputs.
  Study 1, A1a and K did not use the forecasts (no policy did). It was not rerun.
- **`tests/study2` after the freeze.** On branch `study2`, eight test files were added and one
  pre-freeze test file, `test_seal.py`, was modified. On the presentation branch `final` the diff
  against the tag shows eleven additions and two modifications, because the merged Study 4 and Study 5 work
  added three tests and changed `test_feasibility_and_preservation.py`. In `test_seal.py`, two
  assertions of one test were changed to follow the human-created unseal receipt (D-074); the live
  test observes the decoder outcome, while the unchanged synthetic tests exercise invalid proofs.
  Its pass was observed in the original checkout, which holds the gitignored
  `results/study2/primary_complete.json`; a fresh clone contains only the archival copy under
  `results/study2/releases/`, so this test is not expected to pass there. Details are in the
  integrity section of [`docs/study2/RESULTS.md`](study2/RESULTS.md).
- Post-hoc analyses are descriptive; the Michaud analysis was not run.
- Study 2 runs are bound to one host and checkout.

## 8. Future work (registered design drafts, not executed)

By human decision (D-095) the project is frozen for presentation. These designs stopped at the
draft and preparatory stage: no model of Study 3, Study 4 or Study 5 was trained and no performance was evaluated.
Study 4 and Study 5 first-stage work did include data acquisition, audits and development-only parameter
estimates (no training). The latest revisions of all three drafts were not re-reviewed after their
fixes, and their open questions are unanswered.

- **Study 3 (A2):** pretraining controllers on synthetic scenarios.
  [`docs/archive/study3/PROTOCOL.md`](archive/study3/PROTOCOL.md), [`PLAN`](archive/study3/PLAN.md).
- **Study 4:** cross-sectional allocation across 49 US industries with a conditional autoencoder.
  [`docs/archive/study4/PROTOCOL.md`](archive/study4/PROTOCOL.md), [`PLAN`](archive/study4/PLAN.md).
- **Study 5:** deep hedging of a short 30-session at-the-money call on an SPY-like underlying.
  [`docs/archive/study5-deep-hedging/PROTOCOL.md`](archive/study5-deep-hedging/PROTOCOL.md),
  [`PLAN`](archive/study5-deep-hedging/PLAN.md). Archived on the branch `egor/continue` (D-096); a new
  Study 5 replaces this design there (`docs/study5/PROTOCOL.md`).

## 9. Where to look

| Need | Path |
|---|---|
| Study 1 report | `notebooks/report.html` (executed, offline) |
| Study 1 results | `results/final/` |
| Study 2 registered evaluation | `docs/study2/RESULTS.md`, `results/study2/evaluation/` |
| Post-hoc | `docs/study2/POSTHOC.md` |
| Synthesis | `docs/synthesis.md` |
| Reviews | `docs/review/` |
| Reproduction without retraining | `uv run python scripts/reproduce.py --report-only` |
