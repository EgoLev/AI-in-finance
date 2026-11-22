# Presentation outline

Post-hoc exploratory (not pre-registered)

Eleven slides for approximately fifteen minutes. This is an outline, not a slide file.

## Slide 1: Question and answer

- Can learned sleeve timing beat a static mix?
- No detectable primary increment; passive references are strong.

Figure: `wealth.png` (also SVG).

Exact values: ΔSharpe +0.03197; ΔCEQ +0.3398 pp.

Source artifact: `results/final/primary.json`.

Speaker notes: Open with the economic question and measured uncertainty. 1 minute.

## Slide 2: Data, sleeves and chronology

- Fixed momentum, inverse-volatility and SPY sleeves.
- Decision close, next-open execution; train history expands.

Figure: `design.png` (also SVG).

Exact values: 722 holdings; 2013-01-07 to 2026-11-09.

Source artifact: `results/final/primary.json`.

Speaker notes: Walk through one decision and one annual fold. 1.5 minutes.

## Slide 3: Integrity before results

- Train-only normalization; purged training exits.
- Frozen accounting tests, controls, immutable hashes and all seeds.

Figure: `design.png` (also SVG).

Exact values: CPU, float64; original source and protocol hashes retained.

Source artifact: `results/final/study_context.json; results/t10_manifest_summary.json`.

Speaker notes: Distinguish synthetic signal controls from real-market evidence. 1 minute.

## Slide 4: Primary estimate and uncertainty

- Both paired confidence intervals include zero.
- Use annualized CEQ percentage points, not weekly units.

Figure: `primary.png` (also SVG).

Exact values: Sharpe +0.03197 [-0.07570, +0.13755]; CEQ +0.3398 [-1.2369, +1.8026] pp.

Source artifact: `results/final/confidence_intervals.csv (Transformer/static, block=8)`.

Speaker notes: Explain paired stationary bootstrap; absence of detection is not proof of no signal. 1.5 minutes.

## Slide 5: Complexity ladder

- No detectable benefit from additional complexity.
- All seed ensembles retained; flattened Linear is secondary.

Figure: `ladder.png` (also SVG).

Exact values: Static Sharpe 0.6152; Linear Sharpe 0.6418; MLP Sharpe 0.6377; Transformer Sharpe 0.6472; Linear-flat Sharpe 0.6479

Source artifact: `results/final/ladder.csv; results/final/posthoc/benchmark_cis.csv`.

Speaker notes: The plotted CIs are common-static exploratory comparisons; adjacent registered CIs remain in the report. 1.5 minutes.

## Slide 6: Why not buy SPY?

- Show SPY, equal sleeves and balanced equity/bonds.
- Static optimization is a difficult benchmark estimation problem.

Figure: `wealth.png` (also SVG).

Exact values: SPY Sharpe 0.8114; Equal sleeves Sharpe 0.8004; 60/40 Sharpe 0.7941; Risk match Sharpe 0.7940

Source artifact: `results/final/posthoc/benchmarks.csv; benchmark_cis.csv`.

Speaker notes: Passive selection was not changed; additional inference is post-hoc and not multiplicity adjusted. 1.5 minutes.

## Slide 7: What did the static anchor learn?

- Anchor allocations move between folds.
- Training Sharpe is not an unbiased forecast of test Sharpe.

Figure: `static_anchor.png` (also SVG).

Exact values: Static Friday Sharpe 0.615; Monday 0.729.

Source artifact: `results/final/posthoc/static_anchor.csv; results/final/weekdays.csv`.

Speaker notes: Estimation error is consistent with the pattern, not causally established. Mention DeMiguel et al. 1 minute.

## Slide 8: Placebo and allocation intensity

- Registered performance null is preserved.
- It does not match the learned policy's allocation intensity.

Figure: `placebo.png` (also SVG).

Exact values: Performance percentiles 86.5% / 97.5%; mean L1 0.4752 vs 0.1823.

Source artifact: `results/final/primary.json; results/final/posthoc/analysis.json`.

Speaker notes: Distinguish the intensity rank from performance percentiles. Do not claim a redesigned placebo test. 1.5 minutes.

## Slide 9: Timing versus average tilt

- Fold-average allocations are a descriptive counterfactual.
- They use that fold's OOS weights and cannot be traded ex ante.

Figure: `transformer_heatmap.png` (also SVG).

Exact values: Timing ΔSharpe -0.0232, ΔCEQ -0.060 pp; tilt +0.0551, +0.400 pp.

Source artifact: `results/final/posthoc/timing_tilt.csv (full_path)`.

Speaker notes: This decomposes metrics, not causal mechanisms. Refer to HAC attribution table if asked. 1.5 minutes.

## Slide 10: Crisis case and robustness

- No Transformer B-to-A shift in the registered case.
- All costs, weekdays, folds and seeds remain available.

Figure: `case2022.png` (also SVG).

Exact values: 2022 net return: Transformer -15.90%, static -17.99%, Linear -17.34%.

Source artifact: `results/final/case2022_shifts.csv; posthoc/case2022.csv; weekdays.csv`.

Speaker notes: Use weekday_static.png as a backup figure. Case year is fixed, not selected for a favorable result. 1 minute.

## Slide 11: Conclusion, limitations and reproducibility

- No detectable learned timing value; complexity did not help.
- One dependent historical sample; saturation and unmatched placebo limit interpretation.
- Offline report reproduction; transparent human-relayed LLM contributions.

Figure: `primary.png` (also SVG).

Exact values: Original observed training-session time ≥9.009839 h.

Source artifact: `results/final/study_context.json; docs/LLM_USE.md`.

Speaker notes: Close on evidence and limitations, not a trading recommendation. Names and team verification remain pending. 1 minute.
