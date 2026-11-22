# Examiner preparation

Post-hoc exploratory (not pre-registered)

Artifact references below are relative to results/final unless a repository path is shown.

## 1. Why not buy SPY?

SPY Sharpe 0.8114 exceeds Transformer 0.6472. Both new paired SPY intervals are negative. The original question tested incremental timing, not superiority to equity. [posthoc/benchmarks.csv; benchmark_cis.csv]

## 2. Why is the static mix weak?

Utility optimization is not Sharpe maximization; estimated means/covariances and changing regimes can hurt OOS allocations. The pattern is consistent with estimation error, not its causal proof. [posthoc/static_anchor.csv; ladder.csv; DeMiguel et al. citation in posthoc/editorial.json]

## 3. Is the placebo comparable?

It uses the same anchor, projection and simulator, but mean L1 is 0.1823 vs Transformer 0.4752. It is not intensity matched; the null is retained, not tuned after inspection. [posthoc/analysis.json; primary.json]

## 4. Why weekly?

It is the pre-registered decision frequency, limiting turnover and matching the allocation question. There was no OOS frequency search; lower frequency also limits independent information. [docs/PROTOCOL.md schedule]

## 5. How is look-ahead prevented?

Date-guarded reads, causal feature tests, train-only normalization, purged exits, decision-close/next-open timing and frozen accounting judges. [docs/TEST_PLAN.md; verification.json]

## 6. Why a Transformer for three sleeves?

The temporal input, rather than output dimension, motivates attention. Last-day and flattened baselines test whether sequence structure adds value; current evidence does not detect it. [study_context.json; ladder.csv]

## 7. What would change the conclusion?

Independent prospective evidence under a new preregistration, with economically relevant increments and uncertainty excluding zero, could change it. Do not tune this OOS history or reinterpret a passing synthetic control as real alpha. [primary.json; docs/PROTOCOL.md]

## 8. How were LLMs used?

Claude supplied human-relayed, approved design/review/request texts; Codex implemented and verified repository work. Humans remain accountable, with team verification pending. [docs/LLM_USE.md; llm_use.md]

## 9. Does a CI containing zero prove no signal?

No. It bounds uncertainty under the registered resampling design; the sign of the incremental effect is not detected. Dependence and sample scarcity limit power. [primary.json; confidence_intervals.csv]

## 10. What is CEQ?

Annualized mean weekly net return minus the frozen lambda times sample return variance. It is a mean-variance utility approximation and differs from Sharpe. [study_context.json protocol; docs/DECISIONS.md D-042]

## 11. Why paired block bootstrap?

Identical indices preserve model/benchmark/risk-free pairing; geometric blocks retain short dependence. The registered block sensitivities are reported without choosing a favorable one. [primary.json bootstrap; confidence_intervals.csv]

## 12. Are seed ensembles selected?

No: average all admitted seed sleeve targets first, then simulate once. Every individual seed is reported; Linear and Linear-flat are identical across seeds by their deterministic zero-head setup. [ladder.csv; allocations.csv; D-022]

## 13. What does simplex saturation imply?

Exact vertices show concentrated decisions and flat projection regions; individual Transformer seeds are much more extreme than the ensemble. Ensembling smooths weights without establishing timing skill. [ladder.csv vertex_share; seed_distribution.csv]

## 14. Is fold-mean tilt tradable?

No: each fold's complete OOS target mean uses future decisions within that fold. It is explicitly descriptive. Both component differences telescope to the original increment, without causal identification. [posthoc/timing_tilt.csv; analysis.json]

## 15. Is the HAC intercept alpha?

It is a descriptive conditional intercept against one contemporaneous equity factor; omitted exposures and uncertainty remain. HAC uses Bartlett lag eight, no small-sample multiplier, and annualizes intercept/SE linearly. [posthoc/attribution.csv; D-048]

## 16. Did the model rotate B to A in the crisis?

Not Transformer: B stays zero throughout the registered case. C-to-A moves and mean weights are separate post-hoc descriptions, not evidence of foresight. [case2022_shifts.csv; posthoc/case2022.csv]

## 17. Were costs and weekdays selected?

No: all registered costs and non-neural weekdays remain. Monday holiday weeks can be skipped, so sample counts differ by the frozen calendar rule. [cost_sensitivity.csv; weekdays.csv; D-044]

## 18. Can a grader reproduce without the raw run?

Yes: committed final artifacts and snapshot suffice for report-only execution. Full training is a separate human command and was not run for polish. Original raw runs are gitignored. [README.md; scripts/reproduce.py]
