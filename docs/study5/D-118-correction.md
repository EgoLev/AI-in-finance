# Correction to the D-118 Positive-Control Justification (D-120)

This note corrects the scientific framing of decision **D-118** (`docs/course/DECISIONS.md` and
`docs/study5/PROTOCOL.md` section 10) without altering any locked core file (`configs/study5.yaml`,
`docs/study5/PROTOCOL.md`, `configs/study5.lock`) or the saved synthetic evidence
(`docs/study5/oracle-power-D118.json`). **`RESULTS.md` must cite this correction prominently.**

## What D-118 overstated

D-118 argued that the initial `planted_ic = 0.05` positive control was "under-powered by design"
because the `exact_ceq_simplex` policy in `docs/study5/oracle-power-D118.json` passed only 56.0% of
100 replicates (60.0% of the 20 control seeds, `P(Binom(20, 0.56) >= 16) = 2.3%`).

That framing is **incorrect as a power upper bound**:

1. **`exact_ceq_simplex` is a single-period, cost-ignoring CEQ surrogate**, not an upper bound on
   multi-period net-of-cost test power. By maximising single-week expected CEQ without penalising
   turnover or multi-period variance of the paired difference against `1/N`, it concentrates heavily
   (`mean_l1 = 1.833`, `mean_turnover = 1.110`), producing a high mean gain (`+0.0826`) paired with
   large replicate-to-replicate variance (`sd_delta_ceq = 0.0463`) and lower statistical power.
2. **The very same saved evidence (`docs/study5/oracle-power-D118.json`) shows a diversified policy
   passing easily at `planted_ic = 0.05`.** Specifically, `softmax_4_rank21d` (using only the
   ranked 21-day return feature with temperature 4) achieves:
   - **98.0% pass rate** over 100 replicates (`p_pass_16_of_20 = 99.996%`),
   - **95.0% pass rate** (19/20) on the exact 20 control seeds (`100..119`),
   - `mean_l1 = 0.865`, `mean_turnover = 0.524`, `mean_delta_ceq = +0.0436`, `sd_delta_ceq = 0.0124`.

## Corrected reading

- The original `planted_ic = 0.05` positive control **was achievable** by a diversified policy.
- It was failed by neural allocators (`A1`, `M1`, `M2`, `M3`, `M5a`, `M5b`, and partially `A1-S`)
  whose CEQ training objective drives them into concentrated, higher-turnover, lower-power
  portfolios on the 20-asset synthetic panel.
- Raising `controls.generator.planted_ic` from `0.05` to `0.10` in D-118 is therefore disclosed
  honestly as an **owner-approved post-failure amendment** applied while pre-test (1990-1999) and
  test (2000-2025) remained strictly unopened.
- **No further recalibration of the controls is permitted.** Any model that fails `controls` or
  `controls_l` at `planted_ic = 0.10` with its frozen recipe stays excluded.
