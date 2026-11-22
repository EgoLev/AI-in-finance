# A1 stage 1 feasibility

Draft only; no training or test-period performance statistics.

## Data metadata only

| Ticker | Rows | First | Last | SHA256 |
|---|---:|---|---|---|
| SPY | 5502 | 2005-01-03 | 2026-11-13 | `ebab1e3882a6e019c02aa622f8fb0075dbc2cd3fef9665a98a5b52d0ef36504d` |
| IEF | 5502 | 2005-01-03 | 2026-11-13 | `dae28c324636fe9c4e871ffe762ac0886deac40de36f936d9fc4e6ed0c9efb47` |
| GLD | 5502 | 2005-01-03 | 2026-11-13 | `33f3e7b2b6c1337100f17d907055cc55a3a8f9066f26e08a36fc32e887a9dbcb` |
| SHY | 5502 | 2005-01-03 | 2026-11-13 | `2b51e0cbb18858e3fa9c1ef913b424c92cf196556ee1a8a09b8fc664ba144579` |
| ^IRX | 5497 | 2005-01-03 | 2026-11-13 | `5fe485b5c69b6f0a5d1681b7325e844148126ec5ce163161a16ba8a57e5e789f` |
| ^VIX | 5504 | 2005-01-03 | 2026-11-13 | `70105b38c42561c0cc79ac180589c5f425aaa118dbece1a6733a76868147b1d3` |
| EFA | 5502 | 2005-01-03 | 2026-11-13 | `658a6aee773c5820b52706ab908ed4770d45f65ecf61c38133626198685ffce0` |
| EEM | 5502 | 2005-01-03 | 2026-11-13 | `7f2d91592bca80a484cc1b93bce69547efc6fa05a7d0775e35b9785d1461f110` |

Existing four-ETF/IRX snapshot supplies the original inputs and SHY cash asset. VIX is new. EFA/EEM remain sealed: only acquisition metadata and opaque hashes were checked. Exact confirmation calendars/corporate actions await unseal. No prices, returns, volatilities or test-period outcomes were summarized.

## Runtime method and uncertainty

Read only committed T09/T10 operational metadata, never raw runs or final research tables. Average all ten T09 seed durations within each model; scale linearly with saved training rows and epoch scenario. Multiply work by max(input ratio, output ratio, parameter ratio). Schedule the registered model/seed order greedily on RAM-feasible worker slots. Scale measured worker memory above its fixed process base by the maximum dimensional factor; retain the existing larger profile estimate, 25% RAM headroom, 1 GiB reserve and ceiling eleven. Add measured nonworker overhead, saved setup, a one-minute unmeasured HAR/preparation allowance per A1b fold, then the inherited 25% time margin. The allowance and dimensional scaling are planning assumptions, not measured bounds; sequence activation memory and changed optimization trajectories may differ. No new timing fit/probe was run.

T09 reference estimate 35.24 h was RAM constrained. T10 evidenced sessions >=9.009839 h are a lower bound with deliberate shutdowns, not a complete future runtime measurement. Historical-T10-RAM estimates reuse its final per-fold RAM observations, recomputing safe worker counts for the larger design. Constant-RAM cases assume that RAM remains free throughout; current-RAM is a transient desktop observation.

| Variant | Epoch assumption | RAM scenario | Hours | Workers min/max |
|---|---|---|---:|---|
| A1a | study1_selected | constant_4GiB | 31.51 | 1/3 |
| A1a | study1_selected | constant_6GiB | 16.77 | 2/6 |
| A1a | study1_selected | constant_8GiB | 11.94 | 3/8 |
| A1a | study1_selected | constant_10GiB | 8.95 | 4/10 |
| A1a | study1_selected | constant_12GiB | 7.87 | 6/11 |
| A1a | study1_selected | historical_T10_RAM | 11.64 | 2/8 |
| A1a | study1_selected | current_RAM_constant | 36.73 | 1/3 |
| A1a | all_upper_grid | constant_4GiB | 32.84 | 1/3 |
| A1a | all_upper_grid | constant_6GiB | 17.39 | 2/6 |
| A1a | all_upper_grid | constant_8GiB | 12.33 | 3/8 |
| A1a | all_upper_grid | constant_10GiB | 9.25 | 4/10 |
| A1a | all_upper_grid | constant_12GiB | 8.08 | 6/11 |
| A1a | all_upper_grid | historical_T10_RAM | 12.05 | 2/8 |
| A1a | all_upper_grid | current_RAM_constant | 38.30 | 1/3 |
| A1b | study1_selected | constant_4GiB | 53.01 | 1/2 |
| A1b | study1_selected | constant_6GiB | 30.08 | 1/4 |
| A1b | study1_selected | constant_8GiB | 22.66 | 2/6 |
| A1b | study1_selected | constant_10GiB | 17.19 | 3/8 |
| A1b | study1_selected | constant_12GiB | 13.86 | 4/10 |
| A1b | study1_selected | historical_T10_RAM | 24.84 | 1/6 |
| A1b | study1_selected | current_RAM_constant | 55.89 | 1/2 |
| A1b | all_upper_grid | constant_4GiB | 55.51 | 1/2 |
| A1b | all_upper_grid | constant_6GiB | 31.42 | 1/4 |
| A1b | all_upper_grid | constant_8GiB | 23.57 | 2/6 |
| A1b | all_upper_grid | constant_10GiB | 17.80 | 3/8 |
| A1b | all_upper_grid | constant_12GiB | 14.35 | 4/10 |
| A1b | all_upper_grid | historical_T10_RAM | 25.79 | 1/6 |
| A1b | all_upper_grid | current_RAM_constant | 58.53 | 1/2 |

The Study 1 epoch scenario is an estimating assumption, not selected A1 settings. The all-upper-grid case retains the full allowed checkpoints; actual settings require separate dev-only calibration. Figures cover one base walk-forward per variant, not calibration, controls, weekday fits or the two confirmation runs. Confirmation adds two A1b-sized runs and their own preprocessing, with the same frozen settings.

## Options for human review — none chosen

- Preserve the design and use human-launched multi-night sessions with the T10 supervisor, sleep inhibition, OS process-tree cleanup, atomic completion/resume and separate A1 namespaces.
- Free RAM/close other applications and let the inherited RAM rule choose safe CPU workers; one thread each, never GPU/float32. Consider a compatible higher-RAM CPU host only with determinism verification, not unmeasured promised speedups.
- Fewer Linear/MLP epochs require an explicit pre-freeze design amendment; do not choose them from this estimate or silently override calibration. Transformer cost may dominate.

The ~10-hour flag is a planning trigger; the inherited eight-hour execution stop still requires human resolution for A1. Stage 1 stops for review regardless.

