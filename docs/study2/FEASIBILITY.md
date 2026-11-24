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
| TLT | 5502 | 2005-01-03 | 2026-11-13 | `82ec43d71f616d6ae56ec386a50dbeafced046f70673ecbf26115ce21bb42c90` |
| LQD | 5502 | 2005-01-03 | 2026-11-13 | `5b119b37b0dd18c85385b13c73c374f0d5e0df45c9ada5c5bb992a28b037f885` |
| DBC | 5227 | 2006-02-06 | 2026-11-13 | `e46d82393241613b6d1728f37df4216fd9af33b12e73e085f05081b3a8924708` |
| VNQ | 5502 | 2005-01-03 | 2026-11-13 | `f188a5968c6184517b9ecd7cd9d0687095ffa8cf0a355df84f89454fa52f355d` |
| French-market | 26338 | 1926-07-01 | 2026-09-30 | `f3c9bf5eed7e961a099fa8e2514eb6ccf23709ccde3746b4d77700332926151b` |
| French-industry49 | 26338 | 1926-07-01 | 2026-09-30 | `ca60280b3f3918eedd33586686987337323885cfab7d407beaa06582e8c68ec8` |
| EWJ | 5502 | 2005-01-03 | 2026-11-13 | `a0d5668151c4ebdc3c1f10f6be50d727caa45098ab43891249e737d4ca84fdde` |
| EWU | 5502 | 2005-01-03 | 2026-11-13 | `60d089e1db27d02490030bf879513bb22a8ea49a62676089db959796ee0e82bc` |
| EWC | 5502 | 2005-01-03 | 2026-11-13 | `c9d5836a8fbac05b0d990ec1acb6dbb9f5e071f94987e9e9c3874db74621c05b` |

Existing four-ETF/IRX snapshot supplies the original inputs and SHY cash asset. EFA/EEM audited/reclassified with unchanged bytes. K (EWJ/EWU/EWC) stays sealed. French units/missing codes and first value-weighted daily block were checked. DBC starts February 2006; no fabricated history. Exact K calendars/actions await unseal. No prices, returns, volatilities or test-period outcomes were summarized.

## Runtime method and uncertainty

Read only committed T09/T10 operational metadata, never raw runs or final research tables. Average all ten T09 seed durations within each model; scale linearly with saved training rows and epoch scenario. Multiply work by max(input ratio, output ratio, parameter ratio, portfolio-asset ratio). Schedule the registered model/seed order greedily on RAM-feasible worker slots. Scale measured worker memory above its fixed process base by the maximum dimensional factor; retain the existing larger profile estimate, 25% RAM headroom, 1 GiB reserve and ceiling eleven. Add measured nonworker overhead, saved setup, a one-minute unmeasured HAR/preparation allowance per risk-enabled fold, then the inherited 25% margin. Allowance and dimension scaling are planning assumptions, not measured bounds; sequence activation memory and changed optimization trajectories may differ. No new timing fit/probe was run.

Saved Study1 weekly training-row counts are retained for A1c as a planning proxy; its later DBC/252-session warmup can shorten early training history. This can overstate controller work, while unmeasured new preparation costs can understate total time.

T09 reference estimate 35.24 h was RAM constrained. T10 evidenced sessions >=9.009839 h are a lower bound with deliberate shutdowns, not a complete future runtime measurement. Historical-T10-RAM estimates reuse its final per-fold RAM observations, recomputing safe worker counts for the larger design. Constant-RAM cases assume that RAM remains free throughout; current-RAM is a transient desktop observation.

| Variant | Epoch assumption | RAM scenario | Hours | Workers min/max |
|---|---|---|---:|---|
| A1a | study1_selected | constant_4GiB | 31.51 | 1/3 |
| A1a | study1_selected | constant_6GiB | 16.77 | 2/6 |
| A1a | study1_selected | constant_8GiB | 11.94 | 3/8 |
| A1a | study1_selected | constant_10GiB | 8.95 | 4/10 |
| A1a | study1_selected | constant_12GiB | 7.87 | 6/11 |
| A1a | study1_selected | historical_T10_RAM | 11.64 | 2/8 |
| A1a | study1_selected | current_RAM_constant | 27.48 | 1/3 |
| A1a | all_upper_grid | constant_4GiB | 32.84 | 1/3 |
| A1a | all_upper_grid | constant_6GiB | 17.39 | 2/6 |
| A1a | all_upper_grid | constant_8GiB | 12.33 | 3/8 |
| A1a | all_upper_grid | constant_10GiB | 9.25 | 4/10 |
| A1a | all_upper_grid | constant_12GiB | 8.08 | 6/11 |
| A1a | all_upper_grid | historical_T10_RAM | 12.05 | 2/8 |
| A1a | all_upper_grid | current_RAM_constant | 28.63 | 1/3 |
| A1b | study1_selected | constant_4GiB | 53.01 | 1/2 |
| A1b | study1_selected | constant_6GiB | 30.08 | 1/4 |
| A1b | study1_selected | constant_8GiB | 22.66 | 2/6 |
| A1b | study1_selected | constant_10GiB | 17.19 | 3/8 |
| A1b | study1_selected | constant_12GiB | 13.86 | 4/10 |
| A1b | study1_selected | historical_T10_RAM | 24.84 | 1/6 |
| A1b | study1_selected | current_RAM_constant | 51.12 | 1/3 |
| A1b | all_upper_grid | constant_4GiB | 55.51 | 1/2 |
| A1b | all_upper_grid | constant_6GiB | 31.42 | 1/4 |
| A1b | all_upper_grid | constant_8GiB | 23.57 | 2/6 |
| A1b | all_upper_grid | constant_10GiB | 17.80 | 3/8 |
| A1b | all_upper_grid | constant_12GiB | 14.35 | 4/10 |
| A1b | all_upper_grid | historical_T10_RAM | 25.79 | 1/6 |
| A1b | all_upper_grid | current_RAM_constant | 53.52 | 1/3 |
| A1c | study1_selected | constant_4GiB | cannot fit | 1/1 |
| A1c | study1_selected | constant_6GiB | 95.52 | 1/3 |
| A1c | study1_selected | constant_8GiB | 73.47 | 1/4 |
| A1c | study1_selected | constant_10GiB | 46.84 | 2/5 |
| A1c | study1_selected | constant_12GiB | 41.64 | 2/6 |
| A1c | study1_selected | historical_T10_RAM | 63.39 | 1/4 |
| A1c | study1_selected | current_RAM_constant | cannot fit | 1/2 |
| A1c | all_upper_grid | constant_4GiB | cannot fit | 1/1 |
| A1c | all_upper_grid | constant_6GiB | 99.58 | 1/3 |
| A1c | all_upper_grid | constant_8GiB | 76.53 | 1/4 |
| A1c | all_upper_grid | constant_10GiB | 48.68 | 2/5 |
| A1c | all_upper_grid | constant_12GiB | 43.17 | 2/6 |
| A1c | all_upper_grid | historical_T10_RAM | 66.02 | 1/4 |
| A1c | all_upper_grid | current_RAM_constant | cannot fit | 1/2 |
| K_full_per_market | study1_selected | constant_4GiB | cannot fit | 1/1 |
| K_full_per_market | study1_selected | constant_6GiB | 108.94 | 1/2 |
| K_full_per_market | study1_selected | constant_8GiB | 86.49 | 1/4 |
| K_full_per_market | study1_selected | constant_10GiB | 54.35 | 2/5 |
| K_full_per_market | study1_selected | constant_12GiB | 48.24 | 2/6 |
| K_full_per_market | study1_selected | historical_T10_RAM | 82.01 | 1/4 |
| K_full_per_market | study1_selected | current_RAM_constant | cannot fit | 1/1 |
| K_full_per_market | all_upper_grid | constant_4GiB | cannot fit | 1/1 |
| K_full_per_market | all_upper_grid | constant_6GiB | 113.59 | 1/2 |
| K_full_per_market | all_upper_grid | constant_8GiB | 90.13 | 1/4 |
| K_full_per_market | all_upper_grid | constant_10GiB | 56.55 | 2/5 |
| K_full_per_market | all_upper_grid | constant_12GiB | 50.06 | 2/6 |
| K_full_per_market | all_upper_grid | historical_T10_RAM | 85.47 | 1/4 |
| K_full_per_market | all_upper_grid | current_RAM_constant | cannot fit | 1/1 |
| K_reduced_per_market | study1_selected | constant_4GiB | cannot fit | 1/1 |
| K_reduced_per_market | study1_selected | constant_6GiB | 54.55 | 1/2 |
| K_reduced_per_market | study1_selected | constant_8GiB | 45.05 | 1/4 |
| K_reduced_per_market | study1_selected | constant_10GiB | 31.40 | 2/5 |
| K_reduced_per_market | study1_selected | constant_12GiB | 26.78 | 2/6 |
| K_reduced_per_market | study1_selected | historical_T10_RAM | 43.61 | 1/4 |
| K_reduced_per_market | study1_selected | current_RAM_constant | cannot fit | 1/1 |
| K_reduced_per_market | all_upper_grid | constant_4GiB | cannot fit | 1/1 |
| K_reduced_per_market | all_upper_grid | constant_6GiB | 56.52 | 1/2 |
| K_reduced_per_market | all_upper_grid | constant_8GiB | 46.55 | 1/4 |
| K_reduced_per_market | all_upper_grid | constant_10GiB | 32.22 | 2/5 |
| K_reduced_per_market | all_upper_grid | constant_12GiB | 27.56 | 2/6 |
| K_reduced_per_market | all_upper_grid | historical_T10_RAM | 44.99 | 1/4 |
| K_reduced_per_market | all_upper_grid | current_RAM_constant | cannot fit | 1/1 |

The Study 1 epoch scenario is an estimating assumption, not selected A1 settings. The all-upper-grid case retains the full allowed checkpoints; actual settings require separate dev-only calibration. Figures cover one base walk-forward per variant, not calibration, controls, weekday fits or forecaster training. K rows are per market; multiply by three for all markets. Include eleven assets: all nine A/B assets, SHY and the new C ticker. No performance enters the reduction decision.

## Options for human review — none chosen

- Preserve the design and use human-launched multi-night sessions with the T10 supervisor, sleep inhibition, OS process-tree cleanup, atomic completion/resume and separate A1 namespaces.
- Free RAM/close other applications and let the inherited RAM rule choose safe CPU workers; one thread each, never GPU/float32. Consider a compatible higher-RAM CPU host only with determinism verification, not unmeasured promised speedups.
- Fewer Linear/MLP epochs require an explicit pre-freeze design amendment; do not choose them from this estimate or silently override calibration. Transformer cost may dominate.

The ~10-hour flag is a planning trigger; the inherited eight-hour execution stop still requires human resolution for A1. Stage 1 stops for review regardless.

## Pooled forecaster pretraining and causal-feature cost

No LSTM was trained or timed. Use the saved Transformer time per example-epoch (442.815992 seconds / 351 / 1000), multiplied by the dense forward MAC ratio LSTM/Transformer. One-layer H32/input5 LSTM has 5,025 parameters including two bias vectors and scalar head. MACs count four recurrent gates for 60 steps versus the reference dense/attention projections. This is a rough operation proxy, not CPU latency: recurrent kernels may be much slower, so show factors 0.5/1/4 and 5/10/30 epochs, none selected. Serial one-thread fits; 25% time margin. Count French first-block dates before each forecast year times fifty series, plus ETF weekday-count upper proxies, minus the 85-row rolling/lookback/target warmup per series. Missing industry windows are not subtracted, so sample counts overcount rather than inspect return values. No training arrays are constructed.

An annual causal prediction bank needs 22 cold yearly fits per variant (2005–2026). Fourteen are the real OOS fold forecasters; eight supply earlier controller-training inputs. Repeated cold prefix construction inside every fold needs 217 fits. Caching identical causal predictions is an execution option needing cold/cache equivalence; neither cross-fitted inputs nor their cost may be silently omitted.

| Variant | Epochs | Kernel factor | 14 OOS fits h | 22-fit bank h | 217 cold fits h |
|---|---:|---:|---:|---:|---:|
| A1b | 5 | 0.5 | 6.80 | 10.22 | 97.67 |
| A1b | 5 | 1.0 | 13.59 | 20.44 | 195.34 |
| A1b | 5 | 4.0 | 54.37 | 81.74 | 781.36 |
| A1b | 10 | 0.5 | 13.59 | 20.44 | 195.34 |
| A1b | 10 | 1.0 | 27.19 | 40.87 | 390.68 |
| A1b | 10 | 4.0 | 108.75 | 163.48 | 1562.71 |
| A1b | 30 | 0.5 | 40.78 | 61.31 | 586.02 |
| A1b | 30 | 1.0 | 81.56 | 122.61 | 1172.03 |
| A1b | 30 | 4.0 | 326.25 | 490.44 | 4688.14 |
| A1c | 5 | 0.5 | 6.92 | 10.35 | 98.65 |
| A1c | 5 | 1.0 | 13.84 | 20.71 | 197.29 |
| A1c | 5 | 4.0 | 55.34 | 82.83 | 789.17 |
| A1c | 10 | 0.5 | 13.84 | 20.71 | 197.29 |
| A1c | 10 | 1.0 | 27.67 | 41.41 | 394.58 |
| A1c | 10 | 4.0 | 110.68 | 165.65 | 1578.34 |
| A1c | 30 | 0.5 | 41.51 | 62.12 | 591.88 |
| A1c | 30 | 1.0 | 83.01 | 124.24 | 1183.75 |
| A1c | 30 | 4.0 | 332.04 | 496.96 | 4735.02 |

## Combined examples and K decision

These examples use historical T10 RAM, Study1 controller epochs and an **unselected** 10-epoch/kernel-one forecaster assumption. Add controller + own causal forecast bank, not just controller hours. They exclude controls/calibration/robustness.

| Run | Controller h | Forecaster bank h | Combined h |
|---|---:|---:|---:|
| A1a | 11.64 | 0.00 | 11.64 |
| A1b | 24.84 | 40.87 | 65.71 |
| A1c | 63.39 | 41.41 | 104.81 |

Full K controller estimate (three markets): 246.02 h, exceeding the registered 10-hour planning trigger. Thus D-052's permitted runtime-only reduction is **Linear + Transformer, seeds 0–4**, all three markets: 130.83 controller hours total (43.61 per market). Primary A1a/A1b/A1c remain four models/seeds0–9. Cold K forecasting adds three A1c banks: 124.24 h under the example assumption; reusing identical prior A1c causal forecast predictions would add zero forecast fits because only C changes, but requires verified equivalence and later execution approval. Settings/feature inputs stay identical, no K calibration. Only the explicitly permitted K model/seed reduction is selected.

The HAR-fallback branch uses the controller estimates plus the disclosed preparation allowance; it removes LSTM pretraining, not control/calibration costs. Runtime cannot choose HAR: only the pre-freeze synthetic control can. Additional A1c sleeve selection and dev LSTM checkpoint/control costs are unmeasured and excluded, never called zero. A1c is pre-registered but unexecuted if A1a/A1b are not frozen and launched by local 2026-11-28 end of day; K then is unexecuted too.
