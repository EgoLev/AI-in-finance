# Study 5 Official Results (French 49 Industries, 2000–2025)

**Status:** Official pre-registered test evaluation complete (`2000–2025`, 26 annual folds, `1,356` weekly decisions).
All outputs in `results/study5/final/` (test) and `results/study5/final_pretest/` (pre-test) were generated directly by `aatc.study5.tables.run_evaluation` with zero model exclusions, zero hard stops, and verified dual-lock provenance.

> **Important provenance disclosure (D-118 / D-120).** The original synthetic positive control
> at `planted_ic = 0.05` used a 200-epoch proxy recipe except for `A1-S`. Seven of eight allocators
> failed the required 80% pass rate. The surviving account lists `A1 30%`, `A1-S 60%`, `M1 25%`,
> `M2 70%`, `M3 30%`, `M5a 35%` and `M5b 40%`. Only the `F1` forecaster (100%) and the `M4`
> allocator (95% in that account, 100% in another historical record) passed. The original run was
> deleted under D-118, so the verdict cannot be replayed and the conflicting M4 rates cannot be
> reconciled. [Freeze-time status and surviving records](STATUS.md)
>
> The owner approved D-118 after that failure, before opening any pre-test (`1990–1999`) or
> test (`2000–2025`) fold. It raised `planted_ic` from `0.05` to `0.10` and replaced the proxy
> recipes, including the `A1-S` special case, with each task's frozen Freeze B recipe. Under the
> original gate, excluding `A1` would make `H1`, `H3`, `HS2`, all six Family M tests and
> `HA1_L1..L3` untestable (`p = 1`). Every `A1`-dependent confirmatory test therefore relies on
> the amended control. All 9 core models and all 3 Family L models passed at `IC = 0.10` with
> their frozen recipes. No further control recalibration was performed.
>
> **D-120 retracted the power upper bound** retained in locked protocol §10 and the YAML comment.
> `exact_ceq_simplex` measures a single-period CEQ surrogate without costs. The diversified
> `softmax_4_rank21d` policy already passed 98.0% of replicates (95.0% on the 20 control seeds)
> at `IC = 0.05`, demonstrating that the original gate was achievable. [D-120 correction](D-118-correction.md)

**Units.** CEQ is an annualised decimal unless marked `%`. A CEQ difference of `0.0862`
equals `8.62 pp` (percentage points). `%` denotes percent and `bp` denotes basis points.
Returns, weights, other fractions and probabilities use decimals unless marked `%`. Weekly
turnover and weight distances use L1 units, and total costs sum weekly cost fractions.
Sharpe, QLIKE and R² are dimensionless.

---

## Executive Summary

Across 26 out-of-sample test years (`2000–2025`, `1,356` weeks, `49` active industries every week, `κ = 5 bp` transaction costs, `λ = 0.5`), **none of the pre-registered confirmatory hypotheses are rejected after Holm adjustment (`0/3` primary, `0/2` Family S, `0/6` Family M, `0/6` Family L):**

1. **Primary H1 (`A1` vs `1/N` on CEQ):** **Not rejected.** `A1` achieves higher point CEQ (`0.1238` vs `0.0978`, `ΔCEQ = +0.0260`, 95% CI `[-0.0557, +0.1103]`, `p = 0.2669`, `p_Holm = 0.8008`), but slightly lower Sharpe (`0.483` vs `0.500`, `ΔSharpe = -0.017`). This accompanies high concentration (`mean L1 = 1.803`), heavy weekly turnover (`1.471`, sum of weekly `5 bp` cost fractions `0.997`), and deeper drawdown (`63.4%` vs `56.5%`); these comparisons do not isolate a cause.
2. **Primary H2 (`F1` vs `HAR` on weekly QLIKE):** **Not rejected.** No QLIKE improvement was detected for `F1` (`0.42892`) over `HAR` (`0.42894`; `QLIKE(HAR) − QLIKE(F1) = +0.000024`, NW HAC SE `0.00346`, `DM_t = +0.007`, `p = 0.4972`, `p_Holm = 0.8008`). Both have lower point loss than `EWMA` (`0.44132`). The descriptive `R²_OOS(log variance) = +0.0580` (95% CI `[+0.0452, +0.0695]`) uses the smeared HAR benchmark; the post-hoc unsmeared comparison below changes its sign.
3. **Primary H3 (Allocator learning-curve slope):** **Not rejected.** Mean slope of `dL = -CEQ(A1_s) + CEQ(B0)` on `log2(training years)` is `-0.00309` per doubling (95% CI `[-0.0197, +0.0132]`, `p = 0.3629`, `p_Holm = 0.8008`).
4. **Secondary families (S, M, L):** The `A1-S` pipeline (`ρ = 0.01`, D-115) halves turnover (`0.727/wk`) and yields the largest ΔCEQ among registered contrasts vs `1/N` (`ΔCEQ = +0.0341`, `ΔSharpe = +0.059`, raw `p = 0.0804`, `p_Holm = 0.1608`). It changes several settings simultaneously. Classical ML models (`L1` Ridge, `L2` HGBR, `L3` Random Forest) deliver modest, lower-turnover point gains over `1/N` (`ΔCEQ = +0.003` to `+0.010`, `Sharpe = 0.510–0.553`, `p_Holm >= 0.812`); `A1` does not demonstrate an adjusted improvement over them (`HA1_L1..L3`, all `p_Holm = 1.0`). No Family M modification demonstrates an adjusted improvement over `A1` (`0/6` rejected; `M5a` has the highest descriptive point CEQ `0.1535`, raw `p = 0.1312`, `p_Holm = 0.7870`).
5. **Hard stops:** The registered `hard_stops.json` files contain successful `S5-2` and `S5-4` checks. `S5-1` is assessed from the amended control verdicts, and `S5-3` from input-hash verification; neither is a separate field in those JSON files. The recorded official runs completed without a hard stop. For the original control failures, see the D-118 block in the top disclosure.

### How to read this null

**No registered improvement was detected. Allocation estimates are too imprecise to rule out
economically meaningful gains or losses.** H1's annual CEQ interval is -5.57 to +11.03 pp.
CEQ is a mean-variance score, distinct from CAGR and exact utility.

The `0/17` tally covers four separate Holm families, not independent replications and not a
project-wide familywise-error guarantee. None of the post-hoc results changes that verdict.
Bootstrap intervals condition on the saved fitted paths; they do not include seed-to-seed or
training-sample uncertainty. Recipe selection averaged single-seed validation scores, whereas
evaluation scores the five-seed allocation ensemble; these criteria need not rank recipes equally.

A hypothetical global Holm adjustment over all 17 registered hypotheses would give every
adjusted p-value 1: the smallest raw p-value is 0.0804, and 17 × 0.0804 exceeds 1.

**Post-hoc, exploratory, unadjusted precision diagnostic** (`posthoc/precision.csv`): approximate
one-sided 80%-power MDEs use saved bootstrap SEs, or H2's HAC SE, and the first Holm threshold.
They assume local normality and the estimated variance; they are not prospective power guarantees.

| Contrast | SE | MDE at nominal alpha | MDE at first Holm step | Units |
|---|---:|---:|---:|---|
| H1 A1 - B0 | 4.22 | 10.50 | 12.54 | annual CEQ pp |
| HS1 A1-S - B0 | 2.46 | 6.12 | 6.90 | annual CEQ pp |
| Ridge - B0 | 1.01 | 2.52 | 3.28 | annual CEQ pp |
| HGBR - B0 | 0.83 | 2.06 | 2.68 | annual CEQ pp |
| RF - B0 | 0.82 | 2.04 | 2.65 | annual CEQ pp |
| H2 HAR - F1 | 0.00346 | 0.00861 | 0.01028 | weekly QLIKE |
| H3 slope | 0.85 | 2.11 | 2.51 | annual CEQ pp per doubling |

Family M's first-step MDEs are 6.52–14.04 CEQ pp; A1-vs-L contrasts require 13.08–13.38 pp.
H2 can detect a QLIKE reduction of about 2.4% of HAR's mean loss at that threshold.
F1 nests HAR, so the usual null distribution requires caution (Clark & McCracken, 2001).
Related nested-model results (Clark & West, 2007) do not establish the direction or size of distortion for this neural QLIKE procedure.
The MDE uses that same inference and inherits the qualification.
H2 and Family L vs 1/N are better powered for their respective task-scale effects
than H1, H3, Family M and A1-vs-L contrasts. Comparisons of power across different
estimands require an economically meaningful effect size; the MDEs do not establish equivalence.

The post-hoc economic checks below show that A1's point gain is a concentrated, regime-dependent
bet. Volatility-scaled 1/N slightly exceeds its CEQ at gamma 1, unlevered 1/N ranks
higher at gamma 3 and 5, and costs consume 59% of A1's gross edge. See
[post-hoc scope and definitions](POSTHOC.md) and [freeze-time status](STATUS.md).

---

## Part I — Pre-Registered Confirmatory Results (2000–2025)

All confirmatory tests follow `docs/study5/PROTOCOL.md` (Freeze B + D-118) and `docs/study5/PROTOCOL_FAMILY_L.md` (Freeze L-B, D-119):
- **Bootstrap** uses the paired stationary bootstrap (Politis & Romano, 1994), with mean block length `8` weeks, `5,000` draws and seed `12345` (`0` draws dropped across all tests).
- **H2** uses the one-sided Diebold–Mariano test (Diebold & Mariano, 1995) on weekly cross-industry mean QLIKE difference (`HAR − F1`), with Newey–West HAC variance (Newey & West, 1987) at lag `4` weeks.
- **Multiplicity control** uses the Holm step-down procedure (Holm, 1979) at `α = 0.05` separately within Primary (`3` tests), Family S (`2` tests), Family M (`6` tests), and Family L (`6` tests).

### 1. Primary Hypotheses (Holm over H1–H3, `α = 0.05`)

| Hypothesis | Comparison / Metric | Point estimate (metric units) | 95% CI or HAC SE (metric units) | Raw `p` | `p_Holm` | Testable | Verdict (`α = 0.05`) |
|---|---|---:|---|---:|---:|:---:|---|
| **H1** | `CEQ(A1) − CEQ(B0)` (annual decimal, `0.1238 − 0.0978`) | `+0.0260` | `[-0.0557, +0.1103]` | `0.2669` | `0.8008` | Yes | **Not rejected** |
| **H2** | `QLIKE(HAR) − QLIKE(F1)` (`0.42894 − 0.42892`) | `+0.000024` | HAC SE `0.00346` (`t = +0.007`) | `0.4972` | `0.8008` | Yes | **Not rejected** |
| **H3** | Mean slope of `dL(Y, s)` (annual CEQ decimal per doubling of training years) | `-0.00309` | `[-0.01968, +0.01325]` | `0.3629` | `0.8008` | Yes | **Not rejected** |

Additional registered H1 / H2 diagnostics (descriptive context within the primary outputs):
- **H1 Sharpe contrast:** `Sharpe(A1) = 0.4826` vs `Sharpe(B0) = 0.4996`, `ΔSharpe = -0.0170` (95% CI `[-0.3116, +0.2643]`).
- **H2 benchmarks & variance `R²`:** `QLIKE(EWMA) = 0.44132` (worse than both `HAR` and `F1`); `R²_OOS(log variance) = +0.0580` (95% CI `[+0.0452, +0.0695]`).

### 2. Secondary Family S — Shrunk Neural Arm `A1-S` (Holm over 2, `α = 0.05`, D-115)

| Hypothesis | Comparison | `ΔCEQ` (annual decimal) | 95% CI (`ΔCEQ`, annual decimal) | `ΔSharpe` | 95% CI (`ΔSharpe`) | Raw `p` | `p_Holm` | Verdict |
|---|---|---:|---|---:|---|---:|---:|---|
| **HS1** | `A1-S` vs `B0` (`1/N`) | `+0.0341` | `[-0.0146, +0.0820]` | `+0.0591` | `[-0.1439, +0.2755]` | `0.0804` | `0.1608` | **Not rejected** |
| **HS2** | `A1-S` vs `A1` | `+0.0081` | `[-0.0594, +0.0741]` | `+0.0762` | `[-0.1255, +0.2969]` | `0.4093` | `0.4093` | **Not rejected** |

### 3. Secondary Family M — Architecture & Objective Variants vs `A1` (Holm over 6, `α = 0.05`)

| Variant | Design Change vs `A1` | `CEQ` (annual decimal) | `Sharpe` | `ΔCEQ` vs `A1` (annual decimal) | `ΔSharpe` vs `A1` | `ΔTurn` vs `A1` (L1/wk) | Raw `p` | `p_Holm` | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **M1** | Turnover penalty (`η = 1e-4`, 1600 ep) | `0.1295` | `0.497` | `+0.0057` | `+0.0145` | `-0.052` | `0.3985` | `1.0000` | **Not rejected** |
| **M2** | Negative Sharpe loss (1600 ep) | `0.0897` | `0.454` | `-0.0341` | `-0.0287` | `-0.415` | `0.7882` | `1.0000` | **Not rejected** |
| **M3** | Macro regime one-hot (200 ep) | `0.1459` | `0.562` | `+0.0222` | `+0.0799` | `-0.033` | `0.2060` | `1.0000` | **Not rejected** |
| **M4** | Logistic direction classifier (800 ep) | `0.0982` | `0.503` | `-0.0256` | `+0.0206` | `-1.444` | `0.7309` | `1.0000` | **Not rejected** |
| **M5a** | Smaller `[8, 8]` + dropout `0.1` (400 ep) | `0.1535` | `0.581` | `+0.0297` | `+0.0984` | `+0.051` | `0.1312` | `0.7870` | **Not rejected** |
| **M5b** | Wider `[32, 32]` + dropout `0.1` (800 ep) | `0.1278` | `0.490` | `+0.0040` | `+0.0072` | `+0.063` | `0.4339` | `1.0000` | **Not rejected** |

*(Registered Family M reverse-direction diagnostics `p_worse`: `M1 0.6017`, `M2 0.2120`, `M3 0.7942`, `M4 0.2693`, `M5a 0.8690`, `M5b 0.5663`.)* The registered CSV has no contrast CIs. Corresponding percentile intervals are supplied in `posthoc/precision.csv` as post-hoc material, without changing this registered table.

### 4. Secondary Family L — Classical ML Complexity Ladder (Holm over 6, `α = 0.05`, D-119)

*Limitation (pre-registered in `PROTOCOL_FAMILY_L.md`): Family L uses a fixed, bounded predict-then-allocate rank tilt (`τ = 4.0`) while `A1` learns weights end-to-end, so `HA1_Lk` contrasts mix model class and allocation rule.*

| Hypothesis | Comparison | `ΔCEQ` (annual decimal) | 95% CI (`ΔCEQ`, annual decimal) | `ΔSharpe` | 95% CI (`ΔSharpe`) | Raw `p` | `p_Holm` | Verdict |
|---|---|---:|---|---:|---|---:|---:|---|
| **HL1_B0** | `L1` (Ridge) vs `B0` (`1/N`) | `+0.0101` | `[-0.0099, +0.0298]` | `+0.0533` | `[-0.0515, +0.1522]` | `0.1624` | `0.8122` | **Not rejected** |
| **HL2_B0** | `L2` (HGBR) vs `B0` (`1/N`) | `+0.0030` | `[-0.0135, +0.0189]` | `+0.0106` | `[-0.0719, +0.0910]` | `0.3635` | `1.0000` | **Not rejected** |
| **HL3_B0** | `L3` (RF) vs `B0` (`1/N`) | `+0.0093` | `[-0.0069, +0.0251]` | `+0.0335` | `[-0.0490, +0.1166]` | `0.1354` | `0.8122` | **Not rejected** |
| **HA1_L1** | `A1` vs `L1` (Ridge) | `+0.0159` | `[-0.0632, +0.0961]` | `-0.0703` | `[-0.3489, +0.1879]` | `0.3415` | `1.0000` | **Not rejected** |
| **HA1_L2** | `A1` vs `L2` (HGBR) | `+0.0231` | `[-0.0574, +0.1052]` | `-0.0276` | `[-0.3089, +0.2373]` | `0.2837` | `1.0000` | **Not rejected** |
| **HA1_L3** | `A1` vs `L3` (RF) | `+0.0167` | `[-0.0641, +0.0980]` | `-0.0505` | `[-0.3348, +0.2173]` | `0.3377` | `1.0000` | **Not rejected** |

### 5. Hard-Stop Audit (2000–2025)

| Hard Stop | Threshold / Rule | Observed (2000–2025) | Status |
|---|---|---|---|
| **S5-1** | Both `A1` and `F1` fail controls | `0/12` excluded (`9/9` core + `3/3` Family L passed) | **Clear** |
| **S5-2** | Any allocator `ΔSharpe vs B0 > 0.5` or `F1` `R²_OOS > 0.2` | Max `ΔSharpe = +0.081` (`M5a`); `R²_OOS = +0.058` | **Clear** |
| **S5-3** | Input parquet SHA-256 mismatch | All 3 parquet manifests verified | **Clear** |
| **S5-4** | Active industries `!= 49` or missing holding return | `49/49` active, `0` missing in all `1,356` weeks | **Clear** |

---

## Part II — Pre-Registered Descriptive & Post-Hoc Analyses (Non-Confirmatory)

### 1. Full Model-Complexity Ladder (`2000–2025`, `1,356` Weeks, `κ = 5 bp`)

Study 5 uses a reduced ladder inspired by GKX (Gu, Kelly & Xiu, 2020). Their monthly US
stock panel covered about 30,000 stocks and 94 characteristics, with OLS, ENet, PCR, PLS,
GLM, RF, GBRT and NN. Study 5 uses weekly data on 49 industries and anchors the
allocation comparisons to equal weights (DeMiguel, Garlappi & Uppal, 2009). Family L
includes histogram gradient boosting (Friedman, 2001) and random forest (Breiman, 2001).
The Study 5 course recipe follows Gonon's six-step framework (Gonon, n.d.).
[Study 5 course recipe](../FINAL.md#study-5-and-the-course-recipe)

Source: `results/study5/final/ladder_summary.csv`.

| Order | Path | Model Class | Status | CEQ (annual decimal) | Sharpe | Mean Turn (L1/wk) | Total Costs (decimal) | Max DD (%) | Mean `L1` vs `1/N` |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|
| 1 | `B0` | `equal_weight` | included | `0.0978` | `0.500` | `0.017` | `0.0115` | `56.5%` | `0.000` |
| 2 | `B1` | `market` (no costs) | included | `0.0803` | `0.418` | `0.000` | `0.0000` | `54.2%` | — |
| 3 | `B2` | fitted static (not converged) | included | `0.0902` | `0.467` | `0.021` | `0.0140` | `52.2%` | `1.407` |
| 4 | `L1` | `linear_ridge` | included | `0.1079` | `0.553` | `0.301` | `0.2044` | `50.3%` | `0.845` |
| 5 | `L2` | `boosted_trees` | included | `0.1007` | `0.510` | `0.447` | `0.3028` | `51.2%` | `0.819` |
| 6 | `L3` | `random_forest` | included | `0.1071` | `0.533` | `0.304` | `0.2062` | `54.5%` | `0.799` |
| 7 | `A1` | `neural_network` | included | `0.1238` | `0.483` | `1.471` | `0.9971` | `63.4%` | `1.803` |
| 8 | `A1S` | `neural_network_shrunk` (D-115) | included | `0.1319` | `0.559` | `0.727` | `0.4931` | `65.7%` | `1.233` |
| 9 | `M1` | `family_m` (turnover pen.) | included | `0.1295` | `0.497` | `1.418` | `0.9617` | `67.5%` | `1.775` |
| 10 | `M2` | `family_m` (neg. Sharpe) | included | `0.0897` | `0.454` | `1.056` | `0.7156` | `46.7%` | `1.673` |
| 11 | `M3` | `family_m` (macro regimes) | included | `0.1459` | `0.562` | `1.437` | `0.9745` | `53.9%` | `1.676` |
| 12 | `M4` | `family_m` (classifier) | included | `0.0982` | `0.503` | `0.026` | `0.0179` | `56.2%` | `0.027` |
| 13 | `M5a` | `family_m` (`[8,8]` + drop) | included | `0.1535` | `0.581` | `1.522` | `1.0316` | `52.8%` | `1.793` |
| 14 | `M5b` | `family_m` (`[32,32]` + drop) | included | `0.1278` | `0.490` | `1.534` | `1.0398` | `64.6%` | `1.877` |

### 2. Learning-Curve Diagnostics (`H3` Primary & `H4` Descriptive)

These curves condition on observed years and one fixed recipe at every data size.
They change sample size and historical regimes together; they do not identify data
scarcity versus non-stationarity. H4 stays descriptive, including its unadjusted p-value.

Source: `results/study5/final/h3_table.csv`, `h4_table.csv`, `h3.json`, `h4.json`.
*(Negative `dL = -CEQ(A1_s) + CEQ(B0)` means `A1_s` beats `1/N`; negative `dQ = QLIKE(F1_s) − QLIKE(HAR_s)` means `F1_s` beats `HAR`.)*

| Training Size (yr) | Mean Training Years | Mean `dL` (annual CEQ decimal) | Mean `dQ` (weekly QLIKE) |
|---|---:|---:|---:|
| `5` yr | `5.0` | `-0.0194` | `+0.00512` |
| `10` yr | `10.0` | `+0.0134` | `+0.00377` |
| `20` yr | `20.0` | `-0.0349` | `-0.01045` |
| `40` yr | `40.0` | `-0.0073` | `-0.01067` |
| `all` | `84.4` | `-0.0259` | `-0.00006` |

- **H4 (descriptive only, excluded from Holm):** mean slope of `dQ` on `log2(training years)` is `-0.00236` (95% CI `[-0.00479, +0.000006]`, unadjusted one-sided `p = 0.0260`). Post-hoc year-level sensitivity gives one-sided t-test `p = 0.1542` and sign-test `p = 0.0843` (`posthoc/h4_sensitivity.json`). The pattern is non-monotonic: `F1` trails `HAR` at `5–10` years, improves at `20–40` years (`-0.0105` / `-0.0107`), and reverts to near zero (`-0.00006`) when expanding to the full ~84-year history.

### 3. Cost Sensitivity (`κ = 0, 5, 10, 25 bp`, `2000–2025`)

Source: `results/study5/final/secondary_cost_sensitivity.csv` (all 14 paths).

| Path | `0 bp` CEQ (annual decimal), Sharpe | `5 bp` CEQ (annual decimal), Sharpe | `10 bp` CEQ (annual decimal), Sharpe | `25 bp` CEQ (annual decimal), Sharpe |
|---|---|---|---|---|
| `B0` (`1/N`) | `0.0982` (`0.502`) | `0.0978` (`0.500`) | `0.0973` (`0.497`) | `0.0960` (`0.491`) |
| `B1` (Market) | `0.0803` (`0.418`) | `0.0803` (`0.418`) | `0.0803` (`0.418`) | `0.0803` (`0.418`) |
| `B2` (fitted static (not converged)) | `0.0907` (`0.470`) | `0.0902` (`0.467`) | `0.0897` (`0.465`) | `0.0881` (`0.456`) |
| `L1` (Ridge) | `0.1157` (`0.593`) | `0.1079` (`0.553`) | `0.1000` (`0.513`) | `0.0765` (`0.393`) |
| `L2` (HGBR) | `0.1124` (`0.568`) | `0.1007` (`0.510`) | `0.0891` (`0.452`) | `0.0542` (`0.277`) |
| `L3` (RF) | `0.1150` (`0.572`) | `0.1071` (`0.533`) | `0.0992` (`0.495`) | `0.0754` (`0.379`) |
| `A1` (MLP) | `0.1621` (`0.598`) | `0.1238` (`0.483`) | `0.0855` (`0.367`) | `-0.0295` (`0.019`) |
| `A1S` (Shrunk MLP) | `0.1508` (`0.630`) | `0.1319` (`0.559`) | `0.1129` (`0.487`) | `0.0561` (`0.273`) |
| `M1` (Turnover pen.) | `0.1665` (`0.607`) | `0.1295` (`0.497`) | `0.0925` (`0.387`) | `-0.0184` (`0.057`) |
| `M2` (Neg. Sharpe) | `0.1172` (`0.591`) | `0.0897` (`0.454`) | `0.0622` (`0.317`) | `-0.0203` (`-0.095`) |
| `M3` (Regimes) | `0.1834` (`0.682`) | `0.1459` (`0.562`) | `0.1085` (`0.443`) | `-0.0040` (`0.084`) |
| `M4` (Classifier) | `0.0989` (`0.507`) | `0.0982` (`0.503`) | `0.0975` (`0.500`) | `0.0955` (`0.489`) |
| `M5a` (`[8,8]`+drop) | `0.1932` (`0.705`) | `0.1535` (`0.581`) | `0.1138` (`0.457`) | `-0.0052` (`0.084`) |
| `M5b` (`[32,32]`+drop) | `0.1678` (`0.607`) | `0.1278` (`0.490`) | `0.0878` (`0.373`) | `-0.0321` (`0.022`) |

Takeaway: the high-turnover unshrunk neural allocators (`A1`, `M1`, `M2`, `M3`, `M5a`, `M5b`) are highly sensitive to execution friction—at `10 bp`, `A1` (`0.0855`) already drops below `1/N` (`0.0973`), and at `25 bp` every one of those six variants has negative CEQ (only `M4`, which stays close to `1/N`, remains positive).

### 4. Subperiod Stability (`2000–2012` vs `2013–2025`, `κ = 5 bp`) & Family M Diagnostics

Source: `results/study5/final/secondary_subperiods.csv` (all 14 paths), `family_m.json`, `family_m_m3_regimes.csv`.

| Path | `2000–2012` CEQ (annual decimal), Sharpe, Max DD (%) | `2013–2025` CEQ (annual decimal), Sharpe, Max DD (%) |
|---|---|---|
| `B0` (`1/N`) | `0.0751` (`0.359`, `56.5%`) | `0.1204` (`0.679`, `38.1%`) |
| `B1` (Market) | `0.0239` (`0.119`, `54.2%`) | `0.1368` (`0.788`, `33.8%`) |
| `B2` (fitted static (not converged)) | `0.0546` (`0.266`, `52.2%`) | `0.1258` (`0.719`, `41.0%`) |
| `L1` (Ridge) | `0.0821` (`0.396`, `50.3%`) | `0.1336` (`0.740`, `36.4%`) |
| `L2` (HGBR) | `0.0750` (`0.358`, `51.2%`) | `0.1264` (`0.699`, `37.7%`) |
| `L3` (RF) | `0.0823` (`0.383`, `54.5%`) | `0.1319` (`0.740`, `36.7%`) |
| `A1` (MLP) | `0.1368` (`0.505`, `63.4%`) | `0.1107` (`0.458`, `57.5%`) |
| `A1S` (Shrunk MLP) | `0.0950` (`0.397`, `65.7%`) | `0.1687` (`0.790`, `33.2%`) |
| `M1` (Turnover pen.) | `0.1582` (`0.567`, `65.5%`) | `0.1008` (`0.421`, `67.5%`) |
| `M2` (Neg. Sharpe) | `0.0688` (`0.336`, `46.7%`) | `0.1106` (`0.581`, `41.3%`) |
| `M3` (Regimes) | `0.1460` (`0.550`, `53.9%`) | `0.1458` (`0.575`, `41.3%`) |
| `M4` (Classifier) | `0.0757` (`0.363`, `56.2%`) | `0.1208` (`0.682`, `38.0%`) |
| `M5a` (`[8,8]`+drop) | `0.1915` (`0.678`, `52.8%`) | `0.1154` (`0.476`, `51.5%`) |
| `M5b` (`[32,32]`+drop) | `0.1741` (`0.604`, `64.6%`) | `0.0815` (`0.362`, `63.2%`) |

Additional Family M diagnostics:
- **M4 classification (`2000–2025`):** `accuracy = 0.5100` vs prevalence-benchmark accuracy `0.5102` (training-fold positive-class prevalence `0.4910`), `AUC = 0.5117` (chance `0.500`), `Brier = 0.24992` vs prevalence-benchmark `0.24990`. With 49 industries and strict above-median labels, every test week has exactly 24/49 = 0.4898 positive labels. This classifier has virtually no observed directional skill; its allocation remains near `1/N`.
- **M5 tuning overfitting gap (`≤ 1989`):** `M5a` (`[8, 8]` + dropout) has a `3×` smaller validation-minus-training gap (`0.125` at 400 ep) than `A1` (`0.382` at 800 ep) and `M5b` (`0.430` at 800 ep).
- **M3 macro regimes (`2000–2025`):** `M3` beats `A1` in all four `(dfy, tms)` states (`+0.044`, `+0.007`, `+0.030`, `+0.007` CEQ), with both lagging `B0` in state `1` (`241` weeks: `M3 0.027`, `A1 0.020` vs `B0 0.072`).

### 5. ETF Continuity Check (`2013–2025` — **Period Previously Observed**)

N=4 rather than N=49 also changes the discrete cross-sectional rank-feature variance.
The industry-trained recipe is not adapted. Market and risk-free features still use
the French factor source; ETF prices supply the transferred asset returns. This is
a continuity description on previously observed dates, not independent replication.

Source: `results/study5/final/etf_continuity.csv` (`678` weeks, `0` weeks dropped, last holding exit `2026-01-05`; industry-trained `A1` weights scored on `SPY, IEF, GLD, SHY` with zero retraining on ETFs).

| Model | Label | Weeks | CEQ (annual decimal) | Sharpe | Mean Turn (L1/wk) | Total Costs (decimal) | Max DD (%) |
|---|---|---:|---:|---:|---:|---:|---:|
| `A1` | continuity check, period previously observed | `678` | `0.0819` | `0.528` | `0.722` | `0.2447` | `22.7%` |
| `B0` (`1/N`) | continuity check, period previously observed | `678` | `0.0636` | `0.778` | `0.009` | `0.0031` | `13.6%` |
| `60/40` | continuity check, period previously observed | `678` | `0.0910` | `0.794` | `0.008` | `0.0028` | `20.7%` |

Over `2013–2025`, the transferred `A1` allocator beats `1/N` on CEQ (`0.0819` vs `0.0636`) while trailing `60/40` (`0.0910`), and both passive mixes (`60/40` and `1/N`) outperform `A1` on Sharpe and drawdown. This mirrors the qualitative takeaway of Study 1, though direct numerical comparison is qualified by Study 5's close-to-close timing (1-trading-day lag) versus Study 1's Friday-close → Monday-open execution.

### 6. Pre-Test Summary (`1990–1999` — Report-Only)

Source: `results/study5/final_pretest/` (`520` weeks, `inference_status: "descriptive pre-test only"`, all rejection labels suppressed, zero hard stops).
- `B0` (`1/N`): `CEQ = 0.1250`, `Sharpe = 0.622`; `B1` (Market): `CEQ = 0.1632`, `Sharpe = 0.847`; `B2` (fitted static (not converged)): `CEQ = 0.0851`, `Sharpe = 0.317`.
- `A1`: `CEQ = 0.2113` (`ΔCEQ vs B0 = +0.0862`), `Sharpe = 0.842`; `A1-S`: `CEQ = 0.1890`, `Sharpe = 0.995` (`ΔSharpe vs B0 = +0.374`).
- `F1` vs `HAR`: `QLIKE = 0.4335` vs `0.4344` (`ΔQLIKE = +0.0009`, `R²_OOS = +0.1006`).
- Family L (`L1 / L2 / L3`): `CEQ = 0.1585 / 0.1588 / 0.1539`, `Sharpe = 0.809 / 0.822 / 0.797`.
- Family M (`M1..M5b`): `CEQ` ranged from `0.1267` (`M4`) / `0.1277` (`M2`) up to `0.2294` (`M1`).

---

## Part III — Provenance, Execution Record & Known Limitations

### Economic interpretation and overfitting evidence (post-hoc, unadjusted)

Sources: `posthoc/risk_aversion.csv`, `gross_vs_net.csv`, `pretest_vs_test.csv`,
`seed_dispersion.csv`, `train_val_pretest_test.csv`. CEQ levels here are annual
percent; differences are percentage points (pp).

| Path | Annual CEQ (%), gamma 1 | Annual CEQ (%), gamma 3 | Annual CEQ (%), gamma 5 | Annual volatility (%) |
|---|---:|---:|---:|---:|
| 1/N | 9.78% | 5.91% | 2.04% | 19.67% |
| A1 | 12.38% | 1.41% | -9.55% | 33.11% |
| 1/N levered to A1 volatility | 12.95% | 1.98% | -8.99% | 33.12% |

CEQ(gamma) = 52 × (mean weekly net return − gamma × sample weekly variance / 2);
registered lambda=0.5 corresponds to gamma=1. The leverage check uses
RF + leverage × (B0 − RF), leverage 1.684, without extra financing/friction. Its
volatility differs slightly because RF varies. Risk-scaled 1/N slightly exceeds A1's point
CEQ at gamma 1; unlevered 1/N ranks above A1 at gamma 3 and 5.

A1's average largest weight is 67.9%, with 2.38 effective holdings; A1-S's are
25.5% and 11.28. A1 turns about 1.47 L1 units weekly, or 76 yearly; at 5 bp this
implies roughly 3.8% annual friction before compounding. Its gross CEQ edge over
1/N is 6.39 pp and net edge 2.60 pp: costs consume 59.3% of the gross edge.
At 10 bp its point CEQ is below 1/N. This is a concentrated, regime-dependent bet,
not an established stable edge.

| Path | Inner-training CEQ (%) | Validation CEQ (%) | Pre-test CEQ (%) | Test CEQ (%) |
|---|---:|---:|---:|---:|
| 1/N | 9.05% | 15.67% | 12.50% | 9.78% |
| A1 | 61.21% | 23.02% | 21.13% | 12.38% |
| A1-S | 36.08% | 18.55% | 18.90% | 13.19% |
| M5a | 32.31% | 19.84% | 21.94% | 15.35% |
| M5b | 64.53% | 21.56% | 21.22% | 12.78% |

The first columns are saved single-seed tuning losses averaged at the selected
settings. Later columns score ensembles in different periods with expanding refits.
Large gaps, concentration, seed dispersion and decay support a backtest overfitting
concern (Bailey et al., 2014, 2017). These comparisons leave the contributions of regime
change and optimization unresolved. A1's pre-test advantage declines from 8.62 pp to
2.60 pp (6.02 pp decay).
Per-seed test CEQ spans 3.90%–16.09% (sample SD 4.63 pp), as wide as the effect itself;
ensembling adds 1.34 pp over mean seed CEQ. A1-S spans 10.77%–15.14%, SD 1.74 pp,
ensemble uplift 0.65 pp. Bootstrap CIs omit this seed-to-seed variance.

The post-hoc 2000–2007 versus 2008–2025 split gives +16.5 pp versus -3.6 pp for A1
against 1/N, using whole-subpath CEQ differences in `posthoc/yearly_vs_equal_summary.csv`
(`subpath_delta_ceq`), with calendar-year periods inclusive. Only 12 of 26 annual
differences are positive. The split and report-only pre-test raw p-values are unadjusted
descriptions of regime dependence and decay. In the amended pure-noise controls, neural
allocators lost `0.023–0.051` CEQ vs `1/N`, and Family L lost `0.017–0.024` CEQ vs `1/N`.
These losses combine trading cost, lost diversification and fitting to noise.
[Implementation notes](IMPLEMENTATION_NOTES.md)

### Model construction, selection and regularisation

A1 shares a per-asset network using asset, market and lagged macro inputs. Its
zero-initialized final logits and softmax start exactly at 1/N. The frozen residual
scale permits near-vertex allocations: **initialized at 1/N** does not mean constrained
near it. F1 is smeared HAR × `exp(network)` and starts exactly at HAR. Training uses
registered full-batch float64 CPU AdamW (Loshchilov & Hutter, 2019), chronological
embargoes and seeded ensembles.
Allocation losses use registered net accounting; M2 substitutes negative Sharpe, F1
active-cell QLIKE. These are comparisons of whole pipelines.

“Early stopping” means validation checkpoint selection, not an adaptive patience rule
in test folds. Finite logarithmic learning-rate/decay grids and discrete checkpoints
were selected through 1989 by unpenalized validation loss and registered deterministic
tie-breaks. This tests whether a penalty improves the scored task, but a tiny winning
difference does not identify a stable optimum. A1/M4/M5b select the 800-epoch boundary;
M1/M2 select the extended 1600-epoch cap; F1 selects the weakest checkpoint, 50 epochs.
Thus H2 reads “F1 could not improve on HAR with few correction steps.” Boundary
choices leave convergence/optimality unresolved and do not authorize more test tuning.

A1's selected AdamW learning rate/decay imply only about 0.24% cumulative direct
shrinkage: nearly inert decay, not a strong test of weight decay. The calculation
and saved rho differences in SE units are in `posthoc/selection_regularisation.json`.
M1's penalty is
approximately 1 bp extra turnover cost beside the 5 bp accounting cost. Rho alternatives
were within about one SE of rho=0 in development validation, a weak ranking rather
than a precise rejection of shrinkage. A1-S changes rho, learning rate, decay and
budget together; M5a changes width, dropout and checkpoint together. M5b changes
width/dropout too. Dropout occurs only between hidden layers. All outcomes, including
M2's lower point CEQ and the positive point gains that failed adjustment, remain in
the registered tables. **These registered configurations did not demonstrate an
adjusted improvement**, not “regularisation fails.”

M3 drops `dp` when replacing continuous macro inputs with regime indicators. M4 is
a 13-parameter logistic classifier with a bounded allocation map, not a freely
allocating MLP. Its test labels have exactly 24 positives out of 49 per week.
M4 seeds and some L2 seeds yield identical fits; repeated identical predictions are
not independent model replications.

L2 passes each ensemble seed as `random_state` to `HistGradientBoostingRegressor`
and disables early stopping. In the run's scikit-learn 1.9.1, `_BinMapper` uses that
seed to subsample 200,000 training rows for histogram bin thresholds whenever the
pooled training set exceeds 200,000 rows (`subsample=2e5`). This makes the otherwise
deterministic L2 fit seed-dependent in larger folds. The first test fold over the
threshold is 2012 (200,398 active industry-weeks in the frozen panel and embargoed
training split), which is also the first with differences in the saved per-seed metrics
in `results/study5/bundle/seeds/walkforward/L2.npz`. See [Family L protocol §2](PROTOCOL_FAMILY_L.md#2-inputs-timing-and-models),
[`_build_estimator` in `family_l.py`](../../src/aatc/study5/family_l.py#L206), and
the Family L venv file `sklearn/ensemble/_hist_gradient_boosting/binning.py` (`_BinMapper.fit`).

Family L fits raw next-week returns, then applies a fixed rank tilt with Euclidean
simplex projection (Duchi et al., 2008). For 49 tie-free ranks it holds 34 positions, maximum weight
about 5.75%, effective holdings 25.72. Ridge's week-common market/macro terms cancel
in within-week ranks; training-only refits reproduce saved weights exactly. The
strongest Ridge alpha wins, L2 wins a grid corner, and RF `max_features=0.33` is the
lower grid edge (its depth is interior). Their constrained allocation rule confounds
a model-class comparison against A1's flexible end-to-end weights.

B2 is a **fitted static benchmark (not converged)**, inheriting A1's training budget,
not a DeMiguel optimum. The fold-2000 training-only diagnostic reproduces B2 exactly,
then continues fitting: effective holdings fall from 6.6 to 2.1 and largest weight
rises from 0.29 to 0.61. The final converged solver reaches about 2.0 holdings and
0.62 maximum weight; negative-CEQ objective changes from -0.1356 to -0.1432.
Similar objective values can hide different portfolios. No continued fit replaces B2.

The exported A1-S label “pre-registered (D-115)” means secondary registration after
development-only rho/tuning inspection, before pre-test/test; it was not in the
initial design. Registered labels stay unchanged. Family M contrast CIs absent from
the registered CSV are supplied separately in post-hoc `precision.csv`.

### F1 loss, benchmark and input qualifications

Sources: `posthoc/f1_logvar.csv`, `har_input_diagnostics.json`,
`f1_ensemble_diagnostics.json`. Log-variance R² is one minus pooled active-cell SSE
of `log(RV) − log(F1)` divided by SSE of `log(RV) − log(benchmark)`. It is +0.0580
against smeared HAR but -0.1489 against unsmeared HAR. Smearing multiplies the
exponentiated OLS predictor/industry intercept by the training residual smearing
factor, which unsmeared HAR omits. QLIKE targets variance levels and accommodates a
noisy realized-variance proxy (Patton, 2011). The positive registered R² measures
improvement on log-SSE against the smeared benchmark. H2 tests for improvement in QLIKE.

The benchmark is pooled log-HAR (Corsi, 2009): OLS uses log mean squared daily
returns over 1, 5 and 22 days, with residual industry intercepts where enough rows
exist and global residual smearing (Duan, 1983). Weekly variance targets are sums
of squared daily returns normalised to five trading days (`PROTOCOL.md`, HAR).

B1 is the French market return Mkt-RF plus RF, reported with no transaction costs
by protocol (`PROTOCOL.md`, B1 and accounting). Its cost sensitivity is therefore flat.
The project's exploratory Study 2 analysis applies volatility timing to SPY
(Moreira & Muir, 2017). [Study 2 post-hoc analysis](../study2/POSTHOC.md#2a-volatility-managed-spy)

The claims tests driven by `docs/final_claims.json` cover `FINAL.md` and
`FINAL_v2.0.md`, not this RESULTS document.

F1 uses a geometric ensemble. The arithmetic mean is the Bregman centroid of the seed
forecasts under QLIKE-type Bregman losses; this does not guarantee performance against
realised variance. The saved-output comparison is 0.428915 versus
0.428840 (change -0.000075); arithmetic H2 raw p=0.488 still does not reject.
Three of five individual seeds are worse than HAR: mean 0.429843, sample SD 0.002411,
versus HAR 0.428940. This measured difference is tiny and does not change H2.

Exact zero decision-day returns occur in 1,905/169,724 active fold-2000 training
cells (1.122%) and 271/66,444 test cells (0.408%). The one-day term maps them to
log(1e-12)=-27.63. Raising all HAR input floors to 1e-8 on training data, retaining
original targets, changes the one-day coefficient from 0.00419 to 0.00857. Downstream
forecast impact was not measured. Seventeen active fold-2000 training industry-weeks before 1972 have
26 missing holding days; none occurs in 1990–2025. The RV sum omits missing returns
but divides by the full window. Two all-missing windows hit the floor (1935-10-26
Paper, 1943-06-26 Rubbr). A third training cell is at the floor without missing days
(1929-03-28 PerSv). The scan covers fold-2000 training rows only and reports two
exclusion variants. Excluding the 17 cells with missing days changes smearing by
-0.000388 and coefficients by at most 0.00298. Excluding the 18 cells with missing
days or RV at the floor changes smearing by -0.000607 and coefficients by at most
0.00730. The 18-cell variant reproduces the external audit's values; they are not
rough approximations, and the 17-cell count is the narrower definition. No
test-period fitting was performed.

### Data vintage and implementability

The French Data Library (French, n.d.) supplies ex-post CRSP-based industry
portfolio, market and risk-free returns. Industry return features use lagged observations
from these research series. The Welch & Goyal macro predictor inputs use a revised
historical vintage (Welch & Goyal, 2008), and D12 is interpolated. A month lag can
be optimistic on days 1–5 before the previous month's releases. Timestamp-causal
code does not establish point-in-time availability. Research aggregates, concentration
and turnover qualify investability even when code-level leakage checks pass.

### Execution & Provenance Record

- **Core lock (`configs/study5.lock`, Freeze B + D-118):** `c584331d4011bf068d1e517c9ae5dfc6789323832259b9738e03b67082417ba4`
- **Family L lock (`configs/study5_family_l.lock`, Freeze L-B):** `ccca1274698ba718fd29e076d3692ccfe90d56432b739413f320553278e9281d`
- **Combined lock (`combined_lock_sha256`):** `524a548e8dcfda99f40c0ff248eae6a0fcd2a9349aa2a1d5c295c20e5de2fedb`
- **Official runs (all `dirty: false`, 1 session each, verified unit-by-unit against each run's `manifest.json`):**
  - `controls`: commit `4f7d0d60f762277d5b5af7e617d1dabe39f679eb` (`4f7d0d6`), `dirty: false`, legacy manifest (predates the `scratch` field), `360/360` units (`8225.6 s` wall, 3 workers), `9/9` passed.
  - `controls_l`: commit `662561d931eae7f72bd4211b171e90338b1c9654` (`662561d`), `dirty: false`, `scratch: false`, `120/120` units (`377.4 s` wall, 1 worker), `3/3` passed.
  - `pretest`: commit `fbf254efb18d5135d02e2adc3976dd33a1e93f12` (`fbf254e`), `dirty: false`, `scratch: false`, `570/570` units (`7797.0 s` / `2.17 h`, 8 workers), `receipt.json` `passed: true`.
  - `forecaster`: commit `fbf254efb18d5135d02e2adc3976dd33a1e93f12` (`fbf254e`), `dirty: false`, `scratch: false`, `130/130` units (`172.2 s` / `2.9 min`, 10 workers).
  - `walkforward`: commit `fbf254efb18d5135d02e2adc3976dd33a1e93f12` (`fbf254e`), `dirty: false`, `scratch: false`, `1352/1352` units (`22660.0 s` / `6.29 h`, 10 workers — below 8 h Hard Stop 6).
  - `learning_curve`: commit `fbf254efb18d5135d02e2adc3976dd33a1e93f12` (`fbf254e`), `dirty: false`, `scratch: false`, `1040/1040` units (`2378.0 s` / `39.6 min`, 10 workers).

### Known Limitations & Disclosed Deviations

1. **Positive-control amendment.** See the D-118 block in the top disclosure.
2. **A1-S provenance (D-115 / D-118):** `A1-S` (`ρ = 0.01`, `lr = 0.01`, `wd = 0.0001`, `100` epochs) was introduced as a secondary arm after inspecting `tuning_ext` and `rho_table.json` on `≤ 1989` data only (never on pre-test or test data).
3. **Epoch-boundary caps (D-109 / D-110 / D-117):** For `A1`, `M1`, `M2`, `M4`, and `M5b`, the best checkpoint lies at the grid boundary and the finite training budgets do not establish convergence (`PROTOCOL §14`): `A1`, `M4`, and `M5b` were frozen at `800` epochs (400→800 improvement `< 1 SE`), and `M1` and `M2` were frozen at the single extended `1600`-epoch boundary with no further extension by design; `F1` selected `50` epochs (lowest checkpoint of its grid).
4. **Family L grid corners & allocation rule (D-119):** `L1` selected the strongest Ridge penalty (`alpha_per_obs = 10.0`) and `L2` selected a corner (`max_iter = 200`, `max_leaf_nodes = 15`, `learning_rate = 0.03`), with no grid extension by design; several `L2` tuning configs produced zero-split trees identical to `1/N`. `A1`-vs-`Lk` contrasts mix model class and allocation rule (end-to-end vs fixed `τ = 4.0` rank tilt).
5. **Implementation qualifications (`docs/study5/IMPLEMENTATION_NOTES.md`):** `ρ = 0.001` entered the `rho_grid` via rounding discretion relative to `0.1 × ρ0 = 0.00118` (D-113/D-114); `completion.json:max_rss_mib` measures parent-process RSS at session boundaries rather than worker peaks; `RandomForest` casts input features to `float32` internally; `A1-S` synthetic controls include its frozen penalty; parquet inputs are decoded before phase truncation (D-108).
6. **Timing, tradability & transaction-cost optimism vs Study 1 (D-101, PROTOCOL §14):** French 49 industry portfolios are value-weighted research portfolios (not directly tradable), and `5 bp` is optimistic for them (`PROTOCOL §14`); at `10 bp`, `A1`'s CEQ (`0.0855`) already falls below `1/N` (`0.0973`). In addition, Study 5 uses close-to-close holding windows with a 1-trading-day execution lag rather than Study 1's ETF Friday-close → Monday-open execution, so Study 5 metrics are not directly comparable to Study 1 ETF figures.

## Annual active industries and results

### Active industries per year, 1927–1999

Across these 73 calendar years, the minimum, median and maximum of the annual
minimum weekly counts were 39, 43 and 49 industries. The first decision week
with all 49 active ended on 1970-07-02. From 1973 onward all 49 were active in every
retained week. The report-only pre-test audit confirms 49 active industries in
each of its 520 weeks. [Pre-test hard-stop table](../../results/study5/final_pretest/hard_stops.json)

To compute the counts, build the weekly panel from the committed French industry and
market parquets and the derived macro parquet named in `configs/study5.yaml`.
Sum `panel.active` across industries on each retained decision date and group by calendar
year. The panel requires 252 non-missing daily returns through the decision close
for an industry to be active and applies the frozen decision filters.
[Panel implementation](../../src/aatc/study5/panel.py)

### Registered test years, 2000–2025

Protocol-mandated annual summary. Sources: registered final/hard_stops.json and
final/secondary_by_year.csv; the latter contains every path and annual Sharpe,
CEQ, turnover, cost and drawdown. Levels below are annual CEQ percent; differences
are pp. Annual scores are descriptive; the chosen comparison columns add no tests.

| Year | Weeks | Active industries (min/max) | Missing holding returns (count) | B0 CEQ (%) | A1 CEQ (%) | A1 - B0 (pp) | A1-S - B0 (pp) | Ridge - B0 (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2000 | 52 | 49/49 | 0 | 5.56 | 20.84 | +15.28 | +11.98 | +1.06 |
| 2001 | 52 | 49/49 | 0 | 3.55 | -3.40 | -6.96 | +15.73 | +2.48 |
| 2002 | 52 | 49/49 | 0 | -9.34 | 34.20 | +43.54 | +1.26 | +2.76 |
| 2003 | 52 | 49/49 | 0 | 27.67 | 50.09 | +22.43 | -1.67 | +2.22 |
| 2004 | 53 | 49/49 | 0 | 11.09 | -3.69 | -14.77 | -2.49 | -4.14 |
| 2005 | 52 | 49/49 | 0 | 12.92 | 35.07 | +22.15 | +9.15 | +5.72 |
| 2006 | 52 | 49/49 | 0 | 11.68 | 42.59 | +30.91 | +8.06 | -2.26 |
| 2007 | 52 | 49/49 | 0 | 6.30 | 26.37 | +20.07 | +25.48 | +9.15 |
| 2008 | 52 | 49/49 | 0 | -40.11 | -62.31 | -22.20 | -10.92 | +3.63 |
| 2009 | 53 | 49/49 | 0 | 32.52 | 31.72 | -0.79 | -20.05 | -9.71 |
| 2010 | 52 | 49/49 | 0 | 17.76 | 6.88 | -10.89 | -2.88 | +0.86 |
| 2011 | 52 | 49/49 | 0 | 1.04 | -11.81 | -12.85 | -6.58 | -2.18 |
| 2012 | 52 | 49/49 | 0 | 16.23 | 10.58 | -5.65 | -1.16 | -0.25 |
| 2013 | 52 | 49/49 | 0 | 25.74 | 27.73 | +1.99 | +5.70 | +5.06 |
| 2014 | 52 | 49/49 | 0 | 6.29 | -1.53 | -7.81 | +1.20 | +1.24 |
| 2015 | 53 | 49/49 | 0 | -10.48 | -15.54 | -5.06 | +8.38 | +4.66 |
| 2016 | 52 | 49/49 | 0 | 26.00 | 38.95 | +12.94 | +3.93 | -6.18 |
| 2017 | 52 | 49/49 | 0 | 21.53 | 5.69 | -15.84 | -2.09 | +0.16 |
| 2018 | 52 | 49/49 | 0 | -11.55 | 5.98 | +17.53 | +23.98 | +1.40 |
| 2019 | 52 | 49/49 | 0 | 21.67 | 20.14 | -1.53 | -3.35 | -0.79 |
| 2020 | 53 | 49/49 | 0 | 22.23 | 40.80 | +18.57 | +40.71 | +12.37 |
| 2021 | 52 | 49/49 | 0 | 17.64 | 34.32 | +16.69 | +0.79 | -5.12 |
| 2022 | 52 | 49/49 | 0 | -7.81 | -51.65 | -43.84 | -10.15 | +4.12 |
| 2023 | 52 | 49/49 | 0 | 13.79 | 7.87 | -5.92 | -2.03 | -2.59 |
| 2024 | 52 | 49/49 | 0 | 15.35 | -12.94 | -28.29 | -1.61 | -2.01 |
| 2025 | 52 | 49/49 | 0 | 16.26 | 43.84 | +27.58 | -3.45 | +4.57 |

## Future work (not run)

Proposed analyses include stronger weight decay, logit caps or temperature, a cost-scaled
turnover penalty, a 1-SE selection rule and sequence models. Proposed comparators include
momentum and minimum variance with covariance shrinkage (Ledoit & Wolf, 2004).
Any analysis on the opened test is post-hoc/exploratory.
A new confirmatory claim requires separately registered evaluation on unseen data.

## References

- Bailey, D. H., Borwein, J. M., López de Prado, M., & Zhu, Q. J. (2014). Pseudo-mathematics and financial charlatanism: The effects of backtest overfitting on out-of-sample performance. Notices of the AMS, 61(5), 458–471.
  Explains why searching many backtests can inflate apparent performance.
- Bailey, D. H., Borwein, J. M., López de Prado, M., & Zhu, Q. J. (2017). The probability of backtest overfitting. Journal of Computational Finance, 20(4), 39–69.
  Frames the risk that a configuration selected in sample underperforms out of sample.
- Breiman, L. (2001). Random forests. Machine Learning, 45(1), 5–32.
  Provides the model class for Family L's random-forest predictor.
- Clark, T. E., & McCracken, M. W. (2001). Tests of equal forecast accuracy and encompassing for nested models. Journal of Econometrics, 105(1), 85–110.
  Motivates caution about the null distribution in the nested F1–HAR comparison.
- Clark, T. E., & West, K. D. (2007). Approximately normal tests for equal predictive accuracy in nested models. Journal of Econometrics, 138(1), 291–311.
  Motivates a nesting caveat; distortion for this neural QLIKE procedure is not established.
- Corsi, F. (2009). A simple approximate long-memory model of realized volatility. Journal of Financial Econometrics, 7(2), 174–196.
  Provides the multi-horizon HAR structure for the volatility benchmark.
- DeMiguel, V., Garlappi, L., & Uppal, R. (2009). Optimal versus naive diversification: How inefficient is the 1/N portfolio strategy? Review of Financial Studies, 22(5), 1915–1953.
  Motivates the equal-weight allocation anchor.
- Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. Journal of Business & Economic Statistics, 13(3), 253–263.
  Provides the forecast comparison test used for QLIKE loss differences.
- Duan, N. (1983). Smearing estimate: A nonparametric retransformation method. Journal of the American Statistical Association, 78(383), 605–610.
  Provides the training-residual smearing correction for retransformation from log variance.
- Duchi, J., Shalev-Shwartz, S., Singer, Y., & Chandra, T. (2008). Efficient projections onto the ℓ1-ball for learning in high dimensions. Proceedings of the 25th ICML, 272–279.
  Provides the simplex projection used in Study 1 residual controllers and the Study 5 Family L rank tilt.
- French, K. R. Data Library (US research returns incl. 49 industry portfolios). Tuck School of Business, Dartmouth. https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html
  Supplies the industry portfolio, market and risk-free return series.
- Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. Annals of Statistics, 29(5), 1189–1232.
  Provides the gradient boosting method underlying Family L's histogram-based implementation.
- Gonon, L. Course lecture framework for machine learning in finance (six-step recipe: Problem, Model, Data, Challenges, Pipeline, Robustness). Lecture material, university course.
  Provides the structure of the Study 5 course recipe table.
- Gu, S., Kelly, B., & Xiu, D. (2020). Empirical asset pricing via machine learning. Review of Financial Studies, 33(5), 2223–2273.
  Inspires Study 5's reduced model ladder.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. Scandinavian Journal of Statistics, 6(2), 65–70.
  Provides the multiplicity adjustment within registered test families.
- Ledoit, O., & Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices. Journal of Multivariate Analysis, 88(2), 365–411.
  Provides the covariance shrinkage estimator for the proposed Study 5 minimum-variance comparator.
- Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. ICLR 2019.
  Provides AdamW for neural training.
- Moreira, A., & Muir, T. (2017). Volatility-managed portfolios. Journal of Finance, 72(4), 1611–1644.
  Motivates the exploratory Study 2 volatility-managed SPY analysis.
- Newey, W. K., & West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. Econometrica, 55(3), 703–708.
  Provides HAC standard errors for the forecast-loss comparison.
- Patton, A. J. (2011). Volatility forecast comparison using imperfect volatility proxies. Journal of Econometrics, 160(1), 246–256.
  Motivates QLIKE when realized variance is a noisy volatility proxy.
- Politis, D. N., & Romano, J. P. (1994). The stationary bootstrap. Journal of the American Statistical Association, 89(428), 1303–1313.
  Provides the stationary bootstrap for paired weekly allocation returns.
- Welch, I., & Goyal, A. (2008). A comprehensive look at the empirical performance of equity premium prediction. Review of Financial Studies, 21(4), 1455–1508.
  Provides context for the macro predictor set and its revised vintage.
