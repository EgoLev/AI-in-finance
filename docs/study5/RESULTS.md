# Study 5 Official Results (French 49 Industries, 2000–2025)

**Status:** Official pre-registered test evaluation complete (`2000–2025`, 26 annual folds, `1,356` weekly decisions).
All outputs in `results/study5/final/` (test) and `results/study5/final_pretest/` (pre-test) were generated directly by `aatc.study5.tables.run_evaluation` with zero model exclusions, zero hard stops, and verified dual-lock provenance.

> **Important provenance disclosure (D-118 / D-120):** Before any pre-test (`1990–1999`) or test (`2000–2025`) fold was opened, the initial synthetic `controls` run at `planted_ic = 0.05` (using a 200-epoch proxy recipe except for `A1-S`) failed 7 of 8 neural allocators against the required 80% pass rate (`A1 30%`, `A1-S 60%`, `M1 25%`, `M2 70%`, `M3 30%`, `M5a 35%`, `M5b 40%`; only `F1 100%` and `M4 95%` passed). In an owner-approved post-failure amendment (**D-118**), two control changes were made: (1) `planted_ic` was raised from `0.05` to `0.10`, and (2) the 200-epoch proxy control recipe (and `A1-S` special case) was replaced with each task's frozen Freeze B recipe. Under the original `IC = 0.05` control, `A1` is excluded—making `H1`, `H3`, `HS2`, all six Family M tests, and `HA1_L1..L3` untestable (`p = 1`)—so every `A1`-dependent confirmatory test relies on the amended control. As documented in `docs/study5/D-118-correction.md` (**D-120**), the `exact_ceq_simplex` benchmark cited in D-118 is a single-period cost-ignoring CEQ surrogate—not an upper bound on multi-period net-of-cost power—and the diversified policy `softmax_4_rank21d` already passed 98.0% of replicates (95.0% on the 20 control seeds) at `IC = 0.05`. No further recalibration of controls was performed; all 9 core models and all 3 Family L models passed at `IC = 0.10` with their frozen recipes.

---

## Executive Summary

Across 26 out-of-sample test years (`2000–2025`, `1,356` weeks, `49` active industries every week, `κ = 5 bp` transaction costs, `λ = 0.5`), **none of the pre-registered confirmatory hypotheses are rejected after Holm adjustment (`0/3` primary, `0/2` Family S, `0/6` Family M, `0/6` Family L):**

1. **Primary H1 (`A1` vs `1/N` on CEQ):** **Not rejected.** `A1` achieves higher point CEQ (`0.1238` vs `0.0978`, `ΔCEQ = +0.0260`, 95% CI `[-0.0557, +0.1103]`, `p = 0.2669`, `p_Holm = 0.8008`), but slightly lower Sharpe (`0.483` vs `0.500`, `ΔSharpe = -0.017`) due to high concentration (`mean L1 = 1.803`), heavy weekly turnover (`1.471`, cumulative `5 bp` costs `0.997`), and deeper drawdown (`63.4%` vs `56.5%`).
2. **Primary H2 (`F1` vs `HAR` on weekly QLIKE):** **Not rejected.** `F1` (`QLIKE = 0.42892`) is statistically indistinguishable from `HAR` (`0.42894`; `ΔQLIKE = +0.000024`, NW HAC SE `0.00346`, `DM_t = +0.007`, `p = 0.4972`, `p_Holm = 0.8008`), though both beat `EWMA` (`0.44132`) and `F1` posts positive descriptive `R²_OOS(log variance) = +0.0580` (95% CI `[+0.0452, +0.0695]`).
3. **Primary H3 (Allocator learning-curve slope):** **Not rejected.** Mean slope of `dL = -CEQ(A1_s) + CEQ(B0)` on `log2(training years)` is `-0.00309` per doubling (95% CI `[-0.0197, +0.0132]`, `p = 0.3629`, `p_Holm = 0.8008`).
4. **Secondary families (S, M, L):** Shrinking `A1` toward `1/N` (`A1-S`, `ρ = 0.01`, D-115) halves turnover (`0.727/wk`) and yields the largest ΔCEQ among the tested contrasts vs `1/N` (`ΔCEQ = +0.0341`, `ΔSharpe = +0.059`, raw `p = 0.0804`, `p_Holm = 0.1608`), while classical ML models (`L1` Ridge, `L2` HGBR, `L3` Random Forest) deliver modest, lower-turnover gains over `1/N` (`ΔCEQ = +0.003` to `+0.010`, `Sharpe = 0.510–0.553`, `p_Holm >= 0.812`) and `A1` does not significantly outperform any classical ML model (`HA1_L1..L3`, all `p_Holm = 1.0`). No Family M modification significantly improves on `A1` (`0/6` rejected; `M5a` smaller net with dropout has the highest descriptive point CEQ `0.1535`, `p = 0.1312`, `p_Holm = 0.7870`).
5. **Hard stops:** **None triggered** (`S5-1`, `S5-2`, `S5-4` all clear on both pre-test and test).

---

## Part I — Pre-Registered Confirmatory Results (2000–2025)

All confirmatory tests follow `docs/study5/PROTOCOL.md` (Freeze B + D-118) and `docs/study5/PROTOCOL_FAMILY_L.md` (Freeze L-B, D-119):
- **Bootstrap:** paired stationary bootstrap, mean block length `8` weeks, `5,000` draws, seed `12345` (`0` draws dropped across all tests).
- **H2 test:** one-sided Diebold–Mariano test on weekly cross-industry mean QLIKE difference (`HAR − F1`) with Newey–West HAC variance (`lag = 4`).
- **Multiplicity control:** Holm step-down at `α = 0.05` separately within each pre-registered family: Primary (`3` tests), Family S (`2` tests), Family M (`6` tests), and Family L (`6` tests).

### 1. Primary Hypotheses (Holm over H1–H3, `α = 0.05`)

| Hypothesis | Comparison / Metric | Point Estimate | 95% CI (or HAC SE) | Raw `p` | `p_Holm` | Testable | Verdict (`α = 0.05`) |
|---|---|---:|---|---:|---:|:---:|---|
| **H1** | `CEQ(A1) − CEQ(B0)` (`0.1238 − 0.0978`) | `+0.0260` | `[-0.0557, +0.1103]` | `0.2669` | `0.8008` | Yes | **Not rejected** |
| **H2** | `QLIKE(HAR) − QLIKE(F1)` (`0.42894 − 0.42892`) | `+0.000024` | HAC SE `0.00346` (`t = +0.007`) | `0.4972` | `0.8008` | Yes | **Not rejected** |
| **H3** | Mean slope of `dL(Y, s)` on `log2(years)` | `-0.00309` | `[-0.01968, +0.01325]` | `0.3629` | `0.8008` | Yes | **Not rejected** |

Additional registered H1 / H2 diagnostics (descriptive context within the primary outputs):
- **H1 Sharpe contrast:** `Sharpe(A1) = 0.4826` vs `Sharpe(B0) = 0.4996`, `ΔSharpe = -0.0170` (95% CI `[-0.3116, +0.2643]`).
- **H2 benchmarks & variance `R²`:** `QLIKE(EWMA) = 0.44132` (worse than both `HAR` and `F1`); `R²_OOS(log variance) = +0.0580` (95% CI `[+0.0452, +0.0695]`).

### 2. Secondary Family S — Shrunk Neural Arm `A1-S` (Holm over 2, `α = 0.05`, D-115)

| Hypothesis | Comparison | `ΔCEQ` | 95% CI (`ΔCEQ`) | `ΔSharpe` | 95% CI (`ΔSharpe`) | Raw `p` | `p_Holm` | Verdict |
|---|---|---:|---|---:|---|---:|---:|---|
| **HS1** | `A1-S` vs `B0` (`1/N`) | `+0.0341` | `[-0.0146, +0.0820]` | `+0.0591` | `[-0.1439, +0.2755]` | `0.0804` | `0.1608` | **Not rejected** |
| **HS2** | `A1-S` vs `A1` | `+0.0081` | `[-0.0594, +0.0741]` | `+0.0762` | `[-0.1255, +0.2969]` | `0.4093` | `0.4093` | **Not rejected** |

### 3. Secondary Family M — Architecture & Objective Variants vs `A1` (Holm over 6, `α = 0.05`)

| Variant | Design Change vs `A1` | `CEQ` | `Sharpe` | `ΔCEQ` vs `A1` | `ΔSharpe` vs `A1` | `ΔTurn` vs `A1` | Raw `p` | `p_Holm` | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **M1** | Turnover penalty (`γ = 1e-4`, 1600 ep) | `0.1295` | `0.497` | `+0.0057` | `+0.0145` | `-0.052` | `0.3985` | `1.0000` | **Not rejected** |
| **M2** | Negative Sharpe loss (1600 ep) | `0.0897` | `0.454` | `-0.0341` | `-0.0287` | `-0.415` | `0.7882` | `1.0000` | **Not rejected** |
| **M3** | Macro regime one-hot (200 ep) | `0.1459` | `0.562` | `+0.0222` | `+0.0799` | `-0.033` | `0.2060` | `1.0000` | **Not rejected** |
| **M4** | Logistic direction classifier (800 ep) | `0.0982` | `0.503` | `-0.0256` | `+0.0206` | `-1.444` | `0.7309` | `1.0000` | **Not rejected** |
| **M5a** | Smaller `[8, 8]` + dropout `0.1` (400 ep) | `0.1535` | `0.581` | `+0.0297` | `+0.0984` | `+0.051` | `0.1312` | `0.7870` | **Not rejected** |
| **M5b** | Wider `[32, 32]` + dropout `0.1` (800 ep) | `0.1278` | `0.490` | `+0.0040` | `+0.0072` | `+0.063` | `0.4339` | `1.0000` | **Not rejected** |

*(Registered Family M reverse-direction diagnostics `p_worse`: `M1 0.6017`, `M2 0.2120`, `M3 0.7942`, `M4 0.2693`, `M5a 0.8690`, `M5b 0.5663`.)*

### 4. Secondary Family L — Classical ML Complexity Ladder (Holm over 6, `α = 0.05`, D-119)

*Limitation (pre-registered in `PROTOCOL_FAMILY_L.md`): Family L uses a fixed, bounded predict-then-allocate rank tilt (`τ = 4.0`) while `A1` learns weights end-to-end, so `HA1_Lk` contrasts mix model class and allocation rule.*

| Hypothesis | Comparison | `ΔCEQ` | 95% CI (`ΔCEQ`) | `ΔSharpe` | 95% CI (`ΔSharpe`) | Raw `p` | `p_Holm` | Verdict |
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

Source: `results/study5/final/ladder_summary.csv`.

| Order | Path | Model Class | Status | CEQ | Sharpe | Mean Turn / wk | Total Costs | Max DD | Mean `L1` vs `1/N` |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|
| 1 | `B0` | `equal_weight` | included | `0.0978` | `0.500` | `0.017` | `0.0115` | `56.5%` | `0.000` |
| 2 | `B1` | `market` (no costs) | included | `0.0803` | `0.418` | `0.000` | `0.0000` | `54.2%` | — |
| 3 | `B2` | `static` | included | `0.0902` | `0.467` | `0.021` | `0.0140` | `52.2%` | `1.407` |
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

Source: `results/study5/final/h3_table.csv`, `h4_table.csv`, `h3.json`, `h4.json`.
*(Negative `dL = -CEQ(A1_s) + CEQ(B0)` means `A1_s` beats `1/N`; negative `dQ = QLIKE(F1_s) − QLIKE(HAR_s)` means `F1_s` beats `HAR`.)*

| Training Size | Mean Training Years | Mean `dL` (`A1` vs `B0`) | Mean `dQ` (`F1` vs `HAR`) |
|---|---:|---:|---:|
| `5` yr | `5.0` | `-0.0194` | `+0.00513` |
| `10` yr | `10.0` | `+0.0134` | `+0.00377` |
| `20` yr | `20.0` | `-0.0349` | `-0.01045` |
| `40` yr | `40.0` | `-0.0073` | `-0.01067` |
| `all` | `84.4` | `-0.0259` | `-0.00006` |

- **H4 (descriptive only, excluded from Holm):** mean slope of `dQ` on `log2(training years)` is `-0.00236` (95% CI `[-0.00479, +0.000006]`, unadjusted one-sided `p = 0.0260`). The pattern is non-monotonic: `F1` trails `HAR` at `5–10` years, improves at `20–40` years (`-0.0105` / `-0.0107`), and reverts to near zero (`-0.00006`) when expanding to the full ~84-year history.

### 3. Cost Sensitivity (`κ = 0, 5, 10, 25 bp`, `2000–2025`)

Source: `results/study5/final/secondary_cost_sensitivity.csv` (all 14 paths).

| Path | `0 bp` CEQ (Sharpe) | `5 bp` CEQ (Sharpe) | `10 bp` CEQ (Sharpe) | `25 bp` CEQ (Sharpe) |
|---|---|---|---|---|
| `B0` (`1/N`) | `0.0982` (`0.502`) | `0.0978` (`0.500`) | `0.0973` (`0.497`) | `0.0960` (`0.491`) |
| `B1` (Market) | `0.0803` (`0.418`) | `0.0803` (`0.418`) | `0.0803` (`0.418`) | `0.0803` (`0.418`) |
| `B2` (Static) | `0.0907` (`0.470`) | `0.0902` (`0.467`) | `0.0897` (`0.465`) | `0.0881` (`0.456`) |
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

| Path | `2000–2012` CEQ (Sharpe, MaxDD) | `2013–2025` CEQ (Sharpe, MaxDD) |
|---|---|---|
| `B0` (`1/N`) | `0.0751` (`0.359`, `56.5%`) | `0.1204` (`0.679`, `38.1%`) |
| `B1` (Market) | `0.0239` (`0.119`, `54.2%`) | `0.1368` (`0.788`, `33.8%`) |
| `B2` (Static) | `0.0546` (`0.266`, `52.2%`) | `0.1258` (`0.719`, `41.0%`) |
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
- **M4 classification (`2000–2025`):** `accuracy = 0.5100` vs prevalence-benchmark accuracy `0.5102` (actual positive-class prevalence `0.4910`), `AUC = 0.5117` (chance `0.500`), `Brier = 0.24992` vs prevalence-benchmark `0.24990`—`M4` is slightly worse than the constant prevalence benchmark on both accuracy and Brier, indicating virtually no out-of-sample directional skill and keeping `M4` near `1/N`.
- **M5 tuning overfitting gap (`≤ 1989`):** `M5a` (`[8, 8]` + dropout) has a `3×` smaller train-minus-validation gap (`0.125` at 400 ep) than `A1` (`0.382` at 800 ep) and `M5b` (`0.430` at 800 ep).
- **M3 macro regimes (`2000–2025`):** `M3` beats `A1` in all four `(dfy, tms)` states (`+0.044`, `+0.007`, `+0.030`, `+0.007` CEQ), with both lagging `B0` in state `1` (`241` weeks: `M3 0.027`, `A1 0.020` vs `B0 0.072`).

### 5. ETF Continuity Check (`2013–2025` — **Period Previously Observed**)

Source: `results/study5/final/etf_continuity.csv` (`678` weeks, `0` weeks dropped, last holding exit `2026-01-05`; industry-trained `A1` weights scored on `SPY, IEF, GLD, SHY` with zero retraining on ETFs).

| Model | Label | Weeks | CEQ | Sharpe | Mean Turn / wk | Total Costs | Max DD |
|---|---|---:|---:|---:|---:|---:|---:|
| `A1` | continuity check, period previously observed | `678` | `0.0819` | `0.528` | `0.722` | `0.2447` | `22.7%` |
| `B0` (`1/N`) | continuity check, period previously observed | `678` | `0.0636` | `0.778` | `0.009` | `0.0031` | `13.6%` |
| `60/40` | continuity check, period previously observed | `678` | `0.0910` | `0.794` | `0.008` | `0.0028` | `20.7%` |

Over `2013–2025`, the transferred `A1` allocator beats `1/N` on CEQ (`0.0819` vs `0.0636`) while trailing `60/40` (`0.0910`), and both passive mixes (`60/40` and `1/N`) outperform `A1` on Sharpe and drawdown. This mirrors the qualitative takeaway of Study 1, though direct numerical comparison is qualified by Study 5's close-to-close timing (1-trading-day lag) versus Study 1's Friday-close → Monday-open execution.

### 6. Pre-Test Summary (`1990–1999` — Report-Only)

Source: `results/study5/final_pretest/` (`520` weeks, `inference_status: "descriptive pre-test only"`, all rejection labels suppressed, zero hard stops).
- `B0` (`1/N`): `CEQ = 0.1250`, `Sharpe = 0.622`; `B1` (Market): `CEQ = 0.1632`, `Sharpe = 0.847`; `B2` (Static): `CEQ = 0.0851`, `Sharpe = 0.317`.
- `A1`: `CEQ = 0.2113` (`ΔCEQ vs B0 = +0.0862`), `Sharpe = 0.842`; `A1-S`: `CEQ = 0.1890`, `Sharpe = 0.995` (`ΔSharpe vs B0 = +0.374`).
- `F1` vs `HAR`: `QLIKE = 0.4335` vs `0.4344` (`ΔQLIKE = +0.0009`, `R²_OOS = +0.1006`).
- Family L (`L1 / L2 / L3`): `CEQ = 0.1585 / 0.1588 / 0.1539`, `Sharpe = 0.809 / 0.822 / 0.797`.
- Family M (`M1..M5b`): `CEQ` ranged from `0.1267` (`M4`) / `0.1277` (`M2`) up to `0.2294` (`M1`).

---

## Part III — Provenance, Execution Record & Known Limitations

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

1. **D-118 / D-120 positive-control amendment:** The initial `controls` run at `planted_ic = 0.05` (with a 200-epoch proxy recipe except for `A1-S`) failed 7 of 8 neural allocators against the 80% bar (`A1 30%`, `A1-S 60%`, `M1 25%`, `M2 70%`, `M3 30%`, `M5a 35%`, `M5b 40%`; only `F1 100%` and `M4 95%` passed). D-118 was an owner-approved post-failure amendment applied while `1990–2025` remained unopened that both raised `planted_ic` from `0.05` to `0.10` and replaced the 200-epoch proxy control recipe with each task's frozen Freeze B recipe. Under the original `IC = 0.05` control, `A1` is excluded—making `H1`, `H3`, `HS2`, all six Family M tests, and `HA1_L1..L3` untestable (`p = 1`)—so every `A1`-dependent confirmatory test relies on the amended control. As clarified in `docs/study5/D-118-correction.md` (D-120), `exact_ceq_simplex` is a single-period cost-ignoring CEQ surrogate rather than a power upper bound (`softmax_4_rank21d` already passed 98% at `IC = 0.05`). On the pure-noise controls in the D-118 / Family L control suites, neural allocators lost `0.023–0.051` CEQ vs `1/N` and Family L lost `0.017–0.024` CEQ vs `1/N` (measured cost of overfitting/trading on pure noise; `docs/study5/IMPLEMENTATION_NOTES.md`).
2. **A1-S provenance (D-115 / D-118):** `A1-S` (`ρ = 0.01`, `lr = 0.01`, `wd = 0.0001`, `100` epochs) was introduced as a secondary arm after inspecting `tuning_ext` and `rho_table.json` on `≤ 1989` data only (never on pre-test or test data).
3. **Epoch-boundary caps (D-109 / D-110 / D-117):** For `A1`, `M1`, `M2`, `M4`, and `M5b`, the best checkpoint lies at the grid boundary and the models may be undertrained (`PROTOCOL §14`): `A1`, `M4`, and `M5b` were frozen at `800` epochs (400→800 improvement `< 1 SE`), and `M1` and `M2` were frozen at the single extended `1600`-epoch boundary with no further extension by design; `F1` selected `50` epochs (lowest checkpoint of its grid).
4. **Family L grid corners & allocation rule (D-119):** `L1` selected the strongest Ridge penalty (`alpha_per_obs = 10.0`) and `L2` selected a corner (`max_iter = 200`, `max_leaf_nodes = 15`, `learning_rate = 0.03`), with no grid extension by design; several `L2` tuning configs produced zero-split trees identical to `1/N`. `A1`-vs-`Lk` contrasts mix model class and allocation rule (end-to-end vs fixed `τ = 4.0` rank tilt).
5. **Implementation qualifications (`docs/study5/IMPLEMENTATION_NOTES.md`):** `ρ = 0.001` entered the `rho_grid` via rounding discretion relative to `0.1 × ρ0 = 0.00118` (D-113/D-114); `completion.json:max_rss_mib` measures parent-process RSS at session boundaries rather than worker peaks; `RandomForest` casts input features to `float32` internally; `A1-S` synthetic controls include its frozen penalty; parquet inputs are decoded before phase truncation (D-108).
6. **Timing, tradability & transaction-cost optimism vs Study 1 (D-101, PROTOCOL §14):** French 49 industry portfolios are value-weighted research portfolios (not directly tradable), and `5 bp` is optimistic for them (`PROTOCOL §14`); at `10 bp`, `A1`'s CEQ (`0.0855`) already falls below `1/N` (`0.0973`). In addition, Study 5 uses close-to-close holding windows with a 1-trading-day execution lag rather than Study 1's ETF Friday-close → Monday-open execution, so Study 5 metrics are not directly comparable to Study 1 ETF figures.
