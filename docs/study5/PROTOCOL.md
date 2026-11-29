# Study 5 protocol: more data, a clearer target (Freeze B + post-Freeze-B amendment D-118)

Status: Freeze B with one documented post-Freeze-B amendment (**D-118**, 2026-11-28), hash-locked in
`configs/study5.lock`. **Pre-test (1990-1999) and test (2000-2025) remain strictly unopened.**
All eight tuned recipes (`training.tuned`) and `training.a1s` are unchanged from original Freeze B
(`9b9db87`, verified by `tuned_sha256` in `configs/study5.lock` and by unit test). D-118 amends only
the synthetic controls (`controls.generator.planted_ic` raised from `0.05` to `0.10`, calibrated
strictly on the exact CEQ-simplex oracle in `docs/study5/oracle-power-D118.json` because the oracle
itself had only 56% power / 2.3% chance of clearing the 16/20 bar at `0.05`; every task now runs in
controls with its actual frozen Freeze B recipe instead of a 200-epoch proxy), corrects the D-115
provenance wording (section 2.2), aligns `configs/study5.yaml` with `config.py`, and records audit
engineering fixes. **No further changes to controls are permitted after the D-118 controls rerun.**
Parameters live in `configs/study5.yaml` (key names are quoted as `section.key`). The decisions
behind this design are D-096, D-097, D-101 to D-118 in `docs/course/DECISIONS.md`. The old Study 5
(deep hedging of an option) is archived in `docs/archive/study5-deep-hedging/` and is not part of
this study.

## 1. Why this study

Study 1 asked whether a neural network can adjust three strategy sleeves weekly on four ETFs; Study 2
repeated the question with a larger design (A1a, K) and added a volatility forecaster. Neither beat the
simple baselines, with 722 test weeks and about 350 training weeks per fold. The course branch
(`docs/course/WHAT_MATTHIEU_DID.md`) tried smaller networks, regularisation, a turnover penalty, a
negative-Sharpe loss, regimes, risk targeting and direction prediction on the same four ETFs. No
candidate passed its confirmation gate. His own conclusion was that further progress needs genuinely new
data.

The course teaches that deep learning needs plentiful data and a decent signal-to-noise ratio. This
study changes those two things and, necessarily, the universe, the timing and the network architecture (sections 4 and
6), while keeping the loss and the costs of Study 1:

1. **More data.** 49 US industry portfolios, daily, 1926-2026, instead of 4 ETFs from 2006. One
   network is shared by all industries (it scores one industry at a time from that industry's own
   features), so the first test fold already has about 3,700 training weeks and about 170,000 active industry-weeks instead of
   about 350 weeks (the industries share their weekly market outcomes, so the industry-weeks are not independent).
2. **A less noisy target.** Next-week return variance is far more predictable than the next-week
   return. A volatility forecaster that starts as the standard HAR model and learns only a correction
   is a fair test of whether a network can add anything beyond a strong baseline.

The course ideas are not dropped. They are **repeated on the new data as a secondary, pre-registered family M**
(section 2.1), because an out-of-sample replication on a panel that is more than ten times larger is new evidence,
not duplication. The source of family M is the work of **Matthieu** (`docs/course/WHAT_MATTHIEU_DID.md` and his plans
`docs/plans/course-*.md`): the turnover penalty, the negative-Sharpe loss, regime conditioning, direct momentum
prediction, and the size/dropout ablation. On the four ETFs none of them passed confirmation; the course also tested a
10% volatility cap (nearly neutral for the portfolio) and a ridge volatility forecast (lower forecast error, no
portfolio effect), which motivates the forecaster here. The questions are whether this larger panel (which also changes the universe, the timing and the architecture,
section 4) changes the answer, whether Matthieu's ideas matter with more data, and whether a network can improve a
strong volatility baseline. A result cannot be attributed to the amount of data alone.

## 2. Hypotheses and decision rules

Three confirmatory hypotheses, one-sided, level 0.05, Holm-adjusted together (`inference.holm_family`).
Test window: weekly decisions from 2000-01 to 2025-12 (`split.test`), 26 annual refits.

| ID | Statement | Statistic and test |
|---|---|---|
| H1 | The pooled allocator (5-seed ensemble) has a higher objective than 1/N. | `Delta = CEQ(allocator) - CEQ(1/N)` over all test weeks, net of costs. Paired stationary bootstrap (mean block 8, 5,000 draws, seed 12345). One-sided p = `(1 + #{Delta* <= 0}) / (B + 1)` (percentile bootstrap p, section 9.6). |
| H2 | The HAR-residual forecaster has a lower QLIKE than HAR. | Weekly cross-industry mean of `QLIKE(HAR) - QLIKE(net)`; Diebold-Mariano with Newey-West lag 4 (`inference.dm_lag`); one-sided p = `Phi(-t)` where `t = mean/SE`. |
| H3 | More training data lowers the allocation loss. | Learning-curve slope (section 9.3), one-sided, paired bootstrap. |

Definitions. Annualisation A = 52. `CEQ(r) = A * (mean(r) - 0.5 * var(r, ddof=1))` of weekly net returns
(the formula of `aatc.evaluation.metrics`). Sharpe is always annualised (A = 52). The allocation loss of a block is `L = -CEQ`. Sharpe uses the
French daily `RF` compounded over the holding window.

Secondary, descriptive only (no test, no selection): Sharpe, CEQ, turnover, maximum drawdown,
subperiods 2000-2012 and 2013-2025, the market and static-optimal benchmarks, cost sensitivity
(`loss.kappa_sensitivity_bps`), OOS R-squared of log variance versus HAR, QLIKE versus the EWMA
benchmark, the learning curve of the forecaster (H4, same slope statistic, not in the Holm family),
and the ETF continuity check (section 9.5).

**Reading of results (fixed now).** The study reports a measurable improvement only if H1 or H2 is
rejected after Holm adjustment and its controls passed (section 10). A rejection of H3 alone is a data
statement, not an improvement. The Holm family always keeps its three members, even when a control
excludes a model (conservative); the Holm adjustment is written and tested in `aatc.study5`. If nothing is rejected, that is the result and is reported as such. A
positive H3 slope (more data, worse loss) is a reportable finding about non-stationarity, not a
failure of the study.

### 2.1 Secondary family M (credit: Matthieu)

Six variants (five ideas; M5 has two sizes) of the frozen allocator A1, each with its own pre-registered hypothesis, from Matthieu's course work
(definitions in section 6.1; the turnover coefficient and the Sharpe-loss formula are his, written down before the
corresponding screen results, although earlier ETF results had informed his choice of candidates; the regime, momentum mapping and size variants are adaptations to industries and are marked as such). This family is
secondary: it does not change H1-H3, and it has its own Holm adjustment over its six tests (`inference.holm_family_m`).

Common rules. Same data, splits, embargo, 5 seeds, ensemble, costs, controls and metrics as A1. Each variant is tuned once
on data up to 1989 from the same grid as A1 (no other search; the epoch count is chosen by validation early stopping among
the checkpoints up to 800 epochs, or up to 1600 for the tasks that the boundary rule of section 8.1 extends). Freeze B records one recipe per task (`training.tuned`: A1, F1 and the six variants).
Ties in the validation loss are broken by fewer epochs, then the smaller learning rate, then the smaller weight decay.
If the best checkpoint is the last one of the task (800, or 1600 after the extension), it is frozen and the boundary is reported (section 8.1). **Every variant must pass its positive and its noise control (section 10) or it is
excluded** (excluded variants stay in the Holm family with `p = 1` and are reported as excluded; an excluded A1 makes
H1, H3 and all six contrasts with A1 untestable, so their `p = 1`; an excluded F1 gives H2 `p = 1`). Test statistic for each variant
`V`: `Delta_V = CEQ(V ensemble) - CEQ(A1 ensemble)` over all test weeks, net of costs; one-sided paired stationary bootstrap
(section 9.6), `p = (1 + #{Delta_V* <= 0}) / (B + 1)`. Descriptive for every variant: `Delta` against 1/N, Sharpe,
turnover, and the one-sided "worse" p `(1 + #{Delta_V* >= 0}) / (B + 1)` (not Holm-adjusted).

| ID | Hypothesis (one-sided, variant better than A1) | Specific descriptive metric | Reading of each outcome |
|---|---|---|---|
| M1 | A turnover penalty improves CEQ. | Change in mean turnover and in total costs. | Rejected after Holm: the penalty helps with more data, unlike the ETFs. Not rejected and `Delta >= 0`: no evidence (his null). `Delta < 0` and worse-p < 0.05: the penalty hurts. If turnover falls but CEQ does not rise: the penalty only trades return for cost. |
| M2 | Training on the negative annualised Sharpe improves CEQ. | `Delta` Sharpe, `Delta` CEQ. | Rejected: Sharpe training helps with more data. Not rejected: no evidence. Higher Sharpe with lower CEQ: the loss changes the risk-return trade-off, not the quality. |
| M3 | Conditioning on a discrete regime built from Goyal-Welch inputs improves CEQ. | CEQ by regime (4 states), share of weeks per state. | Rejected: discrete regimes add information over the continuous inputs of A1. Not rejected: the continuous macro inputs of A1 already carry it, or there is none. `Delta < 0`: the information loss of discretising hurts. |
| M4 | Predicting each industry's direction directly (cross-sectional momentum) improves CEQ. | Out-of-sample Brier score, accuracy and AUC against the prevalence forecast. | Rejected: direct prediction beats allocating by the portfolio loss. Not rejected with AUC near 0.5: no predictable direction. Better AUC but no better CEQ: predictability exists but is not tradable after costs. |
| M5a | A smaller network (hidden 8-8) with dropout improves CEQ. | Gap between training loss and validation loss at the chosen epoch. | Rejected: a smaller regularised network does better, which suggests A1 overfits (width and dropout change together, so the cause is not separated). Not rejected: no evidence of overfitting at this size. `Delta < 0`: no gain from the smaller network (the cause is not separated). |
| M5b | A larger network (hidden 32-32) with dropout improves CEQ. | Same gap. | Rejected: more capacity with dropout helps with more data (width and dropout change together). Not rejected: no evidence that capacity is limiting. `Delta < 0`: no gain from the larger network (the cause is not separated). M5a and M5b are read together as the capacity direction. |

Family M never changes the reading of H1-H3 and is never used to choose a model for the primary results.

### 2.2 Secondary arm A1-S (D-115, fixed rho = 0.01, decided after tuning_ext and rho_table.json on data <= 1989; pre-test and test unopened)

A1-S is the allocator A1 (same inputs, network, loss, objective, folds, seeds and ensemble) trained with a FIXED shrinkage penalty and a FIXED recipe:
`rho = 0.01`, `lr = 0.01`, `weight_decay = 0.0001`, `epochs = 100` (`training.a1s` in the config; it is not part of `training.tuned`, so it was locked before Freeze B by Freeze A amendment 4).
Provenance (corrected in D-118): A1-S was added **after** inspecting `tuning_ext` and `rho_table.json` on tuning data `<= 1989` only (no pre-test 1990-1999 or test 2000-2025 data was read). While `rho = 0.01` matches the break-even `rho0 = 0.0118` measured on the inner training weeks (data `<= 1979`, D-113/D-114) rounded to the grid, it is also the row of `rho_table.json` with the highest validation ratio against 1/N (1.8 SE, L1 1.20), so A1-S is **not** claimed to be independent of the `<= 1989` validation ranking; the primary model A1 keeps `rho = 0` by the pre-registered validation rule without override. The other three values (`lr = 0.01`, `weight_decay = 0.0001`, `epochs = 100`, validation loss `-0.1855`) are the best row within `rho = 0.01` in `tuning_ext` (data `<= 1989`). A1-S is therefore reported as a post-`tuning_ext` / post-`rho_table` secondary arm chosen on tuning data `<= 1989` (never on pre-test or test data). Known limitation: its validation loss is worse than that of A1 (`-0.2302`) and it responds to observed properties of A1 on tuning data `<= 1989` (D-112, D-116).

Secondary family S (own Holm adjustment over two tests, `inference.holm_family_s`; it never changes H1-H3, their Holm family or their numbers):

| ID | Hypothesis (one-sided, level 0.05) | Statistic |
|---|---|---|
| HS1 | The shrunken allocator A1-S has a higher objective than 1/N. | `Delta = CEQ(A1-S ensemble) - CEQ(B0)`, same paired stationary bootstrap, indices and one-sided percentile p as H1. |
| HS2 | A1-S has a higher objective than A1. | `Delta = CEQ(A1-S ensemble) - CEQ(A1 ensemble)`, same bootstrap and p. |

Controls: A1-S runs the same positive, noise, initialisation and future-poisoning controls as A1 (section 10), with its own recipe. If it fails a control it is **excluded** (reported as excluded); this is never a hard stop
(S5-1 counts A1 and F1 only). An excluded A1-S makes HS1 and HS2 untestable (`p = 1`, still in the family of two); an excluded A1 makes HS2 untestable and leaves HS1 testable. A1-S is trained for every pre-test and test
fold and seed like A1 (no learning curve, no static-optimal anchor, no stored network state). It is never used to choose a model for the primary results, and it cannot rescue a primary non-rejection: the reading of results above refers to H1 and H2 only.

## 3. Data

### 3.1 Sources (all already in the repository, hash-locked by their manifests)

| Input | File | Use |
|---|---|---|
| 49 industry returns | `data/study2/french/industry49.parquet` | Daily value-weighted total returns, decimal, 1926-07-01 to 2026-09-30. NaN = missing. |
| Market | `data/study2/french/market.parquet` | `Mkt-RF`, `RF`; market return = `Mkt-RF + RF`. |
| Macro | `data/study4/macro/goyal_monthly_derived.parquet` | `dp`, `tms`, `dfy`, monthly, last observation 2025-12. |
| ETFs | `data/snapshot/` | SPY, IEF, GLD, SHY, continuity check only. |

### 3.2 Unbalanced panel (human amendment A3)

The panel has 40 industries in 1926 and 49 from 1970; eight industries have gaps after they
start (Rubbr, Paper, PerSv and five with 1-2 missing days).

- An industry is **active** at decision `D_w` only if all of its last `panel.valid_lookback_days` daily
  returns up to and including `D_w` are valid (not NaN). The rule uses only data timestamped `<= D_w`.
  Until then it has weight 0. If a return of an active industry inside the holding window is missing,
  it is set to 0 for that day (the position earns nothing), counted, and the count per year is
  reported. Any such event in a test week is hard stop S5-4.
- 1/N, the allocator softmax, the static-optimal fit, the market-state features and every
  cross-sectional rank use only the active industries of that week. A decision with fewer than
  `panel.min_active_assets` active industries is skipped (no training row, no evaluation week); the rule does not
  apply to the four-ETF check of section 9.5, whose rank universe is the four ETFs.
- Inactive industries enter the simulator with weight exactly 0 and return filled with 0, so entering
  and leaving positions are charged as turnover like any other trade.
- The protocol and `RESULTS.md` must list the number of active industries per year. Expected: 49 for
  every test week from 2000 (any other value is hard stop S5-4). The author has already seen the metadata that 49
  industries are active in every year from 2000, so this is a consistency check on the pipeline, not a
  new finding.

### 3.3 Macro availability and the test end (human amendment A2, tightened in D-118)

Macro value of variable `v` for a decision in calendar month `M` is the exact monthly observation of
month `M - k_v` (`macro.publication_lag_months`: `tms` 1, `dfy` 1, `dp` 4, the Study 4 lags). If the
observation for exact month `M - k_v` is missing or non-finite, the macro feature is `NaN` and the
decision week is dropped; no value is ever forward-filled across gaps or past the last observation.
The Goyal-Welch file ends in 2025-12, so lag-1 variables are available for decisions through 2026-01.

- **Pre-registered rule: the test ends at 2025-12-31** (`split.test.last_year`). No value is
  forward-filled or imputed beyond its lag. No decision after 2025-12-31 is made; the holding window of the last decision may settle in January 2026 (section 4).
- The FRED rebuild of `tms`/`dfy` was considered (the series are in the repository) and rejected for
  the primary study: it would splice two sources for at most one year. It is not run.
- The macro series are final revised values, not real-time vintages. The publication lag only
  approximates availability (limitation, section 14).

### 3.4 Data previously touched (excluded from any "untouched" claim)

| Data | Earlier use |
|---|---|
| 49 industries, daily, 1926-2026 | Study 2: format, unit and missing-code checks. Study 4 stage 1: counts, missing codes and a monthly-versus-compounded-daily comparison over the whole file. This session: valid counts per year and first valid dates. No mean returns, Sharpe ratios or models; the monthly-versus-compounded-daily comparison compared return levels of the same series, not performance. |
| 10 industries + market, daily, to 2025 | Study 2 forecaster: training inputs of the annual cold fits (scored on the ETFs only). |
| Goyal-Welch monthly | Study 4 acquisition and derivation; this session: first and last valid month. |
| ETFs 2006-2026 | Studies 1 and 2 (v2.0 results) and all course experiments. |

The claim made for Study 5 is therefore limited to: **no model of ours has been evaluated on the
49-industry panel before this protocol is frozen.** The authors know the general history of US
equities; that cannot be excluded. This design was chosen after the Study 1 and 2 results and the
course results were known (all on ETFs).

## 4. Weekly timing and accounting

A week is the set of trading days of one ISO calendar week (Monday to Sunday). Before 1952 this
includes Saturday trading days, so some weeks have six days. Every week with at least one trading day is
a week; short weeks give short holding windows, and the realised variance is scaled by `5 / n_days`
(`forecaster.rv_normalise_to_days`). A week belongs to the year of its decision day `D_w`. Notation: `D_w` = last trading day of week `w`;
`E_w` = the trading day after `D_w` (the first trading day of week `w+1`).

- **Decision** at the close of `D_w`, using only data timestamped `<= D_w` (R1, R2).
- **Execution** at the close of `E_w`. **Holding window** `(E_w, E_{w+1}]`; the weekly return is the
  `prod(1 + r_d) - 1` over the daily returns `r_d` of that window. The return of `(D_w, E_w]` belongs to the previous portfolio.
- A week is evaluable only if `E_{w+1}` is not after the last data date. The last test decision is the
  last `D_w` on or before 2025-12-31; its holding window may end in 2026 (the data run to 2026-09).
- Accounting as in `AGENTS.md`: `p_t` long-only on the simplex, drift
  `p~_t = p_{t-1} (1 + R_{t-1}) / (1 + p_{t-1}' R_{t-1})`, turnover `T_t = sum |p_t - p~_t|`, net return
  `r_t = (1 - kappa T_t) (1 + p_t' R_t) - 1`, first week `p~ = p`. `kappa = loss.kappa_bps` = 5 bp.

**Deviation from Study 1 (human amendment A4, D-101).** Study 1 decided at the Friday close and traded
at the Monday open. The French data have no open prices, so Study 5 trades at the next trading day's
close. This is the conservative close-to-close reading: nothing earned between the decision close and
the execution close accrues to the new portfolio. Results are therefore not numerically comparable to
Study 1 and are not compared in any test.

## 5. Features

All windows are trading days and come from `configs/study5.yaml`. All features are computed from
returns timestamped `<= D_w`; future-poisoning tests (section 10) cover them.

Per industry `i` and week `w` (7 features): cumulative returns over `features.return_windows`
(4 features), the long momentum `features.momentum_long` (return from `t-252` to `t-21`), and
volatilities over `features.volatility_windows` (2). Each feature is replaced by its rank among the
active industries of that week, scaled to `[-0.5, 0.5]` (`features.cross_section`).

Market state (2): French market cumulative return and volatility over `features.market` windows,
standardised with fold-fixed statistics.

Macro (3): `tms`, `dfy`, `dp` with the lags of section 3.3, standardised with fold-fixed statistics.

**Fold-fixed statistics** (`macro.standardize`): the mean and standard deviation are computed once per
fit on the allowed training rows of that fit (after the embargo) and applied unchanged to the training
and the evaluation rows. Rank ties use the average rank (`features.rank_ties`).

Forecaster inputs additionally contain three HAR terms per industry (`log` of the mean squared daily
return over `features.har_windows` = 1, 5 and 22 days, floored at `forecaster.variance_floor`), standardised with fold-fixed pooled statistics.

Allocator input: 12 numbers per industry-week. Forecaster input: 15.

## 6. Models and benchmarks

**B0, 1/N.** Equal weight over the active industries, rebalanced weekly (drift is charged as turnover).
This is the null of H1.

**B1, market.** French market (`Mkt-RF + RF`) over the same holding windows, no costs.
Descriptive benchmark only. A 60/40 benchmark is not available for industries and appears only in the
ETF check.

**B2, static-optimal.** One logit per industry, `a = softmax(b)` over the active industries, `b = 0`
at initialisation, trained on the training weeks with the same loss, optimiser, `lr`, weight decay and
epochs as the allocator; the logits of inactive industries are set to minus infinity in the softmax and
receive no gradient. One fit per fold (deterministic from `b = 0`, no seeds). Descriptive benchmark.

**A1, pooled allocator (the frozen main allocator).** Score `s_{i,w} = g(x_{i,w})` where `g` is one MLP shared by all industries
(`network.hidden` 16-16, tanh, last layer initialised to zero), weights
`a_{i,w} = (1 - e) / N_w + e * softmax_i(s_{i,w})` over the active industries, `e = network.epsilon`
= 1. At initialisation every score is 0, so A1 equals B0 exactly (tested). The final allocator is the
mean of the weight matrices of seeds 0-4 (`training.ensemble_seeds`); the same five seeds are used for
every learning-curve size, and the "all" size of the learning curve IS the walk-forward fit.

**HAR (forecaster baseline).** Target `y = log RV`, with `RV = max(horizon / n_days * sum of squared daily returns of the
holding window, floor)` (`forecaster.variance_floor`; `horizon` = `forecaster.horizon_trading_days` = 5 is the normalisation target, the
holding window itself has `n_days` days); the same floored `RV` is used in the QLIKE. Steps: (1) pooled OLS of `y` on `[1, log RV_1d,
log RV_5d, log RV_22d]` over all training industry-weeks; (2) industry intercept = mean residual of that
industry when it has at least `forecaster.har_min_rows_intercept` rows, else 0 (pooled intercept);
(3) final residuals with the intercepts; (4) variance forecast
`h = max(exp(y_hat) * mean(exp(residual)), floor)` where the smearing mean is over all final training residuals.

**F1, HAR + network (the forecaster).** `h_net = h * exp(g(z))` with `g` the same kind of MLP on the 15 forecaster inputs,
last layer zero-initialised, so F1 equals HAR at initialisation (tested). Trained with the QLIKE loss
`mean(RV/h - log(RV/h) - 1)`. The ensemble averages `log h_net` over seeds 0-4.

**B3, EWMA.** `s2_d = decay * s2_{d-1} + (1 - decay) * r_d^2` with `forecaster.ewma_decay`, started with the
first squared return of the industry's valid history and used only after `panel.valid_lookback_days` days;
the weekly forecast is `5 * s2_{D_w}`. Descriptive benchmark for the forecaster.

Simulator (R6). Study 5 uses the original `aatc.portfolio.simulator.simulate`, rebound to 49 assets without changing
it, through `aatc.study2.accounting.engine(49, 1)` (the mechanism Study 2 used for other asset counts). Inactive
industries have weight exactly 0 and return 0 before the call. It is tested against the independent loop reference
`tests/reference/loop_simulator.py` with random weights and masks. Every Study 5 path, loss and evaluation uses it.

### 6.1 Family M variants

All variants share the data, features, zero-initialised last layer (so every score starts at 0 and the allocator at 1/N,
tested), optimiser, ensemble (seeds 0-4, mean of the weight matrices) and grid of A1. Differences only:

- **M1, turnover penalty.** Loss `-mean(r_net) + 0.5 * var(r_net) + gamma * mean(turnover)` with
  `gamma = family_m.turnover_penalty` = 0.0001 (Matthieu's pre-registered value), turnover = the weekly sum of absolute
  weight changes after drift, smoothed as `sqrt(d^2 + eps^2)` with `training.smooth_abs_eps` in training only. The
  real 5 bp cost stays in the net returns.
- **M2, negative-Sharpe loss.** Loss `-sqrt(52) * mean(x) / sqrt(var(x, ddof=1) + eps)` with `x = r_net - rf`,
  `eps = family_m.sharpe_epsilon` = 1e-12, `rf` the French `RF` compounded over the holding window.
- **M3, regime conditioning.** The three continuous macro inputs are replaced by four regime indicators (one-hot):
  `state = 2 * [dfy_lag > m_dfy] + [tms_lag > m_tms]`, where `m_dfy`, `m_tms` are the medians of the allowed training
  weeks (fold-fixed). Inputs: 7 + 2 + 4 = 13 (`dp` is dropped). Matthieu's regime *rule* used SPY states and was never built as a
  network, so no network definition exists; this is the closest pre-registered analogue using Goyal-Welch inputs.
- **M4, direct cross-sectional prediction.** Label `y_{i,w} = 1` if the holding return of industry `i` exceeds the
  median holding return of the active industries of week `w`. Model: logistic regression (one linear layer, weights and bias
  zero, so `p = 0.5`) on the 12 inputs of A1, binary cross-entropy. Weights `a_i = (1 + c * s_i) / sum_j (1 + c * s_j)` with
  `s_i = 2 p_i - 1` and `c = family_m.momentum_mapping_c` = 0.75 (Matthieu's mapping `1/3 + 0.25 s` expressed relative to 1/N).
  At `p = 0.5` the weights are 1/N. His MLP classifier failed its gate and is not repeated.
- **M5a, M5b, size and dropout.** Hidden widths `family_m.m5a_hidden` = [8, 8] and `family_m.m5b_hidden` = [32, 32],
  dropout `family_m.dropout` = 0.1 between hidden layers during training only (off in validation and test). Matthieu's pre-registered
  pair was "original" (12,771 parameters) against "smaller" (4,083, half the width); A1 sits in between.

Model selection for every variant uses the same criterion as A1: the mean validation value of the primary objective
(`-CEQ` of exact-cost net returns, section 7) over the tuning seeds, not the variant's own training loss.

## 7. Loss and training

Loss `-mean(r_net) + 0.5 * var(r_net, ddof=1)` over the training weeks (`loss.lambda`), no turnover
penalty. **Shrinkage (D-111, A1 only):** the training loss of A1 adds `rho * mean_t sum_i m_ti (a_ti - 1/N_t)^2` (`m` the active mask, `N_t` the number of
active industries); `rho` is chosen in the tuning from `training.rho_grid` (0 = no penalty) by the unpenalised validation loss and frozen in `training.tuned.A1.rho`. Family M,
B2, F1 and the synthetic controls use no penalty. Full-batch AdamW, gradient clip `training.grad_clip_norm`, float64, CPU, one thread per
worker, deterministic algorithms, seeds for Python, NumPy and torch. The learning rate, weight decay
and number of epochs are tuned once (section 8) and then frozen for every fold, size and seed.
The epoch cap is 800 (`training.epochs_grid`), and 1600 for the tasks in `training.extension_tasks` (section 8.1). **Early stopping** is applied in the tuning: along every trajectory the
validation loss is evaluated at the checkpoints, and the chosen number of epochs is the best checkpoint of the
selected (lr, weight decay) pair, so a configuration never trains beyond its best checkpoint. The walk-forward fits
train for exactly that frozen number of epochs and do not look at any later data (no early stopping on test or
pre-test folds). If the best checkpoint is the last checkpoint of its task, it is reported.
The secondary arm A1-S (section 2.2) uses the penalty with the fixed `rho = 0.01` and the fixed recipe `training.a1s`, not a tuned slot.
Weight decay applies to `g` only. Study 5 uses the same frozen recipe for every training-set size; it is
not re-tuned per size (limitation).

## 8. Splits, embargo and tuning

- **Embargo (buffered split of the course work).** For an evaluated block whose first decision is `D`,
  a training week is allowed only if its holding window ended before the trading day that lies
  `split.embargo_trading_days` (252, the longest feature window) before `D`. This drops about one year
  before each block so that no input window overlaps the training period. It is applied to tuning,
  the pre-test and every test fold.
- **Tuning (data up to 1989 only).** Inner training: first usable week to 1979. Validation: decisions of 1980-1989
  with the embargo, and **only weeks whose holding window settled by 1989-12-31** (a decision of late December 1989
  settles in January 1990 and is dropped, so no 1990 outcome can influence a checkpoint choice). The same exit
  cutoff applies to the pre-test evaluation (settled by 1999-12-31). Grid: `training.lr_grid` x `training.weight_decay_grid` (for A1 also x `training.rho_grid`, section 8.1), with checkpoints along each
  trajectory at `training.epochs_grid`, seeds `training.tuning_seeds`. Choice: smallest mean validation
  loss over seeds, separately for allocator and forecaster. Nothing else is searched. The result is
  written to `training.tuned` (Freeze B). Ties: section 2.1.
- **Pre-test (1990-1999), report only.** Ten annual refits with the frozen recipe, the same procedure as the
  test (expanding window, embargo, five seeds, all tasks including family M), evaluated on 1990-1999. It selects and
  tunes nothing and is not part of any test. It must run without data errors and without a hard stop (section 11).
- **Test (2000-2025).** 26 annual folds. Fold `Y` trains on all allowed weeks before the embargoed
  cut of year `Y` (expanding window) and is evaluated on the decisions of year `Y`. Hyperparameters are
  frozen. No test result is used for any choice (R3).

### 8.1 Epoch-boundary rule (D-109, amendment of Freeze A before Freeze B)

The first tuning (216 units, data up to 1989) selected the largest checkpoint, 800 epochs, for A1, M1, M2, M4 and M5b. The rule below
was fixed before any validation loss was inspected (D-109) and applied without discretion. Diagnosis (`scripts/study5_boundary_diagnosis.py`,
the selected `(lr, weight decay)` retrained with seeds 0-2, reproduced the stored tuning losses to 1e-9): `improvement` = mean over seeds of
(validation loss at 400 minus loss at 800), `SE` = standard deviation of that quantity over 5000 stationary-bootstrap draws of the 520
validation weeks (mean block 8, seed 12345). Rule: ratio < 1 is a plateau and 800 is frozen; ratio >= 1 adds one checkpoint, 1600 epochs,
for that task only (same grid, data <= 1989, seeds 0-2), after which the recipe is selected again; there is no further extension, and a
best checkpoint of 1600 is frozen as 1600 and documented as a known limitation.

| Task | Loss at 0 (1/N) | 200 | 400 | 800 | Improvement 400 to 800 | SE | Ratio | Verdict | L1 from 1/N at 400 / 800 |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| A1 | -0.156741 | -0.209704 | -0.223914 | -0.230240 | 0.006326 | 0.017478 | 0.36 | plateau, 800 | 1.779 / 1.842 |
| M1 | -0.156741 | -0.179791 | -0.185071 | -0.216953 | 0.031881 | 0.019119 | 1.67 | extend | 1.648 / 1.755 |
| M2 | -0.156741 | -0.184586 | -0.178362 | -0.199256 | 0.020894 | 0.020199 | 1.03 | extend | 1.558 / 1.757 |
| M4 | -0.156741 | -0.157484 | -0.157502 | -0.157502 | 2.4e-07 | 3.0e-07 | 0.79 | plateau, 800 | 0.030 / 0.030 |
| M5b | -0.156741 | -0.212599 | -0.204577 | -0.215625 | 0.011048 | 0.012150 | 0.91 | plateau, 800 | 1.921 / 1.931 |

Shrinkage (D-111). The same table shows near-concentrated portfolios, so A1 gets the penalty of section 7 with `rho` in `training.rho_grid` = {0, 0.001, 0.003, 0.01, 0.03, 0.1} (D-113: 0.1 to 10 times the break-even
`rho0` = 0.0118 measured on the training weeks, section 8.1) as one more tuning
dimension (`rho = 0` is the finished `tuning` run). The 135 units with `rho > 0` (5 x 9 grid pairs x 3 seeds, 800-epoch grid, no extension) belong to the run `tuning_ext`
beside the 54 extension units of M1 and M2 (189 units). Selection: smallest mean validation loss (without the penalty) over seeds; ties: fewer epochs, then smaller
`rho`, `lr`, weight decay. B2 uses the A1 slot's lr, weight decay and epochs without a penalty. The contrasts of family M against A1 now compare the variant with a
shrunken A1; the variants themselves have no penalty (replication of the course ideas as specified).

Consequences. `training.extension_tasks` is `[M1, M2]` and `training.epochs_extension` is 1600 (Freeze A amendment, `configs/study5.lock`
keeps the superseded hashes). The extra units form their own run, `tuning_ext` (M1 and M2, 9 grid pairs x 3 seeds, every trajectory trained
to 1600 epochs from scratch; its first five checkpoints must reproduce the stored `tuning` values to 1e-9, otherwise Freeze B refuses).
M1 and M2 are selected from the six checkpoints of `tuning_ext`; the other six tasks from `tuning`. Notes: A1, M1, M2 and M5b move
to a nearly concentrated portfolio (L1 distance from 1/N close to the maximum of about 1.96), M4 stays at 1/N (distance 0.03; the
rule gives a plateau because its improvement is below one SE, not because it is a good model); M2's validation loss is not monotone in
the epochs (400 is worse than 200), so its ratio of 1.03 is a marginal case that the rule decided literally; F1 (best checkpoint 50, the
lowest) is outside the rule.

## 9. Evaluation

### 9.1 Allocation (H1)
The weights of all folds are concatenated into one path and simulated once (T x 49 weights and returns,
zero weight and zero return for inactive industries), so the first week of a fold starts from the
drifted weights of the previous fold and any change of the active set is charged as turnover. The
pre-test and each learning-curve size also form one continuous path. Same procedure for
B0 and B2; B1 (the market) has no trading costs. All other paths are net of costs.

### 9.2 Forecasting (H2)
QLIKE per industry-week with the floored realised weekly RV as proxy; weekly loss = mean over active
industries. The Diebold-Mariano statistic is `t = mean(d) / SE` with `d_w = QLIKE_HAR - QLIKE_net` and a
Newey-West (Bartlett) standard error with lag `inference.dm_lag`, taken from `aatc.study2.forecast_evaluation.dm_test`
(`mean_loss_difference`, `HAC_SE`); its two-sided p is not used, the one-sided p is `Phi(-t)`; if the standard error is zero (identical forecasts) there is no
evidence and `p = 1`. F1 starts as HAR, so
the normal approximation for nested models can be conservative; this is stated, not corrected. Report mean QLIKE for HAR, F1, EWMA, the DM statistic and one-sided p, and the OOS
R-squared of log variance `1 - SSE(F1) / SSE(HAR)` with a bootstrap interval.

### 9.3 Learning curve (H3, human amendment A5)
For each test year `Y` and each size in {5, 10, 20, 40 years, all}, train the allocator (and,
for H4, the forecaster) with the same recipe on the last `s * 52` allowed training weeks before the
embargoed cut (`learning_curve.weeks_per_year`). "All" is
the actual number of years available in fold `Y` (about 72 in 2000 to about 97 in 2025, after the embargo). Per year `Y` and size `s`
compute `dL(Y, s) = L(A1_s, weeks of Y) - L(B0, weeks of Y)`. The year's slope is the OLS slope of
`dL(Y, .)` on `log2(years_s)`, using the true number of years for "all" (allowed training weeks / 52). The statistic is the mean of
the 26 yearly slopes. Bootstrap: within each test year `Y` draw stationary indices over that year's weeks only
(`stationary_indices` with the year's week count, seed `inference.bootstrap.seed + Y`); the same indices are used for
every size and for B0, so the pairing across sizes and the year's own training-history lengths are preserved. Recompute
all yearly slopes and their mean, 5,000 draws; H3 one-sided p = `(1 + #{slope* >= 0}) / (B + 1)` (section 9.6). The statistic is
negative when more data helps. **A positive slope is reported as a finding (possible non-stationarity or a fixed recipe that overfits larger
windows; the study does not diagnose which), not as a failure.** H4 uses the same slope statistic on
`dQ(Y, s) = QLIKE(F1_s) - QLIKE(HAR_s)` with the HAR of the same window.

### 9.4 Reporting
Full distributions per seed and per fold are saved. Never select a seed, fold, size or cost level
(R5). Tables: results by year, subperiod and size; active industries per year; turnover and costs.

### 9.5 ETF continuity check (secondary)
The test-year networks (trained on industries only) score SPY, IEF, GLD and SHY for `etf_check`
2013-2025 with the same close-to-close timing and the same features, with no training on ETFs.
Compared with 1/N over the four ETFs and 60/40 (SPY/IEF). This period was observed in Studies 1 and 2
and in the course work; it is labelled **continuity check, period previously observed**.

### 9.6 Bootstrap p-values
The bootstrap draws come from `aatc.evaluation.inference.stationary_indices` (mean block
`inference.bootstrap.mean_block`, `draws` B = 5,000, `seed`). The p-values of H1 and H3 are percentile-bootstrap
p-values with the plus-one correction, `p = (1 + count) / (B + 1)`, which cannot be zero. They equal the
level at which the one-sided bootstrap confidence interval first contains zero; they are not
recentred under a null. The smallest possible p is 1 / 5,001.

### 9.7 Family M
Each variant produces one continuous test path like A1. The six tests of section 2.1 use the bootstrap indices of
H1 (same seed), so the comparison with A1 is paired. Holm over six tests at 0.05 (`inference.holm_family_m`),
independently of the primary family.

## 10. Controls (pass/fail fixed; post-Freeze-B amendment D-118)

Synthetic controls run the real pipeline on synthetic daily panels after Freeze B and before any real-data
pre-test or test run. Each replicate `k = 0 .. controls.replicates - 1` uses the seed
`controls.seed_start + k` and has `controls.assets` industries. Its three datasets (`noise`,
`planted_alloc`, `planted_var`) share the same seed and the same shocks. Per dataset, the first
`controls.train_weeks` decision weeks train one fit using **each task's actual frozen Freeze B recipe**
(`training.tuned` for `A1`, `F1`, `M1`–`M5b`; `training.a1s` for `A1S`; five seeds `controls.seeds`
averaged as in the study, D-118) and the last `controls.test_weeks` decision weeks are evaluated,
without refits. All statistics are those of section 2 (CEQ for allocators, QLIKE with DM for the
forecaster). The controls are smaller than the real study (20 industries, 20 training years); that is a
limitation of their power, not a change of the pass rules. The generator and its effect sizes are fixed
in `controls.generator` and the equations below.

**Post-Freeze-B deviation disclosure (D-118, test and pre-test unopened):** the initial Freeze B
controls run used `controls.generator.planted_ic = 0.05` and a fixed 200-epoch proxy recipe (except
`A1S`); noise controls passed for all 9 tasks, while 7 of 8 allocators failed the positive control.
Synthetic-only oracle calibration (`scripts/study5_oracle_power.py`, `docs/study5/oracle-power-D118.json`)
showed that at `planted_ic = 0.05` the exact CEQ-simplex oracle itself passes only 56.0% of 100
replicates (60.0% on the 20 control seeds, `P(>=16/20) = 2.3%`), proving the control was under-powered
by design. D-118 raises `planted_ic` to `0.10` (where the oracle passes 99.0% / 100.0%, calibrated
strictly on the oracle, with every other control parameter unchanged) and switches controls uniformly
to each task's frozen Freeze B recipe. If a model fails the rerun because its frozen recipe overfits,
the exclusion stands; **no further changes to controls are permitted after this rerun.**

Calendar. Five days per week (`days_per_week`), no holidays. Week `w` has days `5w .. 5w+4`; the decision day is
`D_w = 5w+4`, the execution day `E_w = 5w+5`, the holding window the days `5w+6 .. 5w+10`, that is `(E_w, E_{w+1}]`.
`warmup_weeks + weeks + 2` weeks are generated (`5 * (warmup_weeks + weeks) + 11` days), so that the last decision has
its holding window.

Random draws (`rng = numpy.random.default_rng(controls.seed_start + k)`, C-order arrays, always drawn even if unused):
(1) `eps = rng.standard_normal((n_days, assets))`; (2) `eta = rng.standard_normal((n_weeks, assets))` and
`a0 = rng.standard_normal(assets)`; (3) `nu = rng.standard_normal(n_weeks)` and `u0 = rng.standard_normal()`.

Equations, for industry `i` and week `w`, with `phi = vol_persistence`, `s = vol_innovation_sd`, `rho = macro_driver_persistence`,
`share = planted_variance_share`:
- `a[0, i] = a0[i] * s / sqrt(1 - phi^2)`, `a[w, i] = phi * a[w-1, i] + s * eta[w, i]` (stationary latent log variance);
- `u[0] = u0`, `u[w] = rho * u[w-1] + sqrt(1 - rho^2) * nu[w]` (hidden series, common to all industries);
- `g = sqrt(share / (1 - share) * s^2 / (1 - phi^2))`;
- `noise` and `planted_alloc`: volatility is constant, `b = 0` (so the volatility carries no predictable variation and F1
  cannot legitimately beat HAR: an AR(1) volatility would not be a null, because F1 sees information that HAR does not);
  `planted_var`: `b[w, i] = a[w, i] + g * u[w]`;
- `sigma[w, i] = daily_vol * exp(b[w, i] / 2)` for the holding days of week `w`; the days before the first holding window use
  `sigma[0, i]`; `daily_vol > 0`, so no zero volatility occurs;
- drift `m[w, i]`: 0 for `noise` and `planted_var`; for `planted_alloc`
  `m[w, i] = planted_ic * daily_vol * sqrt(5) * z[w, i]`, where `z[w, i]` is the z-score (ddof 0, over the `assets` industries,
  and 0 where the feature is undefined) of the raw 21-day cumulative return of industry `i` at `D_w` (the quantity of section 5
  before ranking). The data are generated week by week, because `z` depends on returns already generated, including earlier drifts;
  `m` acts only on the holding days after `D_w`, so it uses no future data;
- daily return on a holding day `d` of week `w`: `r[d, i] = m[w, i] / 5 + sigma[w, i] * eps[d, i]`; before the first holding
  window `r[d, i] = sigma[0, i] * eps[d, i]`;
- inputs of the pipeline: the market is the cross-sectional mean of the daily returns, `RF = 0`; the macro `dfy` slot holds `u[w]`
  for `planted_var` (value at the decision close, weekly, bypassing the monthly publication lag) and 0 otherwise; `tms` and `dp` are
  0. A variable whose fold-fixed standard deviation is 0 is standardised to the value 0, and the M3 regime indicators of such a
  variable are 0.

Split and settlement. The first `warmup_weeks` weeks (260, which cover the 252-day lookback) are discarded. Of the next `weeks`
decision weeks the first `train_weeks` (1,040) form the training period and the last `test_weeks` (520) the test period. The
training rows exclude weeks whose holding window ends within `split.embargo_trading_days` of the first test decision (section 8),
that is about 52 weeks, so about 988 rows remain.

Criteria:

1. **Future poisoning (unit tests).** Replacing every value after a cutoff date by random numbers or NaN leaves
   all features, macro values, HAR inputs, active sets and training-row selection for decisions up to the
   cutoff bit-identical.
2. **Allocator, positive control** (`planted_alloc`). Pass: the allocator beats 1/N (paired bootstrap on CEQ, p < 0.05) in at
   least `controls.positive_min_pass_fraction` of the replicates.
3. **Allocator, noise control** (`noise`). No signal. Fail if the mean over replicates of `CEQ(allocator) - CEQ(1/N)` exceeds
   `controls.noise_allocator_max_mean_delta_ceq_se` standard errors (SE = sd / sqrt(replicates)) above zero.
4. **Forecaster, positive control** (`planted_var`). Pass: F1 beats HAR (DM one-sided p < 0.05) in at least the same fraction.
5. **Forecaster, noise control** (`noise`, constant volatility). Fail if F1 beats HAR (DM one-sided p < 0.05) in more than
   `controls.noise_forecaster_max_rejections` of the replicates (for 20 replicates and a 5% level,
   P(4 or more) = 0.016).
6. **Initialisation tests.** A1 equals B0 and F1 equals HAR at initialisation (to 1e-12).

Criteria 2, 3 and 6 are run for A1 and, with the same pass rules and the same synthetic data, for each family M
variant with its own training rule (`controls.variants`) and for the secondary arm A1-S with its fixed recipe (section 2.2, D-115; criterion 1 covers it through the shared feature code). A model that fails its positive or noise control is excluded and
reported as excluded, and the real data results for that model are not interpreted. A failing variant is excluded alone;
if both A1 and F1 are excluded, the study stops.

## 11. Hard stops of this study

S5-1 a control criterion of section 10 fails for both A1 and F1 (stop); for one model, one family M variant or the secondary arm A1-S
(exclude it; A1-S never counts toward the stop).
S5-2 a result is too good (checked for A1, A1-S and each family M variant on the Sharpe criterion, and for F1 on the R-squared
criterion): the annualised `Delta Sharpe` over B0 above `too_good.delta_sharpe_vs_equal_weight`, or
OOS R-squared above `too_good.r2_oos_log_variance_vs_har`. Stop and audit for look-ahead before any
reporting. S5-3 a data hash differs from its manifest. S5-4 the number of active industries in a test
week differs from 49, or an active industry has a missing holding-window return in a test week. S5-2 to S5-4 also apply to the pre-test folds (with their own weeks); a hard stop there blocks every test fold. S5-5 the same
acceptance check fails after three genuine fix attempts. Hard stop 6
of `AGENTS.md` (eight-hour runtime) is not changed by this protocol; the estimate is in section 12.

## 12. Runtime and launcher

Timing pilot (random tensors of the real shapes, float64, CPU, one thread): about 0.020 ms per training week and epoch
for a 49-industry network (10 years about 10 ms per epoch, 98 years about 100 ms). The estimate below uses the epoch cap
of 800 (an upper bound, because the tuned epochs are expected to be lower) and 400 for comparison; 5 seeds; family M
included (six variants, each tuned, controlled, and run in the pre-test and the test); pre-test with annual refits.
The basis for the eight-hour limit is wall time per run (human decision D-102).

| Run | Content | Serial CPU, cap 800 | Wall, 8 workers at 70% | Wall, 11 workers at 60% |
|---|---|---:|---:|---:|
| `tuning` | grid on data up to 1989, 8 tasks (A1, F1, M1-M5b) | 2.6 h | 0.5 h | 0.4 h |
| `controls` | synthetic, 8 tasks, 3 datasets | 0.8 h | 0.1 h | 0.1 h |
| `pretest` | pre-test folds 1990-1999 of all tasks (F1, A1, B2, M1-M5b) | 6.3 h | 1.1 h | 1.0 h |
| `forecaster` | F1, test folds 2000-2025, 5 seeds | 2.5 h | 0.5 h | 0.4 h |
| `walkforward` | A1, B2, M1-M5b, test folds 2000-2025 | 18.3 h | 3.3 h | 2.8 h |
| `learning_curve` | A1 and F1, sizes 5-40 years | 4.5 h | 0.8 h | 0.7 h |
| **All runs** | | **35.0 h** | **6.3 h** | **5.3 h** |

With the cap of 400 epochs the serial total is 19.2 h and the wall total 3.4 h (8 workers) or 2.9 h (11 workers); the longest
single run (`walkforward`) is then 9.1 h serial and 1.4-1.6 h wall. No run
exceeds eight hours of wall time, nor does the sum of all runs. Assumptions: cost linear in training weeks; the controls scale with 20/49 of the assets; tuning always runs the 800-epoch
trajectory (so the 400 row only reduces the other runs). The wall times follow the project's worker rule
(`aatc.execution.choose_workers`, RAM bound; the code passes bytes, the config states MiB). The actual epochs are known only after tuning, so the table is replaced
by a measurement (the dry run on the 1990 pre-test fold, which has about 14% less training data than 2000, extrapolated) before
the human handover (the exact start, stop, resume and status commands). If that measurement puts the wall time of any run above eight
hours, it is reported to the human before launch.

Calibration (D-110): the real `tuning` run took 2894 s wall with 9 workers, 3.2 times faster than the pilot's serial figure, not
the 5.6 to 6.6 times assumed in the wall columns above; those columns are superseded by `docs/study5/RUNTIME.md`, which is
refreshed with every measurement and is not part of the lock.

Runs, in order: `tuning`, `tuning_ext` (only for `training.extension_tasks`, section 8.1), `controls`, `pretest`, `forecaster`, `walkforward`, `learning_curve`. The launcher refuses to start any
run with test folds (2000 and later) unless `controls` and `pretest` have completed without error or hard stop. Launcher
(`scripts/run_study5.ps1`, `python -m aatc.study5 ...`): start, stop, resume and status like
`scripts/run_t10.ps1`; each unit is an atomic file (staging, fsync, `os.link`, never overwritten); a
finished unit is skipped on resume; Ctrl+C stops safely; workers are RAM-maximised; Windows sleep is
inhibited while it runs. The first pre-test fold (1990) is dry-run in a scratch directory against an independent
scratch run and compared byte for byte. GPU: not used; the pilot shows that CPU suffices.

## 13. Freeze procedure

1. Review: Claude reviewers (drafts 1, 4) and two Codex rounds (drafts 2 and 3, family M included), all findings applied.
2. **Freeze A**: `docs/study5/PROTOCOL.md` and `configs/study5.yaml` (with `tuned` empty) are hashed
   into `configs/study5.lock`. Tuning code and controls may then run, on data up to 1989 and on
   synthetic data only.
3. Tuning, then **Freeze B**: `training.tuned` is written and the lock is renewed with a decision
   entry. After Freeze B no tuned recipe changes; the sole post-Freeze-B amendment **D-118** (recorded
   while pre-test and test remain unopened) updates only the synthetic controls, schema alignment and
   audit fixes, keeping `training.tuned` and `training.a1s` byte-identical to Freeze B (`9b9db87`) and
   preserving the full amendment history in `configs/study5.lock`.
4. Order of runs: `tuning` and `tuning_ext` (data up to 1989), Freeze B, then `controls` (using each
   task's frozen Freeze B recipe, D-118), then `pretest` (the pre-test folds 1990-1999 of every task), and
   only then any evaluation of 2000 or later (`forecaster`, `walkforward`, `learning_curve`). The launcher refuses to start test
   folds if the controls did not pass, or if a pre-test fold ended with an error or a hard stop. The launcher dry run uses the first pre-test fold (1990) in a scratch directory and compares only bytes and
   runtime; it never touches a test fold, and fold 2000 is first computed in the real runs. Every run writes an immutable `manifest.json` (git SHA, dirty flag,
   protocol, config and lock hashes, data hashes, package versions, seeds, peak memory budget, workers), per-session `start.json`/`end.json` (wall time, RSS, workers), and `completion.json` (R8).
5. `docs/study5/RESULTS.md` separates "pre-registered" from "post-hoc" results.

## 14. Known limitations

- Value-weighted industry portfolios are not tradable assets; a 5 bp cost is optimistic for them.
- Macro data are revised values; the publication lag is an approximation.
- One recipe for all training sizes; sizes above 40 years are few; the "all" size differs by fold.
- The expanding window mixes regimes (1930s, 1970s, 2008); non-stationarity is possible (H3).
- The industry panel is a US equity universe; the ETF check is only a continuity check.
- Researcher knowledge of the general history of US equities and of the earlier ETF results.
- Before 1952 weeks can have six trading days (Saturday trading); short weeks (public holidays, closures) are
  kept and rescaled, not merged.
- The Diebold-Mariano test compares nested models and uses a normal approximation; macro data have no
  real-time vintages; the synthetic controls are smaller than the real panel.
- Study 1 comparability is lost by the timing deviation (section 4).
- Family M repeats Matthieu's ideas with the fixed A1 recipe and the grid of A1, not with his ETF settings (his
  classifier used learning rate 0.01, inside the grid, and weight decay 0.01, outside it); M3, M4's normalised mapping and
  M5 are adaptations, not his rule.
- Six family M tests share the data of A1; their p-values are Holm-adjusted among themselves only.

- Shrinkage (section 8.1, D-111): only A1 is shrunk; the controls and family M run without it, so a positive control may be less sensitive for a shrunken A1 and the
  family M contrasts mix the idea with the shrinkage. rho is selected on the same 1980-1989 validation weeks as everything else (three more grid dimensions for one task).
- Epoch boundary (section 8.1): A1, M4 and M5b are frozen at the 800 boundary because their 400-to-800 gain is below one bootstrap
  SE, and M1, M2 (if 1600 is again their best checkpoint) at 1600; they may be undertrained. F1's best checkpoint 50 is the lowest of the grid.

## 15. Human decisions (D-102)

O1 runtime basis is wall time, epoch cap 800 with early stopping (section 7), serial CPU time above eight hours is
accepted; O2 the static-optimal benchmark B2 and the ETF continuity check stay; O3 the test ends 2025-12-31; O4 the
1990-1999 pre-test uses annual refits like the test (report only). Family M (section 2.1) was added by the human.
