# Study 5 protocol: more data, a clearer target (DRAFT 1, not frozen)

Status: draft for review. Nothing in this study has been trained or evaluated. Parameters live in
`configs/study5.yaml` (key names are quoted as `section.key`). The decisions behind this design are
D-096, D-097 and D-101 in `docs/course/DECISIONS.md`. The old Study 5 (deep hedging of an option) is
archived in `docs/archive/study5-deep-hedging/` and is not part of this study.

## 1. Why this study

Study 1 asked whether a neural network can adjust three strategy sleeves weekly on four ETFs; Study 2
repeated the question with a larger design (A1a, K) and added a volatility forecaster. Neither beat the
simple baselines, with 722 test weeks and about 350 training weeks per fold. The course branch
(`docs/course/WHAT_MATTHIEU_DID.md`) tried smaller networks, regularisation, a turnover penalty, a
negative-Sharpe loss, regimes, risk targeting and direction prediction on the same four ETFs. No
candidate passed its confirmation gate. His own conclusion was that further progress needs genuinely new
data.

The course teaches that deep learning needs plentiful data and a decent signal-to-noise ratio. This
study changes exactly those two things and nothing else about the loss or the costs:

1. **More data.** 49 US industry portfolios, daily, 1926-2026, instead of 4 ETFs from 2006. One
   network is shared by all industries (it scores one industry at a time from that industry's own
   features), so each fit sees at least 49 x 3,700 asset-weeks instead of 350 weeks.
2. **A less noisy target.** Next-week return variance is far more predictable than the next-week
   return. A volatility forecaster that starts as the standard HAR model and learns only a correction
   is a fair test of whether a network can add anything beyond a strong baseline.

What is not repeated, because the course work already tried it on the four ETFs: network size and
dropout ablations, a turnover penalty, a negative-Sharpe loss, regime rules and direct direction
prediction (none passed confirmation). The course also tested a 10% volatility cap (nearly neutral for the
portfolio) and a ridge volatility forecast (lower forecast error, no portfolio effect). The question here
is whether the data change alone matters, and whether a network can improve a strong volatility baseline.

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
  `panel.min_active_assets` active industries is skipped (no training row, no evaluation week).
- Inactive industries enter the simulator with weight exactly 0 and return filled with 0, so entering
  and leaving positions are charged as turnover like any other trade.
- The protocol and `RESULTS.md` must list the number of active industries per year. Expected: 49 for
  every test week from 2000 (any other value is hard stop S5-4). The author has already seen the metadata that 49
  industries are active in every year from 2000, so this is a consistency check on the pipeline, not a
  new finding.

### 3.3 Macro availability and the test end (human amendment A2)

Macro value of variable `v` for a decision in calendar month `M` is the latest monthly observation of
month `M - k_v` or earlier (`macro.publication_lag_months`: `tms` 1, `dfy` 1, `dp` 4, the Study 4 lags).
The Goyal-Welch file ends in 2025-12, so lag-1 variables are available for decisions through 2026-01.

- **Pre-registered rule: the test ends at 2025-12-31** (`split.test.last_year`). No value is
  forward-filled or imputed beyond its lag. French data after 2025 are not used in the primary study.
- The FRED rebuild of `tms`/`dfy` was considered (the series are in the repository) and rejected for
  the primary study: it would splice two sources for at most one year. It is not run.
- The macro series are final revised values, not real-time vintages. The publication lag only
  approximates availability (limitation, section 14).

### 3.4 Data previously touched (excluded from any "untouched" claim)

| Data | Earlier use |
|---|---|
| 49 industries, daily, 1926-2026 | Study 2: format, unit and missing-code checks. Study 4 stage 1: counts, missing codes and a monthly-versus-compounded-daily comparison over the whole file. This session: valid counts per year and first valid dates. No means, Sharpe ratios or models. |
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
  product of daily returns in that window. The return of `(D_w, E_w]` belongs to the previous portfolio.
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

**M1, pooled allocator.** Score `s_{i,w} = g(x_{i,w})` where `g` is one MLP shared by all industries
(`network.hidden` 16-16, tanh, last layer initialised to zero), weights
`a_{i,w} = (1 - e) / N_w + e * softmax_i(s_{i,w})` over the active industries, `e = network.epsilon`
= 1. At initialisation every score is 0, so M1 equals B0 exactly (tested). The final allocator is the
mean of the weight matrices of seeds 0-4 (`training.ensemble_seeds`); the same five seeds are used for
every learning-curve size, and the "all" size of the learning curve IS the walk-forward fit.

**HAR (forecaster baseline).** Target `y = log RV`, with `RV = max(5 / n_days * sum of squared daily returns of the
holding window, floor)` (`forecaster.variance_floor`); the same floored `RV` is used in the QLIKE. Steps: (1) pooled OLS of `y` on `[1, log RV_1d,
log RV_5d, log RV_22d]` over all training industry-weeks; (2) industry intercept = mean residual of that
industry when it has at least `forecaster.har_min_rows_intercept` rows, else 0 (pooled intercept);
(3) final residuals with the intercepts; (4) variance forecast
`h = max(exp(y_hat) * mean(exp(residual)), floor)` where the smearing mean is over all final training residuals.

**M2, HAR + network.** `h_net = h * exp(g(z))` with `g` the same kind of MLP on the 15 forecaster inputs,
last layer zero-initialised, so M2 equals HAR at initialisation (tested). Trained with the QLIKE loss
`mean(RV/h - log(RV/h) - 1)`. The ensemble averages `log h_net` over seeds 0-4.

**B3, EWMA.** `s2_d = decay * s2_{d-1} + (1 - decay) * r_d^2` with `forecaster.ewma_decay`, started with the
first squared return of the industry's valid history and used only after `panel.valid_lookback_days` days;
the weekly forecast is `5 * s2_{D_w}`. Descriptive benchmark for the forecaster.

Simulator. `src/aatc/portfolio/simulator.py` is frozen and fixed to four assets, so Study 5 has its own
`aatc.study5.simulator` with the same formulas for any number of assets and a zero-weight mask. It is
tested against the independent loop reference `tests/reference/loop_simulator.py` and a masked
reference (R6 is kept: every Study 5 path, loss and evaluation uses this one simulator).

## 7. Loss and training

Loss `-mean(r_net) + 0.5 * var(r_net, ddof=1)` over the training weeks (`loss.lambda`), no turnover
penalty. Full-batch AdamW, gradient clip `training.grad_clip_norm`, float64, CPU, one thread per
worker, deterministic algorithms, seeds for Python, NumPy and torch. The learning rate, weight decay
and number of epochs are tuned once (section 8) and then frozen for every fold, size and seed.
Weight decay applies to `g` only. Study 5 uses the same frozen recipe for every training-set size; it is
not re-tuned per size (limitation).

## 8. Splits, embargo and tuning

- **Embargo (buffered split of the course work).** For an evaluated block whose first decision is `D`,
  a training week is allowed only if its holding window ended before the trading day that lies
  `split.embargo_trading_days` (252, the longest feature window) before `D`. This drops about one year
  before each block so that no input window overlaps the training period. It is applied to tuning,
  the pre-test and every test fold.
- **Tuning (data up to 1989 only).** Inner training: first usable week to 1979. Validation: 1980-1989
  with the embargo. Grid: `training.lr_grid` x `training.weight_decay_grid`, with checkpoints along each
  trajectory at `training.epochs_grid`, seeds `training.tuning_seeds`. Choice: smallest mean validation
  loss over seeds, separately for allocator and forecaster. Nothing else is searched. The result is
  written to `training.tuned` (Freeze B).
- **Pre-test gate (1990-1999).** One fit on the data before the embargoed 1990 cut with the frozen
  recipe, evaluated on 1990-1999 without refits. Reported only; it selects and tunes nothing. It must
  run without data errors and without a hard stop (section 11).
- **Test (2000-2025).** 26 annual folds. Fold `Y` trains on all allowed weeks before the embargoed
  cut of year `Y` (expanding window) and is evaluated on the decisions of year `Y`. Hyperparameters are
  frozen. No test result is used for any choice (R3).

## 9. Evaluation

### 9.1 Allocation (H1)
The weights of all folds are concatenated into one path and simulated once (T x 49 weights and returns,
zero weight and zero return for inactive industries), so the first week of a fold starts from the
drifted weights of the previous fold and any change of the active set is charged as turnover. The
pre-test and each learning-curve size also form one continuous path. Same procedure for
B0, B1, B2. All paths net of costs.

### 9.2 Forecasting (H2)
QLIKE per industry-week with the floored realised weekly RV as proxy; weekly loss = mean over active
industries. The Diebold-Mariano statistic is `t = mean(d) / SE` with `d_w = QLIKE_HAR - QLIKE_net` and a
Newey-West (Bartlett) standard error with lag `inference.dm_lag`, taken from `aatc.study2.forecast_evaluation.dm_test`
(`mean_loss_difference`, `HAC_SE`); its two-sided p is not used, the one-sided p is `Phi(-t)`. M2 starts as HAR, so
the normal approximation for nested models can be conservative; this is stated, not corrected. Report mean QLIKE for HAR, M2, EWMA, the DM statistic and one-sided p, and the OOS
R-squared of log variance `1 - SSE(M2) / SSE(HAR)` with a bootstrap interval.

### 9.3 Learning curve (H3, human amendment A5)
For each test year `Y` and each size in {5, 10, 20, 40 years, all}, train the allocator (and,
for H4, the forecaster) with the same recipe on the last `s * 52` allowed training weeks before the
embargoed cut (`learning_curve.weeks_per_year`). "All" is
the actual number of years available in fold `Y` (about 72 in 2000 to about 97 in 2025, after the embargo). Per year `Y` and size `s`
compute `dL(Y, s) = L(M1_s, weeks of Y) - L(B0, weeks of Y)`. The year's slope is the OLS slope of
`dL(Y, .)` on `log2(years_s)`, using the true number of years for "all" (allowed training weeks / 52). The statistic is the mean of
the 26 yearly slopes. Bootstrap: draw the stationary indices of H1 (same seed), assign the resampled
weeks to the original week positions (so each year keeps its week count), recompute all yearly slopes
and their mean, 5,000 draws; H3 one-sided p = `(1 + #{slope* >= 0}) / (B + 1)` (section 9.6). The statistic is
negative when more data helps. **A positive slope is reported as non-stationarity, not as a failure.**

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

## 10. Controls (pass/fail fixed now)

Synthetic controls run the real pipeline on synthetic daily panels before any real-data test run.
Each replicate (`controls.replicates` = 20, seeds from `controls.seed_start`) has `controls.assets` industries
and `controls.weeks` weeks: the first `controls.train_weeks` weeks train one fit with the fixed recipe
`controls.recipe` (not tuned, 5 seeds averaged as in the study), the last `controls.test_weeks` weeks are
evaluated, without refits. All statistics are those of section 2 (CEQ for the allocator, QLIKE with DM for the
forecaster). The controls are smaller than the real study (20 industries, 20 training years); that is a
limitation of their power, not a change of the pass rules. The generator and its effect sizes are fixed in
`controls.generator`:

- daily returns have constant volatility `daily_vol`, independent across days and industries (noise
  allocator control);
- planted allocator signal: the weekly holding return is `sqrt(1 - ic^2) * noise + ic * z * weekly_sd`,
  with `ic = planted_ic` and `z` the standardised cross-sectional rank of the 21-day return feature at the
  decision close, so the signal is learnable from the real feature set and uses no future data;
- volatility: a persistent latent log variance (`vol_persistence`, `vol_innovation_sd`) that HAR describes
  (noise forecaster control: the data are exactly HAR-like); the planted forecaster signal adds a hidden driver,
  an AR(1) series supplied through the macro input slots, explaining `planted_variance_share` of the variance
  of log variance.

Criteria:

1. **Future poisoning (unit tests).** Replacing every value after a cutoff date by random numbers or NaN leaves
   all features, macro values, HAR inputs, active sets and training-row selection for decisions up to the
   cutoff bit-identical.
2. **Allocator, positive control.** Pass: the allocator beats 1/N (paired bootstrap on CEQ, p < 0.05) in at
   least `controls.positive_min_pass_fraction` of the replicates.
3. **Allocator, noise control.** No signal. Fail if the mean over replicates of `CEQ(allocator) - CEQ(1/N)` exceeds
   `controls.noise_allocator_max_mean_delta_ceq_se` standard errors (SE = sd / sqrt(replicates)) above zero.
4. **Forecaster, positive control.** Pass: M2 beats HAR (DM one-sided p < 0.05) in at least the same fraction.
5. **Forecaster, noise control.** Fail if M2 beats HAR (DM one-sided p < 0.05) in more than
   `controls.noise_forecaster_max_rejections` of the replicates (for 20 replicates and a 5% level,
   P(4 or more) = 0.016).
6. **Initialisation tests.** M1 equals B0 and M2 equals HAR at initialisation (to 1e-12).

A model that fails its positive or noise control is excluded and reported as excluded, and the real data
results for that model are not interpreted. If both M1 and M2 are excluded, the study stops.

## 11. Hard stops of this study

S5-1 a control criterion of section 10 fails for both models (stop); for one model (exclude it).
S5-2 a result is too good: the annualised `Delta Sharpe` over B0 above `too_good.delta_sharpe_vs_equal_weight`, or
OOS R-squared above `too_good.r2_oos_log_variance_vs_har`. Stop and audit for look-ahead before any
reporting. S5-3 a data hash differs from its manifest. S5-4 the number of active industries in a test
week differs from 49. S5-5 the same acceptance check fails after three genuine fix attempts. Hard stop 6
of `AGENTS.md` (eight-hour runtime) is not changed by this protocol; the estimate is in section 12.

## 12. Runtime and launcher

Timing pilot (random tensors of the real shapes, float64, CPU, one thread): about 0.020 ms per
training week and epoch for a 49-industry network (10 years about 10 ms per epoch, 98 years about
100 ms). Units are one fold x one size x one seed x one task. With 26 folds (a 3.7% reduction against
the 27 used for the table below, which is kept as the upper bound):

| Maximum epochs | Serial CPU time, everything | Wall time, 8 workers at 70% | Wall time, 11 workers at 60% |
|---|---:|---:|---:|
| 400 | 5.7 h | 1.0 h | 0.9 h |
| 800 | 11.4 h | 2.0 h | 1.7 h |

"Everything" is tuning, controls (about 0.2 h serial: 20 replicates x 4 controls x 5 seeds x 200 epochs on
20-industry panels), walk-forward and learning curve for allocator and forecaster, plus B2. The wall times follow the project's worker rule (`aatc.execution.choose_workers`, RAM bound). The
actual epochs are known only after tuning, so the estimate is replaced by a measurement before STOP 3.

Runs, in order: `controls`, `forecaster`, `walkforward`, `learning_curve`. Launcher
(`scripts/run_study5.ps1`, `python -m aatc.study5 ...`): start, stop, resume and status like
`scripts/run_t10.ps1`; each unit is an atomic file (staging, fsync, `os.link`, never overwritten); a
finished unit is skipped on resume; Ctrl+C stops safely; workers are RAM-maximised; Windows sleep is
inhibited while it runs. The first fold is dry-run against an independent scratch run and compared
byte for byte. GPU: not used; the pilot shows that CPU suffices.

## 13. Freeze procedure

1. Review: Claude reviewer (this draft) and Codex (required before Freeze A; open item in
   `HANDOVER.md`, together with the review of D-098 and D-100).
2. **Freeze A**: `docs/study5/PROTOCOL.md` and `configs/study5.yaml` (with `tuned` empty) are hashed
   into `configs/study5.lock`. Tuning code and controls may then run, on data up to 1989 and on
   synthetic data only.
3. Tuning, then **Freeze B**: `training.tuned` is written and the lock is renewed with a decision
   entry. After Freeze B no parameter, protocol sentence or threshold changes.
4. Pre-test gate, controls, then the test runs. Every run writes `manifest.json` (git SHA, dirty flag,
   protocol and config hashes, data hashes, package versions, seeds, workers, wall time) and is never
   modified afterwards (R8).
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

## 15. Open questions for the human

O1 Epoch budget and hard stop 6: wall time stays below eight hours in both rows of section 12, but
serial CPU time at 800 epochs is about 11.4 hours. Which basis applies, and shall the epoch grid stop at 400?
O2 Keep B2 (static-optimal) and the ETF continuity check, or drop them to shorten the study?
O3 Test end 2025-12-31 (this draft) or end 2026-01 (the last month the lagged macro data allow)?
O4 Pre-test gate as one fit (this draft) or annual refits like the test?
