# A1 / Study 2 — draft protocol

**DRAFT, NOT FROZEN; stage 1 only, human review required.** No calibration, research training,
walk-forward evaluation or sealed-data unsealing is authorized in this stage. Machine-readable
draft: `configs/study2/protocol.yaml`; decision authority: D-051 [human]. Study 1 v1.1 and its
protocol/configuration, results, frozen tests and tags are immutable. All Study 2 outputs use a
separate namespace. The inherited design is Study 1 `docs/PROTOCOL.md`, frozen v1.0, as preserved
at v1.1; changes are enumerated below, and no unlisted research change is permitted.

## 1. Motivation, question and evidence hierarchy

Study 1 (A) found no detectable incremental value from learned return timing around a fitted
static sleeve mix. Its optimized static mix trailed equal sleeves by about 0.19 Sharpe and moved
between near-corner allocations. Individual Transformer seeds had exact vertices in about
57–70% of OOS weeks; its post-hoc timing component was about -0.02 Sharpe. These human-supplied
Study 1 findings motivate hypotheses about estimation error, saturation and weak return signals;
they do not establish those mechanisms causally. The estimation-error interpretation is consistent
with DeMiguel, Garlappi and Uppal (2009), not a new test of that paper.

**A1 was designed after seeing Study 1's 2013–2026 test results. Its evidence on that same period
is weaker, even with a new freeze and honest per-fold fitting. The sealed E1/E2 confirmation is
the decisive test of transfer.** EFA/EEM share historical global regimes with SPY, so this is
cross-market confirmation, not independent future-time evidence. No claim that the original
2013–2026 history became a pristine holdout again is permitted.

Question: does a controller around an equal-weight sleeve anchor add net utility when given
causal risk information and a direct defensive action? There are exactly three changes:

1. Replace the fitted static controller anchor with equal sleeve weights.
2. Use that interior anchor, retaining the residual map and reporting saturation again.
3. Add three HAR risk forecasts and decision-known VIX, plus sleeve D = SHY.

## 2. Ablations and fixed dimensions

| Variant | Anchor | Daily features | Sleeves | Execution |
|---|---|---:|---|---|
| A | Study 1 fitted static | 35 | A/B/C | Reuse committed Study 1 final tables; no rerun |
| A1a | (1/3, 1/3, 1/3) | Same 35 | Same A/B/C | One full fresh walk-forward |
| A1b (primary) | (1/4, 1/4, 1/4, 1/4) | Same 35 + 3 HAR + VIX = 39 | A/B/C/D | One full fresh walk-forward |

A1a is the anchor-only ablation; A1b bundles risk inputs and cash as the human requested. There
is no additional feature-only/cash-only search. The design cannot separately identify those two
parts of the bundle. Run A1a then A1b; do not inspect their performance to alter any later setting.

Base assets remain SPY, IEF, GLD, SHY. Existing A/B/C formulas, windows, caps, water-filling and
information timing are unchanged. D has constant target (0,0,0,1), incurs costs through the same
simulator and earns SHY total returns; it is not assumed riskless or identical to IRX. The asset
dimension stays four; only the sleeve dimension expands. Legacy sleeve shadow features remain
the same six A/B/C features; do not add D shadows or any other unlisted feature.

Controller: `a = project_simplex(u_K + 1.0 * (softmax(g(x)) - u_K))`, where `u_K=1/K`.
Zero output heads reproduce the anchor exactly. In exact arithmetic this simplifies to softmax
when epsilon is one; there is no projection-boundary kink for finite interior softmax outputs.
Large logits can still saturate and floating-point underflow can still produce exact vertices.
Keep the registered projection call and report exact vertices without a tuned tolerance.

Linear, MLP and Transformer remain candidates; Linear-flat is secondary. Do not reinstate
Study 1's excluded MLP-flat/LSTM. Keep hidden widths, Transformer heads/layer/feed-forward size,
dropout, positional initialization and sequence length from the inherited design. Only input and
output layers change dimensions. Use fresh seeds 0–9 for every model/fold/variant; ensemble mean
sleeve targets before continuous simulation. No warm starts between folds, variants or universes.

## 3. Data and execution

Keep Study 1's 2005-01-01 to 2026-11-13 acquisition range, committed snapshot, Friday schedule,
next-trading-open execution, open-to-open dividend convention, purged training exits, annual
execution-year folds 2013–2026, exact continuous stitching and 5 bp proportional costs. Reuse
the shared simulator by import; do not implement another return/cost engine. Annualization 52,
sample variance/std, IRX at the decision and actual-day compounding remain unchanged.

Download ^VIX Close to `data/study2/risk/`, never into Study 1's snapshot. Record retrieval UTC,
vendor version, hashes, row counts and date bounds. Align backward/as-of only to the common ETF
calendar; no backfill/interpolation or future quote. A missing initial quote or quote older than
five common trading sessions fails input validation; do not silently choose a different sample.
VIX is a US risk-context feature, retained unchanged for EFA/EEM; it is not a forecast of their
own implied volatility. All 2013 onward values are excluded from feasibility/setting decisions.

Download EFA/EEM separately to `data/study2/sealed/` as one acquisition-only operation. The vendor
process necessarily handles its returned frames once to serialize them. Only hashes, row counts
and first/last dates may be recorded or viewed. No return, price summary, plot, calendar-selection
rule, split count or other value inspection is allowed before unseal. After publication, do not
load these files, including for quality checks or test fixtures. Hash raw bytes only. Corporate
action and exact calendar validation remain pending until unseal; any inherited validation failure
then triggers the hard-stop process, not a silent exception or universe-specific repair.

## 4. HAR risk feature definition (draft assumption requiring review)

The available snapshot is daily OHLC/dividends, not intraday realized variance. Therefore define
a **HAR-style daily-return variance proxy**, not a high-frequency HAR-RV measurement:

- For equity, IEF and GLD, `v[t] = log(1 + close_to_close_total_return[t])**2`.
- Predictors at daily close t: intercept, v[t], mean(v[t-4:t]), mean(v[t-21:t]). Endpoints inclusive.
- Target: `sum(v[t+1:t+5])`, next five common trading sessions. It is unavailable until the fifth
  future close. This fixed horizon is a volatility input, not an assertion that holiday holdings
  always span five sessions or that close-to-close variance equals open-to-open variance.
- Fit unregularized float64 OLS with intercept, minimum four complete rows, deterministic
  least-squares pseudoinverse for rank deficiency. No lag/horizon/regularization/transform search.
- Feature = `sqrt(max(predicted_next_five_variance, 0))`, in weekly volatility units, no annualization.
- Train targets must be fully settled by the permitted fitting date. For historical training
  feature rows, use expanding-prefix HAR estimates with labels settled by that row's close.
  This conservative restriction prevents feeding a training decision its own future variance
  through an in-sample fitted forecast. Full-fold coefficients use only targets settled by
  training end and remain frozen throughout the subsequent test year; no test-year HAR refit.
- The three HAR features plus raw VIX Close enter the inherited fold z-score/sample-std/clip-at-five
  normalizer with the original 35 columns, producing 39 daily features and length-60 sequences.
  Fit that normalizer on training rows only; use the same feature order in all models/universes.

For E1/E2, replace the equity role everywhere, including base features, sleeves A/B/C and HAR,
with EFA/EEM's own causal observations. IEF/GLD/SHY and VIX are unchanged. Code uses a ticker-role
adapter; no SPY values may remain in the substituted equity feature or sleeve C.

## 5. Calibration, loss and fresh objects

The loss remains `-mean(net_r) + lambda*sample_var(net_r) + 0*mean(turnover)`, exact costs in net
returns and inherited training-only turnover smoothing. CPU float64, deterministic algorithms,
AdamW, gradient clipping and one torch thread per worker remain unchanged.

Calibrate A1a and A1b separately, dev data only through 2012-12-31. Keep T07's grid and selection:
dev-train exits <= 2010-12-31, dev-validation decisions in 2011–2012 with exits <= 2012-12-31;
learning rates {0.01,0.001,0.0001}, decay {0.0001,0.01}, epochs {100,300,1000}, seeds 0–2;
checkpoints of one 1000-epoch trajectory per optimizer/seed. Select mean validation loss, never
Sharpe; exact ties prefer fewer epochs, larger decay, then smaller learning rate. Log every point.
HAR, normalization and all fitted preprocessing in calibration obey the dev-train boundary.

**Preserve the lambda selection rule, not the old fitted lambda object.** A fixed equal anchor's
returns do not depend on lambda, so applying the volatility grid to that anchor would make the
selection meaningless. Fit a fresh diagnostic static-optimal reference on each variant's own dev
sleeves, at the inherited grid {0.5,1,2,4,8,16,32,64}; select annualized net volatility nearest 10%,
ties toward larger lambda. This static reference is only for lambda calibration and reporting;
it never becomes the controller anchor. Likewise fit a fresh train-only diagnostic static baseline
per real fold for the full ladder and inherited suspicious-result guard. Reuse no Study 1 object.
All models within each variant use that variant's selected lambda. Freeze both selections.

For cross-variant CEQ differences use **A1b's frozen lambda for both paths**, including reused A
returns. Label this a common-utility secondary comparison; do not subtract CEQs using different
lambdas or modify Study 1's published CEQ. E1/E2 use exactly A1b's frozen lambda and model settings;
no universe-specific calibration, hyperparameter selection or exclusions are allowed.

## 6. Estimands, secondary family and multiplicity

Primary: A1b Transformer seed ensemble minus A1b's equal-weight A/B/C/D anchor, annualized net
delta Sharpe and delta CEQ. Keep Study 1's paired stationary bootstrap: 5,000 draws, mean block 8,
sensitivities 4/13, seed 12345, paired risk-free observations, percentile 95% intervals. Report
both endpoints neutrally; no primary replacement if Transformer fails controls.

The following **eleven** contrasts each have Sharpe and CEQ endpoints, for **one Holm family of
22 secondary tests** at familywise alpha .05:

1. A1b Transformer minus A Transformer.
2. A1a Transformer minus A Transformer.
3. A1b Transformer minus A1a Transformer.
4–7. Within A1b, adjacent ladder pairs equal sleeves -> freshly fitted diagnostic static -> Linear
-> MLP -> Transformer.
8. A1b Linear-flat minus A1b Linear.
9–11. A1b Transformer minus respectively SPY, 60/40 SPY/IEF, and equal weight over four assets.

SPY means the equity role in confirmation (EFA/EEM); balanced equity/IEF substitutes identically.
Equal assets is distinct from equal sleeves. Retain all full tables, not just this family.
Pair comparisons on the exact common registered calendar; mismatched coverage is a validation
failure, not permission to select a favorable intersection. The final A comparisons alone may
read Study 1 committed weekly tables for pairing, with original hashes verified.

For each secondary endpoint, derive a two-sided centered bootstrap p-value from the block-eight
paired draws: `(1 + count(abs(delta_boot-delta_hat) >= abs(delta_hat)))/(5000+1)`.
Sort all 22 p-values; adjusted p at rank i is the capped cumulative maximum of
`(22-i+1)*p_sorted[i]`. Also retain unadjusted CIs; they are not simultaneous Holm intervals.
Missing/excluded endpoints remain listed and assigned p=1 for the fixed family; do not shrink it.
Block-four/thirteen sensitivity intervals are descriptive, not extra selected tests.

Registered placebo: same AR(1), stationary initialization per fold, phi .9, sd .5, 1,000 draws,
seed 2026, continuous portfolio drift and shared allocation map. Replace anchor with 1/K and
innovation dimension with K (three or four), epsilon one. Never match its intensity after seeing
the learned path. Report performance percentiles and allocation L1 intensity for transparency.

## 7. Controls before freeze (not executed in stage 1)

Rerun the inherited synthetic overfit, last-day positive, sequence-positive and applicable noise
controls for each variant, including one complete selected-settings pass after calibration. Keep
their seeds, periods, splits and thresholds. Adapt only feature/output dimensions and the equal
anchor. Preserve the original base generator streams; draw added input columns from an independent
predeclared RNG stream. For legacy return controls, append the fourth identity sleeve using the
generator's existing fourth asset return; do not select a new favorable generator. All inherited
loss improvement/last-day/sequence thresholds and one-sided noise rule remain. Required Linear/MLP
failure or absence of a surviving Transformer triggers hard stop; no runner-up, retry or repair
for admission. Linear-flat failure is exclusion, not promotion of a different model.

Additionally fix a **risk control** before any run: twenty synthetic datasets, seeds 1000–1019,
256 weekly observations, train 160/test 96, independent 60x35 old-feature noise. Persistent common
volatility state has transition probability .9 of remaining unchanged; low/high weekly risky
log-volatility parameters .004/.08; three conditionally independent risky innovations with constant
conditional
mean .001; synthetic cash return .0001. The next innovation is independent of information at the
decision: there is predictable variance, not predictable conditional mean. New inputs expose a
causal training-only HAR forecast and a synthetic decision-known volatility quote; never realized
future variance. Initialize the common two-state chain uniformly; add twenty warmup weeks before
the 256 scored weeks. State for week w is revealed at its decision close, before any week-w
return innovation. For risky asset i and each of its five synthetic sessions j, generate
`l[i,w,j] = log(1+.001)/5 - sigma[w]**2/10 + sigma[w]/sqrt(5)*z[i,w,j]`, with independent standard
normal z. The weekly simple asset return is `exp(sum_j l)-1`; its conditional mean is exactly
.001 in either state. The volatility settings are log-volatility parameters, not exact simple-return
standard deviations. Synthetic SHY logs are `log(1+.0001)/5` each session. Daily-close squared logs
supply HAR inputs/settled targets; weekly asset returns feed the shared simulator. Previous-week
logs are known at the next decision; the new week's logs are not. Synthetic VIX at the decision
is `100*sqrt(52)*sigma[w]`; hold the quote constant in its following five-session week, never
retroactively filling it into earlier dates. Sequences contain only quotes/returns revealed by
their decision. Old 35-column features are independent Gaussian noise with sd .1; conditional
symmetry makes A1a's equal-risky anchor the population variance minimum within its sleeves.
Q is the first three identity asset rows for A1a and all four for A1b. RNGs use
`SeedSequence([dataset_seed, stream_id])` with identifiers 0 for states, 1 for risky innovations,
2 for independent legacy noise. S04 hand-tests this exact daily/weekly/reveal construction before
training; no generator trials are chosen by outcomes.

At the inherited synthetic-control lambda .5 and registered costs, compare net OOS CEQ versus each
variant's own equal anchor. A1b must have mean delta CEQ > +2 SE; A1a must have mean delta CEQ <=
+2 SE (the no-detectable-gain criterion, not a claim its population effect is exactly zero).
Apply to required Linear/MLP/Transformer; optional Linear-flat follows the exclusion rule.
Run the noise control separately, on seeds 0–19 and independent features/returns, retaining the
one-sided mean delta Sharpe <= +2 SE criterion. No repeat to reinstate a model.

The risk control tests the combined risk-feature/cash capability, not feature attribution alone.
A cash tilt can help even without learning risk timing. Report an analytic risk oracle and a
train-only constant-cash-mix diagnostic so that limitation stays visible; do not tune the control
or add a post-outcome admission threshold. This draft generator and interpretation need human
review; neither synthetic performance nor real training is calculated in stage 1.

## 8. Dedicated leakage guards and test obligations

**No fitted Study 1 reuse.** Every variant/fold/universe starts fresh: HAR, normalizer, parameters,
optimizer and diagnostic static reference. Study 2 production source may import reviewed pure
Study 1 simulator, returns, schedule, sleeves/features, simplex and normalizer definitions, not
saved objects. It must not read or alias `results/runs/` or `results/final/`, model checkpoints,
Study 1 allocations, fitted anchors, normalizers or selected calibration outputs. An AST/source
scanner enforces a reviewed import allowlist, rejects these paths and deserialization shortcuts,
and disallows training-source imports of the later comparison reader. Only that final comparison
entry point may read hash-verified committed final tables. Runtime feasibility is separate and
uses only the expressly authorized timing/resource metadata, never outcomes or fitted state.

**Per-fold causality.** Bound source data to the fitting end before estimating anything. All HAR
labels settle by their fitting end; training HAR forecasts use settled prefixes; normalizers fit
only training. VIX is backward aligned. Poison every observation after training end and assert
bit-identical HAR coefficients, normalizer means/std, training arrays and model state dicts.
Stage 1 verifies synthetic preprocessing/initialization and includes a slow tiny-model trained-state
regression for S04; it does not execute any new model training. Full actual Study 2 trainer/each
architecture poisoning and worker-count equivalence are mandatory acceptance checks before freeze.

**Dev-only calibration.** Truncate to 2012 before input construction, then enforce the earlier
dev-training boundary for each fit. Poison everything after dev end and require exact calibration
input/selection invariance. Settings/features/thresholds/order come from this draft or written
dev-only rules, never 2013 onward statistics. Record any ambiguity in this separate decision log.

**Design leakage disclosure.** Put the section-one disclosure in every Study 2 results summary,
report and presentation; no retrospective preregistration claim.

**Sealing.** Normal data APIs reject E1/E2 before a verified Study 2 freeze commit and explicit
unseal command. Hashing opaque bytes and metadata-only acquisition are the sole pre-unseal
exceptions. Test with a reader spy that no parquet decoder is called on a denied request; repeat
for absent/forged receipt, invalid or unrelated freeze, changed protocol/config, premature receipt,
and incomplete primary analysis. Validate the freeze commit and current protocol/config hashes
against Git. Unseal both E1/E2 together, only after primary completion, with an exclusive UTC
receipt strictly later than freeze commit time. Record the sealed-file hashes and completion
receipt identity; reject changes on every subsequent load. The unseal command is not authorized
now and cannot succeed with this draft. This is an auditable software guard, not filesystem
encryption; raw access deliberately bypassing the guard is a protocol violation.

## 9. Sealed confirmation

After freeze, primary analysis completion and explicit human unseal, execute the identical A1b
code path separately for E1=(EFA,IEF,GLD,SHY) and E2=(EEM,IEF,GLD,SHY). Only equity ticker changes;
each fold fits fresh HAR/normalizer/controller/diagnostic-static objects from its own training
data. Use the same frozen hyperparameters, lambda, seeds, sample/timing rules and reporting code.
No universe-specific choices, calibration, eligibility repair or replacement universe.

Evaluate each once, save both outcomes even if unfavorable, and report their two primary endpoints
with the inherited paired CIs/placebo ranks. Also report a separate Holm family of four
confirmation p-values (two universes x two endpoints, the same centered bootstrap rule). Do not
pool universes, select the stronger one or combine them with development of the design.
Human review before freeze must approve the meaning of “decisive”: proposed conservative support
requires positive increments and Holm-adjusted p<=.05 for both endpoints in both universes, plus
all hard-stop gates passing. Otherwise report confirmation as not established, without tuning.

## 10. Reporting, resources and hard stops

Report full model/seed/fold distributions, exact vertices, targets/asset exposures, turnover/costs,
L1 placebo intensity, cash-sleeve weight and **total SHY exposure** (A can also hold SHY), the same
descriptive fold-mean timing/tilt decomposition and its nontradable OOS-mean warning, plus the fixed
2022 execution-year case with all allocations/moves. Keep inherited 2/10 bp sensitivities and
all non-neural weekday outputs, fitting any Study 2 reference freshly. Optional extra universes,
neural weekday retraining and extra feature searches are not authorized.

Keep all inherited integrity stops: repeated acceptance failure; frozen-file modification;
required-control/sequence failure; suspicious full-path real OOS delta Sharpe >.5 versus freshly
fitted diagnostic static, or registered performance placebo percentile >99%; download failure
after three backed-off attempts; unresolved contradiction. Also flag any gain >.5 versus the
new equal anchor. Synthetic planted positives are not real OOS suspicious-result checks; noise
follows the one-sided control gate. No change to Study 1 stops or numerical behavior is implied.

Study 1's >8-hour runtime stop was resolved only for its human-run T10. It is **not** automatic
authorization for Study 2. Stage 1 uses the requested ~10-hour planning trigger, lists alternatives
without choosing them and stops regardless. Before S07/S08 the human must explicitly resolve the
inherited eight-hour execution stop if exceeded. Fewer Linear/MLP epochs would be a design change
requiring pre-freeze approval, not an execution-only optimization. Multi-night sessions, fewer
concurrent workers under low RAM, a clean laptop and launcher sleep/process-tree protection can
preserve the design. Never use GPU, float32 or fewer seeds/folds as an implicit runtime fix.

## 11. Human review before continuation

Approve/replace the daily HAR variance proxy and prefix rule; lambda-rule diagnostic reference
and common secondary utility; the fixed secondary family/p-value procedure; exact synthetic risk
generator and acceptance interpretation; sealed confirmation criterion; possible corporate-action
validation limitations; and runtime authorization. Nothing is frozen by this draft. See PLAN.md
and FEASIBILITY.md. Stage 1 ends after quality gates, commit and study2 push.
