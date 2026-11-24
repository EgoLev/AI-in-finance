# A1 / Study 2 — frozen D-066 protocol

## D-066 normative revision (supersedes conflicting historical sections)

**FROZEN after the corrected inherited controls, complete dev calibration and selected-setting
controls passed.** Freeze hash/commit evidence is in freeze.json and configs/study2/protocol.lock;
the tag is study2-freeze. Numerical Study 1 code, tests, snapshots, results and tags are unchanged.
Software acceptance passed: causal A1a/K trained-state poisoning, hand cases, full-tree stop/resume,
one/two-worker identity, exact first-fold barrier, continuous stitching and completion receipt.
Under D-066 the independent A1a scratch/runtime gate follows freeze and precedes human launch;
this explicitly supersedes the older requirement for resource evidence before freeze.

The independent audit in audit-claude.md is accepted. The historical -7.5066 synthetic QLIKE
gap diagnoses an optimization budget mismatch (about 10 versus 975 steps), not LSTM forecasting
skill. Audit Table T-A4 reports QLIKE 0.3421 for the 300-epoch diagnostic versus EWMA 0.3014
(improvement -0.0407); bias-initialized 20 epochs gives 0.3257 (-0.0243). These sufficient-budget
diagnostics are not admitted model runs or permission to retry. The oracle headroom is only
about +0.026 QLIKE. The HAR fallback stands. At lambda 0.5 the loss-optimal risk oracle fails
on the registered datasets (+0.0015 CEQ, Monte Carlo pass probability about 0.22); near-anchor
oracle rules can pass, as the audit qualifies. The learned A1b has perfect synthetic VIX risk
information and acts opposite to the oracle in 14/20 datasets. No real test result informed
this revision. The audit diagnostics cannot reinstate a failed model or select a new budget.

**Executed scope: A1a and sealed K only.** A1b and dependent A1c are withdrawn: registered,
not executed. Their design and all failed evidence remain historical, with no further fits.
A1a is equal-weight A/B/C, unchanged 35 inputs and assets; all four models, seeds 0–4. Fixed
lambda 0.5 is not searched or changed to pass a control. Dev-only lr/weight-decay/checkpoint
calibration retains the inherited grid and seeds 0–2. K uses identical A1a settings/code with
sleeve C=EWJ, Linear and Transformer, seeds 0–4; original context and A/B stay unchanged.
EWU/EWC remain sealed and unused. No risk feature, VIX or cash sleeve enters either policy.
The primary contrast becomes A1a Transformer ensemble minus its equal three-sleeve anchor,
delta Sharpe and delta CEQ, using the inherited paired bootstrap. The secondary family of 26
is retained conservatively, with withdrawn endpoints p=1; A1a-versus-A and the A1a model ladder
are reported. K retains its separate two-endpoint Holm family. All other inherited reporting,
placebo and suspicious-result guards remain applicable. Study 1 outputs are read only by the
final comparison, never policy fitting. Design-after-Study-1 disclosure below remains mandatory.

Software repairs before one corrected A1a inherited-control run: production Normalizer fitted
on training rows only (sample SD, constant scale 1, inherited clipping); aggregate includes all
unit verdicts as well as sequence/noise gates. New immutable namespace controls-A1a-D066 retains
the original outputs. Any corrected control failure stops without retry. Selected-setting
controls follow the same rule. Lambda stays 0.5. Freeze/tag follows passed prerequisite evidence;
one independent A1a scratch fold then measures runtime/RAM before any human walk-forward.

Optional newly registered secondary: out-of-sample accuracy of EWMA 0.94, HAR-RV and the pooled
LSTM on SPY/IEF/GLD in 2013–2026, annual training-only fits, settled next-five-day targets and
the existing dev-selected five-epoch LSTM budget without normalization changes. QLIKE primary,
log-MSE secondary, paired Diebold–Mariano HAC lag 4 versus HAR. Holm across 12 tests (2 competitors
x 3 ETFs x 2 losses); report every forecast method, loss and year, no selection from outcomes.
It never feeds a policy and does not reverse the HAR fallback. Run only if a measured projected
total cost including setup/scoring is <=2h; otherwise registered, unexecuted. K is never used.

K access requires committed study2-freeze plus explicit timestamped unseal command after complete,
hash-verified A1a outputs; it no longer requires withdrawn A1b. No real walk-forward agent launch.
Runtime ceiling applies to the revised mandatory A1a+K total at 10 GiB free RAM. All launches use
atomic outputs, process-tree stop/resume/status, measured RAM, one CPU thread and float64 policies.

## Historical D-060 stage-2 revision (superseded where stated above)

The human approved stage1 and explicitly authorized implementation, synthetic controls and
dev-only calibration. Real walk-forward launch by the agent is **not authorized**. D-060-human.md
is the complete instruction. This section supersedes conflicting D-052 text below; that earlier
draft remains historical provenance, not an alternative design to select after results.

- Policy runs use seeds0–4 for all four admitted models. Calibration retains registered seeds0–2
  and the T07 grid; synthetic-control dataset/model seeds and thresholds are inherited unchanged.
  A-versus-A1 uses a separately recomputed saved Study1 five-seed ensemble at final comparison only,
  also retaining its ten-seed reference. No old fitted objects enter Study2 training.
- Lean forecaster: French market +10 value-weighted industries +primary ETFs, every fifth training
  decision window, one layer/hidden32/60 days, float32, checkpoints5/10/20 (same dev-only QLIKE rule,
  maximum20). CPU float32 or isolated deterministic CUDA12.4; never alter default CPU resolution.
  Same-GPU-type/software reproducibility only. Controls/calibration for policies and simulator
  stay CPU float64. CUBLAS_WORKSPACE_CONFIG=:4096:8; deterministic algorithms; fixed seeds;
  two same-GPU fits must be bit-identical. Record hardware, driver, CUDA, torch, host and RAM.
- Annual causal cross-fitting/target settlement/normalizers remain mandatory. A first measured
  dev fit projects total forecaster cost including prefixes/control/calibration; >4h is a stop,
  not permission to shorten training. It cannot select epochs from runtime or test data.
- K now means **A1b with sleeve C=EWJ only**, Linear+Transformer/seeds0–4. The equity-risk forecast
  slot uses EWJ at inference with the original primary pooled model, without retraining it.
  Original35 context, A/B and IEF/GLD forecasts remain; controller/normalizer fits are fresh.
  EWU/EWC stay sealed, registered and unexecuted. Unseal only after A1a/A1b completion plus explicit
  human command and committed freeze. K Holm family2; secondary26/forecast48 remain as drafted,
  unused optional endpoints retained p=1. K inherits A1b settings/lambda, never universe-specific.
- A1c stays registered but executes only by human launch after A1a/A1b/K are complete. The Nov28
  condition and 27-point sleeve selection are removed. Fixed cap.25 for A/B, inherited63-day
  volatility and 21-day months. A averages signed1/3/6/12-month excess-return signals scaled by
  inverse volatility; truncate negative mean scores, normalize by all nine inverse-vol scores,
  cap and send residual SHY. Thus weak/inactive signals retain cash. B uses capped inverse-vol
  water-filling. This is a long-only literature-motivated adaptation, not an exact futures-paper
  replication; no parameter selection. Optional A1c inherits A1b optimizer/lambda settings.
- Initial policy controls retain pre-calibration lr.001/decay.01;
  epochs use the largest registered grid candidate1000 as required by the original T06 plan,
  rather than borrowing Study1's later selected100-epoch settings. No new control has run.
  Overfit/last-day/sequence/noise generator streams remain unchanged, adding only the prescribed
  independent feature dimensions/SHY output. The benchmark is the controller's uniform anchor,
  replacing the old anchor consistently with the ablation; thresholds unchanged (.001 loss gain,
  .5 positive deltaSharpe, sequence>last-day MLP, noise mean<=+2SE). Every policy-control failure
  stops without repair/retry; the explicit failed-forecaster HAR fallback is the sole exception.
- Every long step uses atomic per-unit publication, OS single-instance/process-tree protection,
  stop/resume/status, progress log, sleep inhibition only while running, session timing and
  measured RAM. No partial result counts. RAM pools use new measured peaks,25% headroom,1GiB
  reserve, ceiling11, one torch thread. A single 4GB GPU fit runs at a time to avoid VRAM context
  overbooking. Start GPU forecaster before A1a so available system RAM includes its context.
- Human-launched multi-session runs may exceed8h; each individual run remains on one machine.
  Agent may run prerequisite long steps only when expected<2h; longer prerequisites become
  HUMAN ACTION. Measured A1a+A1b+K projection at10GiB>40h stops without changing the design.
  Fast-suite timing target on study2 is90s, assertions/tests unchanged. All other hard stops stay.

The numerical accounting implementation is imported unchanged: private function-global bindings
change ASSETS/SLEEVES dimensions but execute the original combine/simulate/loss code objects.
No original module/global is mutated and no second accounting algorithm is introduced. Hand
tests compare exact original four-asset behavior and a five-asset calculation.

**Freeze remains prohibited until actual controls, trained-state poisoning, dev selections and
resource evidence pass.** A lock/tag is evidence of completed gates, never a substitute for them.

---

## Historical D-052 draft (superseded where stated above)

**DRAFT, NOT FROZEN; D-051 and D-052 [human]; stage 1 only.** Training, calibration, test-period
statistics, freeze and unseal are not authorized now. Machine draft: `configs/study2/protocol.yaml`.
Study 1 v1.1 numerical modules, protocol, results, frozen tests and tags stay untouched. New code
lives in new modules with tests; unlisted parameters inherit Study 1's frozen protocol.

## 1. Question and evidence

Study 1 (A) found no detectable learned return-timing value around a fitted static mix. Human-
supplied motivations: static trailed equal sleeves by about .19 Sharpe, individual Transformer
seeds occupied exact vertices in 57–70% of weeks, and timing contributed about -.02 Sharpe.
These inherited findings motivate hypotheses, not identified causes. The weak-anchor account is
consistent with estimation error in DeMiguel, Garlappi and Uppal (2009).

**A1 was designed after seeing Study 1's 2013–2026 test results. Its evidence on 2013–2026 is
weaker; sealed K confirmation is the decisive test.** K is cross-market transfer in historical
regimes, not independent future-time evidence. Changing only sleeve C is a narrower test than
replacing the whole equity universe. Repeat this disclosure in all Study 2 reports/presentations.

## 2. Ladder, priority and one freeze

| Step | Anchor | Daily inputs | Sleeves | Run |
|---|---|---:|---|---|
| A | Fitted static | 35 | Original A/B/C | Reuse Study 1 committed final tables; no rerun |
| A1a | Equal three | 35 unchanged | Original A/B/C | Mandatory full walk-forward |
| A1b, primary | Equal four | 35 + three risk forecasts + VIX = 39 | Original A/B/C; D=SHY | Mandatory full walk-forward |
| A1c | Equal four | Same 35 + nine risk forecasts + VIX = 45 | Broader A/B; C=SPY; D=SHY | Conditional full walk-forward |

The claim "changes exactly these and nothing else" applies to A1a/A1b only: interior equal anchor,
risk information and cash. A1c separately bundles breadth and multi-aspect momentum under D-052.
No feature-only/cash-only search or causal attribution of the bundled changes is claimed.

Freeze **the whole ladder, forecaster/fallback and confirmation together before any real run**,
including full-fold real-data forecaster pretraining. The necessary pre-freeze exceptions are
synthetic controls/dev-only calibration, after human authorization to continue. A1c executes only
if A1a and A1b are both frozen and genuinely launched by **2026-11-28 23:59:59 Europe/Bratislava
(+01:00)**. Record freeze commit and first real job timestamps; a dry run/idle launcher is not a
launch. Otherwise report A1c as pre-registered but unexecuted, and K likewise. A1a/A1b remain
mandatory. Launch A1a then A1b; deterministic supervised sessions may interleave jobs, without
looking at results. A1c starts after both mandatory runs complete. No deadline extension by agent.

All controllers: inherited Linear/MLP/Transformer and secondary Linear-flat, seeds 0–9, CPU
float64, one torch thread/worker, zero output heads, same sizes/dropout/loss/lambda rule, annual
2013–2026 expanding folds. No warm starts across folds/variants/universes. Mean seed targets
before simulation; report all seeds. The new supervised LSTM forecaster is not reinstatement
of the excluded Study 1 LSTM policy. Residual `project_simplex(u_K+(softmax(g)-u_K))`, epsilon
one, retains projection; algebraically softmax at uniform anchor. Underflow/logit saturation can
still produce vertices; report exact vertex shares without tuning a tolerance.

## 3. Data and timing

A1a/A1b retain SPY/IEF/GLD/SHY, original A/B/C rules, Friday closes, next-open execution, 5 bp,
shared simulator, open-to-open dividends, training-exit purging, IRX and annualization 52.
D is 100% SHY, not riskless IRX. Report D allocation and total SHY asset exposure separately.
Acquisition range remains 2005-01-01 through 2026-11-13, with separate immutable new manifests.

VIX: `data/study2/risk`; EFA/EEM: `primary_global`; TLT/LQD/DBC/VNQ: `breadth`; French: `french`;
new sealed K: `sealed_k`. `reclassification.json` records history/source audit **before** the
dated opaque EFA/EEM move, with unchanged hashes. Repository evidence supports only prior
hash/count/date computation; unrecorded external access cannot be disproved. Retain the old
sealed manifest as provenance. EFA/EEM are now primary data; E1/E2 confirmation is retired.

French official daily market factors and value-weighted 49 industries both start 1926-07-01
and end 2026-09-30 in the acquired vintage. Preserve vendor ZIP/hash and normalized snapshot.
Units are percent: replace -99.99/-999 missing codes before dividing by 100. Market total return
is Mkt-RF+RF; SMB/HML are not pool series. Select first, value-weighted daily industry return
block, not equal-weighted. Missing observations invalidate windows; never fill or bridge gaps.
Current-vintage French histories may have revisions/retrospective classifications/publication
lags; chronological training does not establish vintage point-in-time availability. French/ETF
series overlap and are not independent replications. Disclose this limitation.

Only acquisition metadata/format/units/missing-code checks were computed, no test-period outcome
statistics. DBC starts 2006-02-06: A1c development decisions begin after full common 252-return
warmup, never fabricated DBC prehistory or shortened horizons. Validate full OOS calendar coverage
before freeze; fail instead of choosing a favorable sample. Report the different dev history.
VIX Close uses backward/as-of quotes known at decision close, at most five sessions stale; fail
missing initial/stale quotes, never bfill/interpolate. Keep US VIX unchanged in K.

The original 35 features/order and six legacy sleeve-shadow features stay based on original
SPY/IEF/GLD/SHY and original A/B/C even in A1c, explicitly labelled legacy context. Only added
risk columns expand to nine; no quiet expansion of every old asset feature or D shadow.

## 4. Pooled LSTM, causal historical forecasts and benchmarks

One layer, hidden32, no dropout, scalar linear head, last60 daily rows. Five per-series inputs:
log total return, absolute log return, squared log return, trailing 5/22 means of squared logs.
No asset IDs/price levels/future values. French simple returns become log1p; ETF total returns
use inherited close-to-close dividend code. Target = log(max(sum(next5 squared logs),1e-12)).
This is a daily-return **realized-variance proxy**, not intraday realized variance. Floor is a
numerical decimal-return safeguard, not a data-selected economic threshold.

Pool market+49 industries+SPY/IEF/GLD for A1b; add six other risky ETFs for A1c. No SHY forecast.
One shared model forecasts each ETF; French predictions are not controller features. Every fit
starts from scratch on available samples whose entire target settles before its forecast year.
Fit input normalizers on its training rows only (sample std, constant std one, clip five).
Use one pooled five-column forecaster normalizer over unique eligible series/date feature rows,
not duplicated overlapping windows or per-ticker estimates; do not standardize targets. Reset
hidden/cell state to zero for every 60-day window; no state is carried across series or years.
Use seeded PyTorch default initialization for this scalar forecaster, distinct from the
mandatory zero-initialized controller output heads. Every complete pooled training window gets
equal loss weight; the longer French histories therefore contribute more windows than ETFs.
**Historical controller-training inputs use annual expanding-prefix cross-fitted forecasts**:
each year 2005–2026 has its own cold fit using labels settled through previous year end, frozen
through the forecast year. Earliest prefixes may have only French data. Fold OOS uses its own
full-training fit. No test-year refits. This prevents in-sample fitted risk features from leaking
their own future variance labels into controller training. Stream windows, do not materialize all
60-day sequences. A data/spec/cutoff-hashed causal feature bank may cache identical historical
predictions, not warm-start fitted state; require cold/cache bit equivalence. There are 22 annual
fits/variant (eight initial training-history prefixes and fourteen OOS folds); naive repeated
prefix fitting within each real fold requires 217. Show both runtime costs, without choosing an
execution shortcut now. Dev-validation fits respect the earlier dev-training cutoff too.

Draft forecaster defaults [auto], requiring review: AdamW lr .001/decay .0001, batch256, gradient
clip1, fixed seed12345, deterministic series/time order, CPU float64/one thread. Train mean
squared log-variance loss. Dev-only checkpoints {5,10,30} of one trajectory; select mean ETF
validation QLIKE on 2011–2012 with fit end2010, ties fewer epochs. No other forecaster search.
These are written proposals, not paper-attributed/empirically selected facts. Primary risk input
is sqrt(exp(predicted log variance)); nonfinite values fail. Policy grid remains unchanged.

Benchmarks: EWMA v[t]=.94*v[t-1]+.06*r[t]^2, initialized at first squared return, next5 forecast
5*v[t]. HAR: OLS/intercept, squared log-return windows1/5/22, next5-sum target, minimum four
complete rows, deterministic least squares, variance clipped zero; input sqrt(max(forecast,0)).
HAR obeys the same settled-prefix/frozen-year rules; daily proxies are not claimed intraday HAR-RV.

Separate forecast sub-result: held-out ETF daily QLIKE y/h-log(y/h)-1 primary and squared error
of log variance secondary; use y=max(realized variance,1e-12) and h=max(forecast variance,1e-12)
before scoring. Report each asset and
equal-asset aggregate. Diebold–Mariano tests LSTM–HAR and EWMA–HAR, two-sided normal p-values,
Newey–West/Bartlett lag4 for overlapping next5 daily targets. Fixed separate Holm48 = (3 A1b+9
A1c assets)*two losses*two contrasts. Unexecuted/excluded tests keep p=1. Patton (2011) motivates
proxy-robust QLIKE, without removing proxy noise. No real forecast result selects fallback.

Before freeze, exactly one nonlinear GARCH control: 20 datasets/seeds2000–2019, 1000 burn-in,
2500 training/1000 test sessions, Gaussian z, r[t]=sqrt(h[t])*z[t],
h[t]=.000002+.05*r[t-1]^2+.85*h[t-1]+.10*I(r[t-1]<0)*r[t-1]^2;
initialize h=.000002/(1-.05-.85-.10/2). Conditional mean zero, variance predictable. Same LSTM
recipe/dev-selected epochs, settled five-day targets. Pass iff across-dataset mean
QLIKE(EWMA)-QLIKE(LSTM)>+2 SE OOS. Failure fixes HAR fallback for all A1b/A1c/K **before freeze**;
no repeat/tune/reinstate. This D-052 forecaster exception does not weaken policy hard stop3.
Retain all control/forecast outcomes; never fall back based on 2013+ performance or runtime.

## 5. A1c breadth/momentum

Risky order SPY/EFA/EEM/IEF/TLT/LQD/GLD/DBC/VNQ; residual SHY. A/B use all nine, C=SPY, D=SHY.
Moskowitz, Ooi and Pedersen (2012) motivate TSMOM and volatility scaling, not this exact long-only
multi-horizon adaptation. Human horizons1/3/6/12 months mean21/63/126/252 sessions. Other draft
parameters are **not selected**. Predeclare the dev-only grid: volatility window21/63/126,
annual target scale.10/.20/.40, per-asset cap.20/.40/.60 (27 points). Training eligibility uses
the same full252-session warmup at every point. Select equal-four-sleeve-anchor net mean-variance
validation loss at fixed lambda.5 on2011–2012 (exits<=2012), ties smaller scale, smaller cap,
longer window; log every point. No learned model is fitted for sleeve selection. These candidate
sets/rule are written [auto] proposals; selected parameters will come **only from dev data** and
must be recorded before controller calibration/freeze. No literature provenance is invented.

A: horizon signal is one if trailing compounded excess total return over IRX is positive, zero
otherwise (including ties). sigma=sample std(last selected-window daily simple returns)*sqrt252.
For each horizon weight_i=signal_i*min(1,selected-scale/sigma_i)/9; zero sigma gives zero.
Average four horizon weights, apply selected cap, put remaining mass in SHY. No shorts/leverage.
Since raw weights<=1/9 and every candidate cap>=.20,
the A cap is only a safety guard; disclose that it is normally nonbinding. B: normalize positive
inverse-sigma scores then apply inherited cap/water-filling redistribution; infeasible residual
to SHY, zero sigma excluded, all-zero scores all SHY. Require all horizons/volatility windows
before the first eligible common decision. Hand-test ties, caps, zero vol, holidays and cash.

## 6. Calibration, estimands and multiplicity

Separately for A1a/A1b/A1c, preserve T07 grid lr{.01,.001,.0001}, decay{.0001,.01}, epochs
{100,300,1000}, seeds0–2; train exits<=2010-12-31, validation2011–2012 exits<=2012-12-31.
Select mean net mean-variance validation loss, ties fewer epochs/larger decay/smaller lr.
The fixed equal anchor cannot identify lambda: use fresh diagnostic dev-static fits at
{.5,1,2,4,8,16,32,64}, volatility nearest10%, ties larger lambda. Fresh fold diagnostic static
references support ladders/guards only, never controller anchors. Reuse no Study1 fitted object.
Cross-variant CEQ uses A1b's frozen lambda on both paths; K uses A1c settings/lambda unchanged.

Primary unchanged: A1b Transformer ten-seed ensemble minus its equal-four-sleeve anchor, delta
Sharpe/CEQ. Registered paired stationary bootstrap block8,5000 draws,seed12345,95% percentile
CIs, block4/13 sensitivity; exact common dates/IRX, no favorable selected intersection.

Secondary Holm26 = thirteen contrasts times two endpoints at .05:
1 A1b Transformer–A; 2 A1a Transformer–A; 3 A1b–A1a Transformer;
4–7 A1b adjacent EW sleeves→fresh static→Linear→MLP→Transformer;
8 A1b Linear-flat–Linear; 9–11 A1b Transformer–SPY/60:40 SPY:IEF/equal-four-assets;
12 A1c–A1b Transformer; 13 A1c Transformer–its own equal-sleeve anchor.
Keep absent/excluded/unexecuted endpoints p=1; full A1c ladder/passive tables descriptive.
A1c equal-assets means nine risky assets plus SHY. SPY/60:40 definitions stay fixed in K.
Centered two-sided p=(1+count(|delta_boot-delta_hat|>=|delta_hat|))/(5000+1); Holm cumulative
max of (m-rank+1)*sorted_p capped1. CIs remain pointwise. Only final isolated comparison may
read hash-verified committed Study1 weekly final tables; no such training entry point exists now.

Placebo unchanged: AR1 phi.9/sd.5, stationary per-fold init,1000 draws,seed2026, uniform anchor,
K-dimensional innovations and same simulator/map. Never match intensity after outcomes. Report
all seeds, exact vertices, descriptive fold-mean-OOS timing/tilt (not tradable), L1 intensity,
cash/D exposure and2022 case. Keep hard stop4 for real deltaSharpe>.5 vs fresh diagnostic static
and performance-placebo percentile>99%; also report the new anchor contrasts without weakening it.

## 7. Controls and hard stops

Rerun inherited overfit/last-day/sequence/noise controls for every variant, adapting only specified
dimensions. Required Linear/MLP or absent surviving Transformer stops; optional failure excludes,
never retry to reinstate. Noise mean deltaSharpe<=+2 SE. Post-calibration gate remains required.
Retain risk-control config:20 seeds1000–1019,20 warmup+256 weeks,160train, persistent volatility
state stays.9 (uniform initial), risky weekly log-vol.004/.08, conditional simple mean.001,
cash.0001. Five daily risky logs=log(1+.001)/5-sigma^2/10+sigma*z/sqrt5. Independent RNG streams
0state/1innovations/2legacy-noise(sd.1). Synthetic VIX=100*sqrt52*sigma known before innovations.
Risk forecasts use selected causal forecaster only. A1a uses three identity risky sleeves;
A1b adds cash, retaining four outputs/four assets. A1c also keeps four outputs: three risky
streams are each replicated over three of its nine assets (mapping0,0,0,1,1,1,2,2,2), and A/B/C
each hold one disjoint three-asset basket; D holds the tenth, cash asset. This preserves the
three-stream risk problem instead of changing to ten controller outputs or making the control
easier/harder through extra independent diversification. It is an accounting/control adaptation,
not the actual real-data momentum rule. All paths use the shared simulator.
A1b/A1c required controllers must exceed own
anchor OOS CEQ by mean>+2 SE; A1a must not (>+2 SE). Lambda.5/costs unchanged. Separate noise
control; report oracle and train-only constant-cash diagnostic because this bundled control alone
cannot attribute improvement to timing versus a cash tilt. Hand-test generator before training.

All AGENTS hard stops remain. Runtime>8h still needs human resolution; D-040 applied only to
Study1 T10. The ~10h planning threshold is not execution authority. Document prospective stops,
do no research fit now. Failed controls, suspicious results, frozen-test changes, irreconcilable
spec and three failed genuine acceptance fixes stop the affected stage; only independent
authorized stage1 work may continue. No tuning or model substitution on real outcomes.

## 8. Dedicated leakage guards

**No fitted Study1 reuse:** fresh folds, parameters/optimizer, normalizers, HAR/LSTM and static
references. Do not load Study1 weights, normalizers, anchors, allocations or anything under
`results/runs/` or `results/final/`. AST/path/import/decoder tests enforce reviewed pure-definition
imports only. Isolate future comparison reader from training. Feasibility reads authorized
T09/T10 timing/RAM metadata only, never raw runs/final state.

**Per-fold causality:** truncate every series at training end before transformations; all target
horizons settle by fitting end. VIX known at decision. Poison all data after training end and
require bit-identical HAR coefficients, LSTM parameters, both normalizers, training arrays and
all controller parameters. Also poison after individual decisions and test prefix-cache/cold
equivalence. Stage1 tests only non-training preprocessing/init/window guards; actual learned
forecaster/all-architecture trained-state tests are pending S04, mandatory before freeze.

**Dev-only choices:** no settings/features/models/thresholds/order from2013+. Written spec or
dev<=2012 only, logged [auto]; post-dev poison must leave calibration arrays/selection unchanged.
**Design leakage:** repeat weaker-evidence/decisive-K disclosure above.
**Sealed K:** acquisition once only for serialization/hash/count/date. Normal readers deny until
whole-ladder committed freeze + completed primary + explicit human command:
`uv run python -m aatc.study2.data unseal --confirm K-after-primary`.
One exclusive UTC receipt opens all three together strictly after freeze/primary, binding every
file/manifest/completion hash. Revalidate Git ancestry and current protocol/config hashes on each
read. Reader-spy tests deny absent/forged/premature/future/changed receipts without decoding.
No real freeze or unseal exists. Software seal is auditable, not filesystem encryption.

## 9. K confirmation and runtime-only reduction

A1c C=EWJ, then EWU, then EWC; **only C ticker changes**. A/B nine ETFs including SPY/EFA/EEM,
D=SHY, base35/nine forecasts/VIX and settings stay fixed. Asset accounting expands to eleven
assets, no extra feature. No universe-specific choices/calibration/repairs/exclusions. Actual
calendar/actions checked after unseal; fail rather than replace a universe.

Before-freeze runtime-only choice: Linear+Transformer seeds0–4 in every K market, since full
four-model/ten-seed confirmation exceeds10h at historical-T10 RAM (FEASIBILITY.md). No reduction
of mandatory primary runs; no execution authorization/promise that reduced total<=10h. K uses
A1c lambda and settings. Each market's primary Transformer-minus-equal-anchor two endpoints
form Holm6; Linear diagnostic. Conservative transfer support requires positive estimates and
adjusted p<=.05 for both endpoints in all three markets; otherwise mixed/no support. Keep all
outcomes and disclose narrower C-only scope and five-seed ensemble. If A1c unexecuted, K is
unexecuted too, never switch confirmation to a different design after results.

## 10. Deliberately excluded

- RL: training already directly optimizes policies on net returns through a differentiable
  simulator; another RL method/environment is a separate question (Moody and Saffell2001).
- LLM signals/fine-tuning: pretraining on later knowledge risks historical look-ahead.
- Futures: roll artifacts/construction in free histories require a separate data study.
- Single stocks: survivorship and point-in-time constituent histories unresolved here.
- Revised macro: vintage revisions create look-ahead; no point-in-time archive in this design.
- FX/crypto: do not fit the ETF sleeve design; future work, no opportunistic additions.

References: DeMiguel/Garlappi/Uppal2009, RFS22:1915–1953; Moskowitz/Ooi/Pedersen2012,
JFE104:228–250; Patton2011, Journal of Econometrics160:246–256; Diebold/Mariano1995,
JBES13:253–263; Moody/Saffell2001, IEEE TNN12:875–889. Official French URLs/raw hashes are in
the manifest. No new internet literature review or exact-paper replication is claimed. Written
defaults/families require human review. Stage1 stops after gates, commit and push.
