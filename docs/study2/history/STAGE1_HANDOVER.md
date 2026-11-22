## Study 2 (A1) stage 1: human review needed

**STOP HERE — revised under D-052 [human].** Branch `study2`, based on Study 1 v1.1
(`561e09c`). Study 1 protocol/results/numerical modules/frozen tests/tags remain unchanged.
Study 2 is **draft, not frozen**. No research training, calibration, new timing fit, test-period
performance statistic or K unseal was run. Legacy fast-suite synthetic software fixtures remain
software verification only. Do not continue S00–S10 automatically.

Review: [protocol](docs/study2/PROTOCOL.md), [plan](docs/study2/PLAN.md),
[feasibility](docs/study2/FEASIBILITY.md), [machine evidence](docs/study2/feasibility.json),
[decisions](docs/study2/DECISIONS.md), [dated EFA/EEM audit](docs/study2/reclassification.json).

Design: A reused without rerun; mandatory A1a=equal-three anchor only; primary A1b=equal-four
anchor, SHY sleeve D, pooled LSTM risk forecasts for SPY/IEF/GLD and VIX. LSTM is one layer,
hidden32, 60 days, next-five log variance, pooled French market+49 industries+primary ETFs.
EWMA.94/HAR benchmarks, QLIKE/log-MSE and DM tests are separate results. One fixed nonlinear
GARCH control chooses LSTM or HAR fallback **before freeze**, never by real outcomes/runtime.
A1c additionally broadens A/B to nine ETFs and multi-horizon volatility-scaled momentum
(1/3/6/12 months); risk inputs cover nine. Its cap/scale/window selections are still null,
pending the explicit dev-only rule. Inputs are 35/39/45; policy models/seeds remain inherited.

Freeze the **entire ladder/forecaster/confirmation together**. A1c runs only if A1a/A1b are
frozen and genuinely launched by **2026-11-28 23:59:59 Europe/Bratislava**; otherwise A1c/K are
registered but unexecuted. K changes **sleeve C only** to EWJ/EWU/EWC; A/B retain SPY/EFA/EEM,
all inputs/settings stay fixed. Runtime-only K reduction is Linear+Transformer/seeds0–4.
Primary stays A1b Transformer–equal anchor; secondary Holm26, forecast Holm48, K Holm6 are draft
families for review. Design followed Study 1 test results: 2013–2026 evidence is weaker, sealed K
is decisive but tests limited C-only cross-market transfer, not independent future-time evidence.

### Data feasibility — metadata/format only

| Data | Rows | First | Last | State |
|---|---:|---|---|---|
| SPY, IEF, GLD, SHY | 5,502 each | 2005-01-03 | 2026-11-13 | Original snapshot untouched |
| IRX | 5,497 | 2005-01-03 | 2026-11-13 | Original snapshot untouched |
| VIX | 5,504 | 2005-01-03 | 2026-11-13 | Separate hashed snapshot |
| EFA, EEM | 5,502 each | 2005-01-03 | 2026-11-13 | Audited then reclassified to primary_global; bytes unchanged |
| TLT, LQD, VNQ | 5,502 each | 2005-01-03 | 2026-11-13 | New breadth snapshot |
| DBC | 5,227 | 2006-02-06 | 2026-11-13 | New; full 252-return warmup required |
| French market, 49 industries | 26,338 dates each | 1926-07-01 | 2026-09-30 | Raw ZIPs + normalized daily blocks hashed |
| EWJ, EWU, EWC | 5,502 each | 2005-01-03 | 2026-11-13 | New K snapshot, sealed |

French percent-to-decimal conversion and -99.99/-999 missing codes are checked; no missing
window may be filled. Current-vintage revisions/availability remain a limitation. EFA/EEM audit
reviewed both prior branch commits/code and absent freeze/unseal receipts before moving opaque
bytes; repository evidence supports only earlier hashes/counts/date bounds, without claiming
proof against unrecorded external access. K acquisition only serialized vendor frames and
recorded hashes/counts/date bounds; no subsequent decoding or calendar/action/performance
inspection. Full hashes and source URLs are in the manifests/FEASIBILITY.md.

### Runtime — planning scenarios, no execution authority

| Historical-T10-RAM illustration | Controllers | Causal forecaster bank | Combined |
|---|---:|---:|---:|
| A1a | 11.64 h | 0 | 11.64 h |
| A1b | 24.84 h | 40.87 h | 65.71 h |
| A1c | 63.39 h | 41.41 h | 104.81 h |

Controller epochs above assume Study 1 selections, **not A1 selections**. Forecaster columns
illustrate **unselected** ten epochs/kernel-factor one. Method: saved all-seed T09 timings,
row/epoch/input/output/parameter/asset scaling, historical T10 RAM budgets, safe greedy workers
and 25% time margin. LSTM uses a disclosed MAC/example-epoch proxy with 5/10/30 epochs and
kernel factors .5/1/4, not measured CPU throughput or bounds. Per-variant causal forecast banks
need 22 annual cold fits, including initial historical prefixes; naive repeated prefix fitting
needs 217 and is much costlier. All scenarios/cold costs are in FEASIBILITY.md. Saved training
row counts can overstate A1c work after its later warmup; new preparation costs are unmeasured.

Full three-market K controllers: **246.02 h**; permitted reduction to Linear+Transformer/seeds0–4:
**130.83 h total**, 43.61 h/market. Cold new K forecast banks add **124.24 h** in the illustrative
scenario; identical previously computed A1c causal inputs could avoid those fits only after
cold/cache equivalence and later execution approval. Controls/calibration/robustness are excluded,
not zero. HAR may remove LSTM cost only if the synthetic fallback rule chooses it. T10's
>=9.009839 h remains an unchanged observed lower bound with deliberate human shutdowns.

All primary runs exceed the ~10h planning trigger. **Prospective runtime execution stop:**
the inherited eight-hour rule is not lifted; D-040 authorized old T10 only. No multi-night,
primary epoch reduction, hardware or cache option is selected. Only the expressly permitted
K model/seed reduction is set. No new training was launched.

### Review items before any continuation

- Approve forecaster inputs/target/annual cross-fitting, dev checkpoint recipe and fixed nonlinear
  control; daily-return variance is a proxy, and current-vintage French data is not proven point-in-time.
- Approve the explicit dev-only A1c parameter rule and the long-only adaptation of momentum;
  it adds dev selection and its A cap is normally nonbinding under the proposed normalization.
- Approve Holm26/48/6 families, common secondary CEQ utility, fresh diagnostic static references,
  and the limited C-only K support criterion.
- Resolve execution resources/runtime authority and assess the Nov28 genuine-launch condition;
  no estimate or outcome can silently extend the deadline or reduce mandatory seeds/models.
- Actual learned LSTM/all-policy trained-state poisoning, controls, dev calibration, cache/worker
  equivalence and primary calendar validation remain mandatory before freeze. K exact calendars
  and corporate actions await authorized unseal; failure then stops rather than repairs a universe.

Quality gates and preservation checks are recorded in the newest session entry below.
**Fast-suite timing target remains unmet:** all 249 tests pass, but the final run took 71.71 s
against the repository's 60 s target. Consolidated fixture setup retains every tampering case;
process-local one-thread overrides did not improve legacy-dominated runtime. No coverage,
assertion, frozen test or numerical behavior was weakened. Review this before future stages.
