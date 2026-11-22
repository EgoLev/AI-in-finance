# D-060 stage2 execution envelope

## D-066 current prerequisite envelope

Corrected A1a controls passed once (28 units). The measured 1000-epoch sequence Transformer
trajectory on 160 rows took 130.485 seconds, peak 480,718,848 bytes. The development training
span has no more than 52*6 weekly rows; using a conservative twofold row factor, 18 Transformer
trajectories require about 78 minutes serial. The remaining 54 trajectories at 30 seconds each
add 27 minutes; process setup adds six minutes: approximately 111 minutes even serial, below
the inherited two-hour per-step authorization ceiling. Live RAM scheduling can shorten this
without changing settings. This is an execution-only calibration estimate, not a real-run
estimate. Never borrow fitted Study 1 settings. Measured new peaks govern every pool.

The following D-060 sections are historical; A1b/A1c are now withdrawn under D-066.

**Execution stopped at the required Linear risk gate.** This document is historical planning
and measured prerequisite evidence, not a launch estimate or execution authorization. All20
risk units completed; A1b mean annual deltaCEQ0.03287649 did not exceed2SE0.07794749.
No model tuning/retry, further risk models, policy calibration, real scratch or freeze follows.

Study1 timing metadata are planning inputs, never fitted objects or settings selected from outcomes.
The stage1 resource tables remain historical and are not substituted for measured Stage2 evidence.

Initial inherited controls for one variant require one overfit trajectory/model (30 rows),
last-day Linear/MLP and sequence MLP/Transformer (160 train rows), plus20 Linear noise datasets
(160 train rows). At saved T09 ten-seed mean times and351 reference rows, this is roughly
450 CPU seconds for A1a at the T06 plan's largest registered1000-epoch candidate for all models,
before process/setup costs. A conservative fourfold time factor plus10 minutes for setup gives
under45 minutes even serially;
A1b's39 inputs/four outputs remain below the agent's2-hour step ceiling. No new peak-RAM value
is assumed: the first unit is measured, then pools use measured peaks/headroom/reserve. The
script records actual times/RAM. This planning estimate authorizes only initial synthetic controls,
not real walk-forwards or an unchecked multi-hour calibration.

Forecaster checkpoint calibration is dev-only through2010, validated through2012. Its conservative
pre-measurement CPU proxy is about0.25h for one20-epoch fit: stage1's40.87h/22 annual fits,
scaled by14/53 pooled series, every-fifth sampling and20/10 epochs, without assuming a float32
or GPU speedup. Allowing a fourfold kernel penalty and preparation still gives under2h for this
single step, so the agent may measure it. This does not promise that all prefixes fit the4h budget.
The first measured fit projects total cost of
dev/control/annual prefix fits. >4h stops and reports, never chooses fewer epochs from runtime.
Policy calibration and risk controls require their own envelopes after those prerequisites.

Mandatory real-run estimates require the actual A1b scratch fold and new measured peaks. Until
then the40-hour A1a+A1b+K gate at10GiB is **pending**, and no launch-ready claim or freeze tag is
permitted. No real walk-forward is launched by the agent.

## Measured pre-freeze evidence (not a real walk-forward estimate)

Initial controls A1a/A1b completed once and passed. GPU dev forecaster fit:28.031s for20 epochs,
49,904 stride-five training windows; daily dev QLIKE selected5 epochs. Fit-cost projection was
0.05326h, excluding unmeasured I/O/setup variation. Its nonlinear GARCH control then failed;
the fixed HAR fallback applies, so no full real LSTM bank is launched or silently shortened.

The next required Linear risk control comprises20 datasets and two variants/dataset, each160
training weeks at1000 fixed epochs. Initial Linear control timings are roughly4–12s/unit;
even two fits/dataset plus causal OLS preparation and a fourfold margin stay under30 minutes
with measured-RAM scheduling, hence below the agent's2h authorization ceiling. No risk outcome
has been examined before fixing this plan. If the registered aggregate fails, stop and preserve it.
