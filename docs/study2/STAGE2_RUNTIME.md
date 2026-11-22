# D-060 stage2 execution envelope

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

Forecaster checkpoint calibration is dev-only through2010, validated through2012. Before it
starts, its expected envelope must be checked; the first measured fit projects total cost of
dev/control/annual prefix fits. >4h stops and reports, never chooses fewer epochs from runtime.
Policy calibration and risk controls require their own envelopes after those prerequisites.

Mandatory real-run estimates require the actual A1b scratch fold and new measured peaks. Until
then the40-hour A1a+A1b+K gate at10GiB is **pending**, and no launch-ready claim or freeze tag is
permitted. No real walk-forward is launched by the agent.
