# Measured runtime and historical estimates

The official evaluation is complete. Earlier estimates and plans in the git
history are superseded by the execution record below, also reported in
[RESULTS](RESULTS.md). Wall times are elapsed session time, not worker-hours or
isolated estimator throughput. Parallel speed depends on machine load and RAM.

| Completed run | Units | Workers | Measured wall seconds | Approximate elapsed time |
|---|---:|---:|---:|---|
| controls (amended) | 360 | 3 | 8225.593 | 2.28 h |
| controls_l | 120 | 1 | 377.422 | 6.29 min |
| pretest | 570 | 8 | 7797.031 | 2.17 h |
| forecaster | 130 | 10 | 172.172 | 2.87 min |
| walkforward | 1352 | 10 | 22660.047 | 6.29 h |
| learning_curve | 1040 | 10 | 2378.015 | 39.63 min |

The measured walk-forward is within the historical eight-hour per-run limit.
This is an observation, not a guarantee for another machine or permission to
retrain. Parent-process RSS at session boundaries is not peak process-tree memory;
the implementation notes qualify that telemetry.

During D-123 work, the full fast suite after commit `38861ee` passed 812 tests
with 56 slow tests deselected in **263.69 s (4 min 24 s)**, without coverage.
Thus the historical “fast <60 s” target in policy/setup comments is not met.
It is a target, not the current measured runtime; no tests were removed or skipped
to make the budget appear satisfied. Normal deselection follows the slow marker.

Post-hoc generation includes declared training-only refits and is separate from
no-training bundle table evaluation. The earlier post-hoc executions recorded in
HANDOVER took 59.94 s and 129.21 s. Timings differ with machine conditions and are
not research outcomes. No neural timing or training run was launched for this
documentation refresh.
