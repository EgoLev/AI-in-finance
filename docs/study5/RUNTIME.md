# Study 5 runtime, calibrated on the real tuning run (2026-11-28)

Not part of the lock. This refresh uses existing timing evidence and the owner's
reported core controls measurement; no new fitting or timing run was performed.

## What was measured

`tuning`: 216 units (8 tasks x 9 grid pairs x 3 seeds, 800 epochs, 1927-1979 inner training = about 2700 weeks), 9 workers, 8.5 GB RAM
free, **2894 s wall**. The pilot's serial estimate was 2.6 h (9360 s); the real wall was 3.2 times faster than serial, the plan had
assumed 5.6 to 6.6 times (0.5 h or 0.4 h). One unit alone takes about 37 s (A1); with nine workers running, the same unit took about
110 s, so memory bandwidth and cores, not the worker count, bound the speed. With 4.5 GB free (5 workers) expect 1.4 to 1.8 times longer.

Worker-seconds per unit at 800 epochs and 9 workers (block time of the task x 9 / 27 units): A1 110, F1 108, M1 113, M2 114,
M5a 93, M5b 311, M3 and M4 together 110 for a pair (~55 each, not separable). Cost is linear in epochs and in training weeks.

The owner reports **8225 s wall (2.28 h) for 360 core controls units**, with all
nine models passing. Controls worker-hours and worker-count details were not
provided, so they are not inferred from wall time. The old 0.2 h estimate is retired.

## Current plans and estimates

Freeze B is written: A1 800 epochs, F1 50, M1/M2 1600, M3 200, M4 800,
M5a 400, M5b 800; A1S 100. These recipes are fixed. A1S adds approximately
0.2/0.8 worker-hours in pre-test/walk-forward. Core estimates below retain the
historical calibration at these epochs; they are not fresh measurements.

`python scripts/study5_runtime.py --estimate` counts current plans without
reading result files or fitting models. Counts assume no exclusions, consistent
with the reported core verdict; Family L controls have not yet established their verdict.

| Run | Total units | Core worker-hours | Core wall hours | Untimed L units |
|---|---:|---:|---:|---:|
| tuning | 216 | 7.2 | 0.80 | 0 |
| tuning_ext | 189 | 7.5 | 0.83 | 0 |
| tuning_l | 59 | n/a | unmeasured | 59 |
| controls | 360 | not measured | 2.28 | 0 |
| controls_l | 120 | n/a | unmeasured | 120 |
| pretest | 570 | 18.1 | 2.03 | 110 |
| forecaster | 130 | 0.4 | 0.04 | 0 |
| walkforward | 1352 | 59.6 | 6.59 | 286 |
| learning_curve | 1040 | 6.1 | 0.70 | 0 |

Except for measured controls, core wall figures assume nine workers. The core
work after the original tuning totals approximately **12.5 wall hours**, including
already completed core tuning-extension and controls work, plus all unmeasured
Family L work. Pre-test has 460 core + 110 L units; walk-forward has 1066 core +
286 L units. L1 uses seed 0; L2/L3 use five ensemble seeds. A controls_l unit
contains a whole ensemble, so its 120 units are not 120 single-estimator fits.

There is no measured Ridge/HGBR/RF throughput here. Neural epoch timings do not
justify numeric Family L wall estimates. In particular, 6.59 h is only the core
walk-forward estimate, not the full 1352-unit run. At nine workers the remaining
1.41 h to an eight-hour planning budget permits about 160 worker-seconds per L
unit on average (286 units); this is a budget threshold, not a measured speed or
permission to launch. The old calibration's roughly 30% uncertainty already puts
the core alone near 8.6 h in a bad case. Do not claim the combined run meets the
budget without separately authorized timing evidence. Runs remain resumable on
the same source/locks/environment, subject to the existing D-109 and runtime gates.
