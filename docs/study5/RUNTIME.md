# Study 5 runtime, calibrated on the real tuning run (2026-11-28)

Not part of the lock; refreshed after every measurement (the first-fold dry run replaces the guesses marked `~`).

## What was measured

`tuning`: 216 units (8 tasks x 9 grid pairs x 3 seeds, 800 epochs, 1927-1979 inner training = about 2700 weeks), 9 workers, 8.5 GB RAM
free, **2894 s wall**. The pilot's serial estimate was 2.6 h (9360 s); the real wall was 3.2 times faster than serial, the plan had
assumed 5.6 to 6.6 times (0.5 h or 0.4 h). One unit alone takes about 37 s (A1); with nine workers running, the same unit took about
110 s, so memory bandwidth and cores, not the worker count, bound the speed. With 4.5 GB free (5 workers) expect 1.4 to 1.8 times longer.

Worker-seconds per unit at 800 epochs and 9 workers (block time of the task x 9 / 27 units): A1 110, F1 108, M1 113, M2 114,
M5a 93, M5b 311, M3 and M4 together 110 for a pair (~55 each, not separable). Cost is linear in epochs and in training weeks.

## Calibrated estimates (worker-hours / wall hours with 9 workers)

Assumed frozen epochs (Freeze B not yet written): A1 800, F1 50, M1 and M2 1600 (worst case), M3 200, M4 800, M5a 400, M5b 800; A1S 100 (fixed, D-115). A1S costs 0.2 and 0.8 worker-hours in `pretest` and `walkforward`
(`python scripts/study5_runtime.py --estimate`: 100 epochs against A1's 800, 50 and 130 fits).

| Run | Content | Worker-hours | Wall, 9 workers |
|---|---|---:|---:|
| `tuning` | done (measured) | 7.2 | 0.80 h |
| `tuning_ext` | M1, M2 to 1600 epochs (54 units, 3.4 worker-h) and A1 rho units (135 units at 800 epochs, 4.1 worker-h) | 7.5 | 0.83 h (0.65 to 1.4) |
| `controls` | synthetic, 8 tasks + A1S (D-115, about +0.1 worker-h, not in the figure) | ~1.6 | ~0.2 h |
| `pretest` | 1990-1999, A1, A1S, B2, M1-M5b, F1, 5 seeds | 18.1 | 2.03 h |
| `forecaster` | F1 test folds, 5 seeds | 0.4 | 0.04 h |
| `walkforward` | A1, A1S, B2, M1-M5b, 2000-2025 | 59.6 | **6.6 h** |
| `learning_curve` | A1, F1, sizes 5-40 years | 6.1 | 0.7 h |
| all runs after tuning | | ~93.3 | ~10.4 h |

Sensitivity: if M1 and M2 are frozen at 800 instead of 1600, `pretest` 1.5 h, `walkforward` 5.1 h, all about 8.4 h. At the cap of
800 for every task, `walkforward` is 5.6 h. The model reproduces the real tuning run (it is calibrated on it) and agrees with the pilot's
serial figures within a constant factor of 2.5 to 2.8 across all runs. Uncertainty of about 30 %: the longest run, `walkforward`,
could reach 8.5 h in a bad case, above the 8 h wall basis of D-102; it is resumable unit by unit, so it can be run in two sessions (a run
stays valid across sessions only on the same commit and lock, see D-109).
