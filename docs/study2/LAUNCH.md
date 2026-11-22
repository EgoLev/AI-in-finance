# Study 2 D-066 human launch guide

Ready on branch `study2`, tag `study2-freeze` (89cf82c), frozen source 253abc4.
A1a is equal-three A/B/C, all four models, seeds 0–4, lambda 0.5. K is the same design
with C=EWJ, Linear and Transformer, seeds 0–4. A1b/A1c are withdrawn: registered,
not executed. EWU/EWC remain sealed and unused. No real walk-forward or unseal was
started by the agent. The independent scratch saves reference outputs, not a performance result.

## This Windows machine

Run commands from the repository root. Start/resume use exactly the same command.
The verified supervisor is Windows/PowerShell; it owns the full process tree, exclusive
lock and temporary idle-sleep inhibition. The controller and simulator use CPU float64,
one torch thread per worker. GPU is used only by the optional standalone forecaster.

```powershell
uv sync --all-extras --frozen
powershell -NoProfile -File scripts/run_study2.ps1 -Step A1a -HumanLaunch
```

A1a has 280 policy fits plus 14 fresh diagnostic-static fits. The 2013 independent
reference has already completed on this machine. The run independently fits its first
fold and checks every numeric array, model state and normalizer against that reference
before any later fold. Only complete, hash-verified units are skipped on resume.

Read-only status and planned stop:

```powershell
powershell -NoProfile -File scripts/run_study2.ps1 -Step A1a -Status
powershell -NoProfile -File scripts/run_study2.ps1 -Step A1a -Stop
```

Wait until status says `active: false` before shutting down. Ctrl+C and closing the
training window also stop the whole tree. Resume with the original start command.
An unpublished unit is redone; published units remain immutable. A missing session end
makes cumulative elapsed time a lower bound. A recorded BLOCKED gate cannot be resumed
to bypass a failed control, first-fold mismatch, runtime limit or suspicious result.

## After A1a completes: explicit EWJ opening, then K

A1a completion requires all jobs, hashes, contiguous stitching, first-fold identity and
the unchanged suspicious-result gates (delta Sharpe versus fresh static; placebo ranks
for both Sharpe and CEQ). Its primary bootstrap and completion receipt are written
automatically. If any gate blocks, EWJ stays sealed.

```powershell
uv run python -m aatc.study2.data unseal --confirm K-EWJ-after-primary
uv run python scripts/study2_launch_K.py --human-launch
```

Unseal refuses absent freeze/A1a completion and records an exclusive UTC receipt. It
opens EWJ only; EWU/EWC stay unavailable even with that receipt. The guarded K entry then
applies unchanged inherited calendar, schema, corporate-action, extreme-return and vendor-TR
checks to the newly opened data. A failure is recorded and stops before any fit; no repair,
universe substitution or bypass. This execution-only preflight was added after the numerical
freeze; no frozen code, threshold, result or tag was changed. K performs 11 independent
first-fold reference fits on its own host, then 140 policy fits plus 14 diagnostic-static
fits; the first-fold byte barrier precedes later years. Use
`uv run python scripts/study2_launch_K.py --status` or `--stop` for read-only status or
a planned stop, and the same guarded start command to resume.

## Optional standalone forecast evaluation, after K

This is a separate newly registered secondary analysis. It never feeds any policy or
reinstates A1b. It compares EWMA/HAR/LSTM on SPY/IEF/GLD, 2013–2026, using the unchanged
dev-selected five-epoch LSTM budget, QLIKE/log-MSE, DM versus HAR and Holm across 12 tests.

The measured projected cost is 0.353299h
(21.2min), so it meets the <=2h
eligibility rule. No forecast-accuracy result has been computed. If its cost preflight
fails on a launch checkout, it records registered/unexecuted and performs no fit.

```powershell
uv sync --project environments/study2-forecaster --frozen
powershell -NoProfile -File scripts/run_study2.ps1 -Step forecaster-evaluation -HumanLaunch
```

The isolated CUDA12.4 environment leaves the default CPU resolution unchanged. On this
RTX3050 setup, same-GPU reproducibility was checked; no claim of bit identity across
different GPU types. Status/stop use `-Step forecaster-evaluation -Status` or `-Stop`.
Use this measured machine for the optional evaluation; its GPU cost bound is not a
measurement of another host. A different forecaster host requires its own cost evidence.

## Runtime and RAM

Source artifact: `runtime-D066.json`; scratch hashes/session evidence:
`evidence/scratch-A1a.json` and `evidence/scratch-verification.json`.
The scratch completed 21 units, 351 training rows, 52 OOS weeks, wall 148.281s,
with peak 616.2MiB per worker. No OOS performance statistic.

| Free RAM | A1a hours | K hours |
|---|---:|---:|
| 4 GiB | 2.42 | 2.52 |
| 6 GiB | 1.71 | 1.75 |
| 8 GiB | 1.56 | 1.59 |
| 10 GiB | 1.38 | 1.37 |
| 12 GiB | 1.38 | 1.37 |

Mandatory total at 10GiB: 2.747h < 40h. At the measurement's
5.17GiB free, estimates are 1.98h/2.03h.
These are projections, not promises: per-model measured times/peaks, 53 additional training
weeks/year, full peak scaled by rows, 25% time margin, K 5/4 asset factor, 8s per pool,
and independent K reference fits. The estimate sums conservative per-model batches;
actual execution pools known shapes after profiling. No performance entered this calculation.

Freeing memory-heavy applications can increase parallelism. The launcher always measures
new shapes, uses 25% worker headroom plus 1GiB reserve, samples free RAM for each pool,
and caps at 11. Do not start a second instance of the same run or transfer a partial run
to another host. Resume checks the original host and package/Python/config versions.

## Another Windows machine

Use a normal clone with full Git history, the same frozen branch/tag and locked environments.
Each run stays entirely on its own machine. For A1a on a different machine, create its own
reference and host-bound runtime receipt first:

```powershell
powershell -NoProfile -File scripts/run_study2.ps1 -Step scratch-A1a
uv run python scripts/study2_runtime_estimate.py
powershell -NoProfile -File scripts/run_study2.ps1 -Step A1a -HumanLaunch
```

A1a refuses a foreign scratch/runtime receipt. K creates its own reference automatically.
For K on another machine, transfer the completed primary receipt
`results/study2/primary_complete.json` and its bound
`results/study2/runs/A1a/summary.json`, then run the explicit unseal command there.
No A1a fitted weights/normalizers/allocations are used by K. Keep EWU/EWC sealed.
The canonical committed control/calibration gate exports suffice; do not repeat those fits.

## Interpretation and remaining work

A1 was designed after Study 1 test results: 2013–2026 evidence is weaker, with the sealed
C-only EWJ transfer the registered decisive confirmation, not independent future-time data.
The accepted audit identifies a synthetic training-budget artifact, not LSTM skill of -7.5;
its sufficient-budget comparisons and small +0.026 QLIKE oracle headroom support keeping
HAR fallback. The lambda0.5 loss-optimal risk oracle has low power, and the learned A1b
acts opposite to the oracle in 14/20 datasets despite perfect synthetic VIX information.
The audit qualifies that some near-anchor oracle rules can pass. No control was repaired
or retried to reinstate A1b; no lambda change.

Future full reporting/comparison uses committed Study 1 final tables only at that final step,
including its saved five-seed ensemble and ten-seed reference. No such comparison, primary
performance result, K result or optional forecast result was produced during this preparation.
