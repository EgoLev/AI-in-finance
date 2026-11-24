# A1a publication under the human D-067 release

**hard stop 4 triggered; pre-registered leak checks passed; released under D-067**

Published 2026-11-23 at 11:09:47.380827 UTC (12:09:47 Bratislava local time), following the
explicit [human release decision](evidence/a1a-D067-release-authorization.json). This releases
the saved A1a paths and the existing diagnostic attribution. **Statistical evaluation remains
pending and was not computed in this task. K remains sealed and unstarted.**

## What is published

All release files are under [results/study2/releases/A1a-D067/](../../results/study2/releases/A1a-D067/).

| Artifact | Contents |
|---|---|
| [stitched.npz](../../results/study2/releases/A1a-D067/stitched.npz) | 26 paths, 722 weeks: all four models' seeds 0-4, four allocation ensembles, equal-three-sleeve anchor, and fresh per-fold diagnostic static. Saved allocations, sleeves, asset returns, continuous net returns, dates and aligned risk-free returns. |
| [summary.json](../../results/study2/releases/A1a-D067/summary.json) | Coverage of all 294 units/14 folds, original unit hashes, release label, source/diagnostic/authorization hashes and `evaluation_status:pending`. |
| [primary_complete.json](../../results/study2/releases/A1a-D067/primary_complete.json) | Committed byte-identical copy of the canonical primary completion receipt at `results/study2/primary_complete.json`. |
| [check-c.json](../../results/study2/releases/A1a-D067/check-c.json) | Previously computed HAC attribution and exposures for all ten tripping policies, unchanged numerically and labeled with the human release. |
| [archive/](../../results/study2/releases/A1a-D067/archive/) | Verbatim original BLOCKED, run manifest, first-fold record, session/progress/supervisor metadata and reviewed D-067 diagnostic evidence. |
| [raw-inventory.json](../../results/study2/releases/A1a-D067/raw-inventory.json) | Original raw-run and opaque sealed-data file hashes; the full raw run remains archived in place, outside Git. |
| [authorization.json](../../results/study2/releases/A1a-D067/authorization.json) | Exact recorded human instruction and reviewed diagnostic hash. |
| [hashes.json](../../results/study2/releases/A1a-D067/hashes.json) | SHA-256 inventory of the other 15 release files. |

The canonical receipt retains the frozen schema and passes the unchanged `primary_proof`.
Its artifact points to the released summary rather than the immutable blocked raw run.
`evaluation_computed:false` and `evaluation_status:pending` explicitly distinguish fitting,
stitching and the human-resolved gate from subsequent statistical evaluation. The receipt
does not authorize an unseal or K launch in this task. Both the canonical receipt and its
archival copy are covered by the inherited basename ignore; only the archival copy is
explicitly force-added to Git. Ignore rules and the raw-run exclusion stay unchanged.

## Integrity and scope

The original hard stop 4 remains a failed gate: ten CEQ placebo ranks exceeded the strict
99% threshold. The [original BLOCKED archive](../../results/study2/releases/A1a-D067/archive/raw-metadata/BLOCKED.json)
retains `passed:false`, its exact original reason and the gate's stored numerical inputs.
Those scores/ranks are historical gate outputs, not newly computed evaluation. No threshold,
frozen source, configuration, protocol, data, lock, existing artifact or tag was changed.

Before publication, every complete-unit hash was rechecked, full fold/model/seed coverage
was matched to the frozen plan, and all 21 first-fold arrays were compared to the independent
scratch again without fitting. The reviewed diagnostics were checked against commit 3513b19
and SHA-256 `a8426491109c8af12c962da9bd61c746b569742b842d294a9b3264e7ee2a70d7`.
Every individual fold, training-array, normalizer, state and timing verdict was required,
not merely the aggregate flags: checks (a)/(b) passed all 14 folds, all 140 trained states
and all 722 decision windows, with the independent sleeve/IRX timing supplement also passing.

The standalone [publisher](../../scripts/study2_release_a1a.py) imports the unchanged saved-unit
reader, continuous stitching/shared simulator and integrity checks. It averages seed
allocations before simulation, retaining drift and 5 bp costs across year boundaries. It
does not call the frozen finalizer: that function would generate new inference and write
into the original run. No model, control or diagnostic fit was repeated. No new Sharpe/CEQ
estimate, bootstrap CI, placebo draw, contrast, multiplicity correction or evaluation table
was computed. The published NPZ intentionally omits `placebo_estimands` and `primary_CI`.

The raw tree `results/study2/runs/A1a/` is unchanged byte-for-byte and has no added DONE,
summary or stitched file. Its status command can therefore still report the historical
block; use the separate release summary/receipt as the current publication proof. Do not
restart that raw run. The dated [diagnosis](a1a-block-diagnosis.md) is preserved as the
historical pre-release report; this publication supersedes its withholding disposition.
No sealed observation was decoded, and `data/study2/unseal.json` and the K run directory
remain absent.

## Check (c), published with the release

Post-hoc diagnostic analysis, using the specification pre-committed in D-067. These are the
existing 722-week regressions, not new fits: weekly net return(policy) minus net return(1/N
sleeve anchor), on a constant and SPY weekly excess total return. IRX uses the last known
decision-close quote and actual-days/365 convention. Newey-West/Bartlett HAC lag 8; annualization
52. Intercepts and their SEs below are percentage points per year; slopes/SEs are unscaled.
`mlp` and `transformer` are five-seed allocation ensembles.

| Policy | Annual intercept (pp) | HAC SE (pp) | SPY slope | HAC SE |
|---|---:|---:|---:|---:|
| mlp | -2.202 | 0.798 | 0.3045 | 0.0218 |
| mlp-1 | -2.184 | 0.889 | 0.3272 | 0.0218 |
| mlp-2 | -2.092 | 0.791 | 0.2941 | 0.0253 |
| mlp-3 | -2.442 | 1.037 | 0.3068 | 0.0261 |
| mlp-4 | -1.656 | 0.777 | 0.2947 | 0.0204 |
| transformer | -2.013 | 1.245 | 0.3465 | 0.0306 |
| transformer-0 | -2.684 | 1.740 | 0.3233 | 0.0505 |
| transformer-1 | -2.338 | 1.567 | 0.3593 | 0.0373 |
| transformer-3 | -0.243 | 1.542 | 0.3440 | 0.0503 |
| transformer-4 | -1.334 | 1.962 | 0.3294 | 0.0493 |

Mean weekly decision target weights (percent):

| Policy | A | B | C | SPY | IEF | GLD | SHY |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1/N anchor | 33.33 | 33.33 | 33.33 | 52.63 | 27.30 | 14.27 | 5.80 |
| mlp | 21.61 | 16.23 | 62.16 | 73.63 | 14.78 | 8.11 | 3.48 |
| mlp-1 | 18.95 | 15.26 | 65.79 | 76.03 | 13.69 | 7.35 | 2.93 |
| mlp-2 | 22.55 | 16.74 | 60.71 | 72.71 | 15.43 | 8.44 | 3.42 |
| mlp-3 | 22.73 | 16.03 | 61.24 | 73.14 | 14.62 | 8.12 | 4.12 |
| mlp-4 | 21.39 | 17.02 | 61.59 | 72.82 | 15.71 | 8.52 | 2.95 |
| transformer | 26.38 | 1.59 | 72.03 | 81.44 | 7.71 | 6.38 | 4.47 |
| transformer-0 | 33.61 | 4.15 | 62.24 | 75.83 | 9.10 | 8.84 | 6.22 |
| transformer-1 | 23.99 | 1.40 | 74.61 | 81.47 | 10.39 | 5.50 | 2.63 |
| transformer-3 | 22.99 | 0.64 | 76.37 | 84.52 | 6.35 | 5.59 | 3.55 |
| transformer-4 | 22.97 | 0.07 | 76.96 | 84.27 | 4.83 | 6.15 | 4.75 |
| SPY | 0.00 | 0.00 | 100.00 | 100.00 | 0.00 | 0.00 | 0.00 |
| 60/40 | n/a | n/a | n/a | 60.00 | 40.00 | 0.00 | 0.00 |

Full-precision coefficient/SE and four-asset weight differences against SPY and 60/40 are in
check-c.json. MLP/Transformer ensemble SPY weights are respectively 21.00/28.81 percentage
points above the 1/N anchor and 13.63/21.44 points above 60/40; both remain below SPY.
Positive incremental SPY slopes and negative intercept point estimates are consistent with
the audit's equity-tilt explanation, without proving that tilt entirely explains the gate.
A one-factor intercept is not causal learned alpha: IEF/GLD/SHY and nonlinear/dynamic exposure
remain unmodeled. Study 2's design-after-Study-1 disclosure remains applicable.

## Hashes and validation

| Item | SHA-256 |
|---|---|
| Stitched NPZ | `3285c9250fffe15b04008f96ff3e15a6f9f990811d8be4412069f19a45f34893` |
| Released summary | `1e19e54d7a987a27156b98e7a6d170ff780735e6098b56948e0a3967373d9c69` |
| Primary receipt (canonical and archive) | `dd86df983049027f3aa397f1c4272e17a0662d30b9301c1e14f34a0ccd7de70a` |
| Original and archived BLOCKED | `5a3344262f6429fa13f0495d4fdd77784866c5422f4f336d2bb00f3d2eecf76a` |
| Release hash inventory | `bbb212e5e6272939db3a650ecbd0d861e7821ebdd2d12a2b0525a771338e07a9` |

304 fast tests passed, 54 slow deselected, 30 existing pandas warnings, 36.82 seconds. Eight
new hand/synthetic cases verify individual leak-check rejection, explicit authorization,
allocation ensembles, cross-fold costs, preserved raw evidence and schema-valid hash-bound
receipts; evaluation/finalization functions are forbidden in the synthetic publication test.
Strict mypy passes 57 files. Scoped Ruff format and lint pass. The unqualified
repository-wide gates retain the same eight unchanged full-audit formatting failures and
76 lint findings; no audit cleanup or exclusion-config change was made. Frozen tests,
source/config/data and original raw/sealed bytes remain unchanged.

Stop after commit/push. No A1a evaluation, optional forecasts, unseal or K start is authorized here.
