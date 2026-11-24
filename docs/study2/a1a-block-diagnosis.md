# A1a blocked-run diagnosis (D-067; results withheld)

Date: 2026-11-23, Europe/Bratislava. Diagnosis only, requested by the human after production
completed. No production relaunch, repair, retry, finalization, release, unseal or K launch.
Post-hoc diagnostic analysis; the required checks and release process were pre-committed
in D-067. This is not a primary-results release.

## Recorded cause: hard stop 4, not a synthetic-control failure

`results/study2/runs/A1a/BLOCKED.json` contains `passed:false` and the exact reason
`hard stop 4; retain all outputs, do not continue or unseal`.
Its SHA-256 is `5a3344262f6429fa13f0495d4fdd77784866c5422f4f336d2bb00f3d2eecf76a`.
The following are the **saved gate inputs**, not newly selected or recomputed performance results:

| Policy | Endpoint | Recorded placebo percentile | Frozen threshold |
|---|---|---:|---|
| MLP seed 1 | CEQ | 100.0% | strictly >99.0% |
| MLP seed 2 | CEQ | 99.8% | strictly >99.0% |
| MLP seed 3 | CEQ | 99.5% | strictly >99.0% |
| MLP seed 4 | CEQ | 100.0% | strictly >99.0% |
| MLP ensemble | CEQ | 99.8% | strictly >99.0% |
| Transformer seed 0 | CEQ | 99.2% | strictly >99.0% |
| Transformer seed 1 | CEQ | 100.0% | strictly >99.0% |
| Transformer seed 3 | CEQ | 100.0% | strictly >99.0% |
| Transformer seed 4 | CEQ | 100.0% | strictly >99.0% |
| Transformer ensemble | CEQ | 100.0% | strictly >99.0% |

Every flagged value equals the corresponding stored `placebo_percentiles` entry. No Sharpe
placebo or delta-Sharpe trigger is recorded in `suspicious`. The separate delta-Sharpe rule is
strictly >0.5 against the fresh diagnostic static; it did not set this block. No unflagged
policy performance values or primary estimates are published here.

The percentile implementation is `100 * mean(null[:, metric] <= policy_score[metric])`,
with strict flagging above 99, applied to every individual seed and ensemble except anchor
and diagnostic static. The inherited null uses 1,000 draws, seed 2026, AR(1) phi 0.9,
stationary SD 0.5, around the equal-three sleeve anchor. These are frozen configuration values.
See [production.py:111](../../src/aatc/study2/production.py#L111),
[production.py:204](../../src/aatc/study2/production.py#L204) and
[config.py:29](../../src/aatc/config.py#L29).

For A1a, [workflow.py:486](../../src/aatc/study2/workflow.py#L486) dispatches finalization to
`finish_walk`, which returns `passed:false` when `suspicious` is nonempty
([production.py:214](../../src/aatc/study2/production.py#L214)).
[runner.py:299](../../src/aatc/study2/runner.py#L299) writes that summary to BLOCKED and then
raises `RuntimeError: hard stop: aggregate control failed` at line 302. The exception wording
is generic and misleading here: **the failing aggregate is the real-data suspicious-result
summary, not D-066's corrected aggregate synthetic-control flag**. The frozen behavior is
consistent with the registered gate; the diagnostic message does not identify the gate accurately.

## Run/session and completion evidence

- Production manifest source: `27872fe1369a8bfd7578379b7b15da530c778ada`, `dirty:false`.
- One runner session, `610ad3e9ed484c77b44c2841374030b0`: start
  `2026-11-23T08:19:31.434045+00:00`, end `2026-11-23T09:19:22.221332+00:00`.
  These are 09:19:31-10:19:22 Bratislava local time. Recorded wall time 3590.797 seconds;
  `elapsed_is_lower_bound:false` for this session.
- All 294/294 units are published, individually hash-verified, and bound by BLOCKED's
  `unit_hashes`: 14 folds x (four models x five seeds + one diagnostic static), 21 per fold.
  Partial staging outputs are not completion records (`runner.records`, lines 72-82).
- `FIRST_FOLD.json`: `passed:true`, `compared_units:21`, `year:2013`.
  The first-fold barrier precedes later-fold work; the finalizer also revalidates it.
- Last progress entries: `2026-11-23T09:19:18.432071+00:00`, latest workers 3.
  There are exactly 294 progress entries for 294 unique units; no unit file's modification
  timestamp is after the recorded production-session end.
- `DONE.json`, `summary.json`, `stitched.npz` and `results/study2/primary_complete.json` are
  absent. The suspicious gate returns before primary CI/stitched publication or receipt issuance.
  All published units remain saved; no partial unit was used as complete.
- Canonical frozen gate verification passes for `A1a-calibration`, `controls-A1a-D066` and
  `controls-A1a-selected`. Both control records have `passed:true` and
  `all_unit_verdicts:true`. The source/data/gate freeze proof also passes. No control rerun was
  performed for this diagnosis.

## Why the later start does not establish a different failed control

Line 302 can only be reached after finalization. On A1a it means the same `finish_walk`
summary was false; it is not the pre-start selected-control check. That separate check is at
[production.py:41](../../src/aatc/study2/production.py#L41), and its error would be
`selected-setting controls must pass`. Its hash-verified evidence currently passes.
The D-066 synthetic aggregate is a different branch, `step.startswith("controls-")`, at
[workflow.py:534](../../src/aatc/study2/workflow.py#L534); A1a does not enter it.

With the current BLOCKED file present, an ordinary new start is rejected earlier by
[runner.py:202](../../src/aatc/study2/runner.py#L202), before creating a new runner session:
`recorded failed control/runtime stop: never repair/retry without human decision`.
The replaceable supervisor `owner.json` records a later attempt from
`2026-11-23T09:25:54.971590+00:00` to `2026-11-23T09:26:03.802502+00:00`, state `stopped`;
there is no second runner-session start or new unit publication in that interval.
The supervisor uses `stopped` for a nonzero exit; that label alone does not establish a
manual stop, crash, sleep or hardware failure.

Therefore the supplied attribution of line 302 to the later attempt cannot be confirmed from
the persisted evidence: no console traceback/stderr file is saved here. The exact line-302
text identifies the final-summary failure; the current restart path is the existing-block
latch. Neither is evidence that a new synthetic control failed. No restart was attempted
to reproduce the message, and no explanation requiring alteration of BLOCKED is assumed.

## D-067 check (a): real-data future poisoning

The trip is defined on full stitched paths, not per-fold estimates. D-071 therefore covers
**all 14 folds and both implicated models, seeds 0-4: 140 trained states**, including MLP
seed 0 and Transformer seed 2 because they contribute to the flagged ensembles.
No individual fold performance is computed to choose which folds to check.

The one-pass diagnostic changes every available numeric value after each fold's December-31
training end, across SPY/IEF/GLD/SHY, IRX and the loaded but unused VIX frame, while retaining
past bytes and calendars. It then applies exactly the production fold's loader bound and
`prepare`/`fold_masks`. Clean and poisoned x/Q/R training tensors, training dates and normalizer
mean/std are compared by dtype, shape and raw bytes. Clean reconstructed dates, OOS Q/R and
normalizers also have to match the immutable production arrays.

For each seed, the unchanged production `fit_policy` cold-fits the **poisoned training arrays**
at the exact saved seed, learning rate, decay, lambda and full epoch budget. Every state tensor
(parameters and buffers) must match the original saved production state byte-for-byte.
The original saved clean state is the baseline; no clean-policy rerun, tuning, production
finalizer, OOS prediction during these refits, or control retry is used. Hashes rather than
trained weights are included in the diagnostic evidence.

**Passed:** all 14 folds, all 140 saved trained states, and every training-array/normalizer
comparison are byte-identical. All reconstructed production inputs/dates also match. Every
named parameter and buffer was checked, not merely a scalar model checksum. Per-fold hashes,
individual verdicts and perturbation counts are preserved in the new
[diagnostic evidence](evidence/a1a-D067-diagnostics.json).

| Fold | Training rows | States byte-identical | OOS decisions timing-checked |
|---|---:|---:|---:|
| 2013 | 351 | 10/10 | 52 |
| 2014 | 403 | 10/10 | 52 |
| 2015 | 455 | 10/10 | 52 |
| 2016 | 507 | 10/10 | 52 |
| 2017 | 559 | 10/10 | 52 |
| 2018 | 611 | 10/10 | 53 |
| 2019 | 664 | 10/10 | 52 |
| 2020 | 716 | 10/10 | 52 |
| 2021 | 768 | 10/10 | 52 |
| 2022 | 820 | 10/10 | 52 |
| 2023 | 872 | 10/10 | 52 |
| 2024 | 924 | 10/10 | 53 |
| 2025 | 977 | 10/10 | 52 |
| 2026 | 1029 | 10/10 | 44 |

## D-067 check (b): causal timing

For every OOS decision, the diagnostic recomputes the full 60 x 35 feature window from raw
data truncated at that decision close, applies the same frozen fold normalizer, and requires
bit-identical inputs. Prefix computations cache only sleeve targets already constructed by
the original `sleeve_tensor` via `market.view(until=decision)`. A separate check independently
rebuilds each OOS sleeve from a fully truncated raw market, eliminating that cache assumption.
MLP uses the window's last row; Transformer uses all 60 rows. The test covers both.

It also checks that the last fitted normalizer quote and last training-label exit are no
later than the decision, that the window ends at the decision, and that execution is the
next trading open, with exit after execution. Saved production dates/targets must match the
reconstructed schedule. Source contracts: [inputs.py:182](../../src/aatc/study2/inputs.py#L182),
[normalizer.py:18](../../src/aatc/features/normalizer.py#L18),
[sequences.py:18](../../src/aatc/features/sequences.py#L18),
[daily.py:23](../../src/aatc/features/daily.py#L23),
[sleeves.py:77](../../src/aatc/strategies/sleeves.py#L77), and
[walk.py:96](../../src/aatc/study2/walk.py#L96).
Daily features use trailing operations; shadow sleeve returns use a target from a decision
strictly before the feature day. No HAR, LSTM forecast, VIX or fitted static anchor is an
A1a policy input.

The supplemental checks have passed for all 722 decisions: raw-prefix sleeves match saved
targets exactly, and all aligned IRX rates equal the last nonmissing quote known by each
decision close. IRX alignment is used by evaluation/attribution, not the learned policy.
**Passed:** all 722 per-decision 60 x 35 prefix-window comparisons and all date/execution checks
also passed, across all 14 folds. The independent raw-prefix sleeve and IRX checks likewise
cover all 722 decisions with no failures. No future input was detected by these checks.

## D-067 check (c): HAC exposure attribution

The requested diagnostic regressions are complete for every recorded tripping policy.
Primary performance results remain withheld.

The requested regression is weekly net return(policy) minus weekly net return(1/N sleeve
anchor), on a constant and SPY weekly excess total return. Replay uses the unchanged shared
simulator at 5 bp, continuous across fold boundaries; an ensemble is mean seed allocations
followed by one simulation. IRX is aligned to information known at decision close, converted
to the holding period with the registered actual-days/365 rule. SPY has zero turnover and
its holding-period total return is the sleeve-C return.

The existing hand-tested [hac_attribution](../../src/aatc/evaluation/posthoc.py#L16) computes
Newey-West/Bartlett standard errors, lag 8. Annualized intercept and its SE are 52 times
their weekly values; slope and its SE are unscaled. D-071 fixes these inherited conventions,
without choosing a lag from the observed fit. This diagnostic is descriptive, not a new
primary performance estimate or an additional confirmation endpoint.

Mean sleeve weights are arithmetic means of weekly decision targets. Comparisons with
SPY and 60/40 use the induced underlying asset weights, ordered SPY/IEF/GLD/SHY. SPY is
sleeve C; the fixed asset-level 60/40 benchmark need not have a unique A/B/C representation.

The following tables are formatted from `diagnostics.attribution` in the
[new evidence file](evidence/a1a-D067-diagnostics.json), covering 722 weeks. `mlp` and
`transformer` denote five-seed ensembles. Intercept and its HAC SE are percentage points
per year; slope and its SE are dimensionless.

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

Mean decision target weights (percent; rounding may affect displayed sums):

| Policy | A (%) | B (%) | C (%) | SPY (%) | IEF (%) | GLD (%) | SHY (%) |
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
| SPY benchmark | 0.00 | 0.00 | 100.00 | 100.00 | 0.00 | 0.00 | 0.00 |
| 60/40 benchmark | n/a | n/a | n/a | 60.00 | 40.00 | 0.00 | 0.00 |

The ensembles' mean SPY exposures exceed the 1/N anchor by 21.00 pp (MLP) and 28.81 pp
(Transformer), and exceed 60/40 by 13.63 pp and 21.44 pp respectively. Their SPY exposures
remain below buy-and-hold SPY by 26.37 pp and 18.56 pp. The evidence file preserves all four
asset-weight differences versus both benchmarks for every tripping policy, at full precision.

All reported incremental SPY slopes are positive and all intercept point estimates are
negative. This is consistent with M1's economic concern: a placebo centered on 1/N can flag
a policy that moves toward equity exposure. It does not establish that exposure alone
explains the gate, nor does it prove timing skill. This single-factor regression leaves
IEF/GLD/SHY exposure and nonlinear/dynamic exposures unmodeled; its intercept is not a causal
estimate of learned alpha. No factor specification or reporting subset was chosen from the fit.

## Diagnostic execution and integrity

The diagnostic used CPU float64, one torch thread per worker, with the existing RAM rule
(25% worker headroom, 1 GiB reserve, cap 11). The first pool had one worker because only
2,890,903,552 bytes of RAM were available. After the human requested more workers and RAM
became available, a checkpoint handoff preserved completed folds 2013-2022. The private
diagnostic coordinator and its verified child were stopped after the 2022 completion record;
the four remaining folds ran with four workers and 7,189,188,608 bytes available. No completed
fold check was repeated. This execution-only handoff did not invoke a production launcher,
retry a control, or change any numerical diagnostic function, poison seed or HAC lag.

| Diagnostic phase | UTC start | UTC end | Workers | Wall seconds |
|---|---|---|---:|---:|
| Folds 2013-2022 | 2026-11-23 09:35:12.239659 | 2026-11-23 10:41:25.913288 | 1 | >=3973.674 |
| Folds 2023-2026 and attribution | 2026-11-23 10:42:53.584787 | 2026-11-23 10:56:03.316858 | 4 | 789.719 |

Summed execution wall time is a **lower bound of 4763.393 seconds (79.39 minutes)**: phase 1
uses UTC start-to-handoff elapsed time; phase 2 uses its recorded monotonic elapsed time.
The elapsed span including the handoff gap is at least 4851.077 seconds (80.85 minutes).
Initial verification/setup and the independent timing supplement are not included. The
original production session's 3590.797 seconds is separate and unchanged.

The archived first diagnostic source has SHA-256
`a6acffb449b7741e3c95a12278ca68521f01c2033e4dd162a97070e8e8f29fa7`;
the final source is `90949bf15a2198667db49e4c09032128a8b182c9dedef1930991534673b52990`.
Both have identical numerical-function/constant digest
`4e7d514518c4885bacb5c3fa0f9ffedfa9315acf3d193948aa2b7481180f8010`.
The new evidence JSON SHA-256 is
`a8426491109c8af12c962da9bd61c746b569742b842d294a9b3264e7ee2a70d7`.
It includes original file hashes, both phase records, handoff provenance, individual state
and training-array hashes, full-precision attribution, the timing supplement, and absence checks.

After diagnostics, every original protected A1a/sealed-K byte remains unchanged. The freeze
proof still validates 72 source files, eight manifests and three gates. No production source,
configuration, protocol, lock, stored result, frozen test or existing tag was modified.
`data/study2/unseal.json` and the K run directory remain absent, as do the A1a completion
and primary-analysis receipts. Sealed observations were not decoded.

Validation: 296 fast tests passed, 54 slow deselected, 30 existing pandas deprecation warnings,
51.62 seconds. Ten new hand-case tests cover the diagnostic helpers; the reused HAC function
also has existing hand-checked tests. Strict mypy passes for 57 source files. Ruff format and
lint pass with only the unchanged `scripts/audit_claude_full` import excluded on the command
line (214 files formatted). Unqualified repository-wide Ruff still reports the same eight
audit scripts requiring formatting and 76 lint findings; those accepted independent-audit
bytes were preserved. No exclusion configuration or audit cleanup was introduced.

## Disposition

The gate is genuine hard stop 4. D-067 provides a human review/release process; it does not
relax the gate or make a release automatic. Keep all original evidence and results withheld.
K remains sealed and must not start. The human decides any release after reviewing all three
checks. This document does not issue the D-067 release label or a completion/unseal receipt.

Checks operate on the committed snapshots and their timestamp conventions; they do not
establish point-in-time vendor revision history or demonstrate forecasting skill. Study 2's
design-after-Study-1 disclosure remains applicable irrespective of these diagnostics.
