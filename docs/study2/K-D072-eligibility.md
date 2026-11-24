# K eligibility: EWJ rejected, EWU rejected, EWC eligible

2026-11-23, Europe/Bratislava. Diagnosis, ordered data-eligibility checks and launch preparation
only. No K training or performance evaluation was launched. The human D-072 decision is in
[evidence/K-D072-human.json](evidence/K-D072-human.json), recorded before any EWU/EWC observation
was decoded; the earlier D-072 [auto] worker-handoff entry remains separately intact.

## Corporate-action diagnosis

The acquired EWJ snapshot's actual `Stock Splits` column contains **2016-11-07, ratio 0.25**
(one new share for four old shares, a 1-for-4 reverse split). The file hash matches its
manifest's EWJ entry:
`a0d5668151c4ebdc3c1f10f6be50d727caa45098ab43891249e737d4ca84fdde`.
This is a genuine corporate-action entry in the acquired EWJ data, not a wrong-column or
ticker-mapping defect. No return or performance statistic was computed for this diagnosis.

In the original c4db684 launcher, line 55 reads `load_confirmation(root, "EWJ")`; lines 31-33
assign that frame to `aliased["SPY"]` and call the inherited verifier. This alias lets the
four-asset schema validate the replacing equity without changing its rules. The error label
SPY therefore refers to the EWJ frame, not the primary SPY snapshot. The unchanged
[validate_schema](../../src/aatc/data/verify.py#L63) reads `frame["Stock Splits"]` and rejects
any nonzero value (lines 63-64). The calendar mapping and column access are correct.

The original failure was not retried. `results/study2/K-data-check.json` remains `passed:false`,
`reason:"unexpected stock split: SPY"`, `ticker:"EWJ"`. The original EWJ unseal receipt remains
byte-identical (SHA-256 `5ce86b0c31bcd0c3f32c58511c2a0ce83c2c113bfbca20108bd2d3c9f7173255`).
Verbatim copies and the corporate-action evidence are in
[the D-072 archive](../../results/study2/eligibility/D072/archive/).

## Ordered eligibility outcomes

| Market | Outcome under the unchanged inherited checks | Corporate-action evidence |
|---|---|---|
| EWJ | Ineligible; existing failure retained, no retry | 2016-11-07, ratio 0.25, 1-for-4 reverse split |
| EWU | Ineligible; checked once after its explicit opening | 2016-11-07, ratio 0.5, 1-for-2 reverse split |
| EWC | Passed; first eligible candidate in the human-specified order | No nonzero Stock Splits row |

| Event | UTC timestamp on 2026-11-23 |
|---|---|
| Original human EWJ unseal | 12:21:52.500179 |
| EWU eligibility unseal | 12:33:51.345758 |
| EWU failed verdict | 12:33:51.528256 |
| EWC eligibility unseal, after the failed EWU verdict | 12:34:16.780264 |
| EWC passed verdict | 12:34:17.142347 |
| EWC selection/launch preparation recorded | 12:41:13.102720 |

Add one hour for Bratislava local time. Before each candidate was decoded, an exclusive,
timestamped eligibility-only receipt bound its ticker/hash to the freeze, released primary,
human instruction, original EWJ receipt and original pinned verifier. EWC could not be opened
until the EWU failure existed; an opening or verdict latches the candidate against retry.

Both new checks used the exact original c4db684 `verify_frames` function and unchanged
`verify_market`/schema/calendar/corporate-action/TR checks. Returned integrity cross-check
scalars were discarded; only pass/fail and corporate actions were retained. No market return
or performance statistics were reported or used for selection. Internal TR computations
required by the inherited integrity checks were not removed or replaced. No data repair,
split adjustment, new calendar intersection, threshold relaxation or new acquisition occurred.
All per-market receipts, verdicts, hashes and the human record are committed in
[results/study2/eligibility/D072/](../../results/study2/eligibility/D072/).

The eligibility-only substitution is a **post-freeze human amendment**, before alternative
data inspection. It is not presented as an original pre-registered universe-selection rule.
The original frozen protocol/config and tag remain untouched; the frozen inherited data
checks remain the selection criterion. Study 2's design-after-Study-1 disclosure still applies.

## Prepared K launch: EWC, not started

K is the A1a design with **sleeve C = EWC**, Linear and Transformer, seeds 0-4. Primary SPY
context/features, sleeves A/B, equal-three-sleeve anchor, lambda, selected settings, dates,
CPU float64, costs, simulator and suspicious-result gates remain identical. The plan has
154 production units (14 folds x 11) plus 11 independent first-fold reference units, total 165.
See [launch-plan.json](../../results/study2/eligibility/D072/launch-plan.json).

From this checkout on the same host, the human launch/resume command is:

```powershell
uv run python scripts/study2_launch_K.py --ticker EWC --human-launch
```

Status/stop use the same recorded ticker:

```powershell
uv run python scripts/study2_launch_K.py --ticker EWC --status
uv run python scripts/study2_launch_K.py --ticker EWC --stop
```

Wait for inactive status before shutting down. Do not use `run_study2.ps1 -Step K`, an old
EWJ command, a different ticker or a separate simultaneous instance. No additional unseal
command is needed for EWC; its explicit eligibility receipt is already recorded. These are
prepared human commands. Launch/stop were not executed. The non-launching `--help` and
read-only `--ticker EWC --status` were checked; status reports K `not-started`, done 0.

The pinned launcher **path** is preserved. Its original eligibility function remains AST-
identical to c4db684. The new explicit-ticker entry uses
[study2_K_binding.py](../../scripts/study2_K_binding.py), which supplies only two I/O bindings:
the original production planner's confirmation reader and the original fold's confirmation
frames. Frozen code names its internal confirmation slot EWJ; that slot receives the approved
EWC frame, while original SPY context stays SPY. Every unit and manifest explicitly records
actual ticker EWC, actual asset order SPY/IEF/GLD/SHY/EWC, the legacy slot and binding/selection/
launcher hashes. No numerical function is replaced. The original runner, cold fits, first-fold
barrier, worker sizing, finalizer and shared simulator run through the same code paths.

The unchanged Windows supervisor retains its process-tree control, stop/resume, idle-sleep
inhibition and one-thread RAM-based pool. Only its controller entry is bound to the explicit
ticker, and each spawned worker installs the same guarded I/O binding. Changed data, source,
ticker, receipt order or selected verdict fails closed. Frozen EWU/EWC access denial remains
unchanged outside this explicit, human-authorized D-072 path.

[selection.json](../../results/study2/eligibility/D072/selection.json) pins launcher SHA-256
`9a99399dfe39792282a557429fac21a4e300e9f234630edeae99f9f2c3dcd99e` and binding SHA-256
`915fba72cb97d39f439346d72acd19820de7c855b72676d63869591d386b4c97`.
The existing K cost projection is about 1.37 h at 10 GiB free RAM or 2.03 h at the earlier
5.17 GiB sample; the five-asset tensor sizes/model settings are unchanged. The new metadata
checks add unbenchmarked execution overhead. No new timing fit/scratch was run. Freeing RAM
can increase workers under the original 25% headroom, 1 GiB reserve, cap 11 rule; no worker
override or numerical setting was selected from market results.

## Verification and stopping point

Frozen source/config/data/gate proof passes; the original datasets, EWJ failure/receipt,
released A1a artifacts and existing tags are unchanged. The previously untracked human EWJ
receipt is archived and committed without altering its bytes. Tests cover corporate-action
arithmetic, no-retry/order guards, unchanged verifier AST, wrong ticker/data denial before
decode, primary-context preservation, numerical-function identity, per-unit actual ticker,
spawned-worker initialization and supervisor command binding without process launches.
The non-frozen live access test now follows the valid human EWJ receipt with its decoder
mocked; all original absent/forged/tampered receipt tests remain intact.

Quality gates: 312 fast tests passed, 54 slow deselected, 30 existing pandas warnings, 88.58s
(over the 60s target). Strict mypy passes for 57 source files. Scoped Ruff format/lint pass;
unqualified repository-wide Ruff retains the eight unchanged independent-audit formatting
failures and 76 lint findings, already documented under D-067. No audit repair or exclusion
configuration change was made. **K has not been launched. A1a evaluation is
still pending. Stop after commit/push; do not retry EWJ/EWU or start any training.**
