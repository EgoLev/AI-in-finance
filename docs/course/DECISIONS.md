# Decisions of the branch `egor/continue`

Numbering continues after D-095 (`docs/archive/study45/DECISIONS.md`); D-096 and D-097 follow D-100 in this file
(written in phase C, after D-100).
`main`, tag `v2.0`, `origin/course/foundation` and `origin/Matt_1.0` stay untouched backups.

**D-098 · 2026-11-27 · [human] Guard tests compare against the content at tag v1.1.** Two inherited
failures came from guards that were stricter than their purpose: `test_release_export_inventory`
(`tests/integration/test_polish_reproduction.py`) and
`test_study1_protocol_results_sources_and_tests_have_no_diff`
(`tests/study2/test_feasibility_and_preservation.py`). The v1.1 lock hashes in
`docs/release_v1_1.json` are NOT edited and no test is skipped. New rule:
- Every file that existed at v1.1 must still be byte-identical to its v1.1 content, or the change
  must be named in a decision (list below). The inventory test also checks that each lock hash still
  equals `git show v1.1:<path>`, so the lock keeps recording v1.1.
- The no-diff test rejects modified, deleted, renamed or type-changed files against `v1.1` (same path
  list as before). Files ADDED after v1.1 are allowed in general (Study 5 needs `src/aatc/study5` and
  `results/study5`); the only one so far is `tests/integration/test_final_claims.py` (`65e8e47`, D-095).
- Exception to that, human tightening of 2026-11-27: no new file may appear in the Study 1 / Study 2
  evidence directories: `results/calibration`, `results/controls`, `results/dev`, `results/final`,
  `results/study1*`, `notebooks`, `docs/presentation` (the folders of the files locked in
  `docs/release_v1_1.json`), compared with commit `561e09c` (v1.1), and `results/study2`, compared with
  commit `c8a569b` (v2.0). A documented addition must be named in a decision; the only one is
  `results/study2/primary_complete.json` (D-099). `test_a_new_file_in_an_evidence_directory_is_detected`
  proves the rule on a temporary git repository (untracked, staged and committed files).
- Files that existed at v1.1 and changed later (checked on 2026-11-27; allow-lists
  `DOCUMENTED_AFTER_V1_1` in both tests):
  - `README.md`: changed in `65e8e47` and `dc325a0` (final polish, D-095, links to `docs/FINAL.md`) and
    in the course commits `1e3a82a`, `0764a3f`, `3d436e7`, `419e9ce`, `66c804f` (teammate's rewrite,
    directed by the teammate; the commits are authored "Codex"). Phase E rewrites `README.md` again
    and must append its commit to this entry.
  - `tests/integration/test_polish_reproduction.py`: edited by the commit that records this decision
    (the inventory test described above).
- authorizes `README.md` at blob `1521d187d199e02dbfa5d9524ecb93a8db4348d0`
- authorizes `tests/integration/test_polish_reproduction.py` at blob `256ba331b95147aabec8f0d9b3e68fe92dc748f8`

**D-099 · 2026-11-27 · [auto] Study 2 seal inputs on a fresh clone.** On a clean clone four tests of
`tests/study2/test_seal.py` failed. Two causes:
(1) the primary completion receipt `results/study2/primary_complete.json` was git-ignored; it is
byte-identical to the tracked copy in `results/study2/releases/A1a-D067/`, so the ignore line was
removed and the file is tracked (`tests/study2/test_seal_fresh_clone.py` asserts both facts). It is the
documented addition of D-098.
(2) the line-ending hash in `docs/study2/freeze.json`; resolved by D-100.
- authorizes `results/study2/primary_complete.json` at blob `fd66d8e073acab03e8b37a3616cd08fab4af28a4`

**D-100 · 2026-11-27 · [human] One hash amended in `docs/study2/freeze.json` (line endings only).**
`freeze.json` stored the hash of `data/snapshot/manifest.json` taken on a CRLF working copy, while
`.gitattributes` stores and checks out LF, so `freeze_proof` raised "frozen data manifest differs" on
every fresh clone (four seal tests). Code cannot fix this: `freeze.json` lists `src/aatc/study2/seal.py`
and `pyproject.toml` among its 72 frozen sources, and `.gitattributes` must not change. The human chose
to amend the one value. Same content, only line endings differ; proof, reproducible with
`python -c "import hashlib,subprocess; b=subprocess.check_output(['git','show','253abc42725272fadc086d101b6cce03947b9515:data/snapshot/manifest.json']); print(hashlib.sha256(b).hexdigest()); print(hashlib.sha256(b.replace(b'\n', b'\r\n')).hexdigest())"`
(run in the repository; `253abc4` is the freeze commit):
- LF blob stored in git: `a33f6b9a20eb764dc9eafe281177819b87132be0382fc5e0de767a0dee745ebc` (new value);
- the same blob converted to CRLF: `8dbb8a67aa5a720f266b6457368d6204d77eb0c2ce4fad5242602bdbfbb2ea74`
  (old value, exactly the hash that was stored).
`tests/study2/test_freeze_amendment_d100.py` asserts both facts, that the blob at HEAD equals the blob at
the freeze commit, and that the current `freeze.json` equals the file at `v2.0` (`c8a569b`, sha256
`1a54b0dfb4b99232b5bc6ee360c33a42cf18f8fc0169705f8908cf5f801fbd11`) with exactly that one string replaced.
The amended file has sha256 `501b08eb024adf115ecbb3615d38f97b66251e6cdcba72b9bcc097cb25e6951b`.
Side effect, accepted: five released provenance inventories quote the sha256 of the ORIGINAL `freeze.json`
(`docs/study2/artifacts-D066.json`, `docs/study2/evidence/a1a-D067-diagnostics.json`,
`results/study2/evaluation/integrity.json`, `results/study2/releases/A1a-D067/archive/D067-diagnostics.json`,
`results/study2/releases/A1a-D067/raw-inventory.json`). They are historical records of the file the A1a run
used and are NOT edited; no test reads them (only `scripts/study2_eval/integrity.py` and
`scripts/study2_release_a1a.py` do). Re-running `integrity.py` would report that one input differs, and that
is expected. The original stays available as `git show v2.0:docs/study2/freeze.json`. No gate, threshold,
seal rule, result or other frozen hash changed. `data/snapshot/manifest.json` was re-saved as LF on the
author's machine (`git ls-files --eol` now shows `w/lf`). Open item: Codex review of this amendment and of
the D-098 guard changes, required before the Study 5 protocol freeze (HANDOVER.md).

**D-096 · 2026-11-27 · [human] The old Study 5 (deep hedging) is archived.** `docs/study5/PLAN.md`,
`PROTOCOL.md`, `data-audit-spy-vix.md` and `docs/review/codex-study5.md` moved with `git mv` to
`docs/archive/study5-deep-hedging/`; nothing was deleted and no content changed. `results/study5/estimation.json`,
`scripts/study45_data/estimate_sim_params.py` and `tests/study2/test_s45_estimation.py` stay where they are
(they belong to the archived design). `docs/final_claims.json` now reads its "30-session" claim from the archived
protocol and `docs/FINAL.md` links to the archive. The name Study 5 now refers to the new pooled-industry study
(`docs/study5/PROTOCOL.md`, `configs/study5.yaml`).

**D-097 · 2026-11-27 · [human] Local runs are allowed again on the branch `egor/continue`.** D-095 (no compute,
project frozen for presentation) applies to `main` and tag `v2.0`, which stay the frozen snapshot. On this branch
Study 5 may be implemented, tuned and run locally under its own protocol and the human-launch pattern of the
launchers. `main`, `v2.0`, `origin/course/foundation` and `origin/Matt_1.0` are never modified.

**D-101 · 2026-11-27 · [human] Study 5 pre-registered amendments.** Chosen by the human when approving the plan:
(A2) the macro series end in 2025-12, so the test ends 2025-12-31 and nothing is forward-filled beyond the
publication lag; a FRED rebuild of `tms`/`dfy` is not used; (A3) unbalanced panel: an industry is active only after
a full valid lookback, 1/N and the network use only active industries, and the active count per year is reported;
(A4) timing is close-to-close with execution on the next trading day, a deviation from Study 1 (decision at the
Friday close, trade at the Monday open) because the French data have no open prices; (A5) learning curve: "all"
means the actual number of available years in each fold for the log2 slope, and a positive slope is a reportable
result (non-stationarity), not a failure. Details: `docs/study5/PROTOCOL.md` sections 3.2, 3.3, 4 and 9.3.

**D-102 · 2026-11-27 · [human] Answers to the Study 5 protocol questions; family M added.** (O1) The runtime basis is
wall time; epoch cap 800 with early stopping, read as: the epoch count is chosen by validation early stopping among
the checkpoints up to 800 in the pre-1990 tuning and then frozen (the walk-forward fits do not stop on test data);
serial CPU time above eight hours is accepted as long as the wall time of a run stays below eight hours, and a larger
estimate must be reported to the human before launch. (O2) The static-optimal benchmark B2 (does the estimation-error
finding of Study 1 replicate with 49 assets, DeMiguel et al.) and the ETF continuity check (label "continuity check,
period previously observed") stay. (O3) The test ends 2025-12-31. (O4) The 1990-1999 pre-test uses annual refits like
the test; it is report only. CHANGE: Matthieu's ideas are not dropped but repeated on the new data as a pre-registered
secondary family M with its own Holm adjustment (turnover penalty, negative-Sharpe loss, regime conditioning from the
Goyal-Welch inputs, direct cross-sectional prediction, size/dropout ablation), each a variant of the frozen allocator
that must pass the positive and noise controls (`docs/study5/PROTOCOL.md` sections 2.1 and 6.1, `family_m` in
`configs/study5.yaml`). The allocator and forecaster are named A1 and F1 so that M1-M5 denote his variants.
Working rule for the implementation: Codex writes the code (parallel worktrees for independent modules), Claude Code
reviews every Codex task before merging, Claude writes the documents and Codex reviews them read-only; Codex is not
skipped because of the quota line; if Codex hits a real limit the task pauses and the human is told.

**D-103 · 2026-11-27 · [auto] Study 5 protocol draft 3 after Codex review round 1.** Findings applied (all in
`docs/study5/PROTOCOL.md` and `configs/study5.yaml`): the active set uses data up to the decision close only (a missing
holding return is set to 0, counted, hard stop S5-4 in the test); tuning and pre-test evaluation use only weeks whose holding
window settled by 1989-12-31 and 1999-12-31; the learning-curve bootstrap resamples within each year so that the size
pairing is kept, and H4 is defined on QLIKE against HAR of the same window; excluded models and zero-SE DM tests give
`p = 1` inside their Holm family; Freeze B has slots for all eight tasks and a deterministic tie order; the synthetic
control generator is fully specified; the original frozen simulator is reused through `aatc.study2.accounting.engine`
instead of a copy (R6); family M fidelity, data-size and attribution claims are corrected. Open for round 2: the
`STOP 3` meaning and the runtime labels are clarified, not changed.

**D-104 · 2026-11-27 · [auto] Study 5 protocol draft 4 after Codex review round 2.** Applied: the synthetic control generator is
written as equations (calendar, shocks, latent variance, hidden series, planting, inputs, split and settlement); accounting
wording (`prod(1 + r_d) - 1`, B1 without costs, the four-ETF check exempt from the 20-industry minimum, the 5-day normalisation
target, which paths trigger S5-2); run order (tuning, controls, pre-test folds, and only then 2000 or later; the launcher dry run
uses the first PRE-TEST fold 1990 in a scratch directory instead of the test fold 2000, so that no test fold is computed before
the controls and pre-test have passed; fold 2000 is first computed in the real runs; this is a deliberate deviation from the
human's step 5, made to keep R3); the measured memory per worker goes to the manifest; family M and attribution wording;
the literal-scan description and the config version. This was the second and last Codex review round of the protocol.

**D-105 · 2026-11-27 · [auto] Study 5 protocol draft 5 after the final Claude check of draft 4.** Applied: the synthetic calendar
generates `warmup_weeks + weeks + 2` weeks (the last decision needed one more day); the forecaster noise control now uses
constant volatility, a true null (an AR(1) volatility is not one, because F1 sees information that HAR does not); the draw
order, seeds, the exact definition of `z` (raw 21-day return, ddof 0, week-by-week generation), zero-variance standardisation
and the bypass of the publication lag in the controls are pinned; the pre-test becomes its own run (`pretest`) that must
complete cleanly, with the controls, before any run with test folds starts (the previous run list let the forecaster test
folds run before the allocator pre-test); S5-2 to S5-4 also apply to the pre-test; stale references are corrected. This
completes the protocol review: two Codex rounds, three Claude checks.

**D-106 · 2026-11-27 · [human] Freeze A of the Study 5 protocol.** `docs/study5/PROTOCOL.md` and `configs/study5.yaml` (config
version `5.0-freeze-a`, `frozen: true`, `training.tuned` empty) are locked in `configs/study5.lock` by `scripts/study5_lock.py
--freeze A` (SHA-256 after CRLF to LF normalisation, plus the hash of the config without the tuned block, which Freeze B must
reproduce). The human ordered the freeze after the review rounds (two Codex rounds and three Claude checks, D-103 to D-105). From
now on only `training.tuned` may change, at Freeze B, after the tuning on data up to 1989. `tests/study5/test_s5_lock.py` checks
the lock. Tuning code, controls and the dry run may be run (data up to 1989 and synthetic data only); no fold of 1990 or later is
evaluated before `controls` and `pretest` have passed.

**D-107 · 2026-11-27 · [human] Remaining Study 5 implementation by Sonnet sub-agents.** Codex reached its usage limit
(reset 2026-11-28 02:23) while writing the data pipeline (T0, which had already written all its files and 20 passing tests; Claude
reviewed and merged it). The human instructed: use Sonnet sub-agents to finish the Codex work. Work packages T5 (run wiring, tuning,
prerequisites; plus the macro-file hash check and one missing-return test), T6 (evaluation) and T7 (synthetic data and controls) are
written by Sonnet general-purpose agents in worktrees (the `implementer` agent cannot create its isolation worktree in this repository),
reviewed by Claude, and must receive a Codex review after the reset, before the real runs. Merged so far and Codex-written: T1-T4,
the guard hardening. Code written by Claude/Sonnet is disclosed in `docs/LLM_USE.md` (phase E).

**D-108 · 2026-11-28 · [auto] Study 5 implementation finished with Codex after its reset; two Codex review rounds.** After the quota reset
(2026-11-28) the unfinished Sonnet drafts T5 (run wiring, tuning, prerequisites), T6 (evaluation) and T7 (synthetic data, controls) were
completed by Codex tasks (Terra, in parallel worktrees) and each was reviewed by an independent Claude reviewer. Codex Sol then reviewed
the data pipeline (T0), and twice the merged T5 to T7. Round 1 found five blockers (S5-4 compared with the minimum of 20 active industries
instead of 49; no pretest S5-2 gate in the launcher; tuning built post-1989 outcomes; `controls` not registered in a fresh process;
resume and reports accepting stale artifacts), all fixed. Round 2 found one more blocker in normal use (the ETF continuity check failed
because the ETF snapshot is longer than the French market file) plus launcher details, all fixed (exit code of a failed pretest receipt,
`--first-fold-only` only for `pretest`, pretest report built for its own phase, receipt bound to the input hashes, M4 prevalence benchmark from
training labels, atomic table writes). The remaining round-2 findings are KNOWN LIMITATIONS, not fixed because they need deliberate
tampering (inputs and manifests changed together; a verdict published through a custom-config factory carrying the canonical hashes; a
second supervisor overwriting `owner.json`; the parquet files being decoded in full before the phase cutoff is applied). Because round 2
found a second finding of the same kind as round 1 (binding of artifacts to their inputs), the review stopped here as the rules require;
the simpler approach proposed to the human is to treat `configs/study5.lock` plus the clean git tree check of the launcher as the only
provenance guarantee and to delete `results/study5/runs/<run>/` and rerun when any input changes.

**D-109 · 2026-11-28 · [human] Epoch-boundary rule for the Study 5 tuning, fixed BEFORE the diagnosis numbers were looked at.** The
`tuning` run finished (216/216 units, 2894 s wall with 9 workers). The selection hit the largest epoch checkpoint (800) for A1, M1, M2, M4
and M5b (script printout of `scripts/study5_freeze_b.py`, which shows recipes and boundary flags only; no validation loss was inspected
before this entry). Freeze B is not applied until the rule below has been run. Data: tuning data up to 1989 only (inner training <= 1979,
validation weeks of 1980-1989); nothing from 1990 on is touched.
Diagnosis (for A1, M1, M2, M4, M5b; script `scripts/study5_boundary_diagnosis.py`): for the selected `(lr, weight_decay)` of the task the
training is repeated for the tuning seeds 0-2 and the validation loss (minus CEQ of exact-cost net returns) is recomputed at epochs
0 (the 1/N start), 50, 100, 200, 400 and 800, together with the mean L1 distance of the weekly weights from 1/N over the active
industries (epochs 0, 400, 800). `improvement` = mean over seeds of (loss at 400 - loss at 800), positive = 800 is better. `SE` = the
standard deviation of the same quantity over 5000 stationary-bootstrap draws of the validation weeks (mean block 8 weeks, seed 12345,
the same draws for both checkpoints and all seeds). The reproduced losses must equal the stored tuning values (rtol 1e-9), otherwise the
diagnosis is void.
Rule (applied to each of the five tasks, no discretion): if `improvement / SE < 1` the 800 boundary is a plateau and 800 is frozen as it
is. If `improvement / SE >= 1` the epoch grid of that task (only) is extended by a 1600 checkpoint on the same `lr x weight_decay` grid
(<= 1989 data, tuning seeds 0-2), the extra units are run, and the recipe is selected again with the unchanged tie order. There is no
further extension: if 1600 is again the best checkpoint it is frozen as 1600 and documented as a known limitation (the model may be
undertrained). F1 (best at 50, the lowest checkpoint) and M3, M5a (interior) are not touched by this rule.
Provenance (accepted simplification, D-108): every unit records `git_sha` and the hash of `configs/study5.lock`; a launcher resume
REFUSES (does not skip) if any finished unit of the run carries a different commit or lock hash, or none, and tells the human to delete
`results/study5/runs/<run>/`. The finished `tuning` run (produced before this rule, units carry no stamp) is used read-only for Freeze B and
is never resumed. Consequence for the human: do not commit or switch branches while a long run is in progress.
Protocol and lock are amended (Freeze A amendment) once, after the diagnosis, before Freeze B; see the entry that follows.

**D-110 · 2026-11-28 · [auto] Result of the D-109 boundary rule; Freeze A amended; `tuning_ext`.** Diagnosis (tuning data <= 1989, the selected recipe
retrained with seeds 0-2, reproduced the stored losses to 1e-9; `results/study5/diagnostics/boundary/boundary.json`): ratio of the 400-to-800 improvement to its
bootstrap SE: A1 0.36, M4 0.79, M5b 0.91 (plateau, 800 frozen), M1 1.67 and M2 1.03 (extend). M2 is a marginal case (its loss is also not monotone in
the epochs) and the rule was applied literally. A1, M1, M2 and M5b end at a nearly concentrated portfolio (L1 distance from 1/N 1.76 to 1.93, maximum about 1.96);
M4 stays at 1/N (0.03). Applied: `training.epochs_extension: 1600`, `training.extension_tasks: [M1, M2]`, PROTOCOL sections 7, 8, 8.1, 12, 14; new run `tuning_ext`
(54 units, 1600 epochs from scratch on the same grid; the first five checkpoints must reproduce `tuning` or Freeze B refuses); `scripts/study5_freeze_b.py` selects M1
and M2 from it. The lock was renewed as an amendment of Freeze A (`scripts/study5_lock.py --freeze A` again; the superseded hashes are kept under `amendments`; impossible after
Freeze B). Provenance (D-109, item 4): every unit records `git_sha` and `lock_sha256`; a resume refuses on any mismatch or missing stamp and names the folder to delete;
tests in `tests/study5/test_s5_provenance.py`. Known consequences, not fixed: any commit changes `HEAD` and so refuses a resume (the human must not commit or switch
branch while a run is in progress; use `--scratch` for the dry run, because `--first-fold-only` without it writes into the real run folder and a later commit would refuse that
folder); a dirty tree is not compared on resume (the launcher requires a clean tree at start). The calibration of the wall times on the real tuning run is in
`docs/study5/RUNTIME.md` (real parallel speed-up 3.2, not 5.6 to 6.6).

**D-111 · 2026-11-28 · [human] Shrinkage penalty rho for A1 (second Freeze A amendment); concentration diagnostic. Fixed BEFORE the diagnostic numbers were produced.**
Trigger: the D-110 table shows A1, M1, M2 and M5b ending at an L1 distance of 1.76-1.93 from 1/N (maximum about 1.96): near-concentrated portfolios. The original
Q3 design had an explicit shrinkage penalty; zero initialisation fixes only the start. The human ordered `tuning_ext` NOT to be run as planned in D-110 and asked for
(a) a diagnostic and (b) rho in the A1 tuning, with this entry written first.
Rule (A1 only; family M, B2, F1 and the controls are unchanged): training loss of A1 = `mean_variance_loss + rho * mean_t sum_i m_ti (a_ti - 1/N_t)^2`, where `m` is the
active mask, `N_t` the number of active industries of week `t` and `a` the weekly weights (same units as the loss: weekly returns, so the penalty is of order
`rho * 0.95` for a one-industry portfolio). `training.rho_grid = [0.0, 0.001, 0.01, 0.1]`; `rho = 0` is the existing `tuning` run (bit-identical code path, no penalty term).
The A1 tuning grid becomes rho x lr x weight decay x epochs {50..800} x seeds 0-2. The validation value used for selection is the same as before (minus CEQ of exact-cost net
returns on the 1980-1989 validation weeks, the penalty is NOT part of it), so rho = 0 can win. Selection: smallest mean validation loss over seeds; ties: fewer epochs, then
smaller rho, then smaller lr, then smaller weight decay. `training.tuned.A1` gets a fourth field `rho`; the other tuned slots do not. The new A1 units (rho > 0: 3 x 9 x 3 = 81)
use the 800-epoch grid with NO extension: if the best checkpoint is 800 it is frozen and documented (D-109 applied to the first tuning only). B2 (static optimum) uses the
A1 slot's lr, weight decay and epochs but never a penalty. The controls keep their fixed recipe without rho (conservative for the noise control, a limitation for the positive one).
One run, `tuning_ext`, now holds both extra sets: M1 and M2 to 1600 epochs (54 units, D-110) and the A1 rho units (81); wall about 0.65 h with 9 workers (RUNTIME.md).
Diagnostic (A1 at the selected rho = 0 recipe, tuning data <= 1989, seeds 0-2 retrained, nothing from 1990 on; script `scripts/study5_concentration_diagnosis.py`): which industries
hold the weight; top-1 and top-3 weight share per week and per year, and whether the top industry is static or changes; weekly turnover; validation Sharpe, CEQ, maximum
drawdown of A1 (seed ensemble and per seed) against 1/N, with the paired block-bootstrap SE (mean block 8, 5000 draws, seed 12345) of the CEQ difference; scale of the
logits and effective number of industries. Bug checks: (1) real-data future-poisoning on the tuning panel: for several decision dates, everything after the decision day in the
three input frames is replaced (random or NaN) and every decision input of rows up to that date must be bit-identical; (2) the standardised training inputs have mean 0 and
standard deviation 1 to 1e-9 per column and are finite, and the validation inputs are finite; (3) weights are non-negative, sum to 1 and are zero on inactive industries;
(4) CEQ, turnover and drawdown recomputed independently in NumPy from the weights and holding returns equal the simulator's values to 1e-9; (5) at epoch 0 the weights equal
1/N exactly (already seen: L1 = 0). A BUG is a failure of (1)-(5). If a bug is found, no further run is started and the human is told first. High concentration, a large CEQ gain
or a static bet are findings to report, not bugs.

**D-112 · 2026-11-28 · [auto] Result of the D-111 concentration diagnostic: no bug; saturated, time-varying, high-turnover A1.** Script
`scripts/study5_concentration_diagnosis.py`, output `results/study5/diagnostics/concentration/` (tuning data <= 1989, A1 at the selected recipe lr 0.003,
weight decay 0.001, 800 epochs, seeds 0-2, 520 validation weeks). Bug checks (D-111 criteria 1-5 plus contemporaneity): all PASS (real-data future poisoning
bit-identical at five cutoffs, standardisation, weights valid, independent NumPy accounting equals the simulator to 1e-9, epoch 0 equals 1/N, no input
correlates above 0.5 with the same week's holding return). Findings (not bugs): the logits saturate (about +/-28, std 8-11, so the softmax puts more than 0.99 on
one industry in more than half of the weeks); per seed the largest weight exceeds 0.9 in 70-75 % of the weeks (ensemble of the three seeds: 28 %, mean top-1 share 0.68,
top-3 share 0.94, effective number of industries 2.3). It is a time-varying bet, not a static one (44 different top industries in 520 weeks; the modal one, Gold,
leads in 9-10 % of the weeks; the average weights tilt to Gold, Smoke, Fun, Soda, Software, Beer, i.e. no single industry) with weekly turnover 1.55 (median 1.75,
90th percentile 2.0 = full rotation). Validation net of 5 bp: CEQ 0.236 (seeds 0.176, 0.290, 0.225) against 0.157 for 1/N, difference 0.079 with paired bootstrap
SE 0.056 (ratio 1.42, not significant at two SE), Sharpe 0.68 against 0.48, maximum drawdown 0.41 against 0.34. The seed-to-seed spread of the CEQ is as large as
the gap to 1/N. Reading: the unpenalised pooled network sharpens to winner-take-all on the training weeks, which the rho grid of D-111 is designed to test; whether it helps is decided by the
validation rule only. The runs of D-111 (`tuning_ext`, 135 units) are the next step; nothing was changed in the rule after seeing these numbers.

**D-113 · 2026-11-28 · [human] Third Freeze A amendment: the rho grid is set from the training-loss scale (rule fixed BEFORE the measurement).** The human pointed out that with the
scale of D-111 (penalty about 0.95 * rho for a one-industry portfolio, loss in weekly-return units with typical weekly means of 0.002-0.005) rho = 0.001 is already strong, 0.01 is about
1/N and 0.1 is wasted. Measurement (`scripts/study5_rho_scale.py`, inner TRAINING weeks only, data <= 1979; no validation number is read): for A1 at the selected rho = 0 recipe
(lr 0.003, weight decay 0.001, 800 epochs, seeds 0-2) the training objective `L = mean_variance_loss` of the exact simulated net returns (smoothing as in training) of the fitted
weights and of 1/N over the active industries, the mean penalty `P = mean_t sum_i m (a - 1/N_t)^2` of the fit, and `rho0 = (L(1/N) - L(A1 fit)) / P` (seed mean), the rho at which the
penalised training loss of the fit equals that of 1/N. Rule for the grid: `training.rho_grid` = 0 plus every value of the 1-3 sequence (1e-k, 3e-k) that lies in `[0.1 * rho0, 10 * rho0]`
(log-spaced at half-decade steps, up to the unit's rounding). Selection rule, tie-breaks, the unpenalised validation loss, the 800-epoch grid and everything else of D-111 are unchanged.
`tuning_ext` is rebuilt with the new grid (the M1/M2 1600-epoch units are unchanged); it has not been run, so no unit is discarded.

**D-114 · 2026-11-28 · [auto] Result of D-113: rho scale measured on the training weeks; grid set.** `scripts/study5_rho_scale.py` (inner training weeks of 1927-1979 only, no
validation week evaluated; output `results/study5/diagnostics/rho_scale/`): A1 at the rho = 0 recipe, seeds 0-2, 800 epochs: training loss of 1/N -0.00174, of the fit -0.01177,
gap 0.0100 (the fit earns 1.3 % per week in sample, about 68 % a year: it is heavily overfitted), mean penalty of the fit P = 0.848, `rho0` = gap / P = 0.0118 (seeds 0.0123, 0.0116, 0.0116;
along the trajectory 0.0066 at 100, 0.0066 at 200, 0.0095 at 400 epochs). The D-111 note compared the penalty with the typical weekly mean of 0.002-0.005; the fit's in-sample gain is
about three times larger, so the break-even is rho of about 0.01, not 0.001, and 0.1 (8.5 x rho0) is inside the range, not wasted. By the D-113 rule the range 0.1-10 x rho0 is
0.00118-0.118. The 1-3 sequence gives 0.003, 0.01, 0.03, 0.1; 0.001 is 0.085 x rho0 (and 0.15 x the 100-epoch break-even), which the "up to rounding" of the rule and the
spread of rho0 along the trajectory include, so it stays. `training.rho_grid` = [0, 0.001, 0.003, 0.01, 0.03, 0.1]; 1e-4 and 3e-4 (0.01-0.03 x rho0, a penalty below 3 % of the
gain) are not informative and are left out. This is the third Freeze A amendment (the lock keeps the superseded hashes). `tuning_ext` = 54 M1/M2 units (1600 epochs) + 135 A1 rho units
(5 x 9 x 3, 800 epochs) = 189 units; wall about 0.83 h with 9 workers (7.5 worker-hours, RUNTIME.md). Selection rule, tie-breaks and the unpenalised validation loss are unchanged.

**D-115 · 2026-11-28 · [human] Fourth Freeze A amendment: secondary arm A1-S (fixed rho = 0.01), decided after inspecting `tuning_ext` and `rho_table.json` (data <= 1989 only; pre-test and test unopened).**
*Provenance correction (2026-11-28, D-118):* an independent audit noted that `rho_table.json` was generated at 13:06 local time (after `tuning_ext` finished at 12:37), roughly ten minutes before commit `01349d7` recorded D-115; the original text overclaimed that the choice of `rho = 0.01` was made independently of the validation ranking. In fact, A1-S was decided after inspecting both `tuning_ext` and `rho_table.json` on tuning data `<= 1989` only (no pre-test 1990-1999 or test 2000-2025 data was read). While `rho = 0.01` coincides with the training-data break-even `rho0 = 0.0118` (D-113, D-114) rounded to the grid, it is also the row of `rho_table.json` with the highest validation ratio against 1/N (1.8 SE, L1 1.20), so A1-S is labelled as a post-`tuning_ext` / post-`rho_table` secondary arm chosen on data `<= 1989`, never on pre-test or test data.
After `tuning_ext` the selection rule keeps rho = 0 for the primary A1 (validation loss -0.2302; every rho > 0 is worse). The human confirmed: no override of the rule, M1 and M2 frozen at 1600 epochs as a known
limitation (D-109), F1 at 50 epochs (zero-init equals HAR). In addition the human added A1-S: the A1 model with the fixed penalty rho = 0.01 and the fixed recipe lr 0.01, weight decay 0.0001, 100 epochs
(`training.a1s`, outside `training.tuned`, hash-locked by this amendment; lr/wd/epochs are the best row within `rho = 0.01` in `tuning_ext`, data `<= 1989`). Hypotheses (secondary family S, own Holm over two, primary H1-H3 and their numbers untouched): HS1 `CEQ(A1-S) - CEQ(B0) > 0`; HS2 `CEQ(A1-S) - CEQ(A1) > 0` (one-sided, same paired bootstrap as H1;
direction of HS2 chosen as for the family M contrasts: the variant better than A1). A1-S gets the same controls as A1; failing one excludes it, never a hard stop (S5-1 unchanged). S5-2 also applies to it. Pre-test and
walk-forward train it for every fold and seed. Known limitation: A1-S answers an observed property of A1 on tuning data (near-concentrated portfolios, D-112, and the `rho_table.json` diagnostics on data `<= 1989`), never on pre-test or test data; its validation loss is worse than A1's.

**D-116 · 2026-11-28 · [auto] Rho table at the selected recipe per rho (tuning data <= 1989, 520 validation weeks, seeds 0-2).** `scripts/study5_rho_table.py`, output `results/study5/diagnostics/rho_table/rho_table.json`;
the retrained losses reproduce the stored `tuning`/`tuning_ext` values to 3e-17. `loss` = mean validation `-CEQ` (net of 5 bp, unpenalised); `D vs 1/N` and `D vs rho 0` = mean over seeds of loss(rho) minus loss(reference) (negative = better than the reference), SE =
standard deviation over 5,000 stationary-bootstrap draws of the validation weeks (mean block 8, seed 12345), paired; L1 = mean weekly L1 distance of the seed ensemble members from 1/N (maximum about 1.96).

| rho | lr / wd / epochs | loss | D vs 1/N (SE) | D vs rho 0 (SE) | L1 from 1/N |
|---:|---|---:|---:|---:|---:|
| 0 (selected, A1) | 0.003 / 0.001 / 800 | -0.2302 | -0.0735 (0.0555) | 0 | 1.842 |
| 0.001 | 0.003 / 0.001 / 400 | -0.2007 | -0.0439 (0.0410) | +0.0296 (0.0350) | 1.774 |
| 0.003 | 0.003 / 0 / 800 | -0.1964 | -0.0396 (0.0415) | +0.0339 (0.0469) | 1.762 |
| 0.01 (A1-S) | 0.01 / 0.0001 / 100 | -0.1855 | -0.0287 (0.0163) | +0.0448 (0.0521) | 1.196 |
| 0.03 | 0.01 / 0.001 / 400 | -0.1877 | -0.0310 (0.0245) | +0.0425 (0.0544) | 1.284 |
| 0.1 | 0.01 / 0.001 / 800 | -0.1757 | -0.0190 (0.0160) | +0.0545 (0.0569) | 0.617 |

Readings (not rules): no rho differs from rho = 0 by more than one SE (ratios 0.7-1.0), and the selected A1 beats 1/N on validation by 1.3 SE only, so the ranking is a weak preference, not evidence; shrinkage lowers concentration
monotonically in the large (L1 1.84 to 0.62) but at the price of validation CEQ; A1-S (rho 0.01) is the least noisy against 1/N (1.8 SE) with L1 1.20. All of this is tuning data and changes nothing in the freeze.

**D-117 · 2026-11-28 · [human] Freeze B written (`scripts/study5_freeze_b.py --apply`) after the human confirmed the selection rule.** `training.tuned` (data <= 1989, mean validation loss over seeds 0-2): A1 lr 0.003, wd 0.001, 800 epochs,
rho 0 (rho > 0 is worse for every value, D-116; no override); F1 lr 0.001, wd 0.001, 50 epochs (zero-init equals HAR); M1 and M2 lr 0.001, wd 0.001, 1600 epochs (frozen at the extension checkpoint, known limitation per D-109, no
further extension); M3 lr 0.003, wd 0.001, 200; M4 lr 0.003, wd 0, 800; M5a lr 0.01, wd 0.001, 400; M5b lr 0.01, wd 0, 800. Boundary flags (best checkpoint at the largest epoch of the task): A1, M1, M2, M4, M5b. The A1-S recipe
(`training.a1s`) was locked one step earlier by amendment 4 (D-115) and equals the rho = 0.01 row of D-116. The Freeze B lock record keeps the Freeze A hashes (`freeze_a`) but the lock script does not carry the older `amendments`
list over (it stays in the git history of `configs/study5.lock`).

**D-118 · 2026-11-28 · [human] Documented post-Freeze-B amendment: oracle-calibrated allocator positive control (`planted_ic = 0.10`), uniform Freeze B recipes in controls, D-115 provenance correction, and audit fixes (pre-test 1990-1999 and test 2000-2025 unopened).**
Context: after Freeze B (`9b9db87`), the first `controls` run (360 units, synthetic data only) passed noise controls for all 9 tasks, but failed the positive control for 7 of 8 allocators (A1 30%, A1-S 60%, M1 25%, M2 70%, M3 30%, M5a 35%, M5b 40%; only F1 100% and M4 95% passed). An independent red-team audit established via synthetic-only oracle simulations (`scripts/study5_oracle_power.py`, evidence committed in `docs/study5/oracle-power-D118.json`) that the allocator positive control was mathematically under-powered at `planted_ic = 0.05`: over 100 synthetic replicates (520 test weeks, 20 assets, 5 bp cost, `lambda = 0.5`, paired stationary bootstrap `B = 5000`, mean block 8), the exact CEQ-simplex oracle knowing the true planted signal passes `p < 0.05` in only 56.0% of replicates (60.0% on the exact 20 control seeds 100..119), giving `P(Binom(20, 0.56) >= 16) = 2.3%` against the required 80% (16/20) bar. Oracle pass rates across the synthetic sweep: `IC = 0.05 -> 56.0%` (20-seed: 60.0%, `P(>=16/20) = 2.3%`), `IC = 0.08 -> 95.0%` (95.0%, `99.7%`), `IC = 0.10 -> 99.0%` (100.0%, `100.0%`), `IC = 0.12 -> 100.0%` (100.0%, `100.0%`). Decisions approved by the project owner (pre-test and test remain strictly unopened):
1. **Oracle-calibrated signal strength (`C1`):** set `controls.generator.planted_ic = 0.10`, calibrated strictly on the oracle (not on any neural network). No other control parameter changes (replicates = 20, assets = 20, train/test = 1040/520 weeks, cost = 5 bp, `lambda = 0.5`, bootstrap, pass fraction = 0.80, noise criteria, forecaster control).
2. **Uniform Freeze B recipes in controls (`M2`):** remove the 200-epoch proxy (`controls.recipe`) and the `A1S` special case; every task in `controls` uses its actual frozen Freeze B recipe (`recipe_for(config, task)`, seeds `controls.seeds = [0, 1, 2, 3, 4]`), and `controls` now requires Freeze B. If a model fails the rerun because its frozen recipe overfits on synthetic data, the exclusion stands. **No further changes to controls are permitted after this rerun.**
3. **Provenance and schema (`M1`, `M4`):** correct D-115 provenance above and in `PROTOCOL.md §2.2`; add `inference.holm_family_s` and `A1S` in `controls.variants` directly to `configs/study5.yaml`; bump `version: "5.0-freeze-b-d118"`; renew `configs/study5.lock` via `scripts/study5_lock.py --amend-b --decision D-118` preserving the Freeze A anchor, all 6 historical lock states (`bdfc0fe`..`9b9db87`), and proving `training.tuned` and `training.a1s` are unchanged from Freeze B (`9b9db87`).
4. **Engineering fixes (`M3`, `M5`, `M6`, `m1`, `m5`, `m6`, `m7`):** enrich immutable run `manifest.json` (`lock_sha256`, `peak_bytes`, `packages`), record per-session wall time/RSS/workers in `end.json` and aggregate `completion.json`, enforce clean git tree for non-scratch runs; keep `B2` as a descriptive benchmark regardless of `A1` exclusion and stop clipping ETF continuity prices at Dec 31 so the final Dec week settling in Jan is retained; delete stale `results/study5/runs/controls/` and stray `results/study5/runs/pretest/launcher.lock`; switch `_macro_at` to exact lagged month `M - k_v` with no forward-fill; reject empty or non-finite bootstrap draws in `percentile_p_le`/`percentile_p_ge`; protect `owner.json` with `supervisor.lock` and allow `status`/`stop` before upstream gates; pin `OMP/OPENBLAS/MKL/NUMEXPR/VECLIB` thread counts to `1`.

**D-119 · 2026-11-28 · [human] Pre-registered secondary classical ML family L (Ridge L1, HistGradientBoosting L2, RandomForest L3) with isolated environment and independent Freeze L-A / L-B lock (pre-test 1990-1999 and test 2000-2025 unopened).**
Motivation: complete the course model-complexity ladder (Gu, Kelly & Xiu 2020: `1/N -> Market -> Static -> Ridge -> Boosted Trees -> Random Forest -> Pooled MLP`) before any pre-test or test fold is opened.
1. **Isolated environment (`Option 1`, zero touch to `docs/study2/freeze.json`):** added `environments/study5-family-l/pyproject.toml` + `uv.lock` with `scikit-learn` and `constraint-dependencies` pinning every shared package to the exact version in root `uv.lock` (verified by `tests/study5/test_s5_family_l_env.py` and bit-for-bit reproduction of one `tuning` unit and one `controls` unit). Root `pyproject.toml`, `uv.lock` and `docs/study2/freeze.json` are untouched.
2. **Independent config, protocol and lock:** Family L lives in `configs/study5_family_l.yaml`, `docs/study5/PROTOCOL_FAMILY_L.md` and `configs/study5_family_l.lock` (Freeze L-A before `tuning_l`, Freeze L-B after, via `scripts/study5_family_l_lock.py` and `scripts/study5_freeze_l.py`). Core `configs/study5.yaml`, `docs/study5/PROTOCOL.md`, `configs/study5.lock`, all Freeze B recipes, and the D-118 `controls` verdict remain completely untouched and valid without rerunning `controls`.
3. **Fixed predict-then-allocate rule and grids:** L1 (`Ridge`, `alpha = alpha_per_obs * n_obs`, 5 alphas, seed 0), L2 (`HistGradientBoostingRegressor`, 3x2x2 grid, seeds 0-2 tune / 0-4 ens), L3 (`RandomForestRegressor`, 3x2 grid, seeds 0-2 tune / 0-4 ens). Fixed rank-to-`[-0.5, 0.5]` tilt around `1/N` with `tilt_strength = 4.0` + Euclidean simplex projection (`kappa = 5` bp), never tuned. Stated limitation: L uses a fixed, bounded predict-then-allocate tilt while A1 learns weights end-to-end, so A1-vs-L contrasts mix model class and allocation rule.
4. **Runs and inference:** `tuning_l` (59 units, data `<= 1989`), `controls_l` (120 units, synthetic `planted_ic = 0.10`, frozen L-B recipes, own `verdict.json` + `verdict_meta.json`), surviving L models added to `pretest` and `walkforward` (`excluded = excluded_core | excluded_l`; L exclusions never trigger `S5-1`). Six secondary one-sided hypotheses (`HL1_B0`, `HL2_B0`, `HL3_B0`, `HA1_L1`, `HA1_L2`, `HA1_L3`) with their own Holm adjustment (`holm_family_l`), plus `ladder_summary` in evaluation tables. Primary H1-H3, Family M and Family S remain identical.

**D-120 · 2026-11-28 · [human] Correction to the D-118 positive-control justification (outside locked core files; no change to `planted_ic`, `oracle-power-D118.json`, or `configs/study5.lock`).**
An independent Codex review pointed out that `exact_ceq_simplex` in `docs/study5/oracle-power-D118.json` is a single-period, cost-ignoring CEQ surrogate and is **not** an upper bound on net-of-cost multi-period test power: in the very same saved evidence file, the diversified rank policy `softmax_4_rank21d` already passes 98.0% of 100 replicates (95.0%, 19/20, on the exact 20 control seeds; `mean_l1 = 0.865`, `mean_turnover = 0.524`, `sd_delta_ceq = 0.0124`) at `planted_ic = 0.05`. Therefore the original control was achievable by a diversified policy. Concentration and turnover are a possible explanation of the neural allocator failures, not an established cause: the saved comparison does not isolate that mechanism in learned models. M2 trains on negative Sharpe; the other allocator objectives use CEQ with their registered modifications. The `mean_l1 ~ 1.83` statistic belongs to the `exact_ceq_simplex` surrogate oracle, not to all failed allocators or the Family L Ridge model.
Raising `planted_ic` to `0.10` in D-118 is disclosed honestly in `docs/study5/D-118-correction.md` (and must be cited prominently in `RESULTS.md` and `PROTOCOL_FAMILY_L.md`) as an **owner-approved post-failure amendment** applied before any pre-test or test data was opened. Core locked files (`configs/study5.yaml`, `docs/study5/PROTOCOL.md`, `configs/study5.lock`) and `oracle-power-D118.json` are not modified. **No further recalibration of controls is permitted.**

**D-121 · 2026-11-29 · [auto] Audit-fix branch `egor/audit-fixes`: hermetic tests, evaluation provenance, evaluation bundle, post-hoc analyses.** Three independent audits of Study 5 (Codex, Claude Code, Gemini) found no leakage and no post-test change; the findings concern interpretation, disclosure and reproducibility. This branch changes code and adds post-hoc material only. No training, tuning, controls, pre-test or test run is made, no locked file or registered result (`results/study5/final/` tables other than `tables_manifest.json`) changes, and everything new in `results/study5/posthoc/` is labelled post-hoc, exploratory, unadjusted. Test infrastructure: `tests/study5/conftest.py` gives every Study 5 test a deterministic free-RAM probe (the production reserve and memory-gate tests are unchanged), and `tests/conftest.py`, a file that existed at v1.1, shortens its temporary directory names with a stable digest so Windows clones with long paths pass; the change is limited to the name computation.
Evaluation: `run_evaluation` validates every consumed run before evaluating; the pre-test subperiod table (mislabelled 2000-2012) is omitted; `tables_manifest.json` carries sha256 of every table and the source-run provenance (the only change in `results/study5/final/`). `results/study5/bundle/` (18.4 MB, hashed) lets a clean clone reproduce `results/study5/final*` byte for byte without training (`python -m aatc.study5 bundle-evaluate`). `results/study5/posthoc/` holds post-hoc, exploratory, unadjusted analyses (`scripts/study5_posthoc.py`); three of them re-compute closed-form or training-data-only versions of existing estimators (HAR OLS, Ridge, static B2 on fold-2000 training rows) and are flagged `requires_refit`.
- authorizes `tests/conftest.py` at blob `3e05a518b9af97cbe5a3de741b895882c55809ff`

**D-122 · 2026-11-29 · [human] Text audit implementation and precise post-hoc H2 columns.**
The owner authorizes the text/disclosure work after the completed code/post-hoc commits
`4241202` through `1c3b695`. H2's generic precision CI columns must describe its QLIKE
estimand; the existing log-variance R-squared interval gets explicit separate columns.
`scripts/study5_posthoc.py --refresh-precision` deterministically migrates the saved export
and its digest without any fit or new calculation. The normal generator emits that same
schema. Earlier post-hoc HAR, Ridge and B2 training-only refits remain disclosed as historical
diagnostics, not new fits authorized in this text session. No locked design, recipe,
registered result, bundle, research run or original numerical evidence is changed.

**D-123 · 2026-11-29 · [human] Current report, disclosure and owner-requested diagnostic reproduction.**
The owner authorizes the text audit on `egor/audit-fixes`: refresh Study 5 interpretation,
runtime and historical-plan notes; archive FINAL v2.0 unchanged; publish a current summary,
chronology and project-wide LLM declaration; update README/START_HERE/HANDOVER; and correct
only notebook 02's opening markdown instructions/disclosure. This documents the decision
to change existing v1.1 entry points and the exact guard pins below, without altering
the release inventory, locked LLM declaration, frozen pipeline/tests, recipes or
registered results. New claims coverage preserves archive coverage and adds Study 5.

In a follow-up, the owner explicitly authorizes deterministic reproduction of the
external Gemini audit's HAR-floor, missing-RV and F1-ensemble diagnostics. This is a
narrow exception to the initial no-new-fits instruction: HAR OLS sensitivity fits
use only embargoed fold-2000 training rows; test rows are counted/scored only.
No neural training, estimator tuning, controls, test-period fitting or new performance
selection is authorized or performed. New exports are post-hoc/exploratory/unadjusted
in `results/study5/posthoc/`, with hashes, declared refit scope and regression tests.
External numbers are comparison targets, not repository evidence; reproduced values
take precedence. Nothing replaces a registered result or modifies the bundle.

README's exact revised blob is approved below. Its preservation guard is updated
only to pin that decision/blob, and the outer preservation test pins that exact
guard revision; checks still reject all other unapproved changes. Human team names,
verification and incomplete model attributions remain explicit placeholders.
- authorizes `README.md` at blob `78da41bc7b99225b7bec9626da2c05a1c1b7d064`
- authorizes `tests/integration/test_polish_reproduction.py` at blob `f56ca2dd92d12022e3287af95a8974445a2233c2`

**D-124 · 2026-11-29 · [human] Release engineering (`v3.0` release candidate on `egor/audit-fixes`): cleanup inventory, industry-standard docs, Study 5 docstrings, GitHub Actions CI, and updated `README.md` guard pins.**
Prepares the repository for final submission without altering any locked protocol, config, lock, recipe, Study 1/2 evidence directory, or registered Study 5 table/bundle:
1. Tracked-file inventory and hygiene report written to `docs/maintenance/release-cleanup.md`; removed empty `docs/plans/.gitkeep`; archived `setup.ps1` to `docs/archive/study1-kit/setup.ps1`, full `AGENTS.md` to `docs/governance/AGENTS.md` (keeping a root pointer), and historical `HANDOVER.md` logs to `docs/history/HANDOVER_LOG.md`; hardened `.gitignore`; fixed 6 relative links in `docs/study2/history/STAGE1_HANDOVER.md`.
2. Added missing public docstrings across `src/aatc/study5/` and usage headers on non-frozen Study 5 scripts (zero behavior change).
3. Published `docs/INDEX.md`, `docs/ARCHITECTURE.md`, `CHANGELOG.md`, `.github/workflows/ci.yml`, and an industry-standard `README.md` (with cross-platform Python 3.12.14 + `uv` setup, three reproduction levels, key academic references, team placeholder, `"All rights reserved — course project"`, and preserved Study 1 `v1.1` benchmark table).
- authorizes `README.md` at blob `252380f27acd6374cad723c1390e90155dbc7349`
- authorizes `tests/integration/test_polish_reproduction.py` at blob `3c17a2412fd93f1e45d87667a263747e56535072`

**D-125 · 2026-11-29 · [human] Post-hoc robustness and reproduction hardening (`egor/audit-fixes`, after `0e1a38d`): clean-clone post-hoc verification, LF-normalised hashing, training-only HAR input scan, cross-platform reproduction commands.**
No training, tuning, control, pre-test or test run was performed; no locked file, frozen recipe, registered table (`results/study5/final*`, `results/final`, `results/study2`) or bundle data file changed:
1. `scripts/study5_posthoc.py` and `aatc.study5.posthoc`: base regeneration keeps verified manifest entries and the audit README section; `--out` accepts any new or empty directory that is disjoint from the input directories (bundle, `configs`, `docs`, `data`, `results/study5/runs`, `results/study5/final*`), for both the base tables and `--audit-diagnostics`; `--audit-diagnostics` runs on a clean clone and skips only `f1_ensemble_diagnostics.json` (with a message) when `results/study5/runs/forecaster` is absent.
2. `selection_regularisation.json` hashes `rho_table.json` with LF-normalised bytes, so a Windows CRLF checkout and the git blob agree; the working copy is renormalised to LF.
3. `har_input_diagnostics.json` scans training rows only and reports two variants: missing days > 0 (17 cells; smearing -0.000388, max coefficient change 0.00298) and missing days or RV at the floor (18 cells, adding 1929-03-28 PerSv; -0.000607, 0.00730). The 18-cell variant reproduces the external audit's values; `RESULTS.md`, `POSTHOC.md` and `IMPLEMENTATION_NOTES.md` no longer call them rough approximations.
4. Copy-paste Windows and macOS/Linux commands (Python 3.12.14 via `uv`) in `README.md`, `START_HERE.md`, `docs/study5/POSTHOC.md` and the bundle README; the bundle README (`_README` in `aatc.study5.bundle`) and `bundle_manifest.json` (README entry, `total_bytes`, `manifest_sha256`) were regenerated with `_finish_manifest`; every other bundle file is byte-identical and `bundle-verify` passes.
5. `weekly_qlike` rejects shape mismatches, non-finite or negative realized variance in active cells and negative active forecasts (registered outputs unchanged); the claims test checks per-line token order.
README's exact revised blob and the guard revision that pins it are approved below. Their preservation guards only pin these decisions and blobs; all other unapproved changes are still rejected.
- authorizes `README.md` at blob `f8e4e04275b691d1529578d861790c6f59a8e206`
- authorizes `tests/integration/test_polish_reproduction.py` at blob `ceaecf1fff55a8109ac99aaaecb47469a59e04c2`

**D-126 · 2026-11-29 · [human] Text fixes before release (`egor/audit-fixes`, after `d1cc6d4`): control-amendment chronology, v2.0 summary label, references, AI attributions, RESULTS.md and FINAL.md corrections.**
No training, tuning, control, pre-test or test run was performed; no locked file, frozen recipe, registered table (`results/study5/final*`, `results/final`, `results/study2`) or bundle data file changed:
1. `docs/ITERATION.md` states that D-118 and the D-120 rationale retraction (`39ccafb` 2026-11-28 16:52 CET, `9127ee3` 18:07 CET) both preceded the pre-test (started 20:27 CET) and the test; only the economic, precision, seed and input diagnostics followed test opening.
2. `docs/FINAL_v2.0.md` (unchanged) is labelled everywhere as the “v2.0 summary as of `68acec8` (v2.0 plus the D-096 archive link)”, not as byte-identical to tag v2.0.
3. `docs/FINAL.md`, `docs/study5/RESULTS.md` and `README.md` carry one canonical References list with inline citations (Welch & Goyal order); the Study 5 ladder is described as a reduced ladder inspired by Gu, Kelly & Xiu (2020).
4. `docs/LLM_USE_PROJECT.md` AI attributions follow the repository record; unrecorded model versions read “version not recorded”.
5. `docs/study5/RESULTS.md`: QLIKE ensembling claim restricted to the measured comparison (arithmetic mean is the Bregman centroid, not a guarantee); nested-model (Clark–McCracken, Clark–West) caveat including the H2 MDE; H4 year-level sensitivity beside the registered descriptive p; M4 training prevalence versus 24/49 test labels; levered 1/N wording; global Holm note; exact HAR variant; `+0.00512`; one merged D-118/D-120 disclosure with the M4 95%/100% conflict; units note; active-industry summary; L2 seed cause; future work.
6. `docs/FINAL.md` opens with the research question, a Study 1/2/5 table, a six-step recipe table, a backtest-overfitting paragraph with trial counts and a provenance table; `docs/final_claims.json` and `tests/integration/test_final_claims.py` are updated (the References section and `(Author, Year)` citations are not claims).
7. Wording and navigation fixes in `docs/COURSE_RESEARCH.md`, `docs/course/WHAT_MATTHIEU_DID.md`, `docs/study5/STATUS.md` (supersedes the locked `study5.yaml` “not tuned” A1-S comment without editing it) and `docs/study2/LAUNCH.md`; `results/study5/posthoc/README.md` (generated by `aatc.study5.posthoc`) lists every output file and its manifest hash is updated.
README's exact revised blob and the guard revision that pins it are approved below. Their preservation guards only pin these decisions and blobs; all other unapproved changes are still rejected.
- authorizes `README.md` at blob `c8d37bb63b1500cce654214845499c5aefee792f`
- authorizes `tests/integration/test_polish_reproduction.py` at blob `301f7436fe1beaa4bfbde730c6f655ffbaedfc0a`

**D-127 · 2026-11-29 · [human] Team and AI-use declaration (`egor/audit-fixes`, after D-126).**
No training, tuning, control, pre-test or test run was performed; no locked file, frozen recipe, registered table or bundle data file changed:
1. `docs/LLM_USE_PROJECT.md` and a `README.md` Team section replace the team, role and human-verification placeholders with the roles recorded in this log, `HANDOVER.md`, `docs/history/HANDOVER_LOG.md`, `docs/course/WHAT_MATTHIEU_DID.md` and the commit history: Egor Levashenko (project lead; all `[human]` decisions; workflow design; launched and monitored all runs) and Matthieu Alfter (buffered split, overfitting investigation, course screens, `01_foundation.ipynb`; the 14 “Codex”-authored commits were directed by Matthieu).
2. The declaration states that AI tools wrote most of the code and much of the text under the team's direction and that the team takes responsibility for all content. Human verification is described only as far as the record supports (approvals, inspection of verdicts/receipts/status outputs, challenging agent reports, commissioning and acting on audits); no manual recomputation or line-by-line code review is claimed, and automated tests and independent AI reviews are identified as such.
3. One optional sign-off line (name, date) remains per member. The hash-locked archives (`llm_use.md`, `docs/LLM_USE.md`, `notebooks/report.ipynb`) are unchanged; `README.md` and `docs/INDEX.md` point to `docs/LLM_USE_PROJECT.md` as the current declaration.
README's exact revised blob and the guard revision that pins it are approved below. Their preservation guards only pin these decisions and blobs; all other unapproved changes are still rejected.
- authorizes `README.md` at blob `1fde530bdf24029693571f1cbdc14b644e75895d`
- authorizes `tests/integration/test_polish_reproduction.py` at blob `d514d6a034410b0a7c1128ce3b8ee8ebc0ff4237`

**D-128 · 2026-11-29 · [human] Structure, navigation and tuning-curve export (`egor/audit-fixes`, after D-127).**
No training, tuning, control, pre-test or test run was performed; no locked file, frozen recipe, registered table (`results/study5/final*`, `results/final`, `results/study2`) or bundle data file changed:
1. The never-executed design documents moved with `git mv` from `docs/study3/`, `docs/study4/` (PLAN and PROTOCOL only) and `docs/study45/` to `docs/archive/study3/`, `docs/archive/study4/` and `docs/archive/study45/`, each with a short archive banner. `docs/study4/data-audit-*` stay because `scripts/study45_data/verify_intl.py` writes there; `docs/plans/` stays because hash-locked files reference it. Links in `README.md`, `docs/INDEX.md`, `docs/maintenance/release-cleanup.md` and, link targets only, `docs/FINAL_v2.0.md` were updated; decision logs, handover logs and reviews keep their historic paths.
2. `README.md` has a study-by-study repository map (study numbering, the two notebooks, where code, configs, docs and results live). `results/README.md` and `results/study5/README.md` describe every results folder; the frozen evidence folders get no README of their own because the evidence guard (D-098) and the freeze rules forbid new files there.
3. `results/study5/posthoc/tuning_curves.csv` (2,138 rows) is exported read-only from the local, uncommitted `tuning`, `tuning_ext` and `tuning_l` runs (development folds 1980–1989 only, no fitting) with `scripts/study5_posthoc.py --tuning-curves`; it is hashed in `posthoc_manifest.json` and the regeneration reproduces it byte for byte. `--out` verification of the base, audit and tuning-curve outputs matches the committed directory.
README's exact revised blob and the guard revision that pins it are approved below. Their preservation guards only pin these decisions and blobs; all other unapproved changes are still rejected.
- authorizes `README.md` at blob `72cdcad6a40b6f2e43b7ba6fd9c345f711100848`
- authorizes `tests/integration/test_polish_reproduction.py` at blob `aaff68f8a5288c63498dbf0726a124e503f75518`

**D-129 · 2026-11-29 · [human] Final report notebook (`egor/audit-fixes`, after D-128).**
No training, tuning, control, pre-test or test run was performed; no locked file, frozen recipe, registered table or bundle data file changed:
1. `02_final_report.ipynb` (executed, outputs embedded) and `02_final_report.html` are added at the repository root, outside the hash-locked `notebooks/` folder. The report follows the six-step course recipe; every number and figure is computed by code from committed artifacts only (`results/final`, `results/study2`, `results/study5/{final,final_pretest,posthoc,bundle}`, `course/regularisation`, `data/`) and it imports short excerpts from `src/aatc` for the point-in-time features, the embargo rule, the cost-aware simulator and the CEQ loss. It never reads `results/study5/runs`; the development tuning curves come from the committed `results/study5/posthoc/tuning_curves.csv` (D-128).
2. `tests/integration/test_final_report_notebook.py` checks the saved outputs (fast suite) and executes the notebook from a clean checkout without the local runs (slow marker, about 35 s); the Windows CI job runs the slow test.
3. `README.md`, `START_HERE.md` and `docs/INDEX.md` name the report as the main entry point.
README's exact revised blob and the guard revision that pins it are approved below. Their preservation guards only pin these decisions and blobs; all other unapproved changes are still rejected.
- authorizes `README.md` at blob `3b2d312306035afe9757440b8f9e4647bd483e13`
- authorizes `tests/integration/test_polish_reproduction.py` at blob `1f2339e70384d92bf98f1fc5c6b0f22c46140f99`

**D-130 · 2026-11-29 · [human] Verify-first corrections to the frozen release candidate (`egor/audit-fixes`).**
The owner requested corrections only, with each finding checked against the current branch before editing. CI lacked an explicit Python patch version and Windows native-command exit checks; pytest paths depended only on node IDs; bundle publication and fixture replacement used immediate rename/unlink operations; post-hoc config provenance used raw hashes. Pin Python 3.12.14, check Windows command exits, namespace test directories by process while retaining their node-ID digest, rename fixture files before unlinking, bound Windows-only sharing/deletion retries, and reuse LF-normalised config hashing. A held Windows directory handle reproduced error 32; releasing it allowed the bounded rename retry to succeed. No assertions or tolerances are weakened, and no tests are added.

The removed cleanup tool classified clean sibling clones as DELETE using status that excluded ignored files (`local_cleanup.ps1:192–208` at `c2d5ac9`), redirected native stderr under PowerShell 5.1 (`:60`), and recursively scanned the backup tree for reparse points (`:70–80,273`). The owner had already executed cleanup and removed secondary worktrees. Remove the one-off tool and active references; no cleanup-specific tests exist in the current branch. Correct only the owner merge commands, including portable paths, explicit PR branch, checked exits and published archives of exact remote tips before leased deletion; retain both Matthieu branches.

Correct the report's separate/missing training curves, pooled A1 searches, duplicate M1/M2 checkpoints, loss labels, overlapping labels/legends, H3/H4 MDE direction and unconverged B2 label; re-execute from committed artifacts and re-export HTML. Correct README's H2 ordering, conditional precision wording, causal/dominance language, Study 2 forecast exception and history/test spans. The artifacts confirm SPY/GLD LSTM log-variance MSE rejections in Study 2 and validation-minus-training gaps in Study 5. Qualify nested-model references: distortion for this neural QLIKE procedure is not established (README contains references only, so no nesting prose there required revision). Fix disclosure scope/coverage, chronology (`6fe2616` 15:11, `39ccafb` 16:52 CET; `9127ee3` 18:07 is a follow-up), model-labelled course Sharpe values, M1's penalty symbol, and the confirmed stale navigation/count/tag statements. Collection gives 841 fast and 57 slow tests; the claims registry has 133 occurrences; RESULTS has 544 prose numeric tokens; there are 36 plan files. Record unknown tool identities/versions as unrecorded rather than inferring them from Git author names.

The final-examination disclosure was already present in `docs/LLM_USE_PROJECT.md` and is retained; its reported omission is not confirmed. Codex (version not recorded) implemented this round and checked existing tests, hashes and stored-output evaluation. No research training, tuning, control, pre-test or test run was launched. Frozen protocols, recipes, registered results, bundle data and release inventories remain unchanged. The explicitly requested README correction uses the existing documented-blob exception; update only its pin, the changed fixture pin and the dependent guard pin.
- authorizes `README.md` at blob `286d9cff88e49406860e9535f69cbe37f370fdaa`
- authorizes `tests/conftest.py` at blob `6360d24a2c87f51f5ef57f90cdaf269bdef8e8ea`
- authorizes `tests/integration/test_polish_reproduction.py` at blob `42487f40543edfc820b550e80925a41edf7be287`

**D-131 · 2026-11-29 · [human] CI-only hotfix after released v3.0 (`9663d45`), on `fix/ci-v3.0.1`.**
Verify-first reproduction with the pinned interpreter: `python -m mypy src --platform linux` exits 1 with four `attr-defined` errors for `msvcrt.locking`, `LK_NBLCK` and `LK_UNLCK` at `src/aatc/walkforward.py:961,968`. With `GITHUB_ACTIONS=true`, `FORCE_COLOR=1`, `COLUMNS=80`, and inherited `NO_COLOR`/`TERM` removed, `python -m pytest -q --no-cov tests/leakage/test_dev_guard.py::test_dev_only_guard` exits 1: ANSI-formatted Rich output breaks the exact `--dev-only is required` assertion. Leaving this session's inherited `TERM=dumb` in place masks the reproduction.

`docs/study2/freeze.json` pins both `src/aatc/walkforward.py` and `src/aatc/cli.py`. Neither file nor the test has a direct `docs/release_v1_1.json` pin, but all three are unchanged from v1.1 and covered by `STUDY1_PATHS` and `test_study1_protocol_results_sources_and_tests_have_no_diff` in `tests/study2/test_feasibility_and_preservation.py`; the release-inventory guard remains unchanged. Therefore change CI only: Ubuntu mypy uses `--platform win32` for the frozen Windows launcher, with an explanatory workflow comment; both jobs' pytest steps use `NO_COLOR=1`, `TERM=dumb`, `COLUMNS=200`, and `TYPER_USE_RICH=0` to disable Rich formatting and avoid narrow output. The exact failing test passes under these settings while `GITHUB_ACTIONS=true` and `FORCE_COLOR=1` remain set. Runtime tests still run on their native operating systems. Source, test assertions, frozen files, data and results are untouched; no guard pins require updates. Codex (version not recorded) implemented and locally verified the CI correction. Only the workflow, the requested changelog line and this decision change; main and tags remain untouched.
