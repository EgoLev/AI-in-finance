## Current handover: audit text and diagnostic reproduction (2026-11-29)

Branch `egor/audit-fixes`. D-122/D-123 implement the owner's interpretation and
disclosure fixes after `4241202`..`1c3b695`. All Gemini findings are addressed in
the current disclosure, including explicit limits where evidence is unavailable;
this refers to the recorded follow-up, not a claim of independent human verification.
No locked files, frozen recipes, registered tables or bundle bytes changed in this
text task. No new neural training or test-period fit was run. The owner expressly
authorized the additional training-only HAR sensitivity refits after the initial
no-fits request; their scope and no-refit F1 scoring are in the post-hoc manifest.

Completed: current FINAL plus unchanged v2.0 archive; Study 5 precision/economics,
seed/overfitting/regularisation/model/data/control disclosures; annual active counts
and results; ITERATION chronology; project-wide LLM declaration with human placeholders;
README/START_HERE, measured runtime, historical-plan notes; notebook 02 opening
markdown instructions and validation-boundary caveat. Claims tests retain archive
coverage and cover the current Study 5 summary. Exact README/guard pins are recorded
under D-123. Future ideas are listed as not run.

Diagnostic reproduction: zero cells and F1 ensemble differences match the external
audit's rounded figures. Excluding affected training cells changes HAR smearing by
-0.000388 and the largest coefficient by 0.00298; published values take precedence
over the external approximations. HAR floor sensitivity does not measure downstream
performance. The two additional diagnostic executions are checked for byte identity.

Validation recorded during this session: after `38861ee`, ruff format/check, mypy,
both locks and claims passed; fast pytest passed 812 tests (56 deselected) in
263.69 s. Current focused post-hoc tests pass 18/18 and claims 4/4. Required final
post-commit gates are ruff format/check, mypy src, full fast pytest, both lock checks
and claims; their final status is reported with the commit in the task response.
The old <60 s budget is not met and is explicitly retired as a runtime claim.

LLM use: Codex / GPT-6 generated the code, regression tests, diagnostics and prose,
and inspected saved evidence/diffs. Verification is automated and agent review;
team names and human sign-off remain to be completed by the team. No push or merge.

## Historical branch/session summaries

Everything below is retained history and may contain superseded plans/statuses.

### Earlier audit-fix branch summary (superseded)

Code/post-hoc prerequisites `4241202` through `1c3b695` are committed. Codex / GPT-6
is implementing the owner's text audit. D-122 corrects the H2 precision-column labels
from existing exports without refitting. Required checks are run after each commit.

Code and post-hoc work only (D-121); no training/tuning/controls/pre-test/test runs; no locked file and no registered table of
`results/study5/final/` changed (only `tables_manifest.json`, now with sha256 of every table and source-run provenance).
Done: (1) hermetic Study 5 tests (deterministic RAM probe, short temp dir names; full fast suite passes with 1.5 GiB free RAM simulated);
(2) `run_evaluation` validates every consumed run (manifest, scratch, completion, locks, unit stamps, pretest receipt) before evaluating;
(3) pre-test subperiod table omitted (was mislabelled 2000-2012); (4) hashed table manifests (no HEAD sha, byte-reproducible).
The evaluation bundle is ready for review in `results/study5/bundle/` (18,378,936 bytes).
Two exports from the same runs matched across all 177 files. Both evaluation sources reproduced
all 22 test files and all 18 pre-test files byte for byte, including the table manifests.
The bundle README gives the commands for clean-clone evaluation. Codex (GPT-6) implemented the
bundle readers, exporter, verification, CLI and regression tests. Ruff, mypy, compilation and
real artifact verification passed. The task caller will run pytest and commit.
Task F done: `scripts/study5_posthoc.py` builds the labelled post-hoc tables and manifest from
the bundle and committed Study 5 panel inputs. HAR OLS reproduced the stored forecasts exactly.
F1 log-variance R² was +0.05804 against smeared HAR and −0.14888 against unsmeared HAR.
The frozen L1 Ridge and fold-2000 B2 refits exactly reproduced their stored weights.
The B2 convergence fit used training data only.
Codex (GPT-6) implemented the analyses, bundle seed-series reader, CLI and targeted tests.
All 16 targeted tests passed with the Family L venv. Ruff and mypy passed. The generated statistics
and file hashes were checked against the registered tables and the post-hoc manifest, respectively.
Two executions produced all 16 files byte-for-byte in 59.94 s and 129.21 s.
Next: caller review and commit of Task F.
Verified after each commit: ruff format/check, mypy src, fast pytest (794 passed), both lock checks.

## Study 5 Official Test Evaluation Complete (2026-11-29, branch `egor/continue`)

All pre-registered Study 5 runs on French 49 industries (`1926–2025`, commit `fbf254efb18d5135d02e2adc3976dd33a1e93f12`, Freeze B + D-118 core lock + Freeze L-B Family L lock) have completed cleanly with zero exclusions (`9/9` core + `3/3` Family L controls passed) and zero hard stops (`S5-1`, `S5-2`, `S5-4` clear):

- **Official runs completed (`dirty: false`, `scratch: false`, 1 session each, unit-level provenance verified):**
  - `pretest` (`1990–1999`): `570/570` units (`7797.0 s` / `2.17 h`, 8 workers), `receipt.json` `passed: true`.
  - `forecaster` (`2000–2025`): `130/130` units (`172.2 s` / `2.9 min`, 10 workers).
  - `walkforward` (`2000–2025`): `1352/1352` units (`22660.0 s` / `6.29 h`, 10 workers — below 8 h Hard Stop 6).
  - `learning_curve` (`2000–2025`): `1040/1040` units (`2378.0 s` / `39.6 min`, 10 workers).
- **Official evaluation outputs generated & committed:**
  - `results/study5/final/` (`21` test tables/JSONs + `tables_manifest.json`, `2000–2025`, `1,356` weeks, incl. ETF continuity check `2013–2025` labelled `"continuity check, period previously observed"`).
  - `results/study5/final_pretest/` (`18` descriptive pre-test tables/JSONs + `tables_manifest.json`, `1990–1999`, `520` weeks, `inference_status: "descriptive pre-test only"`).
  - `docs/study5/RESULTS.md` — full pre-registered vs post-hoc/descriptive report, complexity ladder, hypothesis tables, complete 14-path cost/subperiod tables, diagnostics, D-118/D-120 & D-115 disclosures, per-run manifest provenance (`controls` at `4f7d0d6`, `controls_l` at `662561d`, `pretest`/`forecaster`/`walkforward`/`learning_curve` at `fbf254e`), and limitations.
- **Headline 2000–2025 confirmatory outcome (`0/17` rejections across all Holm-adjusted families):**
  - **Primary (Holm over H1–H3):** H1 `A1 vs B0` `ΔCEQ = +0.0260` (`p = 0.2669`, `p_Holm = 0.8008`, not rejected; `ΔSharpe = -0.017`); H2 `F1 vs HAR` `ΔQLIKE = +0.000024` (`p = 0.4972`, `p_Holm = 0.8008`, not rejected; `R²_OOS = +0.0580`); H3 slope `-0.00309` (`p = 0.3629`, `p_Holm = 0.8008`, not rejected).
  - **Family S (`A1-S`, Holm over 2):** HS1 vs B0 `ΔCEQ = +0.0341` (`ΔSharpe = +0.059`, `p = 0.0804`, `p_Holm = 0.1608`); HS2 vs A1 `ΔCEQ = +0.0081` (`p_Holm = 0.4093`). Both not rejected.
  - **Family M (Holm over 6):** `0/6` rejected (`M5a` highest point CEQ `0.1535`, `p = 0.1312`, `p_Holm = 0.7870`).
  - **Family L (Holm over 6):** `0/6` rejected (`L1/L2/L3 vs B0` `ΔCEQ = +0.0101 / +0.0030 / +0.0093`, `p_Holm >= 0.8122`; `A1 vs L1/L2/L3` all `p_Holm = 1.0`).
  - **H4 (descriptive only):** slope `-0.00236` (`p = 0.0260`, non-monotonic across sizes).
  - **ETF continuity (`2013–2025`, period previously observed):** `A1` `CEQ 0.0819` (`Sharpe 0.528`) vs `B0` `0.0636` (`0.778`) and `60/40` `0.0910` (`0.794`).
- **LLM use (this session):** Antigravity (Gemini) verified both locks and provenance stamps across all `2,522` test units, executed `aatc.study5.tables.run_evaluation` for `phase="pretest"` and `phase="test"`, authored `docs/study5/RESULTS.md`, updated `HANDOVER.md`, applied all Codex Phase B audit disclosures/cleanups (`M-1`, `m-1`..`m-5`, NITs) to `docs/study5/RESULTS.md` and `HANDOVER.md`, and verified ruff, mypy, both lock checks, and the full fast pytest suite.
- **Next:** Phase E polish (report notebook / figures if desired, final `docs/LLM_USE.md` compilation, and draft PR `egor/continue` -> `main` with no merge/tag).

## Gemini review follow-up on `egor/family-l` (Codex / GPT-6)

Starting HEAD `b92e503`; worktree `C:\_Programming\_GitHub\AI-in-finance-L` only.
Finding 1 reproduced with five failing synthetic regressions and fixed: official
runs reject scratch resumes, CLI scratch paths cannot alias official directories,
and every recorded session must attest `dirty: false` before artifacts are consumed.
No real results directory or main checkout is part of this implementation work.
Commit `1a692de` passed format/lint/mypy and 757 fast tests. Findings 2 and 4
reproduced: exported summaries lost the descriptive inference label, and receipt/
freeze gates accepted failed or unfinished sessions. Both are fixed with synthetic
regressions. Finding 3's existing write protection passed the new targeted check:
Freeze L-A verifies, the proposed YAML fails `write_lock(..., write=False)`, and
both files retain their original bytes. No change to the lock design was needed.
All Gemini findings are addressed. Findings 5–8 reproduced and fixed: ladder
metric columns retain insertion order, equivalent CRLF/LF proposed configs pass
the existing lock check, later-run prerequisites validate provenance once, and
this top summary replaces stale status text. Regressions retain malformed-stamp
refusals after the redundant wrapper/call was removed.

Core controls: owner-reported all nine passed; nothing excluded. Family L remains
at Freeze L-A; `tuning_l` -> Freeze L-B -> `controls_l` are future owner actions.
Family L throughput is unmeasured and the combined eight-hour runtime budget is
unverified; use `docs/study5/RUNTIME.md` rather than historical estimates below.
Pre-test/test remain unopened. No locked core/config/protocol/recipe or Family L
lock design was changed. No research run, merge or push was performed.
Verification: first commit passed all checks (757 fast tests); session/summary
changes passed targeted checks and format/lint/mypy. One full-suite attempt
collided with a targeted pytest process sharing fixture directories (764 passed,
one missing fixture file). Final verification runs the full fast suite alone;
do not run overlapping pytest commands against this workspace's fixed tmp paths.

### Older branch/session summaries (superseded by the current handover)

## Branch `egor/continue` (started 2026-11-27): historical state

Base: `origin/course/foundation` (66c804f, 14 course commits on top of `main` 906d274). `main`, tag `v2.0`,
`origin/course/foundation` and `origin/Matt_1.0` are read-only backups: never modify them, no merge, no tag.
Plan (phases A-E, approved by the human with 5 amendments) is in the session plan file; summary:

- **A** understand the course work (DONE, see below) -> STOP 1.
- **B** audit and prune: size report, remove junk, fix fresh-clone seal test and ruff in `scripts/audit_claude_full/`.
- **C** new Study 5 protocol (French 49 industries 1926-2026, pooled network, HAR-residual QLIKE forecaster,
  learning curve, shrinkage to 1/N) -> STOP 2 with runtime estimate. Hard stop 6 is NOT touched.
- **D** implement, dry-run, launcher; the human runs the long runs (STOP 3).
- **E** polish, draft PR `egor/continue` -> `main` (no merge, no tag) -> STOP 4.

**Phase A result.** `docs/course/WHAT_MATTHIEU_DID.md`. Buffered split exists only in notebooks and course
scripts; `src/`, `tests/`, `configs/` are unchanged, so v2.0 Study 1/2 test numbers and `final_claims` do not change.
Researcher leakage is high for the regularisation experiment (plan and test result in one commit), moderate for
the screens (all gates failed, no test opened). Windows fast suite (full history): 2 failed, 373 passed. Both
failures also fail on `main` (release README hash lock; v1.1 no-diff test sees `test_final_claims.py`). The seal test
fails only on a fresh checkout (git-ignored `primary_complete.json`; CRLF hash of the data manifest) - fix in phase B.
Course tests (`course/regularisation`, 13) pass but are not collected by default.

**Branch `egor/family-l` state (2026-11-28, worktree `C:\_Programming\_GitHub\AI-in-finance-L`): Part A verified + Family L (D-119) implemented and Freeze L-A locked (`8817988`, `7459a68`, `856bb1d`, `13867b3`, `89faf80`, `3d8d813`) + all 4 Codex review findings fixed (`39ccafb`, `3c04c55`, `9141690`, `52e8ce9`). STOP — ready for human to merge `egor/family-l` into `egor/continue` after `controls` completes, sync `environments/study5-family-l`, and run `tuning_l` -> Freeze L-B -> `controls_l`.**
- **Codex review fixes (all 4 resolved on `egor/family-l`):**
  1. **D-118 justification (`39ccafb`, D-120):** Added `docs/study5/D-118-correction.md` and `D-120` in `docs/course/DECISIONS.md` (referenced from `docs/study5/PROTOCOL_FAMILY_L.md` and `configs/study5_family_l.lock` Freeze L-A updated with prior LA preserved in `amendments`), clarifying that `exact_ceq_simplex` is a single-period cost-ignoring CEQ surrogate and NOT an upper bound on test power (`softmax_4_rank21d` passes 98%/95% at `IC = 0.05`), and stating honestly that `IC = 0.10` is an owner-approved post-failure amendment with no further recalibration. Locked core files (`configs/study5.yaml`, `docs/study5/PROTOCOL.md`, `configs/study5.lock`, `docs/study5/oracle-power-D118.json`) remain byte-identical.
  2. **Freeze L-B immutability (`3c04c55`):** `scripts/study5_family_l_lock.py:write_lock("LB")` now allows only the initial `LA -> LB` transition (or an idempotent unchanged check when already `LB`), refusing any change including tuned slots; `scripts/study5_freeze_l.py` enforces this BEFORE writing `configs/study5_family_l.yaml` (regression-tested in `test_s5_family_l_lock.py` and `test_s5_family_l.py`).
  3. **Dual-lock provenance (`9141690`):** `controls_l` (`manifest.json`, `verdict_meta.json`), `pretest` receipt (`evaluate.pretest_check`), and completed `pretest` unit stamps now record and verify the combined lock (`combined_lock_sha256`) and both core and Family L locks; `runs.prerequisites` for `LATER_RUNS` (`forecaster`, `walkforward`, `learning_curve`) verifies every completed `pretest` unit stamp in addition to `receipt.json`; existing core `controls/verdict_meta.json` stays independent and valid without modification (mismatch tests in `test_s5_runs.py` and `test_s5_family_l.py`).
  4. **Environment provenance on resume (`52e8ce9`):** `runner.execute` records `scikit-learn`, `scipy`, and `threadpoolctl` in `manifest.json["packages"]` plus `family_l_env_lock_sha256` (`environments/study5-family-l/uv.lock` SHA-256), and rejects any mismatch on resume (`test_s5_runner.py`).
- **Core files untouched:** `configs/study5.yaml`, `docs/study5/PROTOCOL.md`, `configs/study5.lock`, `docs/study5/oracle-power-D118.json`, `pyproject.toml`, `uv.lock`, and `docs/study2/freeze.json` are byte-identical to `4f7d0d6` (enforced by unit test). The running D-118 `controls` verdict stays valid with zero reruns. Pre-test (1990-1999) and test (2000-2025) remain strictly unopened.
- **Part A verified:**
  - `m1` real-panel byte-identity (`7ec7bb8` vs `4f7d0d6`): all 19/19 `Panel` fields byte-identical for both `tuning` (3,267 weeks) and `test` (5,147 weeks).
  - Tuning reproduction at `4f7d0d6`: `A1/1980/lr0p003_wd0p001_s0` (`tuning`) and `A1/1980/lr0p01_wd0p0001_rho0p01_s0` (`tuning_ext`) reproduced stored values to `0.000e+00`.
  - `RunSpec.allow_dirty` now defaults to `False` (`8817988`).
- **Family L (D-119, Option 1 isolated environment + independent Freeze L-A lock):**
  - `environments/study5-family-l/pyproject.toml` + `uv.lock`: `scikit-learn==1.9.1`, `scipy==1.18.1`, `threadpoolctl==3.8.0` plus all 122 root packages pinned to exact version parity with root `uv.lock` (verified by `test_s5_family_l_env.py` and bit-for-bit reproduction of `A1/1980/lr0p003_wd0p001_s0` and `A1S/0/planted_alloc_s0`).
  - Independent Freeze L-A files: `configs/study5_family_l.yaml`, `docs/study5/PROTOCOL_FAMILY_L.md` (with fixed-tilt vs end-to-end limitation and D-118 correction reference), `configs/study5_family_l.lock`, `scripts/study5_family_l_lock.py`, `scripts/study5_freeze_l.py`.
  - Models (`src/aatc/study5/family_l.py`): L1 `Ridge` (`alpha = alpha_per_obs * n_obs`, 5 alphas, seed 0), L2 `HistGradientBoostingRegressor` (12 configs, seeds 0-2 tune / 0-4 ens), L3 `RandomForestRegressor` (6 configs, seeds 0-2 tune / 0-4 ens), fixed rank-to-`[-0.5, 0.5]` tilt `tau = 4.0` + Euclidean simplex projection, `kappa = 5` bp.
  - Launcher & evaluation: `tuning_l` (59 units), `controls_l` (120 units, `planted_ic = 0.10`, own `verdict.json` + dual-lock `verdict_meta.json`), surviving L models added to `pretest` (+110 units) and `walkforward` (+286 units), `excluded = excluded_core | excluded_l`, 6 secondary hypotheses (`HL1_B0`..`HA1_L3`) with Holm within Family L, and `ladder_summary.csv`.
- **Verification (in `C:\_Programming\_GitHub\AI-in-finance-L`):** `ruff format --check .` (383 files), `ruff check .` (clean), `mypy src` (0 issues in 81 files), both lock checks (`study5_lock.py --check` + `study5_family_l_lock.py --check`) PASS, `environments/study5-family-l/.venv` fast suite: **717 passed, 0 failed, 0 skipped, 54 deselected**.
- **Commands after merging `egor/family-l` into `egor/continue`:**
  1. Sync Family L environment: `uv --directory environments/study5-family-l sync`
  2. Run `tuning_l` (59 units, ~1–3 min at 5–9 workers): `powershell -NoProfile -File scripts/run_study5.ps1 -Run tuning_l`
  3. Apply Freeze L-B (fills `tuned:` in `configs/study5_family_l.yaml` & locks `configs/study5_family_l.lock`, then commit): `.\environments\study5-family-l\.venv\Scripts\python.exe scripts/study5_freeze_l.py --apply`
  4. Run `controls_l` (120 units, ~5–12 min at 5–9 workers): `powershell -NoProfile -File scripts/run_study5.ps1 -Run controls_l`
- **LLM use (this session):** Antigravity (Gemini) verified Part A (`m1` byte-identity, `tuning`/`tuning_ext` reproduction, `RunSpec.allow_dirty = False`), created the pinned `environments/study5-family-l` environment and bit-for-bit parity proof, implemented Family L (`L1`/`L2`/`L3`, Freeze L-A/L-B lock tooling, `tuning_l`, `controls_l`, `runs`/`evaluate`/`tables`/`run_study5.ps1` integration), resolved all 4 Codex review findings (`39ccafb` D-120 + `D-118-correction.md`, `3c04c55` Freeze L-B immutability, `9141690` dual-lock provenance across `controls_l`/pretest/walkforward, `52e8ce9` manifest package + Family L env lock resume checks), and verified ruff, mypy, both lock checks, and all 717 fast tests after every commit.

**Phase D state (2026-11-28, latest): Post-Freeze-B amendment D-118 + audit fixes committed (`aa58e63`, `d3e351c`, `093a3cd`, `f65aa6a`, `6fe2616`); stale `results/study5/runs/controls/` and stray `results/study5/runs/pretest/` deleted. STOP — ready for human to launch the single D-118 `controls` rerun.**
- **Pre-test (1990-1999) and test (2000-2025) remain strictly unopened.** `results/study5/runs/` contains only `tuning` and `tuning_ext`.
- **D-118 [human] (post-Freeze-B amendment, `configs/study5.lock` renewed & verified with `--check`):**
  - **C1 (oracle-calibrated positive control):** Synthetic-only script `scripts/study5_oracle_power.py` + committed evidence `docs/study5/oracle-power-D118.json` proved the exact CEQ-simplex oracle passes only 56.0% of 100 replicates (60.0% on the 20 control seeds, `P(Binom(20, 0.56) >= 16) = 2.3%`) at `planted_ic = 0.05`, vs 95.0% at `0.08`, 99.0% (100% on 20 seeds) at `0.10`, and 100.0% at `0.12`. Set `controls.generator.planted_ic = 0.10` strictly from the oracle; no other control parameter changed.
  - **M2 (uniform Freeze B recipes in controls):** Removed the 200-epoch proxy (`controls.recipe`) and `A1S` special case; every task (`A1`, `F1`, `M1`–`M5b`, `A1S`) runs in `controls` with its frozen Freeze B recipe (`recipe_for(config, task)`, seeds `controls.seeds = [0, 1, 2, 3, 4]`), and `controls` now requires Freeze B. **No further changes to controls after this rerun.**
  - **M1 (D-115 provenance):** Corrected `docs/course/DECISIONS.md` (D-115) and `docs/study5/PROTOCOL.md` (§2.2) to disclose that `A1-S` was decided after inspecting `tuning_ext` and `rho_table.json` on data `<= 1989` only.
  - **M3 / M4 / M5 / M6 / m1 / m5 / m6 / m7:** Enriched immutable `manifest.json` (`lock_sha256`, `peak_bytes`, `packages`), session `end.json` (`wall_seconds`, `rss_mib`, `workers`), `completion.json`, and clean-tree enforcement in `runner.execute`/`cli.py` for non-scratch runs; moved `inference.holm_family_s` and `A1S` in `controls.variants` into `configs/study5.yaml` (`version: "5.0-freeze-b-d118"`); preserved all 6 historical lock states (`bdfc0fe`..`9b9db87`) in `configs/study5.lock` with a unit test proving `training.tuned` and `training.a1s` are unchanged from Freeze B (`9b9db87`); kept `B2` in `evaluate_all` when `A1` is excluded and stopped clipping ETF continuity prices at Dec 31; switched `_macro_at` to exact lagged month `M - k_v` (no forward-fill); raised on empty/non-finite bootstrap draws in `percentile_p_le`/`percentile_p_ge`; protected `owner.json` with `supervisor.lock` and unblocked `status`/`stop` before upstream gates; pinned `OMP/OPENBLAS/MKL/NUMEXPR/VECLIB` threads to `1`.
- **Verification:** `uv run ruff format --check .` (374 files), `uv run ruff check .` (clean), `uv run mypy src` (0 issues in 79 files), `uv run python scripts/study5_lock.py --check` (ok), `uv run pytest -m "not slow" -q` (**698 passed, 54 deselected, 0 failed**), `uv run pytest course/regularisation -q` (**13 passed**).
- **Exact command for the human to launch `controls` (clean working tree required):**
  - Start / resume: `powershell -NoProfile -File scripts/run_study5.ps1 -Run controls`
  - Status: `powershell -NoProfile -File scripts/run_study5.ps1 -Run controls -Status`
  - Graceful stop: `powershell -NoProfile -File scripts/run_study5.ps1 -Run controls -Stop`
  - Wall-time estimate: **~40–50 min** at 8–9 workers (`>= 8 GiB` free RAM) or **~55–70 min** at 5 workers (`~4.5 GiB` free RAM) — ~4x the prior 15.2 min run due to real Freeze B epochs (`A1`/`M4`/`M5b` 800, `M1`/`M2` 1600, `M5a` 400, `M3` 200, `A1S` 100, `F1` 50).
- **Git status:** Local commits on `egor/continue` (`aa58e63`..this handover commit) are NOT pushed yet; push via your normal workflow. `main`, `v2.0`, `origin/course/foundation`, `origin/Matt_1.0`, and all 72 files in `docs/study2/freeze.json` are untouched.
- **LLM use (this session):** Antigravity (Gemini) conducted the read-only red-team audit, produced the oracle power script and evidence (`docs/study5/oracle-power-D118.json`), implemented D-118 and all approved audit fixes (`M1`–`M6`, `m1`, `m5`–`m7`) with unit tests, and verified ruff, mypy, lock check, 698 fast tests, and 13 course tests. Self-reviewed every diff (Codex unavailable).

**Phase D state (2026-11-28, superseded by D-118 above): Freeze A amendment 4 (A1-S, D-115) and Freeze B (D-117) committed; initial `controls` run (360/360 units, 913 s) failed positive controls at `planted_ic = 0.05` (superseded and folder deleted under D-118).**
Controls verdict (`results/study5/runs/controls/verdict.json`, 20 replicates, positive pass needs >= 80 % of replicates where the allocator beats 1/N at p < 0.05): noise controls pass for all;
positive control PASSES only for F1 (100 %) and M4 (100 %, stays at 1/N); FAILS for A1 (30 %), A1S (60 %), M1 25 %, M2 70 %, M3 30 %, M5a 35 %, M5b 40 %. By PROTOCOL section 10 every failing model is EXCLUDED: H1 and H3 and
all family M / S contrasts become untestable (p = 1); only H2 (F1) stays testable. S5-1 (stop) needs A1 AND F1 excluded, so it is NOT triggered. Rule (AGENTS.md hard stop 3 spirit, PROTOCOL 10): never tune or repeat the controls
to reinstate a model. Do NOT start `pretest`, the dry run or `walkforward` until the human decides. Possible readings for the human: the control is under-powered (planted IC 0.05, 20 industries, 20 years, fixed 200-epoch recipe, 5 seeds)
against a pre-registered pass rule; changing the generator now would be a protocol deviation decided AFTER seeing the result.
Done in this session: D-115 (A1-S, fixed rho 0.01, lr 0.01, wd 0.0001, 100 epochs, `training.a1s`, secondary family S with HS1/HS2 and its own Holm), D-116 (rho table with SEs), D-117 (Freeze B: A1 rho 0, M1/M2 1600). Fast suite 678 passed before Freeze B,
study5 tests 289 passed after it (five stale Freeze A assertions updated). A1-S code by Codex (Astra high; it hit the 5h limit at the very end, the work was complete), reviewed by the reviewer agent: no real findings.
Runtime table (RUNTIME.md, D-115): A1S adds about 0.8 worker-hours; all runs after tuning ~93.3 worker-h, ~10.4 h wall with 9 workers (controls took 0.25 h, not 0.2 h).
Leftover folders `.wt/t5..t10`, `.wt/prov`, `.wt/diag` (worktrees already removed from git, Windows keeps the folders): delete by hand.
Deviations to flag: dry run on the pre-test fold 1990 instead of test year 2000 (R3, D-104); pre-test is its own run (`pretest`) that must pass first.
Leftover directories `.wt/t5..t10` (empty git worktrees already removed from git; Windows refused to delete the folders, a process holds them): delete by hand.
Codex pitfalls: scripts must write UTF-8 explicitly; Terra medium runs out of steam on long lists, give 3-4 items per task or use high.

**Phase C state (2026-11-27), waiting for the human at STOP 2.** New Study 5 designed, NOT frozen, nothing run:
`docs/study5/PROTOCOL.md` (draft 1 after one independent Claude review: 6 major findings fixed) and
`configs/study5.yaml` (`frozen: false`, `training.tuned` empty). Old deep-hedging Study 5 archived (D-096); local
runs allowed on this branch (D-097); the human's amendments A2-A5 recorded as D-101. All decisions:
`docs/course/DECISIONS.md`. Design in one line: 49 French industries daily 1926-2026, one pooled MLP per task,
allocator = softmax around 1/N, forecaster = HAR x exp(net) with QLIKE, learning curve (5/10/20/40/all years),
tune <= 1989, pre-test 1990-1999, test 2000-2025 (26 annual refits, 252-day embargo), controls on synthetic panels.
Runtime estimate (pilot on random tensors): serial 5.7 h at 400 epochs, 11.4 h at 800; wall 0.9-2.0 h with 8-11
workers. Open questions for the human: PROTOCOL section 15 (O1-O4). Frozen-source constraint: all of `src/aatc/*`,
`pyproject.toml` are frozen (freeze.json); Study 5 code goes to NEW files `src/aatc/study5/*` (no bare 126/63/5e-4
outside a file named config.py: tests/test_protocol_lock.py), launch with `python -m aatc.study5`, not `aatc`.
UPDATE 2026-11-27 (supersedes the old 'Next' line): the human answered O1-O4 and added family M (D-102), asked for Codex
implementation in parallel worktrees and Codex reviews (done: protocol rounds 1-2, guard rounds 1-2). Implementation of the
ARRAY-LEVEL modules (simulator wrapper, losses, inference, HAR, launcher framework, data pipeline, models) proceeds BEFORE
Freeze A because they contain no research choices beyond the protocol; tuning, controls and every real-data run wait for
Freeze A (configs/study5.lock) and Freeze B. Implementers: do NOT stop because of an older instruction in this file.

**OPEN ITEM (human requirement): Codex review is REQUIRED, at the latest before the Study 5 protocol freeze,
for (a) the guard-test changes of D-098 (`tests/study2/test_feasibility_and_preservation.py`,
`tests/integration/test_polish_reproduction.py`) and (b) the `docs/study2/freeze.json` amendment of D-100
(`tests/study2/test_freeze_amendment_d100.py`). Codex was unavailable (Luna daily limit; quota check shows no
5h increase). Review adversarially: can a new file or a changed v1.1 file slip through? Does the D-100 proof
really pin the original? Until reviewed, mark Study 5 freeze as blocked.**

**Phase B state (2026-11-27): DONE after the human's answers (decisions D-098..D-100 in `docs/course/DECISIONS.md`).**
Human answers applied: guard tightened (no new files in Study 1/2 evidence dirs; new-file test added); seal fix =
option 1 (D-100: one hash in `freeze.json`, `data/snapshot/manifest.json` re-saved as LF); course tests stay outside
`testpaths` and are documented in README/START_HERE. The older text below describes the state before these answers.
- Done and merged: ruff/format clean for the whole repo (`style:` commit `4415331`, merge `e15c743`; notebook
  outputs identical, only code-cell sources changed); prune report `docs/maintenance/prune-report.md` (nothing
  deleted: repo is 31 MB, every large file is locked/used/cited; 3 "keep" items listed for the human).
  Fast suite 376 passed, mypy and ruff green, course tests 13 passed (on this machine).
- UNCOMMITTED, waiting for the human to see the diff (guard tests): `tests/study2/test_feasibility_and_preservation.py`,
  `tests/integration/test_polish_reproduction.py` (compare against `git show v1.1:<path>`, allow-list + decision D-098),
  `docs/course/DECISIONS.md` (D-098, D-099), `tests/study2/test_seal_fresh_clone.py`, `results/study2/.gitignore`,
  note updates in `WHAT_MATTHIEU_DID.md`. The receipt `results/study2/primary_complete.json` was committed together
  with the prune report by mistake (identical to the release copy, harmless).
- OPEN, needs a human decision (D-099 part 2): a fresh clone fails 4 tests of `tests/study2/test_seal.py`
  ("frozen data manifest differs"): `freeze.json` holds the CRLF hash of `data/snapshot/manifest.json`
  (8dbb8a67...), git stores/checks out LF (a33f6b9a...). `src/aatc/study2/seal.py` and `pyproject.toml` are among
  the 72 frozen sources in `freeze.json`, so they must NOT be edited (an edit makes the freeze proof fail; tried
  and reverted). `.gitattributes` must not change either.
- Constraint for later phases: do not edit frozen sources (`freeze.json` list: `pyproject.toml`, `src/aatc/cli.py`,
  `src/aatc/__init__.py`, ...). Study 5 code goes into new modules; course tests are run with
  `uv run pytest course/regularisation`, not via `testpaths`.
- Leftovers: empty folder `.wt/b-ruff` (in use by a process, git-excluded); worktree `.wt/main-check` to remove at the end.
- Codex: gpt-6-luna hit its daily limit (task did nothing); the `implementer` agent cannot create its isolation
  worktree here; ruff cleanup was done by Claude directly. Codex review of the guard changes is pending the quota.

**Pitfalls.** The push guard allows only the exact `push.py` command, alone; do not mention it in other commands.
Upstream of `egor/continue` was unset on purpose (it pointed to Matthieu's branch). `.wt/` is in `.git/info/exclude`;
the worktree `.wt/main-check` (detached at 906d274) is used for comparisons and is removed at the end of phase B.

LLM use (this session): Claude Code (Opus 5.5) planned and wrote the note and ran the tests; Codex (gpt-6.1-terra)
fact-checked it read-only (4 findings, all fixed; the review reported itself incomplete). Verified by me: key numbers
in `test_metrics.csv`, `test_paired_comparisons.csv`, the split cell of `01_foundation.ipynb`.

## Project frozen for presentation (v2.0)

Human decision D-095 (2026-11-24): no training, evaluation, download or other compute; only fast
unit tests, lint and type checks. Studies 3, 4, 5 are **registered design drafts, not executed**;
their protocols and plans are unchanged and their open questions unanswered.

**Flag for the human (item 2b).** Exactly one pre-existing test changed after `study2-freeze`:
`tests/study2/test_seal.py` (two assertions of one seal test relaxed because the human-authorized EWJ
unseal receipt, D-067/D-072/D-074, made them false by design). No gate, threshold, tolerance, hash
or research assertion was weakened, so work continued; if you read this as "weakened", see
`docs/study2/RESULTS.md` section 2.1 and decide. The forecaster `dirty:true` manifest is recorded
there as a known limitation (affects provenance of the optional forecast sub-result only).

**What is final.**
- Study 1 (v1.0/v1.1): frozen, `results/final/`, report `notebooks/report.html`.
- Study 2: A1a (label: hard stop 4 triggered; pre-registered leak checks passed; released under
  D-067), K = EWC under D-072, forecaster sub-result (HAR-RV fallback stands), A1b/A1c withdrawn.
  Registered evaluation `docs/study2/RESULTS.md`, tag `study2-results`.
- Post-hoc (labelled): `docs/study2/POSTHOC.md`. Synthesis: `docs/synthesis.md`. Governance:
  `docs/governance/agentic-research.md`. Reviews: `docs/review/` (incl. `codex-final.md`).
- **Grader entry point: `docs/FINAL.md`** (numbers checked by `tests/integration/test_final_claims.py`,
  registry `docs/final_claims.json`), README "Start here".

**Push status (2026-11-24).** Branches `main`, `final`, `study2`, `study3`, `study45` are on `origin`.
Tag `v2.0` exists locally (on merge commit c8a569b) but is NOT on `origin`: the push guard pushes
branches only. Existing tags (`study2-freeze`, `study2-results`, `v1.0`, `v1.1`) are already on `origin`.
Push it yourself: `git push origin v2.0`. Known lint debt, not touched: `ruff check .` reports 76 findings in
`scripts/audit_claude_full/` and `ruff format --check` flags code inside some `.md` plans.

**Where things are.** Branch `final` = `study45` + `study3` docs, merged into `main`, tag `v2.0`
(v1.0 and v1.1 untouched). Branches `study2`, `study3`, `study45` kept as they are.

**Future work (not executed).** Study 3 `docs/study3/`, Study 4 `docs/study4/` (revision 2, round-2 fixes
unreviewed), Study 5 `docs/study5/` (revision 1, round-2 review not run). Stage-1 data audits and
parameter estimates exist for Studies 4-5; no model was trained.

**Human to-do.**
1. Fill in the team names and the "Team verification" text in the LLM disclosure
   (`docs/LLM_USE.md`, `llm_use.md`, report notebook section).
2. Review the `[auto]` decisions (`docs/DECISIONS.md`, `docs/study2/DECISIONS.md`,
   `docs/study45/DECISIONS.md`, `docs/study3/DECISIONS.md`); confirm or object.
3. Decide whether the `test_seal.py` relaxation (above) is acceptable.
4. Rehearse the presentation (`docs/presentation/slides_outline.md`, `qa_prep.md`).

## Studies 4-5 stage 1: human review needed

Branch `study45`. Stage 1 only: protocol drafts, data audits and analytic runtime estimates; **no model
was trained, fitted, timed or launched**, nothing is frozen. Studies 1-3 files, results and tags untouched.

- **Study 4** (49 French industries): `docs/study4/PROTOCOL.md` + `PLAN.md`, revision 2 after two Codex
  review rounds (both FAIL, fixes of round 2 applied but UNREVIEWED; review limit reached). Data audits:
  `docs/study4/data-audit-*.md`. Open questions O1-O15 (PROTOCOL section 15); PLAN section 8 proposes a
  simpler design. Runtime (analytic, serial / wall): A 5.1 / 2.1 h, B 44.6 / 18.2 h, C 728 / 574 h.
- **Study 5** (deep hedging): `docs/study5/PROTOCOL.md` + `PLAN.md`, revision 1 after Codex review round 1
  (`docs/review/codex-study5.md`, FAIL: 3 critical / 8 major / 2 minor; all 13 fixes applied, round 2
  NOT run, so the revision is UNREVIEWED). Data audit: `docs/study5/data-audit-spy-vix.md`. Open
  questions O1-O19 (PROTOCOL section 15). Runtime (GPU+CPU, analytic): low about 12 h, central about 37 h,
  high about 124 h; every scenario exceeds 8 h (hard stop 6 condition, needs a D-040-style human decision).
- Conservative `[auto]` readings the human must confirm: Study 5 success requires beating every frozen
  baseline (intersection-union per slot); same-close real-backtest variant removed; no post-freeze
  design-changing runtime fallback.
- Not done: Codex review of Study 5 round 2; separate review of the runtime estimates; addition 5 of the
  instruction (merge study2 into study3/study45, push of all three branches, `study2-results` tag) was not
  verified. Next: human answers O1-O15 / O1-O19, then S4-01 / S5-0. Do not start stage 2 before that.

## Study 3 stage 1: human review needed

Branch `study3` (from `study2` at d7945ed) holds only a DRAFT: [`docs/study3/PROTOCOL.md`](docs/study3/PROTOCOL.md),
[`docs/study3/PLAN.md`](docs/study3/PLAN.md), [`docs/study3/DECISIONS.md`](docs/study3/DECISIONS.md) (D-078).
Hypothesis: pretraining the A1a controllers on synthetic scenarios (G-B block bootstrap; G-V VAE only if it
beats G-B on a 2011-2012 quality gate; both fitted on 2006-2010 only) reduces their overfitting cost and
improves results versus A1a; new sealed markets (EWL, EWA, EWG, first eligible) decide. Nothing was
implemented, trained, downloaded, frozen or launched. Decisions needed (PROTOCOL section 12, O1-O10):
authorize implementation; confirmation-market mapping; quality-gate threshold; synthetic budget P and
pretrain-once vs per-fold; sealed data acquisition; Holm family; the [auto] numeric proposals.
Runtime (scenario estimates, formulas in PLAN.md section 4): pretrain-once configurations fit one overnight
(main run about 1.1-2.0 h; one confirmation market about 2.8 h); per-fold pretraining at P=10 would be about
15.7 h (main) and 17.1 h (K-like), over the 10 h target. Earliest feasible freeze, planning estimate: Fri
2026-11-27 if authorized Tue 2026-11-24; deadline Sun 2026-12-06. Recommendation (PLAN.md section 7): the draft is
not ready to implement (two Codex rounds returned FAIL; round-2 fixes unreviewed); conditional go after
O1-O10 are resolved, pretrain-once, P about 5; a simpler G-B-only design is proposed (PLAN.md section 8). **Stop here; do not implement before the human decides.**

## Final-phase progress (2026-11-23): Phases 1-2 done, Codex-reviewed

Phase 1: registered evaluation (RESULTS.md), tag `study2-results`, Codex review `docs/review/codex-phase1.md`
(verdict FAIL on two critical findings, all fixed). Phase 2 (post-hoc, no training): 2A volatility-managed
SPY, 2B robust static anchors (Michaud NOT executed: projected 5.5-6.1 h > 1 h rule), 2C governance note;
see `docs/study2/POSTHOC.md`, D-076/D-077, `docs/governance/agentic-research.md`.
**Push status:** `push.py` refuses: its guard requires both `*.key` (added, authorized) and `*.pem`
ignore patterns; `*.pem` was not authorized, so nothing was pushed. Commits are local on branch study2.

## Study 2 evaluation computed (final-phase Phase 1, 2026-11-23)

All Study 2 runs are complete (A1a released under D-067; K = EWC under D-072, 165/165, no gate;
forecaster 14/14). The registered evaluation is in [`docs/study2/RESULTS.md`](docs/study2/RESULTS.md)
with artifacts in `results/study2/evaluation/` (integrity audit, evaluation, independent numpy-only
recomputation; D-075). Labels: A1a = "hard stop 4 triggered; pre-registered leak checks passed;
released under D-067"; K = sleeve C EWC under D-072 (EWJ and EWU failed the split check; EWC
passed; selection by data eligibility only). Neutral summary: A1a Transformer minus 1/N anchor dSharpe -0.131
(CI -0.373..+0.121), dCEQ +0.019 (CI -0.018..+0.052); Holm-26 slot 2 (vs Study 1 A) null; K verdict
mixed/no support (Transformer dSharpe -0.282, Holm-2 p 0.096); forecaster: HAR-RV fallback stands.
Disclosed integrity items: forecaster manifest `dirty:true`; post-freeze tests under `tests/study2`
(incl. modified `test_seal.py`, D-074). No research number was recomputed with a different design.
Next in the final-phase instruction: Phase 2 post-hoc (plan in `docs/plans/study2-posthoc.md`),
Phase 3 synthesis, Phase 4 Study 3 stage-1 draft. LLM use this session: Claude Code (Opus/Sonnet
sub-agents) wrote scripts/study2_eval and the governance draft; Codex reviews only; the lead
re-verified key numbers against saved artifacts.

## HUMAN ACTION: K = EWC (D-072); launch prepared, not started (HISTORICAL: K has since run)

EWJ has a genuine snapshot split entry: **2016-11-07, ratio 0.25 (1-for-4 reverse)**. Its
original failed preflight and unseal receipt are preserved; the SPY error label was the correct
validation alias, not a mapping defect. D-072 [human] was recorded before opening alternatives.
EWU then failed the same unchanged check (**2016-11-07, ratio 0.5, 1-for-2 reverse**); EWC
passed the exact inherited preflight. Only eligibility verdicts/corporate actions were reported;
no return/performance statistics informed selection. No failed market was retried or repaired.

K is now the same A1a design with **sleeve C = EWC**, Linear/Transformer, seeds 0-4. All numerical
code/config/protocol/tags remain frozen. Explicit ticker, actual asset order, legacy input slot,
receipt and adapter hashes are recorded in
[`results/study2/eligibility/D072/`](results/study2/eligibility/D072/). No K run exists.
The human launch/resume command, on this host/checkout only, is:

```powershell
uv run python scripts/study2_launch_K.py --ticker EWC --human-launch
```

Status/stop: same path with `--ticker EWC --status` / `--ticker EWC --stop`. Wait for inactive
status before shutting down. Do not use `run_study2.ps1 -Step K` or any historical EWJ command.
EWC's eligibility-only unseal receipt is already recorded; do not run the old EWJ unseal command.
The original supervisor and RAM-maximized workers are retained (25% headroom, 1 GiB reserve,
cap 11, one CPU thread, float64). Close memory-heavy applications to allow more workers.
Plan: 154 production + 11 independent reference units. Existing estimate: ~1.37 h at 10 GiB
free or ~2.03 h at 5.17 GiB, plus unbenchmarked metadata-check overhead; no timing fit repeated.
Full corporate-action evidence, ordered receipts/verdicts and execution-binding explanation:
[`docs/study2/K-D072-eligibility.md`](docs/study2/K-D072-eligibility.md).

**Stop after preparation/commit/push. Do not launch K, retry EWJ/EWU, compute A1a evaluation or
start an independent next task.** Old commands below are historical and superseded.

## A1a released under D-067; evaluation pending (prior publication)

**hard stop 4 triggered; pre-registered leak checks passed; released under D-067**

The human explicitly authorized release on 2026-11-23 after checks (a)/(b) passed all 14 folds,
140 trained states and 722 decisions. Published 11:09:47 UTC (12:09:47 Bratislava):
[`results/study2/releases/A1a-D067/`](results/study2/releases/A1a-D067/) contains all 26 stitched
paths/722 weeks from 294 verified units, labeled summary, check (c), verbatim gate/metadata
archive, original file hashes and primary completion receipt. Canonical receipt:
`results/study2/primary_complete.json`; its identical archival copy is committed. Both explicitly
say `evaluation_computed:false`, `evaluation_status:pending`. No primary inference was computed.

Full publication details, all tripping-policy HAC coefficients/SEs and exposures:
[`docs/study2/a1a-D067-release.md`](docs/study2/a1a-D067-release.md). Existing check (c) is
re-published numerically unchanged: ensemble incremental SPY slopes 0.3045 / 0.3465 (MLP /
Transformer), annual intercepts -2.202 / -2.013 pp and mean SPY weights 73.63% / 81.44% versus
anchor 52.63%. The original run and BLOCKED are archived in place and unchanged, with no added
raw DONE/summary/stitched file; the old status may still say blocked. The separate released
summary/receipt is the current publication proof. Do not restart the raw run.

The D-067 task stopped after release, with K then sealed/unstarted. The human subsequently
opened EWJ and requested the D-072 eligibility sequence above. A1a evaluation remains pending;
the old EWJ launch commands below are suspended and superseded.

## HUMAN ACTION: Study 2 runs (prior preparation; suspended)

**D-067 [human, 2026-11-23] accepted before research launch.** Full independent audit:
[`docs/audit-claude-full.md`](docs/audit-claude-full.md), merged unchanged from 27b7189.
Outside the requested unchanged audit import, this session changes documentation only:
no research launch, unseal, audit-script execution, test-period performance statistic,
or production-source/config/protocol/lock/tag change.
The prior authorized scratch fitted the 2013 fold and saved reference arrays/timing only;
`performance_computed:false` remains disclosed. The existing D-067 [auto] is preserved;
the new human entry is distinguished by date and provenance in the Study 2 decision log.

**Ready for human launch on this host only.** Branch `study2`, tag `study2-freeze` (89cf82c);
frozen numerical
source/config commit 253abc4, verified in `docs/study2/freeze.json`. D-066 [human] is recorded.
A1a uses equal A/B/C, all four models, seeds 0–4, lambda 0.5. K uses A1a with C=EWJ,
Linear/Transformer, seeds 0–4. A1b/A1c are withdrawn: registered, not executed; EWU/EWC stay sealed.

From the repository root, start A1a (the same command resumes after a planned stop):

```powershell
powershell -NoProfile -File scripts/run_study2.ps1 -Step A1a -HumanLaunch
```

Status/stop; wait for `active: false` before shutting down:

```powershell
powershell -NoProfile -File scripts/run_study2.ps1 -Step A1a -Status
powershell -NoProfile -File scripts/run_study2.ps1 -Step A1a -Stop
```

Only after A1a finishes all jobs, hashes, first-fold comparison, stitching and suspicious-result
gates does it normally write the primary completion receipt. If hard stop 4 trips, follow
the D-067 review below and keep EWJ sealed until the human releases A1a. No automatic bypass
or release path is added by this documentation task. After valid completion/release and the
required completion proof, explicitly unseal EWJ and start K:

```powershell
uv run python -m aatc.study2.data unseal --confirm K-EWJ-after-primary
uv run python scripts/study2_launch_K.py --human-launch
```

Finally, optional independent forecast evaluation on this measured RTX3050 machine:

```powershell
uv sync --project environments/study2-forecaster --frozen
powershell -NoProfile -File scripts/run_study2.ps1 -Step forecaster-evaluation -HumanLaunch
```

**K must use `scripts/study2_launch_K.py` only, pinned by c4db684 (post-freeze D-070). Never
launch K through `run_study2.ps1 -Step K`.**
K status/stop: `uv run python scripts/study2_launch_K.py --status` / `--stop`. Its guarded
entry inherits the original schema, calendar, corporate-action and TR checks after explicit
unseal and refuses training if they fail. Optional forecast status/stop uses its corresponding
`-Step forecaster-evaluation` with `-Status`/`-Stop`. Resume with the original start command.
All Study 2 runs stay on LAPTOP-N7STKSEP in this checkout; no host/clone transfer. M2: the frozen
data/snapshot/manifest.json hash depends on its current CRLF bytes; other clones fail closed.
Do not normalize or re-checkout it. Fix the reproduction path after runs, with an erratum and
preserved original provenance. The Windows supervisor provides full-tree stop, exclusive locking,
atomic publication,
session timing/lower bounds, and idle-sleep inhibition only while active. Real starts require
an explicit human-launch flag. A recorded BLOCKED/data gate cannot be bypassed with resume.

| Projection on this laptop | A1a | K |
|---|---:|---:|
| 10 GiB free RAM | 1.38 h | 1.37 h |
| 5.17 GiB free at estimate time | 1.98 h | 2.03 h |

Mandatory total at 10GiB is **2.75h < 40h**. Optional forecasts:
**0.353h (21.2min) < 2h**, eligible but not executed.
Runtime estimates use the independent 2013 scratch: 21/21 units, 351 training rows,
52 held-out weeks, 148.281s wall, 616.2MiB peak per worker; all hashes/common inputs
verified, no partial output, **no OOS performance statistic computed**. Method: measured
per-model costs/peaks, row growth, time margin and K accounting/reference overhead, with RAM
scenarios in `docs/study2/runtime-D066.json`. These are estimates, not performance results.

Freeing memory-heavy applications can increase parallelism. Workers use measured peaks,
25% headroom, 1GiB reserve, ceiling 11, one CPU thread; later folds are measured again.
Do not run duplicate instances. The scratch session recorded 4.94 GiB free; 5.17 GiB is the
later estimate-time RAM sample (m12). K creates its own independent first-fold reference
automatically on this host. Full setup and commands: `docs/study2/LAUNCH.md`.

Completed: corrected inherited controls 28/28 once; dev grid 72/72 (31.15min); selected controls 28/28
once; canonical source/data/gate freeze; five supervisor stop/resume/worker-identity cases;
A1a/K trained-state poisoning; complete synthetic stitching/primary-receipt acceptance.
The independent audit is accepted: -7.5 synthetic QLIKE is a budget artifact, not LSTM skill;
use its sufficient-budget comparisons and +0.026 oracle headroom. HAR fallback stands.
The risk oracle has low power at lambda 0.5, and learned A1b acts opposite in 14/20 despite
perfect synthetic VIX. No control was retried to reinstate it and lambda was not changed.

**No real walk-forward, unseal or optional OOS forecast evaluation was launched by the agent.**
A1 remains designed after Study1 test results; 2013–2026 evidence is weaker and the sealed
C-only EWJ confirmation is decisive under that narrower design. All Study1/main/v1.1/default
CPU files, frozen tests, final artifacts and the original independent audit bytes stay untouched.
Final quality/publication details are in the latest session log; no automatic next training action.

### D-067 major findings: pre-committed handling

M1: a learned tilt away from the 1/N-centred placebo can trigger hard stop 4 for economic reasons.
The frozen per-policy/per-seed Sharpe and CEQ gates remain unchanged. A plausible explanation
does not establish absence of leakage. For any A1a or K trip, keep results withheld and preserve
the original BLOCKED evidence. Before any human release:

1. For **every tripping fold**, poison all real data after its training end; its training arrays,
   normalizers and trained parameters must remain bit-identical. Keep complete evidence for all
   implicated policies/folds; do not select a favourable subset.
2. Check causal timing of **all inputs at the tripping decisions**, including quote availability
   at decision close and next-open execution.
3. Show exposure attribution: HAC regression of the tripping policy's weekly return difference
   versus its 1/N anchor on SPY weekly excess returns, plus average sleeve weights and comparison
   with SPY and 60/40. This is explanatory reporting, not a replacement gate.

If 1 and 2 pass, **the human** releases the withheld results, with item 3 shown, using exactly:
**"hard stop 4 triggered; pre-registered leak checks passed; released under D-067"**.
If either fails, results remain withheld and the failure is reported. K may proceed only after
release of a blocked A1a result; a K trip requires the same checks and human release. This task
adds documentation only: no automated release, forged receipt or deletion of BLOCKED evidence.

M2: all runs remain on this host; the CRLF-specific manifest hash fails closed elsewhere.
Reproduction repair is post-run work, documented as an erratum, without rewriting freeze history.
M3: guarded K launch only via the c4db684 script; its outside-freeze status is disclosed and its
latched data checks must not be bypassed. No source/config/protocol/lock/tag fix is made now.

### Full-audit minor findings: post-run cleanup and disclosure

All 17 findings from audit section 5 are retained below. Cleanup does not authorize retuning,
editing frozen evidence, or changing the current execution path before the runs.

| ID | Finding and deferred handling |
|---|---|
| m1 | Corrected-control evidence was generated at d469a7c with a dirty tree; audit reruns on frozen code were bit-identical. Preserve both provenance and independent reproduction evidence. |
| m2 | Study 2 records but does not reject a dirty tree; freeze hashes cover frozen files only. Review enforcement after runs; keep run provenance explicit. |
| m3 | Completion/unseal receipts are software checks, not cryptographic access control; tracked sealed files can be decoded by a bypassing reader. Disclose the software seal and review enforcement after runs; no manual receipt forgery. |
| m4 | Real K inherited data checks cannot be verified while EWJ is sealed. Run them only after authorized unseal through the guarded launcher; a failure stops K before fitting, without repair or substitution. |
| m5 | Final A1a-versus-A comparison, secondary Holm-26, K Holm family and report code are absent. Implement/report after runs under the frozen families; primary output alone is not the full report. |
| m6 | Study 1 five- and ten-seed ensembles differ. Frozen protocol section 0 already requires the matched seeds 0-4 A comparison and retention of the ten-seed reference; label both and derive the former from committed allocations only at final comparison. Do not choose after outcomes. |
| m7 | Linear and Linear-flat are deterministic across seeds; each five-seed ensemble is one distinct model and calibration seed losses repeat. Disclose this in reporting. |
| m8 | Dev Transformer selection is noisy and hits grid boundaries (maximum learning rate, minimum epochs). Preserve the dev evidence and disclose selection uncertainty; no retuning. |
| m9 | Transformer-above-MLP sequence gate is weak evidence of absolute sequence skill. Disclose the limitation; keep the frozen gate. |
| m10 | Authorized scratch already fitted 2013 and contains OOS allocation arrays, but no performance statistic was computed. Preserve that distinction and the timing/hash-only evidence. |
| m11 | Stop without owner.json raises FileNotFoundError; combining status and stop makes status win. Use separate documented commands now; defer software cleanup. |
| m12 | 5.17 GiB is estimate-time RAM, while scratch recorded 4.94 GiB. Freeze tag predates launch_K.py/LAUNCH/runtime artifacts. Clarify measurement labels and post-freeze provenance; preserve the tag. |
| m13 | Optional forecasts lack end-to-end/poison coverage for fit_year; summary always sets passed=true; HAR flooring lacks counts; year ordering relies on directory names. No leakage found on review; DM/Holm correct; no policy dependency. Review and disclose these limitations after runs, without changing the registered budget or endpoints. |
| m14 | align_vix understates age for off-calendar quotes; unused by A1a/K. Defer the fix and regression coverage. |
| m15 | Study 1 evaluation used a dirty tree; non-frozen test_report.py changed from v1.0 to v1.1. Preserve provenance and the audit's reproduced results; no Study 1 edits. |
| m16 | Lambda 0.5 inherits Study 1's grid-edge selection and unreachable dev static-volatility target. Disclose; keep lambda fixed. |
| m17 | A1b/A1c withdrawal followed the failed Linear risk control; A1a/K design follows public Study 1 test results. Preserve prominent design-leakage disclosure and registered/unexecuted status. |

## Study 1 human to-do (preserved)

- Fill in team names in the report title block (`posthoc/editorial.json`, then rebuild/execute).
- Complete the Team verification text in `docs/LLM_USE.md` and `llm_use.md` from actual human checks.
- Review the [auto] decisions, particularly D-048–D-050; both original D-018 entries are retained.
- Rehearse the presentation using `docs/presentation/slides_outline.md` and `qa_prep.md`.

## v1.1 final polish complete

Post-hoc exploratory (not pre-registered), authorized by D-047 [human]. All five stages complete.
Next task: none; stop after v1.1 publication. Report: `notebooks/report.ipynb` / `report.html`;
new analyses: `results/final/posthoc/`; presentation: `docs/presentation/`. PDF export tools were
unavailable; README contains browser print-to-PDF steps. No slide file was created.
All v1.0 artifact bytes and original numerical source hashes pass preservation checks.

Stage 1 results: Transformer minus SPY Sharpe -0.164178 (paired CI [-0.312419, -0.046937]);
static minus SPY -0.196146 ([-0.377922, -0.048176]). Descriptive timing/tilt Sharpe components
-0.023152/+0.055120; fold means use OOS weights and are not tradable. Transformer mean L1
intensity 0.475188 versus placebo mean 0.182329, above all draws: the registered null is not
intensity matched. This descriptive rank is not a registered performance-placebo percentile.
No research fit or training command was run; frozen performance hard-stop checks remain passed.

Transformer-minus-SPY annualized CEQ is -3.379642 pp (CI [-5.559525, -1.643516]); static-minus-SPY
is -3.719489 pp ([-6.413987, -1.438416]). Timing/tilt CEQ differences are -0.059904/+0.399751 pp.
Transformer HAC annualized intercept +0.212868 pp (SE 0.812059), slope +0.006858 (SE 0.026795);
Linear +0.335251 pp (SE 1.239969), slope -0.051095 (SE 0.042558), Bartlett lag eight.
Case-year C-to-A move counts Transformer/static/Linear: 25/0/18; mean A weights
0.142738/0.000049/0.211023, mean C weights 0.857262/0.999907/0.765981. Full fold-anchor IS/OOS
diagnostics are retained without refitting. These are descriptive findings, not strategy selection.

Offline fresh-clone installation and report-only execution passed without raw runs or downloads;
the clone was removed. Evidence: `results/final/posthoc/fresh_clone.json` (source b057dd0).
Original/supplementary artifact inventories remain separate; `docs/release_v1_1.json` covers
exports and nested inventories; `docs/release_v1_1_audit.json` records preservation checks.

## Project complete — T00–T13 (v1.0)

Final report: `notebooks/report.ipynb` (executed, final artifacts only). Reproduction and results:
`README.md`; all final raw-byte hashes: `results/final/artifacts.json`; validation record:
`results/final/verification.json`. Final release tags: **m7** and **v1.0**. No hard stop remains.

Human reported "T10 finished" on 2026-11-22. Independent audit passed for production run
`20261120T214021068584Z_3b073a5`: 14 folds × 4 admitted models × 10 seeds = 560 complete jobs;
700 artifact hashes; 40 raw fold-2013 dtype/shape/C-order byte comparisons against original scratch;
all seed ensembles, targets, stitching and exact continuous simulator replay (52 paths, 722 weeks).
Run bytes and modification times are unchanged; no training was rerun. Audit code:
`scripts/diagnostics/verify_t10.py`; committed provenance/timing: `results/t10_manifest_summary.json`.

### T10 deliberate stops and timing (Europe/Bratislava, UTC+01:00)

| Session prefix | Start | Last observed progress / end | Fold / complete jobs | Duration evidence |
|---|---|---|---|---|
| e92a1cb4 | Nov 20 22:40:20.886 | Nov 20 22:40:39.957; lost before 22:42:19.893 | 2013 / 20 | ≥19.071420 s; end unknown |
| c3a0c2ce | Nov 20 22:42:19.924 | Nov 21 07:21:10.221; lost before 09:23:31.449 | 2026 / 558 | ≥31,130.296561 s; end unknown |
| 609a13ff | Nov 21 09:23:32.810 | Nov 21 09:23:42.003; lost before 23:00:52.775 | 2026 / 558 | ≥9.193363 s; end unknown |
| 0f5dfcd2 | Nov 21 23:00:53.171 | Nov 21 23:22:10.041 complete | 2026 / 560 | 1,276.859323 s |

**Total evidenced session wall time ≥32,435.420667 s (9.009839 h)**, adding last-progress lower
bounds to the final session's monotonic duration. Calendar span including downtime is 24h 41m 49s;
it is not compute time. Immutable completion.json's narrower 1,275.521904 s lower bound covers
only the successful command before final end publication; it omits three lost sessions. Preserve it.

**Human clarification (2026-11-22): these were deliberate training stops because the laptop needed
to be turned off, not accidental crashes.** The saved sessions show termination bypassing Python
finally; exact stop times remain unknown. There is no evidence of OOM or battery failure. The
last-stop cache contains only "Jobs remaining: 0/560" without a timestamp/reason and cannot date
the earlier stops. No files outside the repository were accessed. Retain the lower bound; the
human supplied the cause, while the manifests/logs supplied timing and completeness evidence.

**No partial output used:** all 560 published seed archives and hash inventories passed, every
ensemble/position and saved simulator field reproduces exactly. Source review confirms fsync then
atomic exclusive publication; resume reads only complete published seeds, ignores staging and
refits unpublished jobs from scratch. Final resume starts at 558 and publishes the remaining two.
Frozen protocol hash is `f185880f943fedd5fd583e6ded6407b745af73a7ac963a1000f7b790615133f9`;
data hash `8780f8b6ae867138557c0182354508ad8a2559b9579932f052d90faca1f92735`;
source `3b073a59c7b0afb897f54fefe292b00b28b3e10a`, clean at launch, CPU/float64/one thread.
Completed-fold pools were 8/7/6/6/6/5/5/5/5/4/4/4/4/2; session plans retain partial-fold pools too.

### Archived T10 human-launch instructions (completed)

T09 is done: **D-040 [human], 2026-11-20** resolves hard stop 6 for T10 only. The human authorizes
a multi-session run exceeding eight hours; all frozen research settings remain unchanged.
**Real T10 has not been launched by the agent.** Free RAM, close VS Code/other applications, then
run this exact command from a plain PowerShell window (works from any directory):

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "C:\_Programming\_GitHub\AI in finance\scripts\run_t10.ps1"
```

The same command starts a new T10 or resumes its existing run_id, skipping complete seeds/folds.
Keep the source tree clean and at the same commit until T10 finishes. The wrapper checks the
lock, prints live free
RAM/estimated hours, waits for Enter below 6 GiB, temporarily prevents idle system sleep and
restores normal sleep when it exits. A second active controller/launcher is refused. A stale
owner record is recovered only after acquiring the OS lease and checking PID creation identity;
the persistent lock file is never deleted. Progress: `results/cache/t10-progress.log`.

**Stop:** press Ctrl+C in the running window, close that window, or from another PowerShell run:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "C:\_Programming\_GitHub\AI in finance\scripts\run_t10.ps1" -Stop
```

The supervisor stops dispatch by terminating its Windows Job Object, including every worker
and resource tracker. The controller joins the job while suspended, before executing any code;
the non-inherited job handle also kills the full tree if the supervisor itself is killed.
Complete atomic outputs survive. The remaining-job count and
`safe to resume: run the same command again` are printed. Window-close reporting is also copied
to `results/cache/t10-last-stop.txt` before the console disappears (a forced process kill cannot
run a reporting callback). No unrelated Python processes are terminated.

**Resume:** repeat the exact start command above; completed seeds/folds are skipped.

**Status (read-only; safe in another window):**

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "C:\_Programming\_GitHub\AI in finance\scripts\t10_status.ps1"
```

This prints run_id, overall/per-fold counts, current fold, active-process state, known elapsed
session time and rough ETA from saved measurements/current free RAM. It never creates/clears a
lock or modifies an output. Unknown crash time is labeled as a lower bound. DONE requires full
completion, hashes and the 2013 check; all seed jobs finished before stitching is shown as
`JOBS DONE; final stitching/verification pending`. JSON status: `uv run aatc t10 --status`.

After the human writes **"T10 finished"**, the agent must first verify all 14 folds x 4 admitted
models x 10 seeds (560 jobs), hashes, stitching and the successful fold-2013 byte comparison.
Then record run_id/wall time/manifest summary, mark T10 done/tag m5 and continue T11-T13.
Do not launch real T10 or continue evaluation during the preparation session.

# HANDOVER

## Implementation after second review (Codex / GPT-6)

Worktree `egor/family-l` only. Finding 5 confirmed with three failing synthetic
resume tests, then fixed: L-bearing manifests require the complete package schema
and environment-lock digest; historical core manifests retain narrow compatibility.
Finding 2 confirmed with four failing manifest/stamp probes, then fixed for both
receipt issuance and consumption. Receipts bind the clean manifest's source SHA
and byte digest, with all planned units checked against it and both locks.
Finding 5 passed format/lint/mypy and 721 fast tests after commit `1accece`.
Finding 2 passed format/lint/mypy and 725 fast tests after commit `e03ea8e`.
Findings 1 and 6 confirmed with eight failing synthetic provenance/pre-write probes.
The initial L-A to L-B transition now requires complete clean tuning provenance,
including an explicit non-scratch stamp, and validates the proposed lock in memory
before writing YAML or lock. Core locked files and recipes remain unchanged.
Findings 1/6 passed format/lint/mypy and 734 fast tests after commit `3b7cd10`.
Findings 3/13 confirmed by three failing synthetic reporting tests, then fixed:
six registered Family L directions only; descriptive pre-test output without
rejection labels in any family; fixed ladder ranks with empty excluded rows.
Synthetic comparisons verify unchanged test-phase primary, M and S calculations.
The reporting commit's 737 fast tests and mypy/format passed; its lint check found
one unused test import, removed in this follow-up. Finding 9 reproduced missing
`study1-extra`/`study10` additions; explicit glob pathspec and untracked/index/HEAD
regressions fix the guard. Finding 4 reproduced misleading D-120 language and is
corrected outside locked files. Findings 8/10/11/12 and the owner-supplied noise-cost
observation are documented only in `docs/study5/IMPLEMENTATION_NOTES.md`.
Commit `9127ee3` passed format/lint/mypy and 742 fast tests. Finding 7 reproduced
five stale/missing runtime entries; the estimator now counts every current plan,
including 59 tuning_l, 120 controls_l, 570 pre-test and 1352 walk-forward units,
and records the owner-reported 8225 s / 360-unit core controls measurement.
Family L throughput is explicitly unmeasured; core 6.59 h does not certify the
combined walk-forward meets the eight-hour gate. No new timing run was performed.

Second-review disposition: 1/2/3/4/5/6/7/9/13 confirmed + fixed with retained
regressions; 8/10/11/12 documented only as requested. Core controls are reported
by the owner as all nine passed, no exclusions; those artifacts were not opened
or changed. Do not launch research runs as part of this implementation session.
Runtime commit `13a9915` passed format/lint/mypy and 748 fast tests.
Final bypass probes also reproduced (a) the alternate lock CLI skipping tuning
provenance and (b) a top-level `results/study1-extra.json` addition escaping the
directory glob. The alternate CLI now delegates to the validated freezer, and
the guard covers both prefix files and descendants. Regressions cover both CLI
success/refusal and untracked/index/HEAD preservation checks.
No research run launched or outcome artifact opened. The second-review implementation is complete.

Living status document. The agent reads it at the start of every session and updates it after
every task. A fresh thread must be able to resume from this file alone.
If the agent hits a hard stop, it puts a `## ⛔ BLOCKED` section at the very top of this file.

---

## Current state

- **Last updated:** 2026-11-22 by Codex (GPT-6)
- **Next task:** none — project complete
- **Protocol:** FROZEN v1.0; tag protocol-freeze; never edit protocol/YAML/lock
- **Data snapshot:** downloaded and verified; ETF dates 2005-01-03 through 2026-11-13 (5,502 each)
- **Latest run_id:** 20261120T214021068584Z_3b073a5 (production T10 complete and verified)

### Archived preparation: T09 done; T10 prepared for human execution

Implementation commit 3894da2 and runtime evidence 73da92d are pushed. The single scratch fold
and resource-only extrapolation completed; the human resolved the correctly raised >8h stop
in D-040. Do not repeat the probe, overwrite evidence, resume the scratch run or launch T10
automatically. The original blocker is archived verbatim in the session log below.

`aatc t10` uses an OS-held exclusive lock, same-run automatic discovery and atomic exclusive
seed/fold outputs. Incomplete publication files stay in ignored cache staging and are redone;
complete outputs are skipped and hashed. RAM is sampled at each fold start using the existing
T09 measured-peak estimator and unchanged frozen budget rule: CPU/float64/one torch thread,
ceiling 11, 25% per-worker headroom, 1 GiB reserve. Each immutable session records start/end,
host, free RAM and worker plans (including partial-fold attempts). An uncatchable crash has an
explicitly unknown end time and a recovery/detection record on next start, never a fabricated time.

After fold 2013 finishes, before any 2014 training, every raw per-seed allocation is compared
byte-for-byte (dtype/shape/C-order bytes) with scratch run 20261120T181513865292Z_3894da2. A
mismatch stops the run; no performance metric is computed by the check. Successful evidence is
`checks/fold2013.json`. Every completed fold and the stitched completion record carry SHA256
artifact inventories. No research setting, frozen protocol/lock, seed/epoch or frozen judge changed.

### Full T10 runtime from saved T09 measurements only (D-040)

| Free RAM at every fold start | Estimated full hours | Workers: 2013 / 2026 |
|---|---:|---:|
| 4 GiB | 31.514026 | 3 / 1 |
| 6 GiB | 16.774002 | 6 / 2 |
| 8 GiB | 11.938330 | 8 / 3 |
| 10 GiB | 8.951611 | 10 / 4 |
| 12 GiB | 7.865083 | 11 / 6 |

Computed by `aatc.walkforward.saved_runtime` using only runtime_probe.json and
runtime_estimate.json: unchanged all-seed mean timings/peak/row counts, existing scheduling and
memory estimator, measured setup/overhead and 25% timing margin. Only the hypothetical initial
free-RAM budget replaces the old 3.616-GiB cap; no new probe. Total RAM saved in the probe is
16,780,496,896 bytes (15.628 GiB). These are full-run resource forecasts assuming constant free
RAM, not promises; real free RAM and actual N are recorded anew each session/fold. The original
35.24090156-hour estimate and probe files remain unchanged.

Initial T10 preparation acceptance (88dae24): **28 targeted tests passed/233.50 s**, coverage **96%**;
fast **181 passed/57.86 s**. Format/lint/strict mypy (32 source files), PowerShell parser and
ASCII checks pass. Synthetic tests cover serial/parallel interruption, OOM, immutable same-run
resume, one/two-worker byte identity, mismatch stops, hashes, session recovery and continuous
stitching/golden/future poisoning. One expected joblib warning reports cancelled in-flight jobs
in the explicit abort test. The existing 30 pandas weekday deprecation warnings are unchanged.

Current launcher additions (D-041): **185 fast tests passed/23.02 s**, **36 targeted tests
passed/196.81 s**, walkforward.py coverage **96%**. Native Windows process-tree tests, concurrent
reader/owner updates, consistent status during completion, ASCII/PowerShell 5.1 parser,
format/lint/strict mypy and immutable-output checks pass. Real T10 is still unstarted.

Historical T09 acceptance before D-040: guards/mini/poisoning/runtime tests **8 passed/78.65 s**, walkforward.py
coverage **93%**; fast **166 passed/49.45 s** (concurrent targeted jobs), format/lint/strict mypy
(32 source files) pass. Full mini allocations are bit-identical with one/two workers; golden has
20 synthetic policies, unchanged in subsequent checks. Frozen judges/protocol/lock untouched.

### T08 freeze complete

T07 is complete and pushed as 1bdb958 (tag m4). T08 mechanically copied lambda and all four
optimizer/epoch selections, keeping prior exclusions. Full suite: **193 passed in 393.73 s**;
fast: 161 passed/16.38 s; format/lint/strict mypy pass. Lock SHA256:
`f185880f943fedd5fd583e6ded6407b745af73a7ac963a1000f7b790615133f9`.
No real OOS evaluation. Latest human worker steering maximizes the pool within available RAM,
ceiling 11, 25% worker headroom and 1 GiB reserve (D-035). T08 controls used nine workers; every
raw metric is bit-identical to T07's eight-worker run. results/controls/t08.json records actual
execution/memory metadata and full-suite wall scope. T09 must measure real-fold memory, test
full mini worker equivalence and enforce the >8h estimated full-runtime hard stop. Protocol, YAML
and lock are frozen from publication; no further edits.

### Archived T07 calibration and final control gate

Implementation commit `bf5989d` is pushed. Calibration completed 2026-11-20 18:32:05 local time:
all 72 trajectories and 72 seed-mean candidate rows saved; 49.9 minutes in joblib, four workers.
Do not repeat calibration or delete/overwrite any results. Immutable results: epochs.json,
trajectories/*.json, full grid.csv and selected.md under results/calibration/. Retrospective
manifest.json records original execution/source/data provenance and the safe-resume exception.

The one mandated post-calibration control run completed: **12 passed in 365.91 s**, command
`uv run pytest tests/integration/test_controls.py -q --tb=short --no-cov --control-calibration results/calibration/epochs.json`,
using eight joblib workers for parallel controls. Full raw outcomes, failures/exclusions, execution
metadata and provenance are archived in results/controls/t07.json. Gate passed with no further
exclusions: Linear, MLP, Transformer and Linear-flat admitted; MLP-flat and LSTM stay excluded.
Do not repeat calibration, try runner-up settings or retry failed models. T08 may now proceed.

Human worker amendment (2026-11-20 18:29): Win32_ComputerSystem.TotalPhysicalMemory =
16,780,496,896 bytes (15.628 GiB); installed modules total 17,179,869,184 bytes (16 GiB).
Initially chose the conservative below-16-GiB fallback N=6. The human then asked for 8/10 safely;
measured worker peak working sets were 517-520 MiB, with 5.745 GiB RAM free. Eight was used for
T07 controls. Latest human steering maximizes workers within RAM (D-035), ceiling eleven,
CPU/float64/one torch thread. Check larger walk-forward fold memory before launching the pool.
The then-active 70/72 calibration finished with its original four workers: cached signatures include
the worker setting and source hashes, and exclusive JSON writes are not atomic, so changing the
setup cannot safely resume this active run without a provenance migration. No process interruption
or result deletion. The YAML ceiling is now eleven with a runtime RAM budget; execution metadata is in new calibration
reports and controls. Saved cheap Linear trajectory replay with eight workers was **bit-identical**
in every train/validation checkpoint loss (worker_replay.json), CPU/float64/one torch thread checked.
New two-seed Transformer unit regression verifies bit-identical allocations with one/two workers;
T09's full synthetic mini-walk-forward equality now passes. D-034 records the execution
change; no research setting was changed to gain admission.

## Tasks

| Task | Title | Status | Commit | Notes |
|---|---|---|---|---|
| T00 | Foundation | done | tag m0 | config, guarded views, CLI and fixtures |
| T01 | Data | done | tag m1 | verified committed snapshot, 5,497 IRX rows |
| T02 | Schedule + simulator: tests first | done | see frozen table | 20 expected stub failures |
| T03 | Schedule + simulator: implementation | done | tag m2 | frozen judges pass |
| T04 | Sleeves, static policies, dev diagnostics, λ | done | tag m3 | lambda 0.5; dev diagnostics committed |
| T05 | Features + normalizer (test-first) | done | frozen 4e2ae9d; implementation follows | sample start 2006-04-07 |
| T06 | Models, trainer, controls | done | afc801d | MLP-flat/LSTM excluded; four admitted models; controls archived |
| T07 | Optimizer and epoch calibration | done | tag m4; implementation bf5989d | full grid retained; calibrated gate passed with four admitted models |
| T08 | Protocol freeze | done | tag protocol-freeze | v1.0 locked; full suite 193 passed; no real OOS evaluation |
| T09 | Walk-forward implementation | done | implementation 3894da2; evidence 73da92d | runtime hard stop resolved by D-040 [human] for T10 only |
| T10 | Walk-forward real run | done | tag m5 | 560 jobs, hashes/bytes/stitching verified; timing lower bound ≥9.009839 h |
| T11 | Primary evaluation | done | this session | all paths/vertices/exclusions, paired CIs and registered placebo |
| T12 | Robustness + 2022 case study | done | tag m6 | all costs/weekdays/seeds/folds; hard stop 4 passed; no Transformer B-to-A shift in 2022 |
| T13 | Report, reproducibility, final review | done | tags m7 / v1.0 | executed report, reproduction, LLM disclosure; full 240/fast 196 pass |

## Frozen test commits

| Task | Commit | Test files |
|---|---|---|
| T02 | c6f429dff1033afd2021104039ab1c8bfbb846cc | tests/unit/test_schedule.py; tests/unit/test_simulator.py; tests/property/test_accounting.py; tests/slow/test_real_schedule.py; tests/reference/__init__.py; tests/reference/loop_simulator.py; tests/reference/share_simulator.py |
| T05 | 4e2ae9df2b170323ef4ee85cddcf6b8d808ec287 | tests/unit/test_features.py; tests/leakage/test_feature_poisoning.py |

## Key numbers (filled as they become available)

- T07 fixed dev-validation selections (mean loss over seeds 0-2; full grid retained):

  | Model | lr | Weight decay | Epochs | Mean validation loss |
  |---|---:|---:|---:|---:|
  | Linear | 0.01 | 0.01 | 100 | -0.0021100527241010745 |
  | MLP | 0.01 | 0.01 | 1000 | -0.0018329825529213714 |
  | Transformer | 0.001 | 0.0001 | 1000 | -0.00175909155054104 |
  | Linear-flat | 0.001 | 0.0001 | 100 | -0.0020173804845892351 |

  Post-calibration gate passed once with these settings (12 tests, 365.91 s). Transformer sequence
  delta Sharpe +1.972597250926261 versus MLP -0.000024052067797042387; required last-day deltas:
  Linear +4.406756259603891 and MLP +5.514910500569823. Linear noise mean -0.09129219522280864,
  SE 0.031988398250234036 (one-sided pass). Existing exclusions unchanged. results/controls/t07.json
  retains every raw outcome, including MLP-flat/LSTM failures. Fast suite: 160 passed in 22.30 s.
- T06 v0.11: 12 tests passed in the single full-file run (1451.85 s), with failed optional-model
  outcomes preserved as exclusions. Admitted: Linear, MLP, Transformer, Linear-flat. Excluded:
  MLP-flat (overfit), LSTM (overfit and sequence). MLP-flat exact vertex share 1.0 (30/30), all
  projection Jacobian ranks 0. Transformer sequence delta Sharpe +2.084977977774355; LSTM and
  last-day MLP -0.000024052067797042387. LSTM noise mean -0.1042242811100175, SE
  0.07969408262740277 (one-sided pass). Full raw results: results/controls/t06.json.
  Final fast suite after recording exclusions: 155 passed in 45.47 s. T07 calibrates four models.
- Pure-noise finding (v0.10, retained under v0.11): mean delta Sharpe -0.08609723114106867,
  SE 0.03604284218823668 over 20 synthetic datasets: **overfitting cost on pure noise**. The
  human-authorized one-sided leakage criterion accepts this negative result; it is not erased.
- Real dev-period static-optimal at calibrated lambda 0.5: logits
  [5.314340756679955, 3.2448481162821072, -4.510119878764404]; allocation (A, B, C)
  [0.8878598150181337, 0.11209214140223, 0.00004804357963629638]. The lambda rule selected the
  lower grid boundary (0.5): 8.555542782899689 % net volatility < 10 % target. This is the real
  dev fit, distinct from the nearly vertex-valued synthetic sequence-control anchor.
- v0.10 controls (T06 amendment): Step A 5 pass/4 fail; Step B 7 pass/2 fail. Sequence Transformer
  delta Sharpe changes from -0.000024052067797042387 (A, tied with MLP) to +2.084977977774355 (A+B);
  MLP stays -0.000024052067797042387. Transformer overfit loss changes from -0.004177698780949755
  to -0.014859334998012102. MLP-flat overfit stays -0.004177698780949755 (fails >0.001 improvement).
  Last-day deltas pass unchanged between A/B: Linear 4.362600806139436, MLP 5.4979512149268.
  Noise (20 datasets) mean -0.08609723114106867, SE 0.03604284218823668, fails the fixed ±2 SE
  criterion in both steps. All five overfit losses and all individual noise results are preserved
  in docs/plans/T06-amendment.md and scripts/diagnostics/t06_v010_step_{a,b}.json. No real OOS results.
- Sample start date (T05): 2006-04-07 (first complete Friday sequence, computed from snapshot);
  1,076 complete Friday windows of shape [60,35] including non-evaluable terminal decisions.
- Original v0.9 control results (T06, historical): all five overfit checks passed (static loss -0.004177423331876596):
  Linear -0.015786350801046158; MLP -0.025372202153835347;
  Transformer -0.025376931450972917; Linear-flat -0.021370694726209036;
  MLP-flat -0.02516721825891949.
  Last-day OOS delta Sharpe: Linear 2.722311517869211; MLP 17.142429133185182 (both pass >0.5).
  Sequence OOS delta Sharpe: Transformer -0.00002402868599715724 vs MLP
  -0.000023233712254225325 (FAIL). Noise control (diagnosis verification, 20 datasets): mean
  -0.09268476894287789, SE 0.04688568969572983 (within ±2 SE, pass).
  All numbers are synthetic controls only; see T06-diagnosis.md for oracle and checkpoint results.
- λ and epochs (T04, T07, frozen in T08): lambda 0.5 selected mechanically from the fixed grid;
  dev static net volatility 8.5555 %; risk-matched passive SPY weight 0.44258954151191454;
  epoch/optimizer selections above passed the control gate and were mechanically frozen in T08;
  the final protocol is v1.0 after the human-authorized pre-freeze amendments.
- Runtime estimate (T09): 35.24090156153777 h (>8h hard stop), first fold 1694.1814064999926 s;
  all-seed mean seconds: Linear 1.86073009, MLP 8.89816708, Transformer 442.81599219,
  Linear-flat 0.29883919. Worker peak 679.55 MiB; initial 3 workers, projected 1-3 under measured
  RAM. Full method and fold table in results/runtime_estimate.json. T10 not started.
- Primary estimates, neutral wording (T11):
  Transformer ensemble minus static-optimal: ΔSharpe **+0.031967806**, 95% paired stationary
  bootstrap CI **[-0.075696403, +0.137547882]** (mean block 8); annualized ΔCEQ
  **+0.003398472** (+0.339847 percentage points), CI **[-0.012368890, +0.018025958]**.
  Both intervals include zero. Placebo percentiles: **86.5% / 97.5%**, respectively. Sensitivities
  4/13 weeks retain intervals spanning zero. All 52 saved OOS policy/seed paths pass ΔSharpe ≤0.5
  versus static; both primary percentiles ≤99%, so hard stop 4 does not trigger. No binary
  accept/reject claim. Full tables, every exact vertex share, excluded rows with unavailable metrics,
  wealth curves and null draws are committed in `results/final/`. 722 Friday periods, execution
  2013-01-07 through final exit 2026-11-09; snapshot cutoff remains 2026-11-13.

## Open issues and minor findings (non-blocking)

- Final full suite: **240 passed/936.89 s**; final fast suite: **196 passed/23.57 s**.
  Format/lint/strict mypy (36 files) pass; required core coverage is ≥90% (walkforward 96%).
  All T13 control metrics are exactly identical to T08 despite nine versus two workers.
- First full run: 238 passed, two non-frozen T10 log assertions failed (745.56 s); all numerical
  resume/hash checks and every control passed, core walkforward coverage 95%. D-045 fixes stale
  logging-cache setup in those tests using caplog's API; numerical assertions remain unchanged.
  Raw control evidence: results/controls/t13-first-full.json; every metric equals T08 exactly.
- Frozen property judges retain 30 pandas weekday deprecation warnings; no tolerance or judge edit.
- Windows notebook execution emits library warnings about the selector helper thread and local
  Jupyter TCP transport; execution succeeds with workspace-local caches.
- START_HERE.md is historical kit onboarding. README.md contains current final reproduction steps.
- Overall full-suite coverage is 87%; the ≥90% target applies to the named core modules and all
  meet it. Evaluation writers have lower automated coverage; real tables/plots were independently
  audited and the executed report was checked. No coverage threshold or test was weakened.
- Full training reproduction mode is prepared for a future explicit human run, not launched during
  this session. Original raw runs remain gitignored and need to be retained locally for raw audits.

- Current: exact end times of three deliberate human T10 stops cannot be recovered from repository
  evidence. Completion and integrity verified independently; no rerun needed. Earlier
  T07/T09 next-action statements below are historical and superseded by current state above.

- T07 numerical calibration and its single post-calibration control gate are complete. Do not
  rerun calibration, try runner-up settings or change frozen protocol/YAML/lock. T09 is next.
- Full synthetic mini-walk-forward one/two-worker regression is implemented and bit-identical,
  alongside the Transformer unit regression and saved Linear replay. T09's real runtime estimate
  now triggers hard stop 6; see top BLOCKED. No automatic T10 launch or repeated timing probe.
- Frozen accounting property tests emit 30 pandas weekday deprecation warnings; intentionally
  unchanged. T06 is complete under the v0.11 exclusion rule; the two failed candidates remain excluded.

---

## Session log (append-only, newest first)


### 2026-11-26 · Course branch sharing audit · Codex / GPT-6

- Consolidated the methodology, provenance, negative results and lecture
  mapping. Added a read-only accounting and chronology verifier, portable
  saved reference allocations and the classmate handover.
- Exercised locked setup and diagnosed the six inherited legacy failures on
  the unmodified import. See the [audit and reproduction record](docs/COURSE_SHARE_AUDIT.md).
- Original code, protocols and outputs were preserved. Work remained local.


### 2026-11-26 · Economic development experiments · Codex / GPT-6

- Audited archived regime, forecasting and overlay work. Ran the three
  economic experiments on the common development calendar and reproduced
  the smaller Transformer's validation checkpoint scores. The regime
  network and additional classifier seeds failed their predefined gates.
- Verified 199 focused tests and the 151 matched decision dates. All
  previously committed research code and result files are preserved.
  See the [economic experiment report](docs/COURSE_ECONOMIC_RESULTS.md).


### 2026-11-26 · Expanded course screen · Codex / GPT-6

- Screened eight independent alternatives on three development folds under
  the prespecified multi-metric rules. Timed and resumed the neural fits
  sequentially with two CPU threads. Negative-Sharpe training advanced to
  three-seed confirmation and fell short of the promotion thresholds.
- Verified the failed gate prevents historical evaluation and ran 195 focused
  tests. See the [results and reproduction commands](docs/COURSE_EXPANDED_RESULTS.md).


### 2026-11-26 · MacBook execution · Codex / GPT-6

- Changed the course runner to sequential CPU fits, synthetic smoke runs,
  preflight estimates, bounded encoder chunks and resumable checkpoints.
  Verified Metal float32 availability and the float64 incompatibility on
  this Mac. Archived studies and completed course results are unchanged.
- See the [MacBook commands and estimates](docs/COURSE_REGULARISATION.md#running-on-a-macbook).


### 2026-11-26 · Course regularisation follow-up · Codex / GPT-6

- Reconstructed the local `course/foundation` branch from the full `main` archive
  and the team's foundation patch. Corrected the January 2013 validation boundary
  in the notebook and executed it in a fresh Python 3.12 kernel.
- Checked the archived development and annual walk-forward splits, ran the
  validation-only regularisation comparison and synthetic LSTM diagnosis, and
  implemented the chronological comparison runner. The [course research log](docs/COURSE_REGULARISATION.md)
  carries the experimental settings, verification, results and course LLM disclosure.
- Original review decisions, protocol locks and published Study 1 outputs remain
  the records for the frozen studies.

### 2026-11-23 — D-072 human K eligibility substitution/preparation · Codex / GPT-6

- Inspected the original failed preflight, manifest, alias/schema source and only EWJ's
  corporate-action column: genuine 2016-11-07 Stock Splits 0.25, correctly aliased as SPY.
  No EWJ preflight retry, data repair, split handling, relaxed check or return/performance
  statistic. Recorded D-072 [human] before any EWU/EWC decode; kept earlier D-072 [auto].
- Added exclusive ordered eligibility receipts after freeze/released A1a. Reused the exact
  c4db684 preflight once per candidate. EWU failed at 12:33:51 UTC (2016-11-07 split 0.5);
  only then EWC opened and passed at 12:34:17 UTC. Discarded numeric integrity-check scalars;
  reported pass/fail/corporate actions only. Original EWJ failure and receipt remain byte-exact,
  archived with all candidate receipts/verdicts/hashes. Committed the unchanged human EWJ
  receipt too; no snapshot/acquisition/frozen-source/config/protocol/lock/tag edit.
- Prepared K=A1a with C=EWC, Linear/Transformer, seeds 0-4, 165 units including 11 independent
  first-fold references. Added explicit --ticker to the pinned launcher path and a new guarded
  I/O binding outside frozen source; original fitting, numeric functions, simulator, runner,
  first-fold/suspicious gates and Windows supervisor remain unchanged. Every unit records EWC,
  actual asset order, legacy EWJ slot and selection/binding/launcher hashes. Worker initializer
  applies the same I/O binding in every spawned process. Source-pinned selection and exact
  commands are in results/study2/eligibility/D072/ and docs/study2/K-D072-eligibility.md.
- Generated eight synthetic/hand tests: action rows, ordering/no retry, original verifier AST,
  wrong ticker/changed data denial before decoder, unchanged primary context/numerical function
  identity, actual-ticker unit metadata, worker initializer and supervisor command interception.
  The non-frozen live seal test now recognizes the valid human EWJ receipt using a mocked
  decoder; all original missing/forged/tampered guards remain. No test decoded a real market.
- 312 fast tests pass, 54 deselected, 30 existing warnings, 88.58s (over 60s target); strict
  mypy passes 57 files; scoped Ruff format/lint pass. Global Ruff retains unchanged audit-only
  eight formatting failures/76 lint findings, as previously accepted; no exclusion config or
  audit cleanup. Self-review: selection uses data eligibility only, no market result/tuning;
  original raw A1a/release/frozen/data bytes verified unchanged. K directory remains absent;
  read-only `--ticker EWC --status` confirms not-started, done 0, without creating a run.
  no training, K launch, A1a evaluation or next task. Commit/push study2 and stop.

### 2026-11-23 — Human D-067 A1a release publication · Codex / GPT-6

- Recorded the explicit human release decision and exact instruction, referencing the committed
  diagnostic hash; added D-073 for append-only publication without statistical evaluation.
  Generated a standalone publisher, hand/synthetic tests and release documentation. No frozen
  source/config/protocol/lock/tag or prior diagnosis artifact was changed.
- Reverified 294 complete-unit hashes and frozen coverage, compared all 21 first-fold arrays
  against scratch without fitting, and required every recorded leak-check verdict/hash. Published
  26 continuous paths over 722 weeks, averaging seed allocations before the shared 5 bp simulator;
  no training, production restart, control/diagnostic retry, new metrics, placebo or bootstrap.
- Exact label: "hard stop 4 triggered; pre-registered leak checks passed; released under D-067".
  Released check (c)'s existing full-precision coefficients/SEs and weights without refitting.
  Wrote a genuine primary completion receipt pointing to the new released summary; frozen
  primary_proof passes. Receipt/summary explicitly distinguish pending evaluation from completed
  fitting/stitching and the human-resolved suspicious gate, which remains failed in its archive.
- All original A1a and opaque sealed bytes are unchanged. Raw run remains archived in place;
  verbatim BLOCKED/metadata/diagnostics copies and full hash inventory accompany the release.
  No raw DONE, summary or stitched file; no unseal receipt, K run or evaluation stage. The ignored
  canonical primary receipt has a byte-identical committed archival copy, explicitly force-added
  outside runs; no ignore-rule change. Existing audit bytes and Study 1/frozen tests/tags preserved.
- Validation: 304 fast tests passed, 54 deselected, 30 existing warnings, 36.82s; strict mypy
  passes 57 files. Scoped Ruff format and lint pass; unqualified checks retain eight
  unchanged full-audit formatting failures/76 lint findings. Self-review: no research change,
  result mutation, new inference, receipt forgery or automatic next-stage launch. Commit/push
  study2 and stop; A1a evaluation and K await separate human instructions.

### 2026-11-23 — A1a hard-stop diagnosis and D-067 checks · Codex / GPT-6

- Generated the diagnostic report, new standalone check scripts, hand-case tests and evidence
  JSON; recorded conservative all-fold coverage in D-071 and the human-requested execution-only
  worker handoff in D-072. Read the saved BLOCKED, session/progress/completion evidence and
  frozen runner/finalizer. The actual gate is hard stop 4: ten CEQ placebo percentiles >99;
  no delta-Sharpe flag. Line 302's aggregate-control text is generic; selected-setting synthetic
  controls and all frozen gate proofs pass. Later owner attempt has no persisted traceback,
  second runner session or new units; distinguish the existing-block pre-start latch.
- Verified all 294 complete-unit hashes and the 21-unit first-fold comparison record. Original
  production session is 08:19:31-09:19:22 UTC, 3590.797s, three workers, not a lower bound.
  D-067 future-poisoning checks passed for every 2013-2026 MLP/Transformer fold, all five seeds:
  140 trained states, training tensors, normalizers and dates byte-identical. All 722 complete
  60x35 prefix-input windows and next-open/date checks passed; independent raw-prefix sleeve
  and last-known IRX quote checks also passed for all 722 decisions. No registered control rerun.
- Generated only the requested HAC attribution and mean exposure diagnostics for all ten
  tripping policies. No primary Sharpe/CEQ estimates, CIs, completion/release receipt, unseal
  or K launch. One diagnostic worker initially; after the human requested more workers and
  RAM permitted, preserved ten completed fold checkpoints and ran the final four with four
  workers. Numerical function/constant digests match across the handoff. Diagnostic summed
  execution wall time >=4763.393s; span with handoff >=4851.077s, separate from production.
- Original production/sealed bytes and all frozen source/data/gates verified unchanged before
  and after. New evidence: docs/study2/evidence/a1a-D067-diagnostics.json. Study 1, configs,
  protocol/locks, existing results, frozen tests, audit import and tags untouched. All A1a
  completion/primary receipts, actual unseal receipt and K run directory remain absent.
- Validation: 296 fast tests passed, 54 deselected, 30 existing warnings, 51.62s; strict mypy
  passes 57 files; scoped Ruff format/lint passes (214 files). Unqualified Ruff still fails
  on the eight unchanged full-audit scripts (formatting, 76 lint findings), as already recorded
  under D-067; no audit repair or exclusion-config change. Self-review: no tuning, production
  rerun, control retry, frozen change, result release, sealed read or next-stage execution.
  Commit/push study2, then stop for the human decision.

### 2026-11-23 — D-067 human full-audit acceptance · Codex / GPT-6

- Read docs/audit-claude-full.md first; verified all 22 additions were restricted to that report
  and scripts/audit_claude_full/, then fast-forwarded study2 from c4db684 to 27b7189. Independent
  audit files remain byte-for-byte unchanged. Did not execute audit scripts or repeat controls.
- Recorded D-067 [human] before research launch/outcomes, preserving the older D-067 [auto].
  Kept the prior authorized scratch's model fitting/reference arrays distinct from absent
  test-period performance statistics. Documented M1's all-fold poisoning, input-timing checks,
  HAC attribution and human-only release; frozen suspicious-result gate remains unchanged.
- M2 restricts every Study 2 run to this host/checkout until post-run reproduction erratum.
  M3 restricts K to scripts/study2_launch_K.py pinned by c4db684. Listed every m1-m17 finding
  above for post-run cleanup/disclosure. No real launch, unseal, new research analysis or
  production-source/config/protocol/lock/tag change; historical D-066 inventory is retained
  at its commit.
- Verified all 17 minor IDs, the exact release label in all three guidance documents, and the
  guarded K script's byte identity with c4db684. Freeze proof passes for 72 source files,
  eight manifests and three gates. Independent audit bytes, Study 1/frozen tests, numerical
  files, configs/locks/data and existing tags remain unchanged. Self-review: no new research
  choice, no outcomes inspected, no result mutation, no test/protocol weakening.
- Fast suite: 286 passed, 54 slow deselected, 30 existing pandas warnings, 93.80s. Assertions
  pass; elapsed time exceeds the 60s target. Strict mypy passes for 57 files. Unqualified
  repository-wide Ruff is not clean: the eight newly imported, unchanged audit scripts need
  formatting and contain 76 lint findings. With only scripts/audit_claude_full excluded by
  command-line flags, format (209 files) and lint pass. No exclusion config, audit source,
  production code or tests were modified to hide or repair these findings. Full unqualified
  style gates remain outstanding under this documentation-only scope; defer audit-style
  cleanup until authorized. Commit/push study2, then stop without launching anything.

### 2026-11-23 — D-066 human launch preparation complete · Codex / GPT-6

- Published frozen source253abc4 and source/data/gate proof89cf82c, tagstudy2-freeze. Source
  verification covers72 files; default CPU environment, Study1/main/v1.1/frozen tests and
  independent Claude audit bytes remain unchanged. A1b/A1c stay withdrawn, no failed retry.
- Independent2013 scratch completed21/21 (20 policy plus one diagnostic-static),351 train
  rows,52 OOS weeks,148.281s wall,616.18MiB peak. Independently verified every hash, exact
  common inputs/dates/normalizers, allocation dtype/simplex, complete coverage and no partial
  output. No OOS performance statistic. The full run will make its own first-fold byte check.
- Measured projection at10GiB: A1a1.375759h, K1.370867h, total2.746627h<40h. Optional forecasts
  0.353299h<2h, eligible but unexecuted; no accuracy result. Host-bound local runtime receipt,
  public timing/verification evidence, separate artifact inventory and exact commands/RAM/host
  instructions are in docs/study2 and the top HUMAN ACTION section. Local runtime/completion/
  data-check receipts are ignored; immutable public review evidence is committed separately.
- Final review added only a separate execution preflight for K (D-070), reusing inherited
  schema/calendar/actions/extreme-return/vendor-TR checks after explicit unseal and before any
  fit. Synthetic valid/invalid hand cases pass. No frozen code/protocol/tag or result changed,
  and actual EWJ/EWU/EWC remain sealed. The guarded K entry is the supported human command.
- Final gates:286 fast tests pass/54 slow deselected in28.34s;30 existing pandas warnings.
  Format/lint, strict mypy57, source-boundary guard, canonical gate hashes, frozen source/data
  proof, artifact hashes and protected Study1/frozen-test checks pass. Supervisor acceptance
  remains5 passed171.36s; A1a/K trained-state poisoning and synthetic full completion pass.
- Read-only preflight plans294 A1a units and14 optional annual forecast units; K is correctly
  denied pending A1a completion/unseal. No real A1a/K walk-forward, unseal or optional OOS
  accuracy run was started. Codex/GPT-6 generated and verified the code/tests/docs/timing
  projections; independent Claude audit findings were accepted, not rerun to reinstate models.
  Commit/push final preparation, then stop. No automatic next training action.

### 2026-11-23 — D-066 selected controls and freeze acceptance · Codex / GPT-6

- Selected-setting controls passed 28/28 once, all unit verdicts true, session 74.937s. Sequence
  Transformer deltaSharpe1.505529 versus MLP-0.323823; Linear noise mean-0.905042/SE0.138005.
  Canonical public evidence matches all three immutable producer DONE hashes; no failed retry.
- Completed real-step dispatch, explicit HumanLaunch, withdrawn-step denial, source/data/gate
  freeze proof, A1a-only explicit K opening, host-bound scratch/runtime gate, first-fold barrier,
  source/package resume checks, version/seed provenance and read-only lower-bound session status.
  Profiles precede RAM-maximized known-shape pools. K's independent reference fits on its run host.
- Fast suite285 passed/54 slow deselected in27.77s,30 existing warnings; format/lint/mypy57,
  source guard and protected Study1 checks pass. Five supervisor stop/resume/one-two-worker cases
  passed171.36s; A1a/K all-architecture future poisoning passed; synthetic full completion/receipt
  test passes. Study2's historical-draft test now pins the historical Git blob and additionally
  checks the current frozen lock/settings/scope. No frozen Study1 test was changed.
- Protocol/config are frozen after passed gates under D-066; source commit/proof/tag next, then
  the authorized independent scratch and runtime projection. No real full run or unseal yet.
  Codex/GPT-6 generated launch/proof/status/test scaffolding and verified exact arrays, causal
  parameters, coverage, hashes, session cleanup and all prerequisites. Publication remains pending.

### 2026-11-22–23 — D-066 A1a dev calibration complete · Codex / GPT-6

- Completed all 72 cold trajectories from committed 9307103, 246 train rows each, full registered
  lr/decay grid, seeds 0–2, checkpoints 100/300/1000, fixed lambda 0.5. Session wall 1868.843s;
  no lost timing. Preserved all candidates, checkpoint losses, state hashes and session/resource
  records in evidence/A1a-calibration.json. No 2013+ selection or performance statistic.
- Selected Linear lr .001/decay .01/1000 epochs; MLP .001/.0001/100; Transformer .01/.0001/100;
  Linear-flat .0001/.01/100. No runner-up or altered budget. Corrected selected-setting controls
  run next once; any failure stops. No freeze, scratch, real walk-forward or unseal yet.
- Numerical calibration/policy/input/accounting code stayed unchanged during the whole grid.
  Independent launch modules were prepared separately: C-only EWJ adapter, fold/byte/stitch
  barriers, suspicious-result checks, standalone forecast accuracy, authorization/status and
  freeze/runtime helpers. They remain scaffolding until gated integration/acceptance completes.
- Generic pre-freeze manifest header model_seeds=[0] underreports calibration seeds; every
  unit explicitly records its true seed, and complete 0–2 coverage was verified. Preserve the
  immutable manifest; correct future headers rather than edit results. Read-only boolean-mask
  warnings do not change indexing or results; no calibration retry to suppress warnings.
- Quality: 282 fast tests passed/54 slow deselected in 24.14s after calibration stopped,
  meeting the 90s target; 30 original pandas warnings retained. Format/lint, strict mypy57,
  source guard and audit-byte preservation pass. New actual A1a/K fold future-poison tests
  (all four architectures) pass, 2 cases/5.70s; no real EWJ decoding. Codex/GPT-6 generated the
  new code/tests/docs and verified hand cases, complete grid, hashes, seed/tie selection and
  parameter/normalizer identity. Real launch supervisor integration/acceptance remains pending.

### 2026-11-22 — D-066 audit merge and corrected A1a controls · Codex / GPT-6

- Merged audit d469a7c into study2, only docs/study2/audit-claude.md and scripts/audit_claude.
  Recorded D-066 before implementation; A1b/A1c withdrawn, lambda 0.5 unchanged, K=A1a C=EWJ.
  The audit's -7.5 diagnosis is a training-budget artifact, not evidence about LSTM skill;
  retain sufficient-budget comparison, small oracle headroom and risk-oracle power qualification.
- Corrected train-only input normalization and conjunction of every unit verdict. New immutable
  controls-A1a-D066 completed 28/28 once: all unit verdicts pass; sequence MLP -0.878368,
  Transformer 16.261900; Linear noise mean -0.905042, SE 0.138005. No control retry.
  Scalar/hash/session evidence exported; original failed outputs and audit bytes preserved.
- Added dev-only A1a grid and pure fold/stitch scaffolding; calibration has not started at this
  checkpoint, no freeze, scratch, real walk-forward or unseal. Calibration serial envelope from
  measured new control throughput is under two hours; RAM pools measure each new shape first.
- Format/lint/strict mypy (53 files), source guard pass. Fast suite 270 passed in 31.17s plus
  three new fold/stitch hand tests passed separately; 30 existing pandas warnings retained.
  No Study 1 numerical/protocol/result/frozen-test changes. Codex/GPT-6 generated scope records,
  repairs, regression tests and calibration/fold scaffolding; verified hand cases and actual gates.

### 2026-11-22 — Study 2 mandatory Linear risk hard stop · Codex / GPT-6

- **Executed once:** Initial inherited A1a/A1b controls passed (28 units each). Dev-only GPU
  forecaster selection chose 5 epochs; the nonlinear GARCH forecaster control failed across
  20 datasets, fixing the explicitly registered HAR fallback without retry. The required Linear
  risk control then finished all 20 datasets and failed A1b's mean delta CEQ > +2 SE gate:
  mean 0.032876491924, SE 0.038973744618. A1a passed its no-detectable-gain condition.
- **Stopped:** D-064 records D-060/AGENTS hard stop 3. No repair, retry, remaining risk-model fit,
  policy calibration, scratch fold, real walk-forward, freeze/tag or unseal followed. Supervisor
  and descendants stopped, lock released, idle-sleep inhibition released. Implementation and
  launch preparation remain unfinished; no launch-ready claim is made.
- **Evidence:** Committed scalar/source/hash/session exports in docs/study2/evidence/ retain
  every completed unit. Read-only replay verified all 20 risk unit hashes and reproduced each
  variant's saved-path CEQ difference bit-exactly, with zero fits and no partial output. Raw
  immutable synthetic arrays remain under the ignored results/study2 namespace. Session times
  are preserved per step; the risk-control session took 43.297 seconds.
- **Quality:** Final fast suite 266 passed, 52 slow deselected, 24.41 seconds; the 30 pre-existing
  pandas warnings remain. Format/lint, strict mypy (51 source files), source-boundary guard and
  protected Study 1/frozen-test checks pass. Earlier actual synthetic supervisor (5 cases) and
  production-input/controller poisoning (2 cases) acceptance evidence remains valid. No failed
  research control was repeated as a software check.
- **LLM use:** Codex (GPT-6) generated the synthetic risk generator/control, immutable evidence
  exports, replay audit, hand-case/regression tests and blocked-state documentation from the
  registered design. Verified conditional means, HAR prefix equivalence/poisoning, quote timing,
  hash completeness, saved-path accounting, threshold calculations and preservation gates.

### 2026-11-22 — Study2 stage2 foundation · Codex / GPT-6

- **Authority/work:** D-060 [human] recorded verbatim before implementation; D-061/D-062 document
  conservative mechanics. Updated lean design/config and sealed-K boundary. Added original-code
  dimension binding, fresh CPU policies/input pipeline, lean float32 forecaster and benchmarks,
  immutable ten-industry snapshot and isolated CUDA12.4 project/environment/lock.
- **Software evidence:** RTX3050/driver555.97, torch2.6.0+cu124; two synthetic GPU fits have identical
  state hashes. Original default pyproject/uv.lock hashes unchanged. Core hand/forecaster fitted
  poison/controller identity tests pass; production input/all-controller future poisoning passes
  for A1a/A1b (2 cases,6.11s). Five Windows supervisor cases pass with actual synthetic fits,
  full-tree stop/resume and one/two-worker identity (235.74s). No partial output counted.
- **Gates:** Fast suite260 passed/52 slow deselected in23.42s, coverage retained;30 existing pandas
  warnings unchanged. Format/lint, strict mypy50 source files, source guard and frozen/protected
  Study1 diffs pass. Initial software Windows long-path failure and an invalidated in-flight
  workload comparison were corrected/rerun, without changing any research-control outcome.
- **State:** No new research control, dev calibration, real scratch fold, freeze/tag, real
  walk-forward or unseal yet. Next is initial A1a controls once, largest registered1000 epochs
  as original T06 plan requires, lr.001/decay.01. Expected step<2h. Any failed policy control stops
  without repair/retry. Remaining handlers/evidence pending, no launch-ready claim.
- **LLM use:** Codex (GPT-6) generated new implementation/test/supervisor/environment scaffolding
  and documentation from the human instruction and frozen source definitions. Verified hand
  cases, state hashes, poisoning, interruption/process cleanup and quality/preservation gates.

### 2026-11-22 — Study 2 stage 1 revision D-052 · Codex / GPT-6

- **Work:** Revised unfrozen A1a/A1b/A1c protocol/config/plan; pooled LSTM/benchmark/fallback,
  causal annual-prefix forecasts, dev-only sleeve selection, full-ladder freeze/deadline and K
  C-only transfer. Recorded D-052 [human] before work; historical duplicate auto identifier retained.
- **Data:** Audited both prior commits/source and absent opening receipts before opaque EFA/EEM
  relocation; hashes unchanged. Acquired TLT/LQD/DBC/VNQ, official French market/49 industries
  (raw ZIPs plus normalized percent/sentinel-checked snapshot), and sealed EWJ/EWU/EWC metadata.
  No ETF value statistics, research fit, test-period performance or real K decoding/unseal.
- **Feasibility:** Saved T09/T10 metadata only for controller extrapolation; explicit LSTM MAC/
  sample/epoch/kernel scenarios include causal-prefix construction. Selected only the expressly
  allowed K Linear+Transformer/seeds0–4 reduction from runtime; other execution options unselected.
  All real execution still needs review/runtime resolution; stage 1 stops here.
- **Verified:** Format/lint, strict mypy (43 source files), source-boundary scanner, hash and
  protected Study 1/frozen-test checks pass. Full fast suite: 249 passed, 45 slow deselected,
  71.71 s with coverage; 30 existing pandas warnings retained. Initial 256-case run took78.53 s;
  grouping all eight tampering cases in one temporary Git fixture reduced collected tests, not
  cases/assertions (grouped70.50 s). Final one-thread environment did not improve elapsed time;
  **60-second target unmet**, explicitly recorded under D-059. No slow training tests run.
- **Pending:** Actual pooled forecaster/policy trained-state poisoning, controls/calibration,
  cache/worker equivalence and exact primary-data validation before any freeze. Draft details
  and [auto] D-056–D-059 need review; no new research result is claimed.
- **LLM use:** Codex (GPT-6) generated revised draft mechanics, acquisition/guards/tests, runtime
  estimator and review documentation from human D-052. Verified raw hashes, units/sentinels,
  synthetic hand cases/poisoning, real-Git synthetic seal proofs and quality commands. No LLM
  claim substitutes for pending learned-control or human verification evidence.

### 2026-11-22 — Study 2 A1 stage 1 · Codex / GPT-6

- **Work:** Created study2 from v1.1; recorded D-051 in a separate Study 2 decision log; drafted
  protocol/config/plan, metadata-only VIX/EFA/EEM acquisition, dimensional timing feasibility,
  guarded seal access, synthetic causal HAR/VIX preprocessing and source-boundary tests.
- **Verified:** Format/lint/strict mypy (41 files); 246 fast tests passed/28.46 s; 45 slow tests
  deselected, including the new deferred trained-state regression. The 32 Study 2 non-training
  tests cover real denial/synthetic successful seal access, tampered proofs, causal HAR labels,
  backward VIX, future-poison equality and forbidden-import/path canaries. New temporary Git
  fixture read-only cleanup was repaired locally without changing shared fixtures (D-055).
  Study 1 v1.1 protected-file/frozen-test diffs empty; original hashes remain valid.
- **Decisions:** D-051 [human], D-052–D-055 [auto]/draft, all in docs/study2/DECISIONS.md.
  No research fit, OOS statistic, control, calibration, freeze or real unseal was executed.
- **LLM use:** Codex (GPT-6) generated draft design details, feasibility/guard code/tests and
  documentation from the human's storyline and existing written specification. Verified metadata,
  hashes, synthetic hand cases, Git freeze proof/order, source boundaries and quality gates.
  Real model/control evidence remains pending, and the task stops for human review.

### 2026-11-22 — v1.1 final release

- **Work:** Added top-of-handover human to-do and neutral post-hoc summary, supplemental export
  inventory and read-only release audit. All five stages complete; publish tag v1.1 and stop.
- **Verified:** Final headless notebook/standalone HTML execution; format/lint pass; strict mypy
  passes all 37 source files; fast suite 214 passed in 25.90 s, with 44 slow tests deselected.
  Twelve read-only snapshot/calendar/schedule/spot checks also passed (3.17 s). Slow training
  controls were not repeated. Full original raw-run/fold hashes reverified; 51 original final
  artifact digests and 36 original source digests match. Original results, frozen tests/protocol,
  snapshot and v1.0 tag unchanged. Offline clone passed and was removed. PDF unavailable as recorded.
- **LLM use:** Codex (GPT-6) generated final preservation/export checks and handover, verified the
  documented results against artifacts and performed release checks. Names, independent human
  verification, review of auto decisions and presentation rehearsal remain explicit human tasks.

### 2026-11-22 — v1.1 stage 5

- **Work:** Completed grader README, expanded root disclosure and archived successful fresh-clone
  commands at source b057dd009fb1ef4d3fbd222e49745b5a2a815b5e. Local clone 0.476 s; offline locked
  uv install 12.083 s; report-only notebook/HTML 30.059 s. No downloads or raw runs; clone removed.
- **Verified:** Format/lint/strict mypy pass; 213 fast tests in 21.75 s, plus twelve read-only real
  snapshot/calendar/schedule/spot checks in 3.17 s. Original results outside posthoc, frozen files,
  original numerical modules and v1.0 have no diff. Required synthetic fast fixtures only; no slow
  training controls or research fits. Benign notebook selector/TCP and inherited VIRTUAL_ENV warning
  are retained in the fresh-clone log (uv correctly used the clone environment).
- **LLM use:** Codex (GPT-6) generated reproduction evidence, documentation and tests; verified the
  offline command exits and cleanup. Independent team verification remains a human to-do.

### 2026-11-22 — v1.1 stage 5 preflight

- **Work:** Expanded grader README with passive table/wealth, map and reproduction/runtime notes;
  added local-clone/offline-cache check script, supplementary hash verification and stable notebook
  execution metadata. Normalized only new SVGs to LF before supplementary hashing (D-050).
- **Verified:** Format/lint/strict mypy pass; preceding fast suite 210 passed in 20.49 s, plus two
  new README/reproduction tests passed in 2.29 s. Headless notebook/HTML refreshed; originals and
  frozen judges unchanged. Fresh-clone outcome is pending the committed preflight source.
- **LLM use:** Codex (GPT-6) generated reproduction/packaging checks and grader documentation.

### 2026-11-22 — v1.1 stage 4

- **Work:** Generated nine widescreen presentation figures (PNG 300 dpi plus SVG), an eleven-slide
  outline with exact artifact references and speaker notes, and eighteen examiner questions/answers.
  No slide file. All figures and documents carry the exploratory label; original numbers are reused.
- **Verified:** 210 fast tests passed in 22.42 s; format/lint/strict mypy passed; inventory/dimensions/
  DPI, slide structure and question coverage checked. Visually reviewed placebo, design, ladder and
  crisis figures; shortened lower-panel date ticks to avoid overlap. Frozen/source/artifact checks pass.
- **LLM use:** Codex (GPT-6) generated presentation plotting/text scripts and tests from artifacts;
  drafted evidence-based explanations and limitations without new research fits or tuning.

### 2026-11-22 — v1.1 stage 3

- **Work:** Added Claude (Opus 5.5, claude.ai) attribution for every human-listed contribution,
  human relay/approval language, pending Team verification, root llm_use.md pointer and a separate
  report disclosure snapshot. Original v1.0 disclosure remains unchanged.
- **Verified:** 208 fast tests passed in 28.91 s; format/lint/strict mypy passed; disclosure coverage
  test and artifact/source preservation checks passed; executed notebook and offline HTML refreshed.
- **LLM use:** Codex (GPT-6) drafted the disclosure from the human's supplied attribution and checked
  required topics. It did not claim independent access to or verification of the Claude conversation.

### 2026-11-22 — v1.1 stage 2

- **Work:** Reorganized the executed notebook as a paper; added standalone offline HTML, dynamic
  numerical prose/claim registry, nearest-neighbor heatmaps, design diagram and duplicate-D-018 note.
  Original tables and documentation snapshots remain intact, with complete ladder/fold appendix.
- **Verified:** 207 fast tests passed in 23.44 s; format/lint/strict mypy passed; frozen judges
  unchanged; all original final/source digests unchanged. Claim tests check artifact selectors,
  seed identity, vertex range and weekday comparison. Notebook executed all 25 cells successfully.
  PDF tools unavailable; README contains browser print-to-PDF steps. No software was installed.
- **LLM use:** Codex (GPT-6) generated the editorial builder, offline exporter, claims audit and
  revised prose from stored artifacts; checked execution, numerical claims and the diagram visually.

### 2026-11-22 — v1.1 stage 1

- **Work:** Added separate tested post-hoc computations and saved-Friday-path artifacts for passive
  benchmarks/CIs, HAC attribution, timing/tilt, placebo intensity, static IS/OOS anchors and case moves.
- **Verified:** Format/lint/strict mypy (37 source files); fast suite 204 passed in 21.84 s;
  frozen tests unchanged; every original final digest and original numerical source digest unchanged.
  New hand cases cover HAC sandwich, fold means, continuous turnover, telescoping metrics, L1 and moves.
  Initial new artifact-test failures concerned empty CSV dtype inference and boolean numpy indexing;
  corrected those new tests, without changing numerical results or any original judge.
- **LLM use:** Codex (GPT-6) generated new analysis code/tests and this documentation, inspected saved
  artifacts, and ran software checks. No new research training, tuning or learned-model fit.

### 2026-11-22 · T13 report and final review · Codex / GPT-6
- **Done:** executed artifact-only notebook with results, all sensitivities/2022 evidence, controls,
  concepts 1–8, limitations, every decision and LLM disclosure. Offline report reproduction verifies
  snapshot/protocol/final hashes; separate explicit human full-training mode creates a new immutable
  run and compares all registered CSV tables, preserving committed results. It was not launched.
- **Verification:** final report executes headlessly with nbclient; final 2 report/provenance tests
  passed/1.95 s after refreshing metadata/hashes and enforcing LF in notebook serialization.
  Format/lint/strict mypy (36 source files), BOM check, causal-operation search, frozen-judge and
  protocol diffs pass. Final full suite **240 passed/936.89 s**; fast **196 passed/23.57 s**;
  required core coverage ≥90% (walkforward 96%). T13 controls equal every T08 metric exactly;
  raw full-scope evidence/provenance archived in results/controls/t13.json. First full failure
  preserved separately; logging-order regression subset 5 passed/47.88 s after D-045.
- **Packaging:** D-046 fixes Windows CSV newlines, with a writer regression. Final generated text
  is LF; all five normalized T11 CSVs are byte-identical to their existing Git versions. Raw runs
  and numeric results were never rewritten. Final artifact inventory uses raw-byte SHA256.
- **Self-review:** R1–R10 checked; reports read only final artifacts, no performance-based selection,
  no optional candidate re-admission, no new calibration or production T10 training. Minor findings
  listed above; exact human stop times remain unknown and elapsed compute time stays a lower bound.
- **LLM use (course declaration):** Codex / GPT-6 generated report builder/notebook, reproduction and
  hash-inventory scripts, report tests, README, final documentation and LLM-use compilation. Verified
  against committed primary/robustness tables, artifact hashes, headless execution, static import
  restrictions, causal/frozen-source audit, full/fast suites and repository quality gates. The
  human clarified deliberate T10 stops; no accidental crash or specific unobserved stop time is inferred.

### 2026-11-22 · T12 robustness and 2022 case · Codex / GPT-6
- **Done:** 2/10 bp re-simulation of all 52 paths; all five weekdays/eight non-neural policies,
  reusing Friday and fitting only 56 purged historical weekday static anchors. All ten seeds,
  728 policy/year rows, exposures/allocations, top/bottom-five concentration and fixed 2022 case.
  Every sensitivity passes ΔSharpe ≤0.5 versus its matching static benchmark; no neural refit.
- **Results:** Transformer ΔSharpe +0.038697 at 2 bp and +0.020748 at 10 bp. Friday metrics
  reproduce original values to 1e-12. Weekday counts 654/723/723/723/722; full distributions kept.
  2022 net: Transformer -15.9012%, static -17.9903%, Linear -17.3351%. Transformer B stays zero;
  no B-to-A move occurs. Ensemble exact vertex shares: Linear .326870, MLP .253463,
  Transformer .218837, Linear-flat .292244; individual seeds are also reported.
- **Verification:** targeted 2 passed/5.70 s (cost monotonicity/turnover/concentration, chronological
  weekday training and exact future poisoning); fast **194 passed/40.93 s**. Format/lint/strict
  mypy (36 files), frozen/protocol/whitespace diffs pass. Case/wealth plots visually inspected.
- **Decisions/self-review:** D-044 [auto]; R1–R10 checked. Calendar rule/sample availability unchanged,
  actual continuous costs kept at year boundaries, no selected week/day/seed or OOS tuning.
  Optional neural weekdays/universe/feature permutation/volatility-matched placebo omitted explicitly.
- **LLM use (course declaration):** Codex / GPT-6 generated sensitivity writer, CLI switch, tests,
  plan and all tables/figures. Verified hand cost/concentration cases, purged anchors under poisoning,
  Friday identity, complete counts and hard-stop guards; 2022 interpretation is descriptive.

### 2026-11-22 · T11 primary evaluation · Codex / GPT-6
- **Done:** hand-tested weekly metrics, paired stationary bootstrap (5,000 draws, seed 12345,
  blocks 8/4/13), registered 1,000-policy stationary AR placebo (seed 2026) through shared
  residual map/simulator. Read-only saved-path writer reports all seeds/ensembles, vertices,
  exposures, exclusions, ladder, adjacent-pair CIs and plots; prevents overwriting archived results.
- **Results:** primary ΔSharpe +0.031967806 and ΔCEQ +0.003398472, both 95% CIs include zero;
  placebo percentiles 86.5/97.5. Hard stop 4 passed for every saved path and both percentiles.
- **Verification:** independent hand arithmetic, zero-variance warnings, initial drawdown,
  bootstrap identity/geometric blocks/determinism, AR stationarity, placebo identity, deliberate
  hard-stop boundaries/evidence preservation, unavailable exclusions and causal IRX actual-day
  arithmetic. Adapted the non-frozen T00 pending-command test to actual evaluation dispatch.
  Final fast suite **193 passed/57.80 s**; format/lint/strict mypy (35 source files) pass.
  Frozen-judge/protocol diffs and whitespace checks empty. D-043 isolates an existing synthetic
  calibration test from unrelated live desktop RAM pressure; production behavior unchanged.
- **Decisions/self-review:** D-042 [auto] recorded before OOS metrics; R1–R10 checked, no fitting,
  tuning or immutable-run changes; protocol and frozen judges untouched. Optional bootstrap
  coverage simulation is not required and was not run.
- **LLM use (course declaration):** Codex / GPT-6 generated metrics/inference/writer/CLI, synthetic
  tests, plan, tables and figures; verified against hand calculations, paired resampling invariants,
  source provenance/hash checks and strict stop thresholds. Numerical results are reported neutrally.

### 2026-11-22 · T10 independent completion audit · Codex / GPT-6
- **Done:** independently verified 560 jobs, 700 artifact hashes, 40 raw scratch byte comparisons,
  52 stitched paths/722 periods, seed means, target combinations and every simulator output field.
  Reconstructed four sessions (three lost, one complete), recorded timing lower bounds and cause
  uncertainty in separate committed manifest summary; never modified immutable runs or retrained.
- **Verification:** run byte/mtime inventory identical before/after audit; snapshot/protocol/config
  provenance match; complete atomic publication/resume source reviewed. Format/lint/strict mypy
  (32 source files) pass; fast suite 185 passed/62.99 s (3 s above the target on this host; no test
  weakened). Frozen-judge/protocol diffs and whitespace checks empty.
- **Self-review:** R1–R10 checked, no OOS performance yet, no protocol/frozen judge change; full
  registered coverage retained. Specific crash cause is unavailable, not guessed.
- **LLM use (course declaration):** Codex / GPT-6 generated independent audit script, plan, provenance
  archive and handover; verified with SHA256, dtype/shape/raw bytes, exact array comparisons,
  continuous simulator replay, chronology and session/log evidence. Human later clarified the
  three losses were deliberate stops to turn off the laptop; exact end times remain unknown.

### 2026-11-20 · T10 launcher additions (D-041) · Codex / GPT-6
- **Done:** read-only ASCII/PowerShell 5.1 status entry point with per-fold/overall progress,
  activity, elapsed time and saved-measurement ETA. Native Windows supervisor assigns a suspended
  controller to a non-inheritable kill-on-close job before resuming; Ctrl+C/Break, -Stop and window
  close terminate the full tree, including idle resource trackers. Explicit launcher/controller
  leases, safe stale-owner recovery and PID reuse protection; start/stop/resume/status commands
  documented above. No real T10 launch, new timing probe or frozen research change.
- **Verification:** 185 fast tests passed/23.02 s; 36 combined execution/session/native-process/
  mini/golden/poisoning tests passed/196.81 s; walkforward.py coverage 96%. Native sleeper trees
  verify event/SIGINT stop, actual supervisor death, no surviving descendants, duplicate refusal
  and stale-owner recovery. A direct PowerShell status check preserved every result byte and
  modification time. ASCII/PS5.1 parsers, format/lint/strict mypy and diff checks pass.
- **Defects found and fixed:** Windows readers briefly deny atomic owner-record replacement:
  bounded sharing retries prevent a status poll from interrupting the run. A completion published
  during polling is confirmed on the next poll; overall/per-fold counts share one scan. Both have
  regression tests. Atomic run outputs, frozen tests/protocol/lock, saved measurements and golden
  unchanged. Self-review R1-R10/TASKS checked; no new probe, real OOS metric or T10 launch.
- **LLM use:** Codex / GPT-6 generated status/supervisor code, process/status tests and docs;
  verified with native kernel process trees, immutable result snapshots and quality gates.

### 2026-11-20 · T09 human resolution / T10 execution preparation · Codex / GPT-6
- **Done:** D-040 [human] resolves hard stop 6 for T10 only; T09 done. Prepared one start/resume
  command and ASCII PowerShell 5.1 launcher, process locking, atomic output recovery, per-session
  metadata, live per-fold RAM plans, persistent progress, artifact hashes and the immediate
  fold-2013 raw allocation byte check. Computed the five RAM scenarios solely from saved evidence.
- **Verification:** final fast suite 181 passed/57.86 s; combined execution guards, T10 session/
  routing tests, full one/two-worker mini/golden and future poisoning: 28 passed/233.50 s,
  walkforward.py coverage 96%. Format/lint/strict mypy, ASCII, PowerShell parser and diff checks
  pass. The active two-worker abort test exposed a generator/executor shutdown deadlock:
  explicitly close the result generator before shutting down the unchanged active executor;
  regression passes, then resumes with one worker and exact allocations. Expected joblib warning
  records cancellation of in-flight jobs. Original evidence, golden, frozen tests and lock unchanged.
  Real T10 not launched; no new probe/calibration/performance metric or frozen research change.
- **Self-review:** R1-R10 and TASKS checklist checked: same causal splits/simulator/model settings,
  seed/fold coverage, immutable atomic publication, honest unknown crash timing, live RAM rule,
  exact 2013 comparison before later folds and human-only launch. No T11 work or real run started.
- **LLM use:** Codex / GPT-6 generated execution code, tests, launcher, plan and documentation;
  verified against synthetic uninterrupted allocations, saved resource measurements and quality gates.
- **Archived blocker (verbatim; resolved by the human in D-040):**

#### ⛔ BLOCKED — T09 hard stop 6: estimated full walk-forward exceeds 8 hours

2026-11-20: the single real scratch fold 2013 completed in **1694.1814065 s (28m 14s)**.
The predeclared D-039 estimate is **35.24090156 hours > 8 hours**. Stop; T10-T13 remain unstarted.
No further automatic probe, full run, calibration, model/epoch change or frozen-protocol edit.

Scratch run: `20261120T181513865292Z_3894da2`, source `3894da2`; 351 train decisions, 52 test,
all four admitted models x seeds 0-9 completed once. The RAM-maximized launch pool used **3**
CPU/float64 workers, one torch thread each: 3.616 GiB free at planning, 1 GiB system reserve,
25% per-worker headroom, ceiling 11. Observed worker peak 712,560,640 bytes (679.55 MiB).
Available RAM fluctuated with other applications; pool size is chosen at pool creation. Larger
folds and measured memory yield 1-3 workers under the conservative initial/current RAM budget.
No real OOS performance metric was computed or inspected; all research parameters remain frozen.

Committed evidence: `results/runtime_estimate.json` (every fold's time/memory/worker estimate)
and `results/runtime_probe.json` (launch manifest, all 40 seed timings/peaks, command timing).
Original immutable allocations/data remain locally under results/runs/ (intentionally gitignored).
T06-T08 are done; T09 implementation/mini tests pass but its required runtime gate is blocked.
The same autopilot prompt does not authorize bypassing this hard stop. Await human resolution.

### 2026-11-20 · T09 runtime BLOCKED · Codex / GPT-6
- **Done:** implementation committed/pushed before the one real fold-2013 probe. All 40 frozen
  model/seed fits completed once on 351 train/52 test decisions. Actual pool three CPU/float64
  workers, one torch thread, under available RAM at launch. Fold 1694.1814065 s; peak worker
  712,560,640 bytes. Single predeclared all-seed/time/size/RAM estimate: 35.24090156 h, hard stop 6.
  Preserved original ignored run; archived manifest, every seed timing/peak and command time in
  results/runtime_probe.json; full extrapolation in results/runtime_estimate.json. No real OOS
  performance inspected, no alternate settings tried. T10-T13 remain unstarted.
- **Verification:** implementation acceptance before probe: targeted 8 passed/78.65 s, walk-forward
  coverage 93%; fast 166 passed/49.45 s, format/lint/strict mypy pass. Full mini one/two-worker
  allocations exact, immutable resume/ensembles/anchors/golden/poisoning/continuous drift verified.
  Frozen protocol/lock/core judges unchanged. Source tree remained clean throughout real fitting.
- **Self-review:** R1-R10 checked; runtime estimator D-039 was committed before any real timing,
  uses every seed mean, expanding training size, measured peak RAM and 25% margin. Initial/current
  memory bound and 1 GiB reserve are explicit; results are not selected by OOS performance. Stop
  prescribed by AGENTS; no protocol or budget adjustment attempted to bypass the runtime gate.
- **LLM use (course declaration):** Codex / GPT-6 generated walk-forward, tests/golden, resource
  estimate and evidence archive; verified deterministic full mini, poisoning, atomic resume,
  exact simulator accounting and quality gates, then recorded actual timing and honored the stop.

### 2026-11-20 · T09 implementation (real runtime gate pending) · Codex / GPT-6
- **Done:** frozen/clean/SHA/data guards, expanding purged folds, train-only normalization/static
  anchor, fixed model/seed fitting, atomically exclusive per-seed/fold outputs and immutable resume.
  Complete learned/ensemble/sleeve/passive targets stitch before one continuous simulator call per
  policy. Manifests record initial actual workers plus per-fold memory/time; immutable command and
  completion records supply actual total timing. Idle pool memory is released before sizing the
  next fold. Added explicit synthetic mini design, initial golden and predeclared runtime estimator
  (D-037-D-039). Real OOS fitting/performance not performed yet.
- **Verification:** final targeted guards/full mini/poisoning/runtime tests 8 passed/78.65 s,
  walk-forward coverage 93%; fast 166 passed/49.45 s; format/lint/strict mypy pass. Full one/two-worker
  allocations bit-identical; seed ensembles equal allocation means; prior files retain hashes on
  partial/full resume; future data cannot change train arrays/normalizer/static anchor. Boundary
  executions retain next-year exits; stitched returns match one continuous simulator. Golden has
  20 policies and was created once with --update-golden, then verified without updating.
- **Self-review:** R1-R10 checked; frozen source-of-truth files and core judges unchanged. No
  second accounting engine, fold-boundary free trade, seed selection or research-parameter change.
  Commit before scratch fold 2013, then apply the >8h gate without changing frozen training.
- **LLM use (course declaration):** Codex / GPT-6 generated runner, CLI, atomic I/O, resource timing
  estimator and tests/golden/plan; verified with future poisoning, accounting comparison, exact
  worker equality, immutable hashes, guard failures and required quality gates.

### 2026-11-20 · T08 freeze and RAM-maximized workers · Codex / GPT-6
- **Done:** mechanically froze v1.0 with lambda .5, four selected optimizer/epoch settings and
  unchanged MLP-flat/LSTM exclusions; wrote raw-byte lock and freeze record (D-036). Human D-035
  supersedes fixed eight: maximize pool, ceiling eleven, measured peak plus 25% headroom and 1 GiB
  reserve, CPU/float64/one torch thread. Added portable psutil/typing dependency, budget tests and
  actual memory/worker manifest fields. Fold estimates scale with rows, to be checked in T09.
- **Verification:** fast 161 passed/16.38 s; full 193 passed/393.73 s; format/lint/strict mypy (31
  source files) pass. Nine-worker T08 controls are bit-identical to eight-worker T07; all outcomes,
  memory plan and full-suite wall scope archived in results/controls/t08.json. Appendix/YAML/lock
  agree; frozen judges unchanged. No real OOS evaluation or new selection.
- **Self-review:** R1-R10 checked. Mechanical calibrated values and the authorized operational
  amendment were recorded before final freeze. Non-frozen draft/global-default fixtures now
  exercise explicit draft/selected-optimizer contracts. No frozen-core/tolerance changes. No
  further protocol edits; T09 follows after commit/tag/push.
- **LLM use (course declaration):** Codex / GPT-6 generated freeze, execution helper/tests and
  documentation; verified hash, full suite, original grid/source provenance, bitwise controls
  across worker counts and self-review. Human authorized worker maximization; calibration still
  uses pre-2013 data and predefined mean-loss selection only.

### 2026-11-20 · T07 calibration, calibrated controls and worker amendment · Codex / GPT-6
- **Done:** all 72 registered dev trajectories once, three checkpoints each, full 72-row seed-mean
  loss table and four mechanical selections. Fixed 246/103 train/validation decisions; no Sharpe
  selection. Single whole calibrated control file passed the admission gate: 12 passed/365.91 s;
  four admitted models, prior MLP-flat/LSTM exclusions unchanged. Full raw outcomes/provenance in
  results/controls/t07.json; all calibration artifacts and retrospective execution manifest retained.
- **Execution amendment:** measured 15.628 GiB usable/16 GiB installed RAM. Human follow-up asked
  for 8/10 safely; worker peaks 517-520 MiB and 5.745 GiB initially free support eight. Already-active
  calibration safely finished on four workers (non-atomic cache publication; worker/source-bound
  signatures); no interruption or deletion. Subsequent pool is eight CPU/float64 processes, one
  torch thread each; 4-4.5 GiB RAM remained free during controls. Saved Linear replay has bitwise
  identical checkpoint losses. Actual worker metadata is recorded; see D-034.
- **Verification:** all trajectory files/checkpoints, original source hashes, exhaustive grid and
  selected means verified. Worker/calibration units: 6 passed/7.24 s; serial/two-worker Transformer
  allocations bit-identical. Fast suite: 160 passed, 32 deselected/22.30 s; format/lint/strict mypy
  pass. Frozen judges/control-generator AST unchanged; Appendix/YAML agree. Full mini walk-forward
  worker equivalence remains explicitly required in T09; no claim that T09 is already implemented.
- **Self-review:** R1-R10 checked. Complete registered seeds/grid, train-only anchor/normalizer,
  purged exact validation costs, no real OOS evaluation, no model retry or runner-up. Original
  calibration evidence remains immutable across the authorized execution-only change. T07 done.
- **LLM use (course declaration):** Codex / GPT-6 generated calibration runner/tests, export/audit
  scripts, worker metadata/regression and documentation; verified numerical prefix/RNG equality,
  future poisoning, independent grid aggregation, bitwise worker replay and prescribed quality gates.

### 2026-11-20 · T07 implementation (numerical run pending) · Codex / GPT-6
- **Done:** registered dev-only optimizer/epoch calibration CLI, train-only normalizer/static anchor,
  purged fixed validation split, one trajectory with eval/no-grad checkpoint losses, exhaustive
  seed-mean grid and conservative tie-break. Joblib workers use one torch thread; completed
  trajectories have exclusive immutable files and input/config/source/Torch-version signatures.
- **Verification:** targeted checkpoint/grid/cache/dev-guard/poisoning tests: 6 passed in 28.73 s;
  additional writer-once/refuse-overwrite regression in the fast suite. Final fast suite:
  159 passed, 32 deselected in 48.85 s. Format/lint/strict mypy pass. Checkpoints match independent
  training prefixes and final RNG/state exactly; post-train poisoning cannot change training
  arrays/anchor/normalizer; post-dev poisoning cannot change any calibration input or metadata.
- **Self-review:** R1–R10 checked; exact validation turnover, smoothing only for gradient training,
  no validation gradients/Sharpe, complete registered seed means, excluded models omitted, no
  real OOS access or numerical calibration performed yet. Frozen judge paths unchanged.
- **LLM use (course declaration):** Codex / GPT-6 generated runner, checkpoint helper, tests and plan;
  verified with prefix/RNG equality, future poisoning, exhaustive-grid/tie cases, immutable-cache
  tests and quality gates. Human supplied the v0.11 search design and course rationale.

### 2026-11-20 · T06 v0.11 resolution · Codex / GPT-6
- **Done:** preserved the human's course concepts verbatim; human-authorized one-sided noise rule,
  model exclusions, LSTM candidate, per-model optimizer/epoch calibration specification and T11
  exact-vertex reporting requirement. Updated protocol/schema/YAML/AGENTS/TASKS/TEST_PLAN and
  DECISIONS D-025–D-032. Reconciled the incoming stale M0 handover from git history/chat, preserving
  its complete incoming contents in docs/plans/T06-v011-incoming-handover.md.
- **Controls:** one full-file run, 12 passed in 1451.85 s; optional raw failures are retained and
  test the exclusion gate. Transformer sequence +2.084977977774355 passes; Linear/MLP required
  controls pass; Linear-flat retained. MLP-flat excluded: 30/30 exact vertices and all projection
  Jacobians rank 0; no fix attempted. LSTM excluded: overfit loss -0.004177698780949755 versus static
  -0.004177423331876596 and sequence tied with MLP at -0.000024052067797042387. Both 20-dataset
  noise results pass one-sided; Linear reproduces v0.10 exactly. Full evidence/provenance archived
  without overwriting old artifacts in results/controls/t06.json, then exclusions copied mechanically
  to protocol/YAML. No failed candidate was repaired or retried.
- **Verification:** targeted model/projection/eligibility tests 34 passed/27.52 s; optimizer-settings
  regression added; final fast suite after exclusions 155 passed/45.47 s. Ruff format/lint and
  strict mypy pass. Frozen judges, unchanged control-generator AST, Appendix equality and verbatim
  course block verified. Schema's non-frozen lock fixture now supplies optimizer fields.
- **Self-review:** R1–R10 checked. Before freeze and real OOS evaluation; existing sizes, features,
  generator, seeds, lambda rule, projection and initializers unchanged. Only the explicit v0.11
  design/acceptance changes apply. Historical evidence/logs retained; no skip/xfail or seed selection.
- **LLM use (course declaration):** Codex / GPT-6 generated implementation, schema/spec updates,
  tests, plans and evidence archive; the human supplied the course text and amendment decisions.
  Verified against exact static init, gradients, batch independence, counts, simulator controls,
  independent projection oracle/gradcheck, model-exclusion tests and the prescribed quality gates.

### 2026-11-20 · T06 v0.10 amendment BLOCKED · Codex / GPT-6
- **Done:** human-authorized allocation-space residual for every learned model and shared placebo
  map, sort-based Euclidean simplex projection, frozen same-fold a*, unchanged zero output heads
  and g-only decay. Updated protocol/config/schema/AGENTS/TEST_PLAN; recorded real dev static logits,
  allocation and lambda's lower-boundary selection. Step A sequence failed, triggering only the
  predeclared Step B normal(0,0.02) positional initialization. D-024 supersedes D-004 and the human
  supersedes D-023's classification; the original diagnosis/evidence is preserved unchanged.
- **Files changed:** models/allocation.py and residual.py, trainer.py, config.py, protocol YAML,
  PROTOCOL/TEST_PLAN/DECISIONS/AGENTS, non-frozen model/allocation unit tests, T06-amendment plan,
  diagnostic evidence archiver plus separate immutable A/B JSON archives, and this handover.
- **Verification:** lambda CLI completed byte-identically (0.5); projection brute-force comparisons,
  feasible identity, gradcheck, init sensitivity 0.471404520791 (former logit map 0.000140848910529),
  exact static init and near-vertex loss gradients pass. Step A full file: 5 passed/4 failed in
  1013.85 s. Step B whole file in disjoint groups: 7 passed/2 failed (group durations 217.76,
  361.98, 428.85 s). Sequence passes only after B (+2.08497798); MLP-flat overfit and noise still fail.
  Targeted tests: 24 passed/20.66 s; final fast suite: 145 passed/49.26 s; training future poisoning:
  1 passed/21.71 s. Ruff format/lint, strict mypy, whitespace, Appendix A/config equality and both
  frozen-judge comparisons pass. All seven non-Transformer A/B control artifacts are identical.
- **Self-review:** R1–R10 checked; only the explicit pre-freeze human amendment changes design.
  No generator/seeds/thresholds/sizes/lr/weight-decay/epochs/lambda-rule/frozen-test changes, no
  real OOS data, no acceptance weakening or additional fixes/retries. Stop per the final A/B branch;
  T07, freeze and walk-forward remain unstarted.
- **LLM use (course declaration):** Codex / GPT-6 generated the amendment, implementation, regression
  tests, plan and evidence archive; verified with independent active-set enumeration, autograd
  gradcheck, simulator-loss gradients, unchanged synthetic controls, dev-only calibration and
  prescribed quality gates. Human authorized the design amendment and conditional positional fix.

### 2026-11-20 · T06 diagnosis BLOCKED · Codex / GPT-6
- **Done:** all seven user-requested synthetic diagnostics, with no source edits. The direct-lag
  oracle has OOS delta Sharpe +3.2433654317648593; train-only normalization/clipping preserves the
  signal, sequence order is correct, batch independence in eval passes within 1.8e-15, positional
  embeddings are nonzero/trainable, and gradients reach every group after the first update.
  Checkpoints 100/300/1000 and all per-position attention weights are recorded. Classification (c):
  weak sequence learning around a saturated static allocation, with no demonstrated fixable defect.
- **Files changed:** scripts/diagnostics/{t06_sequence.py,t06_sequence.json,render_t06_attention.py,
  t06_attention.csv,t06_attention.png,t06_controls.json}, docs/plans/T06-diagnosis.md,
  DECISIONS D-023, and this handover. Source, tests, protocol and snapshot remain unchanged.
- **Verification:** diagnostic replay reproduces the failed 1,000-epoch result exactly and verifies
  identical before/after source hash maps; all 60 attention positions archived and chart inspected.
  `uv run ruff format --check .`: 69 formatted; `uv run ruff check .`: passed;
  `uv run mypy src`: 27 files passed. Fast suite: 132 passed, 27 deselected in 46.38 s.
  Full control file without fail-fast: 8 passed, 1 failed in 861.05 s; only sequence positive fails.
  Noise: mean -0.09268476894287789, SE 0.04688568969572983, passes ±2 SE; all 20 values retained.
  Frozen checks, source/protocol/test diff and whitespace checks pass.
- **Decisions:** D-023; no initializer, architecture, optimizer, budget, signal, seed or threshold
  alternative was tried. No source fix or regression test is warranted under classification (c).
  User-requested disposition: preserve BLOCKED, commit, push and stop; T07 remains untouched.
- **LLM use (course declaration):** Codex / GPT-6 generated diagnostic/export scripts, evidence
  tables/plot and analysis; verified with exact replay, oracle, structural/value checks, full controls,
  fast suite and static analysis. Optimization-conditioning explanation is an inference from these
  measurements, not a claim of universal architectural inability.

### 2026-11-20 · T06 BLOCKED · Codex / GPT-6
- **Done:** five fixed residual architectures, frozen b-star buffer, zero-initialized output layers,
  deterministic CPU trainer/AdamW/gradient clipping, seed-allocation mean, and required control tests.
  Parameter counts: Linear 108, MLP 1,251, Transformer 12,771, Linear-flat 6,303, MLP-flat 16,835.
- **Files changed:** models/residual.py, training/trainer.py, unit model tests, training-poisoning test,
  synthetic controls, docs/plans/T06.md, D-022 and this handover. No protocol or frozen test changes.
- **Verification:** `uv run ruff check .` and `uv run mypy src` passed; new Python files formatted.
  `uv run pytest tests/unit/test_models.py -q --tb=short`: 11 passed in 20.07 s, covering exact residual
  initialization, counts, optimizer groups, same-seed identity and gradient flow.
  `uv run pytest tests/leakage/test_training_poisoning.py -q --tb=short`: 1 passed in 22.96 s,
  trained parameters and allocations bit-identical after poisoning post-training observations.
  `uv run pytest tests/integration/test_controls.py -q -x --tb=short`: 7 passed, sequence positive
  failed, 539.48 s. Values recorded above. T06 full/fast suite not completed after the hard stop.
  Before the blocker commit, `git diff --check` and both frozen-path checks (HEAD and working tree)
  passed. Expensive multi-model gradient/determinism checks are marked slow and were run explicitly.
- **Decisions:** D-022 [auto]. Hard stop 3 applied immediately; no tuning, retry or subsequent task.
- **LLM use (course declaration):** Codex / GPT-6 generated implementation, fixed synthetic controls,
  unit/leakage tests and plan; verified architecture/training properties and recorded the failed
  sequence experiment without altering its judge. T00–T05 complete; T06 incomplete; T07–T13 untouched.

### 2026-11-20 · T05 step 2 · Codex / GPT-6
- **Done:** 35 causal daily features, strict prior-decision sleeve shadows, complete-window inputs,
  fold normalizer, computed sample start, cached causal returns through bounded DataViews.
- **Files changed:** features/*, data/view.py, sleeves.py, safe config parser/CLI lazy imports,
  test CPU fixture and non-frozen validation/copy tests; no frozen file changes.
- **Verification:** formatting, lint and mypy passed; fast suite: 126 passed in 54.69 s; features,
  sequences and normalizer 100 % coverage, view 98 %. Exact future poisoning and truncation passed.
  Computed real first sequence 2006-04-07; frozen diffs and `git diff --check` empty.
- **Decisions:** D-020, D-021 [auto]. Initial suite exceeded 60 s; one CPU thread, shared causal-return
  calculation, fewer copies, C safe YAML parsing and lazy plotting imports restored the runtime limit.
  No tests, example counts or tolerances weakened. Log drawdowns avoid poisoned-future overflow.
- **Self-review:** no negative shifts outside the frozen leaky canary; no OOS training or calibration,
  no future filling; current-close shadows exclude current targets; protocol unchanged.
- **LLM use (course declaration):** Codex / GPT-6 generated code and extra guard tests; verified all
  feature families with independent frozen hand values and bit-identical leakage tests.

### 2026-11-20 · T05 step 1 · Codex / GPT-6
- **Done:** feature/sequence/normalizer stubs and judges for all 35 feature columns, prior-decision
  shadow timing, complete windows, normalization arithmetic, poisoning/truncation and a leaky canary.
- **Verification:** format/lint/mypy passed; targeted feature suite: 1 canary passed, 11 failures,
  all NotImplementedError in the stubs; no feature implementation yet. T02 frozen diff empty.
- **Files changed:** features APIs, tests/unit/test_features.py,
  tests/leakage/test_feature_poisoning.py, docs/plans/T05.md and this handover.
- **LLM use (course declaration):** Codex / GPT-6 generated test-first specifications and hand values;
  verified the canary detects next-day leakage and the production APIs fail before implementation.

### 2026-11-20 · T04 · Codex / GPT-6
- **Done:** exact fixed sleeves and waterfill, EW/passive/static-optimal policies, shared mean-variance
  loss, guarded development data, five-weekday diagnostics/plots and lambda calibration outputs.
  Friday A=B fraction 0.18717948717948718; 390 evaluable dev periods ending 2012-12-31.
- **Files changed:** strategies, models/static.py, training/loss.py, data/development.py,
  evaluation/development.py, CLI, tests, results/dev, results/calibration/lambda.json and T04 plan.
- **Verification:** report and lambda CLI commands passed; format/lint/mypy passed; full suite 122
  passed, then added warmup/guard tests: fast suite 111 passed in 44.66 s; slow suite passed including
  independent crisis-date spot checks. Strategy coverage 96 %; frozen-path diff empty.
- **Decisions:** D-019 [auto]. Corrected one-ulp negative residual cash and added exact/randomized
  regression tests. No tolerances changed. Selected lambda 0.5 gives 8.5555 % vol, closest to 10 %
  on the complete fixed grid; no grid extension or post-2012 calibration.
- **Self-review:** sleeve accesses via DataView, causal returns, dev exits bounded, simulator shared,
  no protocol edits; full weekday distribution retained and no OOS performance inspected.
- **LLM use (course declaration):** Codex / GPT-6 generated code, tests, diagnostics and plan;
  verified with protocol examples, property/poisoning tests, independent raw-price spot calculations
  and full prescribed dev calibration.

### 2026-11-20 · T03 · Codex / GPT-6
- **Done:** ISO-week decision/next-open schedule, evaluable holding returns, float64 vectorized
  simplex combination, drift, turnover, net/gross returns, costs and wealth with gradient flow.
- **Files changed:** schedule.py, portfolio/simulator.py, config tolerance, additional non-frozen
  input-validation tests, docs/plans/T03.md and D-018 smoothing/result conventions.
- **Verification:** all quality gates passed; full frozen-judge suite: 92 passed; after extra
  validation tests, fast suite: 94 passed, 9 deselected in 29.45 s. Simulator and schedule each 100 %
  coverage; differential agreement 1e-12; frozen-path diff empty; `git diff --check` passed.
- **Decisions:** D-018 [auto]. Frozen property tests emit 30 pandas weekday deprecation warnings;
  left untouched as required, production uses the replacement API.
- **Self-review:** no Python loop over portfolio time, exact multiplicative costs, first period zero
  turnover and continuous fold-boundary drift, no protocol changes or duplicate production returns.
- **LLM use (course declaration):** Codex / GPT-6 generated implementation and rejection tests;
  independently frozen loop/share judges and hand arithmetic verified the implementation.

### 2026-11-20 · T02 · Codex / GPT-6
- **Done:** API stubs, independent sequential-weight and share/cash accounting references, frozen
  hand examples/property tests for scheduling, execution gaps, costs, gradients and stitching.
- **Files changed:** schedule.py, portfolio/simulator.py, tests/reference/*,
  tests/property/test_accounting.py, tests/unit/test_schedule.py, tests/unit/test_simulator.py,
  tests/slow/test_real_schedule.py, docs/plans/T02.md and this handover.
- **Verification:** formatting, lint and strict mypy passed; `uv run pytest -q --tb=short`:
  72 passed, 20 failed in 36.78 s; every failure is NotImplementedError in a production stub.
  Both independent references agree to 1e-12 over 35 deterministic property cases.
- **Self-review:** exact interval boundaries, initial zero turnover, multiplicative cost and fold
  boundary drift tested; no production implementation or protocol changes in this test-first task.
- **LLM use (course declaration):** Codex / GPT-6 generated independent references, tests, stubs and
  plan; checked hand arithmetic and observed failures before freezing the judge.

### 2026-11-20 · T01 · Codex / GPT-6
- **Done:** raw-price/dividend close/open total returns and logs, common calendar/next day,
  offline verification including closures and adjusted-close cross-check, three-attempt downloader,
  hash-verified loader, CLI commands and real snapshot (download succeeded first attempt).
- **Files changed:** data/calendar.py, returns.py, snapshot.py, verify.py, CLI, config integrity
  constants, fixtures, unit/slow tests, docs/plans/T01.md, data/snapshot/*.
- **Verification:** `uv run aatc data download` and `uv run aatc data verify` passed;
  formatting, lint and `uv run mypy src` passed; `uv run pytest -q`: 71 passed in 9.85 s;
  fast suite: 63 passed; returns and verification modules 100 % coverage; `git diff --check` passed.
- **Self-review:** ex-date at start excluded, at exit included; no adjusted prices in production TR;
  no calendar intersection, future fill, network tests or protocol changes; vendor cache workspace-local.
- **LLM use (course declaration):** Codex / GPT-6 generated code, synthetic/real validation tests and
  plan; verified against hand arithmetic, tampering/retry tests and downloaded snapshot checks.

### 2026-11-20 · T00 · Codex / GPT-6
- **Done:** frozen complete protocol schema, byte hash and lock command, guarded copied DataView,
  CLI command tree with task stubs, deterministic synthetic market and future-poison helper.
- **Files changed:** config.py, data/view.py, cli.py, shared fixtures, config/guard/lock tests,
  docs/plans/T00.md and this handover.
- **Verification:** `uv run ruff format --check .`, `uv run ruff check .`, `uv run mypy src`
  passed; `uv run pytest -m "not slow" -q`: 33 passed in 3.88 s; DataView coverage 98 %;
  `uv run aatc --help` shows all commands; `git diff --check` passed.
- **Self-review:** R1–R10 checked; no protocol changes, market decisions or research outputs;
  all returned histories are copied and bounded; no frozen tests yet.
- **LLM use (course declaration):** Codex / GPT-6 generated implementation, fixtures, tests and plan;
  verified with value assertions, future-access rejection tests and the quality gates above.

<!-- Template — one entry per task or session

### YYYY-MM-DD · Txx · <agent/model>
- **Done:**
- **Files changed:**
- **Verification:** exact commands + results
- **Decisions:** D-NNN (mark [auto] ones)
- **LLM use (course declaration):** tool + model · what it generated · what was verified and how
-->

### 2026-11-20 · kit v2 · Claude (Opus 5.5) + team
- **Done:** kit v2 for full-autopilot execution: AGENTS.md, docs/TASKS.md, PROTOCOL (defaults accepted),
  TEST_PLAN, DECISIONS D-001…D-017, pre-made pyproject/conftest/smoke test/protocol.yaml, setup.ps1.
- **Verification:** toolchain validated by the kit author (ruff, mypy, pytest, dependency resolution);
  `setup.ps1` re-runs the checks on the target machine.
- **LLM use:** Claude (Opus 5.5) wrote the kit from the team's proposal v3 and red-team reviews; the team
  reviewed the design decisions.
