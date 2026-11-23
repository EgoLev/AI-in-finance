# Independent audit — Study 1 (published) and Study 2 (frozen, pre-launch)

Auditor: Claude (independent session), branch `audit-claude-full` from `origin/study2` (c4db684).
Scope rule honoured: nothing fixed, no existing file modified, no Study 2 run/launcher with
`-HumanLaunch`, no unseal, no sealed EWJ/EWU/EWC byte decoded (only hashed by a helper agent), no
statistic of any kind computed on 2013+ data for a Study 2 policy. All audit code is in
`scripts/audit_claude_full/` (numeric outputs `out_*.json`, logs `log_*.txt`).
Study 1 results are public, so they were recomputed from the saved run
`results/runs/20261120T214021068584Z_3b073a5` (local, gitignored) and the committed snapshot.
Three read-only helper agents ran in parallel (forecaster/French/risk code review; freeze-hash and
seal wiring; fast test suites). Their findings are marked *(agent)* and the ones that carry weight
were re-verified by me.

## 1. Executive summary

| Severity | Count | Items |
|---|---:|---|
| Critical (could change a published/primary conclusion) | **0** | — |
| Major | **3** | M1 hard-stop-4 placebo rule can block A1a/K on plausible success; M2 snapshot-manifest freeze hash is CRLF-specific (fails on a fresh clone); M3 K launch code is outside the freeze and its data gate is bypassable |
| Minor | 17 | listed in §5 |

**Study 1 stands.** Every number I recomputed from raw snapshot data reproduced the saved artifacts
exactly (returns, schedule, sleeves, accounting, metrics, bootstrap CI, anchors) or within Monte-Carlo
error (placebo percentiles, independent bootstrap). No leakage found. No research setting changed after
the freeze (only `walkforward.py`/CLI added after `protocol-freeze`; training code unchanged between the
training SHA `3b073a5` and `v1.1` except evaluation code and constants).

**Study 2 code matches its frozen protocol.** Calibration used data ≤ 2012 only; trained state is
bit-identical under real-data future poisoning (dev years); recorded controls reproduce bit-for-bit on
the frozen code; the supervisor/resume/atomic publication behave as specified on synthetic runs;
72 Study 2 + 187 Study 1 fast tests, ruff and mypy pass.

**Recommendation: GO (conditional) for launching A1a on this machine with the documented command.**
Conditions: (a) the human decides *before launch* what a hard-stop-4 trip means (M1) — otherwise a
success-mode outcome can end in `BLOCKED` after 2.7 h and block the decisive K test; (b) K must be
started only through `scripts/study2_launch_K.py` (M3); (c) do not move the run to another clone/host
without first resolving M2 (it fails closed, so it cannot leak, only refuse to start).
Nothing found would make a launch on this host invalid; nothing found requires editing a frozen file
to launch here. If the human wants M2/M3 fixed they require a new freeze record (frozen sources/hashes).

## 2. A. Study 1 (published)

| # | Item | Verdict | Evidence | Sev |
|---|---|---|---|---|
| A1 | Data / TR / calendar / IRX / timing | **OK** | `a_study1_recompute.py`: 4 ETF calendars identical (5502 rows, 2005-01-03→2026-11-13), no splits, no rows after cutoff, GLD 0 dividends. Close-to-close TR `(C+Div)/C₋₁−1` and open-to-open `(O₂+ΣDiv in (t1,t2])/O₁−1` rebuilt from parquet: max |diff| vs saved R = **0.0**. Adj-Close cross-check ≤3.1e‑5/yr. IRX: no NaN after align, max stale 1 session. Independent weekly schedule (last trading day of ISO week, next-open execution) matches all 722 saved decision/execution/exit dates; stitched periods contiguous. Dividend ex-date at start belongs to prior period (returns.py:27-44) — correct. | – |
| A2 | Leakage | **OK** | `a_study1_leakage.py`: poisoned all quotes after fold train-end (×random factors, incl. dividends) for folds 2013 and 2020 → training x/Q/R tensors and normalizer mean/std **bit-identical** while test R changed. Purge: every fold `train_last_exit ≤ train_end`, all test executions inside year. Anchor refit for folds 2013/2018/2026 reproduces saved `anchor.json` bit-exactly (max diff 0.0). No cross-fold reuse (per-fold anchor, normalizer, cold models). Code paths: walkforward.py:101-128 (masks), normalizer.py:18-29, daily.py (rolling/causal only, shadow uses decisions strictly < t). | – |
| A3 | Sleeves A/B/C | **OK** | Independent implementation (126d momentum vs SHY, 63d ddof=1 log-vol, 0.60 cap, A excess→SHY no redistribution, B waterfill) reproduces saved Q for all 722 decisions: max diff **0.0**. A==B in 24.8 % of weeks. | – |
| A4 | Simulator / accounting | **OK** | Own loop re-implementation (drift, L1 turnover, `(1−κT)(1+p·R)−1`, first week T=0, continuous across folds) matches saved net returns and turnover for static_optimal, transformer/linear/mlp ensembles, EW, sleeves A/B/C, SPY, 60/40: max diff **0.0** (≤2.2e‑16). Ensemble = mean of 10 seeds (diff 2e‑16); static allocation = anchor.json. | – |
| A5 | Metrics, bootstrap, placebo | **OK** | Sharpe/CEQ(λ=0.5, 52)/CAGR/vol/MDD for 12 policies equal `ladder.csv` exactly. Primary CI reproduced exactly with the code's resampler (ΔSharpe [−0.07570, 0.13755]; ΔCEQ [−0.01237, 0.01803], seed 12345, block 8, 5000). Textbook Politis–Romano resampler (different RNG) gives [−0.0738, 0.1414] (5000) / [−0.0717, 0.1413] (20000): same within MC error; code's generator has effective restart rate 0.1247 ≈ 1/8. Placebo: independent n=400 AR(1) simulation gives percentiles 88.3/98.3 vs published 86.5/97.5 (SE≈1.6); null mean/sd match (0.0055/0.0226 vs 0.0058/0.0243). Placebo percentile is computed on the same ordering as Δ vs static (inference.py, primary.py:193). | – |
| A6 | Report claims | **OK** | 52 numbers checked: README results table (9 policies × Sharpe/CEQ/CAGR, all match to the printed digits), headline ΔSharpe +0.03197, ΔCEQ +0.33985 pp, CIs, 722 periods/first exec 2013‑01‑07/last exit 2026‑11‑09, 86.5/97.5 %; HANDOVER post-hoc numbers (Transformer−SPY Sharpe −0.164178, CI [−0.312419, −0.046937] reproduced by bootstrap; static−SPY −0.196146; CEQ −3.3796 pp, CI [−5.5595, −1.6435]; mean L1 0.475188 vs placebo mean 0.182329); cost sensitivity at 2/10 bp and weekday paths (EW, sleeves, SPY, 60/40 for Mon–Fri) recomputed, max diff ≤4.4e‑16. | – |
| A7 | Compliance after freeze | **OK** | `configs/protocol.yaml` hash = lock = f185880f…; no diff `protocol-freeze→v1.1` in configs/PROTOCOL/snapshot. Post-freeze src changes: `walkforward.py`, CLI (T09/T10); evaluation modules added after the run; frozen test commits c6f429d/4e2ae9d: `git diff --diff-filter=MD` empty. Only `tests/test_protocol_lock.py` lost a "not yet implemented" stub line. | – |
| A8 | Observations (not errors) | interpretation | (i) λ=0.5 is the **edge** of the registered grid: all dev static vols (8.6 %…6.6 %) are below the 10 % target, so the selection is boundary-constrained; OOS static vol is 14.7 %. (ii) The fitted static anchor is a corner solution in most folds (e.g. 2013: B 99.9 %, 2014: A 99.99 %, 2020–2026: C 99.99 %), so "static-optimal" ≈ SPY from 2020 (its MDD 0.31768 ≈ SPY 0.31771). (iii) Linear and Linear-flat seeds are exactly identical (zero-init head, full batch, no dropout) → their 10-seed ensembles are one model. (iv) κ is applied to two-sided L1 turnover (≈2.5 bp per side). (v) 25 decisions are not Friday (holiday weeks) and weekday-0 skips Monday-holiday weeks (654 periods). All protocol-defined. | minor |
| A9 | Provenance | issue | `primary.json` records `evaluation_source_dirty: true` (evaluation ran on a dirty tree; training source `3b073a5` clean). Numbers are reproduced by me, so no effect on results. | minor |

## 3. B. Study 2 (frozen, pre-launch)

| # | Item | Verdict | Evidence | Sev |
|---|---|---|---|---|
| B1 | Code = frozen protocol | **OK** | Anchor uniform 1/3 buffer (policy.py:157) so `Π(a+ε(softmax−1/3)) = softmax(g)`; head zero-init (policy.py:177-179); 35 inherited features; seeds [0..4]; four models; settings read from `calibration.selected_A1a`; λ 0.5; K = A1a frame + EWJ column replacing only C (`confirmation_batch`, walk.py:308-323), Linear+Transformer, seeds 0–4, base features/normalizer unchanged (C-shadow feature still SPY-based, documented). A1b/A1c: `walk_units`/`fit_fold` raise, `authorization.check` denies all non-listed steps; `risk-*`/`controls-A1b` are not executable. Accounting reuses original bytecode via private globals (accounting.py) — hand cases covered by the passing tests. Fold masks (train: exit < Jan‑1 of Y; test: execution year = Y) give 52-row 2013 test, identical to Study 1's OOS dates. | – |
| B2 | Calibration windows | **OK** | Evidence `A1a-calibration.json`: all 72 units `train_last_exit` 2010‑12‑27, `validation_last_exit` 2012‑12‑31 (246/103 rows); `fit_trajectory` loads data truncated at 2012‑12‑31 and fits normalizer through 2010‑12‑31 (calibration.py:296-334). Selection rule (mean val loss; ties fewer epochs, larger decay, smaller lr) = calibration.py:371. Frozen config differs from the calibration-time config only in status/frozen/selected fields (git diff 9307103→253abc4). | – |
| B3 | Controls: reproducibility and the three anomalies | **OK / expected** | Re-ran (frozen code, in memory) the 20 noise datasets + sequence-MLP/Transformer, last-linear/MLP, overfit-linear for both the corrected-control and the selected-setting runs: **|recorded − rerun| = 0.0 for every unit** (`out_b_controls_reproduce.json`). Anomalies — see §4. | – |
| B4 | Leakage guards | **OK** with caveats | No `results/final`/`results/runs` access in `src/aatc/study2` or `scripts/study2*` (grep; source-boundary test exists). `b_poison_real_dev.py`: real dev-year fold 2011 for A1a and K (IEF as *proxy* for the sealed equity), models linear/mlp/transformer/linear_flat, all data after 2010‑12‑31 scaled by random factors → every `state::*` array and both normalizer arrays **bit-identical** (all 8 cases), test allocations differ. Seal: `load_confirmation` re-validates freeze (git ancestry + source/config/data-manifest hashes), A1a receipt and unseal receipt with timestamp ordering and file hashes; EWU/EWC refused; unseal receipt opened with `x`. Caveats: M2, M3, minors m3–m4 (software seal only). | see below |
| B5 | Launcher | **OK** (synthetic) | `b_launcher_synthetic.py` (scratch root outside repo): 1 vs 3 workers → byte-identical unit arrays; resume after deleting a unit + DONE and planting orphan staging → completed units untouched (hash and mtime), only missing unit rebuilt (identical bytes), DONE rewritten; flipping one bit of a published `arrays.npz` → `ValueError: published unit hash mismatch`; supervisor: second instance refused (`PermissionError`, file lock), `--stop` kills the whole tree (0 survivors, owner `stopped`), resume after stop reproduces clean-run bytes. Per-unit publication is staging-dir + atomic `os.rename`; `records()` only counts `complete.json` with matching hash. First-fold barrier compares *all* arrays/state/normalizer bytes/dtypes/shape (production.py:72-108) and runs before any later-year unit (runner.py:234-246); stitching concatenates then simulates once with continuity (walk.py:387-413, tested). Not tested: stop with some real units already complete (covered by resume scenario + repo tests), real `-HumanLaunch`. | – |
| B6 | A1a-vs-A comparison | **could not verify / note** | No comparison code exists yet (by design). Study 1 per-seed allocations are committed in `results/final/allocations.csv`, so a seed-0–4 ensemble is recomputable with the committed snapshot (`b_study1_five_seed.py`; reproduces the 10-seed ensemble to ≤2.2e‑16). Definitions agree (mean of allocations over seeds, then simulate). Numbers differ materially: Study 1 Transformer Sharpe **0.6655 (5 seeds)** vs **0.6472 (10)**; ΔSharpe vs static +0.050 vs +0.032; MLP 0.6564 vs 0.6377. The protocol says both are kept; the comparison must state which is primary. LAUNCH.md says "committed final tables"; the 5-seed ensemble is *derived* from them (needs the snapshot), not saved. | minor |
| B7 | Study 1 bytes unchanged on study2 | **OK** | `git diff --name-status v1.1 HEAD` and `main HEAD`: only `HANDOVER.md` modified, everything else *added*; no change to src (non-study2), tests, configs, protocol, snapshot, results/final, tags. `freeze_proof` passes. | – |

Additional Study 2 verification: fast suites (agent, re-run on branch): `tests/study2` 72 passed/10 deselected;
`tests/unit tests/leakage tests/property` 187 passed/9 deselected; `ruff check src/aatc/study2 scripts/study2_launch_K.py` clean;
`mypy src/aatc/study2` 0 errors; tests left the working tree untouched. Slow suites were not run.

## 4. B3 — explanation of the control values

Setting: synthetic controls, A1a = 3 sleeves = 3 raw assets, uniform anchor. `ΔSharpe` is OOS-minus-anchor on 96 test weeks.
Attribution runs (`b_controls_rerun.py attribute`, `out_b_controls_attribute.json`):

| Experiment | Result | Reading |
|---|---:|---|
| Linear noise, uniform anchor, lr1e‑3/wd1e‑2/1000 ep (frozen) | mean −0.905, SE 0.138 | recorded value reproduced |
| same, Study 1's Linear recipe (lr1e‑2, 100 ep) | −0.948 | not a budget artefact |
| same, lr1e‑3, **100 ep** | −0.469 | half of the loss is training length |
| **fitted-static corner anchor** (Study 1 geometry), 1000 ep / Study 1 recipe | −0.481 / −0.568 | half is anchor geometry |
| Last-day Linear, uniform vs corner anchor | +14.9 vs +3.8 (Study 1 recorded +4.4) | uniform anchor ⇒ policy = plain softmax, full simplex reach |
| Oracle bound on this dataset (no cost) | +17.4 | |
| Sequence Transformer, uniform, lr1e‑3/wd1e‑2/1000 | +16.26 (=recorded, 93 % of oracle) | learns the lag‑10 signal almost perfectly |
| Transformer lr1e‑3/wd1e‑4/**100 ep** | +16.03 | |
| Transformer **lr1e‑2**/wd1e‑4/100 ep (= selected) | **+1.51** (=recorded) | |
| Transformer lr1e‑2/wd1e‑4/1000 ep | +4.72 | lr 0.01 is the problem |
| Transformer corner anchor, Study 1 selected recipe | +0.87 (Study 1 recorded +1.97) | |
| Sequence MLP uniform/corner | −0.878 / −0.880 (selected: −0.324) | cannot see lag‑10 information |

Classification (verdict: **expected behaviour, not defects**):
1. **Linear noise −0.905 vs −0.09.** Study 1 benchmarked against a fitted (near-corner) static anchor, which confines `a*+softmax−1/3` to a small part of the simplex; Study 2's uniform anchor makes the controller a free softmax over 3 sleeves (vertex shares 0–10 % in control, i.e. interior), and with 35 features/160 rows/1000 epochs it can overfit noise much more. My re-creation of the corner-anchor case gives −0.48/−0.57, not −0.09, so **about half is attributable to anchor geometry, the rest to training length; I could not reproduce Study 1's −0.09 exactly** (different generator code/settings in Study 1 `evaluation/calibration.py` not re-implemented). The gate is one-sided (mean ≤ +2 SE), so a negative mean passes by construction. Practical consequence (interpretation): the Linear controller will pay a large overfitting cost wherever there is no learnable structure.
2. **Transformer +16.26 vs +1.51.** Same planted signal; the difference is the optimiser setting. The corrected control used the pre-calibration lr 1e‑3 (+16.26 ≈ oracle). The *dev-selected* Transformer uses **lr 0.01**, which learns the planted sequence signal poorly (+1.51; also +4.7 after 1000 epochs) but is the lowest validation-loss setting (mean −0.002368; seed losses −0.00290/−0.00222/−0.00198, spread 0.0009). The sequence gate only requires Transformer > MLP, so +1.51 passes. Not a defect; it does mean the registered gate is weak evidence that the *selected* Transformer is able to exploit sequence structure (see m9).
3. **MLP −0.88 / −0.32.** MLP sees only the last row; the signal sits at lag 10, so any learned deviation is noise → negative ΔSharpe; the selected MLP (100 epochs) overfits less (−0.32). Expected.
Also: the first (un-normalised) A1a controls (`controls-A1a`) already passed with identical sequence values (+16.262/−0.878; noise −0.454), so the "corrected" run was not a retry after failure.

## 5. B/C — findings

| ID | Sev | Finding | Evidence | Fact vs interpretation |
|---|---|---|---|---|
| **M1** | **major** | **Hard stop 4 is likely to trip on a *successful* run, which would write `BLOCKED` instead of `summary.json`/`stitched.npz`, withhold the primary receipt and block unsealing K.** `suspicious_metrics` flags any seed *or* ensemble of any model with placebo percentile > 99 % on Sharpe or CEQ (≈ 24 policies × 2 metrics; production.py:111-134, 222-223; runner.py:297-302). The placebo is a random AR(1) tilt around the **equal-weight** anchor (sd of the null's ΔCEQ ≈ 0.3 pp in Study 1's published null). Public Study 1 numbers: EW CEQ 8.12 %, static (≈ SPY‑heavy) 9.70 %, SPY 13.42 %. Any controller that simply learns a persistent overweight of the equity sleeve would sit ≫ 5 null-SDs above that null. For K, a controller that avoids the weaker EWJ sleeve C (the very mechanism K tests) is flagged in the same way. | production.py:111-134; Study 1 published CEQs; placebo SD from `results/final/placebo.csv` (0.0031) | **Fact:** rule applies per seed/ensemble/metric with a 99 % cut-off. **Interpretation:** the probability of ≥1 trip is high; I did *not* compute the Study 2 null (would violate the test-period rule). D-068 states the conservative choice was deliberate but not its consequence (no K output). Recommend human pre-decision (e.g. trip = mandatory review, outputs kept and published) before launch. |
| **M2** | **major** | **Frozen hash of `data/snapshot/manifest.json` is CRLF-specific.** Working tree has CRLF (`git ls-files --eol`: `i/lf w/crlf`), `freeze.json` stores 8dbb8a67… (CRLF bytes); the committed LF blob hashes to a33f6b9a… `.gitattributes` forces LF on checkout. `freeze_proof` (seal.py:75-77) compares the working tree only. A fresh clone (LAUNCH.md's "another Windows machine" path) or re-checkout of that file → `SealedDataError: frozen data manifest differs` for A1a, K, scratch, unseal. Fails closed (no leak). Other 7 manifests are LF and match. | verified by me: `sha256sum` working vs `git show 253abc4:` | Fact. Launch on this host works as is; do not re-checkout/normalise that file. |
| **M3** | **major** | **K launch gate lives in an unfrozen script and is bypassable.** `scripts/study2_launch_K.py` (added after the freeze in c4db684) is not in `freeze.json`; its hash appears only in `artifacts-D066.json`, which no code verifies. The inherited whole-snapshot checks on EWJ and the latched `K-data-check.json` exist only in that script (lines 45-79). `scripts/run_study2.ps1 -Step K -HumanLaunch` goes straight to the supervisor and the runner, whose only K gate is `load_confirmation` (production.py:61-64): a recorded `passed:false` is ignored. HANDOVER/LAUNCH correctly instruct the guarded script. | grep for `K-data-check` (one hit), runner/production code | Fact. Risk is operator/AI error, not an adversary. |
| m1 | minor | Control evidence `controls-A1a-D066` was produced at `d469a7c` with `dirty: true` (changes committed afterwards as 9307103). Mitigated: I re-ran the recorded units on the frozen code and every value is bit-identical. | evidence manifest provenance; `out_b_controls_reproduce.json` | Fact |
| m2 | minor | Study 2 records `dirty` but never refuses a dirty tree (Study 1 did). `freeze_proof` hashes the frozen files, which covers the executed code, not other tracked files. | runner.py:154-160 | Fact |
| m3 | minor | `primary_complete.json` / unseal receipt can be forged by hand: the proof checks structure, timestamps and the hash of a file the writer controls, not `summary.json` content. Sealed EWJ/EWU/EWC parquets are tracked in git and `aatc.data.snapshot.load_snapshot("data/study2/sealed_k")` would decode them. Disclosed as "software seal". *(agent, confirmed by reading seal.py)* | seal.py:89-111 | Fact; accepted design |
| m4 | minor | K's inherited data checks (calendar, splits, TR cross-check, extreme-return limits) cannot be dry-run without touching EWJ; a failure after unseal = hard stop with no output for the decisive test. | study2_launch_K.py | Could not verify |
| m5 | minor | No A1a-vs-A comparison, secondary Holm-26 family, K Holm family or report code exists yet; only the primary CI is produced by `finish_walk`. | production.py:224-255 | Fact |
| m6 | minor | 5-seed vs 10-seed Study 1 benchmark differ (§B6); which is "A" must be fixed before looking. | `out_b_study1_five_seed.py` | Fact |
| m7 | minor | Linear and Linear-flat controllers are deterministic across seeds (all 5 identical), so "5-seed ensembles" for them are single models; the 18-point calibration seed losses for them are identical (std 0). | calibration evidence | Fact |
| m8 | minor | Dev calibration is noisy: Transformer seed val losses range −0.0020…−0.0029; selected lr = 0.01 (grid maximum), 100 epochs (grid minimum). Anchor-only dev val loss is −0.001558, best settings −0.0020…−0.0024, worst candidates are worse than the anchor. | `out_b_dev_anchor_loss.json` | Fact |
| m9 | minor | Sequence-control gate (Transformer > MLP) is weak (+1.51 passes); no gate on absolute ability. | §4 | Interpretation |
| m10 | minor | Scratch run already fitted the 2013 fold (arrays hold OOS allocations); no statistic computed (`performance_computed:false`; evidence files contain only timing/hash/shape info *(agent)*). | scratch evidence | Fact |
| m11 | minor | `-Stop` with no `owner.json` raises FileNotFoundError; `--status` with `--stop` → status wins. *(agent)* | study2_runtime.py:60 | Fact |
| m12 | minor | Docs: "5.17 GiB free at measurement" is the estimate-time psutil value; the scratch session recorded 4.94 GiB. Tag `study2-freeze` (89cf82c) is two commits behind HEAD and does not contain `launch_K.py`, LAUNCH.md or runtime files (disclosed). *(agent)* | LAUNCH.md/HANDOVER | Fact |
| m13 | minor | Optional forecast evaluation: no end-to-end/poison test for `fit_year`; `summarize` always `passed=True`; HAR negative forecasts are floored at 1e‑12 with no count reported; ordering of years relies on unit directory names. Code reviewed by reading: no leakage found; DM/Holm correct. Never feeds a policy; A1a/K do not import it *(agent)*. | forecast_evaluation.py:68-203, risk.py:78 | Fact |
| m14 | minor | `align_vix` understates quote age when a quote date is off-calendar (unused in A1a/K). *(agent)* | risk.py:95 | Fact |
| m15 | minor | Study 1 evaluation ran on a dirty tree (A9) and Study 1 test `test_report.py` was edited between v1.0 and v1.1 (not a frozen test). | primary.json; git diff v1.0 v1.1 | Fact |
| m16 | minor | `lambda` 0.5 reused from Study 1's grid-edge selection (A8-i); Study 2 therefore targets a vol that Study 1's own dev static never reached. | lambda.json | Interpretation |
| m17 | minor | Design history: A1b/A1c were withdrawn after the Linear risk control failed and the narrowed A1a/K design was set after Study 1's 2013+ results were public; disclosed prominently (PROTOCOL §1, D‑066). | docs/study2 | Fact |

## 6. What I could not verify

- Real K data eligibility (EWJ calendar vs SPY, splits, corporate actions, adj-close cross-check) — sealed.
- Whether `study2-freeze` and `study2` are pushed with identical content on `origin` (no network); my branch tracks `origin/study2` at c4db684.
- Any real A1a/K walk-forward behaviour at full scale (RAM pool planning on 14 folds, ~2.7 h projection), `-HumanLaunch` paths, Windows sleep inhibition.
- Slow test suites (`-m slow`), Study 1 notebook re-execution, and the byte-level Study 1 export inventories (I checked content, not the release hash files).
- Study 1's exact control generator (to explain −0.09 vs −0.48 fully) and Study 1's calibration grid (`grid.csv`) beyond the λ selection and the committed selected settings.
- Absence of Study 2 placebo percentiles for any real policy (deliberately not computed).
- Forecaster GPU environment reproducibility (optional step).

## 7. Reproducing this audit

`scripts/audit_claude_full/`: `a_study1_recompute.py`, `a_study1_leakage.py`, `a_study1_robustness.py`,
`b_controls_rerun.py {reproduce|attribute}`, `b_poison_real_dev.py`, `b_launcher_synthetic.py <scratch_dir>`,
`b_dev_anchor_loss.py`, `b_study1_five_seed.py`. All read-only on repository data; the launcher test
writes only to the given scratch directory. Outputs: `out_*.json`, `log_*.txt`.
