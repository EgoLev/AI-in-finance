# Study 4 plan (stage 1 draft): tasks, reuse, runtime feasibility, launch, risks

**STATUS: DRAFT.** Companion to `docs/study4/PROTOCOL.md` (draft, not frozen). Nothing here has been
implemented, fitted or launched. Runtime numbers are analytic scenarios from stated assumptions,
not measurements; no model was trained to obtain them.

## 1. Task list (after human review of the protocol; each: plan, tests first where marked, acceptance, commit)

| id | task | output | tests (offline, synthetic, `tests/study2/test_s45_*.py`, marker `unit`, `tmp_path`; D-083) |
|---|---|---|---|
| S4-01 | Resolve open questions O1-O14; freeze-candidate protocol | PROTOCOL.md revision, DECISIONS entries | none |
| S4-02 | Feature builder: eligibility, 6 characteristics, rank standardisation, macro lags and scaling, 60-input Kronecker vector (tests first) | `aatc/study4/features.py` (new) | hand-computed characteristic values on a toy panel; tie rule; P1, P2, P3 poisoning |
| S4-03 | Recount and freeze sample counts with the fixed audit script | counts in the protocol | counts equal 516/22,316, 180/8,820, 434/21,266 |
| S4-04 | Window weights, block builder (search split and refit `Y`) | `aatc/study4/blocks.py` | weights formulas; P4 block identity |
| S4-05 | OLS and IPCA (ALS, normalisation, predictive `lambdahat`) | `aatc/study4/linear.py` | IPCA recovers Gamma on a simulated exact-factor panel; OLS equals closed form |
| S4-06 | MLP and CAE (managed portfolios on `(1, c)`, prediction rule) | `aatc/study4/networks.py` | shapes; managed-portfolio formula; determinism (P7) |
| S4-07 | Controller over 49 industries (masked softmax, anchor `1/N_t`, weighted loss) | `aatc/study4/controller.py` | initialisation equals 1/N exactly; unit weights reproduce `allocation_loss` |
| S4-08 | Portfolio rules and accounting (long-short legs, tilt), metrics, R2 | `aatc/study4/portfolios.py`, `metrics.py` | tilt weights sum to 1; spread formula; R2 formula by hand |
| S4-09 | Inference wrapper (bootstrap pair, Holm, DM, score/allocation placebo) | `aatc/study4/inference.py` | p-value formula; Holm example; placebo seeds |
| S4-10 | Runner and launcher (units, manifests, resume) | `aatc/study4/runner.py`, `scripts/run_study4.ps1` | resume, signature mismatch refusal, status without side effects |
| S4-11 | Search (human launch) | `results/study4/runs/search/` | P5 |
| S4-12 | Controls C1/C2 (human launch) | `results/study4/runs/controls/` | generator hand test before any fit |
| S4-13 | Freeze (protocol lock, tag) | lock file | frozen-test check |
| S4-14 | Walk-forward + ablation (human launch, multi-session) | `results/study4/runs/walkforward*` | P4 on every refit |
| S4-15 | Evaluation and report | `results/study4/final/` | none new |

Order constraints: S4-02 before every model; S4-11 and S4-12 before S4-13; S4-14 only after S4-13.

## 2. Reuse (no new engine) and new modules

Reused, read-only (signatures checked in stage 1):
- `aatc.study2.french` (`parse_daily`, `fetch`, `acquire_french`; manifest format) and the stage-1
  parsers in `scripts/study45_data/` (monthly French, Goyal, FRED).
- `aatc.study2.seal` (`digest`, `unseal`, `freeze_proof`, receipts) for a sealed universe, if chosen.
- `aatc.portfolio.simulator.simulate(p, R, kappa, smooth_eps=None)` through
  `aatc.study2.accounting.engine(assets=49, sleeves=49)` / `bind` (dimension rebinding, no copy of the
  accounting code); per long-only leg, tilt, 1/N and controller.
- `aatc.training.loss.allocation_loss` / `mean_variance` (controller, unit weights) and
  `aatc.models.allocation.residual_allocation`, `project_simplex`.
- `aatc.evaluation.inference.stationary_indices(periods, draws, mean_block, seed)`; the algebra of
  `bootstrap_pair`, `ar1_innovations`, `placebo_null` (these three read the Study 1 `Protocol` object,
  so Study 4 needs a thin wrapper with its own config).
- `aatc.evaluation.metrics.paired_estimands(r, rf, annualization, lambda_)` and `path_metrics`.
- `aatc.study2.forecast_evaluation.holm(p)` and `dm_test(difference, lag)`.
- Launcher pattern `scripts/run_study2.ps1` (`-Step`, `-Stop`, `-Status`, `-HumanLaunch`) and
  `aatc.study2.runner` (`execute`, `status`, `records`, memory classes, `BLOCKED.json`/`DONE.json`,
  signature and host checks). The Study 2 runner hard-codes its steps, so Study 4 needs its own runner
  module following the same pattern.
- `environments/study2-forecaster` (isolated CUDA 12.4) only if O10 chooses the GPU.

New (not written in stage 1): `aatc/study4/{features,blocks,linear,networks,controller,portfolios,
metrics,inference,runner,config}.py`, `configs/study4.yaml`, `scripts/run_study4.ps1`, tests as above.
Frozen `src/` modules are not edited (D-083).

## 3. Runtime feasibility (analytic scenarios; nothing measured for Study 4)

**Inputs recorded.** Training rows at the search split `n_0 = 22,316`, validation rows `n_v = 8,820`;
each later refit adds one year of 49 industries: `n(Y) = 22,316 + 588 (Y - 1990)`, 37 refits
(1990..2026). Sum over refits `R_wf = sum_{k=0}^{36} (22,316 + 588 k) = 1,217,300` rows (expanding and
exponential windows; rolling 30 years at most `360 x 49 x 37 = 652,680`). Controller training months
`sum_k (516 + 12 k) = 27,084`. The selected window is frozen, so the walk-forward multiplier for
"window choice" is 1 (all four windows would be x4, not registered).

**Parameter counts** (computed): MLP 60-32-16-8-1 = 2,625 (central), 60-64-32-16-1 = 6,529 (largest);
CAE beta 60-32-16-8-3 plus factor 7x3 = 2,664 (central), 60-64-32-16-5 plus 7x5 = 6,632 (largest);
controller score net 60-32-16-1 = 2,497; macro-free MLP 6-32-16-8-1 = 897.

**Formulas.**
- Supervised fit (MLP, CAE): `t_fit = E x [ (6 P n + 2 P n_v) / g + ceil(n / B) c_step ]`, with `E`
  epochs actually run (early stopping), `P` parameters, `g` effective float64 FLOP/s per worker, `c_step`
  per-step overhead, `B` batch size. Pessimistic anchor-bound variant: `t_fit = E x (n + n_v/3) x
  0.14 ms` (the project controller cost per row-epoch applied to each industry-month; pessimistic because
  that anchor includes per-period simulation).
- Controller fit: `t_fit = E_c x (months + 180/3) x c_row`, `c_row` per month-epoch.
- Stage totals: search `180 x (t_MLP + t_CAE) + 180 x t_ctrl` at `n_0`; walk-forward
  `sum_Y 10 x (t_MLP(n(Y)) + t_CAE(n(Y)) + t_ctrl(Y))`; ablation the same with macro-free sizes;
  controls `5 x 3 x (t_MLP + t_CAE) + 20 x (t_MLP + t_CAE + t_ctrl)`. OLS/IPCA (44 search fits, 37 x 2
  refits, at most 5,000 ALS iterations of a `305 x 305` solve), data preparation, bootstrap and placebo
  are minutes each (unmeasured) and are omitted from the totals.
- Wall = serial x ratio x RAM factor, ratio 0.407 (A1a) or 0.551 (K) with RAM-maximised workers, RAM
  factor 1.43 in the pessimistic case.

**Scenarios** (all inputs unmeasured for Study 4; arithmetic by a stage-1 script):

| scenario | assumptions | search | walk-forward | ablation | controls | serial | **wall** |
|---|---|---|---|---|---|---|---|
| A optimistic | `g` 4 GFLOP/s, `c_step` 1 ms, `E` 40, `B` 4096, central P; controller 0.14 ms/month-epoch, `E_c` 100; ratio 0.407 | 0.8 h | 2.4 h | 1.6 h | 0.1 h | 4.9 h | **2.0 h** |
| B central | `g` 1 GFLOP/s, `c_step` 3 ms, `E` 80; controller 0.49 ms (0.14 x sqrt(49/4)), `E_c` 250; ratio 0.407 | 6.9 h | 19.8 h | 13.6 h | 1.0 h | 41.2 h | **16.8 h** |
| C pessimistic | anchor-bound 0.14 ms per industry-month-epoch, `E` 200 (maximum); controller 1.715 ms (0.14 x 49/4), `E_c` 500 (maximum); ratio 0.551, RAM x1.43 | 95 h | 276 h | 276 h | 16 h | 664 h | **523 h** |

Per-stage wall in scenario B: search 2.8 h, walk-forward 8.0 h, ablation 5.5 h, controls 0.4 h.

**8-hour flag.** Scenario B and C totals, and the B walk-forward stage alone, **exceed 8 hours**.
Hard stop 6 applies to any unattended run above 8 hours without human authorisation. The human
instruction states "multi-day training is acceptable" for Studies 4-5; the D-040 precedent (human-
launched multi-session execution, design unchanged) is the proposed mechanism, to be recorded as an
explicit Study 4 decision before launch (O10). Before the search launch, one unit per memory class is
measured serially (the Study 2 runner rule) and the estimate is replaced by `measured x counts`; if the
measured projection exceeds scenario B by more than 2x, the run stops for a human decision `[auto]`.

**Reduction levers (not chosen; O10):** GPU float32 for MLP/CAE in the isolated environment (the
GPU LSTM anchor: 20-epoch fit 28.0 s with 77 MB VRAM, so VRAM is not binding for 6,600-parameter
networks; float32 changes numerics and needs a determinism test); ablation with 5 seeds (halves that
stage); maximum epochs 100 (bounds C). None changes the design if decided before the freeze.

## 4. Launcher and execution

The Study 2 pattern: `scripts/run_study4.ps1 -Step <search|controls|walkforward|ablation|evaluate>
[-Status] [-Stop] [-HumanLaunch]`; a Python supervisor owns the process tree. Atomic units: one unit
= (model, configuration or frozen config, seed, refit year, input set); each writes its outputs and a
hash record atomically (temporary file, then rename); resume runs only missing units and refuses a
changed unit list (signature) or another host. Workers: RAM-maximised, capped at 11 (D-035), one torch
thread each; results independent of worker count (tested). Manifests: git SHA, dirty flag, protocol
hash, data hashes, package versions, seeds, worker count, memory budgets, device, dtype, wall time.
`status` never starts a process. **Only the human launches real runs** (`-HumanLaunch`); the agent
prepares launchers and stops.

## 5. Timeline sketch

S4-01 human review (blocking). S4-02..S4-10 implementation and tests: about 3-5 working sessions.
S4-11 search and S4-12 controls: one overnight session in scenario B. S4-13 freeze. S4-14 walk-forward
and ablation: two to three overnight sessions in scenario B (multi-session). S4-15 evaluation: one
session. No date commitment is made in stage 1.

## 6. Risks for the plan

- Runtime uncertainty spans two orders of magnitude (A to C); only the measured first units decide.
- IPCA with `L = 61` instruments and `K = 5` may converge slowly (5,000-iteration cap, flagged).
- The controller over 49 industries is new (A1a had 3 sleeves); its cost per month-epoch is unmeasured.
- Hard stop 4 (O8) may stop the study after the walk-forward on a genuine momentum effect.
- The audit script bug (counts 40/22,402) must be fixed before S4-03 (the lead is re-issuing it).
- The macro workbook may be re-issued by Goyal; the snapshot hash pins this vintage.

## 7. Review status

Draft for Codex read-only review (`docs/review/codex-study4.md`), at most two rounds, then a simpler
design is proposed if the review does not converge.
