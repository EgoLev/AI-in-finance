# Study 5 plan (stage 1 draft): tasks, reuse, runtime feasibility, risks

**STATUS: DRAFT.** This plan accompanies `docs/study5/PROTOCOL.md` (cited as "P §n"). Nothing is
implemented, trained, measured or launched. Every runtime number below is an **unmeasured analytic
scenario**: no GPU or CPU timing was taken for Study 5 and no network was initialised. The arithmetic
was done with a small pure-`math` script in the scratchpad (no simulation, no torch).

## 1. Tasks for stage 2 (after the human approves and freezes the protocol)

Each task follows the project loop: plan note, tests first where marked, acceptance checks, commit by
file name, HANDOVER update. "Human" marks a real launch through the launcher with `-HumanLaunch`; the
agent never launches.

| Id | Task | Device | Acceptance | Launch |
|---|---|---|---|---|
| S5-0 | Human approves the protocol (O1-O13) and freezes it: lock hash and tag | none | lock file and hash recorded | human |
| S5-1 | **Tests first**: P §12 tests 1-7 and 9 against stubs, committed before the code they guard (frozen-test rule) | CPU | tests exist and fail on stubs; commit hash recorded | agent |
| S5-2 | Modules of section 2 (simulators, pricing, P&L, baselines, policy, CVaR/bootstrap, backtest guard, launcher) | CPU | fast suite, ruff, mypy; S5-1 tests pass unchanged | agent |
| S5-3 | Generate train and validation sets; simulator gate (P §3.5) | CPU | gate passes, or the gate-failure stop is triggered | agent (synthetic only, minutes) |
| S5-4 | GPU determinism preflight (P §12 test 8) and **runtime pilot**: two configs (depth 2/width 32 and depth 4/width 128), seed 0, 10 epochs each | GPU | identical hashes; measured `t_k`, `F_eff` and peak VRAM recorded; section 3 re-projected | human |
| S5-5 | Random search: 60 configs x 3 seeds x 2 simulators at 10 bp | GPU | 360 units, at most 20% non-finite; selected configs recorded | human |
| S5-6 | Final ensembles: 2 simulators x 4 costs x 10 seeds, plus the no-signal ensemble (10 seeds) | GPU | 90 units | human |
| S5-7 | WW `gamma*` and best baseline on validation; controls P §8.1 and §8.2 | CPU + GPU forward | both pass, or a hard stop 3 analogue is triggered | human |
| S5-8 | Model freeze record (hashes of weights, configs, `gamma*`, best baselines, protocol lock) | CPU | `freeze_proof`-style guard green | agent |
| S5-9 | Generate the test, held-out and GBM-VIX sets; evaluate P §9 and §11; bootstraps; Holm | CPU + GPU forward | families computed; P §8.3 checks done | human |
| S5-10 | Real SPY backtest, once (P §10) | CPU | 116 options; labels as in P §10.3 | human |
| S5-11 | Report, `results/study5/final/`, HANDOVER, LLM-use log | none | neutral labels (P §11) | agent |

A hard stop in any task means: write `BLOCKED`, commit the evidence and stop. Nothing is retuned.

## 2. Reuse and new code

**Reused unchanged** (signatures read in stage 1):
- `aatc.evaluation.inference.stationary_indices(periods, draws, mean_block, seed)`: the overlapping
  real-option sensitivity.
- `aatc.config.BOOTSTRAP_CI_QUANTILES`.
- `aatc.study2.forecast_evaluation.holm(p)`.
- `aatc.study2.forecaster.initialize`: the deterministic CUDA settings, copied as a pattern, not
  imported, because its model class is the LSTM.
- `aatc.data.returns.open_to_open(frame, starts, ends)`: dividend crediting on real paths.
- `aatc.execution.choose_workers`: RAM-maximised CPU pools, ceiling 11.
- `aatc.study2.runner`: `unit_task` staging, then atomic rename, `records` hash check, `status`,
  `execute` resume signature, `host` check.
- `aatc.study2.artifacts.publish_json` and `write_arrays`.
- `aatc.study2.seal.digest` and the `freeze_proof` pattern.
- `aatc.study2.authorization.check` pattern (`-HumanLaunch`).
- `scripts/run_study2.ps1`, as the template for `scripts/run_study5.ps1`.
- `environments/study2-forecaster` (torch 2.6.0+cu124, `aatc` editable; no scipy).
- `results/study5/estimation.json`, read-only, as the only data input before the freeze.

**Not reusable as is.**
- `bootstrap_pair` is wired to the weekly Sharpe/CEQ estimands and stationary blocks. Study 5 needs
  an iid path bootstrap of a CVaR difference (P §5.2).
- `aatc.portfolio.simulator` is the 4-asset allocation simulator. The hedging P&L (P §2.2) is a
  different accounting identity. R6 ("one simulator") is honoured inside Study 5: one P&L function
  serves training, the baselines, the controls and evaluation.

**New, not written in stage 1:**
- `src/aatc/study5/` (a new package; no frozen file is edited, D-083):
  - `simulate.py`: GBM, Heston full truncation, seed and chunk scheme;
  - `pricing.py`: BS and the Heston characteristic-function pricer with Greeks, numpy only, using
    Gauss-Legendre from `numpy.polynomial.legendre`;
  - `pnl.py`;
  - `baselines.py`: no hedge, BS delta, WW band;
  - `policy.py`: network, RU objective, state-feedback ensemble;
  - `train.py`;
  - `evaluate.py`: CVaR, paired path bootstrap, families;
  - `backtest.py`: real paths and the freeze guard;
  - `workflow.py`: unit definitions.
- `scripts/run_study5.ps1` and `scripts/study5_runtime.py`.
- Tests in `tests/study2/test_s45_s5_*.py`.

## 3. Runtime feasibility (analytic scenarios; nothing measured)

### 3.1 Inputs

- **Path-steps per epoch.** `N_tr = 2^18` training paths x `n = 30` steps = 7.86 M path-steps;
  `N_va = 2^17` validation paths.
- **Batches.** `B = 4096`, so `N_tr/B = 64` minibatches per epoch.
- **Network size.** Parameters `P = 5w + (d-1)(w^2 + w) + w + 1` for 4 inputs. The range is
  1,249-50,305. Scenarios use the grid mean `P = 14,934`, a stated simplification: the random search
  samples depth and width uniformly, so this is the expected size.
- **FLOPs.** Supervised scaling from the brief: training costs `6 P` FLOPs per path-step (forward and
  backward) and forward-only scoring `2 P`.
- **Unmeasured GPU parameters** (RTX 3050, 4 GB):
  - effective float32 throughput `F_eff`;
  - fixed per-sequential-step overhead `t_k`: kernel launches for the forward and backward pass of
    one time step of one minibatch, including the elementwise P&L operations.
- **Anchor.** The only Study 5-relevant GPU anchor is the Study 2 LSTM fit: 28.031 s for 20 epochs
  (`docs/study2/DECISIONS.md` D-063). Peak VRAM was 77,417,472 bytes (`docs/study2/hardware.json`).
  That run had 49,904 windows at batch 256, so 3,900 optimiser steps, i.e. about 7.2 ms per step.
  - It ran a cuDNN-fused LSTM fed by a per-item Python DataLoader. It therefore bounds the per-step
    overhead loosely, but it says nothing about FLOP throughput for this workload.
  - Its VRAM figure covers allocations only, not the CUDA context.
- **Epochs per fit `E`.** Early stopping with patience 20 and a cap of 200.
- **Setup.** 10 s per fit (data transfer, initialisation, checkpoint writes).

### 3.2 GPU formulas and scenarios

```
t_epoch = (N_tr/B) * [ n * t_k + 6 P B n / F_eff ]  +  (N_va/16384) * n * t_k/3 + 2 P N_va n / F_eff
t_fit   = E * t_epoch + 10 s
GPU     = (360 search + 80 final + 10 no-signal) * t_fit            (one GPU fit at a time, P §13)
```

| Scenario | F_eff | t_k | E | t_epoch | t_fit | search (360) | final (80) | no-signal (10) | **GPU total** |
|---|---|---|---|---|---|---|---|---|---|
| low | 2.0 TFLOP/s | 0.3 ms | 60 | 1.01 s | 71 s | 7.07 h | 1.57 h | 0.20 h | **8.8 h** |
| central | 1.0 TFLOP/s | 0.6 ms | 120 | 2.02 s | 253 s | 25.27 h | 5.61 h | 0.70 h | **31.6 h** |
| high | 0.4 TFLOP/s | 1.2 ms | 200 | 4.46 s | 901 s | 90.11 h | 20.02 h | 2.50 h | **112.6 h** |

- **Per-fit range across configs.** The largest network (50,305 parameters) is about 3.4x the mean on
  the FLOP term, but has the same `t_k` term.
- **Tasks outside the table.** S5-4 (pilot and determinism preflight, about 4 short fits) adds well
  under 1 h in every scenario.
- **GPU forward passes for the control and test evaluations (S5-7, S5-9).** Hedge paths do not depend
  on the evaluation cost (cost enters only the CPU P&L), so each ensemble runs once per path set:
  - about 30 M paths x 30 steps x 10 members x `2P` = 2.7e14 FLOP, i.e. 0.04-0.19 h in the scenarios;
  - chunk overhead about 460 chunks x 300 member-steps x `t_k/3`, under 2 min.
- **Peak VRAM** (unmeasured estimate). Activations are about
  `B * w * d * n * 3 * 4 bytes = 0.75 GB` at depth 4, width 128, plus the CUDA context (unmeasured,
  typically several hundred MB). This is within 4 GB for one fit.

### 3.3 CPU stages (unmeasured per-element costs; serial time, then wall time with RAM-maximised workers)

Wall time = serial time x the brief's wall/serial ratio, 0.407 (A1a) or 0.551 (K).

| Stage | Formula | low / central / high (serial) |
|---|---|---|
| Heston paths, M = 10 | `n_paths * 30 * M * c_e`, with n_paths = 2^18 + 2^17 + 2^20 + 4*2^18 = 2,490,368 plus the gate's M = 50 re-simulation of 2^17 (= 655,360 M=10-equivalents); `c_e` = 20 / 40 / 80 ns | 19 s / 38 s / 76 s |
| GBM and independent-payoff paths | exact, about 30 normals per path | < 10 s |
| Heston premiums | `n_paths * 512 nodes * c_f`, `c_f` = 50 / 100 / 200 ns | 64 s / 127 s / 255 s |
| Model-aware reference (P §6.4) | 5 Heston sets (test, H1-H4) x 2^18 paths x 30 steps x 512 nodes x 3 x `c_f` = 6.04e10 x `c_f` | 0.84 h / 1.68 h / 3.36 h |
| WW grid on validation | 13-17 `gamma` x 2 simulators x 3 costs x 2^17 x 30 | < 5 min |
| Registered bootstraps | 8 contrasts x 5000 x 2^20 x `c_b`, `c_b` = 20 / 40 / 80 ns | 0.23 h / 0.47 h / 0.93 h |
| Descriptive bootstraps | about 50 x 2^20 path-equivalents x 5000 x `c_b` | 1.46 h / 2.91 h / 5.83 h |
| Real backtest | 116 options and the overlapping variant | < 5 min |

**CPU total** (all rows), serial: about 2.7 / 5.3 / 10.4 h. Wall time with workers: low 1.1-1.5 h,
central 2.1-2.9 h, high 4.2-5.7 h.

### 3.4 Totals and the 8-hour rule

| Scenario | GPU | CPU (wall) | Total |
|---|---|---|---|
| low | 8.8 h | 1.1-1.5 h | about 10 h |
| central | 31.6 h | 2.1-2.9 h | about 34 h |
| high | 112.6 h | 4.2-5.7 h | about 118 h |

- **Flag: every scenario exceeds 8 hours.** This is the hard stop 6 condition, as at T09 for Study 1
  (resolved for T10 only by D-040). The Study 2 protocol, D-060 section, allows human-launched
  multi-session runs above 8 h. The human instruction for Studies 4 and 5 says "Multi-day training is
  acceptable".
- **Proposed handling (O3).**
  1. A `[human]` authorisation, analogous to D-040, of multi-session human launches for S5-5 and S5-6.
  2. After S5-4, re-project with the measured `t_k`, `F_eff` and VRAM.
  3. If the measured central projection exceeds 72 h, the human chooses among the reduction options
     (O3 b-d) before S5-5. No reduction is applied without that decision.
- **The search dominates** (80% of GPU time). Reduction options that leave the research design
  unchanged:
  - concurrent GPU fits (VRAM permitting; this breaks Study 2's one-fit rule, so a human decision is
    needed);
  - CUDA graphs to cut `t_k`. This is runtime only, and determinism must be re-verified.
- **Options that change the design** (human only): a 30-config search, or an epoch cap of 100.

## 4. Launcher and isolation

- **Launcher.** `scripts/run_study5.ps1 -Step <step> [-Status] [-Stop] [-HumanLaunch]`. It is
  ASCII-only and calls `scripts/study5_runtime.py`, a supervisor modelled on `study2_runtime.py`.
  - Steps: `s5-gate`, `s5-pilot`, `s5-search`, `s5-final`, `s5-controls`, `s5-freeze`, `s5-test`,
    `s5-robust`, `s5-real`.
- **Atomic units.** Each unit stages its arrays and metadata in a fresh directory, writes
  `complete.json` with the `arrays.npz` sha256, then renames the directory into `units/<id>`.
  Partial staging never counts.
  - A search, final or no-signal unit is one fit (simulator, cost, config, seed). It stores the
    best-epoch weights, the per-epoch validation CVaR, the best epoch, its status, seconds and peak
    VRAM.
  - An evaluation unit is one (ensemble or baseline, path set). It stores per-path losses at the four
    costs, as float64.
  - A bootstrap unit is one contrast.
- **Resume.** It requires the identical unit-list signature on the same host (`execute` rule).
  `status` only reads published units and verifies their hashes.
- **Stop.** `-Stop` stops the whole process tree and releases the lock.
- **Sleep inhibition.** Only while a step runs.
- **Manifests.** Each step's manifest records git SHA, dirty flag, protocol lock hash, the
  estimation.json sha256, package versions (torch, CUDA, driver), device, dtype, seeds, workers,
  memory budgets and wall time (R8).
- **Isolation.**
  - GPU steps run with `environments/study2-forecaster/.venv`.
  - CPU steps run with the main `.venv`.
  - Outputs go under `results/study5/runs/<step>/`. They are immutable and gitignored like
    `results/runs/`. Committed summaries go to `results/study5/final/`.
  - The preservation test's `:!results/study5` pathspec (D-085) already covers this tree.
- **Authorisation.** Real (non-synthetic) steps refuse to run without `-HumanLaunch`. `s5-test`,
  `s5-robust` and `s5-real` refuse to run without the freeze record.

## 5. Risk register

| Risk | Effect | Mitigation in the draft |
|---|---|---|
| Heston poorly identified (R^2 0.002-0.005; `kappa <= 0` in 64/8/112 of 1000 draws; ±25% ranges narrower than sampling uncertainty) | the "Heston world" is a stylised domain, not SPY's dynamics | P §3.4 labels it so in every report; held-out H1-H4 lie outside the ranges, with H4 at slow mean reversion; claims stay inside the simulators |
| VIX as proxy (30 calendar days, about 21 sessions, versus a 30-session option; SPX, not SPY; variance-swap rate above ATM IV; variance premium 1.18x/1.50x) | BS-delta and WW baselines use a mis-specified vol, and the network may gain from re-mapping the proxy rather than from cost handling | model-aware oracle reference (P §6.4); per-regime reporting; limitation stated |
| Sim-to-real gap (drift, jumps, dividends, variance premium, overnight gaps) | real backtest is unlike training | real backtest descriptive only, evaluated once, never a success path |
| CVaR estimation noise (5% tail; validation SE 0.33-0.47%; real tail about 6 of 116 options) | noisy selection; real CVaR nearly uninformative | 2^20 test paths (paired SE <= 0.41% pessimistic); paired bootstrap; real labelled n = 116 |
| Discrete-hedging benefit makes the zero-cost CVaR criterion lenient (better is allowed) | a network far from delta could pass (i) | criterion (ii), MAD <= 0.02, and the too-good trigger at -10% |
| MAD near maturity: the BS delta is step-like and a discrete-time optimum may legitimately differ | possible false control failure | MAD for t <= 27 reported; tolerance revisable before the freeze only (O6) |
| Deep hedging versus WW fairness (WW is asymptotic and derived for exponential utility, not CVaR) | baseline possibly weak | `gamma` tuned on validation for CVaR with a 13-point grid and an edge-extension rule; same proxy information; best baseline fixed before the test |
| Runtime unmeasured; at least 8.8 h in every scenario | hard stop 6 condition | pilot S5-4, human authorisation (O3) |
| GPU nondeterminism (an op without a deterministic kernel) | irreproducible weights | `use_deterministic_algorithms(True)` raises; byte-identical preflight blocks the launcher |
| Feller violation and truncation bias | premium and payoff mismatch | M = 10, gate (a); M = 50 sensitivity |
| Sparse CVaR gradient (only about 5% of paths contribute) | slow or unstable training | RU objective with learned `w`; B = 4096; early stopping; non-finite rule |
| Choice of crisis share (0.5) defines the estimand | results depend on the mixture | per-regime results reported (O8) |

## 6. Not done in stage 1

No code, no tests, no simulated paths, no GPU use, no timing, no training, no test or real-path
evaluation. Post-2012 data access was limited to the SPY and VIX `Date` columns, to count 3,489
sessions and 116 options (P §10.1).

## 7. Handover state

This draft awaits the Codex review (`docs/review/codex-study5.md`, by the lead) and the human
decisions O1-O13 (P §15). Stage 2 starts at S5-0 only after explicit human approval.
