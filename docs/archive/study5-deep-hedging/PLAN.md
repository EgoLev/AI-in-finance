# Study 5 plan (stage 1 draft): tasks, reuse, runtime feasibility, risks

**STATUS: DRAFT.** This plan accompanies `docs/study5/PROTOCOL.md` (cited as "P §n"). Nothing is
implemented, trained, measured or launched. Every runtime number below is an **unmeasured analytic
scenario** calculated from the registered unit inventory and assumed throughput. No GPU or CPU
timing was taken for Study 5 and no network was initialised.

## 1. Tasks for stage 2 (after the human approves and freezes the protocol)

Each task follows the project loop: plan note, tests first where marked, acceptance checks, commit by
file name, HANDOVER update. "Human" marks a real launch through the launcher with `-HumanLaunch`; the
agent never launches.

| Id | Task | Device | Acceptance | Launch |
|---|---|---|---|---|
| S5-0 | Human approves the protocol (O1-O19), execution authorization and study lock/tag | none | lock hash recorded with 60 configs, 200 epochs and ten seeds fixed (W7) | human |
| S5-1 | **Tests first:** P §12 CPU tests, including fixture checks for D2 and W7 | CPU | tests fail on stubs; frozen-test commit hash recorded | agent |
| S5-2 | Implement the modules in §2 | CPU | fast suite, ruff, mypy and all frozen S5-1 tests pass unchanged, including the leaky canaries' rejection | agent |
| S5-3 | Generate train and validation sets, then run the simulator gate | CPU | transitions, seed reproducibility and gate/stop decisions (A1-A2, D1, W1, W5) | agent (synthetic only, minutes) |
| S5-4 | GPU determinism and runtime pilots. GPU: depth 2/width 32 and depth 4/width 128, seed 0, 10 epochs each. CPU: §3.3 timing pilots | GPU + CPU | identical GPU hashes, measured rates, VRAM and RAM recorded, §3 re-projected, overrun rule enforced (D2, W7) | human |
| S5-5 | Random search: 60 configs x 3 seeds x 2 simulators at 10 bp | GPU | 360 units, at most 20% non-finite, a finite eligible winner per simulator (W2, W7) | human |
| S5-6 | Final ensembles at all costs and the no-signal ensemble | GPU | 90 valid fits, all ten seeds present in every ensemble (W2, W7) | human |
| S5-7 | Select WW `gamma*` and validation winners, publish control receipt, run controls | CPU + GPU forward | validation-only selection, both controls pass and any hold is cleared (C3-C4, A3, W2-W5, W7) | human |
| S5-8 | Publish model-freeze receipt | CPU | exact hashes, gate/control outcomes, releases and complete inventory verified under P §8.4 (W4-W5, W7) | agent |
| S5-9 | Generate and evaluate test, held-out and GBM-VIX sets, bootstrap and apply Holm | CPU + GPU forward | guarded generation, full inventory, two fixed families and gate decisions (C1, A3, W4-W7) | human |
| S5-10 | Real SPY backtest, once after freeze | CPU | guard, timestamp/accounting tests, 116 and 3,459 sample labels, flag disposition (C2, A4, W4-W5, W7) | human |
| S5-11 | Report, `results/study5/final/`, HANDOVER, LLM-use log | none | exact labels from P §8.3, §10.3 and §11 (A4, W3-W4, W6) | agent |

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
    the fixed transformed Gauss-Legendre rule (P §3.6) from `numpy.polynomial.legendre`;
  - `pnl.py`;
  - `baselines.py`: no hedge, BS delta, WW band;
  - `policy.py`: network, RU objective, state-feedback ensemble;
  - `train.py`;
  - `evaluate.py`: CVaR, paired path bootstrap, families;
  - `backtest.py`: real paths and timestamp-aware guarded access;
  - `workflow.py`: unit inventory, phase receipts and evaluation guards.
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
- **GPU forward passes (S5-7, S5-9).** The §3.3 inventory gives 461,373,440 member-paths,
  including standalone trajectories. Per trajectory, reuse positions when only the scoring cost
  changes. At `30 * 2P` FLOP per member-path, this is about `4.13e14` FLOP. Include overhead of
  `7,040 * 30 * t_k/3` for chunks of `2^16` paths. Forward wall time adds 0.06/0.13/0.31 h.
- **Peak VRAM** (unmeasured estimate). Activations are about
  `B * w * d * n * 3 * 4 bytes = 0.75 GB` at depth 4, width 128, plus the CUDA context (unmeasured,
  typically several hundred MB). This is within 4 GB for one fit.

### 3.3 Evaluation inventory and CPU stages

Generate the runtime inventory and receipt unit list from the same fixed unit definitions (§4).
An ensemble pass runs all ten members on shared state. A standalone pass runs one member on
its own previous position. A pass may emit losses for multiple scoring costs using those
positions. Classical WW positions are cost-specific. Each two-sided contrast gets one paired
bootstrap unit with 5,000 draws. Per-seed and per-regime metric rows reuse their path losses.

| Set | Paths per set | Trajectories per set | Bootstrap contrasts, total over sets |
|---|---:|---|---|
| Positive and no-signal controls (2 sets) | `2^20` | 1 ensemble, 10 standalone, and its reference (BS or no hedge) | 2 descriptive, one per control |
| GBM and Heston test (2 sets) | `2^20` | 4 matched and 4 cross-simulator ensembles, 40 matched standalone, 6 classical including inception-vol BS | 12 registered (9 Heston, 3 GBM) in six Holm slots, plus 34 descriptive |
| H1-H3 in both simulators, H4 in Heston, GBM-VIX (8 sets) | `2^18` | 4 matched ensembles, 40 matched standalone, 6 classical including inception-vol BS | 32 descriptive, one per set and cost |
| Heston oracle subsamples (5 from test and H1-H4) | `2^18` | 1 oracle, reuse matched ensemble and baseline paths and losses | 20 descriptive, matched ensemble vs validation winner at each cost |
| Real (2 samples) | 116 and 3,459 | 8 ensembles, 80 standalone, 8 classical including both frozen WW grids' selections | 16 descriptive, one per sample, simulator and cost |

In both test sets, the 34 descriptive contrasts are 24 off-diagonal matched-simulator cost
transfers, 8 cross-simulator same-cost transfers, and 2 matched zero-cost contrasts. The
primary and secondary slots cover matched positive costs. Each test or held-out simulator
set's classical passes are no hedge, BS delta, WW at each of 5/10/50 bp and inception-vol BS.
At 0 bp WW reuses BS delta. Score test-set matched ensembles at all four costs, cross-simulator
ensembles at their training cost, and standalone passes at their training cost. Held-out and real
ensemble results use matched costs. Test-best, oracle, frozen-proxy and regime metrics are
descriptive; the paired intervals are exactly the comparisons in the table. Record one additional
descriptive BS-delta CVaR for Heston validation at `M = 50` and 10 bp, alongside its `M = 10` value.

| CPU stage | Unit-based work | Low / central / high (serial) |
|---|---|---|
| Heston generation | 2,490,368 paths x 30 x 10 plus `2^17 x 30 x 50` for the coupled validation sensitivity, at 20/40/80 ns per sub-step | 19 / 38 / 76 s |
| GBM generation | 3,538,944 GBM paths and 1,441,792 no-signal paths with two assets, x 30, at 20/40/80 ns per asset step | 4 / 8 / 15 s |
| Heston premiums | 2,490,368 paths x 512 nodes, at 50/100/200 ns per node. Reuse premium for the coupled validation path. | 64 / 127 / 255 s |
| Heston oracle | 5 sets x `2^18` x 30 x 512 nodes x 3 integral terms, at 50/100/200 ns per term | 0.84 / 1.68 / 3.36 h |
| WW validation | Up to 15 values x 2 simulators x 3 costs x `2^17` x 30, at 200/400/800 ns per step (90 candidates) | 71 / 142 / 283 s |
| Other post-fit accounting | About 9.4 billion path-steps across the trajectory and scoring-cost pairs above, at 20/40/80 ns per step | 187 / 374 / 748 s |
| Registered bootstraps | 12 x 5,000 x `2^20`, at 20/40/80 ns per paired draw element | 0.35 / 0.70 / 1.40 h |
| Descriptive synthetic bootstraps | `(36 x 2^20 + 52 x 2^18) x 5,000`, same rates | 1.43 / 2.85 / 5.71 h |
| Real evaluation overhead | 16 contrasts: `8 x (116 + 3,459) x 5,000` bootstrap elements, plus real forward passes and guarded reads | < 5 min (assumed) |

**CPU total**, serial: about 2.7 / 5.4 / 10.9 h, before real-data overhead. Use serial CPU time for
the scenario totals until S5-4 measures wall time. The pilot times generation, pricing, and P&L on
development fixtures and measures bootstrap throughput separately. Use deterministic synthetic
float64 loss pairs at `2^20` and `2^18` with 100 draws each. Measure single-worker and selected-pool
throughput, peak RAM and per-unit work buffers, including sampled indices, paired arrays and CVaR
scratch. Use one contrast per CPU work unit, `choose_workers`, 25% per-worker headroom, 1 GiB system
reserve, ceiling 11 and one thread per worker. Record settings and extrapolate each size to 5,000
draws over the listed units. Include real-sized fixture checks for the iid and stationary variants.

### 3.4 Totals and the 8-hour rule

| Scenario | GPU fits and forwards | CPU (serial proxy) | Total |
|---|---|---|---|
| low | 8.9 h | 2.7 h | about 12 h |
| central | 31.7 h | 5.4 h | about 37 h |
| high | 112.9 h | 10.9 h | about 124 h |

- **Flag: every scenario exceeds 8 hours.** This is the hard stop 6 condition, as at T09 for Study 1
  (resolved for T10 only by D-040). The Study 2 protocol, D-060 section, allows human-launched
  multi-session runs above 8 h. The human instruction for Studies 4 and 5 says "Multi-day training is
  acceptable".
- **Execution rule (O3).** Obtain explicit multi-session authorization before stage 2. S5-4
  re-projects the central wall time with measured rates and resources, including CPU bootstrap
  throughput. If it exceeds 72 h, write `BLOCKED` and report before S5-5. Resume only if the
  human explicitly authorizes more execution sessions. Keep one GPU fit at a time, the 60-config
  search, 200-epoch cap, and ten-member ensembles fixed.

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
  - A path unit is one admitted set and chunk (or one real sample). An evaluation unit keys the
    set and policy, including ensemble, standalone seed and classical variants, with the admitted
    scoring costs. It stores per-path losses as float64. A bootstrap unit is one named contrast.
- **Resume.** It requires the identical unit-list signature, bound receipts and hashes on the same
  host. `status` reads published units and verifies their hashes. Interrupted staging can be retried.
- **Stop.** `-Stop` stops the whole process tree and releases the lock.
- **Sleep inhibition.** Only while a step runs.
- **Manifests.** Each step's manifest records git SHA, dirty flag, protocol lock hash, the
  estimation.json sha256, source and input hashes, receipt and inventory digests where applicable,
  package versions (torch, CUDA, driver), device, dtype, seeds, workers, memory budgets and wall time.
- **Isolation.**
  - GPU steps run with `environments/study2-forecaster/.venv`.
  - CPU steps run with the main `.venv`.
  - Outputs go under `results/study5/runs/<step>/`. They are immutable and gitignored like
    `results/runs/`. Committed summaries go to `results/study5/final/`.
  - The preservation test's `:!results/study5` pathspec (D-085) already covers this tree.
- **Authorisation.** Each §1 human launch requires `-HumanLaunch`. Apply P §8.4 receipt verification
  to every registered evaluation entry point before generation, decoding or scoring. Phase receipts
  separate development, controls and post-freeze units. Resume and direct generator calls use the
  same guard.

## 5. Risk register

| Risk | Effect | Mitigation in the draft |
|---|---|---|
| Heston poorly identified (R^2 0.002-0.005; `kappa <= 0` in 64/8/112 of 1000 draws; ±25% ranges narrower than sampling uncertainty) | the "Heston world" is a stylised domain, not SPY's dynamics | P §3.4 labels it so in every report; held-out H1-H4 lie outside the ranges, with H4 at slow mean reversion; claims stay inside the simulators |
| VIX as proxy (30 calendar days, about 21 sessions, versus a 30-session option; SPX, not SPY; variance-swap rate above ATM IV; variance premium 1.18x/1.50x) | the network can gain from re-mapping the proxy | descriptive oracle reference (P §6.4) and per-regime reporting |
| Sim-to-real gap (drift, jumps, dividends, variance premium, overnight gaps) | real backtest is unlike training | real backtest descriptive only, evaluated once, never a success path |
| CVaR estimation noise (5% tail; validation SE 0.33-0.47%; primary real tail about 6 of 116 options) | noisy selection; real CVaR nearly uninformative | 2^20 test paths (paired SE about 0.41% pessimistic), paired bootstrap and separate real sample labels |
| Discrete-hedging benefit makes the zero-cost CVaR criterion lenient (better is allowed) | a network far from delta could pass (i) | criterion (ii), MAD <= 0.02, and the too-good trigger at -10% |
| MAD near maturity: the BS delta is step-like and a discrete-time optimum may legitimately differ | possible false control failure | MAD for t <= 27 reported; tolerance revisable before the freeze only (O6) |
| Deep hedging versus WW fairness (WW is asymptotic and derived for exponential utility) | baseline possibly weak | exact-fee validation CVaR on the 13-value grid with one edge extension to 15, same proxy, three frozen primary comparisons |
| Runtime unmeasured; at least 8.8 h in every scenario | hard stop 6 condition | pilot S5-4, human authorisation (O3) |
| GPU nondeterminism (an op without a deterministic kernel) | irreproducible weights | `use_deterministic_algorithms(True)` raises; byte-identical preflight blocks the launcher |
| Feller violation and truncation bias | premium and payoff mismatch | M = 10, gate (a); M = 50 sensitivity |
| Sparse CVaR gradient (only about 5% of paths contribute) | slow or unstable training | RU objective with learned `w`; B = 4096; early stopping; non-finite rule |
| Choice of crisis share (0.5) defines the estimand | results depend on the mixture | per-regime results reported (O8) |

## 6. Not done in stage 1

Code, tests, simulation, GPU use, timing, training and evaluation are future stages. Stage 1 decoded
only the post-2012 SPY and VIX `Date` columns to count 3,489 sessions and derive the 116 and 3,459
options (P §10.1). The audit hashed the full parquet files as bytes.

## 7. Handover state

**STATUS: DRAFT, NOT FROZEN (revision 1); Codex review round 1: FAIL (3 critical / 8 major / 2 minor); fixes applied, UNREVIEWED**

Revision 1 addresses `docs/review/codex-study5.md` and awaits re-review and the human decisions
O1-O19 (P §15). Stage 2 starts at S5-0 after explicit human approval.
