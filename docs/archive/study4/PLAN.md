> **Archived design - never executed; kept for the record.** See [docs/INDEX.md](../../INDEX.md). (Moved to `docs/archive/` in D-128.)

# Study 4 plan (stage 1 draft, revision 1): tasks, test ownership, reuse, runtime, launch, risks

**STATUS: DRAFT.** Companion to `docs/archive/study4/PROTOCOL.md` (draft, not frozen; revision 1 after the
Codex review `FAIL`). Nothing here has been implemented, fitted, measured or launched. Runtime numbers
are analytic scenarios from stated assumptions, not measurements; no model was trained to obtain them.

## 1. Task list (after human review; each task: plan, tests first where marked, acceptance, commit)

All tests: `tests/study2/test_s45_*.py`, offline, `tmp_path` only, marker `unit` (`slow` where stated;
D-083). "Tests first" tests are committed before the implementation and recorded as frozen test
commits (the T02/T05 pattern).

| id | task | output | tests (owner of every protocol test) |
|---|---|---|---|
| S4-01 | Resolve O1-O15; freeze-candidate protocol; DECISIONS entries for the hard stop 3/4 mappings (O15, O8) and the multi-session rule (O10) | PROTOCOL.md revision, DECISIONS | none |
| S4-02 | Feature builder: eligibility, 6 characteristics, rank standardisation, macro availability table and receipts, scaling, 60-input vector | `aatc/study4/features.py` | **tests first:** hand-computed characteristics on a toy panel (incl. `mom` window `t-11..t-1`), tie rule, recorded counts (516/22,316; 180/8,820; 434/21,266; 441/21,609; subperiods 120/5,880 and 314/15,386), **P1**, **P2**, **P3(a)** |
| S4-03 | Ledger and input bundles: holding periods, `R^H`, `RF^H`, zero-fill counter, bundles `B_1990..B_2026` with hashes and the cutoff-guarded reader | `aatc/study4/ledger.py`, `bundles.py` | **tests first:** boundary examples E1-E6 (PROTOCOL 3.5), zero-fill count 13 on the real snapshot, bundle reader raises on a row after its cutoff |
| S4-04 | Window weights and block builder (search split, refit `Y`, controller decision blocks) | `aatc/study4/blocks.py` | weight formulas by hand; E4; **P3(b)** |
| S4-05 | OLS and IPCA (solve checks, normalisation, convergence, predictive `lambdahat`) | `aatc/study4/linear.py` | OLS equals the closed form; IPCA on an exact-factor panel (seed 40501) recovers the span `Gamma Gamma'` and the forecasts (not raw `Gamma`); a singular system fails; rotation invariance of predictions; linear parts of **P4(a)**, **P7(a)** |
| S4-06 | MLP and CAE (global objective, batch objective, managed portfolios, forecast-error checkpointing, ensemble aggregation) | `aatc/study4/networks.py` | batch objective equals the global objective with one full batch; hand example of the `wbar` normalisation; managed-portfolio formula; ensemble sum order; **P4(a)(b)**, **P7(a)** |
| S4-07 | Controller over 49 industries (masked softmax, anchor `1/N_t`, weighted loss) | `aatc/study4/controller.py` | **P7(c)**; unit weights reproduce `allocation_loss`; controller block cutoff |
| S4-08 | Portfolio rules and accounting (dollar-neutral long-short, tilt, 1/N, controller) | `aatc/study4/portfolios.py` | **tests first:** long-short hand examples (a)-(c) of PROTOCOL section 8, total order and all-ties case, tilt sums; **P6** |
| S4-09 | Metrics and inference wrapper (R2, Sharpe, CEQ, drawdowns, undefined handling, bootstrap, Holm, DM, placebo array) | `aatc/study4/metrics.py`, `inference.py` | formulas by hand; RF zero for long-short; undefined estimand -> criterion not met / p = 1; p formula and Holm example; placebo shape (1000, 434, 49), seed and shared stream |
| S4-10 | Runner and launcher (units, manifests, resume, bundle-only reads, worker rule) | `aatc/study4/runner.py`, `scripts/run_study4.ps1` | resume, signature refusal, status without side effects; **P5(c)**; **P7(b)** worker-count check; **P8** if O2 chooses a sealed universe |
| S4-11 | Timing stage (**only after explicit human approval**): 5 timing units, serial | `results/study4/runs/timing/` | estimate replaced by measured x counts; stop if above 2x scenario B |
| S4-12 | Search (human launch) | `results/study4/runs/search/` | **P5(a)(b)** (`slow`, reduced budget) pass before the launch |
| S4-13 | Controls C1/C2 (human launch) | `results/study4/runs/controls/` | generator hand test before any fit: grid moments (`E[c^2] = 25/72`), oracle 5.577%/2.641%, `SeedSequence` stream layout |
| S4-14 | Freeze (protocol lock, tag) | lock file | frozen-test check |
| S4-15 | Walk-forward, macro ablation, all-data linear sensitivity (human launch, multi-session) | `results/study4/runs/walkforward*` | 15 verification repeats (PROTOCOL end of section 12) bit-identical |
| S4-16 | Evaluation, hard stop 4 gates, report | `results/study4/final/` | gates G1/G2 computed before any success statistic is published |
| S4-17 | Only if O2 is not (a): Study 4 seal module and sealed download | `aatc/study4/seal.py` | **P8** |

Order constraints: S4-02/S4-03 before every model; S4-11 (if approved) before S4-12; S4-12 and S4-13
before S4-14; S4-15 only after S4-14; S4-17 download only after O2 and before S4-14, unseal only after
S4-16's primary completion.

## 2. Reuse (no new engine) and new modules

Reused, read-only:
- `aatc.study2.french` parsers and manifest format; stage-1 parsers in `scripts/study45_data/`.
- `aatc.portfolio.simulator.simulate(p, R, kappa, smooth_eps=None)` through
  `aatc.study2.accounting.engine(assets=49, sleeves=49)` / `bind`, for long-only books only. The
  long-short book is a new pure function (its notional reset is not the simulator's convention).
- `aatc.training.loss.allocation_loss` / `mean_variance`; `aatc.models.allocation.residual_allocation`,
  `project_simplex`.
- `aatc.evaluation.inference.stationary_indices`; the algebra of `bootstrap_pair`, `ar1_innovations`,
  `placebo_null` (they read the Study 1 `Protocol` object and `bootstrap_pair` raises on undefined
  resamples, so Study 4 needs a thin wrapper).
- `aatc.evaluation.metrics.paired_estimands` and `path_metrics`; `aatc.study2.forecast_evaluation.holm`
  and `dm_test`.
- Launcher pattern `scripts/run_study2.ps1` and `aatc.study2.runner` (memory classes, `BLOCKED.json`,
  signatures, host checks). The Study 2 runner hard-codes its steps; Study 4 needs its own runner.
- **Not reusable as is:** `aatc.study2.seal` (`freeze_proof`, `primary_proof`, `unseal` are hard-coded
  to Study 2 paths, configuration and EWJ/EWU/EWC); a sealed universe needs a Study 4 seal module.
- `environments/study2-forecaster` (isolated CUDA 12.4) only if O10 chooses the GPU.

New (not written in stage 1): `aatc/study4/{features,ledger,bundles,blocks,linear,networks,controller,
portfolios,metrics,inference,runner,config}.py`, optionally `seal.py`; `configs/study4.yaml`;
`scripts/run_study4.ps1`. Frozen `src/` modules are not edited (D-083).

## 3. Runtime feasibility (analytic scenarios; nothing measured for Study 4)

**Executable units** (one unit = one fit; counted from PROTOCOL sections 6, 7, 11, 12):

| stage | network fits | linear fits | units |
|---|---|---|---|
| search | 540 (3 models x 60 configurations x 3 seeds) | 44 (OLS 4 + IPCA 40) | 584 |
| walk-forward | 1,110 (37 refits x 3 models x 10 seeds) | 74 (37 x OLS, IPCA) | 1,184 |
| macro ablation | 1,110 | 74 | 1,184 |
| all-data linear sensitivity | 0 | 74 | 74 |
| controls | 90 (C1 5 x 3 seeds x MLP, CAE; C2 20 x MLP, CAE, controller) | 50 (25 datasets x OLS, IPCA) | 140 |
| verification repeats | 9 | 6 | 15 |
| timing units (later approved stage) | 3 | 2 | 5 |
| **total** | **2,862** | **324** | **3,186** |

The ablation is counted without deduplication. Hard-stop-4 release reruns are conditional and not
counted (up to 37 refits x the tripping model's units).

**Inputs recorded.** Search training rows `n_0 = 22,316`, validation rows `n_v = 8,820`, training
months `m_0 = 516`, validation months 180. Refit `Y = 1990 + k`: `n_k = 22,316 + 588 k`, `m_k = 516 +
12 k` (`k = 0..36`; expanding and exponential windows; rolling is smaller). All-data linear: `n =
31,136 + 588 k`, `m = 696 + 12 k`. Controls (balanced synthetic): 25,284 training rows, 516 months.
Parameters (computed): MLP 2,625 (60-32-16-8-1), CAE 2,664 (60-32-16-8-3 + 7x3), controller 2,497;
macro-free MLP 897, CAE 936, controller 769.

**Per-model batch units and formulas.**
- MLP (row batches of `B`): `t = E [ (6 P n + 2 P n_v) / g + (ceil(n/B) + 1) c_step ]`.
- CAE (month batches of `B_m`): `t = E [ (6 P n + 2 P n_v) / g + (ceil(m/B_m) + 1) c_step ]`.
- Controller (full batch, month path): `t = E_c (m + 180/3) c_row`.
- IPCA (per fit, `I` ALS iterations, upper bound `L = 61`, `K = 5` except the search grid and the
  ablation `L = 7`): `t = I [ m (2 (LK)^2 + 4 N L K) + (LK)^3 / 3 ] / g_lin`.
- OLS: `t = (2 n p^2 + p^3) / g_lin`, `p = 61` (7 in the ablation).
- Scenario C replaces the MLP/CAE formula by the anchor bound `t = E (n + n_v/3) x 0.14 ms`.
- Wall = serial x ratio x RAM factor; timing units are serial (wall = serial).

| scenario | assumptions (all unmeasured for Study 4) |
|---|---|
| A optimistic | `g` 4 GFLOP/s, `c_step` 1 ms, `E` 40, `B` 4096 rows, `B_m` 128 months; controller 0.14 ms per month-epoch, `E_c` 100; IPCA `I` 100 at 4 GFLOP/s; ratio 0.407 |
| B central | `g` 1 GFLOP/s, `c_step` 3 ms, `E` 80, `B` 4096, `B_m` 128; controller 0.49 ms (0.14 x sqrt(49/4)), `E_c` 250; IPCA `I` 500 at 1 GFLOP/s; ratio 0.407 |
| C pessimistic | anchor bound, `E` 200 (maximum); controller 1.715 ms (0.14 x 49/4), `E_c` 500 (maximum); IPCA at the 5,000-iteration cap, 0.5 GFLOP/s; ratio 0.551, RAM x1.43 |

**Revised estimate (hours, serial / wall):**

| stage | A | B | C |
|---|---|---|---|
| search | 0.84 / 0.34 | 7.08 / 2.88 | 99.13 / 78.10 |
| walk-forward | 2.43 / 0.99 | 20.71 / 8.43 | 295.55 / 232.87 |
| macro ablation | 1.62 / 0.66 | 13.66 / 5.56 | 276.78 / 218.08 |
| all-data linear | 0.06 / 0.02 | 1.20 / 0.49 | 24.02 / 18.93 |
| controls (balanced layout, incl. linear) | 0.16 / 0.07 | 1.60 / 0.65 | 27.58 / 21.73 |
| verification repeats | 0.02 / 0.01 | 0.22 / 0.09 | 3.45 / 2.72 |
| timing units (serial) | 0.01 / 0.01 | 0.10 / 0.10 | 1.64 / 1.64 |
| **total** | **5.13 / 2.10** | **44.57 / 18.20** | **728.15 / 574.08** |

Per-fit in B: MLP 33.5 s, CAE 33.7 s, controller 70.6 s, IPCA (`L = 61`, `K = 5`) 68.2 s, OLS 0.17 s
at the search size. **Correction of the draft:** its printed formulas give scenario B walk-forward
19.746 h and serial 41.302 h (the draft printed 19.8 h and 41.2 h; Codex's 19.7/41.3 confirmed). The
revised B total is higher (44.57 h serial) because it adds linear fits, the all-data sensitivity, the
balanced control layout, verification repeats and timing units, and uses month batches for the CAE.

**Reproduction** (stage-1 arithmetic; prints the table above):

```python
import math

N, n0, nv, m0, mv, R = 49, 22316, 8820, 516, 180, 37
nk = [n0 + 588 * k for k in range(R)]
mk = [m0 + 12 * k for k in range(R)]
nc, mc = 516 * 49, 516  # balanced synthetic controls
P, Pf = (2625, 2664), (897, 936)  # (MLP, CAE) central, macro / macro-free


def run(E, g, cs, B, Bm, cr, Ec, I, gl, ratio, ram, anchor=False):
    def net(Pm, n, m, rows):  # rows=True: MLP batches rows; False: CAE batches months
        if anchor:
            return E * (n + nv / 3) * 0.14e-3
        steps = math.ceil(n / B) if rows else math.ceil(m / Bm)
        return E * ((6 * Pm * n + 2 * Pm * nv) / g + (steps + 1) * cs)

    ctrl = lambda m: Ec * (m + mv / 3) * cr
    ipca = lambda m, L, K: I * (m * (2 * (L * K) ** 2 + 4 * N * L * K) + (L * K) ** 3 / 3) / gl
    ols = lambda n, p=61: (2 * n * p * p + p**3) / gl
    trio = lambda p, n, m: net(p[0], n, m, True) + net(p[1], n, m, False) + ctrl(m)
    lin = lambda n, m: ols(n) + ipca(m, 61, 5)
    s = {
        "search": 180 * trio(P, n0, m0)
        + 4 * ols(n0)
        + 4 * sum(ipca(m0, L, K) for L in (7, 61) for K in range(1, 6)),
        "walkforward": sum(10 * trio(P, n, m) + lin(n, m) for n, m in zip(nk, mk)),
        "ablation": sum(10 * trio(Pf, n, m) + ols(n, 7) + ipca(m, 7, 5) for n, m in zip(nk, mk)),
        "all-data linear": sum(lin(n0 + nv + 588 * k, 696 + 12 * k) for k in range(R)),
        "controls": 15 * (net(P[0], nc, mc, True) + net(P[1], nc, mc, False))
        + 20 * trio(P, nc, mc)
        + 25 * lin(nc, mc),
        "repeats": 2 * (trio(P, nk[0], mk[0]) + lin(nk[0], mk[0]))
        + trio(P, nk[-1], mk[-1])
        + lin(nk[-1], mk[-1]),
        "timing (serial)": trio(P, nk[-1], mk[-1]) + lin(nk[-1], mk[-1]),
    }
    for k, v in s.items():
        w = 1 if k.startswith("timing") else ratio * ram
        print(f"{k:16s} serial {v / 3600:7.2f} h  wall {v * w / 3600:7.2f} h")
    print("total serial %.2f h" % (sum(s.values()) / 3600))


run(40, 4e9, 1e-3, 4096, 128, 0.14e-3, 100, 100, 4e9, 0.407, 1.0)  # A
run(80, 1e9, 3e-3, 4096, 128, 0.49e-3, 250, 500, 1e9, 0.407, 1.0)  # B
run(200, None, None, None, None, 1.715e-3, 500, 5000, 0.5e9, 0.551, 1.43, True)  # C
```

**Omitted costs (unmeasured, not in the totals):** feature building and writing 37 bundles; managed-
portfolio precomputation; prediction passes; process start-up and imports per unit; checkpoint,
manifest and hash I/O; evaluation (bootstrap 5,000 x 434 per contrast x 3 block lengths; placebo
1,000 books per model and rule; DM); the conditional hard-stop-4 release reruns; the slow test suite
(P1 full list, P5).

**Worker rule (AGENTS.md, D-035):** workers `= max(1, min(11, floor((M_avail - 1 GiB) / (1.25 x
m_est))))`, `M_avail` = available physical RAM at pool start, `m_est` = estimated peak resident memory
per worker of the unit's memory class (unmeasured for Study 4; measured in the timing stage), one torch
thread per worker; actual workers and budgets recorded in manifests. Data are small (largest training
matrix 43,484 x 61 float64, about 21 MB); process overhead dominates and is unmeasured. The wall ratios
0.407 (A1a) and 0.551 (K) and the RAM factor 1.43 are Study 1-2 anchors, not Study 4 measurements.

**GPU anchor.** The Study 2 LSTM record (`docs/study2/evidence/forecaster-calibration.json`: 28.031 s
for 20 epochs, 77.42 MB peak VRAM) reproduces, but it says nothing about Study 4 peak memory; a GPU path
(O10) would need its own measurement and a float32 determinism test.

**8-hour flag and sessions.** A session is one human-launched run of at most 8 h wall (each session
stays below the hard-stop-6 threshold). Scenario B needs about 4 sessions: (1) search + controls
(3.5 h); (2-3) walk-forward (8.4 h); (4) ablation + all-data linear + repeats (6.1 h); plus 0.1 h of
timing units. Scenario A fits one session (2.1 h). Scenario C (574 h wall, about 72 sessions) is not
feasible without reduction levers and stops for a human decision. Hard stop 6 applies to any
unattended run above 8 hours without a Study 4 multi-session decision (O10; D-040 analogue).

**Timing stage (later, only with explicit approval; no pre-search measurement in stage 1).** After
S4-10 and before S4-12: five serial timing units (MLP, CAE and controller with the central
configuration at the 2026 refit size; OLS and IPCA `L = 61`, `K = 5` expanding). The estimate is then
replaced by measured x counts; if the measured projection exceeds 2x scenario B (36.4 h wall), the run
stops for a human decision `[auto]`.

**Reduction levers (not chosen; O10):** GPU float32 for MLP/CAE in the isolated environment; ablation
with 5 seeds; maximum epochs 100; IPCA iteration cap lower than 5,000. None changes the design if
decided before the freeze.

## 4. Launcher and execution

The Study 2 pattern: `scripts/run_study4.ps1 -Step <timing|search|controls|walkforward|ablation|
linear-sensitivity|evaluate> [-Status] [-Stop] [-HumanLaunch]`; a Python supervisor owns the process
tree. One unit = (model, configuration or frozen configuration, seed, refit year, input set or
dataset); each writes outputs and a hash record atomically (temporary file, then rename); resume runs
only missing units and refuses a changed unit list (signature) or another host. Fit units receive only
their bundle path (PROTOCOL section 6). Workers by the rule of section 3; worker-count independence is
a planned check (P7(b)), not yet tested for Study 4. Manifests: git SHA, dirty flag, protocol hash, data
and bundle hashes, package versions, seeds, worker count, memory budgets, device, dtype, wall time.
`status` never starts a process. **Only the human launches real runs**; the agent prepares launchers and
stops.

## 5. Timeline sketch

S4-01 human review (blocking). S4-02..S4-10 implementation and tests: about 3-5 working sessions.
S4-11 timing (if approved): under one hour in A/B. S4-12 search and S4-13 controls: one launched
session in scenario B. S4-14 freeze. S4-15: three launched sessions in scenario B. S4-16 evaluation:
one session. No date commitment is made in stage 1.

## 6. Risks for the plan

- Runtime uncertainty spans two orders of magnitude (A to C); only the measured timing units decide.
- IPCA with `L = 61`, `K = 5` may converge slowly (5,000-iteration cap per fit, flagged); its cost
  grows with `(LK)^2` per month.
- The controller over 49 industries is new (A1a had 3 sleeves); its cost per month-epoch is unmeasured.
- Hard stop 4 (O8) may stop the study after the walk-forward on a genuine momentum effect.
- A selected CAE configuration without a hidden layer cannot pass C1 (stop).
- The macro workbook may be re-issued by Goyal; the snapshot hash pins this vintage.

## 7. Review status

Revision 1 answers the Codex read-only review of commit `011c3c9` (FAIL: 3 critical, 7 major, 1 minor;
recorded verbatim with the lead). This is the single permitted revision round; any remaining finding
goes to the human with the open questions of PROTOCOL section 15.
