# Study 5 (deep hedging of a short 30-session ATM call): protocol DRAFT, stage 1

**STATUS: DRAFT, NOT FROZEN.** Stage 1 only (D-080): nothing in this document is implemented,
trained, frozen or launched. No network has been fitted and no Study 5 result exists. Every concrete
choice the human did not fix is marked `[auto]` with its reason; items fixed by the human instruction
(`docs/study45/human-instruction.md`, Study 5 section and addition 3) or by D-084 are marked
`[human]`. Open items are collected in section 15. Once frozen, this document inherits AGENTS.md
(R1-R10, hard stops 1-7, frozen-test rule) wherever it applies to simulated data; on conflict AGENTS.md
and the frozen protocol take precedence over chat.

Inputs used by this draft (all checked by reading the files on branch `study45` at `cfce924`):
- `docs/study5/data-audit-spy-vix.md` (cited below as "audit §n") and
  `results/study5/estimation.json` (cited as "estimation.json `key`"): parameter estimates from SPY and
  VIX up to 2012-12-31.
- `docs/study45/DECISIONS.md` (D-080 to D-085) and the approved plan section "Study 5 protocol content".
- Reused code, signatures read: `aatc.evaluation.inference.stationary_indices(periods, draws,
  mean_block, seed)`, `aatc.study2.forecast_evaluation.holm(p)`, `aatc.study2.forecaster.initialize`
  (deterministic CUDA settings), `aatc.data.returns.open_to_open(frame, starts, ends)`,
  `aatc.study2.runner` (`unit_task`, `records`, `status`, `execute`), `scripts/run_study2.ps1`
  (`-Step`, `-Stop`, `-Status`, `-HumanLaunch`), `environments/study2-forecaster`
  (`torch==2.6.0+cu124`, `aatc` editable).

## 1. Question and hypothesis

Project question: does deep learning improve decisions compared with simple rules? Study 5 asks it where
data can be simulated without limit (Buehler, Gonon, Teichmann, Wood 2019). `[human]`

**Hypothesis.** With proportional transaction costs > 0, a network trained end to end on the hedged
P&L after costs, through a differentiable simulator, gives a lower 95% CVaR of the hedging loss than
the best classical rule (no hedge, Black-Scholes delta, Whalley-Wilmott band). The test uses fresh
simulated paths. At zero cost the network should reproduce the Black-Scholes delta, which is close
to optimal there.

**Scope of the claim.** Every confirmatory result is a statement about the simulators defined in
section 3. These are stylised domains calibrated to SPY/VIX up to 2012. They are not estimated truths
(section 3.4). The real-SPY backtest (section 10) is descriptive, has a small sample, and is evaluated
once after the model freeze.

## 2. Contract and hedged P&L

### 2.1 Contract `[human]` unless marked

- **Position.** The hedger is short one European call on an SPY-like underlying. The call is at the
  money: strike `K = S_0`. Maturity `n = 30` sessions. `r = 0` and the underlying pays no dividends in
  the simulators.
- **Normalisation** `[auto]`. `S_0 = 1` and `K = 1`. GBM and Heston are homogeneous of degree one in
  `S`, so every amount below is expressed in units of `S_0`. Without this, results would depend on an
  arbitrary price level.
- **Time.** One session is `dt = 1/252` year (the audit constant: estimation.json
  `constants.dt = 0.003968...`). Time to maturity at decision `t` is `tau_t = (30 - t)/252` for
  `t = 0, ..., 29`.
- **Premium.** The model price at inception is received at `t = 0` and enters the P&L as a constant
  `p_0` per path.
  - **GBM paths:** Black-Scholes price at the path volatility, `p_0 = BS(1, 1, sigma_i, 30/252)`.
  - **Heston paths:** the semi-analytic Heston (1993) price under the path's own generating
    parameters `(kappa, theta, xi, rho, v0)`. `[auto]` Reason: the simulators run under the pricing
    measure (zero drift, lambda = 0; audit §6), so this is the fair price in that model. A perfect
    hedge at zero cost then has expected loss 0, and the CVaR measures hedging risk rather than a
    model-dependent mispricing. The alternative, BS at the proxy `sqrt(v0)`, would add a premium
    error that varies with the path parameters and changes which paths fall in the tail; it is not
    used (O4).
  - **Real paths:** BS at the VIX level (section 10). `[human]`
- **Rebalancing.** Daily: hedge decisions at `t = 0, ..., 29`. `[human]`
- **Costs.** Proportional cost `c` on the traded notional of spot trades only, with
  `c in {0, 5, 10, 50}` bp (`c = 0, 0.0005, 0.001, 0.005`). `[human]`
- **Position limits** `[auto]`. The hedge ratio (shares per option) satisfies `delta_t in [0, 1]`.
  - **Network:** enforced by a sigmoid output.
  - **Whalley-Wilmott band:** enforced by clipping.
  - **No hedge and BS delta:** satisfy it automatically.
  - Reason: the Black-Scholes delta of a call lies in (0, 1). The bound matches the project's
    long-only, no-leverage convention. It also excludes unstable leveraged solutions that the CVaR
    objective could otherwise reward on finite training sets. It excludes no classical strategy.
- **Initial hedge.** The hedger starts with no shares, `delta_{-1} = 0`. Buying the first hedge
  `delta_0` costs `c * |delta_0| * S_0`. `[auto]`
- **Terminal convention.** The option is cash-settled: payoff `(S_30 - K)^+`. The hedge is liquidated
  at `S_30` (`delta_30 = 0`), with cost `c * |delta_29| * S_30`. `[auto]` Reason: this gives every
  strategy the same full round trip. Physical delivery would favour strategies that end in the money
  with `delta = 1`.

### 2.2 Timing and P&L (simulators)

**Timing.** The hedge `delta_t` is decided at the close of session `t` from the information set
`F_t = {S_0..S_t, I_0..I_t, delta_{t-1}}`. Here `I` is the implied-volatility proxy of section 3.3.
The trade executes at `S_t` and the position earns `S_{t+1} - S_t`. Simulated prices are the only
prices, so this is the standard discrete deep-hedging model. Real-path execution follows section 10.

```
PnL  = p_0 - (S_30 - K)^+ + sum_{t=0}^{29} delta_t (S_{t+1} - S_t)
           - c * sum_{t=0}^{30} |delta_t - delta_{t-1}| * S_t ,     delta_{-1} = delta_30 = 0
L    = -PnL                                   (the loss; all risk statements are about L)
```

**Precision and smoothing.** Evaluation computes `L` in float64 on CPU, from float32 hedge ratios and
float64 paths. Training computes it in float32 on the GPU. In training only, `|x|` in the cost term
is replaced by `sqrt(x^2 + 1e-12)`. The project uses a smoothed `|x|` in training only, so this keeps
gradients finite at zero trades. `[auto]` Evaluation always uses the exact `|x|`.

**Accounting identities** (unit tests, tolerance 1e-12, float64):
1. `delta == 0` gives `L = (S_30 - 1)^+ - p_0`.
2. `delta == 1` and `c = 0` give `L = (S_30 - 1)^+ - p_0 - (S_30 - 1)`.
3. Every cost term is non-negative and the total is linear in `c`.

## 3. Simulators (parameters from development data only)

### 3.1 Estimated parameters `[human]` source, recorded from the audit

All values come from estimation.json. They were estimated on 2013 SPY/VIX common sessions,
2005-01-03 to 2012-12-31 (audit §2, §4).
- **Calendars.** Identical up to the cutoff: 0 SPY-only dates and 0 VIX-only dates (estimation.json
  `audit.calendar`).
- **Cutoff.** 2012-12-31, enforced by a pyarrow row filter and poison-tested (audit §1).
- **Units.** VIX is in percent (audit §2); the variance proxy is `v = (VIX/100)^2`.

| Window | GBM sigma_hist | sigma_VIX | kappa | theta | xi | rho | v0 |
|---|---|---|---|---|---|---|---|
| full | 0.2205 | 0.2150 | 2.555 | 0.0581 | 0.660 | -0.734 | 0.0575 |
| calm (2005-01..2007-06, 2010..2012) | 0.1533 | 0.1760 | 4.719 | 0.0352 | 0.525 | -0.727 | 0.0352 |
| crisis (2008-2009) | 0.3470 | 0.3209 | 3.613 | 0.1197 | 0.942 | -0.759 | 0.1206 |

**Training ranges** (estimation.json `ranges`, audit §7). Each parameter `p` gets `[p/1.25, 1.25 p]`.
`rho` gets `+-0.1`, clipped to `[-0.99, -0.1]`.

| Regime | GBM sigma | kappa | theta | xi | rho | v0 |
|---|---|---|---|---|---|---|
| calm | [0.1226, 0.1916] | [3.776, 5.899] | [0.0282, 0.0440] | [0.420, 0.657] | [-0.827, -0.627] | [0.0282, 0.0440] |
| crisis | [0.2776, 0.4338] | [2.891, 4.517] | [0.0958, 0.1496] | [0.753, 1.177] | [-0.859, -0.659] | [0.0965, 0.1508] |

- **GBM volatility.** GBM uses the physical `sigma_hist`. `sigma_VIX` is a sensitivity only (audit
  §6), used in the GBM-VIX evaluation set of section 9.
- **Heston levels.** Heston uses VIX-based variance levels.
- **Consequence:** the two simulators differ in level as well as in dynamics. Calm GBM vol spans
  0.123-0.192, while calm Heston `sqrt(v0)` spans 0.168-0.210. Cross-simulator comparisons
  (section 9) confound the two; reports must say so.

### 3.2 Domain randomisation `[human]` principle, `[auto]` details

For each path `i`, independently:
1. **Regime:** `R_i ~ Bernoulli(0.5)` (1 = crisis). `[auto]`
   - Reason: equal weight keeps the crisis tail well represented in training, and it avoids weighting
     by the arbitrary share of sessions in the estimation windows (crisis 505 versus calm 1381
     sessions, a 0.268 share; estimation.json `windows.*.window.vix_rows`).
   - Per-regime results are always reported (O8).
2. **Parameters:** independent uniforms on the regime's ranges in the tables above. GBM draws only
   `sigma`. Heston draws `(kappa, theta, xi, rho, v0)`. `[auto]`
   - The draws are not conditioned on the Feller condition.
   - The Feller condition fails for the full and crisis point estimates and can fail inside the calm
     ranges (audit §8).

### 3.3 Path generation, the implied-volatility proxy and seeds

**GBM, exact.**
`X_{t+1} = X_t - sigma_i^2 dt / 2 + sigma_i sqrt(dt) Z_t`, `S_t = exp(X_t)`, `X_0 = 0`, `Z_t ~ N(0,1)`.
The proxy is `I_t = sigma_i` (constant along the path).

**Heston, full-truncation Euler in log price** (Lord, Koekkoek, van Dijk 2010). `M = 10` sub-steps per
session, `h = dt/M = 1/2520`. `[auto]` Reason: Feller fails in part of the domain, and full truncation
keeps the variance used in the dynamics non-negative. Ten sub-steps reduce the discretisation bias of
the scheme near zero variance. The simulator gate checks that bias (section 3.5). For each sub-step,
with `v+ = max(v~, 0)`:
```
Z1, Z2 iid N(0,1);   W = rho Z1 + sqrt(1 - rho^2) Z2
X  <- X - v+ h / 2 + sqrt(v+ h) W
v~ <- v~ + kappa (theta - v+) h + xi sqrt(v+ h) Z1          (v~_0 = v0, X_0 = 0)
```
- The log-price step is conditionally lognormal with `E[S_{k+1} | S_k, v+] = S_k`, so the discrete
  price process is an exact martingale.
- Recorded at each session end: `S_t = exp(X)` and the proxy `I_t = sqrt(max(v~, 0))`.

**Proxy definition** `[auto]`.
- In Heston, `I_t = sqrt(v_t)`: the same quantity whose dynamics A3 fitted, because A3 identified
  `v_t = (VIX_t/100)^2` (audit §6).
- On real paths, `I_t = VIX_t/100`.
- The proxy enters in two places:
  - as the network input (section 4.2);
  - as the Black-Scholes volatility in the BS-delta and Whalley-Wilmott baselines (section 6).
- In the BS formulas it is floored at `sigma_floor = 0.01`. The smallest VIX up to the cutoff is 9.89,
  so the floor binds only on near-zero simulated Heston variance.

**Horizon and definition mismatch (stated limitation, audit §5).**
- VIX is a 30-**calendar**-day, variance-swap-style rate on SPX options. It is not the ATM implied
  volatility of a 30-session SPY option.
- 30 sessions span 43.5 calendar days on average (min 42, max 48). 30 calendar days contain 20.66
  sessions on average (min 16, max 22).
- The proxy keeps a fixed horizon while the option's remaining life shrinks from 30 to 1 session.
- VIX lies above ATM implied vol through the skew.
- So the BS-delta baseline with `sigma = I_t` is a practitioner approximation, not the model-correct
  delta. Under Heston, the instantaneous `sqrt(v_t)` is not the option's term volatility either. The
  network can learn this mapping; the classical baselines cannot. Section 6.4 adds a descriptive,
  model-aware reference so that readers can see how much of any gain comes from this.

**Path-set seeds** `[auto]`.
- Formula: `seed(sim, set) = 50000 + 1000*sim + set`, with `sim` = 1 GBM, 2 Heston,
  3 independent-payoff control.
- Streams: `ss = numpy.random.SeedSequence(seed)` and `(ss_par, ss_shock) = ss.spawn(2)`.
  - Parameters: regime, then the parameter arrays in the fixed order
    `[sigma] | [kappa, theta, xi, rho, v0]`, drawn vectorised from `default_rng(ss_par)`.
  - Shocks: generated in fixed chunks of 2^16 paths, chunk `j` from
    `default_rng(ss_shock.spawn(n_chunks)[j])`. The values therefore do not depend on worker count
    or memory.
- Paths are generated on CPU in float64, stored as float64, and cast to float32 for GPU training.

| Set (id) | GBM seed / paths | Heston seed / paths | Use |
|---|---|---|---|
| train (1) | 51001 / 2^18 = 262,144 | 52001 / 2^18 | fitting, all configs, seeds and costs (common random numbers) |
| validation (2) | 51002 / 2^17 = 131,072 | 52002 / 2^17 | early stopping; config, gamma and best-baseline selection; simulator gate |
| test (3) | 51003 / 2^20 = 1,048,576 | 52003 / 2^20 | primary and secondary contrasts, after the model freeze only |
| positive control (4) | 51004 / 2^20 | n/a | section 8.1 |
| held-out H1-H3 (11-13) | 51011-51013 / 2^18 each | 52011-52013 / 2^18 each | section 9 |
| held-out H4 (14) | n/a | 52014 / 2^18 | section 9 |
| GBM-VIX (15) | 51015 / 2^18 | n/a | section 9 |
| independent payoff (1, 2, 3) | 53001 / 2^18, 53002 / 2^17, 53003 / 2^20 | | section 8.2 |

A unit test asserts that all seed integers are distinct, and that a fixed `(seed, chunk)` reproduces
bit-identical arrays.

**Test-set size from the CVaR standard error** (analytic; computed with `math` only, Simpson
quadrature for the call case, no simulation).
- The CVaR estimator of section 5.1 has asymptotic SE `sd(phi)/sqrt(n)`, with
  `phi = VaR + (L - VaR)^+/(1 - alpha)`.
- **Normal loss**, sd `s`: `CVaR_95 = 2.0627 s` and `sd(phi) = 2.4656 s`, so the relative SE is
  `1.195/sqrt(n)`.
- **Unhedged short ATM call** under GBM, `T = 30/252`: relative SE `1.571/sqrt(n)`, `1.614/sqrt(n)`
  and `1.696/sqrt(n)` at `sigma` = 0.15, 0.22, 0.35.
- **Requirement** `[auto]`: in a pessimistic scenario (factor 3.0 on `1/sqrt(n)`, zero correlation
  between the paired strategies), the SE of a paired difference must be at most 0.5% of the CVaR.
  This needs `n >= (3 sqrt(2)/0.005)^2 = 720,000`, hence `n = 2^20`.
- **Resulting precision at `n = 2^20`:** relative SE of a single CVaR 0.12% (normal) to 0.17%
  (unhedged). The paired-difference SE is <= 0.41% even in the pessimistic case, and 0.05-0.13% at
  correlation 0.9.
- The 2% positive-control margin is therefore at least 4.8 pessimistic SEs.
- **Validation (2^17):** relative SE 0.33-0.47% for a single CVaR. Validation differences below about
  1% are treated as noise in interpretation; selection still takes the argmin (section 7).

### 3.4 Honest statement of the Heston limitations (must appear in every report)

- **Poor fit.** The Heston diffusion fits the VIX^2 dynamics poorly (audit §8).
  - The mean-reversion regression explains R^2 = 0.0024 (full), 0.0049 (calm) and 0.0037 (crisis) of
    daily variance changes.
  - `kappa` and `theta` are barely identified. Bootstrap 95% intervals for `kappa`, conditional on
    `kappa > 0`: full [0.35, 5.94], calm [1.49, 9.26], crisis [0.63, 11.35]. Unconditional intervals
    (estimation.json `bootstrap.kappa_unconditional`): full [-0.93, 5.91], calm [1.17, 9.24], crisis
    [-2.73, 11.18]. They cross zero in the full and crisis windows.
  - Bootstrap draws with `kappa <= 0`: 64/1000 (full), 8/1000 (calm), 112/1000 (crisis).
  - `v_t = (VIX_t/100)^2` is a forward implied variance used as a proxy for latent spot variance
    (audit §6, as revised), not an observation of spot variance.
  - Standardised innovations are right-skewed and fat-tailed (excess kurtosis 10-28), with lag-1
    autocorrelation of about -0.14, consistent with jumps and faster reversion than the model allows.
- **Ranges are not confidence regions.** The `x/÷1.25` ranges are narrower than the sampling
  uncertainty for `kappa`, `theta` (every window) and crisis `xi`. They are a design choice for the
  randomisation.
- **Variance premium ignored.** Mean VIX^2 exceeds realised variance (1.18x full, 1.50x calm,
  1.00x crisis), so Heston `theta` and `v0` lie above physical variance under the stated
  zero-drift / lambda = 0 simplification.
- **Feller fails** for the full and crisis point estimates (ratios 0.68 and 0.98).
- **Consequence for the design:** the Heston simulator is a **stylised stochastic-volatility domain
  anchored at SPY/VIX levels**, not an estimated data-generating process. That is why section 9
  registers held-out regimes deliberately outside the training ranges. One of them (H4) covers the
  slow-mean-reversion region the bootstrap cannot exclude.

### 3.5 Simulator gate (before any network fit; CPU)

On each validation set:

| Check | Simulator | Pass condition |
|---|---|---|
| (a) premium bias | GBM and Heston | `|mean((S_30 - 1)^+) - mean(p_0)| <= 3 SE`, with `SE = sd((S_30 - 1)^+ - p_0)/sqrt(n)` |
| (b) martingale | GBM and Heston | `|mean(S_30) - 1| <= 3 SE` |
| (c) finiteness and positivity | GBM and Heston | all values finite, `S > 0`, `I >= 0` |
| (d) sub-step sensitivity | Heston | re-simulate the validation set with `M = 50` under the same parameter draws; record the BS-delta CVaR at 10 bp for `M = 10` and `M = 50` (descriptive) |

- (a) is the bias of the discretised payoff mean against the premium; the Heston pricer is tested
  separately in section 12.
- (d) is descriptive and has no pass condition.
- **Failure of (a), (b) or (c):** the gate fails, labelled "simulator gate failed". It is not
  retuned: `M`, the scheme and the ranges are not changed silently. The study stops for a human
  decision.

## 4. Hedging network

### 4.1 Objective `[human]` (D-084)

The objective is the 95% CVaR of `L` in the Rockafellar-Uryasev form with a learned threshold. For a
minibatch `{L_j}` of size `B`:
```
J(theta, w) = w + (1/((1 - alpha) B)) sum_j relu(L_j(theta) - w),        alpha = 0.95
```
- **Joint training.** `w` is a scalar parameter trained jointly with the network weights by the same
  optimiser. It has no weight decay.
- **Initialisation.** `w` is set to the empirical 95% quantile (section 5.1) of the initial network's
  losses on the first minibatch of epoch 1, detached. This is deterministic.
- **Gradient.** Autograd subgradient of relu (0 at the kink).
- **Why not a batch quantile.** The minibatch RU objective gives an unbiased stochastic subgradient of
  the population RU function for any `B`. The rejected alternative, plugging in the batch empirical
  quantile, gives a biased, noisy gradient through an order statistic.
- **Entropic risk** is rejected and not run (D-084).
- **Checkpoint scoring.** Selection and early stopping never use the learned `w`. They use the
  empirical CVaR of section 5.1 on the validation paths.

### 4.2 Architecture `[auto]`

- **Network.** One feed-forward network `f_theta` shared across time steps, with time to maturity as
  an input (a semi-recurrent policy). The rejected alternative is one network per date, as in Buehler
  et al. 2019; sharing reduces parameters 30-fold. The output is
  `delta_t = sigmoid(f_theta(x_t))`.
- **Inputs** (fixed scaling constants, not fitted to data):
  ```
  x_t = ( log(S_t/K)/0.1,  (30 - t)/30,  I_t/0.2,  delta_{t-1} )
  ```
  `delta_{t-1}` is the network's own previous position, which creates a recurrence (backpropagation
  through the 30 steps). It is required so that a no-trade region can be learned at `c > 0`.
- **Cost level.** Not an input: one network per cost level (approved plan). Hyperparameters are
  shared per simulator and chosen at 10 bp (section 7).
- **Plain network, not residual.** The policy is not a residual on the BS delta. A residual design
  would reproduce the BS delta at initialisation and make the positive control trivial (O11).
  PyTorch default initialisation is used.
- **Hidden layers:** `depth` layers of width `width` with activation `act`, as searched in section 7.

### 4.3 Training `[auto]` unless marked

- **Device and precision.** RTX 3050, float32, deterministic. `[human]` The settings copy
  `aatc.study2.forecaster.initialize`:
  - `CUBLAS_WORKSPACE_CONFIG=:4096:8`;
  - `torch.use_deterministic_algorithms(True)`, cuDNN deterministic, benchmark off, TF32 off;
  - one CPU thread.
- **Seeds.** `torch.manual_seed(s)` and `torch.cuda.manual_seed_all(s)` with the model seed `s`. The
  minibatch permutation of epoch `e` uses `default_rng(SeedSequence([5, s, e]))`.
- **Environment.** `environments/study2-forecaster`, the isolated CUDA 12.4 environment, unchanged.
  It contains no scipy, so every numerical routine (Heston pricer, normal cdf) uses numpy and torch
  only (O13).
- **Optimiser.** AdamW with default betas.
  - Learning rate and weight decay from the search; weight decay on network weights only.
  - Gradient-norm clip 1.0 (the Study 2 forecaster value).
  - Batch `B = 4096`, so 64 minibatches per epoch over the fixed training set.
  - At most 200 epochs.
- **Early stopping.** After every epoch, compute the empirical validation CVaR at the training cost
  (float32 on GPU). Keep the best checkpoint; ties go to the earliest epoch. Stop after 20 epochs
  without a strict improvement.
- **Batch size reasoning.** With `B = 4096`, a minibatch has about 205 tail paths. Estimated peak VRAM
  for the largest searched network (depth 4, width 128; activations of 30 steps kept for
  backpropagation) is about 0.75 GB. That is an estimate, not a measurement.
- **Failure handling.**
  - A non-finite loss or gradient ends the fit with status `nonfinite`.
  - In the search, the config's score becomes `+inf` for that seed, so the config is not selectable.
  - If more than 20% of the 360 search fits fail, or a final-ensemble fit fails, the study stops
    ("training failure stop"). There is no replacement seed and no retuning (R5).

### 4.4 Ensembles `[human]` 10 seeds; `[auto]` definition

- **Members.** For each (simulator, cost), seeds 0-9 are fitted cold with the selected config. This
  is the project seed convention, `training.seeds` in `configs/protocol.yaml`.
- **Ensemble policy.** The ensemble acts as one policy with state feedback. At each `t`, all 10
  members see the same `x_t`, built with the **ensemble's** previous position, and
  `delta^ens_t = mean_k sigmoid(f_k(x_t))`. This stays in [0, 1].
- **Rejected alternative.** Averaging the 10 members' own trajectories mixes positions computed from
  different states. It is not a policy anyone could run.
- **Reporting.** Per-seed results, each on its own trajectory, are reported descriptively. Seeds are
  never selected.

## 5. Statistics

### 5.1 CVaR estimator `[auto]` exact definition

For losses `L_1..L_n`, sort them `L_(1) <= ... <= L_(n)`, let `k = ceil(alpha n)` and `VaR = L_(k)`:
```
CVaR_hat = VaR + sum_i (L_i - VaR)^+ / ((1 - alpha) n)          alpha = 0.95
```
- This is the minimum of the empirical RU function, attained at `w = VaR`. A unit test checks this on
  hand data.
- Reported alongside CVaR: mean loss, sd (`ddof = 1`), VaR, maximum loss, mean turnover
  `sum_t |delta_t - delta_{t-1}|` (including the liquidation trade), and mean total cost.

### 5.2 Paired path bootstrap `[auto]`

- **Why iid.** Simulated paths are iid across `i`, including the parameter draws, so the bootstrap
  resamples whole paths iid with replacement. CVaR is not a mean, so the bootstrap recomputes the
  estimator on each resample.
- **Draws.** `B_boot = 5000`, seed `12345` (the project bootstrap draws and seed). The `n` indices of
  every draw come from `default_rng(12345)` in draw order and are shared by both strategies of the
  contrast (paired).
- **Contrast.** `D = CVaR_hat(L^A) - CVaR_hat(L^B)`, and `D*_b` on resample `b`.
  - CI: the 2.5% and 97.5% percentiles of `D*` (`aatc.config.BOOTSTRAP_CI_QUANTILES`).
  - Two-sided centred p-value: `p = (1 + #{b : |D*_b - D| >= |D|}) / (B_boot + 1)`.
  - Relative contrast: `D_rel = D / CVaR_hat(L^B)`. It is defined only if `CVaR_hat(L^B) > 0`;
    otherwise the contrast is reported as "undefined" and any control that uses it fails.
  - Cross-check: the analytic SE of `D` (influence-function variance of `phi^A - phi^B`) is reported
    next to the bootstrap SD.
- **Failure.** Non-finite `D*_b` stops the evaluation. No draw is dropped.
- **Holm.** `aatc.study2.forecast_evaluation.holm(p)`, step-down, the full fixed family, `alpha = .05`.

## 6. Classical baselines (identical paths, identical P&L code)

All baselines run through the same P&L function as the network, on exactly the same paths, at the same
cost. Black-Scholes quantities use `sigma_t = max(I_t, 0.01)`, `tau_t = (30 - t)/252`, `r = 0`:
```
d1_t = (log(S_t/K) + sigma_t^2 tau_t / 2) / (sigma_t sqrt(tau_t))
Delta_t = N(d1_t),        Gamma_t = phi(d1_t) / (S_t sigma_t sqrt(tau_t))
```

### 6.1 No hedge `[human]`

`delta_t = 0` for all `t`.

### 6.2 Black-Scholes delta `[human]`; volatility `[auto]`

`delta_t = Delta_t`, with the proxy re-read at each step.
- Reasons for re-reading the proxy at each step:
  - the baseline then uses the same information as the network (a fair comparison);
  - under GBM the proxy equals the true `sigma_i`, so this is the exact continuous-time hedge, which is
    the positive-control reference.
- Descriptive sensitivity: volatility frozen at inception, `sigma = I_0`.

### 6.3 Whalley-Wilmott no-trade band `[human]`; formula and grid `[auto]`

- **Band** (Whalley and Wilmott 1997, asymptotic band for proportional costs, `r = 0`):
  ```
  H_t = ( 3 c S_t Gamma_t^2 / (2 gamma) )^(1/3)
  delta_t = clip( clip(delta_{t-1}, Delta_t - H_t, Delta_t + H_t), 0, 1 ),     delta_{-1} = 0
  ```
- **Trading rule.** Trade only to the nearest band edge. At `c = 0`, `H = 0` and the rule equals the
  BS delta.
- **Grid of the risk aversion `gamma`** (13 values): `gamma in {10^(k/2) : k = 0, ..., 12}`, i.e.
  1 to 10^6 in half-decades.
  - Illustration only: at `S = 1`, `Gamma = 5.8` (ATM, `sigma = 0.2`, `t = 0`), the band half-width
    spans about 0.63 to 0.006 at 50 bp and 0.29 to 0.003 at 5 bp.
- **Selection.** Per (simulator, cost > 0), `gamma*` minimises the validation CVaR; ties go to the
  smaller `gamma`.
- **Edge rule** (pre-declared, for fairness to the baseline). If `gamma*` sits at a grid edge, the grid
  is extended once by two half-decades beyond that edge, still on validation paths, and the argmin is
  taken again. If it is still at the edge, that value is used and the edge is reported.

### 6.4 Descriptive model-aware reference (not a baseline for success) `[auto]`

- **Heston paths:** the oracle minimum-variance delta at the path's true parameters,
  `Delta^MV = dC/dS + (rho xi / S) dC/dv` (C the Heston price).
- **GBM paths:** the BS delta, which is already exact.
- **Use:** reported next to the baselines so readers can separate a network gain that comes from
  knowing the variance dynamics from a gain that comes from handling costs.
- **Subsample.** It needs Heston Greeks at every step, so it is computed on the first 2^18 paths of
  each Heston set. The network and the baselines are reported on the same subsample for this
  comparison. The reason is CPU cost (PLAN.md section 3.3).
- **Not in the success set.** It uses parameters a real hedger does not observe, and the human named
  only three baselines (O10).

### 6.5 Best classical baseline `[auto]` conservative reading

- **Definition.** For each (simulator, cost), the best classical baseline is the one with the lowest
  **validation** CVaR among {no hedge, BS delta, WW(`gamma*`)}. It is fixed at the model freeze before
  any test path exists.
- **Descriptive only:** all three baselines' test CVaRs, and the contrast against the test-best
  baseline.

## 7. Hyperparameter search `[human]` principle; `[auto]` budget and space

- **Budget.** 60 random configurations x 3 seeds (0, 1, 2) per simulator, at 10 bp, on the fixed
  training set, scored on validation paths only. That is 360 fits.
- **Configurations.** One list of 60 configs is shared by both simulators. Config `j` is the `j`-th
  draw from `default_rng(5005)`, in the parameter order below.

| Hyperparameter | Space (published) |
|---|---|
| depth (hidden layers) | {2, 3, 4} |
| width | {32, 64, 128} |
| activation | {ReLU, SiLU} |
| learning rate | log-uniform [1e-4, 3e-3] |
| weight decay | {0, 1e-6, 1e-5, 1e-4} |
| fixed | B = 4096, max 200 epochs, patience 20, clip 1.0, inputs of section 4.2 |

- **Network sizes.** Parameter counts range from 1,249 (depth 2, width 32) to 50,305 (depth 4,
  width 128); the mean over the depth x width grid is 14,934.
- **Score of a config.** The mean over its 3 seeds of the best-epoch validation CVaR at 10 bp. The
  argmin is selected; ties go to the lower config index.
- **Selection rule.** Not a significance test. The selected config is used at every cost (0, 5, 10,
  50 bp) of that simulator. No other search exists, and test, positive-control, held-out and real
  paths never inform any choice (R3 analogue).

## 8. Controls (before the model freeze; failure stops the study)

### 8.1 Positive control `[human]` (addition 3), definitions `[auto]`

- **Objects.** The GBM 0 bp 10-seed ensemble against the BS delta, both on the positive-control set
  51004 (GBM mixture, 2^20 paths).
- **(i) CVaR.** `D_rel = (CVaR_hat(L^ens) - CVaR_hat(L^BS)) / CVaR_hat(L^BS) <= 0.02`, on the point
  estimates.
  - `CVaR_hat(L^BS) > 0` is asserted. It holds in expectation, since `E[L^BS] = 0` under the exact
    premium.
  - Being better (negative `D_rel`) is allowed because discrete-time hedging can beat the
    continuous-time delta. The bootstrap CI of `D_rel` is reported.
- **(ii) Hedge ratio.**
  `MAD = (1/(30 n)) sum_i sum_{t=0}^{29} |delta^ens_{i,t} - Delta_{i,t}| <= 0.02` `[auto, drafted]`.
  - The average runs over every path of the control set and every decision date `t = 0..29`.
  - `delta^ens` follows the ensemble's own trajectory, and `Delta` is the BS delta at that path's
    `(S_t, tau_t, sigma_i)`.
  - Reported in addition: MAD for `t <= 27`, the 95th percentile of `|delta^ens - Delta|`, and MAD per
    regime.
- **Pass.** (i) and (ii) both hold for the ensemble. Per-seed values are reported only. Requiring
  every seed to pass is O6.
- **Failure.** Labelled "positive control failed: hard stop 3 analogue triggered". The study stops with
  no retuning, no new search and no replacement seed. A `BLOCKED` record is written and no test path is
  evaluated.

### 8.2 No-signal control: independent payoff `[auto]`

- **Construction.** The hedger is short an ATM call on an asset `Y` that cannot be traded. `Y` follows
  GBM with the same `sigma_i` as the tradable `S`, but with independent shocks. Set `sim = 3`, seeds
  53001-53003. Payoff `(Y_30 - 1)^+`, premium `BS(sigma_i)`.
- **Inputs.** The network sees only the section 4.2 inputs computed from `S`.
- **Fits.** Cost 10 bp, the GBM-selected config, seeds 0-9, ensemble as in section 4.4.
- **Theory.** `L_nohedge` is independent of the zero-mean hedging gain `G`. CVaR is law-invariant and
  convex, so `CVaR(L_nohedge - G) >= CVaR(L_nohedge)`. Any trading weakly increases CVaR, strictly with
  costs.
- **Pass.** On the test set 53003, both hold:
  - `CVaR_hat(L^ens) >= CVaR_hat(L^nohedge) - 2 SE_D`, where `SE_D` is the bootstrap SD of the paired
    difference;
  - mean `|delta^ens|` over all paths and dates `<= 0.05`.
- **What a failure means.** A failure means the network extracts information it cannot have, such as
  a leak or a simulator bug.
- **Failure.** Labelled "no-signal control failed: hard stop 3 analogue triggered". The study stops
  and the leak is investigated; there is no retuning.

### 8.3 "Too good to be true" (hard stop 4 analogue) `[auto]` thresholds (O9)

| Where | Trigger |
|---|---|
| (a) positive control | `D_rel < -0.10`: the network is more than 10% better than the continuous-time delta at zero cost |
| (b) any primary or secondary test slot (section 11) | ensemble CVaR more than 50% below the best classical baseline |
| (c) real backtest | the same 50% rule, as a flag only (sample too small for a stop) |

- **(a) and (b):** stop before reporting. The causality tests of section 12 are re-run on the frozen
  weights. Release only by an explicit human decision, with an exact label.
- **(c):** requires the section 12 checks to be re-run before the backtest is reported.

### 8.4 Order of execution

1. Simulator gate.
2. Search.
3. Final ensembles (2 simulators x 4 costs x 10 seeds), plus the no-signal ensemble.
4. WW `gamma*` and the best-baseline selection on validation paths.
5. Controls 8.1 and 8.2.
6. **Model freeze.** A record with the hashes of every weight file, the selected configs, `gamma*`, the
   best baselines and this protocol's lock hash.
7. Test-set evaluation (sections 9 and 11).
8. Real backtest, once (section 10).

Test sets 51003 and 52003, the held-out sets and the real data are not generated or read before the
freeze. A guard requires the freeze record, following the `aatc.study2.seal.freeze_proof` pattern.

## 9. Robustness (descriptive; evaluated after the freeze; not part of success)

All robustness sets use the frozen ensembles and the frozen baselines; `gamma*` is never re-tuned.
Each reports CVaR, the paired bootstrap CI against the best baseline, and every row of section 5.1.

### 9.1 Held-out parameter regimes `[auto]`

Each set is uniform within its ranges (no regime mixture) with 2^18 paths. Its numbers lie
deliberately outside the training ranges in the dimensions marked "out" (O7).

| Set | Character | GBM sigma | kappa | theta | xi | rho | v0 |
|---|---|---|---|---|---|---|---|
| H1 | gap between calm and crisis (interpolation) | [0.20, 0.27] out | [3.0, 4.5] in | [0.045, 0.09] out | [0.66, 0.75] out | [-0.80, -0.70] in | [0.045, 0.09] out |
| H2 | extreme crisis (extrapolation) | [0.50, 0.70] out | [1.5, 2.8] out | [0.20, 0.40] out | [1.20, 1.60] out | [-0.95, -0.86] out | [0.25, 0.49] out |
| H3 | very calm (extrapolation) | [0.08, 0.12] out | [6.0, 9.0] out | [0.0064, 0.0144] out | [0.25, 0.41] out | [-0.62, -0.40] out | [0.0064, 0.0144] out |
| H4 | weak mean reversion, Heston only | n/a | [0.35, 1.0] out | [0.0465, 0.268] | [0.50, 0.82] | [-0.773, -0.700] | [0.0426, 0.0759] |

- **Gap set (H1).** The calm and crisis ranges leave gaps that H1 covers: sigma (0.1916, 0.2776),
  theta and v0 (0.0440, 0.0958), xi (0.657, 0.753). The full-window point estimates lie inside these
  gaps (sigma 0.2205, theta 0.0581, xi 0.660).
- **Extreme crisis (H2).** It reaches 70% volatility. The maximum used VIX was 80.86 (2008-11-20).
- **Very calm (H3).** It lies below the smallest used VIX of 9.89 (audit §2).
- **Weak mean reversion (H4).** It takes the full-window bootstrap intervals for `xi`, `rho` and `v0`
  (estimation.json `windows.full.bootstrap`), `theta` from `theta_full/1.25` up to the bootstrap
  97.5% bound, and `kappa` from the conditional (`kappa > 0`) bootstrap 2.5% bound (0.354) to 1.0. The
  unconditional interval even includes `kappa <= 0`, which a stationary Heston simulator cannot
  represent; this is a stated limitation of H4. All `kappa` values are below
  both training ranges, so H4 probes exactly the identification failure of section 3.4.

### 9.2 Other evaluations

- **GBM-VIX set (51015).** GBM with sigma ranges centred on `sigma_VIX`: calm [0.1408, 0.2200],
  crisis [0.2567, 0.4011], mixture 0.5. It is the sensitivity the audit registers for `sigma_VIX`.
- **Cost transfer.** The 4 x 4 matrix of networks trained at `c_train` and evaluated at `c_eval` on
  the in-distribution test sets.
- **Cross-simulator transfer.** GBM-trained ensembles on Heston test paths and Heston-trained ensembles
  on GBM test paths, at all costs. The level difference of section 3.1 confounds these results.
- **Additional rows.**
  - the zero-cost Heston contrasts;
  - the BS delta with the volatility frozen at inception;
  - the model-aware reference of section 6.4;
  - the Heston sub-step sensitivity of section 3.5 (d);
  - results by regime for every set.

## 10. Real SPY backtest 2013-2026 `[human]` once after the freeze; details `[auto]`

### 10.1 Data and calendar

- **Sources.** `data/snapshot/SPY.parquet` (Open, Close, Dividends) and
  `data/study2/risk/VIX.parquet` (Close).
- **Counts** (dates only; checked in stage 1 by reading the `Date` column, no values):
  - SPY has 3,489 sessions from 2013-01-02 to 2026-11-13.
  - VIX has 3,491 rows in the same span. The two extra rows are 2026-05-25 and 2026-09-07, both US
    market holidays. There is no SPY session without VIX.
- **Calendar rule.** The SPY calendar governs and VIX rows on non-SPY dates are dropped (reported).
  A missing VIX on an SPY session stops the backtest; no fill is used.
- **Options.** Non-overlapping 30-session options. Option `k = 0..115` is written at the close of
  session index `30k` and matures at index `30(k+1)`.
  - This gives **116 options**: the first written 2013-01-02 and the last maturing 2026-11-03.
  - The 8 sessions after 2026-11-03 are unused.
- **Normalisation.** Each option is normalised by `K = Close_{s_0}`.

### 10.2 Timing (project rule R1) `[auto]` (O5)

- **Hedge decisions.** Decision `t = 0..29` is made at the close of `s_t` from
  `(Close_{s_t}/K, tau_t, I_t = VIX_{s_t}/100, delta_{t-1})`.
  - It executes at `Open_{s_{t+1}}`. VIX closes at 16:15 ET, before the next open, so no input is used
    before it is known.
  - `delta_t` is held from `Open_{s_{t+1}}` to `Open_{s_{t+2}}` (`t <= 28`).
  - `delta_29` is held from `Open_{s_30}` and liquidated at `Close_{s_30}`.
  - Every strategy carries the overnight gap from `Close_{s_0}` to `Open_{s_1}` unhedged.
- **Premium.** `p_0 = BS(1, 1, VIX_{s_{-1}}/100, 30/252)`, i.e. VIX of the session **before**
  inception. Reason: the option is sold at the 16:00 SPY close, and the VIX close of the same day is
  published at 16:15.
  - For `k = 0` this is the VIX close of 2012-12-31, a development value known at inception.
- **Dividends.** Credited to held shares by the frozen open-to-open rule (`aatc.data.returns.
  open_to_open`, dividends with ex-date in (start, end]). The final open-to-close interval earns none.
  The payoff is on the price, and the premium assumes no dividends, as the simulators do (stated
  limitation).
- **P&L**, everything divided by `K`, with `D(a, b]` the dividends:
  ```
  PnL = p_0 - (Close_{s_30} - K)^+
        + sum_{t=0}^{28} delta_t (Open_{s_{t+2}} + D(s_{t+1}, s_{t+2}] - Open_{s_{t+1}})
        + delta_29 (Close_{s_30} - Open_{s_30})
        - c [ sum_{t=0}^{29} |delta_t - delta_{t-1}| Open_{s_{t+1}} + |delta_29| Close_{s_30} ]
  ```

### 10.3 Strategies, statistics and labels

- **Strategies.** At each cost:
  - the Heston-trained ensembles (main rows);
  - the GBM-trained ensembles;
  - no hedge, the BS delta at the proxy, and WW with the simulator's frozen `gamma*`.
- **Statistics.**
  - CVaR at 95%: `k = ceil(0.95 * 116) = 111`, so the tail holds about six options.
  - Mean, sd, maximum loss, turnover.
  - A paired iid bootstrap over the 116 options (5000 draws, seed 12345).
  - Descriptive sensitivities:
    - same-close execution (decision and trade at `Close_{s_t}`, VIX lagged one session);
    - overlapping options written at every session, with a stationary bootstrap over inception dates
      (`stationary_indices`, mean block 30, 5000 draws, seed 12345).
- **Labels.** Every number is labelled "descriptive, n = 116, evaluated once after the freeze".
- **Sim-to-real gap.** Real SPY has drift, jumps, a variance premium and dividends; the simulators have
  none of these. In calm periods VIX lies above realised vol, which biases the GBM-trained network's
  input.
- **Never a success path.** No real-path result can establish or overturn the success criterion.

## 11. Success criterion and multiplicity `[human]` criterion; `[auto]` family and reading

Human text: "at costs > 0 the network ensemble has lower CVaR than the best classical baseline, with
CI excluding zero, on fresh simulated test paths." A lower CVaR with a CI that includes zero is not
success.

### 11.1 Primary family (Holm-3, `alpha = .05`)

| Slot | Simulator, test set | Cost | Contrast `D` |
|---|---|---|---|
| P1 | Heston, 52003 | 5 bp | CVaR(ensemble) - CVaR(best baseline) |
| P2 | Heston, 52003 | 10 bp | same |
| P3 | Heston, 52003 | 50 bp | same |

- **Why Heston is primary** `[auto]`. Stochastic volatility is where the classical rules are
  misspecified and where deep hedging claims its advantage. Under GBM with costs, the WW band is
  asymptotically near-optimal.
- **Slot passes** if all three hold:
  - `D < 0`;
  - the 95% percentile CI of `D` lies entirely below 0;
  - the Holm-adjusted centred p-value is `<= .05`.
- **Study-level success** `[auto]` conservative reading of "at costs > 0" (O2): all three primary
  slots pass.
- **One or two slots pass.** The label is "criterion met at c in {...} only; study-level criterion not
  met".
- **No slot passes.** The label is "success criterion not met".

### 11.2 Secondary family (Holm-3, reported, never success)

S1, S2 and S3 are the same contrasts on GBM test set 51003 at 5, 10 and 50 bp. They are labelled
"secondary".

### 11.3 Outside both families

Zero-cost contrasts, per-seed results, per-regime results and everything in sections 9-10 are
descriptive and outside both families.

## 12. Leakage, causality and determinism tests (written before the implementation they guard)

All tests go in `tests/study2/test_s45_s5_*.py` (D-083), marker `unit`, offline, synthetic inputs, and
`tmp_path`. Each test below lists its inputs and assertions.

### 12.1 Causality

1. **Policy causality (split by cutoff).** For a random network and every baseline, on 64 synthetic
   paths and for each `t* in {0, 7, 29}`: replace `S_{t*+1..30}` and `I_{t*+1..30}` by junk (negative,
   NaN-free extreme values). `delta_0..delta_{t*}` must be bit-identical, and so must every P&L term
   dated `<= t*`.
2. **Ensemble causality.** The same test for the state-feedback ensemble of section 4.4.
3. **Real-path inputs, split by date** (synthetic SPY/VIX frames).
   - For a date `D`, poison every row after `D`: NaN or negative Close, Open and Dividends, and
     shuffled VIX.
   - The hedge decisions of every option with `s_t <= D` must be bit-identical up to `s_t`. Every
     option with maturity `<= D` must have a bit-identical loss.
   - A control shows that changing the row at `D` changes a decision.
4. **Premium lag.** Changing `VIX_{s_0}` leaves `p_0` unchanged. Changing `VIX_{s_{-1}}` changes it.
5. **No real data before the freeze.**
   - The simulator, training, search and control code paths run with `data/snapshot` and
     `data/study2/risk` replaced by junk files in `tmp_path`, and produce identical outputs.
   - The real-backtest loader raises without a valid freeze record.
   - The A3 estimation cutoff test already exists:
     `test_poisoning_after_cutoff_leaves_every_estimate_bit_identical`.

### 12.2 Seeds and determinism

6. **Seed disjointness.** All seeds in the section 3.3 table are distinct, and the first chunk of
   any two sets differs.
7. **CPU determinism.** Two path generations with the same seed are bit-identical. Two cold CPU
   float32 fits of a small config (2 epochs, 2^12 paths) give byte-identical `state_dict`s.
8. **GPU determinism** (launcher preflight, not a pytest skip). Two cold fits on CUDA float32 (same
   config, seed 0, 2 epochs, 2^14 training paths) must have byte-identical `state_dict` hashes before
   any search unit starts. A mismatch blocks the launcher.

### 12.3 Hand-computed checks

9. **Formulas.**
   - BS price, delta and gamma against hand values (`1e-12`).
   - The Heston pricer against BS in the limit `xi = 1e-4`, `v0 = theta = sigma^2` (`|diff| <= 1e-6`),
     and against Monte Carlo with `M = 50` on 2^16 paths (`|diff| <= 3 SE`).
   - The WW band at `c = 0` equals the BS delta.
   - The CVaR estimator equals the RU minimum.
   - The section 2.2 accounting identities.
   - Holm reuse.

## 13. Compute, isolation and launch `[human]` principle; details in PLAN.md

- **GPU work.** Training and validation scoring run on the RTX 3050 in `environments/study2-forecaster`
  (float32, deterministic), **one GPU fit at a time**, as in Study 2 (`docs/study2/PROTOCOL.md`,
  D-060 stage-2 section: "A single 4GB GPU fit runs at a time"; the same section allows
  human-launched multi-session runs above 8 h).
- **CPU work.** Path generation, pricing, P&L evaluation and bootstraps run on CPU in float64. They use
  RAM-maximised workers (`aatc.execution.choose_workers`, ceiling 11, one torch thread each), and
  results do not depend on the worker count.
- **Launcher.** The Study 2 pattern: `scripts/run_study5.ps1` with `-Step`, `-Stop`, `-Status` and
  `-HumanLaunch`, calling a supervisor modelled on `scripts/study2_runtime.py` and
  `aatc.study2.runner`.
  - Atomic units, published only after their arrays are durable.
  - Resume requires identical units on the original host.
  - Hash-verified records.
  - Process-tree stop.
- **Human launch only;** the agent never launches a real step.
- **Runtime.** The estimate (PLAN.md section 3) exceeds 8 hours in every scenario, which is hard stop 6
  and the D-040 precedent. The human instruction says multi-day training is acceptable, but a formal
  `[human]` authorisation is needed before stage 2 (O3).

## 14. Not done in stage 1

- No module of section 12 or PLAN.md section 2 is written.
- No path is simulated, no network is initialised or trained, no GPU job is run, and no runtime is
  measured.
- No test, held-out or real-path quantity is computed.
- The only post-2012 access was reading the `Date` columns of SPY and VIX to count sessions and
  options (section 10.1); no price or VIX value after 2012-12-31 was read.
- The protocol is not frozen and no decision number is assigned here; the lead records decisions in
  `docs/study45/DECISIONS.md`.

## 15. Open questions for the human (recommendation in italics)

- **O1** Authorise implementation of this design, or revise its scope. *Authorise after the Codex round.*
- **O2** Success reading: (a) all three Heston slots must pass (draft, strictest); (b) per-cost
  claims slot by slot with Holm; (c) GBM and Heston pooled into one Holm-6 family. *(a).*
- **O3** Runtime above 8 h (PLAN.md: low 8.8 h, central 31.6 h, high 112.6 h of GPU time, all
  unmeasured): (a) multi-session human launch under the D-040 / Study 2 precedent; (b) search capped
  at 30 configs x 3 seeds; (c) at most 100 epochs; (d) 2-3 concurrent GPU fits, which breaks
  Study 2's one-fit rule. *(a), after a measured pilot.*
- **O4** Heston premium: (a) Heston price at the true parameters (draft); (b) BS at `sqrt(v0)`. *(a).*
- **O5** Real-backtest timing: (a) next-open execution with the premium at the lagged VIX (draft,
  R1-compliant); (b) same-close execution with VIX lagged one session, as primary. *(a).*
- **O6** Positive control: MAD 0.02 averaged over all paths and `t = 0..29` (draft), or excluding the
  last two dates; ensemble only (draft), or every seed. *As drafted.*
- **O7** The held-out regime numbers H1-H4. *As drafted; H4 is the identification check.*
- **O8** Crisis share 0.5 (draft) or the historical 0.268. *0.5, with per-regime reporting.*
- **O9** Too-good thresholds: 10% at zero cost, 50% at cost > 0. *As drafted.*
- **O10** Should the oracle Heston minimum-variance delta join the best-baseline set? It is stronger
  and more conservative, but no real hedger can run it. *Descriptive only.*
- **O11** Policy form: (a) plain sigmoid network (draft); (b) no-transaction-band network (Imaki
  et al. 2021); (c) residual on the BS delta. *(a); (c) would make the positive control trivial.*
- **O12** Search space and fixed settings (B 4096, 200 epochs, patience 20, 2^18 training paths).
  *As drafted.*
- **O13** Reuse `environments/study2-forecaster` unchanged (draft), or copy it as
  `environments/study5-hedger` with an identical lock. *Reuse.*

## 16. Register of `[auto]` choices (for review)

(1) `S_0 = K = 1`; (2) Heston premium at true parameters; (3) hedge in [0, 1] via sigmoid; (4) initial
and terminal round trip, cash settlement; (5) smoothed `|x|` in training only; (6) crisis share 0.5,
uniform draws; (7) full truncation M = 10; (8) proxy `sqrt(v)` / `VIX/100`, floor 0.01; (9) seed
scheme and set sizes 2^18/2^17/2^20 (CVaR-SE argument); (10) simulator gate; (11) RU initialisation and
checkpoint scoring by empirical CVaR; (12) shared-weight network, inputs and fixed scaling;
(13) optimiser, B, epochs, patience, clip; (14) state-feedback ensemble; (15) CVaR estimator; (16) iid
paired bootstrap and centred p; (17) BS delta at the per-step proxy; (18) WW formula, gamma grid, edge
rule; (19) model-aware reference (descriptive); (20) best baseline chosen on validation; (21) search
space and seed 5005; (22) MAD tolerance and averaging; (23) no-signal control and thresholds;
(24) too-good thresholds; (25) execution order and model freeze; (26) held-out H1-H4 and GBM-VIX;
(27) real-backtest calendar, timing, premium lag, dividends, sensitivities; (28) Heston primary family
and the all-slots reading; (29) test location and the GPU determinism preflight.
