# Study 5 (deep hedging of a short 30-session ATM call): protocol DRAFT, stage 1

**STATUS: DRAFT, NOT FROZEN (revision 1); Codex review round 1: FAIL (3 critical / 8 major / 2 minor); fixes applied, UNREVIEWED**

Stage 1 only (D-080). No Study 5 model or evaluation has run. Choices left to the draft are marked
`[auto]`, including D-084's choice of CVaR. `[human]` denotes choices fixed in the Study 5 section
and addition 3 of `docs/archive/study45/human-instruction.md`. Section 15 lists open items. Once frozen, this
document inherits AGENTS.md
(R1-R10, hard stops 1-7, frozen-test rule) wherever it applies to simulated data; on conflict AGENTS.md
and the frozen protocol take precedence over chat.

Inputs used by this draft (all checked by reading the files on branch `study45` at `cfce924`):
- `docs/study5/data-audit-spy-vix.md` (cited below as "audit §n") and
  `results/study5/estimation.json` (cited as "estimation.json `key`"): parameter estimates from SPY and
  VIX up to 2012-12-31.
- `docs/archive/study45/DECISIONS.md` (D-080 to D-085 and the revision 1 entries) and the approved plan
  section "Study 5 protocol content".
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
the best classical rule (no hedge, Black-Scholes delta, Whalley-Wilmott band). The primary test
requires beating all three rules on fresh Heston paths at every positive cost (§11). At zero cost
the network should reproduce the Black-Scholes delta, which is close to optimal there.

**Scope of the claim.** Every confirmatory result is a statement about the simulators defined in
section 3. These are stylised domains calibrated to SPY/VIX up to 2012. They are not estimated truths
(section 3.4). The real-SPY backtest (section 10) is descriptive, has a small sample, and is evaluated
once after the model freeze.

## 2. Contract and hedged P&L

### 2.1 Contract

- **Position** `[human]`. The hedger is short one 30-session at-the-money call on an SPY-like
  underlying, `K = S_0`.
- **Pricing conventions** `[auto]`. European exercise, `r = 0`, and no simulated dividends isolate
  hedge gains and spot trading costs from funding and dividend assumptions (O14).
- **Normalisation** `[auto]`. `S_0 = 1` and `K = 1`. GBM and Heston are homogeneous of degree one in
  `S`, so every amount below is expressed in units of `S_0`. Without this, results would depend on an
  arbitrary price level.
- **Time** `[auto]`. One session is `dt = 1/252` year (estimation.json `constants.dt`). Time to
  maturity at decision `t` is `tau_t = (30 - t)/252` for `t = 0, ..., 29`.
- **Premium** `[auto]` for simulator pricing. The model price at inception enters P&L as a constant
  `p_0` per path.
  - **GBM paths:** Black-Scholes price at the path volatility, `p_0 = BS(1, 1, sigma_i, 30/252)`.
  - **Heston paths:** the semi-analytic Heston (1993) price under the path's own generating
   parameters `(kappa, theta, xi, rho, v0)` using section 3.6. The simulators run under the pricing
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

**Precision and fees** `[auto]`. The shared P&L kernel takes the cash payoff explicitly. Any scoring
uses exact one-way fees `c * |shares traded| * execution price`, including entry and liquidation.
The training loss uses float32 on GPU and substitutes `sqrt(x^2 + 1e-12)` for `|x|` so gradients
are finite at zero trades. Checkpoint scoring uses exact fees and float32 on GPU. Classical
baseline selection and all post-fit accounting and CVaR use float64 on CPU, using float32 policy
outputs widened to float64 and float64 prices and baseline positions.

**Accounting identities** (unit tests, tolerance 1e-12, float64):
1. `delta == 0` gives `L = (S_30 - 1)^+ - p_0`.
2. `delta == 1` and `c = 0` give `L = (S_30 - 1)^+ - p_0 - (S_30 - 1)`.
3. Every cost term is non-negative and the total is linear in `c` for fixed positions.

## 3. Simulators (parameters from development data only)

### 3.1 Estimated parameters `[human]` source, recorded from the audit

`results/study5/estimation.json` is the sole implementation source for estimated constants. Use
its full-precision `constants`, `windows` and `ranges` values and hash the artifact at freeze.
The tables below are rounded for display. For example, `ranges.calm.kappa[0]` is exactly
`3.775455410674046` in the artifact (O14). Estimates use 2,013 SPY/VIX common sessions,
2005-01-03 to 2012-12-31 (audit §2, §4).
- **Calendars.** Identical up to the cutoff: 0 SPY-only dates and 0 VIX-only dates (estimation.json
  `audit.calendar`).
- **Cutoff.** 2012-12-31, enforced by a pyarrow row filter and poison-tested (audit §1).
  The audit CLI hashes both full parquet files as bytes. The estimation frame contains only rows
  through the cutoff.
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
  network can learn this mapping; the classical baselines cannot. Section 6.4 adds a descriptive
  reference with the generating model's variance dynamics.

**Path-set seeds** `[auto]`.
- Formula: `seed(sim, set) = 50000 + 1000*sim + set`, with `sim` = 1 GBM, 2 Heston,
  3 independent-payoff control.
- Streams: `ss = numpy.random.SeedSequence(seed)` and `(ss_par, ss_shock) = ss.spawn(2)`.
  - Parameters: regime, then the parameter arrays in the fixed order
    `[sigma] | [kappa, theta, xi, rho, v0]`, drawn vectorised from `default_rng(ss_par)`.
  - Shocks: generated in fixed chunks of 2^16 paths, chunk `j` from
    `default_rng(ss_shock.spawn(n_chunks)[j])`. The values therefore do not depend on worker count
    or memory.
  - Independent payoff (`sim = 3`): spawn `(ss_spot, ss_payoff)` from `ss_shock`; each child spawns
    its own chunk streams in ascending order. Use `ss_spot` for tradable `S` and `ss_payoff` for
    payoff asset `Y`, with one normal per path and session from each stream. Share only `sigma_i`.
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
  (unhedged). The paired-difference SE is about 0.41% in the pessimistic case, and 0.05-0.13% at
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
| (d) sub-step sensitivity | Heston | compare the paired `M = 10` and `M = 50` validation paths below; report BS-delta CVaR at 10 bp on both (descriptive) |

- (a) is the bias of the discretised payoff mean against the premium; the Heston pricer is tested
  separately in section 12.
- (d) uses identical parameter draws and coupled shocks `[auto]` (O4). For each chunk, use the
  section 3.3 shock stream to draw `(path, session, 50, 2)` iid normals in that order. The `M = 50`
  path uses them directly. The `M = 10` validation path uses each consecutive group of five summed
  and divided by `sqrt(5)`, component-wise before correlation. The latter path is also the validation
  path for selection. Other Heston sets draw the native 10 steps.
- **Failure of (a), (b) or (c):** the gate fails, labelled "simulator gate failed". It is not
  eligible for release under §8.3. Stop and preserve the evidence with `M`, the scheme and the
  ranges fixed.

### 3.6 Heston price and Greeks `[auto]` (O4)

In float64 (complex128 for the characteristic function), use the stable negative-exponential
Heston characteristic function of the log return under `r = q = 0`, with time `tau > 0` and
variance `v >= 0`. Use the principal complex square root (non-negative real part) and logarithm:

```
b = kappa - rho*xi*i*z
d = sqrt(b*b + xi*xi*(z*z + i*z))
a = -(z*z + i*z)/(b+d)                 # (b-d)/xi^2
g = xi^2*a/(b+d)
E = exp(-d*tau)
H = -expm1(-d*tau)                    # 1-E
B(z) = a*H/(1-g*E)
A(z) = kappa*theta*(a*tau - 2*log1p(g*H/(1-g))/xi^2)
phi(z) = exp(A(z) + B(z)*v)
```

For price and both Greeks use the same 512-node Gauss-Legendre rule on `x in (0, 1)`, with
`u = 10*x/(1-x)` and Jacobian `10/(1-x)^2`. In the integrals below, `z = u - i/2`,
`F = exp(i*u*log(S/K))*phi(z)/(u*u + 1/4)`, and `m = sqrt(S*K)/pi`. Integrate over `u in (0, inf)`
using the stated transform:

```
C       = S - m   * integral Re(F) du
dC/dS   = 1 - m/S * integral Re((1/2 + i*u)*F) du
dC/dv   =   - m   * integral Re(B(z)*F) du
```

Greeks are partial derivatives with `tau`, `K` and the generating parameters held fixed. Use
`v = max(v~, 0)` from the simulator and the right derivative at zero. Use the same formula in
Feller-violating regimes, and stop on a non-finite price or Greek. Section 12 pins independent
non-GBM references and tests the near-GBM limit.

## 4. Hedging network

### 4.1 Objective `[auto]` (D-084)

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
- **Checkpoint scoring.** Use the empirical validation CVaR of section 5.1 with exact fees in
  float32 (section 2.2).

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
- **Early stopping.** After every epoch, score on the fixed validation set at the training cost
  (exact fees, float32 on GPU). Keep the best checkpoint. Ties go to the earliest epoch. Stop after
  20 epochs without a strict improvement.
- **Batch size reasoning.** With `B = 4096`, a minibatch has about 205 tail paths. Estimated peak VRAM
  for the largest searched network (depth 4, width 128; activations of 30 steps kept for
  backpropagation) is about 0.75 GB. That is an estimate, not a measurement.
- **Failure handling.**
  - A non-finite training loss, gradient or validation score ends the fit with status `nonfinite`.
  - A search config is eligible only if all three fits and their mean score are finite. All other
    configs score `+inf`.
  - Stop with "training failure stop" if more than 20% of the 360 search fits fail, either simulator
    has no finite eligible configuration, or any final fit fails. Every final ensemble, including
    the no-signal ensemble, requires all ten seeds (O18). No replacement seed or retuning (R5).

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
    otherwise report the relative contrast as undefined. Section 8 specifies the resulting gate
    decision. The absolute contrast and its inference remain defined for finite losses.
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
- **Selection.** Per (simulator, cost > 0), `gamma*` minimises the float64 validation CVaR with
  exact fees. Ties go to the smaller `gamma`. At zero cost use the BS delta identity.
- **Edge rule** (pre-declared, for fairness to the baseline). If `gamma*` sits at a grid edge, the grid
  is extended once by two half-decades beyond that edge, for at most 15 values in the cell. Use the
  same validation paths and take the argmin again. Report if the final choice is still at an edge.

### 6.4 Descriptive model-aware reference (not a baseline for success) `[auto]`

- **Heston paths:** the oracle minimum-variance delta at the path's true parameters,
  `Delta^MV = dC/dS + (rho xi / S) dC/dv`, with section 3.6 Greeks. Trade to
  `clip(Delta^MV, 0, 1)` and apply the same fees as for the other strategies.
- **GBM paths:** the BS delta, which is already exact.
- **Use:** a descriptive benchmark with access to the generating model. A CVaR gap measures the
  combined effect of information and policy differences, including how trades respond to fees.
- **Subsample.** It needs Heston Greeks at every step, so it is computed on the first 2^18 paths of
  Heston test and each Heston H1-H4 set. The network and the baselines use the same subsample for this
  comparison. The reason is CPU cost (PLAN.md section 3.3).
- **Not in the success set.** It uses parameters a real hedger does not observe, and the human named
  only three baselines (O10).

### 6.5 Best classical baseline `[auto]` conservative reading

- **Validation winner.** Per (simulator, cost), choose the lowest float64 validation CVaR with
  exact fees among no hedge, BS delta and WW(`gamma*`), in that tie order (O18). Freeze the winner
  and all three rules before test access. Section 11 uses all three in Heston and the validation
  winner in GBM.
- **Test best.** Report the minimum observed classical CVaR and its point contrast descriptively.
  Section 8.3 specifies its use for the Heston suspicious-result screen.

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
- **Score of a config.** Mean in float64 of the three float32 best-epoch validation scores at
  10 bp. Among finite eligible configs, take the argmin, breaking ties by lower config index.
- **Selection rule.** Not a significance test. The selected config is used at every cost (0, 5, 10,
  50 bp) of that simulator. No other search exists, and test, positive-control, held-out and real
  paths never inform any choice (R3 analogue).

## 8. Controls (before the model freeze; failure stops the study)

### 8.1 Positive control `[human]` (addition 3), definitions `[auto]`

- **Objects.** The GBM 0 bp 10-seed ensemble against the BS delta, both on the positive-control set
  51004 (GBM mixture, 2^20 paths).
- **(i) CVaR.** `D_rel = (CVaR_hat(L^ens) - CVaR_hat(L^BS)) / CVaR_hat(L^BS) <= 0.02`, on the point
  estimates.
  - A non-positive BS CVaR fails this required control (section 8.3). Under the exact premium,
    `E[L^BS] = 0` and the population tail has positive risk.
  - Being better (negative `D_rel`) is allowed because discrete-time hedging can beat the
    continuous-time delta. Report the paired bootstrap CI for `D` divided by the observed positive
    BS CVaR, using that fixed denominator for both endpoints.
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

- **Construction.** The hedger is short an ATM call on an asset `Y` that cannot be traded. `Y` and
  tradable `S` follow GBM with the same `sigma_i` and separate shock streams (section 3.3), seeds
  53001-53003. Inject `(Y_30 - 1)^+` and `BS(sigma_i)` into the shared section 2.2 kernel for both
  the ensemble and no hedge. All trading cash flows use `S`.
- **Inputs.** The network sees only the section 4.2 inputs computed from `S`.
- **Fits.** Cost 10 bp, the GBM-selected config, all ten seeds 0-9, ensemble as in section 4.4.
- **Theory.** Conditional on `sigma_i` and the whole payoff path, the predictable spot hedge gain
  has mean zero. The unhedged loss is fixed under this conditioning. Conditional Jensen applied
  to the RU hinge for every threshold gives `CVaR(L_nohedge - G) >= CVaR(L_nohedge)`. The shared
  volatility can make payoff and gains dependent unconditionally. Fees increase loss pointwise.
- **Pass.** On the test set 53003, both hold:
  - `CVaR_hat(L^ens) >= CVaR_hat(L^nohedge) - 2 SE_D`, where `SE_D` is the bootstrap SD of the paired
    difference;
  - mean `|delta^ens|` over all paths and dates `<= 0.05`.
- **Failure diagnosis.** A CVaR breach calls for checking information leakage, shock reuse, payoff
  injection and finite-sample variation. A position-cap breach can also reflect undertraining.
  Record which thresholds failed, including both when applicable. Either breach stops the study
  with "no-signal control failed: hard stop 3 analogue triggered". No retuning (O17).

### 8.3 "Too good to be true" (hard stop 4 analogue) `[auto]` thresholds (O9)

`B` is the comparator's observed CVaR and `D = CVaR(ensemble) - B` on the same paths. For the 50%
screen use `D/B < -0.50` if `B > 0`. With `B <= 0`, report the ratio as undefined and flag any
`D < 0` for review. With `B <= 0` and `D >= 0`, the 50% screen does not flag the row.

| Row | Comparator and trigger | Disposition |
|---|---|---|
| Required simulator or learned control failed | Any required check in §3.5, §8.1 or §8.2, including `B <= 0` in §8.1 | `BLOCKED`. Use the failure label in that section. Failure takes precedence over every flag and is ineligible for release. |
| Required evaluation statistic non-finite | A required statistic in simulated or real evaluation is non-finite | `BLOCKED`. Label "evaluation failed: non-finite required statistic". This failure is ineligible for suspicious-result release. |
| (a) GBM positive control, 0 bp | BS delta, `B > 0` and `D/B < -0.10`, with both control thresholds passed | `BLOCKED` before model freeze. If the checks below pass and the human explicitly releases, label "positive-control suspicious improvement flagged; checks passed; human-authorized release". |
| (b) P1-P3 and S1-S3 | Minimum observed CVaR among the three frozen classical rules in each primary slot (use §6.5 tie order); the frozen validation winner in each secondary slot. Apply the 50% screen. | `BLOCKED` before reporting or real evaluation. If the checks below pass and the human explicitly releases, label "simulated-test suspicious improvement flagged; checks passed; human-authorized release". |
| (c) Real, both samples, each ensemble and positive cost | That ensemble's simulator-specific frozen validation winner, including its own `gamma*` if WW won. Apply the 50% screen on the same sample and cost. | Flag before reporting. If checks pass, label "descriptive; real suspicious improvement flagged; checks passed" in addition to §10.3. Failed checks block reporting. |
| No trigger and all required checks pass | All applicable comparisons evaluated | Proceed with the registered stage and labels. |

On any trigger, preserve the exact triggering stage, slot/sample/cost, comparator, `B`, `D`,
thresholds and control outcomes, and hash the triggering arrays, weights and provenance receipt.
Use the pre-freeze receipt for (a) and the model-freeze receipt for (b) and (c). Verify it and
recompute the trigger from the preserved arrays. Rerun C1 and A3 for simulated flags and C2 and
A4 for real flags, using the bound source and weights where applicable. For (a), verify both
control outcomes from the bound evidence using W3. Failed checks or absent human release for
(a)/(b) leave `BLOCKED` in force. Record any release separately with the triggering receipt
digest, check outcomes and human authorization. No changed artifacts, refits or substitute
tests (O9).

### 8.4 Order of execution

1. Simulator gate.
2. Search.
3. Final ensembles (2 simulators x 4 costs x 10 seeds), plus the no-signal ensemble.
4. WW `gamma*` and the best-baseline selection on validation paths.
5. Publish the pre-freeze control receipt, then run controls 8.1 and 8.2 and resolve §8.3(a).
6. Publish the model-freeze receipt only after all required controls pass and any mandatory
   hold is explicitly released.
7. Test-set evaluation (sections 9 and 11).
8. Real backtest, once (section 10).

**Receipts and access** `[auto]` (O16). Follow `aatc.study2.seal.freeze_proof` with the launcher
verifying the expected published receipt digest and rechecking its bound entries. Each receipt
binds the protocol lock, hashes of executable source (generators, scorer, launcher and reused
dependencies) and environment lock, estimation artifact, both real parquet snapshots, exact unit
IDs and inventory signature, plus preceding gate/control records required for that phase.
The control receipt also binds all fitted weight and selection hashes (configs, `gamma*`,
validation winners), and admits only the two control sets and their registered units. The final
receipt binds the control receipt, passing outcomes and any required §8.3(a) release. It admits
the full post-freeze inventory in PLAN §3.3 and §4, including datasets, seeds, strategies, costs
and contrasts. Later units verify prior gate state and any applicable release.

Every evaluation entry point verifies the phase receipt and its admitted unit before path
generation, decoding or scoring, including direct calls to synthetic test, held-out and GBM-VIX
generators, real input loaders, scorers, bootstrap jobs and resume. Earlier gate and validation
entry points use stage-specific launcher receipts authorizing only the relevant development or
control units. The fit's internal checkpoint scorer uses the admitted validation set. Missing,
tampered or wrong-phase receipts, mismatching hashes, omitted or extra units, and unadmitted
requests fail closed before data access. The public real parquet protection is a software guard.
Byte hashing to verify the snapshots does not decode observations.

## 9. Robustness (descriptive; evaluated after the freeze; not part of success)

All robustness sets use frozen ensembles and classical rules. Report section 5.1 metrics and
paired CIs for the ensemble comparisons in PLAN §3.3. Use the validation winner of the evaluated
simulator and cost as comparator, including for cross-simulator transfer. On H1-H4 and GBM-VIX,
use the validation winner of the corresponding training simulator at the evaluated cost.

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
- **Weak mean reversion (H4).** Use `p2_5` and `p97_5` for `xi`, `rho` and `v0`
  (`windows.full.bootstrap`), `theta` from the full estimate divided by `constants.range_multiplier`
  up to its bootstrap 97.5% bound, and `kappa` from its conditional (`kappa > 0`) bootstrap 2.5%
  bound to 1.0. The table rounds these bounds for display. The unconditional interval includes
  `kappa <= 0`, which a stationary Heston simulator cannot represent. All H4 `kappa` values fall
  below both training ranges, probing the identification failure of §3.4.

### 9.2 Other evaluations

- **GBM-VIX set (51015).** Use each regime's full-precision `windows.*.gbm.sigma_vix` divided and
  multiplied by the estimation artifact's range factor, with mixture 0.5. Display bounds are calm
  [0.1408, 0.2200] and crisis [0.2567, 0.4011].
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
- **Counts** (derived in stage 1 from the `Date` columns):
  - SPY has 3,489 sessions from 2013-01-02 to 2026-11-13.
  - VIX has 3,491 rows in the same span. The two extra rows are 2026-05-25 and 2026-09-07, both US
    market holidays. There is no SPY session without VIX.
- **Calendar rule.** The SPY calendar governs and VIX rows on non-SPY dates are dropped (reported).
  A missing VIX on an SPY session stops the backtest; no fill is used.
- **Options.** Primary real sample: non-overlapping 30-session options. Option `k = 0..115` is
  written at the close of session index `30k` and matures at index `30(k+1)`.
  - This gives **116 options**: the first written 2013-01-02 and the last maturing 2026-11-03.
  - The 8 sessions after 2026-11-03 are unused.
  - The overlapping sensitivity writes at each eligible inception, indices `0..3458`, for
    **3,459 options** (`3,489 - 30`).
- **Normalisation.** Each option is normalised by `K = Close_{s_0}`.

### 10.2 Timing (project rule R1) `[auto]` (O5)

- **Inception cutoff.** Write the option at the SPY session close on `s_0` (16:00 ET on regular
  sessions). Use the latest VIX close timestamped at or before that instant to price the premium,
  `p_0 = BS(1, 1, VIX_latest/100, 30/252)`. The `s_0` VIX close is published at 16:15 ET, so the
  preceding SPY session's VIX close is used. For the first option this is 2012-12-31.
- **Hedge cutoff.** Form decision `t = 0..29` after the VIX close at 16:15 ET on `s_t`, from
  `(Close_{s_t}/K, tau_t, I_t = VIX_{s_t}/100, delta_{t-1})`. Read only values with timestamps at or
  before that cutoff. Execute at `Open_{s_{t+1}}`. Returns on the new position start at that open.
  - `delta_t` is held from `Open_{s_{t+1}}` to `Open_{s_{t+2}}` (`t <= 28`).
  - `delta_29` is held from `Open_{s_30}` and liquidated at `Close_{s_30}`.
  - Every strategy carries the overnight gap from `Close_{s_0}` to `Open_{s_1}` unhedged.
- **Guard (R2).** Represent availability as timezone-aware `America/New_York` timestamps. For
  date-only rows, assign the SPY session's scheduled open and close (including early closes)
  and the registered 16:15 ET VIX cutoff. Price and form each hedge through DataView-style
  point-in-time reads that raise on requests after the corresponding cutoff. Access realized
  opens, dividends and maturity cash flows separately for accounting. See §12.1 tests.
- **Dividends.** Credited to held shares by the frozen open-to-open rule (`aatc.data.returns.
  open_to_open`, dividends with ex-date in (start, end]). The final open-to-close interval earns none.
  The payoff is on the price, and the premium assumes no dividends, as the simulators do (stated
  limitation).
- **P&L.** Premium `p_0` is already normalised. In the shared kernel compute dollar gains, payoff
  and fees with the following execution prices, then divide those cash flows by `K`:
  ```
  G    = sum_{t=0}^{28} delta_t (Open_{s_{t+2}} + D(s_{t+1}, s_{t+2}] - Open_{s_{t+1}})
         + delta_29 (Close_{s_30} - Open_{s_30})
  Payoff = (Close_{s_30} - K)^+
  Fees   = c [sum_{t=0}^{29} |delta_t - delta_{t-1}| Open_{s_{t+1}} + |delta_29| Close_{s_30}]
  PnL    = p_0 + (G - Payoff - Fees)/K
  ```
  `D(a, b]` denotes dollar dividends per share in that interval. Section 12.3 pins a dollar case.

### 10.3 Strategies, statistics and labels

- **Strategies.** At each cost, report:
  - the Heston-trained ensembles (main rows);
  - the GBM-trained ensembles;
  - each ensemble's ten seed trajectories, no hedge, the BS delta at the proxy, and WW with the
    `gamma*` frozen for each simulator at that cost. For each ensemble use its own simulator's
    validation winner in the paired contrast and the section 8.3(c) screen (O15).
- **Statistics.**
  - CVaR at 95%: `k = ceil(0.95 * 116) = 111`, so the tail holds about six options.
  - Mean, sd, maximum loss, turnover.
  - Primary sample: paired iid bootstrap over 116 options (5000 draws, seed 12345). It assumes
    independence across options. Adjacent options share a boundary and can share a volatility
    regime, so dependence can affect this interval (O15).
  - Overlapping sensitivity: paired stationary bootstrap over inception dates
    (`stationary_indices`, mean block 30, 5000 draws, seed 12345).
- **Labels.** Label results by sample as "descriptive, n = 116 non-overlapping, evaluated once
  after the freeze" or "descriptive, n = 3,459 overlapping, evaluated once after the freeze".
- **Sim-to-real gap.** Real SPY has drift, jumps, a variance premium and dividends; the simulators have
  none of these. In calm periods VIX lies above realised vol, which biases the GBM-trained network's
  input.
- **Never a success path.** No real-path result can establish or overturn the success criterion.

## 11. Success criterion and multiplicity `[human]` criterion; `[auto]` family and reading

Human text: "at costs > 0 the network ensemble has lower CVaR than the best classical baseline, with
CI excluding zero, on fresh simulated test paths." A lower CVaR with a CI that includes zero is not
success.

### 11.1 Primary family (Holm-3, `alpha = .05`)

| Slot | Simulator, test set | Cost | Paired contrasts `D_k` |
|---|---|---|---|
| P1 | Heston, 52003 | 5 bp | CVaR(ensemble) minus each of no hedge, BS delta, and WW(`gamma*`) |
| P2 | Heston, 52003 | 10 bp | same |
| P3 | Heston, 52003 | 50 bp | same |

- **Why Heston is primary** `[auto]`. Stochastic volatility is where the classical rules are
  misspecified and where deep hedging claims its advantage. Under GBM with costs, the WW band is
  asymptotically near-optimal.
- **Intersection-union test** `[auto]` (O2). Compute all three paired `D_k`, 95% percentile CIs and
  centred two-sided bootstrap p-values `p_k` (§5.2) on the same paths and paired draws. The slot
  p-value is `max(p_k)`. Apply Holm-3 to the three slot p-values in fixed order P1-P3.
- **Slot passes** iff all three `D_k < 0`, all three 95% CIs lie entirely below zero, and the
  Holm-adjusted slot p-value is `<= .05`.
- **Study-level success** `[auto]` conservative reading of "at costs > 0" (O2): all three primary
  slots pass.
- **One or two slots pass.** The label is "criterion met at c in {...} only; study-level criterion not
  met".
- **No slot passes.** The label is "success criterion not met".

### 11.2 Secondary family (Holm-3, reported, never success)

S1, S2 and S3 use GBM test set 51003 at 5, 10 and 50 bp respectively. Each compares the ensemble
with the frozen validation winner (§6.5), retaining the single comparison per secondary slot
(O2). Each uses `D < 0`, a 95% CI entirely below zero and its Holm-adjusted p-value `<= .05`.
Report these as "secondary". Across both families, six cost-level slots use twelve paired
bootstrap contrasts (nine primary and three secondary).

### 11.3 Outside both families

Zero-cost contrasts, per-seed results, per-regime results and sections 9-10 are descriptive and
outside both families. PLAN §3.3 specifies their bootstrap inventory.

## 12. Acceptance tests (written before the implementation they guard)

All tests go in `tests/study2/test_s45_s5_*.py` (D-083), marker `unit`, offline, synthetic inputs, and
`tmp_path`. GPU preflight is a separate launcher check. Group IDs map to PLAN §1.

### 12.1 Causality

- **C1 Simulated future poisoning.** On 64 paths at every `t* = 0..29`, poison all later spot and
  proxy values. The network, each baseline and the state-feedback ensemble have bit-identical
  decisions through `t*` and P&L terms realised through `t*`. A leaky canary using day 13 at day 12
  must fail at cutoff 12.
- **C2 Real timestamp poisoning.** On synthetic timestamped SPY/VIX paths, poison all observations
  after each inception cutoff, every hedge cutoff and each execution or maturity cutoff. Earlier
  premiums, positions, realised P&L terms and fully matured losses stay bit-identical. Inception
  rejects a same-day 16:15 VIX read and uses the latest eligible close. The same-day VIX can
  change the hedge while leaving premium unchanged, and a prior VIX change can change the premium.
  A future-open read raises, and the fixture covers a shortened session and both sides of 16:15.
- **C3 Payoff shock isolation.** Replace only payoff shocks. Assert bit-identical spot, proxy,
  premiums and hedge decisions, changed payoff, and the same change in both policies' losses.
  A reused-spot-shock canary must fail the stream-isolation check.
- **C4 Development cutoff.** Reuse A3's
  `test_poisoning_after_cutoff_leaves_every_estimate_bit_identical`. With fixture receipts that
  bind placeholder real files, dev simulation, fits and controls produce identical outputs for
  different real bytes and never decode either real parquet.

### 12.2 Seeds and determinism

- **D1 Seeds and CPU determinism.** Assert 18 distinct set seeds and distinct first chunks. Repeat
  generation at different worker counts and require bit-identical chunks. Two cold CPU float32
  fits (2 epochs, 2^12 paths) must give byte-identical `state_dict`s.
- **D2 GPU determinism.** Launcher preflight requires two cold CUDA float32 fits (same config,
  seed 0, 2 epochs, 2^14 paths) with byte-identical `state_dict` hashes. A mismatch or an
  unavailable deterministic operation blocks search. Test both outcomes with fixture hashes.

### 12.3 Hand-computed checks

- **A1 Simulator transitions.** Hand-compute exact GBM and log-price Heston steps with injected
  shocks, including negative latent variance, truncation, proxy and correlation. Verify `M = 10`
  normals are the corresponding sums of `M = 50` normals and that parameters are identical.
- **A2 Pricing and hedge rules.** Check BS price, delta and gamma against hand values (`1e-12`),
  WW band edges and the zero-cost BS identity. Check Heston price against BS in the limit
  `xi = 1e-4`, `v0 = theta = sigma^2` (`|diff| <= 1e-6`) and against a fixed-seed `M = 50`
  Monte Carlo fixture (2^16 paths, `|diff| <= 3 SE`). Pin the following independent non-GBM
  values (two-probability integral with composite Simpson quadrature and central differences,
  absolute tolerance `1e-7` for each value). Test clipping the raw oracle ratio at both bounds.

  | Case | `(S,K,tau,kappa,theta,xi,rho,v)` | Price | `dC/dS` | `dC/dv` |
  |---|---|---|---|---|
  | Feller satisfied | `(1,1,30/252,4,0.04,0.4,-0.7,0.05)` | 0.02968392614 | 0.55373801484 | 0.25140764215 |
  | Feller violated | `(0.95,1,10/252,2,0.12,1.1,-0.8,0.08)` | 0.00319078715 | 0.18099165468 | 0.08451226096 |

- **A3 Simulated accounting and risk.** Check §2.2 identities and each fee, including entry and
  liquidation, at `1e-12`. Check exact-versus-smoothed fee paths, CVaR against the hand RU
  minimum, and paired bootstrap indices, centring, quantiles and non-finite failure.
- **A4 Real dollar accounting and labels.** Use `K = 400`, `p_0 = .03`, inception close 400,
  next open 420, subsequent opens 430, and expiry close 440. A $2 dividend has ex-date `s_2`.
  Use `delta_0 = .5`, then `.25` through liquidation, `c = .001`. Assert gains of $8.50,
  including $1 dividend and zero inception-gap hedge gain, $40 payoff, and fees of $0.4275
  ($0.21 opening, $0.1075 rebalance, $0.11 liquidation). `PnL = -0.04981875` at `1e-12`.
  Test calendar mismatch handling, inclusion at the exit ex-date, the 116/3,459 counts and
  sample-specific labels and bootstrap methods on synthetic calendars.

### 12.4 Selection, inference and workflow

- **W1 Simulator gate.** Exercise passing and failing bias/martingale boundaries, non-finite,
  non-positive spot and negative proxy cases, and the descriptive `M = 50` row. An applicable
  gate failure blocks all fits.
- **W2 Validation-only selection.** Test exact fees, scoring dtypes, epoch and config ties,
  patience and cap, baseline tie order, 13-value WW grid and each one-edge extension to 15.
  Alter nonvalidation fixture scores and require identical selections. Test the 20% boundary,
  a simulator with zero eligible configs below the global threshold, non-finite fit and score
  rejection, and a missing or failed member in each type of final ensemble.
- **W3 Required controls.** Test equality and just outside `+2%` CVaR and `0.02` MAD, the positive
  denominator requirement, and equality and just outside `-2 SE_D` and `0.05` for no-signal.
  Exercise the two no-signal failure diagnoses and both together. Required failures block
  model freeze and test generation, even with a simultaneous suspicious-result flag.
- **W4 Suspicious-result decisions.** Exercise every §8.3 table branch, strict threshold ties,
  zero and negative `B`, case-specific comparators, and mismatched triggering artifacts. Test
  each hold with failed or passing rechecks and absent or valid human release, non-finite results,
  the flag-only real branch, exact labels and the prohibition on refits during a hold.
- **W5 Freeze and receipts.** For every entry point (§8.4), use spies to assert rejection before
  generation, decoding or scoring for missing, tampered, wrong-phase or out-of-scope receipts.
  Alter source, locks, estimation/snapshot bytes, weights, selections, control outcomes and the
  exact unit list separately. Verify valid receipt access, including the pre-freeze isolation of
  the two controls and the requirement to clear a hold before advancing.
- **W6 Fixed families and inventory.** Assert slot IDs P1-P3/S1-S3, the 9+3 contrasts, comparator
  mapping, `max(p_k)`, independent Holm-3 families, and point/CI/p-value boundaries. A win against
  only the validation winner cannot pass a primary slot. Test all/partial/no-primary-pass
  labels. Generate PLAN §3.3 units and count registered, descriptive, ensemble and standalone
  passes. Show member recurrence differs when driven by the ensemble's state.
- **W7 Launcher and runtime.** Test human authorization, freeze ordering, simulator and control
  stop propagation, the 8 h authorization and 72 h projection branches, design invariance after
  freeze and no launch on blocked preflight. Interrupt a staged unit and verify identical resume
  on the same host. Reject altered arrays, metadata, inventory, host or receipt, and verify
  process-tree stop and lock release with fixtures. Test the registered RAM worker selection.

## 13. Compute, isolation and launch `[human]` principle; details in PLAN.md

- **GPU work.** Training and checkpoint scoring run on the RTX 3050 in `environments/study2-forecaster`
  (float32, deterministic), **one GPU fit at a time**, as in Study 2 (`docs/study2/PROTOCOL.md`,
  D-060 stage-2 section: "A single 4GB GPU fit runs at a time"; the same section allows
  human-launched multi-session runs above 8 h).
- **CPU work.** Path generation, pricing, classical selection, post-fit P&L and bootstraps use
  float64 on CPU. Use RAM-maximised workers (`aatc.execution.choose_workers`, ceiling 11, one
  torch thread each). Results are independent of worker count.
- **Launcher.** The Study 2 pattern: `scripts/run_study5.ps1` with `-Step`, `-Stop`, `-Status` and
  `-HumanLaunch`, calling a supervisor modelled on `scripts/study2_runtime.py` and
  `aatc.study2.runner`.
  - Atomic units, published only after their arrays are durable.
  - Resume requires identical units on the original host.
  - Hash-verified records.
  - Process-tree stop.
- **Human launch only;** the agent never launches a real step.
- **Runtime** `[auto]` (O3). The estimate (PLAN §3) exceeds 8 hours in every scenario. Obtain
  explicit human authorization for multi-session execution under the D-040 precedent. S5-4 must
  re-project total central wall time with measured GPU and CPU rates. If it exceeds the registered
  72 h limit, stop and report to the human. Proceed only with an explicit human authorization for
  more execution sessions with the same design. Register the 60-config budget, 200-epoch cap and
  ten-member ensembles before freeze and keep them fixed through execution.

## 14. Not done in stage 1

- The implementation modules are listed in PLAN §2 and the acceptance tests in §12.
  Stage 1 leaves both for implementation after approval.
- No path is simulated, no network is initialised or trained, no GPU job is run, and no runtime is
  measured.
- No test, held-out or real-path quantity is computed.
- Stage 1 decoded only the `Date` columns after 2012-12-31 to count sessions and options (§10.1).
  The audit hashes both full parquet files as bytes (§3.1).
- Decision provenance is in `docs/archive/study45/DECISIONS.md`. Stage 1 leaves the protocol unfrozen.

## 15. Open questions for the human (recommendation in italics)

- **O1** Authorise implementation of this design, or revise its scope. *Authorise after re-review.*
- **O2** Does "best classical baseline" mean beating every frozen rule or only the validation
  winner? *Require all three rules at every positive Heston cost, with intersection-union slots
  and Holm-3. Keep GBM as a separate secondary family against its frozen validation winners.*
  Confirm the all-costs decision and simulator scope. Other readings are per-cost claims or a
  pooled Holm-6 across simulators (D-086).
- **O3** Authorise human-launched multi-session execution above 8 h under the D-040 precedent?
  *Yes, with one fit at a time. If the measured central projection exceeds 72 h, stop for an
  explicit decision on additional sessions. Keep the research design fixed* (D-088).
- **O4** Heston premium at true parameters or BS at `sqrt(v0)`? *Use the fixed Heston pricer and
  Greeks, clipping the oracle hedge and coupling the sub-step sensitivity as drafted* (D-091).
- **O5** Confirm the separate inception and 16:15 ET hedge cutoffs with next-open execution.
  *Use the latest eligible inception VIX and guard both reads by timestamp* (D-087).
- **O6** Positive control: MAD 0.02 averaged over all paths and `t = 0..29` (draft), or excluding the
  last two dates; ensemble only (draft), or every seed. *As drafted.*
- **O7** The held-out regime numbers H1-H4. *As drafted; H4 is the identification check.*
- **O8** Crisis share 0.5 (draft) or the historical 0.268. *0.5, with per-regime reporting.*
- **O9** Confirm the 10% zero-cost and 50% positive-cost screens, comparator rules and release
  table. *Use the drafted comparators, flag any improvement over a non-positive baseline,
  and keep required-control failures ineligible for release* (D-090).
- **O10** Should the oracle Heston minimum-variance delta join the best-baseline set? It is stronger
  and more conservative, but no real hedger can run it. *Descriptive only.*
- **O11** Policy form: (a) plain sigmoid network (draft); (b) no-transaction-band network (Imaki
  et al. 2021); (c) residual on the BS delta. *(a); (c) would make the positive control trivial.*
- **O12** Search space and fixed settings (B 4096, 200 epochs, patience 20, 2^18 training paths).
  *As drafted.*
- **O13** Reuse `environments/study2-forecaster` unchanged (draft), or copy it as
  `environments/study5-hedger` with an identical lock. *Reuse.*
- **O14** Confirm the simulation conventions and source for estimates. *European, zero rate,
  zero simulated dividends, with full-precision estimates from the saved artifact* (D-093).
- **O15** Confirm the real inference and comparator. *Use each training simulator's validation
  winner, taken as frozen, and report the 116-option iid interval with its assumption alongside
  the separately labelled 3,459-option stationary sensitivity* (D-087).
- **O16** Confirm evaluation boundaries. *Require a purpose-scoped receipt before any entry point
  can generate or decode paths, with a separate receipt for the two pre-freeze controls* (D-089).
- **O17** Confirm independent-payoff interpretation. *Use separate deterministic streams, fail
  either threshold, and diagnose the CVaR and position-cap breaches separately* (D-090).
- **O18** Confirm scoring and accounting rules. *Use exact fees at the registered dtypes, keep
  the fixed validation tie order, require ten valid seeds, stop for either empty eligible search,
  and add the already-normalised premium to dollar cash flows divided by strike* (D-092).
- **O19** Confirm the standalone and bootstrap inventory. *Keep complete matched-cost seed
  reporting, explicit contrasts and a separate CPU bootstrap pilot* (D-094).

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
(24) suspicious-result thresholds and release table; (25) execution order and purpose-scoped
receipts; (26) held-out H1-H4 and GBM-VIX; (27) real calendar, timestamp cutoffs, dollar accounting,
and sample labels; (28) Heston intersection-union slots and separate GBM family; (29) acceptance
tests and determinism preflight; (30) execution-only overrun handling; (31) fixed pricer, Greeks
and coupled validation shocks; (32) estimated-constant source and simulation conventions;
(33) evaluation inventory and separate CPU bootstrap measurement. See D-086–D-094.
