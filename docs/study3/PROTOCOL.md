# Study 3 ("A2: synthetic pretraining"): protocol DRAFT, stage 1

**STATUS: DRAFT, NOT FROZEN.** Stage 1 only: nothing is implemented, trained, downloaded, frozen or
launched. Every concrete choice below is an `[auto]` proposal that needs human review (collected in
section 11). Branch `study3` from `study2` at `d7945ed`. Study 1 (v1.0, v1.1), every frozen Study 2
file, result and tag, and the Study 2 records stay byte-identical. Precedence on conflict: this
document, once frozen, is subordinate to AGENTS.md and inherits all its research-integrity rules
(R1-R10) and hard stops. Nothing here is a result; no Study 3 number exists.

## 1. Question, hypothesis and disclosure

**Hypothesis (regularization, not new signal).** Pretraining the A1a controllers on synthetic market
scenarios reduces their overfitting cost (the A1a pure-noise control shows about -0.9 Sharpe for
Linear, SE 0.138, D-068/D-069) and improves out-of-sample results relative to A1a. It is a claim
about estimation noise, not about a new source of predictive information: the generators are fitted
only on 2006-2010 and carry no knowledge of the test period.

**Design-after-results disclosure (mandatory in every Study 3 report).** Study 3 was designed after
seeing Study 1 and Study 2, including the A1a out-of-sample paths. The A1a evidence carries the label
*hard stop 4 triggered; pre-registered leak checks passed; released under D-067*. Evidence on
2013-2026 for A2 is therefore weaker; **new sealed markets decide** (section 7). K-type confirmation is
cross-market transfer in historical regimes, not independent future-time evidence.

## 2. Generators (fitted ONLY on 2006-2010, validated on 2011-2012)

Data: daily total returns (close-to-close with dividends credited on the ex-date, the frozen
`aatc.data.returns` definition) of SPY, IEF, GLD, SHY, jointly, and the daily IRX series. Generator
fit window: 2006-01-01 to 2010-12-31 (about 1,250 sessions). Quality-gate validation window:
2011-01-01 to 2012-12-31 (about 500 sessions). **No datum after 2012-12-31 is read by any generator
code**, and no datum after 2010-12-31 is used to fit a generator parameter (future-poisoning test,
section 6).

**G-B (baseline): stationary block bootstrap** of the 4-asset daily total-return vectors (rows
resampled jointly, preserving cross-asset dependence), mean block length 20 sessions `[auto]`,
no parameters other than the block length, seeded.

**G-V: variational autoencoder** over 60-session windows of the joint 4-asset daily total returns
(input 4 x 60). Encoder and decoder: small 1D-convolutional networks `[auto]` (a GRU variant is not
run; the choice between the two named options is fixed here, before any fit, and not revisited);
latent dimension 12 (inside the 8-16 range) `[auto]`; Gaussian decoder with learned per-asset
scale; standard ELBO loss, beta 1; AdamW, fixed epochs chosen from the training loss curve only on
2006-2010 windows (a predeclared fixed number, 200 epochs `[auto]`); float32, deterministic, the
isolated CUDA 12.4 environment pattern of the Study 2 forecaster (RTX 3050, bit-identical same-GPU
refit required). About 1,190 overlapping training windows is a small sample for a 240-dimensional
window; this is recorded as a feasibility risk, not tuned around. Synthetic paths concatenate
independently sampled latent windows (documented limitation: no dependence beyond 60 sessions, so
slow volatility clustering is under-represented).

**IRX rule (simple, documented).** Synthetic IRX is an independent stationary bootstrap of the real
2006-2010 IRX series (mean block 60 sessions `[auto]`), identical in both generators; its
dependence on returns is ignored. IRX enters only through sleeve-A excess signals and the
risk-free rate in evaluation, which uses the real series on real data.

**Synthetic OHLC rule.** The unchanged sleeve/feature/simulator pipeline needs Open, Close and
Dividends frames. For a synthetic path: Close is the cumulative product of the synthetic total
returns, Dividends = 0 (total return is embedded), and Open[t] = Close[t-1] (no overnight gap by
construction). Calendar: five sessions per week, no holidays, weekly decisions on the fifth session,
execution at the next open. This is a stated simplification, not a claim of realism.

**Quality gate (fixed before any generator is fitted; evaluated only on 2011-2012).** For each
generator draw 500 synthetic paths of 504 sessions. Four criteria, each compared with the real
2011-2012 value: (1) per-asset excess kurtosis; (2) the autocorrelation function of absolute
returns at lags 1-20 per asset (mean absolute difference); (3) the 4x4 cross-asset correlation
matrix (Frobenius norm of the difference); (4) the distribution of maximum drawdown over 252-session
windows (the 5th, 50th and 95th percentile of the synthetic distribution against the real value).
**Pre-declared aggregate score** = the mean over the four criteria of d_k = |statistic_synthetic
mean - statistic_real| / SD of the statistic across synthetic paths (lower is better; kurtosis,
ACF and drawdown criteria are averaged over assets/lags/percentiles first). **G-V is used only if
its aggregate score is strictly lower than G-B's; otherwise G-B is the generator.** There is no
absolute pass level (open question O3). The score and all four components are reported for both
generators whether or not G-V runs.

## 3. Synthetic data fed to the unchanged pipeline

A fixed number P of synthetic paths (the pretraining budget; options in PLAN.md section 4; P is
fixed in the freeze, never chosen from results), each about 20 years of sessions (the longest A1a
training window, 1,029 weekly decisions, plus the 252-session feature warmup). Synthetic paths are
generated once, hashed, and do not depend on the walk-forward fold. They enter the unchanged
sleeve, feature (35 inputs), schedule and simulator code with 4-asset accounting (sleeve C =
SPY). No feature, sleeve, universe, model size or schedule is altered (R7).

## 4. Controllers (A1a design, unchanged except the pretraining stage)

Same four models (Linear, MLP, Transformer, Linear-flat), 35 inputs, equal 1/N sleeve anchor,
residual wrapper with zero-initialized head, lambda 0.5, seeds 0-4, annual expanding folds
2013-2026, 5 bp costs, CPU float64, one torch thread per worker, RAM-maximized workers
(25% headroom, 1 GiB reserve, cap 11). Per model and seed:

1. **Pretrain** on the synthetic paths with the model's A1a-selected (lr, weight decay, epochs)
   (Study 2 calibration, `configs/study2/protocol.yaml`; no new search). The input normalizer is
   fitted on the synthetic training rows only.
2. **Fine-tune** on the fold's real training data exactly as A1a: the same A1a (lr, decay, epochs),
   a fresh fold normalizer fitted on real training rows only (sample SD, constant scale 1, inherited
   clipping), starting from the pretrained parameters. The real-fold optimizer starts fresh.
3. Policies, ensembles (mean of the five seeds' allocations), stitching and accounting are those of
   `aatc.study2` (A1a) without modification. Pretraining may run once per model/seed (the synthetic
   data do not depend on the fold) or per fold; that is an execution option for the human (PLAN.md).

No pretrained object from another study is loaded. A1a results are used only in the final isolated
comparison reader (the Study 2 `final comparison` precedent), never in fitting.

## 5. Estimands and inference

All metrics, the paired stationary bootstrap (mean block 8, 5000 draws, seed 12345; sensitivity 4
and 13), the centred p-value and the Holm rule are the frozen Study 2 definitions.

- **Primary (2013-2026 main run, weaker evidence by section 1):** A2 Transformer 5-seed ensemble
  minus the A1a Transformer 5-seed ensemble, delta Sharpe and delta CEQ.
- **Secondary Holm family `[auto]`:** four contrasts x two endpoints = 8 slots at alpha .05:
  (S1) A2 Transformer minus the 1/N anchor; (S2) A2 Linear minus A1a Linear; (S3) A2 MLP minus A1a
  MLP; (S4) A2 Linear-flat minus A1a Linear-flat. Unexecuted slots keep p = 1.
- **Noise-control overfitting cost, A2 versus A1a (synthetic controls, not real paths):** the mean
  delta Sharpe over the 20 pure-noise datasets for each model, reported with SE and the A2-minus-A1a
  difference; descriptive (these datasets are the Study 2 control streams, seeds unchanged).
- **Descriptive:** the model ladder (1/N anchor, fresh diagnostic static, Linear, MLP, Transformer,
  Linear-flat), passive benchmarks, all seeds, exact vertex shares, timing versus tilt, SHY
  exposure, the 2022 case, placebo percentiles, pretraining-versus-no-pretraining training-loss
  curves. Hard stop 4 (any real research out-of-sample delta Sharpe > 0.5 versus the diagnostic
  static, or a placebo percentile > 99%) is inherited, including the D-067 handling precedent:
  withheld outputs, leak checks (a) and (b), human release with an exact label.
- **Sealed confirmation (decisive, section 7):** the same two primary estimands for A2 minus the
  A1a design on the first eligible sealed market, with its own two-endpoint Holm family; support
  requires positive estimates and adjusted p <= .05 on both endpoints, otherwise mixed/no support.

## 6. Controls and leakage guards (before the freeze)

- **Inherited Study 2 controls on the A2 path** (pretraining on generator paths, then fine-tune on
  the control data): overfit, last-day, sequence and noise controls with the Study 2 thresholds
  unchanged (0.001 loss gain; +0.5 delta Sharpe positive control; sequence Transformer beats the
  last-day MLP; noise mean delta Sharpe <= +2 SE). Linear/MLP failing an applicable control, or no
  surviving sequence model, is hard stop 3; any other learned model failing is excluded and reported,
  never retried. The noise-control overfitting cost is reported for A2 and A1a side by side.
- **Future poisoning including the generator:** data after 2010-12-31 (and after each fold's training
  end for the controllers) altered or removed must leave bit-identical: G-B and G-V parameters (the
  generator fit), the generated synthetic paths, the pretrained model states per model/seed, the
  fine-tune training arrays, normalizers and trained parameters per fold. Also poison after
  individual decisions. Tests mirror the Study 2 trained-state poisoning tests.
- **Generator quality-gate leakage:** the gate reads 2011-2012 only for evaluation, never for fitting
  or selection among hyperparameters of a generator beyond the single G-B/G-V comparison.
- **No fitted Study 1/2 reuse:** no weights, normalizers or anchors from earlier studies enter any
  fit; imports are limited to reviewed pure-definition modules (same AST/path guards as Study 2).
- **Hard stops (all AGENTS hard stops remain):** a control failure as above; the estimated full run
  exceeding 8 hours of a single unattended run needs human resolution (D-040/D-060 precedent: a
  human-launched multi-session run is allowed; the 10-hour overnight target is a planning
  threshold, not execution authority); a result that looks too good to be true; the specification is
  contradictory; three failed genuine acceptance fixes.

## 7. Sealed confirmation

- **Candidates, in order:** EWL (Switzerland), EWA (Australia), EWG (Germany). Acquisition (a human
  decision, not done in stage 1): daily frames downloaded once, serialized and hashed in a sealed
  folder with counts and date ranges only; no value inspection; the Study 2 sealed-reader and
  receipt pattern (committed freeze, completed primary, explicit human unseal command, exclusive
  receipt).
- **Eligibility rule (the D-072 pattern, registered before any market is opened):** after the freeze
  and the released primary run, open the first candidate and run exactly the inherited split,
  calendar and schema checks, recording only pass/fail and corporate-action evidence, no return or
  performance statistic. Select the first eligible market in the stated order; if a market fails,
  preserve its evidence, never repair or retry it, and open the next. If all fail, confirmation is
  registered but not executable.
- **Design on the confirmation market:** K-type sleeve-C substitution only (accounting gains one
  return column; the 35 inputs and A/B are unchanged). Both A2 and the A1a design are fitted afresh
  on that market (A2: pretrain, then fine-tune), models Linear and Transformer, seeds 0-4. For
  pretraining the 5-asset accounting is not available (the generators do not model the new ETF and
  must not read sealed data): the proposal is that pretraining uses the 4-asset synthetic accounting
  (sleeve C = SPY, as in the main run) and fine-tuning uses the 5-asset accounting. The controller
  architecture is identical in both (35 inputs, 3 allocations), so the pretrained state transfers
  without change (open question O2).

## 8. Compute and launch

- Generator training (G-V) may use the RTX 3050: float32, deterministic algorithms, fixed seeds,
  isolated environment as the Study 2 forecaster, two same-GPU fits bit-identical; G-B is CPU.
- Controllers, pretraining and fine-tuning: CPU float64, one thread per worker, RAM-maximized
  workers, results independent of worker count.
- Launcher: the same human-launch pattern as Study 2 (`start`/`stop`/`resume`/`status`, atomic
  per-unit outputs, process-tree stop, exclusive lock, sleep inhibition only while active, session
  timing and manifests recording host, versions, seeds, hashes). Real runs need an explicit
  human-launch flag; the agent does not launch.

## 9. Feasibility

See `PLAN.md` section 4. From the measured Study 2 timings (A1a 1.00 h wall at 8 workers, K 1.10 h),
one A2 run is about 1-2 h per overnight unit for small synthetic budgets and exceeds 10 h only
for large budgets pretrained per fold. Options are listed there; none is chosen here.

## 10. Reporting

Neutral language, every number labelled pre-registered or descriptive, every A1a figure carries the
D-067 label, every confirmation figure states the market and the D-072-style eligibility record, and
the design-after-results disclosure appears in every report and presentation. LLM use is logged in
HANDOVER and compiled for the course disclosure.

## 11. Open questions for the human (decisions needed before implementation)

- **O1** Authorize implementation, or revise scope (hypothesis, generators, controls, deadline).
- **O2** Confirm the confirmation-market mapping (pretrain on 4-asset accounting, fine-tune on
  5-asset) or choose another route (for example a partial, human-authorized unseal of a candidate's
  2006-2010 history to fit generators including it).
- **O3** Whether the quality gate needs an absolute threshold (the draft has only the relative
  G-V-versus-G-B rule), and whether G-B alone suffices if G-V is infeasible on 1,250 sessions.
- **O4** The synthetic budget P and the execution mode (pretrain once versus per fold), and whether
  to run all four models or Linear and Transformer only (PLAN.md options).
- **O5** Authorize acquisition of the sealed EWL/EWA/EWG data (hashes, counts, date ranges only).
- **O6** The Holm-family composition and the primary's role given that its 2013-2026 evidence is
  weaker by construction (decisive evidence comes from the sealed market only).
- **O7** The [auto] numeric proposals (block lengths 20 and 60, latent 12, 200 epochs, 500 paths of
  504 sessions for the gate, conv versus GRU) are explicit review items.
