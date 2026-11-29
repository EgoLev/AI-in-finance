> **Archived design - never executed; kept for the record.** See [docs/INDEX.md](../../INDEX.md). (Moved to `docs/archive/` in D-128.)

# Study 3 ("A2: synthetic pretraining"): protocol DRAFT, stage 1

**STATUS: DRAFT, NOT FROZEN.** Stage 1 only: nothing is implemented, trained, downloaded, frozen or
launched. Every concrete choice below is an `[auto]` proposal that needs human review (collected in
section 12). Branch `study3` from `study2` at `d7945ed`. Study 1 (v1.0, v1.1), every frozen Study 2
file, result and tag, and the Study 2 records stay byte-identical. Once frozen, this document inherits
AGENTS.md (R1-R10 and all hard stops); on conflict AGENTS.md and the frozen protocol precede chat.
Nothing here is a result; no Study 3 number exists.

## 1. Question, hypothesis and disclosure

**Hypothesis (regularization, not new signal).** Pretraining the A1a controllers on synthetic market
scenarios reduces their overfitting cost (the pre-freeze A1a Linear pure-noise control shows mean
delta Sharpe -0.905, SE 0.138, D-068/D-069) and improves out-of-sample results relative to A1a. It
is a claim about estimation noise, not a new source of information: generators are fitted only on
2006-2010 and know nothing of the test period.

**Design-after-results disclosure (mandatory in every Study 3 report).** Study 3 was designed after
seeing Study 1 and Study 2, including the A1a out-of-sample paths. Every A1a out-of-sample figure used
here carries the label *hard stop 4 triggered; pre-registered leak checks passed; released under
D-067* (the -0.905 figure is pre-freeze synthetic control evidence, not an out-of-sample result).
Evidence on 2013-2026 for A2 is therefore weaker; **new sealed markets decide** (section 7).
Confirmation is cross-market transfer in historical regimes, not independent future-time evidence.

## 2. Generators: both fitted and scored; only the gate winner supplies pretraining data

Data: daily total returns (the frozen close-to-close definition with dividends on the ex-date) of SPY,
IEF, GLD, SHY, jointly. Generators operate on **log total returns** `r = log1p(simple)` and emit
`simple = expm1(r)`, so prices are positive by construction. Fit window: 2006-01-01 to
2010-12-31 (about 1,250 sessions). Gate window: 2011-01-01 to 2012-12-31 (about 500 sessions). No
generator code reads any datum after 2012-12-31, and no datum after 2010-12-31 enters any generator
fit.

**G-B (baseline):** stationary block bootstrap of the joint 4-asset log-return rows, mean block 20
sessions `[auto]`, seeded.

**G-V:** variational autoencoder over 60-session windows of the joint 4 x 60 log-return matrix
(stride 1, about 1,190 windows), inputs standardized per asset by the fit-window mean and SD.
Architecture fixed now `[auto]`: encoder Conv1d(4,32,k5,s2)-GELU-Conv1d(32,64,k5,s2)-GELU-flatten-Linear
to mean and log-variance of a **12**-dimensional latent; decoder the mirror with a Gaussian output and
learned per-asset log-scale; loss = ELBO with beta 1. AdamW lr 1e-3, weight decay 0, batch 128,
**exactly 200 epochs** (fixed in advance, not read from any curve), seed 12345; float32, deterministic
algorithms, the isolated CUDA 12.4 environment of the Study 2 forecaster (RTX 3050), two same-GPU fits
must be bit-identical. A synthetic path concatenates independently sampled decoded windows (limitation:
no dependence beyond 60 sessions; whole 60-session windows are concatenated and the last one is
truncated to the needed length). Decoder: transposed convolutions mirroring the encoder with
output padding so that the output length is exactly 60. About 1,190 windows of dimension 240 is a small sample; this is a
recorded feasibility risk, not tuned around.

**Quality gate (all definitions fixed before any fit).**
- *Real reference:* the 2011-2012 daily log returns (about 502 sessions, so about 251 overlapping
  252-return windows; the exact count is recorded, not assumed).
- *Synthetic sample:* per generator 500 paths x 504 sessions, generated with seeds 3000-3499,
  the same seeds for both generators.
- *Statistics (conventions fixed):* (1) Fisher excess kurtosis (population-moment estimator) per
  asset (4 values); (2) sample autocorrelation of |r| at lags 1-20 per asset (80 values); (3) the 6
  pairwise Pearson correlations; statistics (1)-(3) are computed **pathwise** on each synthetic
  path and then averaged across the 500 paths; (4) maximum drawdown of every overlapping
  252-session window, per asset, summarized by its 5th, 50th and 95th percentile (12 values) over
  the **pooled** windows of all synthetic paths (real: its own windows).
- *Common scale:* the SD of each statistic across 500 stationary-bootstrap paths of the real 2011-2012
  data (block 20, seed 3500, 500 paths each as long as the real window, about 502 sessions),
  identical for both generators, the same pathwise/pooled conventions, so a noisier generator cannot reward itself
  by inflating its own dispersion.
- *Criterion score:* mean over a criterion's entries of |synthetic mean - real| / common scale.
- *Aggregate score:* the mean of the four criterion scores (lower is better).
- *Failure handling:* a zero or non-finite scale, a non-finite statistic, or a failed fit disqualifies
  that generator. **A disqualified or failed G-V means G-B is used; a disqualified or failed G-B
  stops the study** (hard stop, no retry).
- *Decision:* both generators are fitted and scored and all components are reported. **G-V supplies
  controller pretraining data only if its aggregate score is strictly lower than G-B's; otherwise G-B
  does.** There is no absolute pass level (open question O3).

**IRX rule.** The frozen A1a code loads an IRX frame but never uses its values in training
(sleeves, 35 features, allocation loss); IRX enters only the risk-free accrual in evaluation on real
paths. Synthetic frames therefore carry a constant IRX Close of 1.0 percent (the Study 1
synthetic-fixture precedent, `aatc.walkforward`), unused by training. The inherited synthetic
controls compute Sharpe directly from net returns without IRX accrual (`aatc.study2.workflow`).

**Synthetic OHLC rule.** Close[0] = 100 and Close[t] = Close[t-1] x (1 + r[t]) with r[t] the
expm1 of the generated log return, so prices are positive; the adapter checks that every price is
finite and positive. Dividends = 0;
Open[t] = Close[t-1] (no overnight gap by construction); five sessions per week, no holidays,
weekly decision on the fifth session, execution at the next open. A stated simplification.

## 3. Synthetic data and the unchanged pipeline

P synthetic paths (the pretraining budget; options in PLAN.md section 4). **P and the whole
pretraining recipe are bound by a `[human]` decision before the first control fit (S3-08) and
recorded unchanged at the freeze; never chosen from results.** The path length is **derived, not tuned**: S3-02 runs the frozen eligibility
rules of the sleeve, 35-feature and sequence code on a dummy path to find the number of sessions that
leaves at least the longest A1a training window (1,029 usable weekly decisions) after every warmup
(rolling features, the 60-observation sequence lookback and the sleeve lookbacks); the usable-row
count is validated through the frozen pipeline, not assumed. Paths are generated once, seeded,
hashed, and do not depend on the fold. No feature, sleeve, universe, model size or schedule is
altered (R7); accounting is 4 assets, sleeve C = SPY.

## 4. Controllers (A1a design, plus a pretraining stage)

Same four models, 35 inputs, equal 1/N sleeve anchor, residual wrapper with zero-initialized head,
lambda 0.5, seeds 0-4, annual expanding folds 2013-2026, 5 bp, CPU float64, one thread per worker,
RAM-maximized workers (25% headroom, 1 GiB reserve, cap 11). Per model and seed:

1. **Pretrain** (a single recipe, independent of the fold): the model's A1a-selected (lr, weight decay,
   epochs) from `configs/study2/protocol.yaml` (no new search; a proposal, open question O4). The
   loss is the equal-weight mean over the P paths of the frozen per-path allocation loss; each path is
   simulated **separately** (first row has no turnover; no drift or cost across path boundaries); one
   full-batch optimizer update per epoch over all P paths in fixed path order; the model seed is the
   A1a seed. The input normalizer is fitted on the pooled complete daily feature rows of all paths (each path's
warmup handled separately and excluded; sample SD, constant
   scale 1, inherited clipping). The checkpoint is saved exactly (state dict; optimizer state is
   discarded).
2. **Fine-tune** on the fold's real training data exactly as A1a: the same A1a settings, a **fresh
   optimizer**, a fresh normalizer fitted on that fold's real training rows only (inherited cutoff),
   initialized from the exact pretrained checkpoint. **Registered consequence:** the checkpoint's first
   layer meets differently scaled and clipped inputs than in pretraining (synthetic versus real
   normalization); the alternative of reusing the synthetic normalizer is open question O8.
3. Memory: the multi-path gradient is accumulated path by path (sequential backward, summed), so
   peak memory is that of one path; peak memory at the chosen P and the longest path is measured
   at the planned worker count in the scratch fold before any feasibility claim (S3-09).
4. Policies, ensembles (mean of five seeds' allocations), stitching and accounting are those of
   `aatc.study2` (A1a) unmodified.

Cached pretraining (once per model/seed) is equivalent to per-fold pretraining because the recipe has
no fold dependence; this is verified, not assumed: the cached state must be bit-identical to a
per-fold recomputation for the 2013 fold (acceptance test).

## 5. Estimands and inference

Metrics, the paired stationary bootstrap (block 8, 5000 draws, seed 12345; sensitivity 4 and 13), the
centred p-value and the Holm rule are the frozen Study 2 definitions.

- **Primary (2013-2026 main run; weaker evidence by section 1):** A2 Transformer 5-seed ensemble minus
  the A1a Transformer 5-seed ensemble, delta Sharpe and delta CEQ. It is a single pre-specified
  contrast, **outside the Holm family**: reported with its CI and unadjusted centred p.
- **Secondary Holm family `[auto]`:** 4 contrasts x 2 endpoints = 8 slots at alpha .05: (S1) A2
  Transformer minus the 1/N anchor; (S2) A2 Linear minus A1a Linear; (S3) A2 MLP minus A1a MLP; (S4) A2
  Linear-flat minus A1a Linear-flat. Unexecuted slots keep p = 1. The model ladder and passive
  benchmarks are descriptive.
- **Noise-control overfitting cost, A2 versus A1a (synthetic, not real paths):** the Study 2 matrix has
  the 20 pure-noise datasets for **Linear**; the comparison is the A2-minus-A1a difference in mean
  delta Sharpe with SE, descriptive. Extending noise controls to other models is open question O9.
- **Hard stop 4 (inherited, both endpoints):** any real research out-of-sample delta Sharpe > 0.5 versus
  the diagnostic static, or a placebo percentile > 99% on **either** Sharpe or CEQ, checked for every
  seed and every ensemble. The D-067 release does **not** authorize any Study 3 release; a Study 3
  release procedure (poisoning of every tripping fold, causal timing of every input, an attribution
  regression, release only by an explicit human decision with an exact label) is registered before the
  freeze.
- **Sealed confirmation (decisive):** the two primary estimands for A2 minus the A1a design on the first
  eligible sealed market, with its own two-endpoint Holm family; support requires positive estimates
  and adjusted p <= .05 on both, otherwise mixed/no support. An excluded or failing Transformer means
  no confirmation claim (section 6).

## 6. Controls, leakage guards and hard stops (before the freeze)

**Matched control matrix.** The Study 2 corrected controls (the 28-unit matrix of
`controls-A1a-D066`/`-selected`: overfit, last-day, sequence and the 20 Linear noise datasets, same
seeds, thresholds unchanged: 0.001 loss gain; +0.5 delta Sharpe positive control; sequence Transformer
beats last-day MLP; noise mean delta Sharpe <= +2 SE) rerun on the A2 path: pretrain on the gate
winner's synthetic paths, then fit the control dataset. The comparison baseline is the
**selected-settings run** (`controls-A1a-selected`, the source of -0.905), with the frozen data
seeds and model seed 0; the noise comparison reports the mean and SE of the 20 paired per-dataset
differences (A2 minus A1a). **Failure semantics (inherited, one rule):**
Linear or MLP failing an applicable control, or no surviving sequence model (including an excluded
Transformer), is hard stop 3 and ends the study with no retry; any other learned model failing an
applicable control is excluded and reported, never retried. An excluded Transformer therefore means no
primary and no confirmation claim for A2. The inherited aggregate requires every unit to pass; a
permitted exclusion (an optional model, for example Linear-flat) is recorded and its units are
removed from the aggregate, which then must pass over the admitted models (open question O10).

**Poisoning tests, split by cutoff** (each holds upstream artifacts fixed where a legitimate change
upstream exists):
- *Post-2010 changes* (alter or remove all data after 2010-12-31): with the generator recipe, seeds and
  the G-B/G-V choice held fixed, the G-B and G-V fitted parameters and the generated synthetic paths
  are bit-identical. The gate scores and the choice are **not** expected to be invariant to post-2010
  changes (they read 2011-2012).
- *Post-2012 changes* (all data after 2012-12-31): the full chain is bit-identical: gate scores and
  choice, synthetic paths, pretrained states per model/seed, the normalizers fitted on synthetic rows.
- *Post-fold-cutoff changes* (data after each fold's training end), with the pretrained checkpoint held
  fixed: the real fine-tune arrays, the real normalizer and the fine-tuned parameters are bit-identical.
  Also decision-time input checks (truncate after each decision) for every OOS decision.
- Trained-state tests for all four architectures, as in Study 2 (D-069).
- *Anchor and transfer tests:* at cold initialization every model reproduces the 1/N anchor exactly
  (zero head). After pretraining the policy need not reproduce it; the test is instead that the
  fine-tune initial state equals the saved checkpoint exactly (state dict equality), with a fresh
  optimizer, and that with pretraining switched off the whole path is byte-identical to the Study 2
  units.

**No fitted reuse.** No weights, normalizers or anchors from earlier studies enter any fit; imports are
limited to reviewed pure-definition modules (Study 2 AST/path guards). A1a results are read only by the
final isolated comparison reader.

**Hard stops (all AGENTS hard stops remain),** including: the controls above; hard stop 4 handling in
section 5; an estimated full run above 8 hours of one unattended run needs a human resolution (the
10-hour overnight target is a planning threshold, not authority; multi-session human-launched runs are
allowed); a result that looks too good to be true; a contradictory spec; three failed genuine fixes;
a failed generator fit or gate (section 2).

## 7. Sealed confirmation

- **Candidates, in order:** EWL, EWA, EWG. Acquisition is a human decision not executed in stage 1
  (O5): daily frames downloaded once, serialized and hashed in a sealed folder with counts and date
  ranges only; no values inspected; the Study 2 sealed-reader and receipt pattern (committed freeze,
  completed and released primary, explicit human unseal command, exclusive receipt). Candidates stay
  sealed through the released main run; **no partial unseal and no candidate data enter any generator.**
- **Eligibility rule (D-072 pattern, registered before any market is opened):** after the freeze and the
  released primary run, open the first candidate and run the **full inherited preflight** (schema,
  split, calendar coverage and the internal total-return integrity checks), recording only pass/fail
  and corporate-action evidence in ordered receipts, with no return or performance statistic. Select the
  first eligible market in the stated order; a failing market keeps its evidence, is never repaired or
  retried, and the next is opened; if all fail, confirmation is registered but not executable. Only
  eligibility and corporate-action evidence is published.
- **Design on the market:** K-type substitution of sleeve C only: the candidate ETF enters only the
  sleeve-C target and the realized accounting (one extra return column); the 35 inputs and sleeves A/B
  are unchanged. Both A2 (pretrain on 4-asset synthetic paths with sleeve C = SPY, then fine-tune on the
  5-asset real accounting) and the A1a design are fitted afresh on that market, Linear and Transformer,
  seeds 0-4. The controller architecture (35 inputs, 3 allocations) is the same in both stages, so the
  pretrained state transfers unchanged (O2).

## 8. Compute and launch

Generator training (G-V) on the RTX 3050: float32, deterministic algorithms, fixed seeds, isolated
environment as the Study 2 forecaster; G-B on CPU. Controllers, pretraining and fine-tuning: CPU float64,
one thread per worker, RAM-maximized workers, results independent of worker count. The Study 2
launcher pattern: `start`/`stop`/`resume`/`status`, atomic per-unit outputs, process-tree stop, exclusive
lock, sleep inhibition only while active, session timing and manifests (host, versions, seeds, hashes).
Real runs need an explicit human-launch flag; the agent does not launch.

## 9. Feasibility

See PLAN.md section 4 (scenario estimates with published formulas; none is a bound, none is chosen).

## 10. Reporting

Neutral language; every number labelled pre-registered or descriptive; every released A1a out-of-sample
figure carries the D-067 label; confirmation figures state the market and its eligibility record; the
design-after-results disclosure appears in every report. LLM use is logged in HANDOVER.

## 11. Not in this draft

No implementation, no fit, no download, no control or calibration run, no freeze, no launch.

## 12. Open questions for the human (decisions needed before implementation)

- **O1** Authorize implementation, or revise scope (hypothesis, generators, controls, deadline).
- **O2** Confirm the confirmation mapping (4-asset pretraining accounting, 5-asset fine-tune, candidate
  only in sleeve C). A partial unseal is not offered (it conflicts with keeping candidates sealed).
- **O3** Whether the quality gate needs an absolute threshold (the draft has only the relative rule) and
  whether G-B alone suffices if G-V is infeasible on 1,250 sessions.
- **O4** The synthetic budget P, the execution mode (pretrain once per model/seed versus per fold), the
  use of A1a-selected settings for pretraining, and all four models versus Linear and Transformer only.
- **O5** Authorize acquisition of the sealed EWL/EWA/EWG data (hashes, counts, date ranges only).
- **O6** The Holm-family composition and the primary's status (single unadjusted contrast with weaker
  evidence; decisive evidence only from the sealed market).
- **O7** The `[auto]` numeric proposals (bootstrap block 20, latent 12, the convolutional architecture,
  200 epochs, 500 gate paths of 504 sessions) are explicit review items.
- **O8** Pretraining/fine-tuning normalizer: fresh real-fold normalizer (the draft) versus reusing the
  synthetic normalizer.
- **O9** Whether to extend the pure-noise control beyond Linear.
- **O10** The exclusion rule for an optional model in the control aggregate (the inherited aggregate
  requires every unit to pass).
