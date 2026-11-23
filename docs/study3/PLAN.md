# Study 3 plan (stage 1 draft): tasks, runtime feasibility, timeline, recommendation

**DRAFT; nothing below is authorized or executed.** Companion to `docs/study3/PROTOCOL.md`.
Estimates come from measured Study 2 timings (A1a, K, forecaster) and carry the stated assumptions;
anything unmeasured is marked as such.

## 1. Proposed task list (each: plan, tests first where marked, acceptance, commit, HANDOVER)

| Id | Task | Acceptance (summary) |
|---|---|---|
| S3-00 | Human review of PROTOCOL.md; resolve open questions O1-O7; freeze scope in a `[human]` decision | Recorded decision |
| S3-01 | Sealed acquisition for EWL, EWA, EWG (hash/count/date only; Study 2 sealed pattern) | Manifest hashes; no values decoded; reader denies until unseal |
| S3-02 | Synthetic-path adapter: generator output to Open/Close/Dividends/IRX frames, 5-session weeks, hashed | Unchanged sleeve/feature/schedule code runs; hand tests (Open = prior Close, weekly schedule) |
| S3-03 | G-B (stationary block bootstrap) with seeded determinism | Hand tests; no data after 2010-12-31 read |
| S3-04 | G-V (conv VAE, isolated CUDA 12.4 env, float32) | Two same-GPU fits bit-identical; hand test of shapes and ELBO |
| S3-05 | Quality gate (four criteria, aggregate score) on 2011-2012, report both generators | Score reproducible; G-V used only if strictly better |
| S3-06 | Pretrain-then-fine-tune integration in the A1a controller path; per-unit atomic outputs; first-fold barrier | At init and after pretrain the residual wrapper still reproduces the anchor (tested); A1a path unchanged when pretraining is off (byte-identical to Study 2 units) |
| S3-07 | Future poisoning including the generator; trained-state poisoning for pretrained and fine-tuned states | All bit-identical |
| S3-08 | Inherited controls on the A2 path (28 units) + noise-control overfitting cost report A2 vs A1a | Study 2 thresholds met; any failure is a hard stop |
| S3-09 | Freeze (config, lock, tag `study3-freeze`) and runtime measurement on one scratch fold | Estimate vs 10 h target recorded |
| S3-10 | Human launch (A2 main run), then released-primary receipt | Complete units, hashes, first-fold byte comparison |
| S3-11 | Eligibility-only opening of the first candidate market, sealed confirmation run (A1a design and A2 design) | Per section 7 of PROTOCOL.md |
| S3-12 | Registered evaluation, independent numpy recomputation, Codex review, RESULTS.md | As Study 2 Phase 1 |

## 2. What this draft does not do

No generator is fitted, no controller is trained, no market data is downloaded or read, no control or
calibration is run, nothing is frozen or launched. Study 1/2 files, results and tags are unchanged.

## 3. Reused components (no new engine)

Study 2 accounting binding (`aatc.study2.accounting`), policy fitting and walk (`aatc.study2.policy`,
`walk`), runner/supervisor and launcher pattern (`scripts/run_study2.ps1`, `study2_launch_K.py`),
sealed reader and receipts (`aatc.study2.seal`, `data`), control suite (`aatc.study2.risk_control`
patterns), the frozen evaluation functions (bootstrap, placebo, Holm), the isolated GPU environment
(`environments/study2-forecaster`). New code lives in new modules; frozen files are not edited.

## 4. Runtime feasibility (target <= 10 h per overnight run; options listed, none chosen)

Measured Study 2 timings (this laptop, `LAPTOP-N7STKSEP`, 8 workers):

| Run | Units (production) | Serial unit seconds | Wall | Wall / serial |
|---|---:|---:|---:|---:|
| A1a (4 models, seeds 0-4, 14 folds) | 294 | 8,829 | 3,590.8 s (1.00 h) | 0.407 |
| K (Linear + Transformer, EWC) | 154 (+11 reference) | 7,212 | 3,971.1 s (1.10 h) | 0.551 |
| Mean seconds per unit (A1a, over folds): Linear 13.4, MLP 9.8, Transformer 92.5, Linear-flat 8.7 | | | | |

**Cost model (assumption, stated):** fitting cost is linear in training rows and epochs. One
synthetic path of about 1,000 weekly decisions costs about 1.4 times the mean A1a unit (mean fold
about 700 rows), with the A1a-selected epochs. Pretraining adds, per path, 5 seeds x the sum of the
four model unit means (124.4 s) x 1.4 = 871 s serial if done **once** per model/seed, or x 14 folds
= 12,194 s serial if done **per fold**. Fine-tuning equals one A1a run. Wall time uses the
measured A1a ratio 0.407 (main run) or K ratio 0.551 (K-like run). Not included, unmeasured:
synthetic feature/sleeve computation per path, generator fits (G-V on the GPU: expected minutes,
unmeasured), the control and calibration runs, RAM contention with other work.

Main run (4 models, seeds 0-4, 14 folds), estimated wall hours:

| Synthetic paths P | Pretrain once per model/seed | Pretrain per fold |
|---:|---:|---:|
| 1 | 1.1 | 2.4 |
| 5 | 1.5 | 7.9 |
| 10 | 2.0 | **14.8 (over 10 h)** |

K-like confirmation run (Linear + Transformer, seeds 0-4, one market): once 1.2 / 1.6 / 2.1 h and
per fold 2.5 / 8.1 / **15.2 h** for P = 1 / 5 / 10. The confirmation needs the A1a design on the
same market as well (about 1.1 h, measured), so a confirmation market costs about 2.3-3.2 h in the
"once" mode.

**Result against the 10 h target:** every "once" configuration fits one overnight; "per fold" fits
only for P <= 5 on the main run (7.9 h, with no margin for the unmeasured items) and not for P = 10.
**Options, listed without choosing:** (a) pretrain once per model/seed (the synthetic data do not
depend on the fold; equivalent in information, 14x cheaper); (b) a smaller P; (c) Linear and
Transformer only for A2 (the primary and confirmation need only the Transformer, the ladder needs
Linear); (d) fewer seeds (changes the A1a-matched ensemble, so not recommended); (e) split the run
across two human-launched sessions (allowed, as in Study 2); (f) fewer pretraining epochs
(a design change that needs a pre-freeze decision, and a possible calibration). If the measured
scratch fold (S3-09) projects over 10 h, the plan stops and lists these options, not a choice.

## 5. Timeline against the 2026-12-06 deadline (a Sunday)

Basis: Study 2 stage 1 started 2026-11-22 and the frozen controls, calibration and freeze commit
followed on 2026-11-23 (D-051 to freeze), with human-supplied launch preparation; Study 3 adds
generators, a quality gate, a pretraining integration and a second sealed acquisition, so I estimate
**2-4 agent working days from authorization to freeze**, plus human latency.

| Milestone | If authorized Tue 2026-11-24 | If authorized Fri 2026-11-27 |
|---|---|---|
| Freeze (S3-09), earliest realistic | Fri 2026-11-27 (range Thu 11-26 to Sun 11-29) | Tue 2026-12-01 (range Mon 11-30 to Thu 12-03) |
| Main run launched and finished | night 11-27/28 (1.5-8 h) | night 12-01/02 |
| Confirmation (unseal, eligibility, two runs) | 11-28 to 11-30 | 12-02 to 12-03 |
| Evaluation, independent check, review, write-up | 11-30 to 12-03 | 12-03 to 12-05 (no slack) |
| Buffer to 12-06 | about 3 days | about 1 day (not recommended) |

Earliest feasible freeze: **about 2026-11-27 if the human authorizes on 2026-11-24** (any freeze
after about 2026-11-30 leaves no safe margin for confirmation, evaluation and the Codex review
before 2026-12-06).

## 6. Risks to flag

- **Statistical power.** The A1a registered intervals have half-widths of about 0.25 Sharpe (K about
  0.28). A regularization effect smaller than that cannot be detected by one 722-week run or one
  sealed market, so the most likely honest outcome is "inconclusive"; the human should accept that
  before authorizing.
- **Generator realism.** About 1,250 sessions for a VAE with 240-dimensional windows is a small sample;
  G-B resamples the same five years including 2008, so pretraining is a prior toward that regime, which
  is a regularizer only if the regime resembles later data. 2011-2012 is calmer than 2006-2010.
- **Design after results; weaker 2013-2026 evidence** (PROTOCOL section 1); the sealed market decides.
- **Confirmation mapping** (open question O2) and the absence of an absolute quality bar (O3).
- **Hard stops can end the study early:** a sequence-control failure after pretraining (market-like
  synthetic data might impair learning the control's sequence signal) is a hard stop 3, not a retry.
- **Calendar:** weekend/holiday human availability; the deadline is fixed.

## 7. Recommendation

**Conditional go**, to be decided by the human on the open questions. Conditions: (1) authorization by
about 2026-11-25 (the latest that keeps the 12-06 deadline credible is 2026-11-27); (2) the reduced
scope in options (a) and (b): pretrain once per model/seed with P about 5, all four models in the
main run and Linear plus Transformer on one sealed market; (3) acceptance that the outcome is likely
inconclusive and that no result will be presented as confirmation without the sealed market; (4)
acceptance of the explicit stop rules (control failure or quality-gate failure ends or narrows the
study; no retries). **No-go** if the human wants a decisive result with the existing evidence base, or
if authorization comes after about 2026-11-27.

## 8. Handover state

The branch `study3` carries only documents; stage 1 stops here pending the human review recorded
at the top of `HANDOVER.md`.
