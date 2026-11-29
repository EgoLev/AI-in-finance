> **Archived design - never executed; kept for the record.** See [docs/INDEX.md](../../INDEX.md). (Moved to `docs/archive/` in D-128.)

# Study 3 plan (stage 1 draft): tasks, runtime feasibility, timeline, recommendation

**DRAFT; nothing below is authorized or executed.** Companion to `docs/archive/study3/PROTOCOL.md`. Runtime
figures are scenario estimates from measured Study 2 timings with published formulas and stated
assumptions; none is a bound and none is a choice.

## 1. Proposed task list (each: plan, tests first where marked, acceptance, commit, HANDOVER)

| Id | Task | Acceptance (summary) |
|---|---|---|
| S3-00 | Human review of PROTOCOL.md; resolve O1-O9; record a `[human]` decision | Recorded decision |
| S3-01 | Sealed acquisition for EWL, EWA, EWG (hash/count/date only; Study 2 sealed pattern) | Manifest hashes; no values decoded; reader denies until unseal |
| S3-02 | Synthetic-path adapter (log-return generator output to Open/Close/Dividends frames, 5-session weeks, hashed); derive the path length from the frozen pipeline's warmup rules on a dummy path | Unchanged sleeve/feature/schedule code runs; hand tests (positive prices, Open = prior Close, weekly schedule, usable rows >= 1,029) |
| S3-03 | G-B (stationary block bootstrap), seeded | Hand tests; no datum after 2010-12-31 read |
| S3-04 | G-V (conv VAE, isolated CUDA 12.4 env, float32, 200 fixed epochs) | Two same-GPU fits bit-identical; shape and ELBO hand tests |
| S3-05 | Quality gate (four criteria, common scale, aggregate score) on 2011-2012; both generators scored and reported | Score reproducible; G-V used only if strictly lower; failure handling tested |
| S3-06 | Pretrain-then-fine-tune integration; multi-path loss with per-path simulation; atomic per-unit outputs; first-fold barrier | Cold init reproduces the 1/N anchor; fine-tune init equals the saved checkpoint exactly with a fresh optimizer; cached pretraining equals per-fold recomputation (2013) bit for bit; with pretraining off the path is byte-identical to Study 2 units |
| S3-07 | Poisoning tests split by cutoff (post-2010: generator parameters and paths; post-2012: gate, pretrained states; post-fold-cutoff: fine-tune states; decision-time inputs) | All bit-identical as specified in PROTOCOL section 6 |
| S3-08 | Matched control matrix on the A2 path (28 units) with A2-versus-A1a Linear noise report | Study 2 thresholds met; failure semantics of PROTOCOL section 6 |
| S3-09 | Registered release procedure for a hard-stop-4 trip; freeze (config, lock, tag `study3-freeze`); runtime measurement on one scratch fold | Estimate vs 10 h target recorded |
| S3-10 | Human launch of the A2 main run; completion receipt | Complete units, hashes, first-fold byte comparison |
| S3-11 | Eligibility-only opening of the first candidate (full inherited preflight, ordered receipts), then the sealed confirmation (A1a design and A2) | PROTOCOL section 7 |
| S3-12 | Registered evaluation, independent numpy recomputation, Codex review, RESULTS.md | As Study 2 Phase 1 |

## 2. What this draft does not do

No generator is fitted, no controller is trained, no market data is downloaded or read, no control or
calibration is run, nothing is frozen or launched. Study 1/2 files, results and tags are unchanged.

## 3. Reused components (no new engine)

Study 2 accounting binding (`aatc.study2.accounting`), policy fitting and walk (`aatc.study2.policy`,
`walk`), runner/supervisor and launcher pattern (`scripts/run_study2.ps1`, `study2_launch_K.py`),
sealed reader and receipts (`aatc.study2.seal`, `data`), control patterns (`aatc.study2.risk_control`),
the frozen evaluation functions (bootstrap, placebo, Holm), the isolated GPU environment
(`environments/study2-forecaster`). New code lives in new modules; frozen files are not edited.

## 4. Runtime feasibility (target <= 10 h per overnight run; options listed, none chosen)

**Measured inputs (this laptop, `LAPTOP-N7STKSEP`, at most 8 workers).** A1a: 294 production units,
8,829.3 s summed unit time, 3,590.8 s wall (ratio 0.4067). K (Linear + Transformer, EWC): 154 production
units (plus 11 independent first-fold reference units), 7,212.1 s summed unit time, 3,971.1 s wall (ratio
0.5506; the ratio includes the reference units and per-pool overheads). Mean unit seconds, A1a: Linear
13.40, MLP 9.78, Transformer 92.54, Linear-flat 8.71 (sum 124.42); K: Linear 15.81, Transformer 84.74
(sum 100.54). The summed unit times were measured under varying concurrency and are not clean serial
costs.

**Formula (assumption, stated).** Fitting cost is linear in training rows and epochs. Pretraining one
model/seed on P paths of about 1,029 usable rows costs P x s x u, where u is that model's mean A1a unit
time and s = 1.49 (the ratio of the longest fold, 1,029 rows, to the mean A1a fold training size, about
690 rows). Main run: wall = (8,829.3 + 5 seeds x 124.42 x m x P x s) x 0.4067 / 3,600 hours, with m = 1
if pretrained once per model/seed and m = 14 if per fold. K-like run: replace 8,829.3 by 7,212.1,
124.42 by 100.54 and 0.4067 by 0.5506. Not included (unmeasured): synthetic sleeve/feature computation,
generator fits (G-V on the GPU, expected minutes), controls and calibration, the independent first-fold
reference work for the main run, and RAM sensitivity.

| Paths P | Main run, once per model/seed | Main run, per fold | K-like (one market), once | K-like, per fold |
|---:|---:|---:|---:|---:|
| 1 | 1.10 h | 2.46 h | 1.22 h | 2.71 h |
| 5 | 1.52 h | 8.33 h | 1.68 h | 9.12 h |
| 10 | 2.04 h | **15.66 h** | 2.25 h | **17.14 h** |

(With s = 1.40 the table changes by at most 0.2 h for the once mode and by at most 1.0 h for per fold;
the same formula using the A1a model means in the K-like columns moves them by under 1 h.)

**RAM sensitivity.** Study 2's own projection was 1.38 h at 10 GiB free RAM and 1.98 h at 5.17 GiB free
(a factor 1.43) because the worker count falls with free RAM; multiply the wall times above by about 1.4
if other applications hold RAM. A confirmation market also needs the A1a design on the same market
(measured about 1.1 h), so one confirmation market is about 2.8 h (once, P = 5, 1.68 + 1.10) to 10.2 h
(per fold, P = 5, 9.12 + 1.10) before sensitivity.

**Against the 10 h target:** every once-mode configuration fits one overnight with wide margin; per fold
fits only for P of about 5 or fewer on the main run (8.3 h, leaving about 1.7 h for the unmeasured
items), crosses 8 h for the confirmation market already at P = 5, and is out of reach at P = 10. Anything
above 8 hours of one unattended run needs its own human authorization (hard stop 6 pattern, D-040/D-060).
**Options, listed without choosing:** (a) pretrain once per model/seed (the recipe has no fold
dependence; bit-equivalence to per fold is an acceptance test, not an assumption); (b) a smaller P;
(c) Linear and Transformer only for A2 on the main run (the primary needs only the Transformer; the
ladder needs Linear; MLP and Linear-flat feed secondary slots S3-S4); (d) fewer seeds (breaks the
matched A1a ensemble, not recommended); (e) split a run across two human-launched sessions (allowed);
(f) fewer pretraining epochs (a design change needing a pre-freeze decision). If the measured scratch
fold (S3-09) projects over 10 h, work stops and these options are listed, not chosen.

## 5. Timeline against the 2026-12-06 deadline (a Sunday)

Chronology evidence: the Study 2 stage-1 draft was first committed on 2026-11-22 at 18:05 CET
(`73782ac`) and the freeze-prerequisite commit `253abc4` followed on 2026-11-23 at 00:31 CET, about
6.5 hours later, with calibration (31 min) and controls running inside that span. That history does
**not** establish how long Study 3's new components (VAE, quality gate, pretraining integration, split
poisoning tests, a second sealed acquisition) will take; my estimate is **2 to 4 elapsed days (nights
and human latency included) from authorization to freeze**, an unvalidated planning figure.

| Milestone | If authorized Tue 2026-11-24 | If authorized Fri 2026-11-27 |
|---|---|---|
| Freeze (S3-09), planning estimate | Fri 2026-11-27 (range Thu 11-26 to Sun 11-29) | Tue 2026-12-01 (range Mon 11-30 to Thu 12-03) |
| Main run (once mode, P about 5: about 1.5-2.2 h) | night of the freeze | next night |
| Confirmation (unseal, eligibility, two runs, about 2.8-4 h) | the following 1-2 days | the following 1-2 days |
| Evaluation, independent check, Codex review, write-up | to about 12-03 | 12-03 to 12-05 (no slack) |
| Buffer to Sun 12-06 | about 3 days | about 1 day (not recommended) |

**Earliest feasible freeze, central planning estimate: Friday 2026-11-27 if authorized on Tuesday
2026-11-24 (range Thursday 11-26 to Sunday 11-29)**,
subject to all pre-freeze gates passing (control failures end the study) and human availability. After
about 2026-11-30 there is no safe margin for confirmation, evaluation and review before 2026-12-06.

## 6. Risks to flag

- **Power.** The registered A1a-based intervals are wide (half-width about 0.25 Sharpe for the A1a
  primary, about 0.28 for K, labelled as A1a *hard stop 4 triggered; pre-registered leak checks passed;
  released under D-067* where from A1a). They are context only: they do not set a detection floor for
  an A2-minus-A1a difference.
- **Generator realism.** About 1,250 sessions for a 240-dimensional VAE window is a small sample; G-B
  resamples the same five years including 2008, so pretraining is a prior toward that regime; 2011-2012
  is calmer than 2006-2010. A gate winner can still be unrealistic (no absolute bar, O3).
- **Design after results; weaker 2013-2026 evidence;** the sealed market decides.
- **Memory:** the runtime formula scales CPU time only; pretraining peak memory at the chosen P and
  path length is unmeasured, and the worker count may fall with it (S3-09 measures it).
- **Pretraining can interfere with controls:** a sequence-control failure after pretraining is hard stop
  3 (no retry) and would end the study.
- **Normalizer mismatch** between pretraining and fine-tuning (PROTOCOL section 4, O8).
- **Calendar:** weekend and holiday availability; the deadline is fixed.

## 7. Recommendation

**The draft is not ready to implement:** two Codex review rounds both returned FAIL on specification
gaps (round 1: two critical; round 2: gate and adapter details, control binding, memory), the second
round's fixes are applied but unreviewed (the two-round limit was reached; see section 9).
**Conditional go after the human resolves O1-O10** and the corrected acceptance criteria are reviewed. Conditions: (1)
authorization by about 2026-11-25 (latest credible 2026-11-27); (2) the reduced scope of options (a)
and (b): pretrain once per model/seed with P about 5, all four models in the main run (about 1.5 h,
about 2.2 h with limited RAM) and Linear plus Transformer on one sealed market (about 2.8 h before RAM
sensitivity); (3) acceptance that a regularization effect may be smaller than the study's resolution (no
A2-minus-A1a detection limit has been established) and that no result is presented as confirmation without the sealed market; (4) acceptance
of the stop rules (control or gate failure ends or narrows the study; no retries). **No-go** if
authorization comes after about 2026-11-27 or if a decisive result is required with the existing
evidence base.

## 8. Simpler approach proposed (the review loop did not converge)

Two review rounds each found more specification detail for the full design. A simpler design removes
most of that surface and still tests the hypothesis: (i) **G-B only** (drop G-V: a 240-dimensional
VAE on about 1,250 sessions is the weakest component, needs the GPU environment and the gate, and
open questions O3/O7 mostly concern it); (ii) pretrain **once** per model/seed with P about 5; (iii)
**one** confirmation market (first eligible of EWL, EWA, EWG) with Linear and Transformer; (iv) the
primary on the Transformer only, the other contrasts descriptive (no secondary Holm family); (v) the
noise-control comparison for Linear only. Estimated cost about 1.5 h (main) plus about 2.8 h
(confirmation), before RAM sensitivity. If the human prefers the full design, section 1-7 stand.

## 9. Review status

`docs/review/codex-phase4.md` records both Codex rounds verbatim. Further rounds were not run
(the global rule: after two review rounds that keep finding the same kind of defect, propose a simpler
approach instead of continuing).

## 10. Handover state

The branch `study3` carries documents only; stage 1 stops here pending the human review recorded at
the top of `HANDOVER.md`.
