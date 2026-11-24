# Codex review, Phase 4 (Study 3 stage-1 draft), two rounds

Reviewer: Codex (gpt-6.2-sol, effort high, read-only). Round 1: job task-mwtib144-i185ki, Codex session
01a20955-479f-7e32-94a7-3d856e442afd, on commit 4af0a9e. Round 2: job task-mwtij44k-f2gdnm, Codex
session 01a2095b-0960-7541-a6a9-975a599b1ea2, on the revised working tree. Outputs are verbatim.

## Round 1 (verbatim)

Verdict — FAIL

The branch meets the documentation-only boundary, but the draft needs revision before implementation. Two acceptance checks contradict the proposed design. The confirmation runtime also fails to reproduce from the stated assumptions.

1. CRITICAL — docs/study3/PROTOCOL.md:133–139 and docs/study3/PLAN.md:18  
   Poisoning all data after 2010 can legitimately change the 2011–2012 quality-gate winner and the real training inputs for later folds. The draft requires the resulting synthetic paths, pretrained states and fine-tuned states all to remain bit-identical. Split the tests by cutoff. Hold the generator recipe, choice and seeds fixed when checking fit and generation against post-2010 changes. Check the full gate and pretraining path against post-2012 changes. Hold the upstream artifacts fixed when poisoning after each fold’s training cutoff, and separately check decision-time inputs.

2. CRITICAL — docs/study3/PLAN.md:17 and docs/study3/PROTOCOL.md:84–97  
   The plan requires the trained policy to reproduce the 1/N anchor after pretraining. A1a’s zero head guarantees anchor equality at initialization, and pretraining is intended to learn a nonzero residual. Resetting the head would discard all learned parameters for Linear and Linear-flat. Test anchor equality at cold initialization and exact checkpoint transfer at fine-tune initialization, with a fresh optimizer.

3. MAJOR — docs/study3/PROTOCOL.md:37–47, 60–71  
   The VAE epoch count is both fixed at 200 and described as chosen from the training-loss curve. The gate leaves the real drawdown reference, aggregation order and zero-SD handling undefined. Scaling each generator by its own dispersion can also reward noisier draws. Fix the epoch rule, architecture, seeds, statistic definitions, common scaling and failure handling before either fit. State explicitly that both generators must be fitted and scored, and that only the gate winner supplies controller pretraining.

4. MAJOR — docs/study3/PROTOCOL.md:49–58, 75–80 and docs/study3/PLAN.md:13  
   A Gaussian decoder on simple returns can emit returns at or below −100%, yielding invalid prices and log features. The stated 252-session warmup also misses the 60-session sequence lookback after the rolling shadow features become complete. Sleeve A compares momentum with SHY, and the A1a feature matrix contains no IRX input. Specify a positive-price reconstruction, validate the usable weekly row count through the frozen pipeline, and correct the IRX description.

5. MAJOR — docs/study3/PROTOCOL.md:75–97 and docs/study3/PLAN.md:48–55  
   The draft does not specify how the A1a full-batch loss combines P independent paths. Concatenating them as a single chronological path would charge turnover across artificial boundaries. Define path weights, boundary resets, optimizer update count, seeds and path order. Using frozen A1a settings for pretraining is a feasible proposal with no new search. Switching to a fresh real-fold normalizer is causal if fitted only through the inherited cutoff, but it changes the checkpoint’s input scale and clipping. Register that transfer explicitly. Treat cached pretraining as equivalent to per-fold pretraining only after demonstrating identical states under the same recipe.

6. MAJOR — docs/study3/PROTOCOL.md:107–123, 127–146 and docs/study3/PLAN.md:19–20  
   The 28 inherited control units contain 20 noise datasets for Linear only, while the draft promises an A2-versus-A1a noise comparison for every model. The plan also says any failure stops, while the protocol permits exclusions. Freeze the matched control matrix and seeds, state which failures block or exclude, and specify how an excluded Transformer affects the primary and confirmation claims. Clarify whether the main primary pair receives Holm adjustment or is descriptive. Specify hard stop 4 for both Sharpe and CEQ placebo ranks, including individual seeds and ensembles, and make clear that the historical D-067 release does not authorize a Study 3 release.

7. MAJOR — docs/study3/PROTOCOL.md:150–168, 197–199  
   Four-asset pretraining can transfer to five-asset fine-tuning because the controller keeps the same 35 inputs and three outputs. The candidate ETF should enter only the sleeve-C target and realized accounting. The partial-unseal option conflicts with keeping candidates sealed through the released main run. Resolve that option before implementation. Pin eligibility to the full inherited preflight, including the internal total-return integrity checks, exact calendar coverage and the ordered receipt procedure. Publish eligibility and corporate-action evidence only.

8. MAJOR — docs/study3/PLAN.md:40–78 and HANDOVER.md:11–12  
   The A1a table reproduces under its stated model. For K, using its observed Linear and Transformer unit means, the stated 1.4× multiplier and the 0.551 wall-to-production-unit ratio gives **1.21 / 1.64 / 2.18 h once** and **2.61 / 8.64 / 16.17 h per fold** for P = 1 / 5 / 10. The draft gives 1.2 / 1.6 / 2.1 and 2.5 / 8.1 / 15.2 h. Using the A1a model means instead gives 1.22 / 1.67 / 2.24 and 2.69 / 9.04 / 16.98 h. Publish the formula and chosen inputs. Eight was the maximum worker count. The reported “serial” seconds sum unit elapsed times measured under varying concurrency. Also, 1,029 / 689.7 is 1.49×, so 1.4× is a rough assumption. Treat the projections as scenarios and include RAM sensitivity and independent first-fold work. Under the corrected model, per-fold P = 5 already crosses eight hours for confirmation. Study 3 needs its own authorization for that case.

9. MAJOR — docs/study3/PLAN.md:80–97, 101–104, 114–123  
   The first D-051 draft commit was 2026-11-22 at 18:05 CET and freeze commit `253abc4` followed on 2026-11-23 at 00:31 CET, about 6 h 26 min later. That history does not establish how long the new VAE, gate, controls and integration will take. The early schedule’s Sunday endpoint also conflicts with its “working days” wording. **No-go for implementation on the current draft.** A conditional go after the findings are resolved is reasonable for the once-per-model/seed P≈5 proposal. The controller-run estimates are about 1.49 h main and 2.74 h for both confirmation arms combined, using the K analog. Keep **Friday 2026-11-27** as the earliest planning estimate if authorized Tuesday 11-24, subject to pre-freeze gates and human availability through the Sunday 12-06 deadline. The historic CI half-widths are context. They do not establish a detection floor or make an inconclusive A2 outcome the most likely one.

10. MINOR — docs/study3/PROTOCOL.md:12–20, 183–185 and docs/study3/PLAN.md:40–46, 101–104  
    The exact D-067 wording appears in the disclosure, but the runtime and interval references do not carry it locally. Add **“hard stop 4 triggered; pre-registered leak checks passed; released under D-067”** to tables or passages using released A1a figures. Identify the Linear noise result separately as pre-freeze control evidence under D-068/D-069.

Verified OK

- `study3` is at `4af0a9e`, directly on `study2` at `d7945ed`. The diff adds three Study 3 documents and the requested top heading and entry in HANDOVER.md. No Study 1 or Study 2 file changed in this branch diff. No Study 3 freeze tag exists.
- The draft marks its choices `[auto]`, states the regularization hypothesis, discloses that Studies 1–2 informed the design, and preserves the distinction between sealed cross-market confirmation and future-time evidence. EWL, EWA and EWG acquisition is registered for a later stage. The draft makes no claim that acquisition, fitting, freezing or launch occurred.
- Recomputed from saved metadata. A1a has 294 production units, 8,829.333 summed unit seconds and 3,590.797 wall seconds, ratio 0.406689. K has 154 production units plus 11 references, 7,212.062 production unit seconds and 3,971.063 wall seconds, ratio 0.550614. A1a mean seconds per learned unit are Linear 13.400, MLP 9.782, Transformer 92.536 and Linear-flat 8.705. Main-run projections reproduce as 1.10 / 1.49 / 1.98 h once and 2.37 / 7.88 / 14.77 h per fold.
- Recomputed both D-068 and D-069 Linear noise summaries from the 20 saved units in each. Both give mean ΔSharpe −0.905042 and SE 0.138005. The draft also covers deterministic RTX 3050 float32 generator training, CPU float64 controllers, RAM-based workers and human-controlled launch and resume.

Could not verify

- The draft author’s separate final message was unavailable. I checked its required recommendation, runtime and freeze estimate in PLAN.md and HANDOVER.md.
- The branch diff verifies committed scope. It cannot establish host activity outside Git. Candidate eligibility, GPU determinism, effective RAM requirements, actual Study 3 runtime and the freeze date remain unverified. No files were modified.

Codex session ID: 01a20955-479f-7e32-94a7-3d856e442afd
Resume in Codex: codex resume 01a20955-479f-7e32-94a7-3d856e442afd

## Lead's response to round 1

No finding was disputed. All ten were accepted and the draft revised (D-079): poisoning tests split by
cutoff; anchor equality only at cold initialization, with exact checkpoint transfer and a fresh optimizer
at fine-tune initialization; fixed VAE epochs and a fully specified gate with a common scale; log-return
generation; derived path length; multi-path pretraining loss with per-path simulation; matched control
matrix and one failure rule; no partial-unseal route; corrected runtime scenarios with published formulas
(Codex's recomputation then agreed with every cell); corrected Study 2 chronology; IRX as an unused
constant; D-067 label and Linear-only noise attribution.

## Round 2 (verbatim)

Verdict — FAIL. The runtime arithmetic checks out, but the quality gate, synthetic price adapter, and matched controls still leave choices that could change the study outcome.

Round 1 findings

1. RESOLVED — PROTOCOL.md:150–161 separates generator-fit, gate/pretraining, fold-training, and decision-time poisoning at the correct cutoffs.
2. RESOLVED — PROTOCOL.md:162–166 requires exact anchor equality at cold initialization, exact checkpoint transfer with a fresh optimizer, and Study 2 byte equivalence with pretraining disabled.
3. PARTLY — PROTOCOL.md:34–64 fixes the architecture outline, 200 epochs, common bootstrap scale, and winner-only rule. The scoring recipe and failure handling still allow different implementations.
4. PARTLY — PROTOCOL.md:66–83 derives and validates path length through the frozen pipeline. A1a loads IRX but does not use its values for training, and walkforward.py:296 confirms the constant 1% fixture. The price formula and synthetic-control IRX claim need correction.
5. PARTLY — PROTOCOL.md:92–110 specifies separate simulations, boundary resets, one update per epoch, path order, model seeds, and a bitwise cache test. It leaves the synthetic normalizer’s input rows ambiguous.
6. PARTLY — PROTOCOL.md:117–148 keeps the primary outside Holm, applies hard stop 4 to both placebo endpoints for every seed and ensemble, and requires separate Study 3 release authorization. The matched control settings and exclusion handling remain ambiguous.
7. RESOLVED — PROTOCOL.md:180–197 rules out partial unsealing, requires full inherited preflight and ordered receipts, and limits candidate use to sleeve C and realized accounting. Eligibility reporting is limited to verdicts and corporate-action evidence.
8. RESOLVED — PLAN.md:40–70 matches all 12 table cells, the Study 2 RAM projections, and both P=5 confirmation totals.
9. PARTLY — Git confirms 73782ac at 18:05:35 CET on Nov 22 and 253abc4 at 00:31:29 CET on Nov 23. Calibration took 31.15 minutes. PLAN.md:95–103 calls Friday the earliest feasible freeze while showing Thursday in the range.
10. RESOLVED — PROTOCOL.md:18–21, 214–216 and PLAN.md:107–110 carry the exact D-067 label where released A1a performance figures are used.

New and remaining defects

- MAJOR — docs/study3/PROTOCOL.md:34–64, 172–176. The real gate window has 502 sessions, which gives 251 overlapping 252-return windows when the first return uses the preceding close. The draft states 253. It also leaves numeric gate and scale seeds, pathwise versus pooled aggregation for the first three statistics, and the real bootstrap path length unspecified. Record those choices, the statistic conventions, and VAE decoder padding and tail handling. State explicitly whether G-V failure falls back to G-B or stops the study. Sections 2 and 6 currently allow different readings.
- MAJOR — docs/study3/PROTOCOL.md:66–73. The cumulative product of simple returns can produce negative prices. Specify a positive starting close and `Close[t] = Close[t-1] * (1 + r[t])`, with finite positive prices checked by the adapter. State that A1a loads the IRX frame but does not use its values for training. The inherited synthetic controls compute Sharpe directly from net returns without IRX accrual, as shown in src/aatc/study2/workflow.py:398–401.
- MAJOR — docs/study3/PROTOCOL.md:124–148. The two cited Study 2 matrices share datasets and thresholds but use different optimizer settings and epoch budgets. The quoted −0.905 baseline comes from the selected-settings run. Bind the comparison to that run, keep the frozen data seeds and model seed 0, and specify the SE of the 20 paired differences. Also specify how a permitted Linear-flat exclusion passes the control stage. The inherited aggregate requires every unit to pass.
- MAJOR — docs/study3/PROTOCOL.md:77–102 and docs/study3/PLAN.md:11, 19–20. Controls require a fixed pretraining budget before freeze, while the protocol says P is fixed at freeze. Bind P and the full recipe before the first control fit and record the same values at freeze. Define synthetic normalizer inputs as complete daily feature rows, with each path’s warmup handled separately, to match the frozen convention.
- MAJOR — docs/study3/PLAN.md:48–82. The runtime formula scales CPU time but has no pretraining peak-memory measurement. A single full-batch update over P paths can reduce the viable worker count or exceed RAM, depending on how gradients are accumulated. Measure peak memory for the chosen P and longest path at the planned worker count before claiming overnight feasibility.
- MINOR — docs/study3/PLAN.md:95–103, 125–131 and HANDOVER.md:8–15. Call Friday the central estimate, reconcile the late authorization scenario with the stated review window, and remove the claim that a smaller effect “cannot be detected.” No A2-minus-A1a detection limit has been established. Update the handover reference to section 12 and O1–O9.

Runtime recomputation

From non-reference receipts, A1a had 294 units, 8,829.333 s summed and 3,590.797 s wall. K had 154 units, 7,212.062 s summed and 3,971.063 s wall, with 11 reference units excluded from the sum. The measured model-mean sums were 124.4235 s and 100.5424 s. With s = 1.49 and m = 1 or 14, the four columns below are main once, main per fold, K-like once, and K-like per fold.

P=1   1.10 h   2.46 h    1.22 h    2.71 h
P=5   1.52 h   8.33 h    1.68 h    9.12 h
P=10  2.04 h  15.66 h    2.25 h   17.14 h

The sensitivity bounds in PLAN.md:63–64 also hold. The D-066 projection is 1.37576 h at 10 GiB versus 1.97732 h at 5.17 GiB, a 1.437× ratio. Adding the measured 1.103 h K comparator gives P=5 confirmation totals of 2.779 h once and 10.226 h per fold before RAM sensitivity.

Scope and verification limits

The draft covers every Phase 4 element listed in the task file, including fold-level pretrain-then-fine-tune with the proposed cache equivalence test. `git diff study2 --stat` shows only the three Study 3 documents and HANDOVER.md. I found no Study 3 implementation or run artifacts. I modified no files, ran no training, used no network, and opened no sealed data.

I could not independently verify activity that left no artifact, GPU repeatability, cache equivalence, actual Study 3 runtime, or candidate eligibility. The prior review cited as docs/review/codex-phase4.md was absent from the checkout, so I used the ten findings supplied in the task file.

Codex session ID: 01a2095b-0960-7541-a6a9-975a599b1ea2
Resume in Codex: codex resume 01a2095b-0960-7541-a6a9-975a599b1ea2

## Lead's response to round 2

Round 1 items 1, 2, 7, 8, 10 were confirmed resolved. The remaining round-2 findings were accepted and
patched in the same revision without a third review round (the review limit was reached and the findings
are specification gaps of the same kind): gate window count (about 251 windows, recorded not assumed),
numeric seeds 3000-3499 and 3500, pathwise versus pooled conventions, decoder padding and tail handling,
G-V failure falls back to G-B while a G-B failure stops the study; positive-price formula
(Close[t] = Close[t-1] x (1 + r[t]) with Close[0] = 100 and an adapter check) and the IRX/Sharpe statement;
control baseline bound to the selected-settings run (model seed 0, paired SE over 20 datasets) and an
explicit exclusion rule (O10); P and the whole pretraining recipe bound before the first control fit;
normalizer inputs defined as complete daily feature rows with per-path warmup excluded; path-by-path
gradient accumulation and a memory measurement before any feasibility claim; central estimate wording,
the detection-limit sentence removed, section and open-question references corrected. A simpler design
is proposed in PLAN.md section 8 because the loop did not converge. The "absent" file Codex mentioned is
this document.
