> **Archived design - never executed; kept for the record.** See [docs/INDEX.md](../../INDEX.md). (Moved to `docs/archive/` in D-128.)

# Studies 4 and 5 decisions

Continues the repository-wide decision numbering (Study 3 used D-078 and D-079, on branch `study3`).
Branch `study45` was created from `study2` after the `*.pem` ignore commit; Study 3 files are not present
on this branch and are not edited.

**D-080 · 2026-11-23 · Accepted · [human] Studies 4 and 5, stage 1 only.**
The human opened Studies 4 (cross-sectional allocation across the 49 Fama-French industries,
Gu-Kelly-Xiu style) and 5 (deep hedging of a short call, Buehler et al. 2019) as extensions of the
project question "does deep learning improve portfolio decisions versus simple rules?", chosen because
they meet the conditions the course names for deep learning (plentiful or simulable data). Stage 1 is
protocol drafts (not frozen), data acquisition and audits, runtime feasibility and Codex reviews; **no
model is trained**. Network acquisition of the named public sources (Kenneth French library, Amit
Goyal's predictor workbook, FRED if needed) is authorized; failed downloads follow hard stop 5 (three
attempts with backoff). Studies 1-3 files, results and tags are unchanged. The complete human
instruction, with the five additions below, is preserved in `docs/archive/study45/human-instruction.md`.

**D-081 · 2026-11-23 · Accepted · [human] Additions before execution.**
(1) Study 4 adds the naive industry-momentum rule (sort on momentum 12-2 only, same long-short and
long-only rules, no learning) as a pre-declared simple baseline; the primary success criterion is
unchanged, and RESULTS must also state whether the conditional autoencoder beats the naive rule as a
registered secondary contrast in the Holm family. (2) Study 4 pre-registers reporting by subperiod
1990-1999 and 2000-end of data, in addition to decades (publication of industry momentum:
Moskowitz and Grinblatt 1999; McLean and Pontiff 2016). (3) Study 5 positive control: the network CVaR
must not be worse than the Black-Scholes delta CVaR by more than 2% (better is allowed because of
discrete hedging), plus the hedge-ratio tolerance. (4) Study 4 sealed confirmation: if no international
industry portfolios exist, list the alternatives, including "no sealed universe; the untouched 1990+
test period is the decisive test, since the design is not informed by test data", and do not choose.
(5) Git and push: add `*.pem` to `.gitignore` on `study2` first, merge `study2` into `study3` and
`study45` with no other change, and push all three with `push.py`, including the `study2-results`
tag; never merge study3 or study45 into study2.

**D-082 · 2026-11-23 · [auto] Git sequence executed; tag pushing limitation.**
`*.pem` was added on `study2` (commit 0cd0e57), `study45` was created from it, and `study2` was merged
into `study3` (merge commit 56ae0a6, a one-line `.gitignore` change only). `push.py` pushes only the
current branch reference (`git push origin <ref>:<ref>` with `push.default=nothing`) and cannot push
tags; the `study2-results` tag therefore cannot be pushed through the only permitted route and is left
for the human (recorded in HANDOVER with the exact command).

**D-083 · 2026-11-23 · [auto] Test and code locations.**
The Study 2 preservation test requires everything under `tests/` outside `tests/study2` to equal v1.1,
so all new tests live in `tests/study2/test_s45_*.py` (offline, synthetic inputs, `tmp_path`, marker
`unit`). New code is under `scripts/study45_data/` and new modules; frozen `src/` is not edited.

**D-085 · 2026-11-23 · [auto] Preservation test path list.**
Study 5 writes its parameter estimates to `results/study5/`, which the Study 1 preservation test
(`git diff v1.1 -- results`) would flag. One pathspec, `:!results/study5`, was added to that test's list
(as `results/study2` already is); every Study 1 path stays guarded, and no Study 1-3 result is touched.

**D-084 · 2026-11-23 · [auto] Study 5 objective fixed now: CVaR 95%.**
The human instruction delegated the choice between CVaR 95% and entropic risk. The draft selects
CVaR 95% of the hedged loss, using the Rockafellar-Uryasev form with a learned threshold. Entropic
risk is the rejected alternative. The design has one objective and fixes the confidence level.

**D-086 · 2026-11-24 · [auto] All frozen classical rules in primary Heston slots (O2).**
Require the ensemble to beat each rule at each positive cost. Take the maximum of the three
paired p-values within each slot, then apply Holm-3 over the slots. Require negative contrasts
and CIs below zero. Retain the validation winner for each separate GBM secondary slot. This
prevents a primary success when a registered classical rule prevails (review finding 1).

**D-087 · 2026-11-24 · [auto] Real timing and samples (O5, O15).**
Use the latest VIX available at SPY-close inception, and guard the later 16:15 ET hedge reads
separately. The trade and its gains start at the next open. Each ensemble uses its own frozen
validation winner in the real contrast and screen. Label 116 non-overlapping and 3,459 overlapping
options separately, with the iid independence assumption stated for the first (findings 2, 12).

**D-088 · 2026-11-24 · [auto] Runtime overrun handling (O3).**
Register 60 configurations, the 200-epoch cap and ten seeds before freeze. If the measured
central projection exceeds 72 h, stop and report. Further execution requires explicit human
authorization for more sessions with the frozen design (finding 3).

**D-089 · 2026-11-24 · [auto] Purpose-scoped evaluation receipts (O16).**
Require a verified receipt before every evaluation entry point, including generators, loaders,
scorers, bootstrap and resume. Bind executable source, estimation and snapshot hashes and the
exact admitted inventory. Use a separate control receipt before model freeze. Public parquet
access is gated in software. Byte-level hashes leave observations undecoded (finding 4).

**D-090 · 2026-11-24 · [auto] Independent payoff and guarded release (O9, O17).**
Use separate reproducible shocks and pass the payoff explicitly into the shared kernel. The
zero-mean gain argument conditions on volatility and the payoff path. A position-cap failure can
reflect undertraining. Required-control failures block release. Bind exact artifacts and labels
to each later hold and flag, and flag absolute improvement when the 50% screen's comparator has
non-positive CVaR (findings 5, 6).

**D-091 · 2026-11-24 · [auto] Heston numerics and coupled sensitivity (O4).**
Use fixed transformed 512-node Gauss-Legendre pricing and analytic integral Greeks. Clip the
descriptive oracle position to the common bounds. Couple the validation refinements by summing
fine-grid shocks into coarse ones. Pin non-GBM and Feller-violating reference cases (finding 9).

**D-092 · 2026-11-24 · [auto] Selection, exact fees and premium units (O18).**
Specify float32 checkpoint scoring and float64 classical selection, both with exact fees. Fix a
classical tie order. Stop for an empty eligible search per simulator or an incomplete ten-seed
ensemble, including no-signal. Credit the real premium as normalised and divide dollar cash flows
by strike, with a non-unit-strike fixture (findings 7, 8).

**D-093 · 2026-11-24 · [auto] Provenance and full precision (O14).**
European exercise, zero rates and zero simulated dividends are draft choices, as is CVaR under
D-084. Load estimated constants at full precision from the saved estimation artifact, including
bootstrap-derived H4 bounds. Rounded protocol tables are display values (finding 13).

**D-094 · 2026-11-24 · [auto] Evaluation inventory and acceptance checks (O19).**
Use the same registered unit definitions for the runtime and receipt inventories. Count 12
contrasts in six Holm slots, the 15-value WW maximum, and standalone seed passes. Measure CPU
bootstrap throughput separately under its own RAM worker plan. Name acceptance checks by rule,
including every simulated timing cutoff and a leaky canary (findings 10, 11).

Revision 1 LLM disclosure. Codex / GPT-6 revised the three draft documents, checked the
arithmetic and independent pricing references, and inspected the document diffs. Stage 1
leaves the implementation, tests and runtime pilot for approval.

**D-095 · 2026-11-24 · [human] Project frozen for presentation.** No training, evaluation runs,
downloads or other compute on this laptop; only fast unit tests, lint and type checks (seconds).
Ongoing stage work stopped after saving what was written. Studies 3 (A2), 4 and 5 are recorded as
"registered design drafts, not executed (human decision, project frozen)"; their protocols and
plans stay unchanged as future work and their open questions are not answered. Integrity items
resolved without new runs: forecaster manifest `dirty:true` recorded as a known limitation, and
`tests/study2` post-freeze changes diffed against `study2-freeze` (result in
`docs/study2/RESULTS.md` section 2.1). Deliverables: `docs/FINAL.md` with a claims test, README
pointers, Codex review `docs/review/codex-final.md`, branch `final`, tag `v2.0`.
