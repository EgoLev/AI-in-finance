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
instruction, with the five additions below, is preserved in `docs/study45/human-instruction.md`.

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
The hedger minimizes the 95% conditional value-at-risk of the hedged loss (Rockafellar-Uryasev form with a
learned threshold). The alternative, entropic risk, is not run (recorded as the rejected option) to
keep a single pre-declared objective; a sensitivity to another confidence level is not registered.
