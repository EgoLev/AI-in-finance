> **Archived design - never executed; kept for the record.** See [docs/INDEX.md](../../INDEX.md). (Moved to `docs/archive/` in D-128.)

# Study 3 decisions

Study 3 continues the repository-wide decision numbering (Study 2 ended at D-077).

**D-078 · 2026-11-23 · [auto] Study 3 stage 1: draft protocol and plan only.**
Under the human final-phase instruction, branch `study3` was created from `study2` (d7945ed) and
`docs/archive/study3/PROTOCOL.md` (DRAFT, not frozen) and `PLAN.md` were written. Nothing was implemented,
trained, downloaded, frozen or launched. Study 1, every frozen Study 2 file, result and tag are
unchanged. All numeric proposals are `[auto]` and listed as review items (PROTOCOL section 12). The
sealed acquisition of EWL, EWA and EWG, the eligibility rule (the D-072 pattern, first eligible in
that order) and the confirmation mapping are registered in the draft only and need a human decision
(O1, O2, O5). The runtime table uses the measured A1a and K timings with a stated cost model; no
option is chosen. The draft carries the design-after-results disclosure and the A1a label "hard
stop 4 triggered; pre-registered leak checks passed; released under D-067".

**D-079 · 2026-11-23 · [auto] Codex stage-1 review round 1 accepted; draft revised.**
The first read-only Codex review of the draft returned FAIL (two critical, seven major, one minor
finding; `docs/review/codex-phase4.md`). All were accepted: poisoning tests split by cutoff, anchor and
checkpoint-transfer tests replacing "reproduce the anchor after pretraining", a fully specified
quality gate with a common scale and fixed VAE epochs, log-return generation (positive prices), derived
warmup/path length, a multi-path pretraining loss with per-path simulation, a matched control matrix with
one failure rule, no partial-unseal route, corrected runtime scenarios with published formulas, the
Study 2 chronology, IRX handled as a constant unused by training, and labels. Open questions O8 and O9
were added. No implementation or data action was taken.
