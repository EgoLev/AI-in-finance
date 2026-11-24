# K corporate-action diagnosis and human D-072 eligibility sequence

1. Inspect the failed EWJ gate and raw corporate-action column only; do not retry EWJ.
2. Genuine EWJ split confirmed: 2016-11-07, ratio 0.25 (1-for-4 reverse split). Record the human
   D-072 decision before any EWU/EWC observation is decoded. Preserve the original failure,
   snapshot, freeze and EWJ unseal receipt; never modify checks or add split handling.
3. Open EWU under a new, explicit eligibility-only receipt after the freeze and released A1a.
   Run exactly the inherited pinned-launcher preflight once; record only pass/fail and any
   corporate-action evidence. Only if EWU fails, repeat for EWC. No performance statistics.
4. If a market passes, prepare its recorded explicit-ticker command through study2_launch_K.py
   without modifying frozen numerical source. If none passes, report K as registered but not
   executable. Never launch K, retry an ineligible market, alter data or weaken a check.
5. Tests/quality checks, documentation/HANDOVER, commit/push study2, stop.

Accepted: original EWJ split evidence and alias verified without retry; D-072 human record
preceded EWU/EWC decoding. EWU failed (2016-11-07, 0.5); EWC passed the unchanged pinned
preflight. Per-market opening/verdict evidence preserved; EWC's explicit launch plan has
154 production + 11 first-fold reference units. Only I/O/controller bindings added outside
frozen code, with actual ticker/source hashes in every unit. No K run or new performance
statistic. 312 fast tests, strict mypy and scoped Ruff pass; existing audit-only global Ruff
findings and fast-suite runtime over target are recorded. Commit/push and stop.
