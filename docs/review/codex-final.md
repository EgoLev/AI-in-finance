# Codex review, FINAL.md and README.md (final phase)

Reviewer: Codex (gpt-6.2-sol, effort high, read-only), job task-mwufx2g2-zbdtc9, Codex session
01a20cb2-b7ac-7333-83ff-f22dd2dab27b. Reviewed commit 65e8e47. Output below is verbatim.

## Codex output (verbatim)

PASS WITH FINDINGS

1. **MAJOR** — [README.md:18](<C:/_Programming/_GitHub/AI in finance/README.md:18>). A grader following the Study 2 reproduction notes from a fresh clone cannot rerun the evaluation scripts. They require gitignored A1a, K, and forecaster run files, and `evaluate.py` also reads the saved Study 1 run. Say that the committed tables and claims test suffice to check the reported numbers without retraining. State separately that rerunning the Study 2 evaluation requires the original run archives. [Study 2 evaluation inputs](<C:/_Programming/_GitHub/AI in finance/scripts/study2_eval/evaluate.py:533>)

2. **MAJOR** — [docs/FINAL.md:74](<C:/_Programming/_GitHub/AI in finance/docs/FINAL.md:74>), [docs/FINAL.md:137](<C:/_Programming/_GitHub/AI in finance/docs/FINAL.md:137>), and [docs/study2/RESULTS.md:111](<C:/_Programming/_GitHub/AI in finance/docs/study2/RESULTS.md:111>). The dirty-manifest disclosure says its scope is limited to the optional forecast result, but the post-hoc 2A portfolios consume those same saved forecasts. A grader could assume 2A is independent of that run. State that the provenance limitation covers the forecast scores and the forecast inputs to 2A. Study 1, A1a, and K did not use those forecasts. Report the matching source hashes and the unknown dirty paths as separate facts. [2A portfolio construction](<C:/_Programming/_GitHub/AI in finance/docs/study2/POSTHOC.md:26>)

3. **MAJOR** — [docs/FINAL.md:42](<C:/_Programming/_GitHub/AI in finance/docs/FINAL.md:42>). The blanket post-hoc label misclassifies the original non-neural weekday sensitivity and the 2022 case study. Both were specified in the frozen Study 1 protocol. Identify those as predefined robustness analyses and apply the post-hoc label to the v1.1 extensions and additional diagnostics. [Study 1 protocol](<C:/_Programming/_GitHub/AI in finance/docs/PROTOCOL.md:244>)

4. **MAJOR** — [docs/FINAL.md:141](<C:/_Programming/_GitHub/AI in finance/docs/FINAL.md:141>) and [docs/study2/RESULTS.md:117](<C:/_Programming/_GitHub/AI in finance/docs/study2/RESULTS.md:117>). The eight additions and one modification are correct for the `study2` branch. A grader diffing the presentation branch sees eleven additions and two modifications under `tests/study2`, because the later merge added three Study 4–5 tests and changed `test_feasibility_and_preservation.py`. Name the branch beside the count in `FINAL.md`. In RESULTS §2.1, clarify that two evaluation tests already existed outside `tests/study2` when the audit ran and were moved there later. [Test relocation record](<C:/_Programming/_GitHub/AI in finance/docs/study2/DECISIONS.md:5>)

5. **MAJOR** — [docs/study2/RESULTS.md:128](<C:/_Programming/_GitHub/AI in finance/docs/study2/RESULTS.md:128>) and [docs/FINAL.md:142](<C:/_Programming/_GitHub/AI in finance/docs/FINAL.md:142>). The reported six-test pass depends on the original checkout. A fresh clone contains the tracked EWJ unseal receipt, so the live test expects to reach the mocked decoder. The frozen reader first requires the gitignored primary-completion receipt at `results/study2/primary_complete.json`, so a fresh clone raises `SealedDataError` instead. Scope the reported pass to the original checkout and document that exact prerequisite. In `FINAL.md`, say that two assertions changed in one test. The live test observes the decoder outcome, while the unchanged synthetic tests exercise invalid proofs. [Live test](<C:/_Programming/_GitHub/AI in finance/tests/study2/test_seal.py:88>) · [Frozen receipt lookup](<C:/_Programming/_GitHub/AI in finance/src/aatc/study2/seal.py:89>)

6. **MINOR** — [docs/FINAL.md:111](<C:/_Programming/_GitHub/AI in finance/docs/FINAL.md:111>) and [docs/FINAL.md:115](<C:/_Programming/_GitHub/AI in finance/docs/FINAL.md:115>). The parenthetical “non-stationarity” treats changes in fitted weights as evidence of a changing data-generating process, although estimation error could also explain them. The phrase “any pre-registered test” can also be read to include the successful synthetic sequence control. Describe the weight changes as an observation and limit the no-detected-gain conclusion to the registered real-data allocation contrasts. Keep the explicit equivalence caveat. [Synthesis](<C:/_Programming/_GitHub/AI in finance/docs/synthesis.md:63>)

7. **MINOR** — [docs/FINAL.md:86](<C:/_Programming/_GitHub/AI in finance/docs/FINAL.md:86>) and [docs/FINAL.md:122](<C:/_Programming/_GitHub/AI in finance/docs/FINAL.md:122>). “Reproduced the registered evaluation results” can be read as covering every registered contrast or as independent human verification. Name the independently recomputed items explicitly: A1a primary, K, and the forecaster scores and tests. Correct the forecaster limitation cross-reference from §6 to §7 and state that human-team verification remains pending. [Recomputation scope](<C:/_Programming/_GitHub/AI in finance/docs/study2/RESULTS.md:255>) · [LLM-use disclosure](<C:/_Programming/_GitHub/AI in finance/docs/LLM_USE.md:190>)

8. **MINOR** — [docs/FINAL.md:149](<C:/_Programming/_GitHub/AI in finance/docs/FINAL.md:149>) and [README.md:14](<C:/_Programming/_GitHub/AI in finance/README.md:14>). The blanket claim of no downloads conflicts with Study 4’s recorded data acquisition. Study 5 also produced development-only simulator parameter estimates. Say that Studies 3–5 stopped at the draft and preparatory stage, with no study model training or performance evaluation, and that the latest revisions remain unreviewed after fixes. Add that review status to the README. Describe Study 5 as hedging a **short** call on an SPY-like underlying. [Study 4 data audit](<C:/_Programming/_GitHub/AI in finance/docs/study4/data-audit-macro.md:6>) · [Study 5 estimation audit](<C:/_Programming/_GitHub/AI in finance/docs/study5/data-audit-spy-vix.md:1>) · [Study 5 contract](<C:/_Programming/_GitHub/AI in finance/docs/study5/PROTOCOL.md:43>)

9. **MINOR** — [docs/FINAL.md:3](<C:/_Programming/_GitHub/AI in finance/docs/FINAL.md:3>) and [README.md:21](<C:/_Programming/_GitHub/AI in finance/README.md:21>). The claims test matches registered numeric tokens by line and occurrence count. I reversed the K Sharpe CI endpoints in memory and the coverage check still passed. Describe the command as checking registered numeric tokens against their sources. If the stronger assurance is intended, validate the endpoint, bound order, and units explicitly. For the Study 2 rows, also label CEQ as annualized in decimal units and label both K p-values as Holm-adjusted. [Claims test](<C:/_Programming/_GitHub/AI in finance/tests/integration/test_final_claims.py:135>)

All three claims tests passed. The reported effect directions and CI pairings matched the saved artifacts, and the A1a D-067 and K EWC/D-072 labels matched their sources. The review changed no files and used no training or network access.

Codex session ID: 01a20cb2-b7ac-7333-83ff-f22dd2dab27b
Resume in Codex: codex resume 01a20cb2-b7ac-7333-83ff-f22dd2dab27b


## Disposition (lead, 2026-11-24; one round, no second review)

All nine findings were accepted and fixed in the next commit: (1) README reproduction scope; (2) dirty-manifest
scope now covers forecast scores and post-hoc 2A; (3) predefined versus post-hoc split; (4) test counts per branch and
the relocation note; (5) seal-test pass scoped to the original checkout; (6) non-stationarity wording and the no-gain
conclusion limited to the registered real-data contrasts; (7) independent recomputation scope named, section reference
corrected; (8) Studies 3-5 wording, review status, "short call"; (9) claims-test description and CEQ/Holm labels.
The fixes themselves were not re-reviewed (one review round). Human-team verification of the LLM disclosure remains pending.
