# Codex review, Phase 2 (post-hoc 2A/2B and governance note)

Reviewer: Codex (gpt-6.2-sol, effort high, read-only), job task-mwthq87i-curzxy, Codex session
01a20946-78cd-7613-a492-4c58fd7e8e05. Reviewed commits 6ab146b..459841b. The output below is verbatim.
Task given to Codex: the Phase 2 goal, the committed pre-specification (D-076), the diff and new
documents, the key numbers with source artifacts, and the specific checks (plan adherence, leakage,
reproduction, labelling, governance fact-check, frozen-file integrity).

## Codex output (verbatim)

PASS WITH FINDINGS

1. MAJOR — docs/study2/POSTHOC.md:16,38,74–76 and results/study2/posthoc/. The report and standalone artifacts reuse A1a dates, returns, and benchmark paths without the required disclosure. The artifact labels identify the work as exploratory but omit the release status. Add “hard stop 4 triggered; pre-registered leak checks passed; released under D-067” wherever A1a-derived figures are presented. Give each report table a caption that retains the post-hoc, descriptive, and unadjusted context when read on its own.

2. MAJOR — docs/study2/POSTHOC.md:70–73. The Ledoit–Wolf allocation summary is incorrect. I rebuilt all 14 training folds and confirmed the saved weights. Sleeve C was positive in 2015, 2017, 2018, and 2020, reaching 0.00902 in 2018. Sleeve A ranged from 0.17084 to 0.25946 and B from 0.74054 to 0.82916. Inverse-volatility B reached 0.45430. Replace the reported ranges with the measured ranges and say that Ledoit–Wolf assigned zero to C in 10 of 14 folds.

3. MINOR — docs/study2/POSTHOC.md:35,45,48,50,98,100. Seven of 156 displayed numbers disagree with the full-precision artifacts at the printed precision. Correct these values directly from the JSON or CSV:
   - L35, LSTM CEQ, 0.088 → 0.087.
   - L45, EWMA vs SPY CEQ upper bound, −0.021 → −0.020.
   - L48, EWMA vs 60/40 CEQ upper bound, 0.017 → 0.016.
   - L50, LSTM vs 60/40 CEQ upper bound, 0.025 → 0.024.
   - L98, Ledoit–Wolf Sharpe lower bound, −0.481 → −0.480, and CEQ upper bound, 0.015 → 0.014.
   - L100, 1/N CEQ upper bound, 0.024 → 0.023.
   None changes a sign or whether an interval contains zero.

4. MINOR — scripts/study2_posthoc/robust_static.py:175–179,326–340,364–383 and docs/study2/DECISIONS.md:5–10. The largest-fold extrapolation is not a lower bound on total runtime. Applying the 1,029-row rate to every fold can overstate fit time, while assuming perfect scaling and excluding worker overhead can understate wall time. Post-fit RSS is a snapshot, so it does not establish peak worker memory. The saved 22.491-second measurement gives 5.47 hours at the largest-fold rate and 3.66 hours with row scaling, both at eight workers. Even the row-scaled estimate at the configured ceiling of 11 workers is 2.66 hours. The stop is supported. Describe the assumptions separately and correct the first-run attribution in D-077. Its reported 22.1 seconds gives 5.37 hours at eight workers, while about 6.1 hours implies seven.

5. MINOR — docs/study2/POSTHOC.md:113–117. The claim that both runs produced byte-identical outputs conflicts with the recorded rerun. The robust-static JSON embeds the measured fit duration, which the report says changed from 22.1 to 22.5 seconds. Both saved JSON files also record `dirty:true` at `82e1220`, with only the untracked post-hoc output directory listed. State the rerun provenance and limit any equality claim to the numerical outputs actually compared.

6. MINOR — docs/study2/POSTHOC.md:16–18,52–63,102–109. The saved schedule has 697 Friday decisions and 25 Thursday decisions. Describe it as the last trading close of the week through Friday. State that the HAC intervals include zero and give the annual alpha standard errors in percentage points. Describe the capped 10%-target rule as an application inspired by Moreira–Muir. Frame the changing fitted-static weights as an observed pattern that is consistent with estimation error. The comparison does not identify its cause.

7. MINOR — docs/governance/agentic-research.md:218–232,273,324–339,402–405. The attribution is stale. HANDOVER.md:23–25 credits Claude Code Opus/Sonnet sub-agents with the Phase 1 evaluation code and governance draft, Codex with review, and the lead with verification. The governance disclosure says the Study 2 session entries are all attributed to Codex, and the repository does not establish the asserted relationship between Claude and Codex/GPT model families. Update the roles from HANDOVER and the review record, and label the note as the Phase 2 governance write-up. Also qualify “before any Study 2 run” at L273 as before the production research launches. D-067 explicitly acknowledges the earlier real-data 2013 scratch run, which saved fits and timing without computing performance.

Verified OK

- D-076 and the plan precede the code and results in Git (`6ab146b → 32077b3 → 82e1220 → 459841b`). The code uses the planned forecasts, single weight rule, costs, anchors, and bootstrap settings. Michaud retains 500 resamples per fold. The saved result records `executed:false` and contains no Michaud weights, metrics, or partial results.
- All 722 decision dates matched the exact dated forecasts in their calendar-year units. I verified all 14 forecast-array hashes. The annual cold LSTM and HAR fits are bounded by the previous year end. At scoring, the LSTM input window ends at the decision close, EWMA is recursive through that close, and HAR explicitly slices through the decision. Realized outcomes do not enter the weight calculation. The A1a returns begin at the next execution open.
- The exact-date NumPy replay matched every saved managed weekly net return. HAR-RV reproduced Sharpe 0.700700, CEQ 0.077185, mean SPY weight 0.694801, cap share 0.027701, and turnover 0.159797. EWMA Sharpe was 0.685764. LSTM CEQ and cap share were 0.087465 and 0.398892. Annual alpha and beta were −0.533% and 0.5776 for EWMA, −0.432% and 0.5265 for HAR-RV, and −0.722% and 0.6444 for LSTM. All six HAC standard errors reproduced.
- I rebuilt the 14 training samples from primary data. Every selected row exits before the test year. The Michaud index generator is confined to those training rows and applies the same indices to Q and R. Study 1 allocations are read only for comparison after estimation. The Ledoit–Wolf formula matches the scaled-identity estimator: demeaned covariance with divisor n, target `tr(S)/p × I`, and shrinkage intensity `min(b²,d²)/d²` with the Frobenius normalization cancelling. An algebraically independent calculation matched all intensities within 1.8e−17. All 14 saved solutions satisfied the simplex optimality conditions.
- Ledoit–Wolf Sharpe and CEQ reproduced at 0.616102 and 0.054212. Inverse volatility reproduced at 0.732182 and 0.066650. The 1/N and fitted-static allocations and net paths matched both the A1a references and the corresponding Study 1 paths exactly. All nine contrasts at blocks 4, 8, and 13 reproduced within 3.4e−16. SPY led the four passive assets on Sharpe, CEQ, and terminal wealth over this sample.
- Governance fact-checks confirmed the Study 1 freeze date and hash, both test-first commits, the T06 stop and diagnostic, the v0.10 conditional retry, the v0.11 exclusions, T09’s 35.24-hour estimate, and all 560 T10 jobs. Study 2 checks confirmed the D-064 stop, D-066 withdrawal and HAR fallback, freeze SHAs, D-070 launcher chronology, A1a production source and session timestamps, ten gate trips, the 14-fold/140-state and 722-decision checks, the human release commit, the EWJ/EWU split dates and EWC eligibility under D-072, the 294/165/14 unit counts, and the 93-of-96 audit count. The note contains no realized Study 2 performance estimates and supplies no invented FINMA paragraphs, quotations, or course citations.
- `study2-freeze` resolves to `89cf82c` and `study2-results` to `0b8d396`. The requested frozen-scope diffs are empty, including the protocol and lock. Registered results and evaluation artifacts are unchanged since `study2-results`. Both relocated evaluation tests are byte-identical renames. The preservation test and the frozen Study 1 judges are unchanged. The earlier `test_seal.py` change predates Phase 2.

Could not verify

- I found no first-run Phase 2 artifacts to verify its timing, worker count, or numerical equality with the rerun. Git establishes the order of committed evidence. It cannot establish when any uncommitted computation occurred.
- I did not rerun static fitting, forecaster training, Michaud, or the test suite. I verified the saved forecast values and timing by replay, hash checks, and source inspection. I did not read sealed data, use the network, or modify files. External FINMA and course materials, including the paper comparison, were outside the repository-only review.

Codex session ID: 01a20946-78cd-7613-a492-4c58fd7e8e05
Resume in Codex: codex resume 01a20946-78cd-7613-a492-4c58fd7e8e05

## Lead's response (what changed, what was disputed)

No finding was disputed. Codex found no critical issue and verified the pre-specification order,
causality, reproduction, the Ledoit-Wolf formula and the frozen-file diffs.

1. MAJOR, A1a release label: accepted. POSTHOC.md now states that A1a-derived inputs carry the label
   "hard stop 4 triggered; pre-registered leak checks passed; released under D-067" and each table has
   its own post-hoc/descriptive/unadjusted caption. (The standalone JSON/CSV in results/study2/posthoc/
   keep their post-hoc labels; the release label for them is given in POSTHOC.md and in
   results/study2/evaluation/README.md. They are regenerated only if the human asks.)
2. MAJOR, Ledoit-Wolf weight ranges: accepted; they were stated wrongly (a summary of the first run's
   sample folds). Corrected from `fold_weights.csv`: A 0.171-0.259, B 0.741-0.829, C 0-0.009, C exactly
   zero in 10 of 14 folds; inverse volatility A 0.359-0.380, B 0.454-0.484, C 0.157-0.167.
3. MINOR, seven displayed numbers: accepted and corrected from the artifacts (LSTM CEQ 0.087; four CEQ
   upper bounds; Ledoit-Wolf Sharpe lower bound -0.480 and CEQ upper 0.014; 1/N CEQ upper 0.023). No
   sign or zero-inclusion changes.
4. MINOR, timing projection: accepted. POSTHOC.md and D-077 now describe the assumptions separately
   (largest-fold rate may overstate, perfect scaling and omitted overhead may understate, RSS snapshot),
   give both runs (22.1 s / 7 workers / 6.1 h; 22.5 s / 8 workers / 5.5 h; row-scaled 3.7 h; 2.7 h at 11
   workers) and call the projection an order-of-magnitude estimate. The `projection_note` text inside the
   committed robust_static.json is unchanged (it already says "perfect parallel scaling assumed").
5. MINOR, byte-identical claim: accepted. POSTHOC.md now says only that the CSV tables were
   byte-identical between first run and rerun, that the JSON differs in provenance/timing and was not
   compared field by field, and that the committed rerun records dirty:true because its own output
   directory was untracked (HEAD 82e1220).
6. MINOR, wording: accepted. Schedule described as the last trading close of the week (697 Fridays, 25
   Thursdays); alpha intervals stated to include zero with SE in percentage points; the 10%-target rule
   described as an application of the paper's idea, not a replication; the changing static weights
   described as an observed pattern consistent with estimation error that the comparison does not identify.
7. MINOR, governance attribution and the "before any Study 2 run" claim: accepted. Roles updated (Claude
   Code lead and sub-agents, Codex read-only review), the unsupported "related model families" assertion
   removed, the note labelled as the Phase 2 governance write-up, and D-067's acceptance qualified as
   "before the production research launches" with the 2013 scratch disclosed.
