# Codex review, Phase 1 (Study 2 registered evaluation)

Reviewer: Codex (gpt-6.2-sol, effort high, read-only), job task-mwtgfula-ypw3zf, Codex session
01a20925-77b0-74b2-b7c7-8d71a2fe9f0f. Reviewed commit be920bb. The output below is verbatim.
Task statement given to Codex: the Phase 1 goal, the diff, the new documents, the key numbers with
source artifacts, and a specific request to check the Holm-26 / p=1 padding / K support-rule mapping.

## Codex output (verbatim)

FAIL

1. CRITICAL — docs/study2/RESULTS.md:77 claims the forecaster DONE hash passed the integrity audit. scripts/study2_eval/integrity.py:688 checks the receipt’s status and contents, but never compares its SHA-256 to an expected digest. I matched the file to the digest recorded during Phase 1 and independently reproduced all 12 tests. I found no earlier run-time digest in the manifest or session receipt. Correct the audit claim and identify when the digest was first recorded.

2. CRITICAL — docs/study2/RESULTS.md:134 and :190 contain two research values that do not reproduce at the displayed precision. The matched Study 1 Transformer Sharpe is 0.6654994899447679, which rounds to 0.665. The A1a Transformer exact-vertex share is 0.21745152354570638, which rounds to 0.217. I confirmed both against the tables and saved arrays. Correct the displayed values. Neither correction changes an inferential result.

3. MAJOR — docs/study2/RESULTS.md:75–86 misstates the integrity counts and the scope of one failure. integrity.json records 39/39 checks for A1a and 31/31 for K, versus the reported 38/38 and 30/30. The broad tests/study2 failure includes all four additions and the modification. The narrower failure counts the modification again. Report 93/96 checks passed overall and explain the overlap. The forecaster dirty flag is disclosed accurately. Its 20 recorded source hashes match the freeze and the current files.

4. MAJOR — docs/study2/RESULTS.md:227 says all three scripts refuse to overwrite existing artifacts. scripts/study2_eval/integrity.py:866 writes directly to the output path and has no overwrite guard. The documented command would replace the committed audit. Add a guard or document reproduction with a separate output path.

5. MAJOR — docs/study2/RESULTS.md:6 and scripts/study2_eval/evaluate.py:281 overstate registration. The report’s blanket claim covers the post-freeze D-071 HAC convention and supplementary contrasts such as SPY minus the A1a anchor. The CSV also gives descriptive block-8 rows `role=registered`, including the 10-seed reference and passive comparisons. Holm membership is correct. Limit the registration claim to the specified analyses and distinguish the block-8 convention from each contrast’s inferential status.

6. MAJOR — docs/study2/RESULTS.md:19 and :223 should state the evidentiary limits more precisely. The design-after-Study-1 disclosure is present, but it omits the frozen protocol’s designation of K as the decisive confirmation. “Statistically indistinguishable” also implies more than the reported tests establish. Restore K’s role and say the contrasts did not reach significance and their intervals included zero.

7. MINOR — docs/study2/RESULTS.md:45 labels the section 6 excerpt verbatim, but the frozen text uses en dashes and arrow glyphs where the report uses hyphens and `->`. The D-066, D-068 and historical section 9 excerpts match after line wrapping. Copy section 6 directly from the frozen file and mark the omission explicitly.

8. MINOR — HANDOVER.md:6, results/study2/evaluation/independent_check.json:57 and :476, and standalone CSVs omit the full release or substitution labels. RESULTS.md section 0 covers its report globally. Carry the same labels into independently circulated summaries and tables.

9. MINOR — docs/study2/DECISIONS.md:18 says `study2-results` marks the commit, but `git tag --list study2-results` returned nothing. Record the tag’s actual status.

Verified OK

- Holm-26 has exactly two live endpoints in slot 2, with p=1 in the other 24. D-066, D-068 and frozen section 6 support the mapping. The ladder, passive comparisons and 10-seed reference do not reuse withdrawn slots. The matched five-seed comparison reproduced ΔSharpe +0.00356054 and ΔCEQ −0.00362253, with raw p=0.96541 and 0.75405 and both Holm p=1.
- A1a — hard stop 4 triggered; pre-registered leak checks passed; released under D-067. The saved paths reproduced ΔSharpe −0.13131475 and ΔCEQ +0.01880742, block-8 CIs [−0.37345, 0.12148] and [−0.017716, 0.052004], and centred p=0.30254 and 0.29674. Blocks 4 and 13 and all ten suspicious placebo entries also reproduced.
- K — sleeve C=EWC under D-072. The Transformer’s Holm-2 family reproduced ΔSharpe −0.28233555 and ΔCEQ −0.01933623, raw p=0.04799 and 0.33453, and adjusted p=0.09598 and 0.33453. Scores, primary CIs and placebo ranks matched DONE. D-066 and the frozen config support applying the positivity rule to the single market as a disclosed interpretation. The literal historical three-market criterion would also yield no support because both observed estimates are negative. K’s DONE and summary were byte-identical, with no suspicious gate reason or BLOCKED file. The required first-fold receipt records a pass.
- Checked 200 printed numeric cells against the artifacts, including the section 8 diagnostics and the 2022 case. The two discrepancies are listed above. All 12 forecaster Holm tests reproduced within 2.43e−17. All 294 A1a, 165 K and 14 forecaster unit hashes matched their unit receipts. All 21 A1a and 11 K first-fold array pairs matched byte for byte.
- evaluate.py uses the frozen bootstrap, estimands, placebo, Holm and DM functions. The independent implementation imports nothing from `aatc`. The Study 1 comparison uses saved allocations, sleeve arrays, returns and dates without loading fitted weights or normalizers. Evaluation reads realized outcomes for scoring. The public IRX reload uses causal forward alignment and reproduced the saved risk-free path exactly. The requested Git diff showed unchanged frozen source, configs, protocol and Study 1 artifacts, with only the five disclosed Study 2 test changes since the freeze. The freeze tag resolves to `89cf82c`, with numerical commit `253abc4`.

Could not verify

I did not read the prohibited sealed or unseal paths, so I could not independently validate their byte hashes or the underlying K eligibility evidence. I did not rerun training, future poisoning, or tests that write files. The exact dirty paths at the forecaster launch were never recorded. No files were modified.

Codex session ID: 01a20925-77b0-74b2-b7c7-8d71a2fe9f0f
Resume in Codex: codex resume 01a20925-77b0-74b2-b7c7-8d71a2fe9f0f

## Lead's response (what changed, what was disputed)

No finding was disputed; all nine were accepted. The registered numbers, the Holm/K mapping and the
reproduction of the primary, secondary, K and forecaster results were confirmed by Codex.

1. CRITICAL, DONE.json hash claim: accepted. The audit checks the receipt content, not a digest. RESULTS.md
   section 2 now says exactly that and states that the sha256 of the forecaster `DONE.json` is first
   recorded by this evaluation (`independent_check.json` input_sha256), not at run time.
2. CRITICAL, two displayed values: accepted (a double rounding from 4-decimal table values). Study 1
   matched 5-seed Transformer Sharpe corrected 0.666 -> 0.665; A1a Transformer vertex share
   0.218 -> 0.217. No inferential result changes. Codex checked 200 printed numeric cells; only these two failed.
3. MAJOR, counts: accepted. integrity.json has A1a 39/39, K 31/31, forecaster 14/15, frozen-state 9/11
   (93/96). RESULTS.md corrected; the overlap between the broad tests/study2 check and the modified-file
   check is now explained.
4. MAJOR, overwrite guard: accepted. `integrity.py` now refuses to overwrite without `--force`; the
   committed audit was regenerated with `--force` (its recorded script hash changed accordingly).
5. MAJOR, registration overclaim: accepted. RESULTS.md now lists exactly what is registered and calls
   everything else descriptive; the HAC lag-8 convention is attributed to the post-freeze D-071; the
   ambiguous `role=registered` column in contrasts.csv/primary.json is renamed `block_role`
   (`registered_block` / `sensitivity_block`) and the evaluation outputs were regenerated.
6. MAJOR, evidentiary limits: accepted. The design disclosure now states the protocol designates K as the
   decisive confirmation; "statistically indistinguishable" replaced by "did not reach significance;
   intervals include zero; these tests do not establish equivalence".
7. MINOR, verbatim quote: accepted. Section 6 excerpt now copied with the frozen en dashes/arrows and an
   explicit `[...]` for the omission.
8. MINOR, labels in circulated summaries: accepted. results/study2/evaluation/README.md carries the
   release and substitution labels for the JSON/CSV artifacts; HANDOVER's summary carries them.
9. MINOR, tag status: accepted. The tag `study2-results` is created after the review fixes are committed
   (a tag is never moved), and D-075 says so.
