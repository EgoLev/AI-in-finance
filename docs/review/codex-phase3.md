# Codex review, Phase 3 (docs/synthesis.md)

Reviewer: Codex (gpt-6.2-sol, effort high, read-only), job task-mwti13lc-y3puci, Codex session
01a2094e-358a-7800-8e7c-9569314141be. Reviewed commit 87c70bd. The output below is verbatim.

## Codex output (verbatim)

PASS WITH FINDINGS

1. MAJOR — docs/synthesis.md:57–64,72–76. “Did not beat simple anchors” and “the tilt itself did not improve outcomes” go beyond the evidence. The Study 1 Transformer’s Sharpe and the A1a Transformer’s CEQ both improved in point estimates, and their intervals include zero. The SPY beta is descriptive and does not isolate the effect of the tilt. State the direction of each endpoint and that the registered tests did not establish improvement. This also resolves the equivalence implication of “statistically indistinguishable.” Evidence: results/final/primary.json and docs/study2/RESULTS.md:109–121,201–213.

2. MAJOR — docs/synthesis.md:21–30,72–76. The Holm-26 row omits the matched Study 1 seeds 0–4, so readers could mistake the comparator for the 10-seed ensemble two rows above. The weekly table heading also appears to apply to the daily forecast scores. Name the matched comparator, label the performance levels and aggregate forecast scores as descriptive, and identify Holm-12 as the registered forecast tests. Label the 2A/2B rows as descriptive and unadjusted, with the D-067 release label for their A1a-derived inputs. Evidence: docs/study2/RESULTS.md:7–15,139–152,181–199 and docs/study2/POSTHOC.md:16–24.

3. MAJOR — docs/synthesis.md:37–40,56–70. The Study 2 mapping blurs the weekly controllers and the separate daily forecaster. A1a used four controllers, K used Linear and Transformer, and neither policy used a risk forecast. HAR-RV was the registered fallback for the risk-input design. A1b and dependent A1c were withdrawn after the Linear risk-control failure. Add these distinctions and give the forecaster’s own data and pipeline summary. Its saved receipts record 51,315 to 60,471 pooled training windows in the first and last folds, distinct from 3,484 daily evaluation dates per ETF. That distinction matters to the scarcity argument. Evidence: docs/study2/PROTOCOL.md:24–51,69–74, docs/study2/RESULTS.md:217–222, and the 2013 and 2026 forecaster unit receipts.

4. MINOR — docs/synthesis.md:4,48–52. The opening can be read as preregistering all of Study 1 v1.1. The frozen primary was preregistered and v1.1 added post-hoc work. The sequence control itself passed after the conditional positional-initialization step in D-024. D-025 through D-031 addressed the remaining control rules, exclusions, and calibration. Make both distinctions explicit. Evidence: HANDOVER.md:237–240 and docs/governance/agentic-research.md:106–130.

5. MINOR — docs/synthesis.md:39,60–67. The Study 1 noise result is for Linear, as is the cited A1a result. “Any tilt” overstates what the placebo gate establishes, and moving fitted weights do not diagnose non-stationarity. Name both tested models, say a tilt away from 1/N can trip the gate, and describe changing fitted weights as compatible with estimation error or changing regimes. Evidence: results/controls/t06.json:28–65 and docs/study2/RESULTS.md:129–137 and docs/study2/POSTHOC.md:118–125.

6. MINOR — docs/synthesis.md:39. “Calibration on 2011–2012 only” misstates the split. Optimizer and epoch selection used 2011–2012 validation after fitting on earlier development data. Lambda selection used all development decisions. State those roles explicitly. Evidence: docs/PROTOCOL.md:186–196.

7. MINOR — docs/synthesis.md:83–86. “About +/-0.25 in Sharpe” is a poor summary across the registered contrasts. The Study 1 primary interval has a half-width of about 0.107, the matched secondary about 0.162, A1a about 0.247, and K about 0.277. Use the actual intervals or their range. Also state explicitly that decisive K tests a sleeve-C substitution in the same historical period, as the protocol requires. Evidence: results/final/primary.json:12–20, docs/study2/RESULTS.md:109–117,141–148,165–175, and docs/study2/PROTOCOL.md:134–137.

8. MINOR — docs/synthesis.md:41,92–95. The 93/96 count is correct, but “reproducible” is broader than the checks performed and “each phase” is premature. Specify that the independent NumPy check reproduced selected evaluation results from saved outputs. Name the two disclosed audit issues, the dirty forecaster manifest and post-freeze Study 2 test changes, and note the same-host restriction. Cite the completed Phase 1 and 2 reviews. Evidence: docs/study2/RESULTS.md:85–107,224–233 and docs/governance/agentic-research.md:395–412.

Verified OK

- Cross-checked more than 25 figures. Study 1 primary ΔSharpe +0.032 [−0.076, 0.138], ΔCEQ +0.003 [−0.012, 0.018], placebo percentiles 86.5/97.5, and ladder Sharpe 0.800/0.615/0.647 match the artifacts. A1a primary, matched Holm-26, and K estimates, intervals and p-values match at the displayed precision.
- Verified 108/1,251/12,771/6,303 parameters, 351 and 1,029 training rows, and 12,771 ÷ 351 = 36.38. Verified both Linear noise means and SEs, −0.086 (0.036) and −0.905 (0.138), and both sequence comparisons, +2.085 versus −0.000024 and +1.506 versus −0.324.
- Verified QLIKE 0.413/0.433/0.520 and counted 3,484 scored dates per asset from the 14 saved forecast units. The post-hoc Sharpe and drawdown ranges, HAC alpha summary, robust-anchor intervals and levels, and Michaud runtime stop agree with the artifacts. The two Michaud projections were approximately 5.5 and 6.1 hours.
- All six steps and both course points appear for both studies. The synthesis identifies the task brief as their source and distinguishes the repository’s tuning recipe. The design-after-Study-1 disclosure, decisive-K designation, exact A1a release label, and D-072 eligibility-only sequence are present.
- The working tree was clean. Both the freeze-to-HEAD and freeze-to-working-tree diffs were empty for the requested paths. The Phase 3 commit contains only docs/synthesis.md and results/study2/posthoc/README.md.

Could not verify

- The external course materials or cited paper directly. The review was repository-only.
- End-to-end retraining, portability to a fresh Study 2 checkout, or sealed-data checks independently of the recorded evidence. I inspected saved artifacts without training, accessing sealed data, using the network, or modifying files.

Codex session ID: 01a2094e-358a-7800-8e7c-9569314141be
Resume in Codex: codex resume 01a2094e-358a-7800-8e7c-9569314141be

## Lead's response (what changed, what was disputed)

No finding was disputed; Codex verified all cross-checked figures (more than 25) and found no
critical issue. All eight findings were accepted and `docs/synthesis.md` was rewritten accordingly:

1. MAJOR, overclaiming "did not beat" and "tilt did not improve": replaced by the direction of each
   endpoint (Study 1: both point estimates positive; A1a: Sharpe negative, CEQ positive), with intervals
   including zero, "did not establish improvement or deterioration" and "do not establish equivalence";
   the SPY beta is described as not isolating the tilt's effect.
2. MAJOR, Holm row and labelling: the matched Study 1 seeds 0-4 comparator is named, a status column
   marks [registered] versus descriptive, forecast levels are described as descriptive aggregates and
   Holm-12 as the registered forecast tests, 2A/2B rows carry post-hoc/unadjusted and the D-067 label.
3. MAJOR, weekly controllers versus daily forecaster: separated in steps 1-3 and in section 3; neither
   policy used a risk forecast; A1b/A1c withdrawn; forecaster training windows 51,315 (2013) to 60,471
   (2026) versus 3,484 daily evaluation dates per ETF (verified from the unit receipts).
4. MINOR, Study 1 preregistration and sequence-control history: stated precisely (frozen primary
   pre-registered, v1.1 post-hoc polish; control passed after the conditional positional-initialization
   step of D-024, with D-025 to D-031 settling the remaining rules).
5. MINOR, noise results and placebo wording: both noise results named as Linear; "a tilt away from 1/N
   can trip the gate"; changing fitted weights described as compatible with estimation error or
   changing regimes.
6. MINOR, calibration wording: optimizer/epoch settings on the 2011-2012 validation window after fitting
   on earlier development data; lambda on all development decisions.
7. MINOR, interval widths: replaced "about +/-0.25" by the four half-widths (0.11, 0.16, 0.25, 0.28)
   and K described as a sleeve-C substitution in the same historical period.
8. MINOR, process-evidence wording: "reproducible" narrowed to what was checked; the two disclosed audit
   issues and the same-host restriction named; the Phase 1 and 2 reviews cited.
