# Study 2 results: registered evaluation of A1a and confirmation K

Evaluation computed on 2026-11-23 from the saved, hash-verified paths. No model was trained or
refit; no sealed data other than K's already-recorded, human-unsealed EWC paths was used. Code:
`scripts/study2_eval/` (outside frozen `src/`, D-073/D-075). Artifacts: `results/study2/evaluation/`.

**What is registered here.** Pre-registered and evaluated as frozen: the primary contrast (section
3), the Holm-26 slot 2 contrast (section 5), the K Holm-2 contrast and verdict rule (section 6),
the forecaster tests with Holm-12 (section 7), and the placebo / suspicious-result guard (section
4). Everything else is **descriptive**: the model ladder, passive comparisons, the 10-seed Study 1
reference, individual-seed and non-primary-model contrasts, and the section 8 diagnostics (whose
HAC lag-8 convention comes from the post-freeze D-071, not the frozen protocol). Descriptive
contrasts reuse the registered bootstrap settings (block 8) for convenience; that is a computation
convention, not registered inference status. No post-hoc analysis is in this file; post-hoc work
is kept in `docs/study2/POSTHOC.md`.

## 0. Labels that apply to every number below

- **A1a:** *hard stop 4 triggered; pre-registered leak checks passed; released under D-067.*
  The frozen suspicious-result gate failed on placebo-percentile entries (ten CEQ entries, section
  4); the human released the paths after future-poisoning (14 folds, 140 trained states) and input
  causal-timing checks (722 decisions) passed (`docs/study2/a1a-D067-release.md`, D-067 release).
- **K (confirmation):** sleeve C = **EWC** under D-072 [human]. EWJ and EWU failed the inherited
  split check (EWJ: 2016-11-07, ratio 0.25; EWU: 2016-11-07, ratio 0.5); EWC passed. Selection was
  by data eligibility only, with no return or performance statistic informing it
  (`docs/study2/K-D072-eligibility.md`). K is the A1a design with C = EWC, Linear/Transformer,
  seeds 0-4. The frozen protocol named EWJ; the substitution is a post-freeze human amendment.
- **Design disclosure (PROTOCOL section 1, mandatory):** A1 was designed after seeing Study 1's
  2013-2026 test results. Its evidence on 2013-2026 is weaker; the protocol designates sealed K
  confirmation as the decisive test, but K is cross-market transfer in historical regimes, not
  independent future-time evidence, and changes only sleeve C (and here, after the D-072
  substitution, to EWC).
- Evaluation sample: 722 weekly decisions from 2013-01-04 to 2026-10-30 (first execution
  2013-01-07, last exit 2026-11-09), 5 bp costs, lambda 0.5, annualization 52, ensembles = mean
  of the seed 0-4 allocations.

## 1. What is registered (verbatim, with source)

All text below is unchanged between the `study2-freeze` tag (89cf82c; frozen files from 253abc4)
and HEAD (`git diff study2-freeze HEAD -- docs/study2/PROTOCOL.md configs/study2/protocol.yaml` is
empty).

**Primary.** `docs/study2/PROTOCOL.md`, "D-066 normative revision" (commit 253abc4):
> The primary contrast becomes A1a Transformer ensemble minus its equal three-sleeve anchor,
> delta Sharpe and delta CEQ, using the inherited paired bootstrap. The secondary family of 26
> is retained conservatively, with withdrawn endpoints p=1; A1a-versus-A and the A1a model ladder
> are reported. K retains its separate two-endpoint Holm family. All other inherited reporting,
> placebo and suspicious-result guards remain applicable.

**Which secondary endpoints are inferential.** `docs/study2/DECISIONS.md`, D-068 (committed 253abc4
and earlier; present unchanged at the freeze tag):
> Executed primary is A1a Transformer minus its equal-three anchor, inherited Sharpe/CEQ/bootstrap;
> A1a-minus-A retains its secondary family slot, withdrawn slots p=1. Other A1a ladder tables are
> descriptive; do not repurpose withdrawn inferential slots.

**The 26 slots.** `docs/study2/PROTOCOL.md` section 6 ("Calibration, estimands and multiplicity"):
> Secondary Holm26 = thirteen contrasts times two endpoints at .05:
> 1 A1b Transformer–A; 2 A1a Transformer–A; 3 A1b–A1a Transformer;
> 4–7 A1b adjacent EW sleeves→fresh static→Linear→MLP→Transformer;
> 8 A1b Linear-flat–Linear; 9–11 A1b Transformer–SPY/60:40 SPY:IEF/equal-four-assets;
> 12 A1c–A1b Transformer; 13 A1c Transformer–its own equal-sleeve anchor.
> Keep absent/excluded/unexecuted endpoints p=1; [...]
> Centered two-sided p=(1+count(|delta_boot-delta_hat|>=|delta_hat|))/(5000+1); Holm cumulative
> max of (m-rank+1)*sorted_p capped1. CIs remain pointwise.

(`[...]` marks omitted sentences; line breaks follow the frozen file.)

Consequence applied here: of the 26 endpoint slots only slot 2 (A1a Transformer minus Study 1 A,
two endpoints) is executed; the other 24 carry p = 1. The model ladder, the passive comparisons
(slots 9-11 belonged to the withdrawn A1b) and the comparison against the 10-seed Study 1
reference are **descriptive** (CIs and unadjusted p only; no family, no claim of significance).
`configs/study2/protocol.yaml`: `secondary: {correction: Holm, family_size: 26}`.

**K family and support rule.** `docs/study2/PROTOCOL.md` section 9 (historical D-052 wording,
retained) and the D-066 revision above ("K retains its separate two-endpoint Holm family";
`confirmation.Holm_family_size: 2`):
> Each market's primary Transformer-minus-equal-anchor two endpoints form Holm6; Linear
> diagnostic. Conservative transfer support requires positive estimates and adjusted p<=.05 for
> both endpoints in all three markets; otherwise mixed/no support.

Interpretation applied (stated, not hidden): D-066 reduced K to one market with a two-endpoint
Holm family, so "all three markets" is read as "the one market that was run". The verdict below
does not depend on that reading, because both Transformer point estimates are negative.

## 2. Integrity of the runs (sub-agent 1A, re-checked; `results/study2/evaluation/integrity.json`)

Overall **93 of 96 checks passed** (A1a 39/39, K 31/31, forecaster 14/15, frozen-state 9/11).

| Run | Units | Result | Wall time (single session, 0 resumes) |
|---|---:|---|---:|
| A1a (released D-067) | 294 verified, 26 paths, 722 weeks, 14 folds | 39/39 checks pass; first fold 21 units compared; BLOCKED.json (hard stop 4) hash matches the release summary | 3590.8 s |
| K (EWC) | 165 (154 production + 11 reference) | 31/31 pass; DONE `passed:true`, `suspicious:{}`; first fold 11 units; no gate or BLOCKED file in K's final files; every unit records ticker EWC, legacy slot EWJ, asset order SPY, IEF, GLD, SHY, EWC | 3971.1 s |
| Forecaster evaluation | 14/14 unit hashes match their unit receipts | `DONE.json` content checked (`passed:true`, `policy_input:false`); no digest of `DONE.json` was recorded at run time, so its sha256 is first recorded by this evaluation (`independent_check.json`, `input_sha256`) | 231.3 s |

Three audit checks did **not** pass and are disclosed; none affects a hash, count or number
reported here (two of the three overlap, so they describe two facts):
1. Forecaster-evaluation manifest records `dirty: true` at git sha b5f3375. Its 20 recorded
   source hashes equal the frozen sources, so the uncommitted material was outside the hashed
   sources (probably D-072/K preparation); the exact paths were not recorded. The forecaster
   results are secondary and never feed a policy.
2. `tests/study2` differs from the freeze tag: four test files were added after the freeze
   (D-070, D-071, D-073, D-074) and one pre-freeze test, `tests/study2/test_seal.py`, was modified
   so that the live seal test follows the human-created EWJ unseal receipt (D-074). The audit
   counts this twice: once as "tests/study2 unchanged" (which lists all five paths) and once as
   "no pre-freeze test modified" (which lists only the modified file). Frozen Study 1 tests and
   `src/`, `configs/`, `tests/unit` are byte-identical to the tag; Study 1 results/data are
   unchanged from v1.1.

### 2.1 Resolution of the two disclosed items (human decision D-095, 2026-11-24; no new runs)

**(a) Forecaster manifest `dirty: true`: known limitation, not rerun.** Two separate facts: the
manifest's 20 recorded source hashes equal the frozen sources, and the exact uncommitted paths at
launch were not recorded (unknown). The limitation covers the provenance of the forecaster
sub-result (section 7) and of the post-hoc 2A portfolios, which use those saved forecasts as inputs
(`docs/study2/POSTHOC.md`). No policy used the forecasts (`policy_input: false`), so no A1a, K or
Study 1 number depends on it.

**(b) `tests/study2` against the tag `study2-freeze`** (`git diff --name-status study2-freeze
study2 -- tests src configs scripts`, checked at the head of `study2`, 0cd0e57). Eight files were
added after the freeze on `study2` (the audit in this section counted four when it ran; two
evaluation tests then lived outside `tests/study2` and were moved there later, D-077, and further
release and post-hoc tests followed). On branch `final` the same diff shows eleven additions and two
modifications, because the merged Study 4 and Study 5 work added `test_s45_data_parsers`,
`test_s45_estimation`, `test_s45_intl` and changed `test_feasibility_and_preservation.py`. The
eight files on `study2` are: `test_K_eligibility_binding`,
`test_a1a_block_diagnostics`, `test_a1a_human_release`, `test_d066_confirmation_data`,
`test_s2eval_evaluate`, `test_s2eval_integrity`, `test_s2posthoc_robust_static`,
`test_s2posthoc_vol_managed`. Added tests cannot weaken an existing assertion. Exactly one existing
file was modified, `tests/study2/test_seal.py`, in one test; nothing under `src/`, `configs/` or
`scripts/` that existed at the tag was modified or deleted, and no frozen Study 1 test changed.
- **Before:** `test_real_study2_is_still_sealed_without_decoding` asserted that EWJ, EWU and EWC all
  raise `SealedDataError`, and that `data/study2/unseal.json` does not exist.
- **After:** `test_real_confirmation_access_follows_explicit_unseal_without_decoding` asserts that
  EWU and EWC still raise `SealedDataError`; for EWJ it expects `SealedDataError` while no unseal
  receipt exists and, once the human-created receipt exists, that every original proof passes and
  the (mocked) decoder is reached.
- **Assessment.** No gate, threshold, tolerance, hash or research assertion was weakened. Two
  assertions of one seal test were changed, because the human-authorized EWJ unseal receipt
  (D-067, D-072, D-074) made them false by design: the receipt-absence assertion was removed and
  EWJ's unconditional "sealed" expectation became conditional on the receipt. This is a narrow
  relaxation of that single test as a regression detector for EWJ while the receipt exists; the
  other tests in the same file (such as `test_freeze_alone_cannot_unseal_or_decode`) are unchanged.
  The modified file passed in the original checkout (6 tests, 24 s, 2026-11-24). That pass depends on
the gitignored `results/study2/primary_complete.json` (the frozen reader looks for it); a fresh
clone has only the archival copy in `results/study2/releases/A1a-D067/`, so the live test is not
expected to pass there. The unchanged synthetic tests exercise invalid proofs; the live test only
observes the decoder outcome.

## 3. Primary result: A1a Transformer ensemble minus the 1/N anchor (pre-registered)

*Label: hard stop 4 triggered; pre-registered leak checks passed; released under D-067.*
Paired stationary bootstrap, mean block 8, 5000 draws, seed 12345, 95% percentile CI.

| Endpoint | Transformer | 1/N anchor | Difference | 95% CI (block 8) | centred p |
|---|---:|---:|---:|---|---:|
| Sharpe | 0.6691 | 0.8004 | **-0.1313** | [-0.3734, +0.1215] | 0.303 |
| CEQ (lambda .5) | 0.1000 | 0.0812 | **+0.0188** | [-0.0177, +0.0520] | 0.297 |

Sensitivity blocks 4 / 13: Sharpe CI [-0.3633, 0.1138] / [-0.3737, 0.1265], p 0.277 / 0.319;
CEQ CI [-0.0191, 0.0523] / [-0.0186, 0.0506], p 0.302 / 0.273. Both CIs contain zero at every
block length. The primary is not significant by either endpoint.
(`results/study2/evaluation/primary.json`, `tables/contrasts.csv`.)

Other levels (A1a, ensembles): Linear Sharpe 0.446 / CEQ 0.065; MLP 0.654 / 0.094; Linear-flat
0.613 / 0.084; fresh diagnostic static 0.615 / 0.097; SPY 0.811 / 0.134; 60/40
0.794 / 0.089; equal four assets 0.710 / 0.060. Individual Transformer seeds: Sharpe difference vs
anchor -0.272 to -0.051, CEQ difference +0.003 to +0.035 (`tables/contrasts.csv`).

## 4. Hard-stop-4 record and placebo (registered diagnostics)

Reproduced exactly from the saved paths (difference 0.0 from `results/study2/runs/A1a/BLOCKED.json`):
ten entries exceed the 99th percentile of the registered placebo null, all on **CEQ**:
MLP seeds 1-4 and ensemble, Transformer seeds 0, 1, 3, 4 and ensemble (99.2-100.0). The
Transformer ensemble sits at the 100.0th CEQ percentile and the 4.4th Sharpe percentile.
The placebo is centred on the 1/N anchor (D-067 M1): an economically explainable tilt away from
the anchor can trip it. Every learned policy, and the fresh diagnostic static allocation, lies at
the 100th percentile of the placebo's L1 distance from 1/N (descriptive).

## 5. Secondary family (Holm-26) and descriptive comparisons

**Executed slot 2: A1a Transformer minus Study 1 A, matched 5-seed ensemble (seeds 0-4,
recomputed from saved allocations through the shared simulator; the 10-seed rebuild reproduced
Study 1's committed path bit for bit first).**

| Endpoint | Difference | 95% CI | p (unadj.) | Holm-26 p |
|---|---:|---|---:|---:|
| Sharpe | +0.0036 | [-0.1457, 0.1777] | 0.965 | 1.000 |
| CEQ | -0.0036 | [-0.0269, 0.0197] | 0.754 | 1.000 |

The other 24 slots are withdrawn/unexecuted (p = 1). Descriptive, not in the family: vs Study 1
10-seed Transformer Sharpe +0.0219 [-0.1203, 0.1919], CEQ -0.0004 [-0.0221, 0.0222].
Study 1 levels (matched 5 seeds): Linear 0.642/0.095, MLP 0.656/0.101, Transformer 0.665/0.104.

**Descriptive model ladder (A1a, unadjusted).** Fresh static minus anchor: Sharpe -0.185
[-0.431, 0.051]. Linear minus static: -0.169 [-0.422, 0.068]. MLP minus Linear: **+0.208**
[0.042, 0.386], CEQ +0.029 [0.008, 0.050]. Transformer minus MLP: +0.015 [-0.105, 0.134].
Linear-flat minus Linear: +0.167 [-0.052, 0.419]. Linear minus anchor: -0.354 [-0.622, -0.101].

**Descriptive passive comparisons.** Transformer minus SPY: Sharpe -0.142 [-0.273, -0.006],
CEQ -0.034 [-0.056, -0.014]. Transformer minus 60/40: -0.125 [-0.322, 0.091], CEQ +0.011
[-0.021, 0.041]. Transformer minus equal four assets: -0.041 [-0.509, 0.480]. SPY minus anchor:
Sharpe +0.011, CEQ +0.053 [0.013, 0.091]. These intervals are pointwise, unadjusted and were not
registered as inference; they are shown because the registered evaluation reports the tables.

## 6. Confirmation K (sleeve C = EWC under D-072; EWJ and EWU failed the split check)

Registered Holm-2 family: Transformer ensemble minus the K 1/N anchor, Sharpe and CEQ.

| Endpoint | Transformer | Anchor | Difference | 95% CI | p unadj. | Holm-2 p |
|---|---:|---:|---:|---|---:|---:|
| Sharpe | 0.2575 | 0.5399 | **-0.2823** | [-0.5323, +0.0217] | 0.048 | 0.096 |
| CEQ | 0.0423 | 0.0616 | **-0.0193** | [-0.0609, +0.0163] | 0.335 | 0.335 |

Verdict under the registered rule: **mixed/no support** (both estimates are negative; neither
adjusted p is <= .05). Note the unadjusted Sharpe p is below .05 but in the direction of the
Transformer being worse than the anchor. Linear (diagnostic only): Sharpe -0.101 [-0.387, 0.171],
CEQ -0.001 [-0.028, 0.030]. The K scores, primary CI and placebo percentiles in `DONE.json`
reproduce from the stitched paths with difference 0.0. Placebo: no suspicious entry; Transformer
Sharpe/CEQ percentiles 0.0 / 0.1 (Linear 14.6 / 60.2).

## 7. Forecaster sub-result (secondary; no policy used it)

No policy used the LSTM: the pre-freeze nonlinear-GARCH control failed and the registered **HAR-RV
fallback** applied (D-063). The historical synthetic QLIKE gap of -7.5066 was diagnosed in the
independent audit (`docs/study2/audit-claude.md`, D-066) as an optimizer-budget mismatch (about 10
vs about 975 steps), **not** LSTM forecasting skill; it must not be read as evidence about the LSTM.
Pooled 2013-2026 daily QLIKE / log-MSE (lower is better):

| Asset | EWMA | HAR-RV | LSTM |
|---|---|---|---|
| SPY | 0.558 / 1.127 | 0.493 / 1.323 | 0.585 / 0.914 |
| IEF | 0.314 / 0.676 | 0.318 / 0.789 | 0.399 / 1.156 |
| GLD | 0.426 / 0.865 | 0.426 / 1.049 | 0.574 / 0.864 |
| equal-asset QLIKE | 0.433 | 0.413 | 0.520 |

Diebold-Mariano vs HAR-RV (Newey-West lag 4), Holm-12. QLIKE: LSTM is worse than HAR on all three
assets (Holm p 0.025, 6.7e-19, 1.5e-4); EWMA is worse on SPY (0.031) and indistinguishable on IEF
and GLD (Holm p = 1). Log-MSE: LSTM is better than HAR on SPY and GLD and worse on IEF; EWMA is
better than HAR on all three (all Holm p < 1e-6). The loss ranking depends on the loss function.

## 8. Registered diagnostics (descriptive; exact per-seed values in `tables/diagnostics_*.csv`)

| A1a (ensemble) | Vertex share | Mean sleeve weights A / B / C | SPY exposure | SHY exposure | Timing dSharpe | Tilt dSharpe | HAC alpha (ann.) / beta vs SPY excess |
|---|---:|---|---:|---:|---:|---:|---|
| anchor | 0 | .333 / .333 / .333 | 0.526 | 0.058 | - | - | - |
| Linear | 0 | .189 / .327 / .484 | 0.620 | 0.053 | -0.279 | -0.075 | -3.6% (SE 1.6) / 0.18 (0.05) |
| MLP | 0 | .216 / .162 / .622 | 0.736 | 0.035 | -0.089 | -0.057 | -2.2% (0.8) / 0.30 (0.02) |
| Transformer | 0.217 | .264 / .016 / .720 | 0.814 | 0.045 | -0.064 | -0.067 | -2.0% (1.2) / 0.35 (0.03) |

K (EWC): Transformer vertex share 0.075, mean sleeve weights .367 / .147 / .485, timing dSharpe
-0.154, tilt dSharpe -0.129, HAC alpha -4.0% (SE 2.3) / beta 0.19 (0.06); Linear timing +0.036,
tilt -0.137. The decomposition is relative to the 1/N anchor and is descriptive (D-071 convention,
Bartlett lag 8). **2022:** compounded weekly returns A1a anchor -13.7%, Transformer -16.6%
(-2.9 pp), MLP -15.3%, Linear -18.9%, Linear-flat -6.7%; K anchor -12.1%, Transformer -14.5%,
Linear -14.7% (`tables/case2022_*.csv`). Per-seed values are in the table files.

## 9. Withdrawn

A1b and dependent A1c are registered, not executed (D-066: A1b failed the required Linear risk
control on the registered synthetic datasets, D-064, and the audit showed the control had
inadequate power for a loss-optimal risk rule at lambda 0.5). Their slots in Holm-26 carry p = 1.
No A1b/A1c number is produced.

## 10. Independent recomputation

Sub-agent 1C recomputed, with numpy-only code that imports nothing from `aatc`, the A1a primary
contrast (all three block lengths), the K contrast and the forecaster QLIKE/log-MSE and DM tests
(`results/study2/evaluation/independent_check.json`). Maximum absolute differences against the
frozen implementation (1B) and against the registered artifacts: A1a levels vs BLOCKED.json 0.0;
K levels and primary CI vs DONE.json 0.0; forecaster scores 0.0; DM tests 2.4e-17; A1a primary
point estimates, CIs and p-values agree to every printed digit. The A1a CI/p have no earlier
registered value to compare against (evaluation was pending), so the check is implementation
agreement, not an independent data source.

## 11. Limits and reading guide

- Five-seed ensembles. The five Linear seeds, and the five Linear-flat seeds, produced identical
  paths (see `tables/levels_A1a.csv`), so those ensembles carry no seed variation.
- A1a was designed after seeing Study 1; the hard-stop-4 release and the D-072 market
  substitution are post-freeze human decisions, documented and disclosed above.
- For the A1a Transformer, the primary contrast against the 1/N anchor and the Holm-26 contrast
  against the Study 1 Transformer did not reach significance on either endpoint, and their
  intervals include zero; these tests do not establish equivalence. K gives mixed/no support (both
  estimates negative). No registered Study 2 contrast shows the learned controllers improving on
  the equal-weight anchor.
- Forecaster results were produced on a manifest recorded as dirty (section 2).
- Reproduce: `uv run --frozen python scripts/study2_eval/integrity.py`,
  `evaluate.py` and `independent_check.py` (each refuses to overwrite existing outputs without
  `--force`; `integrity.py` gained that guard after the Codex Phase 1 review, see
  `docs/review/codex-phase1.md`).
