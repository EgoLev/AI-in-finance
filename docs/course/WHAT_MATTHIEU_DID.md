# What the course work on `course/foundation` did

This note explains, in plain English, the 14 commits that a teammate added on top of `main` (v2.0,
commit `906d274`) on the branch `origin/course/foundation`. It is the starting point of the branch
`egor/continue`. It states what was done, what was found, how far the evidence can be trusted, and
which of our earlier claims are affected. Nothing here changes v2.0.

Conventions: 1 bp = 0.0001 (one hundredth of a percent). The weekly objective used
as the main portfolio scoring objective is `net mean return - 0.5 x variance` (5 bp trading cost), to be
maximised. The "loss" is its negative, so a more negative loss is better. "Test" means the out-of-sample weeks 2013-2026 (722 weekly decisions).
"Development" means data up to 2012-12-31.

## 1. The short version

- The teammate did not change any research code (`src/`, `tests/`, `configs/` are untouched).
  Everything lives in notebooks, `course/`, and `docs/COURSE_*.md`.
- **v2.0 test results of Study 1 and Study 2 are not changed.** The "buffered split" only exists in
  the teaching notebook and in the new course experiments.
- One new test-period run was made (smaller Transformer and an LSTM). Neither beat the simple fixed
  mix, equal sleeves or SPY on Sharpe. Three later experiments were stopped on the validation
  period because their pre-set gates failed, so no test data was opened for them.
- The conclusion ("no reliable economic case for weekly neural timing") agrees with Study 1 and
  Study 2. It is not new evidence against v2.0; it is additional exploratory analysis of the same history.
- Researcher leakage is a real limitation (section 6): the test period was already visible when the
  candidate models were chosen.
- On Windows with full git history, the fast suite shows 2 failures on this branch. Both also fail
  on `main`, so they are inherited (section 7).

## 2. The 14 commits

All 14 commits are authored "Codex". The author dates run from 2026-11-24 to 2026-11-26, but all of
them were re-committed on 2026-11-26 between 20:21 and 20:26 when the work was replayed on top of
`main` (commit `419e9ce` says so). So the committer times say nothing about when a plan was written
relative to its results. The author times are more informative and are used in section 6.

| # | Commit | Author time | What it does |
|---|---|---|---|
| 1 | `1e3a82a` | 11-24 16:22 | Adds `01_foundation.ipynb`, a teaching notebook that rebuilds the sleeves, the weekly timetable, the simulator and benchmarks from scratch. Introduces the buffered split. |
| 2 | `0764a3f` | 11-26 18:29 | Fixes the validation boundary in the notebook. Adds the regularisation experiment, the LSTM, per-epoch monitoring, and the first test run. The plan and the results are in the same commit. |
| 3 | `84f464e` | 18:35 | Makes the runs sequential, resumable, and limited to 2 CPU threads for a fanless MacBook Air. |
| 4 | `0512bcb` | 18:47 | Benchmarks real validation folds and budgets the next experiments. |
| 5 | `2d9b7d1` | 18:49 | **Plan** for the "priority screen" of M2 candidates (restricted residual, turnover penalty, negative-Sharpe loss, reduced features, ridge, and so on). |
| 6 | `4f2fb8e` | 18:55 | **Results** of that screen. Stopped after the development confirmation failed. |
| 7 | `bafd9a1` | 18:56 | **Plan** for the expanded screen: more folds, several metrics, explicit promotion gates. |
| 8 | `3414eb4` | 19:03 | **Results** of the expanded screen. Stopped after confirmation failed. |
| 9 | `2d87072` | 19:18 | **Plan** for three economic experiments (market regimes, risk targeting, direct momentum prediction). |
| 10 | `12bcbfb` | 19:24 | **Results** of the three experiments. |
| 11 | `3d436e7` | 19:40 | Replaces the v2.0 `README.md`, adds `START_HERE.md`, `docs/COURSE_HANDOFF.md`, `docs/COURSE_RESEARCH.md`, `docs/COURSE_SHARE_AUDIT.md` and `scripts/check_course_share.py`. |
| 12 | `3180d80` | 19:42 | Records a clean-checkout verification and a list of "inherited failures". |
| 13 | `419e9ce` | 20:26 | Records that the work was replayed on upstream `main` and how the transfer was verified. |
| 14 | `66c804f` | 20:26 | Adds `course/presentation_export/`, the earlier (2026-11-24) presentation notebook, with a caveat that its validation split is flawed. |

### Main files

- `01_foundation.ipynb` and `course/presentation_export/02_allocation_project.ipynb`: the two
  notebooks. Both read `data/snapshot/` (hash-checked) and `results/final/weekly_returns.csv`
  (to cross-check equal sleeves). Neither reads the course result files.
- `course/regularisation/course_*.py`: one script per experiment (`course_regularisation`,
  `course_expanded`, `course_expanded_annual`, `course_economic`, `course_economic_models`,
  `course_lstm`, `course_evaluation`, `course_monitor`, `course_resources`, and two benchmark
  scripts). They import `src/aatc`, including `aatc.study2.accounting`.
- `course/regularisation/{results,priority_results,expanded_results,economic_results}/`: saved
  outputs. The largest are 15 per-epoch curve files (about 5,000 lines each) and `epoch_losses.csv`.
- `course/regularisation/test_course_monitor.py` and `test_course_economic.py`: his new tests. They
  are not collected by the default `pytest` call, because `pyproject.toml` still says
  `testpaths = ["tests"]`. They pass when called directly (13 passed, section 7).
- `docs/COURSE_*.md` and `docs/plans/course-*.md`: write-ups and plans.

## 3. The buffered split

**What it is.** A model trained on rows whose results are known up to some date and then judged on
the next block can see "old" information through the long look-back of the inputs. The longest
input here is the 126-day momentum. The notebook therefore drops every training week whose exit is
not before the first raw price that the evaluation block uses (`sessions.shift(126)`). That leaves a
gap of about six months between training and evaluation. In the development split the last training
exit is 2010-06-28 (259 training weeks), validation is 2011-01-03 to 2012-12-31, and the same rule is
applied to each of the 14 annual test folds (for 2013: last training exit 2012-07-02, 364 weeks).

**A smaller fix in `0764a3f`.** Validation used to be "entry year in 2011-2012". It now also requires
`exit <= 2012-12-31`. That removes the decision of 2012-12-28, which exits on 2013-01-07, after the
first test decision. Validation goes from 105 to 104 weeks.

**Our assessment (not the teammate's claim).** The v2.0 calibration in `src/aatc` already removed
that straddling week (246 training and 103 validation decisions). What it does not do is the
126-day gap. That gap does not stop the *labels* of training weeks from leaking into validation,
because the exit rule already does that. It only stops the *inputs* of a validation week from
reaching back into the training period. So the buffer is a conservative measure, not the repair of
a proven leak, and it costs about six months of training data.

## 4. The experiments and numbers

All selection used data up to 2012-12-31. Seeds 0-2 unless noted.

### A. Regularisation (`0764a3f`)

*Question:* is the Study 1 Transformer too big, so that a smaller or more regularised one validates
better?

Development split, mean over three seeds, restored validation loss (bp, more negative is better):

| Model | Parameters | Validation loss (bp) |
|---|---:|---:|
| Static anchor (epoch 0) | - | -14.25 |
| LSTM | 9,987 | -15.01 |
| Original Transformer | 12,771 | -16.59 |
| Smaller Transformer | 4,083 | **-20.90** |
| Smaller, no weight decay | 4,083 | -20.93 |
| Smaller, no dropout | 4,083 | -20.21 |

The smaller model was selected. Its test result (722 weeks, 2013-2026):

| Policy | Sharpe | CEQ |
|---|---:|---:|
| Smaller Transformer | 0.646 | 10.04% |
| Archived v2.0 Transformer | 0.647 | 10.04% |
| Archived Transformer, seeds 0-2 | 0.670 | 10.39% |
| Smaller model's fixed training-average mix | 0.702 | 10.34% |
| LSTM | 0.654 | 10.16% |
| Static optimal | 0.615 | 9.70% |
| Equal sleeves | 0.800 | 8.12% |
| SPY | 0.811 | 13.42% |

Paired differences of the smaller Transformer (95% interval): versus static +0.031 [-0.077, +0.145]
Sharpe; versus equal sleeves -0.154 [-0.399, +0.092]; versus its own fixed mix -0.056
[-0.136, +0.026]; versus SPY -0.165 [-0.305, -0.049]. Of these four, only the SPY difference excludes
zero (the full table in `test_paired_comparisons.csv` also has a risk-matched passive benchmark whose
interval, [-0.302, -0.004], barely excludes zero).

*Reading:* the smaller network is better on validation and no better on test. Equal sleeves and SPY
have a higher Sharpe; the learned policies have a higher CEQ than equal sleeves, but the intervals
include zero.

### B. Priority screen (`2d9b7d1` plan, `4f2fb8e` result)

*Question:* do five cheap modifications improve the validation loss? Validation folds 2011 and
2012, seed 0, 80-epoch cap. Gate: lower loss in both folds and a mean gain of at least 0.5 bp.

Stage 1 gains (bp): restricted residual -4.0, turnover penalty -0.3, negative Sharpe +1.4, reduced
features -7.4, ridge -8.8. Only negative-Sharpe training passed. Its three-seed confirmation gave
+0.08 bp (2012 +2.12, 2011 -1.96) and **failed**. Nothing was run on the test period.

### C. Expanded screen (`bafd9a1` plan, `3414eb4` result)

*Question:* the same, with three validation folds (2010, 2011, 2012 with 194, 246 and 298 training
weeks), several metrics, and three promotion routes (Sharpe +0.10, mean-variance +1 bp, or turnover
-2 pp). The reference Transformer scored a validation Sharpe of 1.451. Only negative-Sharpe passed
the first stage (1.562). Its three-seed confirmation gave +0.058 Sharpe, +0.17 bp and +0.39 pp
turnover, so **no route qualified**. Nothing was run on the test period.

### D. Three economic experiments (`2d87072` plan, `12bcbfb` result)

Same three folds, 151 decisions.

- **Regimes:** a rule that switches by market state scored a Sharpe of 0.940 against 1.205 for the
  static mix. Gate failed.
- **Risk targeting (10% volatility cap):** Transformer Sharpe 1.451 to 1.464 and CEQ 10.58% to
  10.39%. A ridge volatility forecast lowers the forecast error (log-variance RMSE 1.072 to 1.046)
  but changes the portfolio by almost nothing.
- **Direct momentum-direction prediction:** Brier score 0.2482 (logistic), 0.2506 (prevalence),
  0.2550 (MLP); the MLP failed its seed gate. The resulting portfolios scored 1.164 (logistic), 1.150 (MLP) and
  1.159 (ridge magnitude) against 1.161 for equal sleeves.

### E. The earlier presentation export (`66c804f`)

A four-unit network with the flawed 105-week validation window. It lost to equal weights on test:
Sharpe 0.669 against 0.800, difference -0.131 [-0.256, -0.010]. Weekly weights also lowered the
objective against each model's own fixed average (-0.49 pp linear, -0.42 pp network); the gap is
mostly lower gross return, then trading costs, then the variance penalty.

## 5. What "overfitting" means here and how it was measured

In this work overfitting means one thing: while the training loss keeps falling, the loss on the
validation period stops improving or rises. It was measured by logging, for every epoch, the training
and the validation loss with dropout off and exact trading costs (`epoch_losses.csv` and `.png`).

What the numbers show:

- The original Transformer's validation loss turns up soon after its best epoch (first divergence at
  epochs 123, 86 and 29 for seeds 0, 1, 2), while training loss keeps falling. By epoch 1,000 seed 1 is
  2.0 bp worse than at its best. The picture is mixed: seeds 0 and 2 find better minima much later
  (epochs 984 and 840).
- The smaller model diverges at epochs 108, 88 and 164. Without dropout it ends 5.2 bp worse at
  epoch 1,000.
- At the restored checkpoint the training loss is much lower than the validation loss (original
  Transformer, seed 0: -60 bp against -18 bp).

**Wording we use (decision of 2026-11-27, for this note and the presentation):** moderate within-run
overfitting, mitigated using checkpoint selection/dropout without isolating their effect; the drop in Sharpe from validation to test is
shared by all benchmarks and is a property of the period, not of one model.

**How much weight this evidence can carry.** The teammate writes "overfitting appears within these
runs", which is accurate and fits that wording. Three cautions apply:

1. The training weeks (2006-2010) and the validation weeks (2011-2012) are different periods, so a
   gap between the two curves mixes overfitting with a change in the market.
2. Validation is only about 104 weeks. A validation Sharpe of 1.45 on two years has a very wide
   interval, so the drop to a test Sharpe of 0.65 is not by itself proof of overfitting. Equal sleeves
   drop too (1.161 on validation, 0.800 on test) and so does the static mix (1.205 to 0.615).
3. The same two validation years were reused by every experiment (A to D). Repeated selection on
   the same window tends to make the chosen model look better on validation than it would on new
   data (research-level overfitting, which the teammate also flags). How large this optimism is cannot
   be read from the data.

## 6. Researcher leakage

This asks: was the test period known before the choices were made?

- The v2.0 results (`main` at 11-24 09:44) were public in the repository before any course
  experiment, and the notebook's test benchmarks (`1e3a82a`, author time 11-24 16:22) came before
  the experiments of section 4. The presentation export with its test result (Sharpe training hurt)
  is dated 2026-11-24 in its own research log, but git added it last (`66c804f`, 11-26 20:26), so git
  history cannot show whether its result was known before the experiments. We assume it was, because
  the course documents refer to it when choosing candidates.
- **Experiment A: high risk.** Its plan and its test results were committed together (`0764a3f`).
  The candidate set (half width, with and without weight decay and dropout, LSTM) was written down
  with the Study 1 test numbers already public. A 2013-2026 result was produced and reported. This
  is not a clean out-of-sample test.
- **Experiments B-D: moderate risk.** Their plan commits come 6, 7 and 6 minutes before their result
  commits, so the plans were pre-set only in a thin sense. They used the smaller Transformer as the
  reference after its test Sharpe was known, picked negative-Sharpe training as a candidate after the
  export showed Sharpe training hurting on test, and designed the volatility overlay with the archived
  post-hoc SPY overlay in view. The expanded screen was designed after the two-fold priority-screen
  results were known.
- **What limits the damage.** Every gate in B-D failed, so no test data was opened for them. That
  limits what can be claimed from B-D, but it does not show how the candidates were chosen or rule
  out that known test results influenced them. All documents label the test period as already
  studied and the work as exploratory.

Which of these affect what we claim? The test numbers in section 4A are *continuity evidence*, not a
second pre-registered test. They should be quoted as such.

## 7. Questions answered

**Does the buffered split change the v2.0 TEST results of Study 1 and 2?** No. It exists only in
`01_foundation.ipynb` and in the course scripts. `git diff --stat main origin/course/foundation` shows
no change in `src/`, `tests/`, `configs/` or `pyproject.toml`, and the registered calibration already
used 246 training and 103 validation decisions. The notebook's own grid-static benchmark scores a test
Sharpe of 0.628, against 0.615 for the frozen continuous static of v2.0. That difference is a
different method (grid search with a buffer), not a change in v2.0.

**Which claims in `docs/FINAL.md` and `docs/final_claims.json` would change?** None today. If the
126-day gap were adopted in `src/aatc` calibration, training sets would shrink and the learned
epochs, learning rates and weight decay could change. That would move every learned-model number
(Study 1 and A1a) and require re-running T10, which D-095 forbids. The static-optimal fits and
sleeve numbers do not use the validation split, so they would not be expected to move.

**Is any of the evidence affected by researcher leakage?** Yes, in the sense of section 6: the
test numbers in 4A, and indirectly the candidates in B-D. The v2.0 evidence is not affected by this
branch.

**Inherited and new failures.** Run on Windows, with full history, `uv run pytest -m "not slow"`
(state at the start of phase B; the three failures were repaired in phase B, see D-098 and D-099 in
`docs/course/DECISIONS.md`):

| Test | `main` (906d274) | This branch | Class |
|---|---|---|---|
| `tests/integration/test_polish_reproduction.py::test_release_export_inventory` | fails | fails | inherited. `README.md` no longer matches the v1.1 hash lock, which v2.0 already changed. |
| `tests/study2/test_feasibility_and_preservation.py::test_study1_protocol_results_sources_and_tests_have_no_diff` | fails | fails | inherited. The check against tag v1.1 sees `tests/integration/test_final_claims.py`, added after v1.1. |
| `tests/study2/test_seal.py::test_real_confirmation_access_follows_explicit_unseal_without_decoding` | fails on a fresh checkout | fails on a fresh checkout | inherited. Needs the git-ignored file `results/study2/primary_complete.json`; the hash in `freeze.json` was taken from a CRLF manifest, but `.gitattributes` gives LF. It passes in a working copy that already contains that file. |
| `course/regularisation/` (13 tests) | - | 13 passed | new, passing. Not collected by default. |

Result on this branch: 2 failed, 373 passed, 54 deselected. The seal test also fails on a fresh
clone of this branch; that follows from the same code and ignore rule, but only the `main` worktree
was run without the ignored file. No new failures. The teammate recorded six inherited failures, from
a ZIP-only checkout without git history. Some of those probably needed commits or tags that the real
repository has; here only the failures above remain.

## 8. What the teammate concluded

- "No reliable economic case for adding weekly neural timing." The smaller model is better on
  validation and no better on test; a fixed mix beats weekly timing; equal sleeves and SPY have a
  higher Sharpe.
- Present all of it as exploratory, including the failures.
- Further progress needs genuinely new data, not more model changes on these four ETFs.
- Before submission: re-run the verifier, settle individual attribution and the LLM disclosure, and
  check data-sharing rights.

The last point is the starting idea for the new Study 5 (`docs/study5/PROTOCOL.md`).

## 9. Things to fix on this branch (carried into later phases)

This list is historical and records the phase E to-dos as they stood then.

- The teammate's `README.md` replaced the v2.0 one and the v1.1 export hash lock now fails
  (phase E: reconcile the README with `docs/FINAL.md`).
- Course tests are not collected by default (phase B).
- Notebooks and scripts were only exercised on Apple Silicon. Commands in the course docs are
  bash-style (phase E checks them on Windows).
- Two experiments' numbers depend on CPU build: the teammate's replay uses saved allocations
  because fresh fits "may differ across CPU builds".
- Every commit is attributed to "Codex" only; the human authors and the LLM-use declaration still
  have to be completed (phase E, `docs/LLM_USE.md`).
