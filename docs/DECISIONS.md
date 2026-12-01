# Decisions

Continuation of [Log.md](Log.md) (Matthieu's exploration phase, archive in [../notebooks/exploration/Code.ipynb](../notebooks/exploration/Code.ipynb)); the history of next steps is in [Summary_next_steps.md](Summary_next_steps.md). Planning lives in [ROADMAP.md](ROADMAP.md), the frozen rules in [PROTOCOL.md](PROTOCOL.md).

## Phase A (setup), 2026-12-01

- The exploration notebook is archived unchanged (file name without a space). In `Log.md` the link to the non-existent `project.ipynb` now points to the archived notebook.
- Known issues of the notebook fixed in `src/aif` (not in the archive):
  - Checkpoint by training loss → early stopping by validation loss, best parameters restored.
  - Brittle asserts on exact update numbers (cell 33: `== 369`, `idxmin() == 133`) and on hard-coded results (cells 21, 29, 49, 50: `0.96/5.37/18.81`, `0.88`, `"+83.71"`) → invariant checks. Exact reference values live only in the regression test and are never adjusted.
  - Cell 51 quotes 3.83–7.42, 0.04, 0.24 and 0.08 bp/year that no code cell computes (checked: none of these numbers occurs in any code cell). In the new code every number comes from computation.
  - Dead ReLU units (the 2-unit fit of cell 55 stayed at 1/N because both units were inactive at initialisation) → `activation` hyperparameter and a dead-unit diagnostic flagging such fits.
  - The notebook has no embargo (cell 3, Log.md). The protocol adds 4 weeks.
- Weight decay range [1e-4, 3]: AdamW shrinks by lr·wd per update, so wd ≤ 1e-2 would give almost no regularisation (same mistake as in an earlier study).
- Standardisation (train-only, pooled over industries) applies from L1 on, so that L2 changes only the feature set. The notebook's unscaled setup remains only in the regression test.
- L1 is the root of the model line; 1/N (L0) is the floor shown in every table.
- Linear models are seed-independent (zero initialisation, full batch): L1-L3 fit seed 0 only and copy the rows to the other seeds (`seed_replicated` in `results/trials.csv`). The protocol is unchanged; the fit counts are about 150 per linear step instead of 480.
- Dead units: a unit counts as dead only if its gradient is zero on all training inputs, i.e. relu with non-positive pre-activation everywhere. leaky_relu and tanh units are never dead; their negative-region share is reported as information only (`negative_share`).
- `docs/ROADMAP.md` is the single planning document. The one-shot final test has a rehearsal mode (`python run.py --step T --rehearse`) that runs the whole final pipeline on the 2018-20 block of development data and writes only to the git-ignored `results/dryrun/final/`.
- Review round 1 (independent reviewer) fixed: resume with a changed config now raises `ResumeMismatch`; the protocol hash covers the step files; a failing worker cancels the queue after saving finished fits; a truncated last CSV row is repaired; `decide()` refuses when later steps are decided; LOCK has a `started`/`done` status and final outputs are written atomically.
- Known limitations (accepted): a deterministic fit failure (`ValueError` from `fit`) aborts the step and needs an amendment; `git_commit` in `trials.csv` has no dirty flag; the estimate for L2-L10 needs the previous step to be decided (`--status` shows the budget of the root model until then). Rough wall times with hypothetical champions, 5 workers: L1 0.6 min, L2-L6 1-3 min each (more with a 1927 start), L7 about 9 min (up to about 32 min if the champion starts in 1927), L8 4-18 min, L9 and L10 about 1 min each; L7 and L8 can pass the 10-minute confirmation line.

## Ladder decisions (written automatically by `ladder.py`)

<!-- LADDER-AUTO-START -->
<!-- LADDER-AUTO-END -->

## Protocol amendments

- **2026-12-01, hash `3cdf5b9d61c9`** (protocol.yaml + configs/L*.yaml), after the external audit (Codex and Gemini: 9 of 9 claims matched, verdict "ready with fixes"):
  1. Ladder renumbered to L0-L10 with every retraining step before the post-hoc overlay (audit D1):
     L0 1/N, L1 linear with one momentum feature, L2 start year of the training sample (1996/1975/1950/1927, availability mask),
     L3 four momentum features, L4 cross-sectional normalisation (`rank` vs `zscore` tuned inside the step), L5 volatility feature,
     L6 market-state features, L7 MLP, L8 rebalancing frequency (retrained), L9 5-seed ensemble, L10 smoothing overlay alpha (post-hoc, last).
     `final_test.py` applies the champion's alpha on top of the retrained ensemble exactly as L10 does (test `test_final_costs_and_training_boundary` and `test_overlay_averages_the_ensemble_before_alpha`).
  2. Tuning budget raised from 30 to 50 configurations for ALL learning steps (equal budget kept): about 250 fits for a linear step (seed copies excluded) and 780 for an MLP step.
  3. Limitation (iii) added to PROTOCOL.md and the report: early stopping and configuration selection use the same fold validation block (standard practice per the lecture; the one-time test is the final check).
  4. PROTOCOL.md wording on the frequency step: L8 is retrained at its selected k, the other k rows of every frequency table are frozen-policy evaluations.
  5. Code fixes from the audit: `final_test.py` respects `data.start_year` and the dynamic warm-up (same functions as `tune.py`, test added); the protocol guard also works without `results/trials.csv` (hashes in `results/L*/selection.json`); `evaluate.py` reports `avg_max_weight` from target weights like `metrics.py`; a multi-fold toy test (2 folds x 2 seeds, k=2, alpha=0.5) covers `evaluate_step`.
  6. Found while implementing the start-year step: leading training weeks with no complete feature history are dropped (`tune._investable`), and an industry that loses its data while held (gaps before 1996, e.g. Rubbr) is liquidated into the others as a charged forced trade in the numpy engine. Fixed in the follow-up below: the differentiable training engine applies the identical rule.
- **2026-12-01 (follow-up, no protocol change, hash unchanged), fixed issue: engine parity.** `net_returns_torch` now implements the same rules as `run_backtest`: the forced, charged sale of an industry that loses its data while held (gaps before 1996), the no-trade weeks for k > 1 and the smoothing overlay alpha < 1 (sequential path), and the training loss passes the availability mask. Parity test (`tests/test_backtest.py`): numpy vs torch on real data with k in {1, 2, 4}, alpha in {1, 0.5} and start years 1927, 1950, 1975, 1996 give identical weekly net returns and CE (tolerance 1e-10); the 1927 window contains industries that lose their data while held, and the test shows the forced sale changes the result. This replaces the earlier limitation that training ignored forced sales.
- **2026-12-01, hash `b64745eaff54`** (protocol.yaml + configs/L*.yaml; supersedes `3cdf5b9d61c9`, under which no result was produced), after the second external audit (Gemini re-audit: D1-D7 fixed, two real bugs N1 and N2):
  1. N1: market-state features are an exact no-op for a linear softmax model (a feature that is the same for every industry shifts all scores equally and cancels). New order: L0 1/N, L1 linear, L2 start year, L3 four momentum features, L4 cross-sectional normalisation, L5 volatility, **L6 MLP, L7 market-state features**, L8 rebalancing frequency, L9 seed ensemble, L10 overlay alpha. If the champion before L7 is still linear (MLP rejected), L7 is skipped and recorded as "not applicable: no effect under a linear softmax model" in `results/ladder.csv` and in the table of this file. It is not run.
  2. N2: `cross_sectional_norm` applies only to industry-specific features (momentum, volatility), never to market-state features, which only the train-only Standardizer scales (a weekly rank or z-score of a feature that is constant across industries would make it constant over time too). Test: market-state columns keep their variance across weeks under `rank` and `zscore`.
  3. General no-op guard (`ladder.check_effect`, called before any tuning): a feature step must change the portfolio weights of a probe model of the challenger's class with non-zero parameters (new columns zeroed, or the champion's features swapped back); a seed ensemble of a linear model is refused because linear fits do not depend on the seed. A refused step is recorded by `ladder.record_not_applicable` (decision `not applicable`, with the reason) and the champion stays. Tests: the old N1 situation, the linear ensemble, the CLI path and the ladder bookkeeping.
  4. N3: PROTOCOL.md says that training starts "from the champion's start year (1996 unless L2 selects an earlier year)".
  5. N4: the repository-local git identity of the audit sessions (`Audit <audit@example.com>`, set in the shared `.git/config`) was removed, so new commits use the owner's identity again. The two commits already made under that identity (`0ea5197`, `abae97e`) were not rewritten.
