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
- Known limitations (accepted): a deterministic fit failure (`ValueError` from `fit`) aborts the step and needs an amendment; `git_commit` in `trials.csv` has no dirty flag; the estimate for L2-L7 needs the previous step to be decided (for planning, rough wall times were measured with hypothetical champions: L1-L3 under 1 min, L4 about 9 min, L5 and L7 under 1 min, L6 about 4 min with 5 workers).

## Ladder decisions (written automatically by `ladder.py`)

<!-- LADDER-AUTO-START -->
<!-- LADDER-AUTO-END -->

## Protocol amendments

None.
