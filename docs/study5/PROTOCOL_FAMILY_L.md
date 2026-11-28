# Study 5 Addendum: Secondary Classical ML Family L (D-119)

Status: **Freeze L-A**, hash-locked independently in `configs/study5_family_l.lock` (D-119).
**Pre-test (1990-1999) and test (2000-2025) remain strictly unopened.** Core Study 5 files
(`configs/study5.yaml`, `docs/study5/PROTOCOL.md`, `configs/study5.lock`, all Freeze B recipes,
and the D-118 `controls` verdict) are completely untouched.

## 1. Motivation and scope

To complete the course model-complexity ladder (as in Gu, Kelly & Xiu 2020) on the French 49-industry
panel (1926-2025):

`1/N (B0)` -> `Market (B1)` -> `Static-optimal (B2)` -> `Ridge (L1)` -> `HistGradientBoosting (L2)` -> `RandomForest (L3)` -> `Pooled MLP (A1 / A1-S)`

Family L is a **pre-registered secondary family** with its own Holm adjustment over six tests. It
never alters primary hypotheses H1-H3, Family M, Family S, or any Freeze B recipe, and it cannot
rescue a primary non-rejection.

## 2. Inputs, timing and models

Every Family L model uses the exact same weekly panel, close-to-close timing, 252-day embargo,
expanding training windows, active-industry rule, exact-month lagged macro features, and fold-fixed
training standardisation as A1 (`alloc_inputs(panel, rows, stats, regime=False)`, 12 features per
active industry-week). Pooled tabular training stacks all active `(w, i)` observations in the
embargoed training rows (`float64`) with next-week holding return `panel.ret[w, i]` as target.

| Task | Model (`scikit-learn`) | Hyperparameter grid (`tuning_l`, data <= 1989) | Fixed settings | Seeds (tune / ens) |
|---|---|---|---|---|
| **L1** | `Ridge` | `alpha_per_obs`: `[0.001, 0.01, 0.1, 1.0, 10.0]` (`alpha = alpha_per_obs * n_obs`) | `fit_intercept=True`, `solver="cholesky"` | `[0]` / `[0]` (deterministic) |
| **L2** | `HistGradientBoostingRegressor` | `max_iter`: `[50, 100, 200]` x `learning_rate`: `[0.03, 0.1]` x `max_leaf_nodes`: `[7, 15]` | `loss="squared_error"`, `min_samples_leaf=100`, `l2_regularization=1.0`, `early_stopping=False`, `max_bins=255`, 1 thread | `[0, 1, 2]` / `[0, 1, 2, 3, 4]` |
| **L3** | `RandomForestRegressor` | `max_depth`: `[3, 5, 7]` x `max_features`: `[0.33, 0.67]` | `n_estimators=200`, `min_samples_leaf=100`, `max_samples=0.5`, `n_jobs=1` | `[0, 1, 2]` / `[0, 1, 2, 3, 4]` |

Scaling `L1`'s Ridge penalty by `n_obs` (`alpha = alpha_per_obs * n_obs`) keeps shrinkage strength
scale-invariant between the 20-asset synthetic controls (~20k rows) and the 49-industry panel
(~120k-235k rows). Seed ensembling averages the per-seed weight matrices (`ensemble_weights`, same
as A1 and Family M; L1 is closed-form deterministic with seed 0, like B2).

## 3. Fixed predict-then-allocate rule (never tuned)

For each decision week `w` with active industry set `A_w` (`N_w = |A_w|`) and predictions `y_hat_{w,i}`:

1. Cross-sectional rank over active industries (average ties, identical to `panel.py`):
   `s_{w,i} = (rank(y_hat_{w,i}) - 1) / (N_w - 1) - 0.5` for `i in A_w` (`0` if `N_w <= 1`).
2. Fixed rank-tilt around `1 / N_w` with `allocation.tilt_strength` (`tau = 4.0`), followed by exact
   Euclidean simplex projection `Pi_Delta` (Duchi et al. 2008, `aatc.models.allocation.project_simplex`):
   `a_raw_{w,i} = (1 + tau * s_{w,i}) / N_w` for `i in A_w`; `a_w = Pi_Delta(a_raw_w)` on `A_w` and
   `0` on inactive industries.

Constant predictions yield `s_{w,i} = 0` and exact `1/N` weights. All paths are simulated through the
single Study 5 simulator `aatc.study5.simulator` at `kappa = 5` bp (R6).

**Stated limitation (fixed vs end-to-end allocation):** L uses a fixed, bounded predict-then-allocate
tilt while A1 learns weights end-to-end, so A1-vs-L contrasts mix model class and allocation rule.

## 4. Tuning (`tuning_l`, data <= 1989) and Freeze L-B

`tuning_l` runs 59 units (5 L1 + 36 L2 + 18 L3) on the exact same 1927-1979 inner training / 1980-1989
settled validation split (252-day embargo) as core `tuning`. Selection criterion: smallest mean
validation `-CEQ` of exact-cost (5 bp) net returns over tuning seeds. Deterministic tie-breaks
(simpler / stronger regularisation first):

- **L1:** larger `alpha_per_obs`.
- **L2:** smaller `max_iter`, then smaller `max_leaf_nodes`, then smaller `learning_rate`.
- **L3:** smaller `max_depth`, then smaller `max_features`.

Selected recipes are written into `configs/study5_family_l.yaml` (`tuned:`) and hash-locked as
**Freeze L-B** in `configs/study5_family_l.lock` via `scripts/study5_freeze_l.py --apply`.

## 5. Synthetic controls (`controls_l`)

`controls_l` runs 120 units (20 replicates x 3 tasks x `{noise, planted_alloc}`) using the exact same
synthetic generator (`controls.generator.planted_ic = 0.10`, owner-approved post-failure amendment
D-118; see the scientific correction in `docs/study5/D-118-correction.md` and D-120 noting that the
original `0.05` control was achievable by diversified policies such as `softmax_4_rank21d` at 98%
pass rate and no further recalibration is permitted), embargo, 5 bp simulator, paired bootstrap, and
pass/fail criteria as core `controls`:

- **Positive control (`planted_alloc`):** beats `1/N` (`p < 0.05`) in at least 80% (16/20) of replicates.
- **Noise control (`noise`):** mean `delta_ceq` over replicates `<= +2 SE`.
- **Future poisoning (unit tests):** corrupting all data after a cutoff date leaves L1, L2 and L3
  predictions and weights up to the cutoff bit-identical.

`controls_l` uses each task's frozen Freeze L-B recipe and writes `results/study5/runs/controls_l/verdict.json`
and `verdict_meta.json` bound to `configs/study5_family_l.lock`. A failing L model is excluded and
reported as excluded; it never triggers hard stop `S5-1` (which applies to A1 and F1 only).

## 6. Secondary hypotheses (Holm family L) and complexity ladder

Six one-sided tests at level 0.05 with their own Holm adjustment (`inference.holm_family_l`), using
the exact same paired stationary bootstrap indices as H1 (mean block 8, 5,000 draws, seed 12345) and
one-sided percentile `p = (1 + #{Delta* <= 0}) / (B + 1)`:

| ID | Hypothesis (one-sided) | Statistic |
|---|---|---|
| `HL1_B0` | Ridge L1 beats 1/N | `CEQ(L1) - CEQ(B0)` |
| `HL2_B0` | HistGradientBoosting L2 beats 1/N | `CEQ(L2) - CEQ(B0)` |
| `HL3_B0` | RandomForest L3 beats 1/N | `CEQ(L3) - CEQ(B0)` |
| `HA1_L1` | Pooled MLP A1 beats Ridge L1 | `CEQ(A1) - CEQ(L1)` |
| `HA1_L2` | Pooled MLP A1 beats HistGradientBoosting L2 | `CEQ(A1) - CEQ(L2)` |
| `HA1_L3` | Pooled MLP A1 beats RandomForest L3 | `CEQ(A1) - CEQ(L3)` |

Exclusions: an excluded `Lk` makes `HLk_B0` and `HA1_Lk` untestable (`p = 1`, retained in the 6-test
Holm family); an excluded `A1` makes `HA1_L1`..`HA1_L3` untestable while leaving `HL1_B0`..`HL3_B0`
testable. Hard stops `S5-2` (`Delta Sharpe > 0.5` vs B0) and `S5-4` (49 active industries, 0 missing
holding returns) apply to L1, L2 and L3. `RESULTS` reports the full complexity ladder table
(`ladder_summary.csv`): `B0`, `B1`, `B2`, `L1`, `L2`, `L3`, `A1`, `A1S`, and Family M variants.

## 7. Environment isolation (Option 1)

`scikit-learn` is installed in `environments/study5-family-l/` (mirroring `environments/study2-forecaster/`),
with `constraint-dependencies` pinning all shared packages to exact version parity with root `uv.lock`
(enforced by unit test). Root `pyproject.toml`, `uv.lock`, and `docs/study2/freeze.json` are untouched.
