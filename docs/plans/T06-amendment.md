# T06 — human-authorized v0.10 amendment

Before protocol freeze and before any real OOS evaluation, implement the user's allocation-space
residual amendment. Preserve T06-diagnosis.md and its artifacts as historical evidence.

1. Record the real dev static logits/allocation and lambda boundary selection in HANDOVER.
2. Step A: implement sort-based Euclidean simplex projection and the shared learned/placebo
   allocation map; freeze same-fold static allocations, retaining zero output heads and g-only decay.
   Update protocol v0.10, schema, YAML, AGENTS and TEST_PLAN together.
3. Test projection against enumerated active sets, feasible identity, gradcheck, exact static init,
   near-vertex sensitivity and loss gradients. Adapt only residual-formula model assertions.
4. Re-run lambda calibration unchanged; run the entire unchanged control file and fast suite.
5. Only if sequence fails, Step B initializes learned positions with normal(0,0.02), records that
   protocol field and tests its scale. Re-run the entire control file once. Try nothing else.
6. Record all results and the D-004 supersession in DECISIONS. If all controls pass, finish T06 and
   continue T07. Otherwise retain BLOCKED, commit, push and stop. Verify frozen test paths before
   every commit. No control generator, seeds, thresholds, model sizes, optimizer, epoch grid or
   lambda rule changes.

## Evidence

Executed as recorded below. The old diagnosis is evidence for the human-authorized design-defect amendment,
not an instruction to retain classification (c) after the amendment was explicitly authorized.

Historical diagnostic scripts/artifacts retain their original logit-output interface and must be
reproduced at the diagnosis commit (`bab99b1`), rather than against the amended allocation-output
API. The original T06 task's logit-wrapper wording is superseded by PROTOCOL v0.10 (higher document
precedence); no original task, old diagnosis artifact or frozen judge is rewritten.

Step A preliminary checks: 22 targeted tests pass; all 12 projection/near-vertex tests pass after
adding the separate rounded-anchor case. Fast suite: 143 passed in 48.06 s (before that added
parameter case). Training future-poisoning check: 1 passed in 21.71 s. Lambda recalibration produces
a byte-identical lambda.json: lambda remains 0.5. Formatting, lint, strict mypy and frozen checks pass.

Step A sequence result: Transformer and last-day MLP both have delta Sharpe
-0.000024052067797042387; the strict Transformer > MLP criterion fails. The predeclared Step B
condition is therefore met. Archive the complete Step A run (including noise) before changing the
initializer, so each evidence file has unambiguous source/config hashes.

Step B verification executed every test in the unchanged control file exactly once, in three
independent pytest processes: overfit + last-day (7 tests), sequence (1), noise (1). Each process
has independent RNG state and disjoint test temp paths; `--no-cov` prevents shared coverage-file
writes. Training seeds and numerical settings stay unchanged. This only parallelizes verification;
no result is selected and no failing case is retried. The final fast suite retains normal coverage.

Step A full result: **5 passed, 4 failed in 1013.85 s**, archived in
`scripts/diagnostics/t06_v010_step_a.json`. Failing checks: Transformer/MLP-flat overfit, sequence,
noise (mean -0.08609723114106867; SE 0.03604284218823668). The failure is negative, not positive
alpha; the fixed two-sided threshold is still enforced. Initial allocation/logit sensitivity is
0.471404520791. Step B was applied exactly as predeclared.

## Final Step B result — BLOCKED

**7 passed, 2 failed** across the whole unchanged control file. Both declared steps were exercised;
Step A alone did not fix sequence learning, whereas A+B passes sequence and Transformer overfit.
MLP-flat overfit and the fixed two-sided noise check still fail. No further change or retry was made.

| Check | Step A | Step B (A + positional init) |
|---|---:|---:|
| Linear overfit loss | -0.013941719978073776 | -0.013941719978073776 |
| MLP overfit loss | -0.01484660529822985 | -0.01484660529822985 |
| Transformer overfit loss | -0.004177698780949755 (FAIL) | -0.014859334998012102 |
| Linear-flat overfit loss | -0.01499191992411247 | -0.01499191992411247 |
| MLP-flat overfit loss | -0.004177698780949755 (FAIL) | -0.004177698780949755 (FAIL) |
| Last-day Linear delta Sharpe | 4.362600806139436 | 4.362600806139436 |
| Last-day MLP delta Sharpe | 5.4979512149268 | 5.4979512149268 |
| Sequence Transformer delta Sharpe | -0.000024052067797042387 (FAIL: tie) | 2.084977977774355 |
| Sequence last-day MLP delta Sharpe | -0.000024052067797042387 | -0.000024052067797042387 |
| Noise mean delta Sharpe (20 datasets) | -0.08609723114106867 (FAIL) | -0.08609723114106867 (FAIL) |
| Noise SE | 0.03604284218823668 | 0.03604284218823668 |

Overfit static loss is -0.004177423331876596, requiring learned loss below -0.005177423331876596.
Noise must satisfy absolute mean <= 2 SE = 0.07208568437647336; it fails on the negative side,
not positive alpha. No threshold is relaxed. Near-anchor Jacobian norm is 0.4714045207910317 versus
0.00014084891052854197 for the former logit residual. Exact static initialization, random
brute-force projection comparisons, feasible identity, gradcheck and last-layer loss gradients pass.

Commands and results (Step B, disjoint groups; every control test executed once):

- `uv run pytest tests/integration/test_controls.py -q --tb=short --no-cov -k "overfit or positive_last_day"`:
  6 passed, 1 failed, 2 deselected in 217.76 s (MLP-flat overfit only).
- `uv run pytest tests/integration/test_controls.py -q --tb=short --no-cov -k "positive_sequence"`:
  1 passed, 8 deselected in 361.98 s.
- `uv run pytest tests/integration/test_controls.py -q --tb=short --no-cov -k "negative_noise"`:
  1 failed, 8 deselected in 428.85 s. Parallel-run duration is the maximum group duration.
- `uv run pytest tests/unit/test_allocation.py tests/unit/test_models.py -q --tb=short`:
  24 passed in 20.66 s, including same-seed training, all-parameter gradient flow and position scale.
- `uv run pytest -m "not slow" -q --tb=short`: 145 passed, 27 deselected in 49.26 s.
- `uv run ruff format --check .`, `uv run ruff check .`, `uv run mypy src`: pass.
- Lambda calibration is byte-identical to T04; lambda remains 0.5. Frozen judges and the full
  control file are unchanged. No real OOS data, epoch calibration or protocol freeze is used.

All 20 noise outcomes, every other control outcome, protocol/source hashes and Jacobians are in
`scripts/diagnostics/t06_v010_step_a.json` and `scripts/diagnostics/t06_v010_step_b.json`.
The B archive also compares all seven non-Transformer artifacts against A. The evidence archiver
refuses to overwrite an existing archive. Stop with BLOCKED; do not continue T07.
