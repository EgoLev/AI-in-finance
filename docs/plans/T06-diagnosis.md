# T06 diagnosis — synthetic sequence control

Status: diagnostic replay complete; classification **(c)**. `src/` remains unchanged from `07938f9`.

Authorized scope: defect finding on the existing synthetic control, before protocol freeze. No real
out-of-sample performance is inspected. Keep the signal, threshold, architecture, optimizer and epoch
grid fixed. Report every registered checkpoint; do not select one from these diagnostic results.

1. Reuse the exact control generator (seed 19, sequence signal) and chronological 160/96 split.
2. Audit raw information, a train-only normalization/clipping probe and production sequence ordering.
   The existing control directly supplies raw tensors; the normalization probe is an audit only.
3. Fit the static benchmark once. Train a linear oracle on the directly exposed lag-ten row with the
   same objective, simulator, optimizer and 1,000-epoch budget.
4. Replay the unchanged Transformer training, recording gradients at steps 0/1/10/100, both split
   losses and delta Sharpe at 100/300/1000, positional norms and batch independence in eval mode.
5. Extract last-token attention in eval mode after training, without changing the training forward.
6. Classify exactly one cause (control defect / implementation defect / registered design unable to
   learn). Fix only a demonstrated defect within the user's bounds, with regression tests and a
   decision entry; otherwise retain the blocker, commit, push and stop.

Reproduce: `uv run python scripts/diagnostics/t06_sequence.py`.
Complete machine-readable evidence: `scripts/diagnostics/t06_sequence.json` (including source hashes,
per-parameter gradients, all attention positions/heads, both splits and every epoch checkpoint).

## Findings

### 1. Information and ordering — pass

The original control feeds its raw `[256,60,35]` tensors directly to the trainer. It has no
normalization stage. That fact is recorded rather than silently changing the experiment.
An additional audit applies the existing production Normalizer, fitted on the 9,600 training
rows only, then clips at the protocol limit and reconstructs sequences with `build_inputs`.

- Lag ten is zero-based row 49; the decision is row 59. Reconstruction preserves every raw value
  and the last row equals the decision day's feature vector.
- Raw planted values are exactly -1 and +1. After train-only z-scoring/clipping they are -5 and +5,
  preserving every sign. The raw last-day vector is zero; its normalized version is constant across
  samples (maximum cross-sample range zero), so the signal remains absent from the last-day input.
- This normalization probe is an information audit, not the input used for training the diagnostic
  replay. No extra scaling or clipping is introduced into the fixed control.

### 2. Direct-lag linear oracle — pass

The oracle sees the existing lag-ten row directly and uses the existing linear model, same fitted
static logits, loss, simulator, AdamW settings, seed 0 and 1,000 epochs. Its OOS delta Sharpe is
**+3.2433654317648593**; training delta Sharpe is +4.931930132740636. OOS loss improves from
0.0007062436696939174 to -0.009610062369003585. The planted signal, outcome alignment and objective
therefore support learning; the failure is not explained by missing predictive information.

### 3. Batch independence and inference — pass

Inference uses `eval()` and `no_grad()`. At initialization the three sampled single-sequence outputs
equal their full-batch outputs exactly. After training, the maximum logit difference is
**1.7763568394002505e-15**, below 1e-12. Source inspection confirms `batch_first=True`, correct
pre-LN encoder wiring, all sequence rows supplied to the Transformer and last-token pooling.
Dropout is disabled at inference.

### 4. Positional embedding — initialized and updated

The learned embedding is not zero. It uses the standard `nn.Embedding` initialization:
initial norm **43.426844078668154**, sample std **0.9912631420342618**; final norm
**43.006207340016076**, sample std **0.9816611533934537**; change norm **0.43744677833444606**.
Initial positional RMS is 0.9910775876310922 versus projected raw-input RMS 0.12051027731089047.
This scale disparity is a conditioning observation, not proof of an implementation error. The
protocol specifies a learned embedding but does not prescribe its initialization distribution.
Changing to normal(0,0.02) just to obtain a better control result would select a new initialization
after seeing the outcome. No such change was made.

### 5. Gradient norms — connected, but weak

These are L2 norms before clipping, measured from the actual training backward passes. Step k
means k optimizer updates have already completed. No extra stochastic forwards were inserted.

| Parameter group | Step 0 | Step 1 | Step 10 | Step 100 |
|---|---:|---:|---:|---:|
| Input projection | 0 | 7.740e-10 | 7.011e-9 | 4.222e-9 |
| Positional embedding | 0 | 6.977e-10 | 6.134e-9 | 3.792e-9 |
| Attention | 0 | 1.193e-9 | 1.269e-8 | 8.621e-9 |
| Feedforward | 0 | 3.651e-9 | 2.789e-8 | 2.422e-8 |
| Layer norms | 0 | 3.567e-10 | 3.204e-9 | 2.663e-9 |
| Hidden head | 0 | 5.996e-9 | 4.977e-8 | 2.653e-8 |
| Zero-initialized output head | 6.432e-7 | 6.092e-7 | 5.448e-7 | 6.955e-8 |

Zero upstream gradients at step 0 follow directly from the required zero output layer. Every group
receives gradients after the first update. There is no detached or omitted sequence pathway.

### 6. All registered epoch checkpoints — diagnostic only

Loss is the same weekly net mean-variance objective, evaluated with exact turnover. The smooth
training-objective values are also in the JSON and differ only at floating-point scale.

| Epochs | Train loss | Train delta Sharpe | OOS loss | OOS delta Sharpe |
|---|---:|---:|---:|---:|
| 100 | -0.002280349074705491 | -1.5790989879915784e-5 | 0.0007064627926879817 | -2.2352864368482828e-5 |
| 300 | -0.0022803579227535934 | -1.6913085300496178e-5 | 0.0007064766468705423 | -2.3873859525708196e-5 |
| 1000 | -0.0022803587394138033 | -1.7028934079399427e-5 | 0.0007064780113676450 | -2.4028685997157240e-5 |

Static train loss: -0.002280190041801606; static OOS loss: 0.0007062436696939174.
The 1,000-epoch replay reproduces the original failed delta Sharpe exactly. No epoch was selected.

### 7. Last-token attention after training

The JSON contains average attention for **all 60 positions**, separately for train/OOS and each of
the four heads. OOS averages sum to 1. The planted position 49 receives **0.010835580042735262**,
below uniform attention 1/60 = 0.016666666666666666. The largest mean weight is at unrelated position
53 (**0.04905994122628236**). Attention has not learned to concentrate on the planted location.
All per-position means are also in `scripts/diagnostics/t06_attention.csv`. Regenerate the plot with
`uv run python scripts/diagnostics/render_t06_attention.py` (no training).

![Measured last-token attention](../../scripts/diagnostics/t06_attention.png)

## Classification — exactly (c)

**No demonstrated control-design or implementation defect: the registered design fails to learn
this fixed synthetic sequence signal within the registered training budget.** This is an empirical
statement about the fixed generator/seed/budget, not a claim of architectural impossibility.

The fitted static logits are [5.632637755573944, -4.531285786285186, -4.268694760883159], giving
allocation [0.9999113642145661, 0.00003853235879223235, 0.00005010342664167602]. Thus the residual
starts close to a softmax vertex. Training finds a tiny in-sample gain by further concentrating into
the already dominant sleeve, rather than learning delayed timing. At 1,000 epochs its mean OOS
dominant-sleeve weight is 0.9999999236531356 and its cross-sample std is only **3.3088362997766213e-10**.
Weak gradients, diffuse attention and the dominant positional representation are consistent with
poor optimization conditioning around this saturated starting allocation. They do not reveal a
wrong axis, missing signal, broken gradient, zero positional embedding or inference dropout bug.

The near-static allocations do not mean that the implementation slices away the sequence. They
reflect an effectively constant, more concentrated allocation despite a connected sequence pathway.
The direct-lag oracle can exploit the signal, but that does not establish that attention can learn it
under these particular initialization and optimization conditions.

No permitted defect fix is justified by the evidence. Source, protocol, generator and assertions
remain unchanged. The existing positive-control blocker remains; T07 must not start. Both final
verification commands requested by the user have completed; results follow.

## Final verification

- `uv run ruff format --check .`: 69 files already formatted, including both diagnostic scripts.
- `uv run ruff check .`: passed.
- `uv run mypy src`: passed, 27 source files.
- `uv run pytest -m "not slow" -q --durations=5`: **132 passed, 27 deselected in 46.38 s**.
  The 30 existing pandas deprecation warnings originate from unchanged frozen accounting tests.
- `uv run pytest tests/integration/test_controls.py -q --tb=short` (no fail-fast):
  **8 passed, 1 failed in 861.05 s**. Only `test_positive_sequence` fails, with the exact original
  Transformer/MLP deltas. All five overfit checks, both last-day positives, and the noise control pass.
- Noise over all 20 datasets: mean delta Sharpe **-0.09268476894287789**, SE
  **0.04688568969572983**; absolute mean is below 2 SE = 0.09377137939145966. This passes the fixed
  criterion; it is not a positive-alpha finding. Every seed result is retained in
  `scripts/diagnostics/t06_controls.json`, together with the other control outcomes.
- `git diff --check`, both frozen-test comparisons (HEAD and working tree), and the source/protocol/
  control diff checks pass. Diagnostic before/after source SHA256 maps are identical.
- No fixes, altered seeds, alternative initializers or altered thresholds were tried. Classification
  remains exactly **(c)**. Retain BLOCKED, commit and push this diagnosis, then stop.
