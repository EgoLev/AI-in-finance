STUDY 2 STAGE 2: implementation through freeze and launch preparation. Read AGENTS.md, HANDOVER.md
and docs/study2/* first. Human review of stage 1 is done. Record D-060 [human] with all decisions
below before any work. Do NOT launch any real walk-forward run; stop when everything is ready for
human launch. Study 1 (v1.1) stays untouched.

== D-060 human decisions ==

1. Lean scope (stage-1 estimate ~430 h does not fit the 2026-12-06 deadline):
   a. All Study 2 runs use seeds 0-4 (all models). The A1-vs-A comparison uses Study 1's saved seed
      0-4 ensemble (computed only in the final comparison step from committed final paths) and also
      reports Study 1's 10-seed ensemble for reference.
   b. Lean LSTM volatility forecaster: training series = French daily market + 10 industry portfolios
      (from 1926) + primary ETFs; training windows sampled every 5th trading day; at most 20 epochs
      with the same dev-only checkpoint rule; one layer, hidden 32, 60 days; float32 for the
      forecaster only (decided now, before any result). Controllers and the simulator stay CPU
      float64. Annual causal cross-fitting as drafted; pre-registered HAR fallback unchanged.
      Target total forecaster cost <= 4 h; if the first measured fit implies more, stop and report
      instead of changing the spec.
   c. Sealed confirmation K = A1b design with sleeve C = EWJ only, Linear + Transformer, seeds 0-4.
      The pooled forecaster is applied to EWJ at inference without retraining. EWU and EWC stay
      sealed and unused (reported as registered, not executed).
   d. A1c stays pre-registered with fixed literature defaults and no dev selection: sleeve A =
      long-only multi-horizon momentum (mean of 1/3/6/12-month signals, each volatility-scaled,
      positive scores only, inverse-volatility weights, per-asset cap 0.25, rest SHY); sleeve B =
      inverse-volatility over the nine ETFs, cap 0.25. A1c runs only after A1a, A1b and K are
      complete and only if the human launches it; otherwise it is reported as registered but
      unexecuted. This replaces the 2026-11-28 condition.
   e. Holm families as drafted, with K reduced to one market.
   f. Fast-suite target relaxed from 60 s to 90 s on branch study2; no test may be weakened.

2. Runtime authority: like D-040, each Study 2 run may exceed 8 h and run in several human-launched
   sessions. Runs may execute on different team machines: each run entirely on one machine, with
   host, CPU, GPU (if used), torch version and free RAM recorded in its manifest. The agent never
   starts a real run.

3. GPU (human checked 2026-11-22): NVIDIA GeForce RTX 3050 4GB Laptop GPU (25 W power cap), driver
   555.97, CUDA 12.5 supported; also Intel Iris Xe (not used).
   - Only the lean LSTM forecaster may use the GPU. Controllers (A1a, A1b, K, A1c), their
     calibration, the simulator and all Study 1 code stay CPU float64.
   - Use a CUDA 12.4 PyTorch build in a separate optional extra or separate environment. The
     default CPU environment and Study 1's resolution must stay byte-identical; verify this.
     Keep batches within 4 GB VRAM.
   - GPU settings: float32, torch.use_deterministic_algorithms(True), CUBLAS_WORKSPACE_CONFIG set,
     fixed seeds. Verify that two runs of the same forecaster fit are bit-identical; if not, or if
     the CUDA setup cannot be added cleanly, use CPU float32 for the forecaster and record why.
   - Record GPU model, driver, CUDA and torch versions in every forecaster manifest. State in the
     protocol that GPU results are reproducible on the same GPU type only.
   - Scheduling: forecaster fits (GPU) may run at the same time as the A1a walk-forward (CPU),
     because A1a does not use risk forecasts. Size the CPU worker pool from free RAM after the GPU
     process has started (the CUDA context also uses system RAM).

4. Stop/start and RAM for every long step: forecaster fits, controller calibration, controls, the
   scratch fold and every walk-forward run use the T10 pattern:
   - one start/resume command; atomic exclusive per-unit outputs (per seed, fold or fit); resume
     skips completed units and redoes unpublished ones;
   - Ctrl+C, window close or -Stop terminates the full process tree; read-only status command;
     single-instance lock; idle sleep prevented only while running; progress log; per-session
     manifest;
   - workers maximized from free RAM at each unit start with the existing rule (measured peak plus
     25% headroom, 1 GiB reserve, ceiling 11, one torch thread per worker). Measure the peak RAM of
     the new forecaster and of 4-sleeve controllers; do not assume Study 1 values.
   - Tests: interrupt and resume each new step type on synthetic data and check bit-identical
     results versus an uninterrupted run; one/two-worker identity.

== Implementation (PLAN.md tasks, all stage-1 leakage guards and tests apply) ==

- Features, sleeve D, 1/N anchors, risk inputs, VIX alignment, lean forecaster with EWMA/HAR
  benchmarks and the HAR fallback rule.
- Controls: Study 1 controls for A1a/A1b; nonlinear GARCH forecaster control (decides LSTM vs HAR
  fallback); risk control (A1b must beat its anchor in CEQ where volatility is predictable and
  returns are not, A1a must not); noise control; trained-state future poisoning for forecaster and
  controllers; one/two-worker equivalence. A failed control is a hard stop: record and stop, never
  repair or retry.
- Dev-only calibration (data up to 2012) for A1a and A1b with the registered grid.
- Freeze the full Study 2 protocol (hash, lock, tag study2-freeze) after calibration and controls.
- Launch preparation: per-run launcher and status commands (forecaster, A1a, A1b, K, optional A1c)
  reusing the T10 scripts; each walk-forward run compares its first fold byte-for-byte against a
  scratch fold as in T10. K stays sealed until the human runs an explicit unseal command after A1a
  and A1b are complete.
- Runtime estimate per run from one measured scratch fold of A1b and one measured forecaster fit
  (like T09). If A1a + A1b + K exceeds 40 h at 10 GiB free RAM, stop and report options; do not
  change the frozen spec.

Long steps that must finish before freeze (forecaster control, controls, calibration) may be run by
you with the launcher if each is expected under 2 hours; anything longer goes to HUMAN ACTION.

== Finish ==

Quality gates, commit, push branch study2. Put "## HUMAN ACTION: Study 2 runs" at the top of
HANDOVER with, for every long step in order (forecaster on GPU in parallel with A1a on CPU, then A1b,
then unseal and K, optional A1c): exact start, stop, resume and status commands, runtime estimates,
which runs may go to other machines, and RAM tips (close VS Code and browsers, laptop plugged in, lid
open). Then stop.
