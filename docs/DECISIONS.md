# Decision Log

Lightweight architecture/research decision records. Newest last. Each entry is immutable once
**Accepted**; to change a decision, add a new entry that supersedes it.

Format: `D-NNN · date · status (Proposed | Accepted | Superseded by D-xxx) · decision · rationale · consequences`.

---

**D-001 · 2026-11-19 · Accepted · Expanding-window walk-forward (2013 → cutoff) is the primary evaluation.**
Rationale: a single 2021–2026 test (~5.9 years) cannot detect realistic Sharpe differences between highly
correlated policies; walk-forward roughly doubles out-of-sample length and mirrors deployment.
Consequences: annual refits of the normalizer, static-optimal and every learned model.

**D-002 · 2026-11-19 · Accepted · Primary benchmark is static-optimal (same loss, refit per fold), not equal weight.**
Rationale: separates the static-tilt effect (EW vs static) from the timing effect (static vs dynamic).
Without it, a model that only learned a bond tilt from the 2006–2020 bond bull market looks like "AI".

**D-003 · 2026-11-19 · Accepted · Sleeves redesigned (v3): A = time-series momentum, B = inverse-vol, C = 100 % SPY.**
Rationale: v2 sleeves were all ≥ 40 % SHY and two of them were momentum-gated equity beta.
Consequence: A equals B whenever all three assets are active and no cap binds; the controller effectively
chooses (i) equity level and (ii) trend filter on/off. Report the `q_A == q_B` frequency.

**D-004 · 2026-11-19 · Accepted · Learned controllers are residual policies `z = b* + g_θ(x)`, with zero-initialized last layer and weight decay on g_θ only.**
Rationale: softmax(0) = equal weight, so plain regularization would shrink models toward EW rather than
toward the benchmark, which would contaminate the timing comparison. With residuals, any deviation from
static-optimal is learned timing.

**D-005 · 2026-11-19 · Accepted · Primary linear and MLP baselines use last-day features; flattened 60-day variants are secondary.**
Rationale: the last-day vector already contains the 21/63/126-day indicators. Flattened inputs (2,100
dimensions) on ~350–1,000 training weeks would make the "simple" baselines the most overfit models.

**D-006 · 2026-11-19 · Proposed · Mean-variance loss with λ fixed by a target-volatility rule on dev data; CEQ is co-primary with Sharpe.**
Rationale: direct Sharpe optimization is unstable on short noisy sequences; CEQ is exactly what the loss
optimizes (DeMiguel, Garlappi & Uppal 2009 evaluate with Sharpe, CEQ and turnover).
Open: target vol 10 % (confirm at freeze).

**D-007 · 2026-11-19 · Proposed · γ (extra turnover penalty) = 0 in the primary experiment.**
Rationale: costs are already deducted inside net returns; one fewer hyperparameter.

**D-008 · 2026-11-19 · Accepted · Vectorized float64 simulator, full-batch training, one simulator for training and evaluation.**
Rationale: post-trade weights equal the target, so drift and turnover depend only on (p_{t−1}, R_{t−1}, p_t)
and can be computed for all weeks at once. This removes the sequential training loop and the risk of two
inconsistent accounting implementations.

**D-009 · 2026-11-19 · Accepted · Seed-ensemble (mean allocation over seeds 0–9) is the primary learned model; fixed epochs from dev calibration; no early stopping in walk-forward.**
Rationale: per-fold early stopping on ~1 year of validation selects noise; ensembling reduces variance.

**D-010 · 2026-11-19 · Accepted · Total returns are built from raw prices plus dividends; vendor Adj Close only for cross-checks.**
Rationale: open-to-open execution needs open prices with explicit dividend handling; vendor adjustment
conventions can change silently.

**D-011 · 2026-11-19 · Proposed · Sleeve A sends excess above the 60 % cap to SHY (no redistribution); sleeve B redistributes by water-filling.**
Rationale: keeps A defensive when few assets trend and makes A differ from B more often.

**D-012 · 2026-11-19 · Accepted · Placebo null (random AR(1) timing around b*) and a paired stationary bootstrap are the inference tools.**
Rationale: the placebo gives an empirical noise floor for ΔSharpe in this exact setup; the paired bootstrap
preserves the dependence between policy and benchmark.

**D-013 · 2026-11-19 · Accepted · The data snapshot is committed to git with sha256 hashes.**
Rationale: yfinance is unofficial and adjusted histories change; graders must be able to reproduce
without network access.

**D-014 · 2026-11-19 · Accepted · Weekday robustness: required for non-neural policies, optional for neural retraining.**
Rationale: rebalance timing luck mostly lives in the sleeves themselves; neural retraining for five weekdays
multiplies compute by five.

**D-015 · 2026-11-20 · Accepted · Spec-driven agent workflow.**
Decision: the documents (PROTOCOL, TEST_PLAN, AGENTS, this log) are the spec; chat instructions never
override them. Work is sliced into small tasks (M2a/M2b, M4a/M4b/M4c, M6a/M6b). For the critical core
(schedule, simulator, features) tests with hand-computed expected values are written and human-approved
before the implementation and are then frozen for the implementing agent. Ceremony is matched to risk.
Rationale: agents follow detailed written specs well and guess intent badly; tests can only be the judge
if a human has checked the judge.

**D-016 · 2026-11-20 · Accepted · M0 config and historical-view interfaces.**
Decision: initialize `configs/protocol.yaml` verbatim from Appendix A, as explicitly requested
by the human in the M0 task. Keep `frozen: false`, nullable calibration values, and the research
document unchanged. All config models forbid extra keys and are frozen; sequence fields use
tuples so their contents cannot be mutated. `aatc protocol lock` only writes a sibling hash
after a human sets `frozen: true`; it never sets that flag or chooses calibration values.
MarketData owns copied frames. DataView contains only rows through its inclusive decision
close; per-ticker `.loc`, `.iloc`, row and date-slice access reject explicit future bounds.
Positional indexing is relative to visible history, and open-ended slices expose only that
history. Exported pandas results are detached historical copies. Windows require the full
requested history. Auxiliary ticker calendars may differ; M1 handles IRX alignment/staleness.
Rationale: preserve the draft research design while making accidental future access and
shared-data mutation observable in M0 tests. The human approved the M0 implementation plan.
Consequences: decision code uses DataView; full snapshot exports are for I/O and causal
vectorized code. No research parameter, return calculation, or finance model is introduced.
