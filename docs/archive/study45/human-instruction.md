> **Archived design - never executed; kept for the record.** See [docs/INDEX.md](../../INDEX.md). (Moved to `docs/archive/` in D-128.)

# Human instruction for Studies 4 and 5 (verbatim, with the five approved additions)

New phase: Studies 4 and 5, extensions of this project's question "does deep learning improve
portfolio decisions versus simple rules?". Studies 1-2 failed for lack of data and signal; these
studies meet the conditions the course names for deep learning (plentiful or simulable data).
Study 3 (A2) draft stays parked, untouched. STAGE 1 ONLY: protocol drafts, data acquisition and
audits, feasibility; NO training. Use sub-agents in parallel (exclusive files, only the lead commits)
and the Codex plugin as reviewer after each part, as in the previous phase. New branch "study45"
from study2. Continue decision numbering. Studies 1-3 files, results and tags stay untouched.

== Study 4: cross-sectional allocation across 49 industries ==
- Data: Kenneth French 49 industry portfolios (monthly; daily already in the repo, verify consistency),
  risk-free rate; Welch-Goyal predictor data (Amit Goyal's website): dividend-price, earnings-price,
  book-to-market, T-bill, term spread, default spread, net equity expansion, inflation (lagged one
  month for publication), stock variance; FRED BAA-AAA if needed. Snapshot with hashes. Document
  publication lags and use only information known at each month end.
- Characteristics per industry, monthly, from returns only: momentum 12-2, 1-month reversal,
  12-month volatility, market beta (60m), idiosyncratic volatility, max daily return, plus their
  interactions with the macro state variables as in Gu, Kelly and Xiu (2021).
- Models: linear baseline (pooled OLS on the same inputs), IPCA (Kelly, Pruitt, Su 2019) as the
  strong linear factor baseline, MLP, conditional autoencoder (Gu, Kelly, Xiu 2021, "Autoencoder
  asset pricing models"), and, for continuity with A1a, the project's residual simplex controller
  over the 49 industries anchored at 1/N with the project's loss.
- Non-stationarity: macro state inputs; training window chosen on validation from a pre-registered
  set {expanding, rolling 30 years, exponential recency weights with half-life 10 or 20 years};
  ablation without macro states; results by decade.
- Splits: train from the first full feature year to 1974, validation 1975-1989, test 1990-2026
  walk-forward with annual refits (expanding or the selected window).
- Hyperparameters: random search on validation only, fixed budget (propose ~60 configurations x
  3 seeds), early stopping on validation; final 10-seed ensembles. Full search space published.
- Portfolios: pre-declared rules: long-short top-minus-bottom decile by predicted return, and long-
  only tilt from 1/N toward predicted winners; monthly rebalancing; costs 10 bp one-way (sensitivity
  5/20 bp). Metrics: out-of-sample predictive R2 (Gu-Kelly-Xiu definition), Sharpe, CEQ, max
  drawdown, turnover; paired stationary bootstrap and the project's placebo approach.
- Success criterion, pre-declared: primary = conditional autoencoder ensemble beats the best linear
  baseline (IPCA or OLS, whichever validates better) in out-of-sample R2 and in long-short Sharpe,
  with paired CI excluding zero for Sharpe; secondary = long-only tilt beats 1/N. A positive Sharpe
  alone does not count as success.
- Controls: synthetic data with a known nonlinear characteristic-state interaction (the autoencoder
  must beat linear), pure noise (no gain), future poisoning.
- Sealed confirmation: an international universe from the French library (e.g. developed ex-US
  portfolios; verify availability and history), downloaded sealed (hashes, counts, dates only).

== Study 5: deep hedging of the equity sleeve ==
- Same principle as the project: a network trained end to end on hedged P&L after costs through a
  differentiable simulator (Buehler, Gonon, Teichmann, Wood 2019).
- Task: hedge a short 30-trading-day at-the-money call on an SPY-like underlying with daily
  rebalancing and proportional costs in {0, 5, 10, 50} bp.
- Simulator: GBM and Heston; parameters estimated only from SPY daily returns and VIX up to 2012
  (document the estimation). Domain randomization over calm and crisis parameter ranges; the network
  receives the current implied-vol proxy as an input.
- Objective: CVaR 95% of hedged P&L (alternative: entropic risk; choose one now). Baselines: no
  hedge, Black-Scholes delta, Whalley-Wilmott no-trade band.
- Positive control: at zero costs the network must match Black-Scholes delta within a pre-declared
  tolerance. Success criterion, pre-declared: at costs > 0 the network ensemble has lower CVaR than
  the best classical baseline, with CI excluding zero, on fresh simulated test paths.
- Robustness/confirmation: held-out parameter regimes, and a backtest on real SPY paths 2013-2026
  (option priced at inception from the VIX level), evaluated once after freeze.
- Training on the RTX 3050 (float32, deterministic, isolated environment as in Study 2) is allowed.
- Hyperparameters on validation paths only, fixed budget, published search space, 10-seed ensemble.

== Both studies ==
- Launcher pattern from Studies 1-2 (start/stop/resume/status, atomic units, RAM-maximized workers,
  human launch only). Multi-day training is acceptable; estimate runtimes per stage.
- Write docs/archive/study4/PROTOCOL.md, docs/study5/PROTOCOL.md (drafts, not frozen), PLAN.md for each, a
  data audit report per dataset (units, missing values, publication lags, date ranges), and the
  runtime estimates. Codex review of each protocol and the data audits; record reviews.
- Commit, push study45 (push.py), put "## Studies 4-5 stage 1: human review needed" at the top of
  HANDOVER and stop. End with a short Slovak summary: open questions, runtime estimates, and the
  decisions needed from the human.

== Additions approved with the plan (2026-11-23) ==
1. Study 4: add the naive industry-momentum rule as a pre-declared simple baseline (sort by momentum
   12-2 only, same long-short and long-only portfolio rules, no learning). Report it next to OLS/IPCA.
   The primary success criterion stays CAE vs the best linear baseline, but RESULTS must also state
   whether CAE beats the naive momentum rule (paired CI), as a registered secondary contrast in the
   Holm family.
2. Study 4: pre-register reporting by subperiod 1990-1999 and 2000-end of data (post-publication of
   industry momentum, Moskowitz and Grinblatt 1999; McLean and Pontiff 2016), in addition to decades.
3. Study 5 positive control: "not worse than Black-Scholes delta CVaR by more than 2%" (being better
   at zero cost is allowed because of discrete hedging), plus the hedge-ratio tolerance as drafted.
4. Sealed confirmation for Study 4: if no international industry portfolios exist, list the
   alternatives (including "no sealed universe; the untouched 1990+ test period is the decisive test,
   since the design is not informed by test data") and do not choose.
5. Push: add *.pem to .gitignore on study2 first, then merge study2 into study3 and study45 (no other
   changes) and push all three with push.py, including the study2-results tag. Do not merge study3 or
   study45 into study2.
