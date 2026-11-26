# Final quality-control audit

## Verdict

**Ready to share with the classmate as a course research snapshot.** The
handover entry points use committed data and saved outputs. The audit found
no new critical implementation error in the exercised course workflows
or the rechecked Study 1 accounting. The verified historical validation
boundary defect was corrected earlier in the course work. This audit was
performed on the ZIP-based checkout. The [subsequent transfer](COURSE_TRANSFER.md)
restored upstream Git ancestry. Missing raw run archives and the reuse of
previously examined research periods remain limitations.

Scope covers the active course branch and the committed Study 1 results.
Study 2 provenance failures were investigated from the archive and tests.
Its sealed inputs and live execution gates were left in place. No new
models were designed, no optimization study was repeated and no historical
test scores were used to select a model during this audit.

## Methodology and severity

| Classification | Finding and verification |
| --- | --- |
| **Critical, corrected** | The first teaching notebook included a validation trade whose January 2013 exit was still unknown at the first test decision. The notebook cutoff now requires a valid exit by 31 December 2012 and asserts separation. The original registered calibration already excluded the trade. |
| **No new critical timing defect found** | Checked next-trading-open execution from final observed close and exit at the following execution open. The verifier checks availability of training exits and the prior year-end scaler for Friday and the four weekday sensitivity schedules. The final test paths are aligned and continuous for all 722 weeks. Future-poisoning, lag, shape and split tests passed in the focused course suite. |
| **Acceptable limitation** | Registered annual refits purge the label horizon rather than embargo every raw observation. Rolling inputs may share already known historical days across splits. This preserves causal decisions and means samples are dependent. The teaching notebook's separate 126-session raw-input buffer is stricter. The development resets define three independent *accounting paths*, while their training samples overlap. |
| **Acceptable limitation** | Train-only means/scales, finite windows, clipping and development masks were verified. The longest raw lookbacks exceed 60 days because the window itself contains trailing features. Shadow-sleeve variables use causal close-to-close returns as features. They are approximations of strategy behavior and have a different clock from realized executed returns. The daily snapshot lacks time-of-day publication records to establish ex ante availability to the minute. |
| **No new critical target/accounting defect found** | Rebuilt open-to-open returns using raw opens and ex-date dividends in the audited interval. A training label becomes usable only after its trade exits. The economic sign and magnitude labels use realized next-holding relative gross returns. The four-holding volatility target is fitted only when the final exit falls within training. Poisoning the immediately preceding unclosed trade leaves the trailing volatility estimate at the current decision unchanged. |
| **No new critical comparison defect found** | Reconstructed risky positions from the saved sleeve weights and strategy targets. Verified long-only unit sums, drift before trades, first-week initialization, 5 bp applied to summed traded ETF weight changes, and the added cash leg with decision-dated IRX for overlays. Test turnover is stitched continuously across years. Checked each economic policy uses the same 151 decisions on its three separate validation paths, and the historical follow-up uses the same 722 weeks as Study 1. |
| **No new critical metric defect found** | Recalculated net excess Sharpe using sample dispersion, annualization and decision-dated risk-free returns. Also recalculated annual CEQ with sample variance, elapsed-time CAGR, annualized volatility, drawdown including initial wealth, ETF turnover and total simulated costs. Recreated the primary paired Sharpe and CEQ intervals from fixed saved returns. The verifier's independent NumPy calculation reproduced 52 archived and 12 course historical portfolios and 48 economic fold paths at absolute tolerance 1e-12. |
| **Acceptable limitation** | ETF universe is small and selected retrospectively from surviving, accessible instruments. An inception-date and delisted-universe design cannot be inferred from these holdings. This limits generalization and introduces potential market/universe selection and survivorship bias. The fixed universe is explicit and shared across compared methods. |
| **Acceptable limitation** | The cost model assumes flat ETF trade costs and zero initial acquisition cost. It omits implementation shortfall beyond that rate, size constraints, taxes and cash-account spreads. The IRX-based return is a cash proxy. Dividend returns and rebalancing are weekly approximations. SPY, equal sleeves, static and learned allocations have different exposures and risk. A Sharpe difference alone does not isolate timing. |
| **Minor** | The teaching static grid with its stronger embargo differs from the original continuous fitted static model. Its 104 validation rows also differ from the archived calibration's 103 due to assigning by execution versus decision date. The central document now makes both distinctions explicit. |
| **No new critical training defect found** | The original objective, absolute turnover smoothing during optimization, AdamW decay, dropout disabled for evaluation and the fixed archived epochs were reviewed. Course checkpoint tests verify best-weight restoration (including epoch zero), RNG/optimizer resume and two-thread chunked training. Expanded validation uses a common Sharpe checkpoint and separate economic promotion routes. Momentum classification uses BCE and sigmoid, with forecast performance reported separately. Nominal risk penalties and extra turnover penalties are defined per experiment. |
| **Acceptable limitation** | Validation chooses checkpoints and is repeatedly reused for experiments and reports. Multiple seeds are optimizer replicates on the same market data. Earlier validation comparisons remain exploratory, even with written gates. The historical test was already examined in Study 1 and subsequent work. Prior-exposure hypotheses and additional historical comparisons do not have an untouched holdout. |
| **Acceptable limitation** | The regime cells are thin, and the four-week volatility labels overlap. The Transformer volatility regressor uses training-window predictions from its fitted reference, which can overfit the within-training risk calibration. The validation path still uses earlier fitted parameters and decision-known returns. A new independent dataset would be required to distinguish stable generalization from development selection. |

The archived values and original result bytes were retained. The sharing
changes add a read-only verifier and save the already verified Transformer
feature-period allocations for portable economic replay. This avoids
requiring a newly fitted Transformer to match another CPU build's learned
weights at a strict tolerance. No experiment design, gate, result or frozen
protocol was changed.

## Reproduction and ZIP-checkout legacy failures

The software uses locked Python 3.12 packages. A new local checkout installed
the complete frozen environment from the existing uv package cache. Fresh
Apple Silicon execution is the verified platform for this audit. Other
operating systems were not independently exercised.

- The read-only verifier checks the protocol and data hashes, original and
  supplementary artifact inventories, chronology, independent accounting and
  course manifest/plan bindings. It runs without historical model refits.
- The normal teaching start point is the executed foundation notebook.
  The archived report command ran on a disposable checkout. It rewrote
  the notebook even though the standalone HTML stayed identical on this run.
  Use a disposable checkout to retain the published notebook bytes.
- Locked installation requires access to packages on the first setup, or a
  complete local package cache. No market-data fetch is needed. The optional
  Study 2 forecaster has its own locked environment and separate raw run
  requirements. Study 1 full fitting and Study 2 training were outside the
  audit.
- The full fast suite was run with the course tests. The six failures below
  were reproduced individually on an untouched `main` snapshot clone. No
  tests or recorded hashes were edited to make them pass.

| Legacy check | Verified cause |
| --- | --- |
| Release export inventory | The v1.1 README checksum differs even on the untouched import. The later group and course README files are living documentation. The released result and presentation inventory checks pass. |
| K eligibility verifier source comparison | Upstream commit `c4db684` is absent. |
| Original draft/runtime source comparison | Upstream commit `19d0556` is absent. |
| Study 1 preservation relative to release | Tag `v1.1` is absent. Original source, protocol, data and results are unchanged relative to the imported local baseline. |
| Study 2 reclassification source-history check | Required upstream tree and source paths are unavailable in the ZIP reconstruction. Current artifact bytes still have their committed checks. |
| Study 2 released-confirmation decoder | The original freeze ancestry and live unseal/completion evidence are required. The command remains fail-closed on this snapshot. Archive copies do not authenticate the live gate. |

The frozen archive's old exploratory audit scripts also carry Ruff debt.
Run lint on `course/regularisation` and `scripts/check_course_share.py`
for the maintained layer. The original run directories would still be
needed for a stronger legacy provenance audit. The transferred work uses
the original upstream history and leaves historical test definitions and
reference hashes intact.

### Observed run results

The clean course checkout at `27a2657` used the locked package cache on
Apple Silicon. The new verifier passed. The documented focused command
reported **202 passed and one platform skip**. The smoke fit completed
with the two-thread CPU budget. A new Jupyter kernel executed the teaching
notebook with identical printed results. In the earlier disposable
baseline checkout, `--report-only` completed using a local Jupyter
kernel. A separate fresh course economic run matched all five published
CSVs within 1e-12 using the portable reference weights. The full fast
test suite in the fresh course checkout reported **381 passed, six
inherited failures and one platform skip**. Maintained-layer Ruff and the
Windows-targeted mypy check passed. Disposable checkouts were removed.

## Repository and sharing assessment

The main notebook and verifier are now prominent. The supplementary index
separates earlier and current screens and points to their saved evidence.
Per-seed trajectories and aggregate tables are intentional duplicates at
different levels of detail. The original audit scripts, older experiment
entry points and archived results remain for traceability. Working cache,
bytecode and virtual environments are ignored. The main ETF parquet files
are small. Larger tracked artifacts are the original research data and
reports, including a roughly 4 MiB industry dataset ZIP. The branch contains
no tracked weights/checkpoint files or local virtual environment. No
machine-specific credential is needed for the normal course run. The tracked
text scan found no credential-format matches. One historical handover note
contains a local home path. The active setup and execution paths are relative.
The tracked working tree is about 45 MiB, including the archived studies.
Confirm the intended data-sharing permissions and the course disclosure
before wider publication.

- **Code quality.** The causal boundaries, common simulator, small predictors
  and restartable runners make the core defensible. The multiple generations
  of archived experiment scripts and history-aware tests make the full
  archive harder to orient in than the course path.
- **Methodological rigour.** Calendar alignment, purged labels, separate
  scores, prespecified gates and exact-cost replay are strong. A single
  selected ETF universe and research-period reuse constrain inference.
- **Interpretability.** The unconditional, fixed-train-average, cash and
  regression comparators explain when a model changes exposure versus
  delivering useful timing. The attention model itself has limited direct
  interpretability.
- **Reproducibility.** The shipped evidence is inspectable and key economic
  paths are replayable offline. Exact reproduction of historical training
  states, raw-run provenance checks, and an independent teammate verification
  remain open.
- **Suitability.** Strong for a university presentation framed around
  discipline, comparison to simple alternatives and the economic limits
  of the evidence. Broad efficacy claims would exceed the study design.
