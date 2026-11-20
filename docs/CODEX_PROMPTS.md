# Codex prompts — Adaptive AI Trading Strategy Controller

> **Autopilot:** ak chceš, aby Codex prešiel viac úloh za sebou a zastavil sa len na štyroch ľudských
> kontrolách, použi `docs/AUTOPILOT.md`. Prompty nižšie zostávajú zadaniami jednotlivých úloh
> v oboch režimoch.

## Ako to používať (pre tím)

Postup: **Spec → Context → Plan → Small tasks → Tests → Review.**
Spec je `docs/PROTOCOL.md` a `docs/TEST_PLAN.md`, kontext dáva `AGENTS.md` a stav `HANDOVER.md`.
Prompty nižšie sú len krátke zadania úloh, ktoré na tieto dokumenty odkazujú.

1. VS Code otvor **v koreňovom priečinku repa**, inak Codex nenájde `AGENTS.md`.
2. **Jedna úloha = jedno nové vlákno v Codexe + jeden branch.** Nové vlákno znamená čistý kontext
   a diff, ktorý sa dá skontrolovať.
3. **Najprv plán.** Pri úlohách označených *(plan first)* použi plan mode, ak ho tvoja verzia Codexu má;
   inak stačí veta v prompte. Plán prečítaj a oprav, až potom napíš „go“. Je to najlacnejšie miesto
   na odhalenie zlého smeru.
4. **Testy ako sudca, ale sudcu najprv skontroluješ ty.** Pri simulátore (M2a → M2b) a features (M4a)
   Codex najprv napíše testy s ručne spočítanými hodnotami, ty ich skontroluješ a až potom sa implementuje.
   Testy, ktoré schváliš, sú potom pre Codex nemenné.
5. **Meň spec, nie chat.** Ak počas práce zmeníš požiadavku, najprv uprav `PROTOCOL.md`, `TEST_PLAN.md`
   alebo tento súbor (pri zmene rozhodnutia aj `DECISIONS.md`), commitni a Codexu napíš:
   „Re-read docs/X; it changed.“ Nikdy nemeň požiadavky len v chate.
6. **Review ako po rýchlom, doslovnom juniorovi.** Po každej úlohe: diff, testy spustené tebou,
   checklist v `HANDOVER.md`, review prompt v novom vlákne, až potom merge.
7. **Úroveň ceremónie podľa rizika.** Grafy a formátovanie notebooku nepotrebujú plán ani review prompt.
   Čokoľvek, čo sa dotýka výnosov, časovania alebo dát, potrebuje oboje.
8. Návrh v3 (2 000 riadkov) **nedávaj do repa ako spec.** Ak ho tam chceš, daj ho do `docs/archive/`
   s hlavičkou „NOT A SPEC — superseded by docs/PROTOCOL.md“. Inak Codex uvidí dve protichodné
   špecifikácie (napr. early stopping a flattened baselines vo v3).
9. Sieť: ak Codex nemá internet, `uv run aatc data download` spustíš sám a snapshot commitneš.
10. Deklarácia LLM: každý záznam v session logu v `HANDOVER.md` má polia „LLM use“ a v M7 sa z nich
    zostaví príloha.

Merge a ďalší branch (PowerShell):
```powershell
uv run pytest -m "not slow" -q; uv run ruff check .; uv run mypy src
git checkout main; git merge --no-ff <branch>; git checkout -b <next-branch>
```

Prompty sú po anglicky, lebo repo, kód aj report sú po anglicky. Pred každý prompt daj túto úvodnú vetu:
```text
We are on branch <branch>. When all acceptance checks pass, record the proposed commits under
'Pending commits' in HANDOVER.md. Never run git write commands.
```

---

## M0 — Scaffold

```text
Read AGENTS.md, HANDOVER.md, docs/PROTOCOL.md and docs/TEST_PLAN.md first.

Task: create the project scaffold. No finance logic yet.

1. pyproject.toml (uv, Python >=3.12,<3.13, package `aatc` in src/ layout, console script `aatc`).
   Runtime deps: torch, numpy, pandas, pyarrow, pydantic>=2, pyyaml, typer, joblib, matplotlib, yfinance.
   Dev extras: pytest, pytest-cov, hypothesis, ruff, mypy, pandas-stubs, types-PyYAML, pre-commit.
   Configure ruff (line length 100), mypy --strict for src/aatc, pytest markers
   (unit, property, leakage, integration, slow) and coverage settings.
2. configs/protocol.yaml: copy Appendix A of docs/PROTOCOL.md verbatim.
3. src/aatc/__init__.py with ASSETS and SLEEVES constants.
   src/aatc/config.py: pydantic v2 models mirroring protocol.yaml (extra="forbid", frozen),
   load_protocol(path), protocol_sha256(path).
4. src/aatc/data/view.py: MarketData (per-ticker frames + trading calendar) and DataView created by
   market.view(until=date). Every accessor returns data <= until; any request beyond `until` raises
   LookAheadError. Include window(ticker, field, n) returning the last n rows ending at `until`.
5. src/aatc/cli.py (typer) with the command tree from AGENTS.md "Commands". Implement only
   `aatc protocol lock`: refuse unless frozen: true, then write sha256 to configs/protocol.lock.
   Every other command is a stub that exits with a clear "not implemented (milestone Mx)" message.
6. Tests: tests/unit/test_config.py (valid file loads; unknown key fails; missing key fails),
   tests/leakage/test_dataview_guard.py (TEST_PLAN §3), tests/test_protocol_lock.py (TEST_PLAN §11).
   tests/conftest.py with the synthetic_market fixture from TEST_PLAN §0.
7. .gitignore (results/runs/, caches, .env, .venv), .pre-commit-config.yaml, README.md skeleton
   (purpose, setup, commands), optional .github/workflows/ci.yml (uv sync, fast tests, ruff, mypy).

Acceptance: `uv sync --all-extras`, `uv run pytest -m "not slow"`, `uv run ruff check .`,
`uv run mypy src` all pass. Update HANDOVER.md (session log entry, M0 status, next action = M1).
Out of scope: downloading data, any strategy or model code.
```

## M1 — Data

```text
Read AGENTS.md, HANDOVER.md, docs/PROTOCOL.md §2–§4 and docs/TEST_PLAN.md §1–§2 first.

Implement:
1. `aatc data download`: for each ticker and ^IRX, yfinance Ticker(t).history(start, end=cutoff+1 day,
   auto_adjust=False, actions=True). Normalize the index to tz-naive dates. Keep Open, High, Low, Close,
   Adj Close, Volume, Dividends, Stock Splits (^IRX: Close only). Write data/snapshot/{ticker}.parquet
   and manifest.json (UTC download time, yfinance version, rows, first/last date, sha256 per file).
   Refuse to overwrite an existing snapshot unless --force.
2. Snapshot loader that verifies hashes and returns MarketData.
3. data/calendar.py: trading days (must be identical across the four ETFs), next_trading_day.
4. data/returns.py: close-to-close and open-to-open total returns exactly as PROTOCOL §4, plus log
   versions; vectorized; timing contracts in docstrings. This module and its tests become the
   reference pattern for the rest of the codebase (AGENTS.md "Patterns to copy") — make them exemplary.
5. `aatc data verify`: all checks from TEST_PLAN §1, IRX staleness, closures from TEST_PLAN §2;
   prints a report and exits non-zero on failure.
6. Tests from TEST_PLAN §1 and §2 (unit on synthetic data, slow on the real snapshot).

If you have no network access: implement everything, run the unit tests, then STOP and tell me the
exact command to run. After I commit the snapshot, run the slow tests.
Acceptance: fast suite, slow suite, ruff, mypy pass; `aatc data verify` passes on the snapshot.
Update HANDOVER.md.
```

## M2a — Schedule + simulator: TESTS FIRST (plan first)

```text
Read AGENTS.md, HANDOVER.md, docs/PROTOCOL.md §3–§4 and §10.2, docs/TEST_PLAN.md §2–§4 and
docs/DECISIONS.md D-008 first.

This task writes the judge, not the implementation.
First reply with a plan only (test list, expected values you will hand-compute, API signatures).
Wait for my "go".

Then:
1. Create API stubs that raise NotImplementedError:
     src/aatc/schedule.py: build_schedule(calendar, weekday) -> decisions with execution, exit,
       evaluable flag; holding_period_returns(market, schedule) -> R[T, 4]
     src/aatc/portfolio/simulator.py:
       combine(alloc[T,3], Q[T,3,4]) -> p[T,4]
       simulate(p[T,4], R[T,4], kappa, smooth_eps=None) -> SimResult(
           net_returns, gross_returns, turnover, costs, pre_trade_weights, wealth)
2. Fully implement the independent reference implementations used only in tests:
   tests/reference/loop_simulator.py (plain loop over weights) and
   tests/reference/share_simulator.py (explicit shares + cash, costs paid in cash).
3. Write every test from TEST_PLAN §2 (schedule) and §4 (simulator), including the gap-attribution
   test and hypothesis differential tests. Handcrafted tests must contain expected values computed by
   hand, with the arithmetic written in a comment.
4. Show that the new tests fail with NotImplementedError (red for the right reason) and that the
   reference implementations agree with each other.

Acceptance: ruff + mypy pass; the reference implementations agree to 1e-12; the M2 tests are red only
because of the stubs. In HANDOVER.md, list every handcrafted expected value so a human can check it.
Do NOT implement the stubs.
```

## M2b — Schedule + simulator: IMPLEMENTATION

```text
Read AGENTS.md, HANDOVER.md and the tests written in M2a first.

Implement src/aatc/schedule.py and src/aatc/portfolio/simulator.py (torch, float64, fully vectorized,
no Python loop over time) until every M2a test passes. Formulas: AGENTS.md "Financial conventions".

Rules: the M2a tests are the judge. Do not modify, skip or loosen any test. If you believe a test is
wrong, STOP and explain why with a counter-example; do not change it.

Acceptance: all checks pass; differential tests agree to 1e-12. Update HANDOVER.md and flag the
gap-attribution test for human review.
```

## M3 — Sleeves, static policies, dev diagnostics, λ calibration (plan first)

```text
Read AGENTS.md, HANDOVER.md, docs/PROTOCOL.md §5, §7.1, §8–§9, docs/TEST_PLAN.md §5 and
docs/DECISIONS.md D-003, D-011 first.
First reply with a plan only. Wait for my "go".

Implement:
1. src/aatc/strategies/: sleeves A, B, C exactly as PROTOCOL §5 (per decision, via DataView);
   build Q[T, 3, 4] for a schedule. Start with the worked examples of §5 as tests.
2. Static policies: EW and passive references (SPY, 60/40 SPY/IEF, risk-matched SPY/SHY per §7.1).
3. src/aatc/training/loss.py: L = -mean(r) + λ·var(r) + γ·mean(T), using the simulator only.
4. Static-optimal fit (3 logits, Adam lr 0.05, 3,000 full-batch steps, no weight decay).
5. `aatc sleeves report --dev-only` (data <= 2012-12-31, enforced): per-sleeve stats, correlations,
   holdings overlap, fraction of weeks with q_A == q_B, weight-over-time plots, and dev-period
   dispersion across the five weekdays for EW and each sleeve. Output to results/dev/.
6. `aatc calibrate lambda --dev-only`: PROTOCOL §9 rule; write results/calibration/lambda.json.
   Do NOT edit protocol.yaml.
7. Tests from TEST_PLAN §5, plus the sleeve poisoning tests (TEST_PLAN §3) and dev-only guards.

Acceptance: all checks pass. In HANDOVER.md, list the A/B weights computed for 2008-10-10,
2020-03-20 and 2022-06-17, so the humans can verify them by hand from raw prices.
```

## M4a — Features + normalizer (test-first checkpoint)

```text
Read AGENTS.md, HANDOVER.md, docs/PROTOCOL.md §6, docs/TEST_PLAN.md §3 and §6 first.

Step 1 (then STOP and wait for my "go"): write the tests only — hand-computed values for each
feature family on a small synthetic series, the shadow-return off-by-one test, sequence shapes,
normalizer tests, the feature and normalizer poisoning tests, and the canary test (a deliberately
leaky feature must be detected). Show that they fail for the right reason.

Step 2 (after "go"): implement src/aatc/features/: the 35 causal daily features, sequence builder
[N,60,35], last-day vectors, fold-wise normalizer (fit on rows <= train end, z-score, clip ±5),
computed sample start. Do not modify the tests from step 1.

Acceptance: all checks pass. Report the computed sample start date in HANDOVER.md.
```

## M4b — Models, trainer, controls (plan first)

```text
Read AGENTS.md, HANDOVER.md, docs/PROTOCOL.md §7–§8, docs/TEST_PLAN.md §7–§8 and
docs/DECISIONS.md D-004, D-005, D-009 first.
First reply with a plan only. Wait for my "go".

Implement:
1. src/aatc/models/: residual wrapper z = b* + g(x) with frozen b* and zero-initialized last layer;
   g variants: linear, mlp, transformer (pre-LN, learned positional embedding, last-token pooling),
   linear_flat, mlp_flat — exactly PROTOCOL §7. Log parameter counts.
2. src/aatc/training/: full-batch trainer (AdamW, weight decay on g only, grad clip, fixed epochs,
   smoothed turnover), deterministic seeding utility, seed-ensemble (mean allocation).
3. Tests: TEST_PLAN §7 and §8 (overfit check, both positive controls, negative control) and the
   training poisoning test from §3.

Acceptance: all checks pass; report the control results (numbers) in HANDOVER.md. If a positive
control fails, STOP and report; do not tune the model to pass it.
```

## M4c — Epoch calibration (dev only)

```text
Read AGENTS.md, HANDOVER.md and docs/PROTOCOL.md §9 first.

Implement `aatc calibrate epochs --dev-only` exactly as PROTOCOL §9 (dev-train exit <= 2010-12-31,
dev-val 2011–2012, seeds 0–2, grid {100, 300, 1000}, select by mean dev-val LOSS). Write
results/calibration/epochs.json. Do NOT edit protocol.yaml. Add a test that the command cannot read
data after 2012-12-31.
Then run it and report the table in HANDOVER.md. STOP: the next step is the human protocol freeze.
```

## GATE — protocol freeze (humans, not Codex)

```text
1. Review results/calibration/lambda.json and epochs.json and the M3/M4 dev reports.
2. Resolve every [CONFIRM] item in docs/PROTOCOL.md; copy λ and epochs into configs/protocol.yaml;
   set version "1.0", frozen: true; fill the freeze record in PROTOCOL.md.
3. uv run aatc protocol lock ; git commit ; git tag protocol-freeze
4. From now on, any change = new DECISIONS.md entry + new run.
```

## M5 — Walk-forward (plan first)

```text
Read AGENTS.md, HANDOVER.md, docs/PROTOCOL.md §10.1–§10.2, docs/TEST_PLAN.md §9 and §11 first.
First reply with a plan only, including a runtime estimate. Wait for my "go".

Implement src/aatc/walkforward.py and `aatc walkforward`:
1. Folds per PROTOCOL §10.1 (purged train; test = executions in year Y with exit <= cutoff).
2. Per fold: fit normalizer, static-optimal b*, then every learned model × seed (joblib parallel).
3. Stitch the test allocations of every policy (EW, static-optimal, passive, every learned model per seed
   and the seed-ensemble) and simulate the full OOS path once per policy at κ = 5 bp.
4. Write results/runs/<UTC timestamp>_<short sha>/: allocations.parquet, returns.parquet,
   manifest.json, run.log. Never overwrite.
5. Refuse to run if frozen is false, the lock hash mismatches, or the git tree is dirty.
6. --synthetic flag for a mini run on the synthetic fixture (used by tests).
7. Tests from TEST_PLAN §9 and §11 (reproducibility + golden file; create the golden file once and
   tell me so I can approve it).

First time ONE real fold and report the wall time. Run the full experiment only after I confirm.
Update HANDOVER.md with the run_id.
```

## M6a — Primary evaluation

```text
Read AGENTS.md, HANDOVER.md, docs/PROTOCOL.md §1 and §10.3–§10.4, docs/TEST_PLAN.md §10 first.

Implement src/aatc/evaluation/ and `aatc evaluate --run <run_id>` for the primary results only:
1. Metrics per PROTOCOL §10.3 for every policy (Sharpe with the ^IRX risk-free rate, CEQ with the
   frozen λ).
2. Paired stationary bootstrap for ΔSharpe and ΔCEQ: Transformer-ensemble vs static-optimal (primary)
   and every adjacent ladder pair; block-length sensitivity 4/8/13.
3. Placebo null per §10.4; percentile of the primary estimates.
4. Write results/final/: ladder table (CSV + Markdown), CI table, placebo histogram, wealth curves.
5. Tests from TEST_PLAN §10.

In HANDOVER.md, report the primary estimates with CIs and placebo percentiles in neutral language.
Do not interpret the results in favor of any model.
```

## M6b — Robustness and 2022 case study

```text
Read AGENTS.md, HANDOVER.md and docs/PROTOCOL.md §10.5–§11 first.

Extend `aatc evaluate`:
1. κ ∈ {2, 10} bp re-simulation from the saved allocations (no retraining).
2. Weekday robustness for non-neural policies (all five weekdays).
3. Individual-seed distribution next to the ensemble; concentration (top/bottom 5 weeks).
4. Exposure analysis; allocation heatmaps per model.
5. 2022 case study figures: sleeve returns, allocations (any B → A shift), exposures for
   Transformer-ensemble vs static-optimal vs linear.
All outputs go to results/final/. Every number in the report must come from these files.
```

## M7 — Report notebook

```text
Read AGENTS.md, HANDOVER.md and docs/PROTOCOL.md first.

1. notebooks/report.ipynb: loads results/final only (no training). Sections: question, data,
   sleeves, models, protocol and integrity measures, results (ladder, CIs, placebo), robustness,
   2022 case study, limitations, deviations from protocol (from DECISIONS.md), reproduction steps.
   Keep its outputs (this notebook is the report); strip outputs from all other notebooks.
2. README.md: one-command reproduction from the committed snapshot.
3. docs/LLM_USE.md: compile the "LLM use" fields of every HANDOVER session-log entry into the
   declaration required by the course.

Acceptance: "Restart & Run All" on the notebook succeeds offline. Update HANDOVER.md.
```

---

## Resume prompt (new session, any task)

```text
Read AGENTS.md, HANDOVER.md, docs/PROTOCOL.md, docs/TEST_PLAN.md and docs/DECISIONS.md.
Summarize in 5 lines: current state, next action, open questions, anything in the repo that
contradicts HANDOVER.md. Then continue with the next action. Follow the AGENTS.md workflow.
```

## Review prompt (run in a fresh thread after each task)

```text
Act as a strict reviewer of work done by a fast, literal junior. Do not edit any files.
Review the diff of branch <branch> against main for:
1. Violations of AGENTS.md rules R1–R10 (look-ahead, DataView bypass, tuning on post-2012 data,
   protocol edits, cherry-picking, second return calculation, immutable runs, network in tests).
2. Timing bugs: decision vs execution vs exit off-by-one, dividends at interval boundaries,
   shift() direction, rolling windows that include the current or a future row incorrectly.
3. Tests required by docs/TEST_PLAN.md for the touched modules that are missing, that only check
   "it runs" rather than a value, or that were weakened or edited after being approved.
4. Hard-coded research numbers outside config.py; silent dtype changes (float32); non-determinism.
5. Anything implemented that the spec did not ask for (scope creep).
Output: findings ranked by severity (blocker / major / minor), each with file:line, why it matters,
and a concrete fix.
```
