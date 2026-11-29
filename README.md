# AI in Finance: current research and course archive

Start with the [current all-study summary](docs/FINAL.md), [Study 5 results](docs/study5/RESULTS.md)
and [iteration chronology](docs/ITERATION.md). No registered Study 5 improvement was
detected; allocation uncertainty remains economically wide. Its point gains are
concentrated, sensitive to risk and cost assumptions, and regime-dependent.
The control amendment and its retracted justification are disclosed under D-118/D-120.
Locked protocols are [freeze-time snapshots](docs/study5/STATUS.md).

Use [START_HERE](START_HERE.md) to distinguish table inspection, bundle re-evaluation
without training and full retraining. The [bundle instructions](results/study5/bundle/README.md)
support clean-clone Study 5 re-evaluation in the pinned Family L environment.
The Python CLI is cross-platform; PowerShell launchers are Windows wrappers.
Post-hoc diagnostics and training-only refits are declared [here](docs/study5/POSTHOC.md).

[Project-wide LLM declaration](docs/LLM_USE_PROJECT.md) records tools/models,
Matthieu's directed Codex commits and outstanding human-verification placeholders.
The [v2.0 summary](docs/FINAL_v2.0.md) remains an unchanged historical archive.

## Course foundation and earlier reproduction guide

This branch studies whether a weekly controller can improve net portfolio
performance by timing momentum, inverse volatility and passive equity sleeves.
It includes the original frozen group research, a teaching notebook and the
subsequent course experiments with their negative results.

**Start with the [classmate handover](docs/COURSE_HANDOFF.md) and the
[central research record](docs/COURSE_RESEARCH.md).** The
[quality-control audit](docs/COURSE_SHARE_AUDIT.md) explains what was replayed,
what remains archival and which legacy checks require upstream evidence.

## Run the course pipeline

Install Git, [uv](https://docs.astral.sh/uv/) and Python 3.12. Open a terminal
at the repository root. The initial environment install may need Internet
access for packages. Prices and the evidence tables are already included.

```bash
uv sync --locked --all-extras
uv run --locked python scripts/check_course_share.py
uv run --locked python -m pytest -m "not slow" -q --no-cov tests/unit tests/leakage tests/property tests/integration/test_final_claims.py course/regularisation
```

The course tests are not collected by the default `uv run pytest -m "not slow"` (the frozen
`pyproject.toml` keeps `testpaths = ["tests"]`); run them with
`uv run pytest course/regularisation`.

The verifier fits no models and writes no research artifacts. It checks the
snapshot and protocol hashes, replays stored allocations and confirms the
evaluation dates and portfolio metrics. If the packages have already been
cached, add `--offline` to uv commands.

For the teaching walkthrough, open [01_foundation.ipynb](01_foundation.ipynb)
in VS Code or Jupyter, select the repository's Python 3.12 environment and
choose **Run All** from the repository root. The notebook rebuilds the common
weekly calendar, a worked trade and two simple benchmarks. The
[historical report HTML](notebooks/report.html) is readable without Python.

Optional lightweight CPU smoke test:

```bash
uv run --locked python course/regularisation/course_regularisation.py smoke
```

For **saved results**, open the linked tables directly. The supplementary
scripts are explicit experiment entry points. A fresh checkout lacks their
ignored local training cache, so some will fit models if called. The
[experiment index](course/regularisation/README.md) points to the saved
outputs and gives distinct instructions for recomputing each study.

## Repository guide

| Path | Role |
| --- | --- |
| `01_foundation.ipynb` | Working course notebook and teaching baselines |
| `scripts/check_course_share.py` | Read-only numerical verification and provenance checks |
| `src/aatc/`, `configs/protocol.yaml` and `.lock` | Original model, accounting, evaluation and frozen protocol |
| `data/snapshot/` | Core ETF and IRX snapshot with a manifest |
| `results/final/`, `notebooks/report.*`, `docs/FINAL.md` | Frozen group results and the presentation record |
| `course/regularisation/` | Course code, tests, benchmark timings and follow-up artifacts |
| [Earlier presentation export](course/presentation_export/README.md) | Saved exploratory notebook and research log, with the original split caveat |
| `docs/COURSE_RESEARCH.md` and `docs/plans/` | Research history, methodology, attribution and experiment plans |
| `results/cache/`, `results/runs/`, `.venv/` | Ignored working files and local environment |

## Frozen results at a glance

The frozen Friday study used 722 weeks from January 2013 through November
2026. The Transformer minus static Sharpe difference was +0.032 with a
paired 95% interval from −0.076 to +0.138. The annualized mean–variance
difference was +0.34 percentage points with an interval spanning zero.
Subsequent work on the same years is exploratory. The fixed-sleeve
comparator and other course follow-ups are in the research record.

The archived expanded benchmark table is labelled **Post-hoc exploratory (not pre-registered)**.

| Policy | Net Sharpe | Annualized CEQ | CAGR |
| --- | ---: | ---: | ---: |
| SPY / sleeve C | 0.8114 | 13.423% | 14.391% |
| 60/40 SPY/IEF | 0.7941 | 8.886% | 9.317% |
| Risk-matched SPY/SHY | 0.7940 | 7.032% | 7.306% |
| Equal sleeves | 0.8004 | 8.122% | 8.483% |
| Static-optimal | 0.6152 | 9.703% | 10.212% |
| Linear ensemble | 0.6418 | 9.535% | 10.027% |
| MLP ensemble | 0.6377 | 9.820% | 10.340% |
| Transformer ensemble | 0.6472 | 10.043% | 10.587% |
| Linear-flat ensemble | 0.6479 | 9.657% | 10.163% |

## Archive and full reproduction

The [original report and Study 2 summary](docs/FINAL_v2.0.md) retain the
registered, supplementary and draft studies with their original evidence
labels. Course development started from a source ZIP. This review branch
replays the course commits on the verified original Git commit, preserving
upstream history. The [transfer record](docs/COURSE_TRANSFER.md) describes
the checks and the small local checkout. The six legacy failures in the
audit describe the earlier ZIP-only checkout. Exact raw-run reproduction
still requires the original study caches. The focused command above runs
the portable course checks.

In a disposable checkout, `uv run --locked python scripts/reproduce.py --report-only`
re-executes the archived report and regenerates its exports. This can rewrite
the tracked notebook, so use the read-only verifier for normal handover
checks. The original `--from-snapshot` command is a separate many-hour
training job. The Study 2 re-evaluation scripts also need the original raw
archives and commit/receipt provenance. The committed output tables and
HTML are available for inspection on this branch.
