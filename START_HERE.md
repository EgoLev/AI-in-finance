# Start here

Open the main report, [02_final_report.html](02_final_report.html) (source: [02_final_report.ipynb](02_final_report.ipynb), executed offline from committed files in about 15 s). Then read [the current summary](docs/FINAL.md), [Study 5 results](docs/study5/RESULTS.md),
[the iteration record](docs/ITERATION.md), [documentation index](docs/INDEX.md),
[architecture guide](docs/ARCHITECTURE.md), and [CHANGELOG](CHANGELOG.md). [The v2.0 summary as of `68acec8` (v2.0 plus the D-096 archive link)](docs/FINAL_v2.0.md)
is archived with later link-target corrections (D-128). Locked protocols record freeze-time decisions; later
corrections are listed in [STATUS](docs/study5/STATUS.md).

Choose the level of reproduction you need:

| Goal | Action | Fits models? |
|---|---|---|
| Inspect evidence | Open committed tables under `results/study5/final*/`, `posthoc/`, and the linked study reports | No |
| Verify/rebuild Study 5 tables | Use the committed bundle and commands below | No |
| Regenerate exploratory diagnostics | Follow [POSTHOC](docs/study5/POSTHOC.md); declared HAR/Ridge/static refits use training rows only | Some diagnostic refits |
| Full historical retraining | Follow frozen environment/launcher/run-order documentation; original raw inputs and receipts are needed | Yes; many hours |

For bundle evaluation, work from the repository root. The commands below select Python
`3.12.14` through `uv`, install the pinned environment from `environments/study5-family-l/`
(`pyproject.toml` and `uv.lock`), and call that environment's interpreter with `src` on
`PYTHONPATH`.

Windows (PowerShell):

```powershell
uv python install 3.12.14
uv sync --project environments/study5-family-l --locked --python 3.12.14
$env:PYTHONPATH = "src"
$py = ".\environments\study5-family-l\.venv\Scripts\python.exe"
& $py --version   # must print Python 3.12.14
& $py -m aatc.study5 bundle-verify --bundle results/study5/bundle
& $py -m aatc.study5 bundle-evaluate --phase test --out .pytest_tmp/bundle-test
& $py -m aatc.study5 bundle-evaluate --phase pretest --out .pytest_tmp/bundle-pretest
```

macOS / Linux (bash or zsh):

```bash
uv python install 3.12.14
uv sync --project environments/study5-family-l --locked --python 3.12.14
export PYTHONPATH=src
PY=./environments/study5-family-l/.venv/bin/python
"$PY" --version   # must print Python 3.12.14
"$PY" -m aatc.study5 bundle-verify --bundle results/study5/bundle
"$PY" -m aatc.study5 bundle-evaluate --phase test --out .pytest_tmp/bundle-test
"$PY" -m aatc.study5 bundle-evaluate --phase pretest --out .pytest_tmp/bundle-pretest
```

Output directories must be new or empty. The post-hoc diagnostics have their own
copy-paste commands in [POSTHOC](docs/study5/POSTHOC.md).

See [the bundle README](results/study5/bundle/README.md) for exact scope and
provenance validation. These commands write separate evaluation directories. They
do not resume training. The Python CLI is cross-platform; `scripts/run_study5.ps1`
is the Windows PowerShell wrapper for original full runs (core and Family L).

For the course material, use [the course handover](docs/COURSE_HANDOFF.md) and
[research record](docs/COURSE_RESEARCH.md). Read saved notebook outputs first.
`course/presentation_export/02_allocation_project.ipynb` is a historical export: use the repository root as working directory
and `course/presentation_export/requirements.txt`; its validation-boundary
limitation is disclosed in the notebook and adjacent README. Executing it fits
models and is not necessary for inspecting the report.

Fast project tests run with `"$PY" -m pytest -m "not slow" -q --no-cov` (bash) or
`& $py -m pytest -m "not slow" -q --no-cov` (PowerShell), using the variables defined above.
The measured suite runtime is several minutes, exceeding the historical minute
budget; see [runtime](docs/study5/RUNTIME.md). Course tests are separate:
`pytest course/regularisation` with the same interpreter. Earlier studies have separate raw-cache
and environment requirements; table inspection is not full retraining.

Read [the LLM declaration](docs/LLM_USE_PROJECT.md), including the team and
human-verification statement, before submission.
