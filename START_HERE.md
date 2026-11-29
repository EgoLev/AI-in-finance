# Start here

Read [the current summary](docs/FINAL.md), [Study 5 results](docs/study5/RESULTS.md),
[the iteration record](docs/ITERATION.md), [documentation index](docs/INDEX.md),
[architecture guide](docs/ARCHITECTURE.md), and [CHANGELOG](CHANGELOG.md). [The old summary](docs/FINAL_v2.0.md)
is an unchanged archive. Locked protocols record freeze-time decisions; later
corrections are listed in [STATUS](docs/study5/STATUS.md).

Choose the level of reproduction you need:

| Goal | Action | Fits models? |
|---|---|---|
| Inspect evidence | Open committed tables under `results/study5/final*/`, `posthoc/`, and the linked study reports | No |
| Verify/rebuild Study 5 tables | Use the committed bundle and commands below | No |
| Regenerate exploratory diagnostics | Follow [POSTHOC](docs/study5/POSTHOC.md); declared HAR/Ridge/static refits use training rows only | Some diagnostic refits |
| Full historical retraining | Follow frozen environment/launcher/run-order documentation; original raw inputs and receipts are needed | Yes; many hours |

For bundle evaluation, work from the repository root. Install the environment from
`environments/study5-family-l/` using its pinned `pyproject.toml` and `uv.lock`.
For example, `uv sync --project environments/study5-family-l --locked`. Run the
following with that environment's Python and the repository `src` on `PYTHONPATH`:

```text
python -m aatc.study5 bundle-verify --bundle results/study5/bundle
python -m aatc.study5 bundle-evaluate --phase test --out .pytest_tmp/bundle-test
python -m aatc.study5 bundle-evaluate --phase pretest --out .pytest_tmp/bundle-pretest
```

See [the bundle README](results/study5/bundle/README.md) for exact scope and
provenance validation. These commands write separate evaluation directories. They
do not resume training. The Python CLI is cross-platform; `scripts/run_study5.ps1`
is the Windows PowerShell wrapper for original full runs (core and Family L).

For the course material, use [the course handover](docs/COURSE_HANDOFF.md) and
[research record](docs/COURSE_RESEARCH.md). Read saved notebook outputs first.
Notebook 02 is a historical export: use the repository root as working directory
and `course/presentation_export/requirements.txt`; its validation-boundary
limitation is disclosed in the notebook and adjacent README. Executing it fits
models and is not necessary for inspecting the report.

Fast project tests run with `python -m pytest -m "not slow" -q --no-cov`.
The measured suite runtime is several minutes, exceeding the historical minute
budget; see [runtime](docs/study5/RUNTIME.md). Course tests are separate:
`python -m pytest course/regularisation`. Earlier studies have separate raw-cache
and environment requirements; table inspection is not full retraining.

Read [the LLM declaration](docs/LLM_USE_PROJECT.md), including outstanding team
names and human-verification placeholders, before submission.
