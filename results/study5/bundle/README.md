# Study 5 evaluation bundle

Run these commands from the repository root. First create the pinned environment (Python
3.12.14): `uv python install 3.12.14`, then
`uv sync --project environments/study5-family-l --locked --python 3.12.14`.

Windows (PowerShell):

```powershell
$env:PYTHONPATH = "src"
$py = ".\environments\study5-family-l\.venv\Scripts\python.exe"
& $py -m aatc.study5 bundle-verify --bundle results/study5/bundle
& $py -m aatc.study5 bundle-evaluate --phase test --out .pytest_tmp/bundle-test
& $py -m aatc.study5 bundle-evaluate --phase pretest --out .pytest_tmp/bundle-pretest
```

macOS / Linux (bash):

```bash
export PYTHONPATH=src
PY=./environments/study5-family-l/.venv/bin/python
"$PY" -m aatc.study5 bundle-verify --bundle results/study5/bundle
"$PY" -m aatc.study5 bundle-evaluate --phase test --out .pytest_tmp/bundle-test
"$PY" -m aatc.study5 bundle-evaluate --phase pretest --out .pytest_tmp/bundle-pretest
```

`bundle-export --out results/study5/bundle` (same interpreter and `PYTHONPATH`) regenerates the
bundle. Export requires the original completed runs. Verify and evaluate work in a clean clone using
the bundle, committed locks, and committed inputs under `data/study2/french`,
`data/study4/macro`, and `data/snapshot`. Evaluation reproduces `results/study5/final/` and
`results/study5/final_pretest/`, including their table manifests.

The bundle holds ensembled fold outputs, weekly per-seed diagnostics for the full-history
allocation arms at the registered 5 bp cost, A1 network states used by the ETF continuity
check, selected development tuning values, and provenance for the original runs. Family L
tuning recorded validation values only. The early core tuning runs predate completion
records and some provenance stamps. Their last sessions attest completion and their config
and protocol hashes match the committed freeze history. The unit index preserves the
original stamps, including absent fields, and hashes the original unit files.

Numeric archives use lossless float64 and int64 arrays. Keys are sorted before writing
with NumPy's compressed ZIP writer, which supplies a fixed ZIP entry date. Indexes use
sorted JSON keys and LF line endings. Copied run records retain their original bytes.
Exports from the same checkout and runs are byte-identical with the pinned environment.

The bundle cannot resume training, recover individual seed weights, reconstruct full
tuning grids, or rerun controls. Original unit files are needed to verify the unit hashes
against their payloads.
