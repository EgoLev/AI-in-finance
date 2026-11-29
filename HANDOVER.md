# Current Handover — Release Candidate (`egor/audit-fixes` -> `v3.0`, 2026-11-29)

- **Branch:** `egor/audit-fixes` (ready for owner PR into `main` and `v3.0` tag; `main` and all tags untouched).
- **Main report (D-129):** `02_final_report.ipynb` / `.html` at the root (executed offline from committed artifacts; test `tests/integration/test_final_report_notebook.py`, also in CI).
- **Structure (D-128):** Never-executed design docs moved to `docs/archive/{study3,study4,study45}/` (data audits stay in `docs/study4/`); README has a study-by-study repository map; `results/README.md` and `results/study5/README.md` describe every results folder (no README inside the frozen evidence folders: evidence guard D-098). `results/study5/posthoc/tuning_curves.csv` (development-fold tuning curves exported read-only from the local runs, 2,138 rows) feeds the final report notebook.
- **Research status:** All registered Study 5 runs (`controls`, `controls_l`, `pretest`, `forecaster`, `walkforward`, `learning_curve`) and evaluations (`results/study5/final/`, `results/study5/final_pretest/`, `results/study5/bundle/`, `results/study5/posthoc/`) are complete and frozen. No new neural training or test-period fitting was run.
- **Audit & disclosure status:** D-121/D-122/D-123 audit fixes, evaluation bundle, post-hoc diagnostics, and release cleanup are complete. All Gemini findings are addressed in the current disclosure, including explicit limits where evidence is unavailable; this refers to the recorded follow-up, not independent human verification.
- **Documentation & release cleanup:** Tracked-file inventory and cleanup report in [`docs/maintenance/release-cleanup.md`](docs/maintenance/release-cleanup.md); full documentation map in [`docs/INDEX.md`](docs/INDEX.md); architecture guide in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md); release history in [`CHANGELOG.md`](CHANGELOG.md); full agent policy moved to [`docs/governance/AGENTS.md`](docs/governance/AGENTS.md).
- **LLM disclosure:** [`docs/LLM_USE_PROJECT.md`](docs/LLM_USE_PROJECT.md) records tools/models across all phases; the team (Egor Levashenko, Matthieu Alfter), the human-verification statement and the AI attributions are written out (D-126, D-127); only an optional dated sign-off line per member remains.
- **Quality gates:** Verified via `ruff format --check`, `ruff check`, `mypy src`, fast `pytest -m "not slow"`, `pytest course/regularisation`, both Study 5 lock checks, `tests/integration/test_final_claims.py`, and `python -m aatc.study5 bundle-verify` (plus fresh-clone verification). Note that the historical `< 60 s` fast-suite target is retired (`docs/study5/RUNTIME.md`).

- **Post-hoc / reproduction hardening (D-125):** `study5_posthoc.py --out <clean scratch dir>` verifies non-destructively; `--audit-diagnostics` works on a clean clone (F1 ensemble diagnostic needs `results/study5/runs/forecaster`, otherwise skipped). HAR input diagnostics are training-only with both variants: 17 cells (missing days > 0) and 18 cells (missing days or RV at floor, incl. 1929-03-28 PerSv); the 18-cell variant reproduces the external audit's values (smearing -0.000607, max coefficient change 0.00730), so earlier "rough/approximation" wording was removed. `rho_table.json` hash is LF-normalised. Reproduction commands for Windows and macOS/Linux are in `README.md`, `START_HERE.md`, `results/study5/bundle/README.md`, `docs/study5/POSTHOC.md`. Not done: claims coverage for `docs/study5/RESULTS.md` (544 numeric tokens, each needs a registry source).

## Historical branch/session summaries

The complete chronological session log (Study 1 T00–T13, Study 2, Matthieu's course work, Study 5 development, controls, and audit sessions) is preserved verbatim in [`docs/history/HANDOVER_LOG.md`](docs/history/HANDOVER_LOG.md).

## Owner merge plan (after the final review)

End state: `v3.0` on `main`, historical tips archived before branch deletion, and one worktree. Keep `course/foundation` and `Matt_1.0` locally and remotely until Matthieu agrees. The owner already removed secondary worktrees and executed local cleanup on 2026-11-29. Run from the repository in PowerShell; stop at the first error.

```powershell
$ErrorActionPreference = 'Stop'
function Invoke-Checked([string]$Program, [string[]]$Arguments) {
  & $Program @Arguments
  if ($LASTEXITCODE -ne 0) { throw "$Program failed with exit code $LASTEXITCODE" }
}
$repo = Invoke-Checked git @('rev-parse', '--show-toplevel')
Set-Location -LiteralPath $repo
if (Invoke-Checked git @('status', '--porcelain')) { throw 'Working tree must be clean.' }

# 1. Push the explicit release branch
Invoke-Checked git @('switch', 'egor/audit-fixes')
Invoke-Checked git @('push', 'origin', 'egor/audit-fixes')

# 2. Pull request and CI wait
Invoke-Checked gh @('pr', 'create', '--base', 'main', '--head', 'egor/audit-fixes',
  '--title', 'Release v3.0: Study 5, audit fixes, final report',
  '--body', 'Release candidate v3.0. See HANDOVER.md, CHANGELOG.md and docs/FINAL.md.')
Invoke-Checked gh @('pr', 'checks', 'egor/audit-fixes', '--watch', '--fail-fast')

# 3. Merge the explicit PR branch, retaining it until archival
Invoke-Checked gh @('pr', 'merge', 'egor/audit-fixes', '--merge', '--subject', 'Merge: v3.0 release')

# 4. Tag main and confirm the default branch
Invoke-Checked git @('switch', 'main')
Invoke-Checked git @('pull', '--ff-only', 'origin', 'main')
Invoke-Checked git @('tag', '-a', 'v3.0', '-m', 'v3.0: Study 5, audit fixes, final report')
Invoke-Checked git @('push', 'origin', 'v3.0')
Invoke-Checked gh @('repo', 'edit', '--default-branch', 'main')
if ((Invoke-Checked gh @('repo', 'view', '--json', 'defaultBranchRef',
    '--jq', '.defaultBranchRef.name')) -ne 'main') { throw 'Default branch is not main.' }

# 5. Archive local and remote tips separately; refuse to overwrite an existing archive
Invoke-Checked git @('fetch', 'origin', '--prune')
$branches = 'egor/audit-fixes','egor/continue','egor/family-l','final','study2','study3','study45','Matt_1.0','audit-claude-full','study2-audit-claude','feature/s5-cdiag','feature/s5-ext','feature/s5-rho','course/foundation'
foreach ($b in $branches) {
  foreach ($scope in 'heads', 'remotes/origin') {
    $ref = "refs/$scope/$b"
    $tip = Invoke-Checked git @('for-each-ref', '--format=%(objectname)', $ref)
    if (-not $tip) { continue }
    $tag = 'archive/' + ($b -replace '/', '-')
    if ($scope -eq 'remotes/origin') { $tag += '-origin' }
    $existing = Invoke-Checked git @('tag', '--list', $tag)
    if ($existing) {
      $archived = Invoke-Checked git @('rev-parse', "refs/tags/$tag^{commit}")
      if ($archived -ne $tip) { throw "$tag differs from $ref; stop for review." }
    } else {
      Invoke-Checked git @('tag', '-a', $tag, $tip, '-m', "Archive $ref before v3.0 cleanup")
    }
    Invoke-Checked git @('push', 'origin', "refs/tags/$tag")
  }
}

# 6. Secondary worktrees are already removed; prune and verify
Invoke-Checked git @('worktree', 'prune')
$worktrees = Invoke-Checked git @('worktree', 'list', '--porcelain')
if (@($worktrees | Where-Object { $_ -like 'worktree *' }).Count -ne 1) {
  throw 'Unexpected secondary worktree; stop for review.'
}

# 7. Delete only existing local branches whose exact tips have archive tags
$deleteBranches = $branches | Where-Object { $_ -notin 'course/foundation', 'Matt_1.0' }
foreach ($b in $deleteBranches) {
  $tip = Invoke-Checked git @('for-each-ref', '--format=%(objectname)', "refs/heads/$b")
  if (-not $tip) { continue }
  $tag = 'archive/' + ($b -replace '/', '-')
  $archived = Invoke-Checked git @('rev-parse', "refs/tags/$tag^{commit}")
  if ($tip -ne $archived) { throw "$b differs from $tag; not deleted." }
  Invoke-Checked git @('branch', '-D', $b)
}

# 8. Check live remote existence and the published archive of its exact tip.
# A lease prevents deletion if the remote branch moves after this check.
foreach ($b in $deleteBranches) {
  $remote = Invoke-Checked git @('ls-remote', '--heads', 'origin', "refs/heads/$b")
  if (-not $remote) { continue }
  $tip = ($remote -split '\s+')[0]
  $tag = 'archive/' + ($b -replace '/', '-') + '-origin'
  $archive = Invoke-Checked git @('ls-remote', '--tags', 'origin', "refs/tags/$tag^{}")
  if (-not $archive -or ($archive -split '\s+')[0] -ne $tip) {
    throw "Remote $b has no published archive of its current tip; not deleted."
  }
  Invoke-Checked git @('push', "--force-with-lease=refs/heads/${b}:$tip", 'origin', ":refs/heads/$b")
}
Invoke-Checked git @('fetch', 'origin', '--prune')
Invoke-Checked git @('branch', '-a')

# 9. Fresh-clone check of main in a new scratch directory
$checkDir = Join-Path $env:TEMP ("aatc-final-check-" + [guid]::NewGuid().ToString('N'))
$originUrl = Invoke-Checked git @('remote', 'get-url', 'origin')
Invoke-Checked git @('clone', $originUrl, $checkDir)
Set-Location -LiteralPath $checkDir
if ((Invoke-Checked git @('describe', '--tags', '--exact-match')) -ne 'v3.0') {
  throw 'Fresh clone is not at v3.0.'
}
Invoke-Checked uv @('sync', '--project', 'environments/study5-family-l', '--locked', '--python', '3.12.14')
$env:PYTHONPATH = 'src'
$py = '.\environments\study5-family-l\.venv\Scripts\python.exe'
Invoke-Checked $py @('-m', 'aatc.study5', 'bundle-verify', '--bundle', 'results/study5/bundle')
Invoke-Checked $py @('scripts/study5_lock.py', '--check')
Invoke-Checked $py @('scripts/study5_family_l_lock.py', '--check')
Invoke-Checked $py @('-m', 'pytest', '-q', '--no-cov', 'tests/integration/test_final_claims.py')
Invoke-Checked $py @('-m', 'pytest', '-q', '--no-cov', '-m', 'slow', 'tests/integration/test_final_report_notebook.py')
```
