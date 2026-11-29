# Current Handover — Release Candidate (`egor/audit-fixes` -> `v3.0`, 2026-11-29)

- **Branch:** `egor/audit-fixes` (ready for owner PR into `main` and `v3.0` tag; `main` and all tags untouched).
- **Main report (D-129):** `02_final_report.ipynb` / `.html` at the root (executed offline from committed artifacts; test `tests/integration/test_final_report_notebook.py`, also in CI).
- **Structure (D-128):** Never-executed design docs moved to `docs/archive/{study3,study4,study45}/` (data audits stay in `docs/study4/`); README has a study-by-study repository map; `results/README.md` and `results/study5/README.md` describe every results folder (no README inside the frozen evidence folders: evidence guard D-098). `results/study5/posthoc/tuning_curves.csv` (development-fold tuning curves exported read-only from the local runs, 2,138 rows) feeds the final report notebook.
- **Research status:** All registered Study 5 runs (`controls`, `controls_l`, `pretest`, `forecaster`, `walkforward`, `learning_curve`) and evaluations (`results/study5/final/`, `results/study5/final_pretest/`, `results/study5/bundle/`, `results/study5/posthoc/`) are complete and frozen. No new neural training or test-period fitting was run.
- **Audit & disclosure status:** D-121/D-122/D-123 audit fixes, evaluation bundle, post-hoc diagnostics, and release cleanup are complete. All Gemini findings are addressed in the current disclosure, including explicit limits where evidence is unavailable; this refers to the recorded follow-up, not independent human verification.
- **Documentation & release cleanup:** Tracked-file inventory and cleanup report in [`docs/maintenance/release-cleanup.md`](docs/maintenance/release-cleanup.md); full documentation map in [`docs/INDEX.md`](docs/INDEX.md); architecture guide in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md); release history in [`CHANGELOG.md`](CHANGELOG.md); full agent policy moved to [`docs/governance/AGENTS.md`](docs/governance/AGENTS.md).
- **LLM disclosure:** [`docs/LLM_USE_PROJECT.md`](docs/LLM_USE_PROJECT.md) records tools/models across all phases; the team (Egor Levashenko, Matthieu Alfter), the human-verification statement and the AI attributions are written out (D-126, D-127); only an optional dated sign-off line per member remains.
- **Quality gates:** Verified via `ruff format --check`, `ruff check`, `mypy src`, fast `pytest -m "not slow"`, `pytest course/regularisation`, both Study 5 lock checks, `tests/integration/test_final_claims.py`, and `python -m aatc.study5 bundle-verify` (plus fresh-clone verification). Note that the historical `< 60 s` fast-suite target is retired (`docs/study5/RUNTIME.md`).

- **Post-hoc / reproduction hardening (D-125):** `study5_posthoc.py --out <clean scratch dir>` verifies non-destructively; `--audit-diagnostics` works on a clean clone (F1 ensemble diagnostic needs `results/study5/runs/forecaster`, otherwise skipped). HAR input diagnostics are training-only with both variants: 17 cells (missing days > 0) and 18 cells (missing days or RV at floor, incl. 1929-03-28 PerSv); the 18-cell variant reproduces the external audit's values (smearing -0.000607, max coefficient change 0.00730), so earlier "rough/approximation" wording was removed. `rho_table.json` hash is LF-normalised. Reproduction commands for Windows and macOS/Linux are in `README.md`, `START_HERE.md`, `results/study5/bundle/README.md`, `docs/study5/POSTHOC.md`. Not done: claims coverage for `docs/study5/RESULTS.md` (517 numeric tokens, each needs a registry source).

## Historical branch/session summaries

The complete chronological session log (Study 1 T00–T13, Study 2, Matthieu's course work, Study 5 development, controls, and audit sessions) is preserved verbatim in [`docs/history/HANDOVER_LOG.md`](docs/history/HANDOVER_LOG.md).

## Owner merge plan (after the final review)

End state: only `main` locally and on origin (plus `origin/course/foundation` and `origin/Matt_1.0` until Matthieu agrees), tag `v3.0` on `main`, `archive/*` tags for every historical branch, all worktrees removed and pruned, local caches cleaned, and a fresh-clone check of `main`. Run the blocks in order in PowerShell; stop at the first error. The CI workflow runs the Windows gates on the PR.

```powershell
# 1. Push the release branch (working tree must be clean)
cd "C:\_Programming\_GitHub\AI in finance"
git status --short                       # expect: no output
git switch egor/audit-fixes
git push origin egor/audit-fixes

# 2. Pull request and CI wait
gh pr create --base main --head egor/audit-fixes --title "Release v3.0: Study 5 (French industries), audit fixes, final report" --body "Release candidate v3.0. See HANDOVER.md, CHANGELOG.md and docs/FINAL.md. No retraining; locked files and registered results unchanged."
gh pr checks --watch --fail-fast         # wait until all checks are green

# 3. Merge (merge commit, keep the branch until the archive tags exist)
gh pr merge --merge --subject "Merge: v3.0 release"

# 4. Tag v3.0 on main
git switch main
git pull --ff-only origin main
git tag -a v3.0 -m "v3.0: Study 5 French-industry study, audit fixes, final report"
git push origin v3.0

# 5. Default branch (already main; this confirms it)
gh repo edit --default-branch main
gh repo view --json defaultBranchRef --jq .defaultBranchRef.name    # expect: main

# 6. Archive tags for historical branches (local ref if it exists, else origin)
git fetch origin --prune
$branches = 'egor/audit-fixes','egor/continue','egor/family-l','final','study2','study3','study45','Matt_1.0','audit-claude-full','study2-audit-claude','feature/s5-cdiag','feature/s5-ext','feature/s5-rho','course/foundation'
foreach ($b in $branches) {
  $ref = $null
  if (git rev-parse --verify -q "refs/heads/$b") { $ref = "refs/heads/$b" }
  elseif (git rev-parse --verify -q "refs/remotes/origin/$b") { $ref = "refs/remotes/origin/$b" }
  if (-not $ref) { Write-Host "skip $b (no such branch)"; continue }
  $tag = 'archive/' + ($b -replace '/','-')
  git tag -a $tag $ref -m "Archive of branch $b (before cleanup after v3.0)"
}
git push origin 'refs/tags/archive/*'
git tag --list 'archive/*'

# 7. Remove worktrees (never --force; if git refuses, stop and read the message), then prune
git worktree remove .wt/cdiag
git worktree remove .wt/ext
git worktree remove .wt/rho
git worktree remove ..\AI-in-finance-L
git worktree prune
git worktree list                        # expect: only the main repository

# 8. Delete local branches (each one has an archive tag; -D because some are not merged into main)
foreach ($b in 'egor/audit-fixes','egor/continue','egor/family-l','final','study2','study3','study45','audit-claude-full','study2-audit-claude','feature/s5-cdiag','feature/s5-ext','feature/s5-rho') {
  $tag = 'archive/' + ($b -replace '/','-')
  if ((git rev-parse "refs/heads/$b") -eq (git rev-parse "refs/tags/$tag^{commit}")) { git branch -D $b } else { Write-Host "NOT deleted: $b differs from $tag" }
}
git branch                               # expect: main only

# 9. Delete remote branches (keep course/foundation and Matt_1.0 until Matthieu agrees)
git push origin --delete egor/audit-fixes egor/continue egor/family-l final study2 study3 study45
git fetch origin --prune
git branch -a                            # expect: main, remotes/origin/main, remotes/origin/course/foundation, remotes/origin/Matt_1.0

# 10. Local cleanup: dry run first, then apply with a backup folder that already exists
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\maintenance\local_cleanup.ps1
New-Item -ItemType Directory -Force D:\aatc-backup | Out-Null     # any existing folder outside the repository
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\maintenance\local_cleanup.ps1 -Apply -BackupPath D:\aatc-backup

# 11. Fresh-clone check of main
$tmp = Join-Path $env:TEMP "aatc-final-check"
git clone https://github.com/EgoLev/AI-in-finance.git $tmp
cd $tmp
git describe --tags --exact-match        # expect: v3.0
uv sync --project environments/study5-family-l --locked
$env:PYTHONPATH = "src"
$py = ".\environments\study5-family-l\.venv\Scripts\python.exe"
& $py -m aatc.study5 bundle-verify --bundle results/study5/bundle
& $py scripts/study5_lock.py --check
& $py scripts/study5_family_l_lock.py --check
& $py -m pytest -q --no-cov tests/integration/test_final_claims.py
& $py -m pytest -q --no-cov -m slow tests/integration/test_final_report_notebook.py
```

`local_cleanup.ps1` lists what it removes and refuses to run when `git status` is dirty, the backup folder is missing, or an item contains a tracked file, a registered worktree or a virtual environment. Items classified `BACKUP-THEN-DELETE` (raw runs in `results/study5/runs`, `results/runs`, `results/cache`, Study 2 local runs, review leftovers) are zipped and verified in the backup folder before deletion.
