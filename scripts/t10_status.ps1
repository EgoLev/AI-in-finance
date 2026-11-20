# ASCII only; Windows PowerShell 5.1. Read-only: no output or state files are written.
$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $repoRoot
try {
    $statusJson = & "$repoRoot\.venv\Scripts\python.exe" -B -c "from aatc.cli import app; app()" t10 --status
    if ($LASTEXITCODE -ne 0) { throw "T10 status verification failed." }
    $status = $statusJson | ConvertFrom-Json
    $runId = if ($status.run_id) { $status.run_id } else { "not started" }
    Write-Host ("run_id: " + $runId)
    Write-Host ("Jobs overall: {0}/{1}" -f $status.finished_jobs, $status.total_jobs)
    foreach ($fold in $status.per_fold) {
        Write-Host ("Fold {0}: {1}/{2}" -f $fold.year, $fold.finished_jobs, $fold.total_jobs)
    }
    $current = if ($status.current_fold) { $status.current_fold } else { "none (not started or stitching)" }
    Write-Host ("Current fold: " + $current)
    Write-Host ("T10 process active: " + $status.active)
    if ($status.launcher_pid) { Write-Host ("Launcher PID: " + $status.launcher_pid) }
    if ($status.stale_launcher) { Write-Host "Stale launcher record detected; next start will recover it safely." }
    Write-Host ("Elapsed session time: {0:N2} h" -f ($status.elapsed_seconds / 3600))
    if (-not $status.elapsed_time_complete) { Write-Host "Elapsed time is a lower bound: an earlier crash lost timing." }
    if ($null -eq $status.rough_eta_seconds) {
        Write-Host "Rough ETA: unavailable with current free RAM"
    } else {
        Write-Host ("Rough ETA: {0:N2} h (saved measurements, current free RAM)" -f ($status.rough_eta_seconds / 3600))
    }
    if ($status.complete) {
        Write-Host "DONE (all jobs, hashes and fold-2013 comparison verified)"
    } elseif ($status.finished_jobs -eq $status.total_jobs) {
        Write-Host "JOBS DONE; final stitching/verification pending"
    }
} finally {
    Pop-Location
}
