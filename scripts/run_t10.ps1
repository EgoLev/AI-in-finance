# ASCII only; compatible with Windows PowerShell 5.1. No persistent power changes.
param([switch]$Stop)

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
$exitCode = 1
$sleepHeld = $false
Push-Location -LiteralPath $repoRoot
try {
    if ($Stop) {
        & "$repoRoot\.venv\Scripts\python.exe" -B scripts/t10_runtime.py --stop
        $exitCode = $LASTEXITCODE
    } else {
    $tree = & git status --porcelain
    if ($LASTEXITCODE -ne 0) { throw "Cannot inspect git status." }
    if ($tree) { throw "Git tree must be clean. Commit or restore local edits first." }

    # Read-only: checks the frozen protocol lock and reuses saved T09 measurements.
    $preflightJson = & uv run aatc t10 --preflight
    if ($LASTEXITCODE -ne 0) { throw "T10 preflight failed." }
    $preflight = $preflightJson | ConvertFrom-Json
    Write-Host ("Free RAM: {0:N2} GiB; total RAM: {1:N2} GiB; worker ceiling: {2}" -f `
        $preflight.free_ram_gib, $preflight.total_ram_gib, $preflight.worker_ceiling)
    if ($null -eq $preflight.estimated_hours) {
        Write-Warning "Not enough RAM to estimate all folds safely. Free more RAM before continuing."
    } else {
        Write-Host ("Estimated full-run hours: {0:N2} (saved measurements, 25% margin)." -f `
            $preflight.estimated_hours)
    }
    if ($preflight.free_ram_gib -lt 6) {
        Write-Warning "Less than 6 GiB RAM is free. Close other applications if possible."
        [void](Read-Host "Press Enter to continue, or Ctrl+C to cancel")
    }

    if (-not ("T10ExecutionState" -as [type])) {
        Add-Type -TypeDefinition @"
using System.Runtime.InteropServices;
public static class T10ExecutionState {
    [DllImport("kernel32.dll", SetLastError = true)]
    public static extern uint SetThreadExecutionState(uint flags);
}
"@
    }
    # ES_CONTINUOUS | ES_SYSTEM_REQUIRED; display may sleep normally.
    $state = [T10ExecutionState]::SetThreadExecutionState([uint32]2147483649)
    if ($state -eq 0) { throw "Cannot temporarily prevent idle system sleep." }
    $sleepHeld = $true
    Write-Host "Starting/resuming T10. Ctrl+C stops safely; rerun this script to resume."
    Write-Host "Progress log: results/cache/t10-progress.log"
    # Python appends UTF-8 logging itself; no PowerShell file redirection or Tee-Object.
    # The supervisor owns a kill-on-close Windows Job Object for the complete process tree.
    & "$repoRoot\.venv\Scripts\python.exe" -B -u scripts/t10_runtime.py
    $exitCode = $LASTEXITCODE
    }
} catch {
    Write-Host ("T10 stopped: " + $_.Exception.Message)
    $exitCode = 1
} finally {
    if ($sleepHeld) {
        [void][T10ExecutionState]::SetThreadExecutionState([uint32]2147483648)
    }
    try {
        $statusJson = & uv run aatc t10 --status
        if ($LASTEXITCODE -ne 0) { throw "Status verification failed; inspect the progress log." }
        $status = $statusJson | ConvertFrom-Json
        if ($status.complete) {
            Write-Host ("DONE run_id=" + $status.run_id)
            Write-Host "All jobs, hashes and the fold-2013 byte comparison passed."
        } else {
            Write-Host ("Jobs remaining: {0}/{1}; run_id={2}" -f `
                $status.remaining_jobs, $status.total_jobs, $status.run_id)
            Write-Host "safe to resume: run the same command again"
        }
    } catch {
        Write-Host $_.Exception.Message
        $exitCode = 1
    }
    Pop-Location
}
exit $exitCode
