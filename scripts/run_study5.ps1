# ASCII only; PowerShell 5 compatible.
param([Parameter(Mandatory=$true)][string]$Run, [int]$Workers = 0,
      [switch]$FirstFoldOnly, [string]$Scratch, [switch]$Stop, [switch]$Status)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$held = $false
$code = 1
$familyLPython = Join-Path $root "environments\study5-family-l\.venv\Scripts\python.exe"
$rootPython = Join-Path $root ".venv\Scripts\python.exe"
$python = if (Test-Path -LiteralPath $familyLPython) { $familyLPython } else { $rootPython }
Push-Location -LiteralPath $root
try {
    if (-not $Scratch -and -not $Stop -and -not $Status) {
        $tree = & git status --porcelain
        if ($LASTEXITCODE -ne 0 -or $tree) { throw "A clean git tree is required." }
    }
    $argsList = @("-B", "-u", "scripts/study5_runtime.py", "--run", $Run)
    if ($Workers -gt 0) { $argsList += @("--workers", "$Workers") }
    if ($FirstFoldOnly) { $argsList += "--first-fold-only" }
    if ($Scratch) { $argsList += @("--scratch", $Scratch) }
    if ($Stop) { $argsList += "--stop" }
    if ($Status) { $argsList += "--status" }
    if (-not $Stop -and -not $Status) {
        $free = (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory * 1KB
        if ($free -lt 6GB) { Write-Warning "Less than 6 GiB of RAM is free." }
        if (-not ("Study5ExecutionState" -as [type])) {
            Add-Type -TypeDefinition @"
using System.Runtime.InteropServices;
public static class Study5ExecutionState {
    [DllImport("kernel32.dll", SetLastError = true)]
    public static extern uint SetThreadExecutionState(uint flags);
}
"@
        }
        if ([Study5ExecutionState]::SetThreadExecutionState([uint32]2147483649) -eq 0) {
            throw "Cannot prevent system sleep."
        }
        $held = $true
    }
    $needsFamilyL = @("tuning_l", "controls_l", "pretest", "walkforward") -contains $Run
    if ($needsFamilyL -and -not (Test-Path -LiteralPath $familyLPython)) {
        throw "Missing environments/study5-family-l/.venv. Run: uv --directory environments/study5-family-l sync"
    }
    & $python @argsList
    $code = $LASTEXITCODE
    if ($code -eq 0 -and $Run -eq "pretest" -and -not $Scratch -and -not $FirstFoldOnly -and -not $Stop -and -not $Status) {
        & $python -m aatc.study5 pretest-receipt
        $code = $LASTEXITCODE
    }
} finally {
    if ($held) { [void][Study5ExecutionState]::SetThreadExecutionState([uint32]2147483648) }
    if (-not $Status) {
        $statusArgs = @("-B", "-u", "scripts/study5_runtime.py", "--run", $Run, "--status")
        if ($Scratch) { $statusArgs += @("--scratch", $Scratch) }
        & $python @statusArgs
    }
    Pop-Location
}
exit $code
