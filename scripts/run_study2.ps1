# ASCII only, no persistent power changes. The Python supervisor owns the entire process tree.
param(
    [Parameter(Mandatory=$true)][string]$Step,
    [switch]$Stop,
    [switch]$Status,
    [switch]$HumanLaunch
)
$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $repoRoot
try {
    $arguments = @("-B", "-u", "scripts/study2_runtime.py", "--step", $Step)
    if ($Stop) { $arguments += "--stop" }
    if ($Status) { $arguments += "--status" }
    if ($HumanLaunch) { $arguments += "--human-launch" }
    & "$repoRoot\.venv\Scripts\python.exe" @arguments
    $result = $LASTEXITCODE
} finally {
    Pop-Location
}
exit $result
