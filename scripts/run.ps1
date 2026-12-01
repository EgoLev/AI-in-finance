param(
    [string]$Step,
    [switch]$Status,
    [switch]$Stop,
    [switch]$Yes,
    [string]$Workers = 'auto',
    [switch]$Final
)

$ErrorActionPreference = 'Stop'
$projectDir = Split-Path $PSScriptRoot -Parent
Push-Location -LiteralPath $projectDir
try {
    $pidFile = Join-Path $projectDir '.run\pid'
    if ($Stop) {
        if (Test-Path -LiteralPath $pidFile) {
            $jobPid = [int](Get-Content -Encoding UTF8 -LiteralPath $pidFile)
            $job = Get-CimInstance Win32_Process -Filter "ProcessId=$jobPid"
            if ($job -and $job.CommandLine -match '\brun\.py\b') {
                & taskkill /PID $jobPid /T /F
                if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
            }
            Remove-Item -LiteralPath $pidFile
        }
        exit 0
    }
    $python = 'python'
    if (Test-Path -LiteralPath '.venv\Scripts\python.exe') {
        $python = (Resolve-Path '.venv\Scripts\python.exe').Path
    }
    if ($Status) {
        & $python run.py --status
        exit $LASTEXITCODE
    }
    if ($Step -notmatch '^(L[0-9]+|T)$') { throw 'Specify -Step Lx or -Step T.' }
    if ($Step -eq 'T' -and -not $Final) { throw 'The final test requires -Final.' }
    if (Test-Path -LiteralPath $pidFile) { throw 'A run is registered in .run/pid. Use -Status or -Stop.' }
    if ($Workers -eq 'auto') {
        $runtimeJson = & $python run.py --print-runtime
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        $runtime = $runtimeJson | ConvertFrom-Json
        $freeKB = (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory
        $ramWorkers = [math]::Floor($freeKB * 1KB / ($runtime.gb_per_worker * 1GB))
        $w = [math]::Max(1, [math]::Min([Environment]::ProcessorCount - 2, $ramWorkers))
    } else {
        $w = [int]$Workers
        if ($w -lt 1) { throw 'Workers must be positive.' }
    }
    $env:OMP_NUM_THREADS = '1'
    $env:MKL_NUM_THREADS = '1'
    $runArgs = @('run.py', '--step', $Step, '--workers', "$w")
    if ($Final) { $runArgs += '--final' }
    & $python @runArgs --estimate | Tee-Object -Variable estimateLines | Out-Host
    $code = $LASTEXITCODE
    if ($code -eq 10) {
        if (-not $Yes) {
            $minutes = (($estimateLines -match '^Estimated wall time:') -split ' ')[3]
            if ((Read-Host "Estimated about $minutes min. Continue? (Y/N)") -notmatch '^(y|yes)$') { exit 0 }
        }
    } elseif ($code -ne 0) { exit $code }
    [void][IO.Directory]::CreateDirectory((Split-Path $pidFile))
    $stream = [IO.File]::Open($pidFile, 'CreateNew', 'Write', 'Read')
    $job = $null
    try {
        $job = Start-Process -FilePath $python -ArgumentList $runArgs -NoNewWindow -PassThru
        $null = $job.Handle
        $bytes = [Text.Encoding]::ASCII.GetBytes([string]$job.Id)
        $stream.Write($bytes, 0, $bytes.Length)
        $stream.Dispose()
        $job.WaitForExit()
        exit $job.ExitCode
    } finally {
        $stream.Dispose()
        if ((Test-Path -LiteralPath $pidFile) -and
            ($null -eq $job -or (Get-Content -Encoding UTF8 -LiteralPath $pidFile) -eq [string]$job.Id)) {
            Remove-Item -LiteralPath $pidFile
        }
    }
} finally {
    Pop-Location
}
