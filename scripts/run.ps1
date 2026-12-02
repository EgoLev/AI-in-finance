param(
    [string]$Step,
    [switch]$Status,
    [switch]$Stop,
    [switch]$Yes,
    [string]$Workers = 'auto',
    [switch]$Final,
    [switch]$ResumeFinal
)

$ErrorActionPreference = 'Stop'
$projectDir = Split-Path $PSScriptRoot -Parent

# The project interpreter only; there is deliberately no fallback to a python on PATH.
function Resolve-ProjectPython([string]$Root) {
    $candidate = Join-Path $Root '.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $candidate -PathType Leaf)) {
        throw ("The project environment is missing ($candidate). Create it from the repository root:`n" +
               "  uv venv .venv --python 3.12 --seed --prompt aif`n" +
               "  (alternative: py -3.12 -m venv .venv --prompt aif)`n" +
               "  .venv\Scripts\python -m pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple")
    }
    return (Resolve-Path -LiteralPath $candidate).Path
}

# Process id stored in .run/pid, or $null if the file is empty or not an integer.
function Read-PidFile([string]$Path) {
    $text = Get-Content -Raw -LiteralPath $Path -ErrorAction SilentlyContinue
    $value = 0
    if ($null -ne $text -and [int]::TryParse($text.Trim(), [ref]$value) -and $value -gt 0) { return $value }
    return $null
}

# True if .run/pid is empty and younger than 5 s: a start is about to write its process id.
function Test-PidFileStarting([string]$Path) {
    $item = Get-Item -LiteralPath $Path -ErrorAction SilentlyContinue
    return [bool]($item -and $item.Length -eq 0 -and ((Get-Date) - $item.LastWriteTime).TotalSeconds -lt 5)
}

function Test-RunPyProcess([int]$ProcessId) {
    $process = Get-CimInstance Win32_Process -Filter "ProcessId=$ProcessId"
    return [bool]($process -and $process.CommandLine -match '\brun\.py\b')
}

# The one-time test needs a person at an interactive console who types the phrase. Redirected
# standard input (a wrapper or an agent piping the phrase) is refused; -Yes does not bypass this.
function Confirm-FinalTest {
    if ([Console]::IsInputRedirected) {
        Write-Host 'The final test must be confirmed at an interactive console (standard input is redirected).'
        return $false
    }
    $answer = Read-Host 'This starts the ONE-TIME final test on the 2021-2025 data. Type RUN FINAL TEST to continue'
    if ($answer -cne 'RUN FINAL TEST') {
        Write-Host 'Confirmation text did not match; nothing was run.'
        return $false
    }
    return $true
}

Push-Location -LiteralPath $projectDir
try {
    $pidFile = Join-Path $projectDir '.run\pid'
    if ($Stop) {
        if (Test-Path -LiteralPath $pidFile) {
            $jobPid = Read-PidFile $pidFile
            if ($null -eq $jobPid -and (Test-PidFileStarting $pidFile)) {
                Write-Host 'A run is starting; try -Stop again in a few seconds.'
                exit 1
            }
            if ($null -eq $jobPid) {
                Write-Host 'Removing .run/pid: it is empty or does not contain a process id.'
            } elseif (Test-RunPyProcess $jobPid) {
                & taskkill /PID $jobPid /T /F
                # taskkill also fails when the process exited in the meantime; then only the file is left.
                if ($LASTEXITCODE -ne 0 -and (Get-Process -Id $jobPid -ErrorAction SilentlyContinue)) { exit $LASTEXITCODE }
            }
            # The launcher of the stopped run may remove the file at the same moment.
            Remove-Item -LiteralPath $pidFile -ErrorAction SilentlyContinue
        }
        exit 0
    }
    $python = Resolve-ProjectPython $projectDir
    if ($Status) {
        & $python run.py --status
        exit $LASTEXITCODE
    }
    if ($Step -notmatch '^(L[0-9]+|T)$') { throw 'Specify -Step Lx or -Step T.' }
    if ($Step -eq 'T' -and -not $Final) { throw 'The final test requires -Final.' }
    if ($Final -and $Step -ne 'T') { throw '-Final is only valid with -Step T.' }
    if ($ResumeFinal -and -not ($Step -eq 'T' -and $Final)) { throw '-ResumeFinal requires -Step T -Final.' }
    # Before any estimate or pid file: the final test runs only after an interactive confirmation.
    if ($Final -and -not (Confirm-FinalTest)) { exit 1 }
    if (Test-Path -LiteralPath $pidFile) {
        $jobPid = Read-PidFile $pidFile
        if ($null -eq $jobPid) {
            if (Test-PidFileStarting $pidFile) {
                throw 'Another start is in progress (.run/pid was just created). Use -Status or -Stop.'
            }
            Write-Host 'Removing stale .run/pid: it is empty or does not contain a process id.'
        } elseif (Test-RunPyProcess $jobPid) {
            throw "A run is registered in .run/pid (process $jobPid). Use -Status or -Stop."
        } else {
            Write-Host "Removing stale .run/pid: process $jobPid is no longer running."
        }
        Remove-Item -LiteralPath $pidFile -ErrorAction SilentlyContinue
    }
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
    if ($ResumeFinal) { $runArgs += '--resume-final' }
    & $python @runArgs --estimate | Tee-Object -Variable estimateLines | Out-Host
    $code = $LASTEXITCODE
    if ($code -eq 10) {
        if (-not $Yes) {
            $minutes = (($estimateLines -match '^Estimated wall time:') -split ' ')[3]
            if ((Read-Host "Estimated about $minutes min. Continue? (Y/N)") -notmatch '^(y|yes)$') { exit 0 }
        }
    } elseif ($code -ne 0) { exit $code }
    $startArgs = @($runArgs)
    if ($Final) { $startArgs += @('--confirm', '"RUN FINAL TEST"') }  # run.py refuses --final without it
    [void][IO.Directory]::CreateDirectory((Split-Path $pidFile))
    $stream = [IO.File]::Open($pidFile, 'CreateNew', 'Write', 'Read')
    $job = $null
    try {
        $job = Start-Process -FilePath $python -ArgumentList $startArgs -NoNewWindow -PassThru
        $null = $job.Handle
        $bytes = [Text.Encoding]::ASCII.GetBytes([string]$job.Id)
        $stream.Write($bytes, 0, $bytes.Length)
        $stream.Dispose()
        $job.WaitForExit()
        exit $job.ExitCode
    } finally {
        $stream.Dispose()
        # -Stop may delete the file at any moment: re-read without failing and remove only our own entry.
        $current = Get-Content -Raw -LiteralPath $pidFile -ErrorAction SilentlyContinue
        if ((Test-Path -LiteralPath $pidFile) -and
            ($null -eq $job -or ($null -ne $current -and $current.Trim() -eq [string]$job.Id))) {
            Remove-Item -LiteralPath $pidFile -ErrorAction SilentlyContinue
        }
    }
} finally {
    Pop-Location
}
