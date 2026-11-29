# AATC kit v2 - one-time setup (Windows PowerShell 5.1+ or PowerShell 7)
# Run from the kit folder:  powershell -ExecutionPolicy Bypass -File .\setup.ps1
# ASCII only on purpose (Windows PowerShell 5.1 reads BOM-less files as ANSI).

$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot

function Write-Step([string]$Message) {
    Write-Host ""
    Write-Host "==> $Message" -ForegroundColor Cyan
}

function Invoke-Checked {
    param(
        [Parameter(Mandatory = $true)][string]$File,
        [string[]]$Arguments = @()
    )
    & $File @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed (exit $LASTEXITCODE): $File $($Arguments -join ' ')"
    }
}

Write-Step "1/6 Checking tools"
foreach ($tool in @("git", "uv")) {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
        throw "'$tool' is not installed or not on PATH. Install it and run this script again."
    }
}
Invoke-Checked "git" @("--version")
Invoke-Checked "uv" @("--version")
if ($PSScriptRoot -match "\s") {
    Write-Host "Note: the folder path contains spaces. It works, but a path without spaces is safer." -ForegroundColor Yellow
}

Write-Step "2/6 Git identity"
$name = git config --global user.name
$email = git config --global user.email
if (-not $name -or $name -eq "Your Name") {
    $name = Read-Host "Your name for git commits"
    Invoke-Checked "git" @("config", "--global", "user.name", $name)
}
if (-not $email -or $email -like "you@*") {
    $email = Read-Host "Your e-mail for git commits (the one on your GitHub account)"
    Invoke-Checked "git" @("config", "--global", "user.email", $email)
}
Write-Host "Commits will be signed as: $name <$email>"

Write-Step "3/6 Python environment (uv sync, downloads packages once)"
Invoke-Checked "uv" @("sync", "--all-extras")

Write-Step "4/6 Toolchain checks (the same gates the agent uses)"
Invoke-Checked "uv" @("run", "ruff", "format", "--check", ".")
Invoke-Checked "uv" @("run", "ruff", "check", ".")
Invoke-Checked "uv" @("run", "mypy", "src")
Invoke-Checked "uv" @("run", "pytest", "-q")

Write-Step "5/6 Git repository"
if (Test-Path -LiteralPath (Join-Path $PSScriptRoot ".git")) {
    Write-Host "A git repository already exists here - skipping init and first commit." -ForegroundColor Yellow
} else {
    Invoke-Checked "git" @("init", "-b", "main")
    Invoke-Checked "git" @("add", "-A")
    Invoke-Checked "git" @("commit", "-m", "chore: bootstrap AATC kit v2")
    Write-Host "Created repository with the first commit on 'main'."
}

Write-Step "6/6 GitHub remote (optional)"
$remotes = @(git remote)
if ($remotes -contains "origin") {
    Write-Host "Remote 'origin' already configured: $(git remote get-url origin)"
} else {
    $remote = Read-Host "URL of a NEW, EMPTY GitHub repository (press Enter to skip)"
    if ($remote) {
        Invoke-Checked "git" @("remote", "add", "origin", $remote)
        Invoke-Checked "git" @("push", "-u", "origin", "main")
    } else {
        Write-Host "Skipped. The agent works locally; you can add a remote later."
    }
}

Write-Host ""
Write-Host "Setup complete." -ForegroundColor Green
Write-Host "Next: open this folder in VS Code, set Codex to 'Agent (full access)',"
Write-Host "start a new Codex thread and paste the MASTER PROMPT from START_HERE.md."
