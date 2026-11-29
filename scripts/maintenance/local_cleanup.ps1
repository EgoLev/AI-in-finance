<#
.SYNOPSIS
    Removes regenerable local caches, scratch folders and leftover review clones of this project.

.DESCRIPTION
    Default is a DRY RUN: it lists what would be removed and the total size. Nothing is touched
    unless -Apply is given.

    Item classes
      DELETE            regenerable cache or scratch (nothing in git, tests or docs needs it).
      BACKUP-THEN-DELETE  not reproducible from git + the committed bundle (raw runs, run logs,
                        review leftovers). With -Apply each one is zipped into -BackupPath first,
                        the archive is verified file by file (size and SHA-256), and only then
                        is the original removed.
      KEEP              never touched: .venv, environments\*\.venv, every tracked file, the git
                        directory and the repository root itself.

    Safety rules (the script refuses to run otherwise)
      * `git status --porcelain` of the repository must be empty.
      * -BackupPath, when given, must be an existing directory outside the repository.
      * With -Apply and at least one BACKUP-THEN-DELETE item, -BackupPath is required.
      * An item is skipped with a message if it contains a tracked file, is a registered git
        worktree (remove those with `git worktree remove <path>` first), or overlaps a KEEP path.

.PARAMETER Apply
    Really delete. Without it nothing is changed.

.PARAMETER BackupPath
    Existing directory that receives one zip per BACKUP-THEN-DELETE item plus backup_manifest.json.

.EXAMPLE
    .\scripts\maintenance\local_cleanup.ps1
    .\scripts\maintenance\local_cleanup.ps1 -Apply -BackupPath D:\aatc-backup
#>
[CmdletBinding()]
param(
    [switch]$Apply,
    [string]$BackupPath
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path.TrimEnd('\')
$SiblingRoot = Split-Path -Parent $RepoRoot

function Get-NormalPath([string]$Path) {
    return [System.IO.Path]::GetFullPath($Path).TrimEnd('\')
}

function Test-IsSameOrInside([string]$Path, [string]$Parent) {
    $p = (Get-NormalPath $Path).ToLowerInvariant()
    $q = (Get-NormalPath $Parent).ToLowerInvariant()
    return ($p -eq $q) -or $p.StartsWith($q + '\')
}

function Invoke-Git([string]$Dir, [string[]]$GitArgs, [switch]$Soft) {
    $out = & git -C $Dir @GitArgs 2>$null
    if ($LASTEXITCODE -ne 0) {
        if ($Soft) { return $null }
        throw "git $($GitArgs -join ' ') failed in $Dir; refusing to continue."
    }
    $lines = New-Object System.Collections.Generic.List[string]
    foreach ($l in $out) { if ($null -ne $l -and "$l" -ne '') { $lines.Add("$l") } }
    return , $lines.ToArray()
}

function Test-HasReparsePoint([string]$Path, [string]$StopAt) {
    # True when the path, one of its ancestors below $StopAt, or anything inside it is a junction/symlink.
    $current = Get-NormalPath $Path
    $stop = Get-NormalPath $StopAt
    while ($current.Length -gt $stop.Length -and (Test-IsSameOrInside $current $stop)) {
        if ((Get-Item -LiteralPath $current -Force).Attributes -band [System.IO.FileAttributes]::ReparsePoint) { return $true }
        $current = Split-Path -Parent $current
    }
    if (Test-Path -LiteralPath $Path -PathType Container) {
        $inner = Get-ChildItem -LiteralPath $Path -Recurse -Force -Attributes ReparsePoint | Select-Object -First 1
        if ($null -ne $inner) { return $true }
    }
    return $false
}

function Get-Inventory([string]$Path) {
    if (Test-Path -LiteralPath $Path -PathType Leaf) {
        $f = Get-Item -LiteralPath $Path -Force
        return [pscustomobject]@{ Files = 1L; Dirs = 0L; Bytes = $f.Length; Newest = $f.LastWriteTimeUtc.Ticks }
    }
    $files = 0L; $dirs = 0L; $bytes = 0L; $newest = 0L
    foreach ($e in (Get-ChildItem -LiteralPath $Path -Recurse -Force)) {
        if ($e.PSIsContainer) { $dirs++ }
        else { $files++; $bytes += $e.Length }
        if ($e.LastWriteTimeUtc.Ticks -gt $newest) { $newest = $e.LastWriteTimeUtc.Ticks }
    }
    return [pscustomobject]@{ Files = $files; Dirs = $dirs; Bytes = $bytes; Newest = $newest }
}

function Get-TreeSize([string]$Path) {
    return (Get-Inventory $Path).Bytes
}

function Format-Size([long]$Bytes) {
    if ($Bytes -ge 1GB) { return ('{0:N2} GB' -f ($Bytes / 1GB)) }
    return ('{0:N1} MB' -f ($Bytes / 1MB))
}

# --- Preconditions ---------------------------------------------------------------------------
$status = Invoke-Git $RepoRoot @('status', '--porcelain')
if ($status.Count -gt 0) {
    throw "git status is not clean; commit or stash first. Nothing was changed."
}
if ($BackupPath) {
    if (-not (Test-Path -LiteralPath $BackupPath -PathType Container)) {
        throw "BackupPath does not exist: $BackupPath"
    }
    $BackupPath = (Resolve-Path -LiteralPath $BackupPath).Path.TrimEnd('\')
    if (Test-IsSameOrInside $BackupPath $RepoRoot) { throw 'BackupPath must be outside the repository.' }
}

# --- KEEP paths and registered worktrees -----------------------------------------------------
$Keep = @((Join-Path $RepoRoot '.venv'), (Join-Path $RepoRoot '.git'))
$envDir = Join-Path $RepoRoot 'environments'
if (Test-Path -LiteralPath $envDir) {
    Get-ChildItem -LiteralPath $envDir -Directory -Force | ForEach-Object {
        $Keep += (Join-Path $_.FullName '.venv')
    }
}
$Worktrees = @()
$worktreeLines = Invoke-Git $RepoRoot @('worktree', 'list', '--porcelain')
foreach ($line in $worktreeLines) {
    if ($line -like 'worktree *') { $Worktrees += (Get-NormalPath ($line.Substring(9))) }
}

# --- Item list -------------------------------------------------------------------------------
$Items = New-Object System.Collections.Generic.List[object]
function Add-Item([string]$Path, [string]$Class, [string]$Reason) {
    $full = Get-NormalPath $Path
    if (-not (Test-Path -LiteralPath $full)) { return }
    $Items.Add([pscustomobject]@{ Path = $full; Class = $Class; Reason = $Reason; Size = 0L; Skip = $null; Inventory = $null })
}

# Regenerable caches and scratch inside the repository.
Add-Item (Join-Path $RepoRoot '.coverage') 'DELETE' 'coverage data file, regenerated by pytest-cov'
foreach ($name in '.hypothesis', '.mypy_cache', '.ruff_cache', '.pytest_cache', '.pytest_tmp', '.repro_check', '.uv-cache') {
    Add-Item (Join-Path $RepoRoot $name) 'DELETE' 'regenerable cache or test scratch (the next uv sync/pytest run recreates it; .uv-cache needs network once)'
}
Add-Item (Join-Path $RepoRoot 'results\study2\evaluation\.uv-cache') 'DELETE' 'uv cache inside the Study 2 evaluation folder (ignored)'
Add-Item (Join-Path $RepoRoot 'results\study5\scratch') 'DELETE' 'Study 5 scratch folder (ignored)'

# Raw runs and logs that git plus the committed bundle cannot recreate without hours of training.
Add-Item (Join-Path $RepoRoot 'results\study5\runs') 'BACKUP-THEN-DELETE' 'Study 5 raw units (tuning, controls, pretest, walkforward, forecaster); the bundle replaces them for verification, tuning_curves.csv is already exported'
Add-Item (Join-Path $RepoRoot 'results\runs') 'BACKUP-THEN-DELETE' 'Study 1 raw run outputs (T10 training, hours to recreate)'
Add-Item (Join-Path $RepoRoot 'results\study2\runs') 'BACKUP-THEN-DELETE' 'Study 2 raw runs (ignored)'
Add-Item (Join-Path $RepoRoot 'results\study2\staging') 'BACKUP-THEN-DELETE' 'Study 2 staging outputs (ignored)'
Add-Item (Join-Path $RepoRoot 'results\study2\runtime-D066.json') 'BACKUP-THEN-DELETE' 'Study 2 runtime record (ignored)'
Add-Item (Join-Path $RepoRoot 'results\study2\K-data-check.json') 'BACKUP-THEN-DELETE' 'Study 2 market check record (ignored)'
Add-Item (Join-Path $RepoRoot 'results\cache') 'BACKUP-THEN-DELETE' 'launcher state, progress logs and diagnosis scratch of earlier runs (ignored)'

# __pycache__ folders outside KEEP, .uv-cache and .wt.
$skipRoots = @((Join-Path $RepoRoot '.wt')) + $Keep + @($Items | ForEach-Object { $_.Path })
Get-ChildItem -LiteralPath $RepoRoot -Recurse -Force -Directory -Filter '__pycache__' |
    Where-Object {
        $p = $_.FullName
        -not ($skipRoots | Where-Object { Test-IsSameOrInside $p $_ })
    } | ForEach-Object { Add-Item $_.FullName 'DELETE' 'Python bytecode cache' }

# Leftover clones and review folders (never registered worktrees: those need `git worktree remove`).
# A sibling is only a candidate when it is positively identified: a git clone that shares a root commit
# with this repository, or a folder on the explicit allowlist below.
$ExactNameAllowlist = @('AI-finance-audit-68acec8')
$repoRoots = Invoke-Git $RepoRoot @('rev-list', '--max-parents=0', 'HEAD')
function Add-SkippedItem([string]$Path, [string]$Reason, [string]$Why) {
    $Items.Add([pscustomobject]@{ Path = $Path; Class = 'DELETE'; Reason = $Reason; Size = 0L; Skip = $Why; Inventory = $null })
}
function Add-CloneItem([string]$Path, [string]$Reason) {
    $full = Get-NormalPath $Path
    if (-not (Test-Path -LiteralPath $full)) { return }
    $name = Split-Path -Leaf $full
    if (-not (Test-Path -LiteralPath (Join-Path $full '.git'))) {
        if ($ExactNameAllowlist -contains $name) { Add-Item $full 'DELETE' "$Reason (explicit allowlist, not a git clone)" }
        else { Add-SkippedItem $full $Reason 'not identified as a clone of this repository (no .git, not on the allowlist)' }
        return
    }
    $theirRoots = Invoke-Git $full @('rev-list', '--max-parents=0', 'HEAD') -Soft
    $shared = $false
    if ($null -ne $theirRoots) { foreach ($r in $theirRoots) { if ($repoRoots -contains $r) { $shared = $true } } }
    if (-not $shared) {
        Add-SkippedItem $full $Reason 'git repository without a root commit shared with this repository'
        return
    }
    $class = 'DELETE'
    $why = $Reason
    $dirty = Invoke-Git $full @('status', '--porcelain') -Soft
    if ($null -eq $dirty -or $dirty.Count -gt 0) {
        $class = 'BACKUP-THEN-DELETE'; $why = "$Reason; has uncommitted or untracked files"
    }
    else {
        $refs = Invoke-Git $full @('for-each-ref', '--format=%(objectname)') -Soft
        if ($null -eq $refs) { $class = 'BACKUP-THEN-DELETE'; $why = "$Reason; refs unreadable" }
        else {
            foreach ($sha in $refs) {
                & git -C $RepoRoot cat-file -e $sha 2>$null
                if ($LASTEXITCODE -ne 0) { $class = 'BACKUP-THEN-DELETE'; $why = "$Reason; has commits unknown to this repository"; break }
            }
        }
    }
    Add-Item $full $class $why
}
Add-CloneItem (Join-Path $RepoRoot '.wt\cc') 'standalone clone left in .wt (not a registered worktree)'
foreach ($pattern in 'AI-finance-audit-*', 'final-review-*') {
    Get-ChildItem -LiteralPath $SiblingRoot -Directory -Filter $pattern -Force |
        ForEach-Object { Add-CloneItem $_.FullName 'sibling audit or final-review copy of this project' }
}
Add-CloneItem (Join-Path $SiblingRoot 'AI-in-finance-L') 'leftover Family L worktree folder'

# --- Validate items --------------------------------------------------------------------------
foreach ($item in $Items) {
    if ($item.Skip) { continue }
    if ($Worktrees -contains $item.Path) { $item.Skip = 'registered git worktree: run `git worktree remove` first'; continue }
    foreach ($w in $Worktrees) {
        if ($w -ne $RepoRoot -and (Test-IsSameOrInside $w $item.Path)) { $item.Skip = "contains registered worktree $w"; break }
    }
    if ($item.Skip) { continue }
    foreach ($k in $Keep) {
        if ((Test-IsSameOrInside $item.Path $k) -or (Test-IsSameOrInside $k $item.Path)) { $item.Skip = "overlaps KEEP path $k"; break }
    }
    if ($item.Skip) { continue }
    $stopAt = if (Test-IsSameOrInside $item.Path $RepoRoot) { $RepoRoot } else { $SiblingRoot }
    if (Test-HasReparsePoint $item.Path $stopAt) { $item.Skip = 'contains or sits behind a junction/symlink'; continue }
    if (Test-IsSameOrInside $item.Path $RepoRoot) {
        $rel = $item.Path.Substring($RepoRoot.Length).TrimStart('\') -replace '\\', '/'
        $tracked = Invoke-Git $RepoRoot @('ls-files', '--', $rel)
        if ($tracked.Count -gt 0) { $item.Skip = 'contains tracked files'; continue }
    }
    elseif (Test-IsSameOrInside $RepoRoot $item.Path) { $item.Skip = 'contains the repository'; continue }
    $item.Inventory = Get-Inventory $item.Path
    $item.Size = $item.Inventory.Bytes
}

# --- Report ----------------------------------------------------------------------------------
$active = @($Items | Where-Object { -not $_.Skip })
$skipped = @($Items | Where-Object { $_.Skip })
Write-Host ''
Write-Host ('Mode: ' + $(if ($Apply) { 'APPLY' } else { 'DRY RUN (nothing is changed)' }))
Write-Host "Repository: $RepoRoot"
Write-Host 'KEEP (never touched): .venv, environments\*\.venv, all tracked files, .git'
Write-Host ''
$active | Sort-Object Class, Path | ForEach-Object {
    Write-Host ('{0,-20} {1,10}  {2}' -f $_.Class, (Format-Size $_.Size), $_.Path)
    Write-Host ('{0,-20} {1,10}  {2}' -f '', '', $_.Reason)
}
foreach ($class in 'DELETE', 'BACKUP-THEN-DELETE') {
    $sum = 0L
    $n = 0
    foreach ($i in $active) { if ($i.Class -eq $class) { $sum += $i.Size; $n++ } }
    Write-Host ('Total {0}: {1} items, {2}' -f $class, $n, (Format-Size $sum))
}
foreach ($s in $skipped) { Write-Host ('SKIPPED {0}: {1}' -f $s.Path, $s.Skip) }

if (-not $Apply) {
    Write-Host ''
    Write-Host 'Dry run finished. Re-run with -Apply (and -BackupPath <existing folder>) to remove these items.'
    return
}

# --- Apply -----------------------------------------------------------------------------------
$backupItems = @($active | Where-Object { $_.Class -eq 'BACKUP-THEN-DELETE' })
if ($backupItems.Count -gt 0 -and -not $BackupPath) {
    throw 'BACKUP-THEN-DELETE items exist: pass -BackupPath <existing folder>. Nothing was changed.'
}
if ($BackupPath) {
    if (Test-HasReparsePoint $BackupPath ([System.IO.Path]::GetPathRoot($BackupPath))) { throw 'BackupPath sits behind a junction/symlink.' }
    foreach ($i in $active) {
        if ((Test-IsSameOrInside $BackupPath $i.Path) -or (Test-IsSameOrInside $i.Path $BackupPath)) {
            throw "BackupPath overlaps a removal candidate ($($i.Path)); choose another folder. Nothing was changed."
        }
    }
}

function Get-FileSha256([string]$File) {
    $sha = [System.Security.Cryptography.SHA256]::Create()
    $stream = [System.IO.File]::OpenRead($File)
    try { return [BitConverter]::ToString($sha.ComputeHash($stream)).Replace('-', '') }
    finally { $stream.Dispose(); $sha.Dispose() }
}

function New-VerifiedArchive([string]$Source, [string]$Zip) {
    $isLeaf = Test-Path -LiteralPath $Source -PathType Leaf
    $base = if ($isLeaf) { Split-Path -Parent $Source } else { $Source }
    $entries = if ($isLeaf) { @(Get-Item -LiteralPath $Source -Force) } else { @(Get-ChildItem -LiteralPath $Source -Recurse -Force) }
    $files = @($entries | Where-Object { -not $_.PSIsContainer })
    $dirs = @($entries | Where-Object { $_.PSIsContainer })
    function Get-EntryName($item) { return ($item.FullName.Substring($base.Length).TrimStart('\') -replace '\\', '/') }
    $archive = [System.IO.Compression.ZipFile]::Open($Zip, 'Create')
    try {
        foreach ($d in $dirs) { [void]$archive.CreateEntry((Get-EntryName $d) + '/') }
        foreach ($f in $files) {
            [void][System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile($archive, $f.FullName, (Get-EntryName $f), 'Optimal')
        }
    }
    finally { $archive.Dispose() }
    $read = [System.IO.Compression.ZipFile]::OpenRead($Zip)
    try {
        if ($read.Entries.Count -ne ($files.Count + $dirs.Count)) { throw "archive entry count differs for $Source" }
        foreach ($d in $dirs) {
            if ($null -eq $read.GetEntry((Get-EntryName $d) + '/')) { throw "archive directory entry missing: $(Get-EntryName $d)" }
        }
        $sha = [System.Security.Cryptography.SHA256]::Create()
        foreach ($f in $files) {
            $name = Get-EntryName $f
            $entry = $read.GetEntry($name)
            if ($null -eq $entry -or $entry.Length -ne $f.Length) { throw "archive entry missing or wrong size: $name" }
            $stream = $entry.Open()
            try { $hash = [BitConverter]::ToString($sha.ComputeHash($stream)).Replace('-', '') }
            finally { $stream.Dispose() }
            if ($hash -ne (Get-FileSha256 $f.FullName)) { throw "archive hash differs: $name" }
        }
        $sha.Dispose()
    }
    finally { $read.Dispose() }
    return ($files.Count + $dirs.Count)
}

$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$manifest = @()
if ($backupItems.Count -gt 0) {
    $target = Join-Path $BackupPath "aatc-local-backup-$stamp"
    New-Item -ItemType Directory -Path $target | Out-Null
    foreach ($item in $backupItems) {
        $anchor = if (Test-IsSameOrInside $item.Path $RepoRoot) { $RepoRoot } else { $SiblingRoot }
        $label = ($item.Path.Substring($anchor.Length).TrimStart('\') -replace '[\\/:]', '_').TrimStart('.')
        if ($anchor -eq $RepoRoot) { $label = 'repo_' + $label } else { $label = 'sibling_' + $label }
        $zip = Join-Path $target ($label + '.zip')
        Write-Host "Backing up $($item.Path) ..."
        $count = New-VerifiedArchive $item.Path $zip
        $manifest += [pscustomobject]@{ source = $item.Path; archive = $zip; files = $count; bytes = $item.Size; sha256 = (Get-FileSha256 $zip) }
        Write-Host "  verified $count files -> $zip"
    }
    $manifest | ConvertTo-Json -Depth 3 | Set-Content -LiteralPath (Join-Path $target 'backup_manifest.json') -Encoding UTF8
}

# Abort before any deletion when a backed-up item changed after it was inventoried and archived.
foreach ($item in $backupItems) {
    $now = Get-Inventory $item.Path
    $was = $item.Inventory
    if ($now.Files -ne $was.Files -or $now.Dirs -ne $was.Dirs -or $now.Bytes -ne $was.Bytes -or $now.Newest -ne $was.Newest) {
        throw "$($item.Path) changed while it was being backed up; nothing was deleted. Close programs using it and run again."
    }
}

foreach ($item in ($active | Sort-Object { $_.Path.Length } -Descending)) {
    if (-not (Test-Path -LiteralPath $item.Path)) { continue }
    Write-Host "Removing $($item.Path)"
    Remove-Item -LiteralPath $item.Path -Recurse -Force
}
$wt = Join-Path $RepoRoot '.wt'
if ((Test-Path -LiteralPath $wt) -and -not (Get-ChildItem -LiteralPath $wt -Force)) { Remove-Item -LiteralPath $wt -Force }
Write-Host 'Done. Run `git status` to confirm the repository is still clean.'
