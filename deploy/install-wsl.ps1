<#
.SYNOPSIS
  Checks a Windows machine for serveur-ia (WSL2, Docker Desktop with the WSL backend, GPU in WSL, memory given to WSL)
  and, when everything is in place, runs deploy/install.sh inside WSL.

.DESCRIPTION
  Nothing is changed unless you ask. In particular %UserProfile%\.wslconfig is only touched with -SetWslMemory,
  and the previous file is copied to .wslconfig.bak-<timestamp> first.

.PARAMETER Distro
  WSL distribution to use (default: the default one).

.PARAMETER SetWslMemory
  Gives WSL this many GiB of memory in .wslconfig (Strata needs about 72, Maya 64). WSL is restarted by you:
  run 'wsl --shutdown' afterwards.

.PARAMETER Search
  Also starts the Search module companions (SearXNG and a headless browser): adds --search to install.sh.

.PARAMETER CheckOnly
  Verify and report; do not install.

.PARAMETER InstallArgs
  Extra arguments for install.sh (for example '--lan --tag v0.1.0').
#>
[CmdletBinding()]
param(
  [string]$Distro,
  [int]$SetWslMemory = 0,
  [switch]$Search,
  [switch]$CheckOnly,
  [string]$InstallArgs = ''
)

$ErrorActionPreference = 'Stop'
$failed = $false
function Ok($m)   { Write-Host "  ok    $m" -ForegroundColor Green }
function Warn($m) { Write-Host "  WARN  $m" -ForegroundColor Yellow }
function Bad($m)  { Write-Host "  FAIL  $m" -ForegroundColor Red; $script:failed = $true }
$wslArgs = @(); if ($Distro) { $wslArgs = @('-d', $Distro) }

Write-Host 'Checking Windows'
$build = [Environment]::OSVersion.Version.Build
if ($build -ge 19044) { Ok "Windows build $build" } else { Bad "Windows build $build is too old for GPU support in WSL2 (need 19044 or later)" }

Write-Host 'Checking the NVIDIA driver'
$smi = Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue
if ($smi) {
  Ok ("driver: " + ((& nvidia-smi.exe --query-gpu=name,memory.total,driver_version --format=csv,noheader) -join '; '))
} else {
  Bad 'nvidia-smi.exe not found: install the NVIDIA Windows driver (it also serves WSL2; do not install a Linux driver inside WSL)'
}

Write-Host 'Checking WSL2'
$wsl = Get-Command wsl.exe -ErrorAction SilentlyContinue
if (-not $wsl) {
  Bad 'wsl.exe not found: run "wsl --install" in an administrator terminal, restart, then run this script again'
} else {
  $status = (& wsl.exe --status 2>&1 | Out-String) -replace "`0", ''
  if ($status -match '(?i)(version|version par d)[^\r\n]*:\s*2') { Ok 'default WSL version is 2' } else { Warn 'default WSL version may not be 2: "wsl --set-default-version 2"' }
  $distros = (& wsl.exe -l -q 2>&1 | Out-String) -replace "`0", ''
  if ($distros.Trim()) { Ok ('distributions: ' + (($distros -split "\r?\n" | Where-Object { $_ }) -join ', ')) } else { Bad 'no WSL distribution: "wsl --install -d Ubuntu-24.04"' }
}

if (-not $failed) {
  $gpuInWsl = (& wsl.exe @wslArgs -- nvidia-smi -L 2>&1 | Out-String) -replace "`0", ''
  if ($gpuInWsl -match 'GPU 0') { Ok "GPU visible inside WSL ($((($gpuInWsl -split "\r?\n" | Where-Object { $_ -match '^GPU' }).Count)) card(s))" }
  else { Bad 'nvidia-smi does not see a GPU inside WSL: update the Windows NVIDIA driver, then "wsl --shutdown"' }

  $dockerInWsl = (& wsl.exe @wslArgs -- sh -c 'docker info --format "{{.ServerVersion}}" 2>&1' | Out-String).Trim()
  if ($dockerInWsl -match '^\d+\.\d+') { Ok "docker $dockerInWsl reachable from WSL" }
  else { Bad 'docker is not reachable from WSL: install Docker Desktop, then Settings > Resources > WSL integration > enable your distribution' }
}

Write-Host 'Checking the memory given to WSL'
$memKb = [int64](((& wsl.exe @wslArgs -- sh -c "awk '/MemTotal/ {print `$2}' /proc/meminfo" 2>$null | Out-String) -replace "`0", '').Trim() -as [int64])
$memGiB = [math]::Round($memKb / 1048576)
$config = Join-Path $env:UserProfile '.wslconfig'
if ($memGiB -ge 80) { Ok "WSL has $memGiB GiB of RAM (enough for Strata and Maya)" }
elseif ($memGiB -ge 16) { Warn "WSL has $memGiB GiB of RAM: fine for the Audio module; Strata needs about 72, Maya 64. Use -SetWslMemory <GiB> to raise it" }
else { Warn "WSL has only $memGiB GiB of RAM (default is half of the machine). Use -SetWslMemory <GiB> to raise it" }

if ($SetWslMemory -gt 0) {
  if (Test-Path $config) {
    $backup = "$config.bak-$(Get-Date -Format yyyyMMdd-HHmmss)"
    Copy-Item $config $backup
    Ok "previous .wslconfig saved as $backup"
    $lines = Get-Content $config
  } else { $lines = @() }
  # Replace the memory line of [wsl2], or add the section.
  if ($lines -match '^\s*\[wsl2\]') {
    $lines = $lines | Where-Object { $_ -notmatch '^\s*memory\s*=' }
    $out = foreach ($l in $lines) { $l; if ($l -match '^\s*\[wsl2\]') { "memory=${SetWslMemory}GB" } }
  } else {
    $out = @($lines) + @('[wsl2]', "memory=${SetWslMemory}GB")
  }
  Set-Content -Path $config -Value $out -Encoding ASCII
  Ok ".wslconfig now gives WSL ${SetWslMemory}GB. Run 'wsl --shutdown' and start Docker Desktop again for it to apply."
  return
}

if ($failed) { Write-Host 'Fix the failures above and run this script again.' -ForegroundColor Red; exit 1 }
if ($CheckOnly) { exit 0 }

Write-Host 'Installing inside WSL'
if ($Search) { $InstallArgs = "$InstallArgs --search".Trim() }
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$wslRepo = (& wsl.exe @wslArgs -- wslpath -a ($repo -replace '\\', '/')).Trim()
& wsl.exe @wslArgs -- bash -lc "cd '$wslRepo' && bash deploy/install.sh $InstallArgs"
exit $LASTEXITCODE
