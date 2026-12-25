# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

<#
.SYNOPSIS
  Makes a compiled SYCL/ESIMD .exe self-contained by copying every non-system
  runtime DLL it (transitively) depends on into its own directory.

.DESCRIPTION
  Runs `dumpbin /dependents` on the target exe to discover static deps, PLUS
  seeds the same BFS with a hardcoded list of known SYCL/Unified-Runtime
  backend plugin DLLs that are loaded dynamically (LoadLibrary) and therefore
  invisible to a dumpbin walk starting only from the exe. Critically, EVERY
  copied DLL is resolved from ONE single canonical root directory (not
  independently via PATH) -- this oneAPI install has multiple parallel
  component trees (oneAPI\2026.1\bin, compiler\2026.1\bin, umf\1.1\bin,
  tcm\1.5\bin, ...) that ship overlapping but NOT necessarily ABI-identical
  copies of the same DLL names. Resolving each dependency independently via
  PATH can silently mix DLLs from different trees, which causes an unhandled
  access violation at sycl::queue construction with zero diagnostic output.

  The dynamic-plugin seeds are walked by the SAME recursive dumpbin BFS as
  the exe's static deps (not just copied as a flat leaf list) -- confirmed
  necessary: umf.dll has a real static (load-time, non-delay) dependency on
  libhwloc-15.dll, which compiler\2026.1\bin does not ship. A flat copy of
  just the seed list silently drops this and produces an incomplete bundle
  that crashes with zero diagnostic output at the first Level Zero adapter
  touch. libhwloc-15.dll falls back to oneAPI\2026.1\bin (the only tree that
  ships it) since it's a generic, non-ABI-sensitive utility lib -- every
  OTHER dependency stays pinned to the canonical (compiler\bin) root.

  Requires `dumpbin.exe` on PATH -- source oneAPI's setvars.bat (which chains
  vcvarsall.bat) before running this, or run it from the same build.bat that
  just compiled the exe.

.PARAMETER ExePath
  Path to the compiled executable to make self-contained.

.PARAMETER DestDir
  Directory to copy runtime DLLs into. Defaults to the exe's own directory.
#>
param(
    [Parameter(Mandatory = $true)][string]$ExePath,
    [string]$DestDir = $null,
    [int]$MaxDepth = 3
)

$ErrorActionPreference = "Stop"

# Known SYCL Unified-Runtime backend adapter/plugin DLLs, loaded dynamically
# (LoadLibrary) by sycl9.dll/ur_win_proxy_loader.dll at runtime -- NOT static
# imports of the exe itself, so a dumpbin walk starting only from the exe
# will never see them. Seeded into the same BFS below so THEIR static deps
# (e.g. umf.dll -> libhwloc-15.dll) also get discovered and copied.
$DynamicPluginDlls = @(
    "ur_loader.dll",
    "ur_adapter_level_zero.dll",
    "ur_adapter_level_zero_v2.dll",
    "ur_adapter_opencl.dll",
    "umf.dll"
)
# ur_loader.dll (the actual Unified Runtime loader, distinct from
# ur_win_proxy_loader.dll) is the critical one here: it is not a static
# import of anything in this chain (dumpbin never surfaces it), so it was
# missing from every earlier version of this list. Without it, adapter
# enumeration crashes -- confirmed via Windows Event Log, alternating between
# an "unknown module, offset 0" crash and a crash inside
# ur_adapter_level_zero_v2.dll depending on which other DLLs happen to be
# present, both really symptoms of ur_loader.dll's absence, not separate
# bugs. With ur_loader.dll present, all adapters (including v2) load fine.

# Candidate roots, in priority order. compiler\2026.1\bin is the tree icpx
# actually links/runs against -- oneAPI\2026.1\bin is a separate "bundle
# installer" tree that ships same-named but NOT ABI-identical DLLs (confirmed:
# mixing DLLs from that tree with a compiler\bin-linked exe crashes with an
# unhandled access violation at sycl::queue construction, no diagnostics).
# Never mix DLLs from different roots for anything EXCEPT the fallback list
# below (generic utility libs missing from the canonical root entirely).
$CandidateRoots = @(
    "C:\Program Files (x86)\Intel\oneAPI\compiler\2026.1\bin",
    "C:\Program Files (x86)\Intel\oneAPI\2026.1\bin"
)
# DLLs the canonical root is known not to ship, resolved from this fallback
# root instead. Only add names here after confirming (dumpbin) they are
# NOT ABI-sensitive to which tree built the rest of the bundle.
$FallbackRoot = "C:\Program Files (x86)\Intel\oneAPI\2026.1\bin"
$FallbackDlls = @("libhwloc-15.dll")

function Find-CanonicalRoot {
    foreach ($root in $CandidateRoots) {
        if (-not (Test-Path $root)) { continue }
        $missing = $DynamicPluginDlls | Where-Object { -not (Test-Path (Join-Path $root $_)) }
        if ($missing.Count -eq 0) { return $root }
    }
    throw "No candidate root under $($CandidateRoots -join ', ') contains the full DynamicPluginDlls set -- cannot guarantee a consistent DLL source."
}
$CanonicalRoot = Find-CanonicalRoot
Write-Host "Canonical DLL source root: $CanonicalRoot"

if (-not (Test-Path $ExePath)) {
    throw "ExePath not found: $ExePath"
}
$ExePath = (Resolve-Path $ExePath).Path
if (-not $DestDir) {
    $DestDir = Split-Path -Parent $ExePath
}
if (-not (Test-Path $DestDir)) {
    New-Item -ItemType Directory -Path $DestDir | Out-Null
}
$DestDir = (Resolve-Path $DestDir).Path

function Find-Dumpbin {
    $cmd = Get-Command dumpbin.exe -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $candidates = Get-ChildItem -Path "C:\Program Files\Microsoft Visual Studio", `
                                       "C:\Program Files (x86)\Microsoft Visual Studio" `
                                 -Filter "dumpbin.exe" -Recurse -ErrorAction SilentlyContinue |
                  Where-Object { $_.FullName -match "Hostx64\\x64" } |
                  Select-Object -First 1
    if ($candidates) { return $candidates.FullName }
    throw "dumpbin.exe not found on PATH or under common VS install paths. Source setvars.bat / vcvarsall.bat first."
}
$dumpbin = Find-Dumpbin

function Get-Dependents([string]$path) {
    $lines = & $dumpbin /nologo /dependents $path 2>&1
    $deps = @()
    $inList = $false
    $started = $false
    foreach ($line in $lines) {
        if ($line -match "Image has the following dependencies") { $inList = $true; continue }
        if (-not $inList) { continue }
        if ($line -match "^\s*(\S+\.dll)\s*$") {
            $deps += $Matches[1]
            $started = $true
            continue
        }
        # dumpbin prints one blank line before the list starts and one after
        # it ends -- only the latter (once we've actually collected entries)
        # means the list is done.
        if ($started -and $line.Trim() -eq "") { break }
    }
    return $deps
}

function Resolve-Dll([string]$name) {
    # Resolve from the canonical root first -- never fall back to
    # PATH/Get-Command, which could silently pull a DLL from a different
    # (potentially ABI-mismatched) component tree. Only $FallbackDlls (known
    # absent from the canonical root, confirmed non-ABI-sensitive) may come
    # from $FallbackRoot instead.
    $candidate = Join-Path $CanonicalRoot $name
    if (Test-Path $candidate) { return $candidate }
    if ($FallbackDlls -contains $name) {
        $fallback = Join-Path $FallbackRoot $name
        if (Test-Path $fallback) { return $fallback }
    }
    return $null
}

$visited = New-Object 'System.Collections.Generic.HashSet[string]'
$queue = New-Object 'System.Collections.Generic.Queue[object]'
$queue.Enqueue(@{ Path = $ExePath; Depth = 0 })
$copied = @()
$skippedSystem = @()
$unresolved = @()

# Seed the same BFS with the dynamic-plugin DLLs (not statically imported by
# the exe, so dumpbin from $ExePath alone would never find them) -- copy
# each one now, then enqueue it at depth 1 so its OWN static deps (e.g.
# umf.dll -> libhwloc-15.dll) get discovered and copied too.
foreach ($dll in $DynamicPluginDlls) {
    $key = $dll.ToLowerInvariant()
    if ($visited.Contains($key)) { continue }
    [void]$visited.Add($key)
    $resolved = Resolve-Dll $dll
    if (-not $resolved) { $unresolved += $dll; continue }
    $destPath = Join-Path $DestDir $dll
    Copy-Item $resolved $destPath -Force
    $copied += $dll
    $queue.Enqueue(@{ Path = $destPath; Depth = 1 })
}

while ($queue.Count -gt 0) {
    $item = $queue.Dequeue()
    if ($item.Depth -gt $MaxDepth) { continue }

    foreach ($dll in (Get-Dependents $item.Path)) {
        $key = $dll.ToLowerInvariant()
        if ($visited.Contains($key)) { continue }
        [void]$visited.Add($key)

        $sysPath = Join-Path $env:SystemRoot "System32\$dll"
        if ((Test-Path $sysPath) -or ($dll -match "^api-ms-win-")) {
            # api-ms-win-*.dll are Universal CRT "API set" virtual DLLs --
            # resolved by the OS loader via ApiSetSchema redirection, not
            # necessarily present as literal files, but guaranteed on any
            # Windows 10/11 box (part of the UCRT). Safe to skip.
            $skippedSystem += $dll
            continue
        }

        $resolved = Resolve-Dll $dll
        if (-not $resolved) {
            $unresolved += $dll
            continue
        }

        $destPath = Join-Path $DestDir $dll
        Copy-Item $resolved $destPath -Force
        $copied += $dll
        $queue.Enqueue(@{ Path = $destPath; Depth = $item.Depth + 1 })
    }
}

Write-Host "Copied $($copied.Count) runtime DLL(s) into $DestDir :"
$copied | ForEach-Object { Write-Host "  $_" }
if ($skippedSystem.Count -gt 0) {
    Write-Host "Skipped $($skippedSystem.Count) System32 DLL(s) (not bundled): $($skippedSystem -join ', ')"
}
if ($unresolved.Count -gt 0) {
    Write-Warning "Could not resolve $($unresolved.Count) DLL(s) via PATH: $($unresolved -join ', ')"
}
