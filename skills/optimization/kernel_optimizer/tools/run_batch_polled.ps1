# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

<#
.SYNOPSIS
  Launches a .bat file WITHOUT -Wait and polls its log file for a
  "===FINISHED===" marker instead -- setvars.bat spawns persistent background
  child processes, so Start-Process -Wait (or any full-process-tree wait)
  hangs forever on any script that sources it. See
  skills/kernel/kernel-developing/kernel_toolchain_skills/kernel_xpu_integration/
  references/windows-automation.md, "Problem 1".

.PARAMETER BatPath
  Path to the .bat file to run. The .bat itself is responsible for writing
  "===FINISHED===" as the last line of -LogPath once done (on success OR
  failure -- this script only tells you the marker appeared, not that the
  build succeeded; check the log content / exit code convention yourself).

.PARAMETER LogPath
  Log file the .bat redirects its own output into.

.PARAMETER TimeoutSecs
  Give up and force-kill after this many seconds (default 600).
#>
param(
    [Parameter(Mandatory = $true)][string]$BatPath,
    [Parameter(Mandatory = $true)][string]$LogPath,
    [int]$TimeoutSecs = 600
)

$ErrorActionPreference = "Stop"

if (Test-Path $LogPath) { Remove-Item $LogPath -Force }

$proc = Start-Process -FilePath "cmd.exe" -ArgumentList "/c", $BatPath -PassThru

$elapsed = 0
$pollSecs = 3
while ($elapsed -lt $TimeoutSecs) {
    Start-Sleep -Seconds $pollSecs
    $elapsed += $pollSecs
    if (Test-Path $LogPath) {
        $content = Get-Content $LogPath -Raw -ErrorAction SilentlyContinue
        if ($content -match "===FINISHED===") {
            Write-Host "Completed after ${elapsed}s. Log: $LogPath"
            try { Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue } catch {}
            try {
                Get-CimInstance Win32_Process | Where-Object { $_.ParentProcessId -eq $proc.Id } |
                    ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
            } catch {}
            exit 0
        }
    }
}
Write-Host "TIMEOUT after ${elapsed}s -- see $LogPath"
try { Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue } catch {}
exit 1
