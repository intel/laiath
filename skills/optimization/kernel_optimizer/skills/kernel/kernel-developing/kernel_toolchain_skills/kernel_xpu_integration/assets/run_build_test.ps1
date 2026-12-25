# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

$logFile = "$env:USERPROFILE\work\ai_kernel\lightx2v_kernel_xpu\build_test_log.txt"

# Remove old log
if (Test-Path $logFile) { Remove-Item $logFile }

# Launch WITHOUT -Wait so we don't block on setvars.bat child processes
$proc = Start-Process -FilePath "cmd.exe" -ArgumentList "/c","$env:USERPROFILE\work\ai_kernel\lightx2v_kernel_xpu\build_and_test.bat" -PassThru

# Poll the log file for the FINISHED marker (every 3s, timeout 1800s)
$timeout = 1800
$elapsed = 0
while ($elapsed -lt $timeout) {
    Start-Sleep -Seconds 3
    $elapsed += 3
    if (Test-Path $logFile) {
        $content = Get-Content $logFile -Raw -ErrorAction SilentlyContinue
        if ($content -match "===FINISHED===") {
            Write-Host "Process completed. Elapsed: ${elapsed}s"
            try { Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue } catch {}
            try {
                Get-CimInstance Win32_Process | Where-Object { $_.ParentProcessId -eq $proc.Id } | ForEach-Object {
                    Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
                }
            } catch {}
            exit 0
        }
    }
}
Write-Host "TIMEOUT after ${timeout}s"
try { Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue } catch {}
exit 1
