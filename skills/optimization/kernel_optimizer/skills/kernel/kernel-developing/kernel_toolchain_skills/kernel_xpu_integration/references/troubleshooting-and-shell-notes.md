# Kernel XPU Integration — Troubleshooting & Windows Shell Execution Notes

Extracted from `SKILL.md` for `kernel_xpu_integration`.

## Troubleshooting

### Network/Proxy Issues
- Set `HTTPS_PROXY` and `HTTP_PROXY` before conda/pip commands
- For conda, also check `~/.condarc` for proxy settings
- PyTorch XPU wheels are large (~640 MB); ensure stable connection

### Build Failures
- **"icx not found"**: Run `setvars.bat` first to add oneAPI to PATH
- **ur_api.h errors**: The shim mechanism in CMakeLists.txt should handle this;
  if not, manually check that the shim file points to the correct compiler include path
- **torch not found**: Ensure `CMAKE_PREFIX_PATH` points to torch's install location
  (build.bat handles this automatically)
- **dnnl not found**: Verify `onednn_devel` is installed (`pip list | grep onednn`)

### Runtime Issues
- **"No XPU device"**: Check Intel GPU driver is installed and `sycl-ls` shows the device
- **Slow BF16×FP8 performance**: On BMG with oneDNN 2025.2, both FP16 and BF16 have JIT kernels. If slow, check `pd.impl_info_str()` for `ocl:ref:any` (see `onednn-fp8-gemm` skill)
- **Import errors**: Ensure the `.pyd` file is in the working directory or on `sys.path`

## Shell Execution Notes (Windows)

When automating this workflow from a tool like Claude Code, there are two critical
issues that must be handled correctly.

### Issue 1: setvars.bat hangs Start-Process -Wait

`setvars.bat` spawns persistent background child processes (telemetry/monitoring).
`Start-Process -Wait` waits for the entire process tree — not just `cmd.exe` — so
it hangs indefinitely even after the batch script finishes.

**Also**: if `setvars.bat` has already been run in the current session, skip calling
it again. It prints a warning and is unnecessary. Check for `SETVARS_COMPLETED` env
var or just check if `icx` is on PATH.

**Fix**: Use a poll-based approach instead of `-Wait`:

1. Write a batch script that redirects its own output to a log file and writes a
   `===FINISHED===` marker at the end
2. Launch with `Start-Process` (no `-Wait`)
3. Poll the log file every few seconds for the marker
4. Once found, force-kill the process tree

**Batch script pattern** (`build_and_test.bat`):
```batch
@echo off
set HTTPS_PROXY=http://<your-proxy-host>:<port>
set HTTP_PROXY=http://<your-proxy-host>:<port>
set PROJ=C:\path\to\project
set LOGFILE=%PROJ%\build_test_log.txt
set ERRFILE=%PROJ%\build_test_err.txt

call <MINIFORGE_ROOT>\condabin\conda.bat activate lightx2v_kernel

REM Only call setvars.bat if not already set
if not defined SETVARS_COMPLETED (
    call "C:\Program Files (x86)\intel\oneAPI\setvars.bat"
)

cd /d %PROJ%
echo === Running build === > "%LOGFILE%" 2> "%ERRFILE%"
call "%PROJ%\build.bat" >> "%LOGFILE%" 2>> "%ERRFILE%"
if errorlevel 1 (
    echo BUILD_FAILED >> "%LOGFILE%"
    echo ===FINISHED=== >> "%LOGFILE%"
    exit /b 1
)
echo === Running tests === >> "%LOGFILE%"
python "%PROJ%\test_fp8.py" >> "%LOGFILE%" 2>> "%ERRFILE%"
echo === ALL_DONE === >> "%LOGFILE%"
echo ===FINISHED=== >> "%LOGFILE%"
exit /b 0
```

**PowerShell polling wrapper** (`run_build_test.ps1`):
```powershell
$logFile = "C:\path\to\project\build_test_log.txt"
if (Test-Path $logFile) { Remove-Item $logFile }

# Launch WITHOUT -Wait
$proc = Start-Process -FilePath "cmd.exe" `
    -ArgumentList "/c","C:\path\to\project\build_and_test.bat" -PassThru

# Poll for completion marker
$timeout = 600; $elapsed = 0
while ($elapsed -lt $timeout) {
    Start-Sleep -Seconds 5; $elapsed += 5
    if (Test-Path $logFile) {
        $content = Get-Content $logFile -Raw -ErrorAction SilentlyContinue
        if ($content -match "===FINISHED===") {
            # Kill process tree (cleans up setvars.bat children)
            try { Stop-Process -Id $proc.Id -Force -EA SilentlyContinue } catch {}
            Write-Host "Done. Elapsed: ${elapsed}s"
            exit 0
        }
    }
    Write-Host "Waiting... ${elapsed}s"
}
Write-Host "TIMEOUT"; exit 1
```

### Issue 2: cmd.exe /c through bash doesn't capture stdout

When Claude Code's bash shell runs `cmd.exe /c "script.bat"`, stdout is often not
captured. The fix is to have the batch script redirect its own output to files
(as shown above), then read the files afterward.

### Summary of Automation Rules

1. Batch scripts handle their own I/O redirection to log files
2. Batch scripts write a `===FINISHED===` completion marker
3. Batch scripts conditionally call `setvars.bat` (skip if already set)
4. PowerShell launches without `-Wait` and polls the log file
5. PowerShell force-kills the process tree after detecting completion
6. Proxy env vars go inside the batch script (they don't inherit from parent shell)
