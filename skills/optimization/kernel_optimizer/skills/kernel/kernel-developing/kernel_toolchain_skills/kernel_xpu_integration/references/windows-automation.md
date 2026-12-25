# Windows Automation Patterns

## Problem 1: setvars.bat hangs Start-Process -Wait

`setvars.bat` spawns persistent background child processes (telemetry/monitoring).
`Start-Process -Wait` waits for the entire process tree, not just `cmd.exe`, so it
hangs indefinitely.

### Solution: Poll-based approach
1. Batch script redirects output to log file, writes `===FINISHED===` marker at end
2. PowerShell launches with `Start-Process` (no `-Wait`)
3. Poll log file every 3-5 seconds for the marker
4. Force-kill the process tree once marker found

### Skip redundant setvars calls
```batch
if not defined SETVARS_COMPLETED (
    call "C:\Program Files (x86)\intel\oneAPI\setvars.bat"
)
```

## Problem 2: find vs find.exe in Git Bash

**CRITICAL**: Never use bare `find` in batch scripts invoked through Git Bash.

`find /c "pattern"` (Windows text search) gets intercepted by Unix `find`
(filesystem crawler), which recursively scans the entire C: drive with
"Permission denied" errors on system directories.

### Solution
- Use `%SystemRoot%\System32\find.exe /c "pattern"` (full path)
- Or avoid `find` entirely -- use `if exist` instead
- Same applies to: `sort`, `type`, and other dual-existence commands

### Example: Don't do this
```batch
xcopy /y "source" "dest" 2>nul | find /c "File(s) copied"
```

### Do this instead
```batch
if exist "source" (
    copy /y "source" "dest" >nul 2>&1
)
```

## Problem 3: cmd.exe stdout not captured in bash

When Claude Code's bash runs `cmd.exe /c "script.bat"`, stdout is often not captured.

### Solution
Have batch scripts redirect their own output to files:
```batch
echo === Output === > "%LOGFILE%" 2> "%ERRFILE%"
command >> "%LOGFILE%" 2>> "%ERRFILE%"
echo ===FINISHED=== >> "%LOGFILE%"
```

Then read the log file afterward.

## Incremental Build Pattern

### Don't wipe build directory
```batch
REM BAD: forces full rebuild every time
rmdir /s /q build

REM GOOD: let ninja handle incremental
cmake --build build --config Release -j
```

### Skip DLL AOT if already built
```batch
if exist "%PROJ%\lgrf_uni\esimd.unify.lgrf.dll" (
    echo === DLL exists, skipping AOT build ===
) else (
    echo === Building ESIMD SDP DLL ===
    cd /d "%PROJ%\lgrf_uni"
    call build.bat
)
```
