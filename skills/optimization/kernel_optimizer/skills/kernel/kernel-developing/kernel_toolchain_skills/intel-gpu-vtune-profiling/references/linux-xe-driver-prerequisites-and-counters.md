# Linux (xe driver): prerequisites and GPU counters

Moved from `SKILL.md` of the intel-gpu-vtune-profiling entry (the entry keeps both headings and a pointer to this file).

## Linux (xe driver): GPU counters may be unavailable — handle honestly

**Superseded on the B70 box (2026-10-21 / 11-21)**: the limitation below was observed on the
`6.15.0-rc2+` kernel. On the same box with kernel `7.2.3-070203-generic` and
`kernel.yama.ptrace_scope=0` + `dev.xe.observation_paranoid=0` (both reset on reboot, need sudo),
per-kernel counters work for single-GPU kernels: the `tq_sdp_decode_b70_1` workflow's VTune
`gpu-hotspots` exports have real XVE / instruction / L3 columns (e.g. node 7 KV-walk phase: XVE
active 39.6%, occupancy 45.0%, 55.65 M send instructions, L3 read 345 GB/s), and a vtune-lite
probe kernel got full metric data (2026-11-21). Still open (observation, cause not diagnosed): a
two-GPU persistent kernel (in-kernel P2P waits) got no vtune-lite metric data ("ComputeBasic
metrics missing", syslog `MDAPI: Unknown engine type`), and the machine crashed once during such
a collection. Keep the honest-reporting rules below for any case where counters are missing.

When the GPUs are bound to the **xe driver**, the GPU hardware-counter/OA
engine may not be exposed by the kernel/driver (observed on an rc kernel) —
this is kernel/driver-level, NOT tooling-level, confirmed across four
independent paths:

- **VTune OA**: "OpenIoStream returned error: 42" / "Cannot stop collection
  of GPU events"; all three passes export with NO XVE/L3/DRAM/stall columns
  (only the trivial D2H copy row). `kernel.yama.ptrace_scope=1` additionally
  blocks the stall pass's source-analysis launcher (a sudoer can relax it:
  `sysctl -w kernel.yama.ptrace_scope=0`).
- **vtune-lite (formerly unitrace)**: `--metric-list` advertises the full metric set
  (XVE_ACTIVE, XVE_STALL, XVE_INST_EXECUTED_ALU0/ALU1/SEND, occupancy,
  GPU_MEMORY_BYTE_READ/WRITE_RATE GBpS, GpuTime, AvgGpuCoreFrequencyMHz — the
  HW-matrix columns), but with `dev.xe.observation_paranoid=1` `--metric-query` fails with
  ZE_RESULT_ERROR_UNSUPPORTED_FEATURE (0x78000004) and without the metrics packages `--metric-sampling`
  asserts in zeMetricGroup enumeration. Set paranoid to 0 and install the packages
  (`skills/profiling/vtune-lite-setup-and-usage.md` section 5b; verified working on PTL).
- **intel_gpu_top**: i915-only ("no i915 devices found" on xe-bound GPUs).
- **perf**: exposes no xe events.

REAL FIX: newer stable kernel / GPU driver with BMG (or the platform's)
metric support. What still works WITHOUT the counter engine: the zebin
capture + `ocloc disasm` asm artifact, timing, and vtune-lite's non-metric
traces. NOTE: a `-collect` pass may exit non-zero (e.g. RC=4) from the
metric-engine failure while its exports and zebin capture are still fully
usable — check the exports before treating the non-zero RC as a corrupted
trace (the RUN_RC sanity check applies to the EXE's exit, not the collect's).

**Reporting duty (verify role):** never fabricate counter columns — write a
`collection_note` in `hw_profile_full.json` naming exactly what was
unavailable, keep the asm artifact, and fill per-phase latency via
`vtune-lite --device-timing` (one row per kernel instance keyed by the phase
symbol name — the computing-task semantics VTune would have given; each
`__phase<i>` symbol is its own row, and the profile exe runs all phases in
order).

With `-group-by=computing-task`, each CSV has one row per distinct GPU
kernel: for a multi-phase candidate, one row per phase kernel (the mangled
`__phase<i>` symbol), plus `clEnqueueMemcpyINTEL` (host<->device copies
show up as computing tasks!) and `[Outside any task]`. `Computing
Task:Average Time` on each kernel row IS that phase's GPU-side per-instance
latency, and `Instance Count` tells you how many times it ran (warmup +
iters for a whole-exe pass). Read per-phase rows directly — no searching
required. The `-group-by=gpu-stack` export is the whole-kernel merged row
(all phases aggregated) for the top-level hw_profile.

**Windows note:** Launch the target exe only via the `run.ps1` wrapper above
(never a direct `./exe` from bash, which may fail GPU device enumeration,
and never a bare inline `-Command "& './exe'"` — see why above) — `run.ps1`
also doubles as the place to set up oneAPI runtime DLL `PATH` first if
needed. **CRITICAL (confirmed the hard way): pass run.ps1 by ABSOLUTE
path** (`-File "$PWD/run.ps1"`) — VTune's launcher does not inherit your
shell's cwd, so a relative `-File ./run.ps1` silently resolves against a
stale directory: the exe exits in ~1s without ever launching kernels and
the pass produces an empty/"Data file is corrupted" result (or crashes
VTune's gpu_sampling.cpp with an assertion). The empty-1s-collect +
"corrupted" signature is therefore often a CWD bug, not a candidate crash
— check the run.ps1 path form FIRST when a pass comes back empty.

**Mandatory sanity check — don't call a short elapsed time "trace corruption"
without checking the exit code first.** A VTune pass's total elapsed time
(`perfrun*.log`'s `Launcher: the profiled application was terminated with
exit code = N` line, or your own wall-clock around the `vtune -collect` call)
should be in the same ballpark as this candidate's normal (non-instrumented)
timed run at the same warmup/iters — VTune's own overhead is ~5-15s on top,
not a >10x reduction. If a pass finishes far faster than expected, this is
almost always the candidate **crashing or exiting early under
instrumentation** (VTune's compute-extended pass injects ITT/JIT/driver hooks
that can break raw Level-Zero/ESIMD calls a normal run doesn't exercise),
not a "corrupted trace" — and `run.ps1` must be written so this is
distinguishable, not silently swallowed:
```powershell
& '.\verify_ult.exe'
"RUN_RC=$LASTEXITCODE" | Out-File -FilePath '.\run_rc.txt' -Encoding ascii
exit $LASTEXITCODE
```
Read `run_rc.txt` (or the wrapper's own exit code) alongside the elapsed
time. `RUN_RC=0` with a plausible elapsed time means the pass is trustworthy.
A short elapsed time with `RUN_RC=0` (PowerShell's `&` call operator does
**not** propagate a native exe's non-zero exit code into the script's own
exit unless you do it explicitly as above — a bare `& '.\exe.exe'` wrapper
with no `exit $LASTEXITCODE` will report success even if the exe crashed)
is the single most common false "trace corrupted" signal — always add the
explicit exit-code propagation above before concluding the tooling, not the
candidate, is at fault, and report the real `RUN_RC` in `hw_profile_note`/
`refusal_reason` if this happens (e.g. "candidate exited with code -1073741819
[access violation] under VTune instrumentation after 0.3s, vs. the
~120s/800-iter untraced run — likely a raw driver call incompatible with
VTune's GPU hooks", not a bare "trace was corrupted").

## Linux prerequisites: container libraries, target-gpu, metric sets (observed on a B70 host)

Check a host first with `tools/profiler_preflight.sh` (read-only; `--collect <probe exe>
--result-dir <dir>` adds one real overview + stall-sampling collection). Do not use the VTune
self-checker for this: it crashes in slim containers (no `lsmod`) and proves nothing about a
collection.

- **Container libraries.** VTune's hardware metrics load `libigdmd.so` (package
  `intel-metrics-discovery`) at collection time, and it needs `libdrm.so.2`. A container
  without them fails every metric collection with "neither libigdmd.so nor libmd.so was
  found". Install both in the image (the .deb from the kobuk-team/intel-graphics PPA, plus
  `libdrm2`); check with `ldd $(ldconfig -p | awk '/libigdmd.so/ {print $NF; exit}')` (no "not
  found"). vtune-lite additionally needs `intel-metrics-library`.
- **target-gpu on a host with more than one Intel GPU.** VTune's default `target-gpu` covers
  every adapter (a dGPU plus an iGPU, or several dGPUs), and a collection then fails with
  "Unable to collect the specified metric set on 0:4:0.0". Pass `-knob target-gpu=<adapter>`
  for the profiled dGPU. The adapter is written `<domain>:<bus>:<device>.<function>` in
  decimal without leading zeros (PCI `0000:17:00.0` -> `0:23:0.0`); `vtune -help collect
  gpu-hotspots` lists the default set, the preflight prints the right value.
- **Metric sets on B70.** `characterization-mode=overview` (XVE active / stall / idle, memory
  bandwidth), `instruction-count` and source-analysis stall sampling work;
  `characterization-mode=full-compute` fails. A failed compute-extended / full-compute pass
  alone therefore does not mean "no counters": probe overview. Overview worked without
  `--privileged`; the only sudo item needed was `dev.xe.observation_paranoid=0`.
- **Levels used by kernel_optimizer** (`profiler_level`): `full` = overview (or vtune-lite
  `-q`) + stall sampling work; `stall_asm` = no counters, but stall sampling and / or ocloc asm
  work (collect them for every node); `none` = nothing. Which host items each level needs
  (inferred, to be verified item by item): `stall_asm` needs none of them; `full` via VTune
  needs `observation_paranoid=0`, the container libraries and target-gpu on a multi-adapter
  host; `full` via vtune-lite needs the same plus `intel-metrics-library`, a vtune-lite build
  and a privileged process in a container. `kernel.yama.ptrace_scope=0` is probably not needed
  (VTune launches the application, it does not attach).
