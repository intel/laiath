---
name: intel-gpu-vtune-profiling
description: Use this skill when profiling GPU kernel performance using Intel VTune Profiler. Covers GPU Compute/Media Hotspots collection, CSV export, and interpreting hardware metrics (XMX/XVE activity, stall breakdown, L3/DRAM bandwidth, occupancy, instruction counts). Works with any SYCL, OpenCL, or Level Zero GPU workload on Intel GPUs. Use whenever the user mentions VTune, GPU profiling, GPU hotspots, XVE stalls, XMX utilization, L3 hit rate, GPU occupancy analysis, or performance counter analysis on Intel GPU.
---

# Intel VTune GPU Profiling

Internal platform notes: see `an internal-only file`.

Capture and analyze GPU hardware performance counters for any Intel GPU kernel.

---

## Quick Start: Capture + Export

**Two hard-won facts, both verified on this box (PTL / Arc B390, VTune
2026.2) by direct experiment**:

1. `-collect gpu-hotspots` with no `-knob` overrides uses
   `characterization-mode=overview`, which does **not** populate the full
   column set below. You must pick an explicit `characterization-mode` (or
   the stall knob — `profiling-mode` on VTune 2025.8; some newer builds
   accept `gpu-profiling-mode`; use the installed version's accepted name),
   and **no single collect pass gives you every
   metric group** — the groups are split across mutually exclusive modes
   (`characterization-mode=compute-extended` / `global-memory-accesses`,
   `profiling-mode=source-analysis`), each run as its own `-collect`
   pass against the SAME exe. The GUI's "Full Compute" preset is NOT
   expressible in the CLI (`-knob characterization-mode=full-compute` is
   rejected: "Cannot set knob characterization-mode to full-compute");
   even in the GUI it internally runs the application multiple times. Per
   the official doc: "The Full Compute metric group ... requires multiple
   application runs."
2. **`-report hotspots -group-by=computing-task` IS valid and is the
   per-kernel split you want.** It returns one row per distinct GPU kernel
   (computing task), named by the mangled kernel symbol — a multi-phase
   candidate therefore yields one row PER PHASE (e.g.
   `sdp_decode_paged_2phase__phase0::{lambda...}::operator()...` and
   `...phase1...`, plus `clEnqueueMemcpyINTEL` for the D2H copies and
   `[Outside any task]`), each with the full column set. This is how ONE
   collect pass covers ALL phases of a multi-phase solution: no per-phase
   exes, no `ULT_PROFILE_PHASE` profiling builds. (Earlier drafts of this
   skill claimed `computing-task` was invalid — that was a misdiagnosis:
   the `Empty request output`/`0x40000023` failures that motivated it all
   happened on corrupted/torn-down result dirs (`Data file is corrupted`
   on a child-process `.trace`); on a healthy collect `-group-by
   =computing-task` exports reliably and `-group-by=gpu-stack` returns the
   single whole-stack aggregate row.)

**Use a reduced-iteration build for `$EXE` here, never your full timing
exe.** Pin-based GPU tracing across hundreds of iterations of an SLM- or
DPAS-heavy kernel has repeatedly produced a corrupted/truncated trace
(`Data file is corrupted`, `Empty request output`/`0x40000023`, or the
profiled process visibly torn down after ~1-2s against a run that should
take 10s of seconds) instead of a real profile — confirmed across multiple
independent kernel candidates on this platform, not a one-off. Compile a
second binary from the identical source with `warmup=2/iters=32` (same
buffers/tolerance check) specifically for the passes below; it is more
than enough for VTune's own sampling to characterize steady-state behavior
and stays well inside Pin's stable window. A `warmup=2/iters=8` window was
confirmed too short for reliable per-kernel attribution on multi-kernel
exes (produced XMX counters of 0 with ALU totals 8x lower than a
single-phase pass on a candidate whose zebin asm provably contains native
dpas); 32 iterations is self-consistent. Never use this reduced exe's
timing for anything performance-related — only the full-iteration exe's
numbers count.

Always launch via a `run.ps1` wrapper that (a) `Set-Location`s into the
exe's own directory first (a bare `-Command "& './exe'"` inherits whatever
cwd `vtune.exe` itself was invoked from, which silently fails to resolve a
relative path if that's not the exe's directory) and (b) explicitly captures
and propagates the exit code — never a bare inline `-Command` string, which
is exactly the difference between the two failure signatures below:

```powershell
# run.ps1 -- reused for all three passes below
$dir = $PSScriptRoot
Set-Location $dir
& '.\my_kernel_vtune.exe'
"RUN_RC=$LASTEXITCODE" | Out-File -FilePath '.\run_rc.txt' -Encoding ascii
exit $LASTEXITCODE
```

```bash
# Windows:
VTUNE="C:/Program Files (x86)/Intel/oneAPI/vtune/2026.2/bin64/vtune.exe"
# Linux: VTUNE="/opt/intel/oneapi/vtune/<version>/bin64/vtune"
#   The run wrapper is the plain exe -- no PowerShell on Linux:
#   "$VTUNE" -collect gpu-hotspots ... -- ./ult.exe
#   (replace the "powershell.exe -File run.ps1" in the passes below)
#   Pin device 0: export ZE_AFFINITY_MASK=0 (xpu0-only scope, 4 GPUs on box).
#   KNOWN LIMITATION when the GPUs are bound to the xe driver
#   (kernel/driver-level, NOT tooling-level — confirmed across VTune OA +
#   vtune-lite (formerly unitrace) + intel_gpu_top + perf): the GPU hardware-counter/OA
#   engine may not be exposed by the xe driver on some kernels (observed on
#   an rc kernel; SUPERSEDED on the B70 box with kernel 7.2.3 + sysctls, see
#   "Linux (xe driver): GPU counters may be unavailable" below). VTune OA: "OpenIoStream returned error: 42" /
#   "Cannot stop collection of GPU events", exports have NO XVE/L3/DRAM/
#   stall columns; kernel.yama.ptrace_scope=1 also blocks the stall-pass
#   launcher (sudoers can relax it: sysctl -w kernel.yama.ptrace_scope=0).
#   vtune-lite: --metric-list advertises all needed metrics
#   (XVE_ACTIVE/XVE_STALL/GPU_MEMORY_BYTE_READ_WRITE_RATE/etc.) but
#   --metric-query fails with ZE_RESULT_ERROR_UNSUPPORTED_FEATURE
#   (0x78000004) and --metric-sampling asserts in zeMetricGroup
#   enumeration. intel_gpu_top is i915-only; perf exposes no xe events.
#   REAL FIX: newer stable kernel / GPU driver with BMG metric support.
#   What still works: zebin capture + `ocloc disasm` asm, timing, and
#   vtune-lite's non-metric traces (--device-timing/--kernel-submission/
#   --call-logging). Report the counter limitation honestly (verify role's
#   collection_note), never fabricate numbers.

# ONE whole-kernel profile exe (flavor=profile, NO phase arg) serves every
# pass: it runs ALL phases in order each iteration, and the computing-task
# grouping below splits them apart by kernel name. Never point VTune at the
# full-iteration timing exe (see the reduced-build note above).

# Pass A (compute-extended, ~1 min): XVE activity, pipelines (ALU0/ALU1/
# XMX%), instruction counts by type, occupancy, DRAM bandwidth -- AND the
# zebin dump that ocloc disasm turns into real Xe/Gen ISA (per kernel).
"$VTUNE" -collect gpu-hotspots -knob characterization-mode=compute-extended -result-dir ./vtune_compute -- powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$PWD/run.ps1"
# Pass B (stall-sampling, ~1 min): stall-reason RAW COUNTS (not %) --
# SBID/Barrier/Send/Dist-or-Acc/Instruction-Fetch/Control/Pipe per kernel.
"$VTUNE" -collect gpu-hotspots -knob profiling-mode=source-analysis -knob source-analysis=stall-sampling -result-dir ./vtune_stall -- powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$PWD/run.ps1"
# Pass C (global-memory-accesses, ~1 min): L3/SLM/Load-Store-Cache/Sampler
# bandwidth + miss ratios, TLB misses, instruction-cache miss ratio. This
# pass is REQUIRED for the full hw_profile memory section (L3 hit rate,
# SLM bank conflicts, TLB) -- the compute pass alone only gives DRAM
# bandwidth.
"$VTUNE" -collect gpu-hotspots -knob characterization-mode=global-memory-accesses -result-dir ./vtune_mem -- powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$PWD/run.ps1"
# Linux: the SAME three passes with the exe run directly (no run.ps1
# wrapper); export ZE_AFFINITY_MASK=0 (xpu0-only scope) and source
# setvars.sh first. The -collect/-knob/-report flags are identical:
#   "$VTUNE" -collect gpu-hotspots -knob characterization-mode=compute-extended -result-dir ./vtune_compute -- ./ult.exe
#   "$VTUNE" -collect gpu-hotspots -knob profiling-mode=source-analysis -knob source-analysis=stall-sampling -result-dir ./vtune_stall -- ./ult.exe
#   "$VTUNE" -collect gpu-hotspots -knob characterization-mode=global-memory-accesses -result-dir ./vtune_mem -- ./ult.exe

# Export EVERY pass twice: computing-task (one row per kernel = per phase)
# and gpu-stack (one merged whole-kernel row). Both exports are seconds.
for R in vtune_compute vtune_stall vtune_mem; do
  "$VTUNE" -report hotspots -result-dir ./$R -group-by=computing-task -format csv -csv-delimiter comma -report-output ./${R}_ct.csv
  "$VTUNE" -report hotspots -result-dir ./$R -group-by=gpu-stack       -format csv -csv-delimiter comma -report-output ./${R}.csv
done

# Curate into hw_profile JSONs (whole-kernel + per-kernel) -- do NOT
# hand-parse the CSVs; the script knows every column mapping, the stall-%
# normalization, and the DRAM-bandwidth compute-pass precedence:
ocloc disasm -file $(find ./vtune_compute/archive/binaries -type f -name '*.zebin' | head -1) -dump ./zebin_dump -device ptl   # -type f: the INNER module file, see "Assembly / ISA Disassembly"
python workflow/tools/curate_hw_profile.py --dir . --asm-dir ./zebin_dump
# -> hw_profile_full.json (whole-kernel merged row) +
#    hw_profile_per_kernel.json (one entry per kernel incl. per-phase
#    __phase<i> rows, each with its own Computing Task:Average Time =
#    per-phase GPU-side latency)

A collect reruns the exe once end-to-end plus ~5-15s of VTune's own
finalize/export overhead — budget roughly 15-30s total on top of a normal
timed run (this is also why the reduced-iteration build above matters: a
full 500-800 iter exe blows this budget by 10x+ and is exactly the size of
run that has triggered the corruption signature). Three passes + six
exports + curation land at ~3-5 min per node — the previous per-phase-exe
scheme (3 exes x 3 passes = 9 collects) cost 10-25 min.

Run all three passes from ONE bash loop (`for pass in compute stall mem; do
... done` writing each pass's script + invoking VTune + exporting both CSVs
inside the loop) rather than three separate interactive roundtrips — a
single ~3-5 min bash call is dramatically cheaper than three roundtrips'
worth of agent turns, and the loop shape is proven.

---

## Linux prerequisites: container libraries, target-gpu, metric sets (observed on a B70 host)

Moved to references/linux-xe-driver-prerequisites-and-counters.md: container libraries, target-gpu, metric sets and the privilege needs observed on a B70 host.

## No VTune: per-kernel counters with vtune-lite (formerly unitrace)

When VTune is not installed (new platforms, slim containers) but the Level Zero
metric engine works, vtune-lite (https://github.com/intel/vtune-lite, MIT; the tool formerly named unitrace,
in-tree submodule `skills/profiling/vtune-lite`, build and usage: `skills/profiling/vtune-lite-setup-and-usage.md`; some GPU images ship it under a `profiling_tools/bin` directory)
collects the same per-kernel counters and fills `hw_profile` without VTune. Hardware metrics
(`-q`, `--metric-list`, `--stall-sampling`) need the `intel-metrics-discovery` and `intel-metrics-library` packages
(Linux: kobuk-team/intel-graphics PPA) and `dev.xe.observation_paranoid=0`; without the packages `--metric-list` finds no
metrics, `-q -g ComputeBasic` aborts and a `--stall-sampling` run leaves an orphaned, deadlocked app. With them both work on
PTL (observed). Check `--metric-list` lists `EuStallSampling` first and wrap runs in `timeout -s KILL`;
details: `skills/profiling/vtune-lite-setup-and-usage.md` section 5b. `--device-timing` works without them.

```bash
vtune-lite --metric-list                     # groups + metrics this GPU exposes
for g in ComputeBasic VectorEngineStalls VectorEngineProfile L1Profile; do
  vtune-lite -q -g $g -o ut_$g ./ult.exe     # -q: one query per kernel instance
done
python3 tools/vtune_lite_metrics/summarize.py ut_*.metrics.*            # one row per kernel
python3 tools/vtune_lite_metrics/summarize.py ut_*.metrics.* --kernel <name> \
    --eus <EU count> --xmx-events-per-eu-clk <rate> --hw-profile hw_profile_full.json
```

- **Permissions.** `Failed to create metric query pool (status = 0x7ffffffe)` means
  the process may not open the observation stream: set `dev.xe.observation_paranoid=0`
  (sudo, resets on reboot) or, on a shared box, run only the profiled process
  privileged (`docker exec --privileged ...`) instead of changing the sysctl.
- **Groups.** ComputeBasic: XVE active / stall / occupancy, DRAM / L3 / load-store-cache
  bytes and hits. VectorEngineStalls: stall reasons (SBID, pipe, ALU write, instruction
  fetch, barrier, send, control; per-reason shares that overlap). VectorEngineProfile:
  instruction counts per pipe and per XMX data type. L1Profile: SLM / LSC detail.
- **Calibrate XMX counters once per GPU with `tools/xmx_probe`.** An XMX event is one
  systolic row, not one `dpas`; the flop per event and the full-rate events per EU per
  clock come from a probe run of known throughput. The built-in ALU2 (XMX pipe)
  utilization metric is not normalized per data type and can exceed 100%; use
  `--xmx-events-per-eu-clk` instead.
- **Time from event profiling, counters from vtune-lite.** `-q` adds a few percent to every
  kernel, so take latency from the ULT's own timing.
- **`GPU_MEMORY_ACTIVE` is not saturation**: it stays near 100% whenever any memory
  request is in flight, even at half the bandwidth. Compare `dram_bandwidth_gbs` with the
  measured read ceiling, and DRAM bytes with the minimum the algorithm must move
  (a GEMM that reads 10x its operands has an L3 reuse / rasterization problem, not a
  DPAS problem).
- `--stall-sampling` (source-level stall sampling) needs the metric packages, `dev.xe.observation_paranoid=0`
  (check `EuStallSampling` in `--metric-list`) and can return an empty file otherwise; `-k -i <us>` gives time-based samples of the same groups.

## Linux (xe driver): GPU counters may be unavailable — handle honestly

Moved to references/linux-xe-driver-prerequisites-and-counters.md: the xe driver may not expose GPU counters, so report the limitation honestly and never fabricate numbers; the file has the observed errors, what still works and the fixes.


---

## Hangs and empty results with the 2026 SYCL runtime (B70, 2026-12-22)

Observed with oneAPI 2026.1 (compiler `2026.1`), VTune 2026.2 and vtune-lite on Linux B70, kernel 7.2.3:

| symptom | cause / fix |
|---|---|
| VTune `gpu-hotspots` or `vtune-lite -q` **hangs** on a standalone SYCL/ESIMD bench | the default Level Zero **v2** UR adapter. Run the bench with `SYCL_UR_USE_LEVEL_ZERO_V2=0` (v1 adapter); both tools then work. Record the adapter in the report: step times differ slightly between adapters (15.25 vs 15.62 ms per round in one engine), so time both arms with the same setting |
| vtune-lite `-q`: `Failed to create metric query pool (0x78000004)` | `dev.xe.observation_paranoid=1` and/or `kernel.yama.ptrace_scope=1`. Needs sudo: `sysctl kernel.yama.ptrace_scope=0 dev.xe.observation_paranoid=0`; resets on reboot. Check both values on every box before a profiling session |
| VTune **2025.4** collects but the computing-task table is **empty** | an older VTune does not see kernels from the 2026 SYCL runtime. Use a matching VTune or vtune-lite (`-q` counters, stall sampling, `-d` device timing) |
| vtune-lite `-d` / `--chrome-device-logging` attached to a **full serving process** hangs during weight loading | do counter and timing work on standalone benches with real shapes; time the server only with its own event timing (see `hw-profile-and-asm-analysis/references/serving-step-measurement-traps.md` for why that inflates small kernels) |
| VTune per-kernel compute counters look mis-attributed between back-to-back kernels | take counters from vtune-lite `-q` and times from `-d` or the bench; `-q` adds ~20 us query overhead per kernel, so never use `-q` runs for timing. VTune stall sampling and the stall-to-ISA mapping were still correct |

## CSV Columns, Zebin ISA Disassembly, Analysis Workflow & Troubleshooting

Full VTune CSV column reference (XVE activity, pipelines, instructions, stall-count normalization, occupancy, L3, SLM/LSC, DRAM/TLB), `ocloc disasm` inner-zebin ISA extraction and `-vc-codegen` fallback, the 5-step bottleneck analysis workflow, batch profiling loop, common issues table, and paradoxical-result interpretation live in [`references/metrics-disasm-and-troubleshooting.md`](references/metrics-disasm-and-troubleshooting.md).

> Path legend: `an internal-only file...` is the repository-root `embargo/` mirror of internal-only
> kernel_optimizer files: `embargo/` in the standalone repo, `embargo/skills/optimization/kernel_optimizer/`
> from the LAIATH repository root (workflow agents: the EMBARGO_DIR input). `<ko>/...` is the
> kernel_optimizer root. An open-source tree has no `embargo/`; such paths are then absent by design.
