# Finding *where* a kernel loses time: ISA dumps, SWSB slack, `%tsc`, ablations

Hands-on method used to bring a sycl-tla kernel to parity with its ESIMD twin (worked
example: `kernel_specific_skills/gemv-gguf-quant/iq2-xxs/`, scripts in its
`assets/tools/`). Works for any pair "same algorithm, two codegens" or any
"why is this phase slow" question; VTune per-kernel counters alone could not answer it.
Component-level ablation ladder (switch whole components off, read linearity): `ablation-ladder.md`.

## 0. Preconditions

- Lock the clock (`tools/lock_freq.sh 2600` on B70). Unlocked probes gave half the real
  SLM gather rate once and pointed the design the wrong way.
- Never time two kernels on the GPU at the same time (parallel *builds* are fine).
- A given binary is deterministic run to run; the timer quantum is ~0.1 µs. A ±0.3 µs move
  from an unrelated edit is **scheduling noise of that build**, not a measurement error —
  so compare knob *grids*, not single A/B steps.

## 1. Get the ISA of an AOT build

AOT (`-fsycl-targets=spir64_gen`) compiles at **build time**, so the dump env vars must be
set for `icpx`, not for the run:

```
IGC_ShaderDumpEnable=1 IGC_DumpToCustomDir=$PWD/dump icpx ... (normal AOT build)
```
- SYCL kernels: `OCL_asm<hash>_simd16_entry_0001.asm` (+ `.visaasm`); ESIMD kernels:
  `VC_asm<hash>_<mangled>.asm` (+ `.visaasm`). `*_simd32_entry_*` files are other kernels
  (runtime builtins), ignore them.
- The `//.full_options` line shows the finalizer options actually used (SYCL path adds
  `-presched-rp 100 -nodpsendreorder -SBIDDepLoc ...`; ESIMD/VC passes almost none).
- `*_cmd.txt` lists which `IGC_*` keys were recognized. Release IGC 2.22 recognizes but
  **ignores `VISAOptions`** (also via `-options "-igc_opts 'VISAOptions=...'"`).
- Check that the binary actually changed (`cmp`) before believing a flag/knob had an effect.

## 2. Static views of the `.asm`

- **Opcode histogram + ALU issue cycles** (`isa_stats.py`): count SIMD16 int/fp32 ops as 1
  issue, SIMD32 as 2, exclude sends/dpas/sync. This makes ESIMD (SIMD32-heavy) and SYCL
  (SIMD16) comparable. In the IQ2 case sycl-tla had *fewer* ALU cycles than ESIMD and was
  still slower → not an instruction-count problem.
- **Send/DPAS order** (`send_order.sh`): `L2D G* D2 g g D4 store.slm ...` shows where
  refills, gathers and DPAS bursts sit; ESIMD showed long DPAS bursts (D5–D7) = the
  scheduler interleaving several groups.
- **SWSB slack** (`isa_slack.py`): in Xe2 asm a send/dpas carries its token `{$N}`;
  a later instruction (or `sync.nop`) with `$N.dst` waits for that result (`$N.src` = WAR on
  the source). Slack = issue cycles between producer and first wait, grouped by producer
  type (slm / ugm / 2D-load / dpas). Small slack on a long-latency producer = exposed latency.
  IQ2 M=1: SLM gathers ESIMD mean 96 / median 112 vs SYCL 35 / 32; d loads 364 vs 78.
  Also the *list* of `ugm` waits with their line numbers finds pathological ones (e.g. the
  8 x-load copies waited right before the first barrier, distance 22).

## 3. Ablation ladder (keep the byte volume identical!)

Build variants of both kernels with macros and time each:
loads-only (+LATE pattern) → +DPAS without dequant → +dequant without DPAS → full,
and full minus the final reduction (`NORED`: 1 partial instead of KT). The differences
localize the gap: in IQ2 M=1, loads-only differed by 0.1 µs, no-dequant by 0.1, full by 0.7
→ the overlap of dequant with memory was the problem, plus a 0.21 µs reduction tail.
Trap: an ablation that skips a load (ESIMD `ABL=3` skipped block 1 under LATE1) reads too
fast (8.12 vs real 9.27 µs) — check traffic is unchanged.

**L2-resident run** (`COPIES=1`, weights fit in L2): compute-bound time. If two kernels tie
here but differ with DRAM, the gap is in request timing / start-up / tail, not compute.

## 4. `%tsc` timestamps inside the kernel

vISA exposes the timestamp register; works from both SYCL and ESIMD inline asm:
```
// SYCL (SPMD), device-only:
asm volatile("mov (M1, 16) %0(0,0)<1> %%tsc(0,0)<0;1,0>\n" : "=rw"(v) : "rw"(dep));
// ESIMD, device-only (operand already expands with its region):
__asm__ volatile("mov (M1_NM, 4) %0 %%tsc(0,0)<1;1,0>\n" : "=rw"(v4.data_ref()));
```
Pass a value as input (`"rw"(dep)`) to order the stamp after the data it depends on.
Record per thread: entry, before barrier, after barrier, first data of block 0/1, end of
each block, end; dump `[thread][16]` and print mean/min/max relative to the first entry
(`tsc_report()` in the IQ2 `iq2_common.hpp`). Units are uncalibrated ticks — compare
kernels, don't convert. It perturbs scheduling (+0.3–1 µs on SYCL) — use it for *where*,
not for *how much*. In IQ2 it showed sycl-tla reaching the first barrier 700–1500 ticks
late, which the ISA then explained (serial table copy + waited x loads).
Name the macro uniquely: `TS`/`TSC` collide with CuTe template parameters.

## 5. VTune stall sampling (coarse but useful)

`vtune -collect gpu-hotspots -knob gpu-profiling-mode=source-analysis
-knob source-analysis=stall-sampling` (needs `kernel.yama.ptrace_scope=0`,
`dev.xe.observation_paranoid=0`). Per-kernel stall counts only (address / source-line
grouping returned `[Unknown]` on this stack). Reading: high **Send** stalls = the send queue
is full (memory pipe saturated, good for a BW kernel); high **SBID** with low Send =
threads waiting on results instead of issuing (IQ2: ESIMD Send 19k / SBID 4k vs sycl-tla
Send 9k / SBID 23k). Absolute values are diluted by gaps between kernels; compare ratios.

## 6. Scheduler flags: what not to spend time on (IGC 2.22 release)

`EnableVISAPreSched=0`, `VISAPreSchedRPThreshold`, `VISAPreSchedCtrl`, `ForceVISAPreSched`:
options line changes, perf identical. `DisableCodeSinking`, `DisableLoadSinking`,
`CodeScheduling*`, `EnableCodeSchedulingIfNoSpills`: binary identical (fully unrolled single
BB). `EnableVISANoSchedule=1`: 2× slower — proves the finalizer list scheduler is what
decides, and the only lever is the vISA you feed it (source order, inline vISA, unrolling).
