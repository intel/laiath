---
name: xe3-ptl-12xe-b390
description: >
  Canonical hardware numbers for the "Intel(R) Arc(TM) B390 GPU" device --
  Xe3 Panther Lake-H (PTLH), 12 XE-core configuration. Pure specs only (no
  usage/design guidance -- see intel-gpu-kernel-opt for that). Use whenever
  a benchmark, probe, or roofline calculation needs this platform's actual
  core count, GRF/SLM/cache sizes, clock, or peak XVE/XMX throughput.
  Every "Xe3" reference in the kernel-developing skills currently means this
  specific platform. Numbers are measured/validated via native probes
  (tools/bw_probe, tools/xmx_probe) at a locked clock, not vendor spec
  sheets alone.
---

# Xe3 PTL-H 12XE ("Intel(R) Arc(TM) B390 GPU") -- Hardware Specification

**Version**: 1.0.0
**Last Updated**: 2026-08-13

## Identity

- Device name string reported by SYCL/Level-Zero: `"Intel(R) Arc(TM) B390 GPU"`
- Architecture: Xe3, Panther Lake-H (PTLH) variant, 12 XE-core configuration
- This is the platform every generic "Xe3" reference in
  `skills/kernel/kernel-developing/kernel_basic_skills/intel-gpu-hw-info/SKILL.md`
  and `intel-gpu-kernel-opt/SKILL.md` currently means, until other Xe3 SKUs
  are added.

## Core Configuration

| Parameter | Value |
|---|---|
| XE Cores | 12 |
| EUs per XE Core | 8 |
| Threads per EU | 8 (4 with doubleGRF) |
| Max threads per XE Core | 64 (32 with doubleGRF) |
| Max HW threads (device) | 768 (384 with doubleGRF) |
| GRF size | 8192 B/thread (16384 B/thread with doubleGRF) |

Note: the compiler's own GRF usage does not use 100% of the nominal
8192/16384 B ceiling in practice -- this is a fact about the hardware limit,
not a claim about achievable utilization.

## Cache / Local Memory

| Parameter | Value |
|---|---|
| L3 (device-wide) | 16 MB (IP spec, Xe3 LPG 2x6; an earlier version of this file said 18 MB) |
| L1 per XE Core | 256 KB |
| SLM per XE Core | 192 KB (IP spec; max 128 KB per work-group), carved out of the L1 budget, not additional |

This SLM figure (192 KB per Xe core, IP spec) differs from the 160 KB of Xe2 BMG
(`bmg-b70` / `bmg-b65`); an earlier version of this file said 160 KB, which is the Xe2 value.

## Clock

| Parameter | Value |
|---|---|
| Full/turbo clock (spec reference) | 2500 MHz |
| Stable lockable clock (benchmark operating point) | 2100 MHz |

Locked at 2100 MHz, with the live clock (`CurrentResolvedFrequency`) sampled
to confirm it holds throughout a real sustained workload. Probes are built
first with `tools/<probe>/build.bat` (Windows) / `build.sh` (Linux); binaries
are not tracked.
Internal trees: locked/verified via `an internal-only file` (`SysmanToolCmd.exe
set_frequency_range 2100 2100`), with `an internal-only file` confirming
the live clock (`get 2 29` / `CurrentResolvedFrequency`) holds at 2100 MHz.
Benchmarks run against this file's
numbers should be performed at the locked 2100 MHz operating point, not the
2500 MHz turbo spec.

**Observed transient throttling under heavy back-to-back compute**: one
verification run recorded the live clock dipping through 2050 -> 2000 ->
1700 -> 1650 MHz for several seconds during `clpeak`'s full benchmark
sweep (immediately after `bw_probe`/`xmx_probe`, which alone held a rock-
steady 2100 MHz for 10+ seconds each) before recovering to 2100 MHz for the
rest of the run -- likely thermal/power throttling under sustained
back-to-back load, not a `set_frequency_range` failure (the lock itself
still reads back `[2100,2100]`). `director_agent` correctly refuses runs
where this happens (`hw_benchmark.freq_stable=false`) rather than silently
accepting a run with an unstable clock -- this is intended behavior, not a
tool bug. If this recurs often in practice, consider spacing probes with a
brief cooldown, or loosening `MaxDropMHz`/investigating thermal headroom,
rather than treating every occurrence as a pipeline failure.

### Power limits and the unlocked operating clock (Linux, measured)

One Xe3 PTL 12XE laptop under Linux (xe driver), GPU range 900-2500 MHz,
package RAPL limits PL1 65 W (tau ~32 s), PL2 70 W, PL4 120 W; no root, so
no clock lock. A 7.7K-token LLM prefill (long, compute-bound, XMX-heavy)
sampled every 10 ms (`tools/freq_sampler/freq_sampler.py`, sysfs
`tile0/gt0/freq0/act_freq` + `throttle/reason_*`), cut to the prefill
window of each request:

| State | Throttle flag | Median clock | Note |
|---|---|---:|---|
| first ~32 s of sustained load | `reason_pl2` ~99% | 1646-1692 MHz | "fast tier" |
| after ~32 s of sustained load | `reason_pl1` 100% | 1420-1450 MHz | "slow tier", reached by every long benchmark |
| XVE-heavy baseline, same PL1 | `reason_pl1` 100% | ~1680-1709 MHz | lower power per clock |

- Not thermal: package ~55-56 C in the PL1 state, `reason_thermal` never set.
- Which state a measurement lands in depends on how long the GPU has
  already been loaded, not on the binary: an A/B run without a warm-up of
  >= 2x tau mixes the two states.
- Throughput follows the clock (-14% clock -> -11% tok/s); per-clock
  efficiency is the same in both states.
- Effective peaks scale with the clock: XMX bf16 ~38 TF @2100 MHz ->
  ~30 TF @1670 MHz -> ~26 TF @1440 MHz. Use the measured-clock roofline
  (`skills/roofline/SKILL.md`, "Locked vs measured clock") for grading and
  the 2100 MHz figure for cross-box comparison only.
- Without root: run KO with `meta.clock.allow_unlocked: true` and
  `meta.clock.suggested_mhz` = the workload's PL1 median.
- Windows: the clock can be locked with the vendor tool (internal trees,
  `an internal-only file`). Whether a 2100 MHz lock holds through a
  long prefill under the same power limits is not yet measured; sample the
  live clock with `lock_freq_checker.ps1 -UtcTimestamps` and report it next to
  every number.

## Peak Compute

### @ 2500 MHz (full clock -- reference spec point only)

IP-spec per-clock XMX rate of this 12-Xe configuration is 24,576 FP16 FLOP/clk (61.4 TFLOPS @2500 MHz,
51.6 @2100 MHz), ~2.4% above the rounded 60 / 50.4 TFLOPS used below; the measured ~51 TFLOPS lies in between.

| Path | FP16/BF16 Peak |
|---|---|
| XVE (ALU, non-XMX) | 15 TFLOPS |
| XMX (DPAS) | 60 TFLOPS (~4x XVE) |

### @ 2100 MHz (locked clock -- actual benchmark comparison target)

Scale factor: 2100/2500 = 0.84

| Path | FP16/BF16 Peak (derived) |
|---|---|
| XVE (ALU, non-XMX) | ~12.6 TFLOPS |
| XMX (DPAS) | ~50.4 TFLOPS |

Measured via `tools/xmx_probe/xmx_probe.exe` at the locked 2100 MHz clock: ~51 TFLOPS
XMX (matches the ~50.4 TFLOPS derived figure within ~1.3%). `clpeak`'s
"Half-precision compute (GFLOPS)" reading (the GPU entry, not the small
non-GPU block clpeak also prints) independently matched ~12.5 TFLOPS against
the ~12.6 TFLOPS derived figure just as closely -- confirming both derived
numbers are trustworthy.

**`xmx_probe.exe`'s own internal ALU cross-check kernel consistently reads
~1.5-1.6x higher than clpeak (~17-20 TFLOPS) and should be ignored as a
throughput number.** Root cause confirmed empirically, not just
theorized: the kernel reloads its tiny operand tile from the same static
device address every iteration; adding independent accumulator chains over
that same repeated load pushed the reading to 73 TFLOPS -- higher than
this platform's own XMX peak, which is physically impossible for plain ALU
FMA. That is a compiler-optimization artifact of the trivial repeated-load
pattern (the backend can partially fold/CSE across accumulator chains
consuming identical operands every iteration), not real sustained hardware
throughput. `xmx::dpas`'s XMX measurement does not have this problem because
DPAS is a fixed-function instruction the compiler cannot partially fold this
way -- which is exactly why XMX matches the spec so precisely while the
ALU-only kernel does not. `clpeak` remains XVE's sole source of truth; do
not use `xmx_probe.exe`'s ALU-only number for anything beyond "is the GPU
doing pure ALU work at all" (see `tools/xmx_probe/xmx_probe.cpp`'s own
comment for the full detail).

### Bandwidth

Bandwidth is **not** scaled with core clock (DRAM/IMC-bound, not
GPU-core-clock-bound) -- the `tools/bw_probe/bw_probe.exe` measurement at any clock
setting is treated as the platform's own stable reference, no frequency
correction applied.

`tools/bw_probe/bw_probe.exe` prints two machine-parseable figures, and they answer
different questions -- do not conflate them:

| Line | Meaning | Measured (this platform) |
|---|---|---|
| `BW_PROBE_SUSTAINED_GBPS` | 256 MB READ-ONLY steady-state pass -- the practical peak reference to compare against | ~104-105 GB/s |
| `BW_PROBE_MIN_GBPS` | Running minimum across every buffer size in the whole sweep, including small sizes where fixed per-transfer overhead dominates (not amortized over few bytes) -- legitimately much lower, NOT a peak-BW estimate | ~49-50 GB/s |

Use `BW_PROBE_SUSTAINED_GBPS` for `director_agent`'s peak-BW tolerance
comparison; `BW_PROBE_MIN_GBPS` is informational (a total-failure floor
check, not a peak-BW check).

### Precision Scaling (relative to measured FP16 XVE baseline)

| Precision | Scaling vs FP16 |
|---|---|
| FP32 | 0.5x (half throughput) |
| INT8 | 2x (double throughput) |

This relationship is carried over from general Xe ALU packing behavior, not
independently measured on this platform this pass -- open to correction if a
future probe measures otherwise.

## DPAS Convention on This Platform

Confirmed via `tools/xmx_probe/xmx_probe.cpp` build/run (reading
`sycl/ext/intel/esimd/xmx/dpas.hpp` directly): the Xe2 `SD=8, RC=8` DPAS
convention (documented in `dpas-operand-patterns/SKILL.md`) applies unchanged on
this Xe3 SKU -- no Xe3-specific override was needed or found.

```cpp
xmx::dpas<SD, RC, T, CT, BT, AT>(acc, b_tile, a_tile)
// SD=8, RC=8 (fixed, same as Xe2)
// T:  output dtype       (float, for a float accumulator)
// CT: accumulator input dtype (must also be float for a genuine float acc --
//     NOT half, even though a same-typed half/half ULT example might suggest
//     otherwise)
// BT, AT: B-tile / A-tile operand dtype (half for FP16)
```

One DPAS call (Usage-1 shape M=8 rows via RC, N=16, K=SD*2=16) =
`2*8*16*16 = 4096` FLOPs.

## Related Skills

| Skill | Relevance |
|---|---|
| `intel-gpu-hw-info` | Cross-architecture (Xe2/Xe3) HW reference; PTLH row points here |
| `intel-gpu-kernel-opt` | Usage/design guidance (occupancy, GRF budgeting) using these numbers |
| `dpas-operand-patterns` | DPAS tile/VNNI load patterns, confirmed applicable unchanged here |
| `roofline` | `roofline_calc.py` consumes these numbers as its HW input |

> Path legend: `an internal-only file...` is the repository-root `embargo/` mirror of internal-only
> kernel_optimizer files: `embargo/` in the standalone repo, `embargo/skills/optimization/kernel_optimizer/`
> from the LAIATH repository root (workflow agents: the EMBARGO_DIR input). `<ko>/...` is the
> kernel_optimizer root. An open-source tree has no `embargo/`; such paths are then absent by design.
