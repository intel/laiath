---
name: xe2-lnl-arc140v
description: >
  Canonical hardware numbers for the "Intel(R) Arc(TM) 140V GPU" device --
  Xe2 Lunar Lake (LNL) integrated GPU, 64 compute-unit configuration. Pure
  specs only (no usage/design guidance -- see intel-gpu-kernel-opt for that).
  Use whenever a benchmark, probe, or roofline calculation needs this
  platform's actual core count, clock, or peak XVE/XMX throughput. All
  numbers below are directly MEASURED on this specific box via the same
  native probes used for xe3-ptl-12xe-b390 (tools/bw_probe, tools/xmx_probe,
  clpeak) at a locked clock -- none are inherited/copied from the Xe3-PTL
  sibling skill.
---

# Xe2 LNL ("Intel(R) Arc(TM) 140V GPU") -- Hardware Specification

**Version**: 1.0.0
**Last Updated**: 2026-08-20

## Identity

- Device name string reported by SYCL/Level-Zero/OpenCL: `"Intel(R) Arc(TM) 140V GPU (16GB)"`
- Architecture: Xe2, Lunar Lake (LNL) integrated GPU (UMA/shared-memory iGPU,
  not a discrete card -- reports 16GB via shared system memory, not
  dedicated VRAM).
- Compute units (clpeak): **64** -- notably fewer than xe3-ptl-12xe-b390's
  96 (12 XE cores x 8 EUs/XE core). This is a genuine EU-count difference,
  not merely a clock difference; do not assume compute-peak parity with the
  Xe3-PTL sibling skill even where architectural/ISA conventions (DPAS
  SD/RC shape, etc.) are shared.

## Clock

| Parameter | Value |
|---|---|
| Stable lockable clock (measured ceiling) | **2050 MHz** |

Measured with a frequency lock: 2050 MHz locks successfully
(`LOCK_OK 2050 2050`); requests of 2075/2090/2100 MHz all fail
and clamp back to a 2050 MHz readback (`LOCK_FAIL requested=[...] readback=[2050,2050]`,
reproduced across 3 separate attempts at 2075/2090/2100). 2050 MHz is this
box's real hardware ceiling, not a driver default -- benchmarks should lock
to this value (confirm the lock holds under load,
same procedure as the Xe3-PTL skill). Probes are built first with
`tools/<probe>/build.bat` (Windows) / `build.sh` (Linux); binaries are not tracked.
Internal trees: lock with `an internal-only file -MinMHz 2050 -MaxMHz 2050`
(`-MinMHz 2075/2090/2100 -MaxMHz` fail as above) and confirm the hold under load
with `an internal-only file`.


## Peak Compute (measured @ 2050 MHz locked clock)

| Path | FP16/BF16 Peak (measured) | Xe3-PTL 12XE @ 2100 MHz (for reference) |
|---|---|---|
| XVE (ALU, non-XMX) | **~7.9 TFLOPS** (`clpeak` half8/half16, built from upstream) | ~12.6 TFLOPS |
| XMX (DPAS) | **~31.6 TFLOPS** (`tools/xmx_probe/xmx_probe.exe`: `531.030 ms, XMX_PROBE_TFLOPS=31.594`) | ~50.4 TFLOPS |

Both figures are meaningfully below the Xe3-PTL sibling's numbers -- more
than the 2050/2100 clock ratio (0.976x) alone would predict -- consistent
with the 64 vs 96 compute-unit difference above. Do NOT scale Xe3-PTL's
peak-compute figures to this platform; use the measured numbers in this
table directly.

### Precision Scaling (relative to measured FP16 XVE baseline)

Not independently re-measured on this platform; carried over from the
general Xe architecture assumption in the Xe3-PTL sibling skill (FP32 =
0.5x, INT8 = 2x) pending a future probe. `clpeak`'s own single-precision
figure measured here (~3.97 TFLOPS) is in fact ~0.50x the measured half8/half16
figure (~7.87-7.89 TFLOPS), directly corroborating the 0.5x FP32 ratio for
this box specifically.

## Bandwidth

Bandwidth is **not** scaled with core clock (DRAM/IMC-bound), same
convention as the Xe3-PTL sibling skill.

| Line | Meaning | Measured (this platform) |
|---|---|---|
| `BW_PROBE_SUSTAINED_GBPS` (`tools/bw_probe/bw_probe.exe`, 256 MB READ-ONLY, 5s sustained) | Practical peak reference | **104.1 GB/s** |
| `BW_PROBE_MIN_GBPS` | Running minimum across the whole sweep (informational floor, not a peak estimate) | 77.96 GB/s |
| `clpeak` global memory bandwidth (float8/float16) | Independent cross-check | 104.84-104.91 GB/s |

Notably, this measured bandwidth is nearly IDENTICAL to the Xe3-PTL
sibling's ~104-105 GB/s, despite the compute-peak gap above -- this iGPU's
LPDDR5X-based UMA memory subsystem happens to deliver comparable sustained
GPU-side bandwidth to the Xe3-PTL discrete card's memory subsystem on this
specific pair of measurements. This is a genuine (if perhaps coincidental)
empirical match, not an assumption -- use `BW_PROBE_SUSTAINED_GBPS` above
directly, it does not need scaling from the sibling skill either way.

## DPAS Convention on This Platform

Not independently re-verified via direct `xmx::dpas` source inspection on
this platform this pass (unlike the Xe3-PTL sibling skill, which confirmed
`SD=8, RC=8` by reading the ESIMD XMX header directly) -- `tools/xmx_probe/xmx_probe.exe`'s
measured TFLOPS figure above assumes the same Xe2 `SD=8, RC=8` DPAS
convention documented for Xe3-PTL (this platform IS the Xe2 baseline that
convention is itself named after), but this has not been re-confirmed via
header inspection specifically for the LNL SYCL/Level-Zero stack installed
on this box. Treat as high-confidence, not independently re-verified.

## Related Skills

| Skill | Relevance |
|---|---|
| `xe3-ptl-12xe-b390` | Sibling Xe2/Xe3 skill -- shares HW-check tooling and skill-file structure; compute peak numbers are explicitly NOT interchangeable between the two (see EU-count note above), bandwidth numbers happen to be close |
| `intel-gpu-hw-info` | Cross-architecture (Xe2/Xe3) HW reference |
| `intel-gpu-kernel-opt` | Usage/design guidance (occupancy, GRF budgeting) using these numbers |
| `roofline` | `roofline_calc.py` consumes these numbers as its HW input |

> Path legend: `an internal-only file...` is the repository-root `embargo/` mirror of internal-only
> kernel_optimizer files: `embargo/` in the standalone repo, `embargo/skills/optimization/kernel_optimizer/`
> from the LAIATH repository root (workflow agents: the EMBARGO_DIR input). `<ko>/...` is the
> kernel_optimizer root. An open-source tree has no `embargo/`; such paths are then absent by design.
