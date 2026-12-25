---
name: bmg-b60
description: >
  Canonical hardware numbers for the "Intel(R) Graphics [0xe210]" device --
  the 20 XE-core configuration on the BMG-G21 die (Xe2/Battlemage discrete
  GPU), the 20-XE dGPU configuration the Linux pipeline targets (4x cards
  on the reference box). Pure
  specs only (no usage/design guidance -- see intel-gpu-kernel-opt for
  that). Use whenever a benchmark, probe, or roofline calculation needs this
  platform's actual core count, GRF/SLM/cache sizes, clock, or peak
  XVE/XMX throughput. Numbers MEASURED on Linux (tools/bw_probe +
  tools/xmx_probe rebuilt via build.sh) at the locked 2400 MHz operating
  point, 2026-08-24: XMX ~92.7 TFLOPS, sustained BW ~444 GB/s.
---

# BMG B60 ("Intel(R) Graphics [0xe210]") -- Hardware Specification

**Version**: 1.0.0 (probe-measured)
**Last Updated**: 2026-08-24
**Platform**: Linux only (this SKU exists only on the B60 Linux box;
the Windows pipeline's boxes are B70/PTLH)

## Identity

- PCI device ID: `8086:E210` -- confirmed via sysfs (4x cards on the
  reference Linux box;
  `ls /sys/class/drm/card*/device/{vendor,device}`). E210 is the B60
  workstation SKU on the BMG-G21 die (**20 XE cores**), the smaller sibling of the B70 (BMG-G31, 32 XE cores)
  (E223, 32 XE cores).
- Architecture: Xe2 (Battlemage), discrete GPU (dGPU)
- Device name string reported by SYCL/Level-Zero (`sycl-ls`) and torch:
  `"Intel(R) Graphics [0xe210]"` -- a generic name. Identify the platform by
  the PCI ID `E210`, never by SKU-number pattern-matching alone (same rule
  as bmg-b70's E223).
- This is the platform every "20 XE" / "20-32 XE" BMG reference in
  `skills/kernel/kernel-developing/kernel_basic_skills/intel-gpu-hw-info/
  SKILL.md` and `skills/kernel/kernel-developing/kernel_specific_skills/moe-quant-gemm-kernels/SKILL.md` (96 TFLOPS FP16 @2600 MHz)
  means for the 20-XE die, until other 20-XE BMG SKUs are added.
- Scope: **device 0 only** (`ZE_AFFINITY_MASK=0`; see
  `skills/pipeline/pytorch/assets/launch_env.sh`). The box has 4
  identical E210 cards; nothing else on the box may be assumed.

## Core Configuration

| Parameter | Value |
|---|---|
| XE Cores | 20 (B60; the 32-XE sibling is B70 -- do not mix) |
| EUs per XE Core | 8 |
| EUs (device) | 160 (expected `max_compute_units`; verify at runtime) |
| Threads per EU | 8 |
| Max HW threads (device) | 1280 (derived) |
| XMX engines | 160 (1 per EU, derived) |
| GRF size | 8192 B/thread (16384 B/thread with doubleGRF) |
| VRAM | PENDING MEASUREMENT (B580-class 20-XE parts are 12 GB GDDR6 / 192-bit; do NOT assume for B60 -- measure via bw_probe / sysfs) |

## Cache / Local Memory

| Parameter | Value |
|---|---|
| L3 / LLC | 18 MB (IP spec for the 20-XE Xe2 configuration; `bmg-b65` measured the same 20-XE configuration at ~18 MB; not re-measured on this SKU) |
| L1 per XE Core | 256 KB (Xe2 standard) |
| SLM per XE Core | 160 KB, shared by the resident WGs (max 128 KB per WG; IP spec, same as `bmg-b70` / `bmg-b65`) -- the earlier "64 KB" entry was wrong |

Carried over from general Xe2 BMG knowledge (`intel-gpu-hw-info`), not
independently measured on this SKU -- open to correction from a future probe.

## Clock

| Parameter | Value |
|---|---|
| Full/turbo clock | PENDING (sysfs `rp0_freq` = 2400 MHz is the base/stable point) |
| Stable lockable clock (benchmark operating point) | 2400 MHz |

**Caveat (from the `bmg-b65` measurement of the same 20-XE configuration)**: a locked 2400 MHz did not
hold under a sustained dense GEMM there (power-capped, `pl2`); 2000 MHz did. The 2400 MHz operating point
above was verified with the probes only, so re-check it with `act_freq` under a real GEMM before relying on it.

Verified via sysfs on the reference Linux box
(`/sys/class/drm/card0/device/tile0/gt0/freq0/`): `min_freq` 400 MHz,
`max_freq` 2400 MHz, `rp0_freq` 2400 MHz, `rpe_freq` 400 MHz. Idle
`cur_freq` reads ~400 MHz.

Lock via `tools/lock_freq.sh` (sysfs `{min,max}_freq` writes, requires root;
the Windows frequency-lock tooling does NOT exist on Linux).
(Internal trees: the Windows counterpart is the `SysmanToolCmd.exe`-based
`an internal-only file`.)
`xpu-smi` can be BROKEN independent of permissions
("Failed to initialize MMIOManager: Device not found" even as a render-group
member), so sysfs is the mechanism, not xpu-smi. Verify the live clock with
`intel_gpu_top` or `cur_freq` readback (the `lock_freq_checker.sh` sampler).

Benchmarks run against this file's numbers should be performed at the
locked 2400 MHz operating point, matching how B70 (2600) and PTLH (2100)
locks work on the Windows boxes.

## Peak Compute (MEASURED on Linux, 2026-08-24, at the locked 2400 MHz point)

Measured with the Linux-rebuilt `tools/xmx_probe` (`build.sh`; long
1e6-iteration launches, clock locked via `tools/lock_freq.sh 2400` and
verified with `lock_freq_checker.sh` under load):

| Path | FP16/BF16 Peak |
|---|---|
| XVE (ALU, non-XMX) | ~23.2 TFLOPS (XMX/4 convention, as elsewhere) |
| XMX (DPAS) | **~92.7 TFLOPS** (measured 92.652) |

IP-spec per-clock XMX rate of the 20-XE configuration is 40,960 FP16 FLOP/clk (98.3 TFLOPS @2400 MHz), so
the measured 92.7 TFLOPS is ~94% of it -- consistent with the probe under-measurement caveat below.

- Cross-check: `skills/kernel/kernel-developing/kernel_specific_skills/moe-quant-gemm-kernels/SKILL.md` prices the 20-XE die at
  96 TFLOPS FP16 at the 2600 MHz B70-class clock; at the 2400 MHz
  rp0 the measured 92.7 TF is consistent with that figure scaled down.
- Same B70 caution applies: short (~10 ms) launches under-measure — the
  power controller needs ~100-400 ms to stabilize under full DPAS load;
  use >=1e6-iteration launches (the probe's default).

**Caveat added 2026-09-08, not re-tested**: this 92.7 TFLOPS figure was
measured with `xmx_probe`'s ORIGINAL 4-DPAS-chain kernel, before the
8-chain fix found on B70 the same day (see `skills/HW/bmg-b70/SKILL.md`'s
"Linux-measured" section) — that fix corrected an under-measurement of
~16% on this same driver/IGC stack (~130.1 -> ~156.4 TFLOPS on B70, caught
via an independent GEMM kernel scoring higher than the supposed roofline).
This B60 number is likely a similar under-measurement, not re-verified
because the B60 hardware was physically replaced by B70 on this box before
the bug was found — treat 92.7 TFLOPS as a probable lower bound, not a
trusted ceiling, if a B60 box ever needs this figure again.

### Bandwidth

MEASURED on Linux, 2026-08-24, at the locked 2400 MHz point (DRAM BW is
IMC-bound, not core-clock-bound — the measurement is the platform
reference at any clock):

| Line | Meaning | Measured (B60) |
|---|---|---|
| `BW_PROBE_SUSTAINED_GBPS` | 256 MB READ-ONLY steady-state pass — the practical peak reference for roofline comparisons | **~444 GB/s** (measured 444.035) |
| `BW_PROBE_MIN_GBPS` | Running minimum across all buffer sizes (per-transfer overhead at small sizes) — a total-failure floor, not a peak estimate | ~115 GB/s |

The ~444 GB/s figure sits in the B580-class 192-bit GDDR6 range (B580 spec
456 GB/s) — consistent with the 20-XE die's memory subsystem. Use
`BW_PROBE_SUSTAINED_GBPS` for `director_agent`'s peak-BW tolerance
comparison.

### Precision Scaling (relative to derived XVE baseline)

| Precision | Scaling vs FP16 |
|---|---|
| FP32 | 0.5x (half throughput) |
| INT8 | 2x (double throughput) |

Same packing rules as B70/PTLH (Xe2 standard).

## DPAS Convention on This Platform

The Xe2 `SD=8, RC=8` DPAS convention (`dpas-operand-patterns/SKILL.md`)
applies unchanged -- same as bmg-b70. One DPAS call (M=8 via RC, N=16,
K=16) = 4096 FLOPs.

## Related Skills

| Skill | Relevance |
|---|---|
| `bmg-b70` | The 32-XE sibling (E223, 2600 MHz lock) -- the Windows box's canonical numbers; do not mix its numbers with B60's |
| `intel-gpu-hw-info` | Cross-architecture (Xe2/Xe3) HW reference; the 20-XE BMG row points here |
| `intel-gpu-kernel-opt` | Usage/design guidance (occupancy, GRF budgeting) using these numbers |
| `dpas-operand-patterns` | DPAS tile/VNNI load patterns, confirmed applicable unchanged here |
| `roofline` | `roofline_calc.py` consumes these numbers as its HW input |

> Path legend: `an internal-only file...` is the repository-root `embargo/` mirror of internal-only
> kernel_optimizer files: `embargo/` in the standalone repo, `embargo/skills/optimization/kernel_optimizer/`
> from the LAIATH repository root (workflow agents: the EMBARGO_DIR input). `<ko>/...` is the
> kernel_optimizer root. An open-source tree has no `embargo/`; such paths are then absent by design.
