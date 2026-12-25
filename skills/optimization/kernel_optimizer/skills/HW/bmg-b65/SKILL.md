---
name: bmg-b65
description: >
  Canonical hardware numbers for the "Intel(R) Arc(TM) Pro B65 Graphics"
  device (PCI 8086:E222) -- Xe2/Battlemage discrete GPU, 20 XE cores
  (160 EUs), 32 GB. Pure specs only (no usage/design guidance -- see
  intel-gpu-kernel-opt for that). Use whenever a benchmark, probe, or
  roofline calculation needs this platform's actual core count,
  GRF/SLM/cache sizes, clock, or peak XVE/XMX throughput. All numbers
  MEASURED on Linux (2x B65 box, xe driver, oneAPI 2026.1) on 2026-11-04 with
  tools/xmx_probe, tools/bw_probe, tools/cache_probe (built via build.sh),
  tools/lock_freq.sh, tools/lock_freq_checker.sh and tools/xpu_card, at the
  locked 2000 MHz operating point: XMX ~81.9 TFLOPS, sustained BW ~589 GB/s.
---

# BMG B65 ("Intel(R) Arc(TM) Pro B65 Graphics") -- Hardware Specification

**Version**: 1.0.0 (probe-measured)
**Last Updated**: 2026-11-04
**Platform**: Linux (2x B65 box). No Windows measurement exists for this SKU.

## Identity

- PCI device ID: `8086:E222` (subsystem `1EF7:2744`) on both cards of the
  measurement box -- read from sysfs
  (`/sys/class/drm/card<N>/device/{vendor,device,subsystem_vendor,subsystem_device}`)
  and confirmed by SYCL `ext_intel_device_id` = `0xe222`.
- Architecture: Xe2 (Battlemage), discrete GPU (dGPU). Same 20-XE / 160-EU
  configuration as the B60 (`8086:E210`, `skills/HW/bmg-b60`) but a
  different SKU: do not mix their numbers (B60 numbers were measured at a
  different lock point, on a different driver stack, before the xmx_probe
  8-chain fix).
- Device name string reported by SYCL (Level Zero and OpenCL backends,
  `sycl-ls`) and torch (`torch.xpu.get_device_name`) under driver
  26.31.39395.13: `"Intel(R) Arc(TM) Pro B65 Graphics"`. Identify the
  platform by the PCI ID `E222` (sysfs `device` file reads `0xe222`), never
  by SKU-number pattern-matching alone (B70 = E223 is a 32-XE part).
- **xpu index != DRM card index on this box.** SYCL/Level-Zero index 0
  (`ZE_AFFINITY_MASK=0`, contract `gpu_ids` "0", torch `xpu:0`) is PCI
  `0000:03:00.0` = sysfs **card1**; index 1 is `0000:0a:00.0` = card0.
  Verified two ways: `tools/xpu_card/xpu_card.exe` (PCI address match) and by
  sampling `act_freq` of both cards while `xmx_probe` ran with
  `ZE_AFFINITY_MASK=0` (only card1 was active). `tools/lock_freq.sh <mhz>`
  without a card argument pins card0 -- on this box that is the OTHER GPU.
  Always resolve the card first:
  `tools/xpu_card/xpu_card.exe <index>` -> `card=<N>`, then
  `tools/lock_freq.sh <mhz> <N>` and `FREQ_CARD=<N> tools/lock_freq_checker.sh ...`.
  The sudoers NOPASSWD entry on this box covers the freq files of both
  cards (`lock_freq.sh 2000 0` and `lock_freq.sh 2000 1` both return
  `LOCK_OK`).

## Driver / toolchain stack of the measurement

Kernel driver `xe` (Linux 7.0.0-38-generic); `intel-opencl-icd` /
`libze-intel-gpu1` 26.31.39395.13; `libigc2` 2.40.13; `libze1` 1.32.0;
Level Zero device driver version `1.17.39395+13`; oneAPI 2026.1 (`icpx`
2026.1.0.20260617). The GEMM cross-check used torch 2.14.0+xpu.

## Core Configuration

Values from SYCL device queries (`ext_intel_gpu_*` aspects, both cards
identical):

| Parameter | Value |
|---|---|
| XE Cores | 20 (`gpu_slices` 5 x `gpu_subslices_per_slice` 4) |
| EUs per XE Core | 8 (`gpu_eu_count_per_subslice`) |
| EUs (device) | 160 (`max_compute_units`) |
| Threads per EU | 8 (`gpu_hw_threads_per_eu`) |
| Max HW threads (device) | 1280 (derived: 160 x 8) |
| XMX engines | 160 (1 per EU, derived) |
| Sub-group sizes | 16, 32 |
| Max work-group size | 1024 |
| GRF size | 8192 B/thread (16384 B/thread with doubleGRF) -- Xe2 standard, carried from `bmg-b70`, not separately measured |
| VRAM | 32 GB: Level Zero `global_mem_size` = 34,242,297,856 B (OpenCL reports 32,530,182,144 B) |

The driver also reports `memory_bus_width` = 64 and `memory_clock_rate` = 0;
these values are not plausible for a 32 GB card at ~590 GB/s and are not used
here -- bandwidth comes only from `bw_probe` (below).

## Cache / Local Memory

| Parameter | Value |
|---|---|
| L3 / LLC | **~18 MB**: driver `global_mem_cache_size` = 18 MiB; `cache_probe` knee 16 -> 24 MB (fully cache-fast at 16 MB, partial at 20 MB, DRAM speed from ~28 MB). Use **24 MB** as the upper bound for sweep/rotation sizing |
| SLM per work-group (max) | 131072 B (128 KB) -- `info::device::local_mem_size` (measured query) |
| SLM per XE Core | 160 KB shared by the resident WGs -- Xe2 BMG figure carried from `bmg-b70` (2026-10-22), not separately measured on this SKU |
| L1 per XE Core | 256 KB (Xe2 standard, carried from `bmg-b70`; not measured) |

**L3 MEASURED 2026-11-04** via `tools/cache_probe` (single-buffer read
pass, incompressible data, locked 2000 MHz, 2 runs on xpu0 + 1 on xpu1, all
within ~2%): GB/s per buffer size --
4 MB 1088 | 8 MB 1365 | 12 MB 1455-1473 | 16 MB 1389-1400 | 20 MB 1022-1027 |
24 MB 706-741 | 28 MB 614-615 | 32 MB 598-600 | 48-256 MB 588-599.
Peak cache-read bandwidth ~1.46 TB/s at 2000 MHz (~1.75 TB/s at 2400 MHz --
cache BW scales with core clock, DRAM does not).
Ping-pong A,B,A,B over two buffers reads at DRAM speed already at 16 MB
(570-580 GB/s), and round-robin over four 46 MB buffers reads 584 GB/s: on
this SKU an N=2 rotation of >=16 MB copies defeats cache residency.

**Probe fix needed for this measurement**: the original `cache_probe.cpp`
stored its reduction only for work-item 0 (`if (idx[0] == 0)`); IGC 2.40
then dropped the loads of all other work-items and the probe read
~13 TB/s at 256 MB with no knee. `tools/cache_probe/cache_probe.cpp` now
uses the same every-thread guard as `bw_probe.cpp` (`if (acc > 1e30f)`);
the numbers above come from the fixed probe.

## Clock

| Parameter | Value |
|---|---|
| Hardware range (sysfs) | `min_freq` 400, `max_freq` 2400, `rp0_freq` 2400, `rpe_freq` 400 MHz; idle `cur_freq` 400 |
| Full/turbo clock | 2400 MHz (= rp0; nothing above it can be requested) |
| **Stable lockable clock (benchmark operating point)** | **2000 MHz** |
| Board power limit | `power1_cap` 200 W (hwmon `xe`, label "card"); `power1_crit` 400 W |

Lock via `tools/lock_freq.sh 2000 <card>` (card from `tools/xpu_card`, see
Identity). Verify the live clock with `tools/lock_freq_checker.sh` under
load -- it reads `act_freq` (the actual frequency). Do not trust `cur_freq`
on the xe driver: it is the REQUESTED frequency and keeps showing the lock
value while the card is power-capped.

Why 2000 and not 2400 (measured 2026-11-04 on xpu0, `act_freq`,
`throttle/reasons` sampled every 0.25 s, card power from hwmon
`energy1_input`):

- **2400 does not hold under a real dense GEMM.** Lock 2400 + sustained
  fp16 GEMM (torch/oneDNN, 8192^3): `act_freq` 2017-2083 MHz,
  `throttle/reasons` = `pl2`, average card power 200 W = the cap.
  `lock_freq_checker.sh 2400` (act_freq) -> `CHECKER_FAIL min_seen=2017
  throttle=pl2`. The same happens at lock 2300, 2200 and 2100 (act
  2017-2083, pl2). The GEMM delivers the same throughput at lock 2400
  (80.2 TFLOPS) as at lock 2000 (79.2) -- the extra 400 MHz is not real.
- `xmx_probe` (8 chains) and `bw_probe` DO hold 2400 without throttling, so a
  probe-only check would wrongly accept 2400; a 16-chain (spilling) DPAS
  variant also drops to 2133-2250 MHz (pl2) at lock 2400.
- **2000 holds under every load tried**: sustained GEMM (act 2000, throttle
  none, 199 W -- just below the cap), 8-chain and 16-chain DPAS, bw_probe,
  cache_probe. `lock_freq_checker.sh 2000` under the GEMM ->
  `CHECKER_PASS min_seen=2000`.
- Power headroom is small at 2000 (199 W vs 200 W cap). Measured lower
  points for reference: lock 1900 -> 189 W, GEMM 75.2 TFLOPS; lock 1800 ->
  181 W, GEMM 71.3 TFLOPS (both throttle none). If a kernel shows `pl2` at
  2000, re-run at 1900 rather than accept a capped clock.

Same pattern as the other boxes: B70 rejects 2800 because it does not hold
under saturated DPAS load, and its SDP-prefill per-clock A/B work locks below
the power cap (`kernel_specific_skills/sycl-tla-sdp-prefill`).

## Peak Compute (MEASURED on Linux, 2026-11-04)

Measured with `tools/xmx_probe` (8 independent DPAS accumulator chains per
thread, 160 EU x 16 threads, 1e6-iteration launches, median of 10) on xpu0
(card1), cross-checked on xpu1 (card0):

| Path | FP16/BF16 Peak @2000 MHz (locked, operating point) |
|---|---|
| XVE (ALU, non-XMX) | ~20.5 TFLOPS (derived as XMX/4 -- workflow convention, not measured) |
| XMX (DPAS) | **~81.9 TFLOPS** (81.915 in all 5 runs on xpu0 and on xpu1) |

- Scales exactly with the locked clock: 2000 -> 81.915, 2100 -> 86.011,
  2200 -> 90.106, 2300 -> 94.202, 2400 -> 98.298 TFLOPS (5 runs at 2400
  identical; xpu1 identical). That is 40.96 TFLOPS/GHz = 20 Xe x 2048 FP16
  FLOP/clk -- the per-clock peak formula of `sycl-tla-sdp-prefill`
  (32 Xe x 2048 on B70), i.e. the probe reaches ~100% of the per-clock rate.
- The work is real: doubling the DPAS repeats doubles the time
  (853.388 -> 1706.774 ms at 2400).
- **Chain count on this driver stack (IGC 2.40.13)**: 4 chains reads 92.5
  TFLOPS @2400 (issue-limited), 6 / 8 / 12 chains all read 98.30, 16 chains
  spill (IGC "Spill memory used = 4032 bytes") and read 85.5 (with pl2
  throttling at lock 2400) / 79.5 @2000. The shipped 8-chain default is
  correct here.
- **Independent cross-check** (the `bmg-b70` lesson): torch fp16 GEMM
  (oneDNN) at lock 2000 reaches 79.1 TFLOPS (4096^3) / 79.8 (8192^3) = 97% of
  the 81.9 probe figure; at lock 2400 it reaches 82.8-85.4, below the 98.3
  probe figure because of the pl2 cap (Clock). No real kernel exceeded the
  probe, so the probe is a valid ceiling.

### Bandwidth

Bandwidth is DRAM/IMC-bound -- measured at both clocks, it is within ~0.5%:

| Line | Meaning | Measured (B65, xpu0) |
|---|---|---|
| `BW_PROBE_SUSTAINED_GBPS` | 256 MB READ-ONLY steady-state pass -- the practical peak reference for roofline comparisons | **~589 GB/s** @2000 (589.954, 589.803, 587.930; xpu1 590.056); 590.4-592.6 @2400 |
| `BW_PROBE_MIN_GBPS` | Running minimum across all buffer sizes (per-transfer overhead at small sizes) -- a total-failure floor, not a peak estimate | ~428-433 GB/s @2000; ~447 @2400 |

Use `BW_PROBE_SUSTAINED_GBPS` for `director_agent`'s peak-BW tolerance
comparison. `cache_probe`'s DRAM plateau (588-599 GB/s at 48-256 MB) agrees.

### Precision Scaling (relative to derived XVE baseline)

| Precision | Scaling vs FP16 |
|---|---|
| FP32 | 0.5x (half throughput) |
| INT8 | 2x (double throughput) |

Xe2 standard packing rules, carried from `bmg-b70` / `bmg-b60`; not
independently measured on this SKU.

## DPAS Convention on This Platform

The Xe2 `SD=8, RC=8` DPAS convention (`dpas-operand-patterns/SKILL.md`)
applies: `tools/xmx_probe/xmx_probe.cpp`
(`xmx::dpas<8, 8, float, float, half, half>`) builds with `-device bmg` and
runs unmodified on this SKU. One DPAS call (M=8 via RC, N=16, K=16) = 4096
FLOPs.

## How to re-measure (all from this repo's tools)

```
source /opt/intel/oneapi/setvars.sh --force
bash tools/{bw_probe,xmx_probe,cache_probe,xpu_card}/build.sh   # binaries are not tracked; build before first use
CARD=$(tools/xpu_card/xpu_card.exe 0 | sed -n 's/.* card=\([0-9]*\) .*/\1/p')
tools/lock_freq.sh 2000 $CARD                       # LOCK_OK 2000 2000
ZE_AFFINITY_MASK=0 tools/xmx_probe/xmx_probe.exe    # XMX_PROBE_TFLOPS=81.915
ZE_AFFINITY_MASK=0 tools/bw_probe/bw_probe.exe      # BW_PROBE_SUSTAINED_GBPS=~589
ZE_AFFINITY_MASK=0 tools/cache_probe/cache_probe.exe
FREQ_CARD=$CARD tools/lock_freq_checker.sh 2000 12  # run under a real load
tools/lock_freq.sh restore $CARD
```

## Related Skills

| Skill | Relevance |
|---|---|
| `bmg-b60` | The other 20-XE BMG SKU (E210) -- different lock point and driver stack; do not mix its numbers with B65's |
| `bmg-b70` | The 32-XE sibling (E223) |
| `intel-gpu-hw-info` | Cross-architecture (Xe2/Xe3) HW reference |
| `intel-gpu-kernel-opt` | Usage/design guidance (occupancy, GRF budgeting) using these numbers |
| `dpas-operand-patterns` | DPAS tile/VNNI load patterns, applicable unchanged here |
| `roofline` | `roofline_calc.py` consumes these numbers as its HW input |
