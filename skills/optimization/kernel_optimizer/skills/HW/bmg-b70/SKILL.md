---
name: bmg-b70
description: >
  Canonical hardware numbers for the "Intel(R) Arc(TM) Pro B70 GPU" device --
  BMG-G31 die (Xe2/Battlemage discrete GPU), 32 XE-core configuration, the
  dGPU this workflow currently runs on. Pure specs only (no usage/design
  guidance -- see intel-gpu-kernel-opt for that). Use whenever a benchmark,
  probe, or roofline calculation needs this platform's actual core count,
  GRF/SLM/cache sizes, clock, or peak XVE/XMX throughput. Numbers are
  measured/validated via native probes (tools/bw_probe, tools/xmx_probe,
  clpeak --compute-hp) at the locked 2600 MHz operating point, not vendor
  spec sheets alone.
---

# BMG B70 ("Intel(R) Arc(TM) Pro B70 GPU") -- Hardware Specification

**Version**: 1.0.0
**Last Updated**: 2026-08-18

## Identity

- PCI device ID: `8086:E223` (subsystem `8086:1701`) -- confirmed via
  `Win32_VideoController` on this box; E223 is the Arc Pro B70 workstation
  SKU on the BMG-G31 die (per Intel's product spec page).
- Architecture: Xe2 (Battlemage), discrete GPU (dGPU)
- Device name string reported by SYCL/OpenCL under the currently installed
  CI dev driver (`gfx-driver-ci-master-20082`, version 32.0.101.9999):
  `"Intel(R) Graphics d gfx-driver-ci-master-20082 DCH-D RI"` -- a pre-WHQL
  generic name. A WHQL driver is expected to report
  `"Intel(R) Arc(TM) Pro B70 GPU"` instead; identify the platform by the
  PCI ID `E223` when the name string is ambiguous, never by SKU-number
  pattern-matching alone (a B390/Xe3 name string must not be classified as
  Xe2-BMG, and vice versa).
- This is the platform every generic "Xe2 dGPU" / "BMG" reference in
  `skills/kernel/kernel-developing/kernel_basic_skills/intel-gpu-hw-info/
  SKILL.md` and `intel-gpu-kernel-opt/SKILL.md` currently means, until other
  BMG SKUs are added.

## Core Configuration

| Parameter | Value |
|---|---|
| XE Cores | 32 |
| EUs per XE Core | 8 |
| EUs (device) | 256 (reported as `max_compute_units` by SYCL/OpenCL) |
| Threads per EU | 8 |
| Max HW threads (device) | 2048 |
| XMX engines | 256 (1 per EU) |
| GRF size | 8192 B/thread (16384 B/thread with doubleGRF) |
| VRAM | 32 GB GDDR6, 256-bit bus (spec: 608 GB/s) |

The 256-EU figure is the runtime value SYCL reports
(`sycl::info::device::max_compute_units` on this box); third-party spec
summaries citing "512 EUs" for this SKU are wrong for this card.

## Cache / Local Memory

| Parameter | Value |
|---|---|
| L3 / LLC | **~26 MB measured** (transition 24→32 MB; see below); IP spec 24 MB |
| L1 per XE Core | 256 KB (Xe2 standard) |
| SLM per XE Core | **160 KB**, shared by all WGs resident on that core (one WG may take up to 128 KB) — the earlier "64 KB" entry here was wrong (superseded 2026-10-22) |

**Residency (per Xe core = 8 EUs × 8 threads = 64 HW threads, 32 with doubleGRF /
large GRF):** threads and SLM are split among the WGs resident on a core. The
scheduler keeps placing WGs on a core while **both** its free threads and free
SLM can take one more. If #WGs = #Xe cores, each WG gets a full core (all 64/32
threads and all 160 KB). Example: a 6-thread doubleGRF WG with 45 KB SLM fits 3
per core (SLM-limited: 3 × 45 ≤ 160), not 1. (Source: architecture statement by
the user, 2026-10-22; consistent with the measured 128 KB per-WG maximum below,
which a 64 KB per-core SLM could not provide.)

**L3/LLC MEASURED 2026-09-09** via `tools/cache_probe` (single-buffer
read-pass sweep at the locked 2600 MHz, incompressible data): buffers up to
24 MB stay cache-resident at ~2.4-3.7 TB/s; the knee falls through 28 MB
(1052 GB/s) to full DRAM speed (~600 GB/s) at 32 MB — so effective capacity
≈ 26 MB, and peak cache-read bandwidth ≈ 3.7 TB/s. This SUPERSEDES the old
"~8-16 MB general Xe2 figure" (which under-sized every `ULT_SWEEP_COPIES`
/ rotation sizing that used it; `gen_ult_config.py` now receives the
measured value via benchmark_agent). Two more probe findings that matter
for cache-defeat design: (1) `clinfo`'s driver-reported "Global Memory
cache size = 24 MiB" is consistent with the measurement but should never
be trusted without one; (2) a strict A,B,A,B ping-pong of >=16 MB buffers
reads at FULL DRAM speed — on this SKU a streaming pass over one buffer
evicts essentially everything, so buffer-alternation rotation is an
effective cache-defeat (argues for `N = max(2, floor(L3/bytes_per_copy)+2)`
rotation sizing being sufficient, not excessive).

## Clock

| Parameter | Value |
|---|---|
| Full/turbo clock (spec reference) | 2800 MHz |
| Stable lockable clock (benchmark operating point) | 2600 MHz |

Locked at 2600 MHz, with the live clock (CurrentResolvedFrequency) read back
to confirm. Probes are built first with `tools/<probe>/build.bat` (Windows) /
`build.sh` (Linux) since binaries are not tracked.
Internal trees: locked/verified via `an internal-only file`
(`SysmanToolCmd.exe set_frequency_range`), with
`get 2 29` (CurrentResolvedFrequency) readback confirming the live clock.
Measured 2026-08-18:

- **2600 MHz lock holds under full XMX load.** Verified through:
  `bw_probe`'s 5-second 256 MB sustained pass, `xmx_probe`'s DPAS runs, and a
  full `clpeak --compute-hp` sweep (multiple passes, ~40s+ each) -- no
  throttling dip observed at 2600 MHz on this box (contrast the PTLH box,
  which dipped under its own sweep; the B70's 230 W TBP dGPU cooling absorbs
  this load).
- **The 2800 MHz pin does NOT hold under saturated DPAS load.** With the
  range pinned to `[2800, 2800]`, live `get 2 29` readback during a
  full-tilt `xmx_probe` run reads 2400-2500 MHz the whole time -- power/TBP
  capped, not thermal. 2800 holds at idle and light load, so the 183.5
  TFLOPS paper XMX figure (see Peak Compute) is unreachable in practice.

The idle resolved clock reads ~550 MHz at rest, within the hardware range
`[400, 2800]` MHz. Benchmarks run against this file's numbers should be
performed at the locked 2600 MHz operating point, not the 2800 MHz turbo
spec.

## Peak Compute

### @ 2800 MHz (paper spec reference -- NOT sustainable under full XMX load)

Official Arc Pro B70 spec (Intel): FP16 XMX = **183.5 TFLOPS**, INT8 =
**367 TOPS** (2x FP16). Both assume the 2800 MHz boost clock; live
CurrentResolvedFrequency under saturated DPAS load reads ~2400-2500 MHz
instead (see Clock), so a 2800-pinned run measures ~155 TFLOPS sustained --
the same as at the 2600 lock.

### @ 2600 MHz (locked clock -- actual benchmark comparison target)

Scale factor: 2600/2800 = 0.929

| Path | FP16/BF16 Peak |
|---|---|
| XVE (ALU, non-XMX) | ~38.7 TFLOPS (derived as XMX/4 -- see below) |
| XMX (DPAS) | ~155 TFLOPS (measured 154.9, 4-chain probe, 2026-08-18) |

Measured via `tools/xmx_probe/xmx_probe.exe` (full 256-EU occupancy, EU count queried
at runtime, 4 independent DPAS accumulator chains per thread, ~0.4 s
launches) at the locked 2600 MHz clock: ~155 TFLOPS XMX sustained -- the
engine runs ~91% of its paper per-cycle rate (1 DPAS per ~17.6 cycles vs
the 1/16 the 183.5 spec implies). Launch length matters: short (~10 ms)
launches read only ~136 TFLOPS because the power controller needs
~100-400 ms to stabilize under full DPAS load even at a locked clock; the
probe's 1e6-iteration launches report the sustained rate.

The earlier single-chain probe read 121.6 TFLOPS @2600; that was
issue-limited (1 DPAS per ~22 engine cycles with one accumulator chain),
NOT a hardware limit. Real kernels should carry >=4 independent output
tiles per thread (standard GEMM k-loop pattern) to reach the engine rate.

The XVE figure follows this workflow's fixed architectural-ratio convention
`xve_tflops = xmx_tflops / 4` (same convention as the PTLH skill and
`director_agent`'s derivation) -- NOT an independent measurement. With
the corrected XMX number this convention lands at 38.7 TFLOPS, within ~5%
of the clpeak-measured ~40.8 TFLOPS (`--compute-hp`, `half16` line, same
locked clock); the old XMX/4 (30.4) priced XVE ~25-33% conservatively.
Keep the /4 convention for cross-platform consistency; treat the clpeak
reading as the true XVE reference.

### Linux-measured (this box, `B60x4-01`, 2026-09-08 -- distinct driver stack, do not average with the Windows numbers above)

Measured on the Linux box this repo's kernel_optimizer pipeline runs on
(`b70-linux-box-facts` memory), same PCI device `8086:E223`/32 XE cores,
but a **different driver stack** than the Windows numbers above: kernel
driver `xe`, `intel-opencl-icd`/`libze-intel-gpu1` = 25.44.36015.5,
`intel-igc-core-2`/`intel-igc-opencl-2` = 2.22.2, oneAPI 2026.1. Same
`tools/xmx_probe/xmx_probe.cpp` and `tools/bw_probe/bw_probe.cpp` sources
(portable SYCL, no Windows API calls -- built directly with `icpx` on
Linux, no changes needed), same `tools/lock_freq.sh 2600` methodology
(sysfs `min_freq`=`max_freq`=2600, confirmed holding via `cur_freq`
readback polled once/sec through a full probe run -- no throttling).

| Path | This box (Linux, 2600 MHz locked, verified holding) |
|---|---|
| XMX (DPAS) FP16 | **~156.4 TFLOPS** (5 runs w/ 8-chain kernel: 154.91, 156.29, 156.94, 157.00, 156.88) |
| Bandwidth (sustained READ) | **~587.4 GB/s** (`BW_PROBE_SUSTAINED_GBPS`, 256 MB cold-DRAM 5s pass) |

**Important correction, kept for the record**: the first pass at this
measurement used the probe's original 4-chain kernel (as shipped for the
Windows measurement below) and read only ~130.1 TFLOPS. That number was
**wrong, not a real platform difference** -- caught because a real
sycl-tla dense GEMM kernel benchmarked on this same box scored 147.5
TFLOPS, i.e. *higher* than the supposed "roofline," which is a physical
impossibility and the tell that the probe was under-measuring, not that
the GEMM was superhuman. Root cause: **this driver stack's IGC (2.22.2)
needs 8 independent accumulator chains to hide DPAS issue latency, not
4** -- 4 chains under-measures (~130 TFLOPS, issue-limited, the same
symptom the original single-chain Windows probe had at 121.6 TFLOPS), 8
chains reaches ~156-157 TFLOPS (matching the Windows figure closely), and
16 chains regresses to ~80 TFLOPS from register spill. `tools/xmx_probe/xmx_probe.cpp`
was updated in-place to use 8 chains (with this finding recorded in its
own header comment) -- this is now the correct default for this driver,
not a Linux-specific fork of the tool. **Lesson for future re-use of this
probe on any new driver/compiler stack**: cross-check its reading against
an independent high-throughput kernel (e.g. a validated dense GEMM)
before trusting the probe's own number as a ceiling -- a probe reporting
*less* than an already-validated real kernel is the tell that the probe
itself needs retuning, exactly as happened here. (`skills/HW/bmg-b60/SKILL.md`'s
92.7 TFLOPS figure predates this fix and carries a forward-pointer caveat
here for the same reason -- not re-verified since the B60 hardware was
physically replaced by B70 on this box.)

Once corrected, **the Linux XMX figure (~156.4 TFLOPS) matches the
Windows figure (~154.9 TFLOPS) closely** (~1% apart, well within
run-to-run noise) -- there is no real cross-platform driver difference in
peak DPAS throughput on this SKU, contrary to what the uncorrected first
pass suggested. **Bandwidth also matches closely** (587 vs 581 GB/s,
~1% apart, consistent with bandwidth being DRAM/IMC-bound rather than
driver-codegen-sensitive, per the existing "Bandwidth" section below).

**Use ~156.4 TFLOPS / ~587.4 GB/s as the roofline denominator for any
kernel benchmarked on this Linux box** -- these numbers now agree with
the Windows measurement closely enough that either could be used, but the
Linux-measured figure is the one actually validated on this box's own
driver stack.

### Bandwidth

Bandwidth is **not** scaled with core clock (DRAM/IMC-bound, not
GPU-core-clock-bound) -- the `tools/bw_probe/bw_probe.exe` measurement at any clock
setting is treated as the platform's own stable reference, no frequency
correction applied.

`tools/bw_probe/bw_probe.exe` prints two machine-parseable figures, and they answer
different questions -- do not conflate them:

| Line | Meaning | Measured (this platform) |
|---|---|---|
| `BW_PROBE_SUSTAINED_GBPS` | 256 MB READ-ONLY steady-state pass -- the practical peak reference to compare against | ~581 GB/s |
| `BW_PROBE_MIN_GBPS` | Running minimum across every buffer size in the whole sweep, including small sizes where fixed per-transfer overhead dominates (not amortized over few bytes) -- legitimately much lower, NOT a peak-BW estimate | ~485-491 GB/s |

Use `BW_PROBE_SUSTAINED_GBPS` for `director_agent`'s peak-BW tolerance
comparison; `BW_PROBE_MIN_GBPS` is informational (a total-failure floor
check, not a peak-BW check). The ~581 GB/s measured figure sits ~4.5%
below the 608 GB/s spec sheet.

### Precision Scaling (relative to derived XVE baseline)

| Precision | Scaling vs FP16 |
|---|---|
| FP32 | 0.5x (half throughput) |
| INT8 | 2x (double throughput) |

Cross-check from `clpeak --compute-hp` + spec: FP16/FP32 measured ~1.9-2x
consistent with the 2x packing rule. Carried over from general Xe ALU
packing behavior, not independently measured on this platform this pass --
open to correction if a future probe measures otherwise.

## Micro-architecture measurements (Linux box, 2600 MHz locked, 2026-10-20)

Measured with the IQ2_XXS probes (`kernel_specific_skills/gemv-gguf-quant/iq2-xxs/assets/probes/`).
**Lock the clock first** — an unlocked run of the SLM gather probe read 3.59 lanes/clk/core
(half the real rate) and led to a wrong "SLM-bound" conclusion.

| Quantity | Measured | Probe / note |
|---|---|---|
| SLM gather, VS=4 (16 lanes × 16 B) | **~7.46 lanes/clk/Xe-core** (~119 B/clk/core) | `lut_probe` |
| GRF `iselect` table lookup | ~1.5 lanes/clk/core | `lut_probe` (SLM gather is 5× faster) |
| int32 SIMD16 ALU op | ~1 instruction/clk/EU (SIMD32 = 2 clk) | `alu_probe` |
| DPAS dependent-chain latency | **~57 clk** (same for RC=1 and RC=8) | `dpas_probe NCH=1` |
| DPAS throughput | 16 clk per `dpas.8x8` per EU (~162 TFLOPS fp16 with enough chains) | `dpas_probe` |
| SLM per work-group (max) | 131072 B (128 KB) | `info::device::local_mem_size` |
| SLM fp32 atomic add (`atomic_ref<float,..,local>` fetch_add) | very slow: a K reduction with it made the kernel 1.4–2× slower than SLM store + reduce | IQ2 `REDAT` |
| Final K-reduction read of 128 KB SLM per WG | ~0.5 µs tail (SLM-bandwidth bound) | IQ2 `RALL8` |
| Cold read of a 4.33 MB buffer (24 rotating copies) | 8.75 µs = 84.5% of 587.4 GB/s | small-buffer ceiling (start-up/tail dominate) |
| L3 / LLC | ~26 MB (same cache as the Cache / Local Memory section above; IP spec 24 MB; a 4.3 MB weight is cache-resident unless rotated) | `tools/cache_probe` |
| Kernel event timer quantum | ~0.104 µs (results move in steps) | |
| `%tsc` timestamp register | readable from SYCL and ESIMD inline vISA; units uncalibrated, use relative | `tsc_probe` |

Frequency lock via `tools/lock_freq.sh` works for card0 only (sudoers covers card0).

## Scheduling, residency and power under real prefill kernels (2026-12)

WGs are not dispatched in group-id order (ordered waits need tickets); full residency at 256 GRF
is 64 WGs (128 deadlocks); SLM > ~64 KB per 16-thread WG → 1 WG / core; `fence(gpu)` latency is
exposed at 4 threads / EU; the 2800 MHz pin gives 2400–2800 MHz under PL2; JIT images compile at
128 GRF whatever `grf_size<256>` says. Evidence and consequences:
[references/prefill-scheduling-and-power.md](references/prefill-scheduling-and-power.md).

## Multi-card and multi-GPU measurements

Multi-card (2×B70, PCIe 5.0 x16 P2P) and multi-GPU / persistent-kernel (Linux 8× B70 host) tables, with the
box A / box B / 8× B70 context, the P2P latency, in-kernel all-reduce and grid-barrier numbers, and the notes
on reading them together, live in [references/multi-gpu-measurements.md](references/multi-gpu-measurements.md).
Key facts: peer access is supported but peer atomics are not; one-way P2P push 3.7-4.8 µs; polling peer
memory needs an uncached (`BIAS_UNCACHED`) allocation on some boxes; check the PCIe link speed before
multi-card timing. Usage guidance: `kernel_specific_skills/in-kernel-p2p-allreduce/SKILL.md`.

## DPAS Convention on This Platform

The Xe2 `SD=8, RC=8` DPAS convention (documented in
`dpas-operand-patterns/SKILL.md`) applies unchanged on this BMG SKU -- the
`tools/xmx_probe/xmx_probe.cpp` kernel (`xmx::dpas<8, 8, float, float, half, half>`)
builds and runs unmodified, and no BMG-specific override was needed or
found.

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
| `intel-gpu-hw-info` | Cross-architecture (Xe2/Xe3) HW reference; BMG row points here |
| `intel-gpu-kernel-opt` | Usage/design guidance (occupancy, GRF budgeting) using these numbers |
| `dpas-operand-patterns` | DPAS tile/VNNI load patterns, confirmed applicable unchanged here |
| `xe3-ptl-12xe-b390` (`skills/HW/...`) | The prior canonical box (Xe3 PTLH 12XE, "Arc B390"); kept for historical runs -- do not mix its numbers with this SKU's |
| `roofline` | `roofline_calc.py` consumes these numbers as its HW input |

> Path legend: `an internal-only file...` is the repository-root `embargo/` mirror of internal-only
> kernel_optimizer files: `embargo/` in the standalone repo, `embargo/skills/optimization/kernel_optimizer/`
> from the LAIATH repository root (workflow agents: the EMBARGO_DIR input). `<ko>/...` is the
> kernel_optimizer root. An open-source tree has no `embargo/`; such paths are then absent by design.
