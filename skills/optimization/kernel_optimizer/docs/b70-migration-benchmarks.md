# B60 -> B70 GPU swap: driver check, roofline re-measurement, kernel re-benchmark

Scope: on 2026-09-08 the box `B60x4-01` (hostname unchanged) was found to
have been physically upgraded from 4xB60 to **4xB70** GPUs. This doc covers
verifying the driver stack survived the swap, re-measuring this box's real
roofline, re-benchmarking every existing kernel (ESIMD + sycl-tla, dense
GEMM/GEMV/Q4_K GEMM) as-is against the new hardware, and the retuning
attempted for the one kernel that regressed clearly.

## TL;DR

- **Driver/IGC unchanged, no regression**: `intel-opencl-icd`/`libze-intel-gpu1`
  = 25.44.36015.5, IGC = 2.22.2, oneAPI 2026.1 -- the exact stack already
  validated (on B60) to fix sycl-tla dense GEMM to 96%+ roofline. Existing
  B60-built binaries ran unmodified on B70.
- **New roofline, measured on this box**: **~156.4 TFLOPS XMX (FP16 DPAS)**,
  **~587.4 GB/s bandwidth**, both at a locked, verified-holding 2600 MHz
  (see `skills/HW/bmg-b70/SKILL.md`'s "Linux-measured" section). Getting
  this number right took a real correction -- see below.
- **As-is re-benchmark** (same kernels, no code changes, new hardware):
  sycl-tla dense GEMM and both GEMV kernels transferred well (94.3%, 88.0%,
  85.3% of the new roofline, close to or better than their B60 %); the
  ESIMD dense GEMM regressed sharply (87.0% -> 74.5%); sycl-tla Q4_K GEMM
  dropped modestly (76.9-77.0% -> 73.5%).
- **Retuning attempted for the ESIMD regression** (the clear outlier): two
  workgroup-tile-shape variants (smaller 128x128 and bigger 512x256, vs the
  original 256x256) were both correctness-verified and both **measured
  slower** than the original -- falsified, not adopted. The regression's
  real cause is still open; see "Unresolved" below.
- **Q4_K GEMM retuned on B70** (target: >80% of the new roofline): a
  TileShape/SGLayout/PipelineStages sweep (11 configs) found a modest win
  -- widening `BLK_N` 256->512 (`SGLayout` 32 subgroups/WG instead of 16,
  the max this hardware allows before crashing) plus `PipelineStages` 3->4:
  **114.98 -> 118.92 TFlop/s (73.5% -> 76.0%)**. Every other direction
  tried (bigger `SG_M`, bigger total tile, non-power-of-2 `BLK_N`) was
  flat-to-much-worse. **80% was not reached** -- reported honestly per
  this repo's convention, see "Q4_K GEMM re-tune" below.

## Backup

Full pre-swap `kernel_bench/` tree (all B60-tuned kernels + their
`results/*.log` baselines) preserved untouched at
`$HOME/kernel_bench.b60_backup/` before any B70 work began.

## Driver/environment verification

Checked directly (not assumed) via `lspci`/`clinfo`/sysfs/`dpkg`:

| | B60 (prior) | B70 (now) |
|---|---|---|
| PCI device | `8086:E210` | `8086:E223` |
| XE cores / EUs | 20 / 160 | 32 / 256 |
| rp0 (max clock) | 2400 MHz | 2800 MHz (sustainable lock: 2600 MHz, per `bmg-b70/SKILL.md`) |
| `intel-opencl-icd`/`libze-intel-gpu1` | 25.44.36015.5 | 25.44.36015.5 (unchanged) |
| IGC | 2.22.2 | 2.22.2 (unchanged) |
| oneAPI | 2026.1 | 2026.1 (unchanged) |

Sanity-tested an existing B60-built sycl-tla binary
(`kernel_bench/sycltla/00_bmg_gemm_best`) directly on B70 with no rebuild:
ran and passed correctness at M=N=K=1024, confirming ABI/ISA compatibility
across the swap. `tools/lock_freq.sh` (sysfs-based clock lock, already
sudoers-provisioned for card0) also worked unchanged: `LOCK_OK 2600 2600`.

New memory file `b70-linux-box-facts` records these facts in full;
`b60-linux-box-facts` was annotated (not deleted) as superseded for GPU
identity, since it's still valid for everything else (sudoers, python/conda
setup, the GPU-counter-observability gap).

## Roofline re-measurement: a probe bug caught by an impossible result

`tools/xmx_probe/xmx_probe.cpp` and `tools/bw_probe/bw_probe.cpp` (both
portable SYCL, previously only built on Windows) were built and run natively
on this Linux box for the first time, at a verified-holding 2600 MHz lock
(`cur_freq` polled once/sec through a full run, confirmed steady).

**First pass read ~130.1 TFLOPS XMX** (4 stable runs, 129.9-130.3) --
looked plausible on its own, but **an independent re-benchmark of
sycl-tla's dense GEMM kernel scored 147.5 TFLOPS on the same box**, i.e.
*higher* than the supposed roofline. That's a physical impossibility and
the tell that the probe was under-measuring, not that the GEMM was
superhuman -- the same "measure the actual thing, cross-check improbable
results" discipline this repo has hit before (`sycl-tla-q4k-gemm-b60`
memory, `sycl-tla-b60-evaluation` memory).

Root cause: the probe's kernel issues 4 independent DPAS accumulator
chains per thread (the number that was sufficient on the Windows driver
used for the original B70 measurement) -- on **this** driver/IGC
(`25.44`/`2.22.2`), 4 chains is issue-limited (same symptom the original
single-chain Windows version had at 121.6 TFLOPS). Tested 8 chains: ~155-157
TFLOPS (5 runs: 154.91, 156.29, 156.94, 157.00, 156.88 -- matches the
Windows figure closely). Tested 16 chains: register spill, ~80 TFLOPS
(IGC reported "Spill memory used = 4224 bytes"). **8 is the right chain
count for this driver, not a universal constant.** `tools/xmx_probe/xmx_probe.cpp`
was fixed in-place (not forked) to use 8 chains, with this finding recorded
in its own header comment for future re-use on yet another driver/compiler
stack.

Bandwidth needed no correction: 587.4 GB/s sustained READ, within ~1% of
the Windows-measured 581 GB/s (bandwidth is DRAM/IMC-bound, not
driver-codegen-sensitive).

**Adopted roofline for this box: 156.4 TFLOPS XMX / 587.4 GB/s BW.**

## As-is kernel re-benchmark

Every kernel run unmodified (existing binary or straight rebuild from the
same source), at the locked 2600 MHz, same problem sizes as their B60
baselines:

| Kernel | B60 raw | B60 % | B70 raw | B70 % (new roofline) | Verdict |
|---|---|---|---|---|---|
| ESIMD dense fp16 GEMM (`esimd/fp16_gemm_nopf3.cpp`) | 80.64 TFLOPS | 87.0% | 116.47 TFLOPS | **74.5%** | regressed -> retune attempted |
| sycl-tla dense fp16 GEMM (`sycltla/00_bmg_gemm_best`) | 89.19 TFlop/s | 96.2% | 147.47 TFlop/s | 94.3% | fine as-is |
| ESIMD w4a16 GEMV (`esimd/w4a16_simd_optimized_n4096.cpp`) | 368.16 GB/s | 82.9% | 516.79 GB/s | 88.0% | fine (improved) |
| sycl-tla w4a16 GEMV (`sycltla/gemv_w4a16_subgroup.cpp`) | 376.49 GB/s | 84.8% | 501.22 GB/s | 85.3% | fine as-is |
| sycl-tla Q4_K GEMM (`sycltla/q4k_gemm/q4k_gemm_cutlass_mainloop.cpp`) | 71.3 TFlop/s | 76.9-77.0%\* | 114.98 TFlop/s | 73.5% | retuned -> 118.92 TFlop/s/76.0% (see below) |

\* Q4_K's B60 baseline % was against the *old* 92.7 TFLOPS B60 roofline
(`sycl-tla-q4k-gemm-b60.md`), included here for the raw-TFLOPS trend only.

Results saved to `kernel_bench/results/*_b70.log` (originals untouched).

**Reading the table**: sycl-tla's dense GEMM and both GEMV kernels
transferred to the new hardware essentially unchanged in efficiency (their
winning configs -- `SG_N=16` matching the DPAS atom width, subgroup-per-row
GEMV mapping -- are driven by the DPAS atom's own fixed shape and access
pattern, not by absolute core count, so they didn't need retuning). The
ESIMD dense GEMM and, to a lesser extent, the Q4_K GEMM did not transfer as
cleanly.

## Retuning: ESIMD dense GEMM (the clear regression)

`esimd/fp16_gemm_nopf3.cpp`'s workgroup tile is a hardcoded 256x256
(WG_SIZE=32, each thread computing a 32x64 output tile via a 4x4 grid of
8x16 DPAS atoms). Hypothesis: this WG granularity, tuned implicitly for
B60's 20 XE cores, might not fill B70's 32 XE cores as efficiently.

Two variants tried, both keeping the exact same per-thread compute (byte-
identical DPAS/load logic) and changing only the WG tile / thread count:

1. **`esimd/fp16_gemm_nopf3_b70.cpp`**: 128x128 WG tile, WG_SIZE=8 (4x
   smaller, 4x more workgroups, same total thread count). Correctness
   verified (0.06% relative RMS, matching this repo's fp16-rounding-noise
   tolerance convention already used in `fp16_gemm_nopf_verify.cpp`).
   **110.4-110.6 TFLOPS -- slower than the 116.47 TFLOPS baseline.**
2. **`esimd/fp16_gemm_nopf3_b70_big.cpp`**: 512x256 WG tile, WG_SIZE=64
   (4x bigger, 4x fewer workgroups). Correctness verified (0.06% relative
   RMS). **73.97 TFLOPS -- substantially slower.**

**Both directions of the WG-granularity hypothesis were falsified** --
256x256/WG_SIZE=32 (the original) is a local optimum for this exact
per-thread register budget, not something that a straightforward
finer-or-coarser WG regrid improves. Neither variant was adopted;
`fp16_gemm_nopf3.cpp` (116.47 TFLOPS/74.5%) remains the current best,
kept as-is per this repo's "measure, don't force" convention. Both tried
variants are kept as correctness-verified, falsified-performance reference
files (mirroring `q4k_gemm_blk256_reference.cpp`'s role for the Q4_K
custom-mainloop effort).

## Q4_K GEMM re-tune (follow-up, target >80% of B70 roofline)

Followed up on the modest drop above with a dedicated retune, same
methodology as the B60 "Tuning" section in `sycl-tla-q4k-gemm-b60.md`:
sweep `TileShape`'s `BLK_M`/`BLK_N`, `SGLayout`'s `SgM`/`SgN`, and
`PipelineStages`, starting from the as-is-transplanted B60 winner
(`TileShape=Shape<_64,_256,_32>`, `SGLayout=(1,16,1)`, `Stages=3`,
114.98 TFlop/s/73.5%). Backed up first
(`backup/{q4k_gemm_cutlass_mainloop,xe_mma_q4k_mainloop}.b70_115tflops_baseline.{cpp,hpp,exe}`).
11 configs tried at locked 2600 MHz:

| Config | TileShape (M,N,K) | SGLayout (SgM,SgN) | Stages | TFlop/s | % of 156.4T |
|---|---|---|---|---|---|
| baseline (B60 winner, as-is) | 64,256,32 | 1,16 | 3 | 116.54 | 74.5% |
| more subgroups via M | 128,256,32 | 2,16 | 3 | 113.33 | 72.5% |
| bigger per-SG M | 128,256,32 | 1,16 | 3 | 83.64 | 53.5% |
| **wider N (32 subgroups)** | **64,512,32** | **1,32** | 3 | **118.38** | **75.7%** |
| square 128 | 128,128,32 | 2,8 | 3 | 115.74 | 74.0% |
| square 256 | 256,256,32 | 4,16 | 3 | crash | "Total work-items in a work-group cannot exceed 512" |
| wideN, Stages=2 | 64,512,32 | 1,32 | 2 | 118.70 | 75.9% |
| **wideN, Stages=4** | **64,512,32** | **1,32** | **4** | **118.76-118.92** | **75.9-76.0%** |
| wideN, Stages=5 | 64,512,32 | 1,32 | 5 | 115.09 | 73.6% |
| smaller M | 32,512,32 | 1,32 | 3 | 79.08 | 50.6% |
| BLK_N=384 (non-power-of-2) | 64,384,32 | 1,24 | 3 | build fail | `prefetch_selector` table mismatch (same B60-documented constraint) |
| SG_M=96 | 96,512,32 | 3,32 | 3 | build fail | copy-atom layout mismatch, same constraint family |

**Two findings**: (1) the 512-work-item-per-workgroup hardware limit caps
subgroup count at 32 for this `SubgroupSize`/tile combination -- 256x256
(64 subgroups at `SgM=4,SgN=16`) crashes outright, not just underperforms.
(2) **widening N beats widening M by the same subgroup-count factor**
(113.3 vs 118.4 TFlop/s for the same 32-subgroups/WG, `SG_M=64,SG_N=16`
either way) -- Q4_K's scale/zero indexing is per-N-column, so more
N-parallelism apparently amortizes the dequant setup better than the same
amount of M-parallelism does. `PipelineStages` plateaued 2-4 (118.4-118.9,
noise-level spread) then regressed at 5, same "stages don't matter much"
pattern as the B60 sweep.

**Adopted: `TileShape=Shape<_64,_512,_32>`, `SGLayout=(1,32,1)`,
`PipelineStages=4`** -- **118.92 TFlop/s (76.0% of 156.4 TFLOPS)**,
confirmed stable, correctness re-verified at the standard 4096³ shape plus
a non-square (4096x8192x2048) and small/non-tile-aligned (100x512x1024)
shape, all `Disposition: Passed`, `max_rel_diff` unchanged. Backed up as
`backup/q4k_gemm_cutlass_mainloop.b70_119tflops_tuned.{cpp,exe}`.

**80% (125.1 TFlop/s) was not reached.** Every direction beyond the
32-subgroup ceiling either crashed (hardware work-item limit) or failed
to build (the same `prefetch_selector` discrete-table constraint
documented for the `BLK_K=256` attempt on B60). Reaching 80% would most
likely require the kind of deeper mainloop restructuring already tried
and falsified on B60 (decoupling dequant cadence from `BLK_K`, defeated
there by GRF spill and non-native copy-atom padding) -- those are
hardware-architecture-level constraints (same DPAS/copy-atom limitations
on B70 as on B60), not something a core-count increase relaxes, so
re-attempting that specific approach here was judged low-probability and
not repeated this pass.

## Unresolved

- **Why the ESIMD dense GEMM regressed 87.0% -> 74.5% is still open.**
  WG granularity was ruled out. Candidate directions not yet tried: this
  kernel's load/compute software pipeline is only 1-deep double-buffered
  (`bb[2]`/`aa[2]`, alternating), unlike the xmx_probe finding that this
  driver/IGC needs *more* independent in-flight work (8 DPAS chains, not
  4) to hide latency -- a deeper load-ahead pipeline (2+ stages) is an
  untried, more invasive next step. No GPU profiling counters are
  available on this box (`b70-linux-box-facts`/`b60-linux-box-facts`
  memory) to diagnose this directly; would need zebin/asm inspection.
- **Q4_K GEMM's remaining gap to 80%** (76.0% achieved) would need either
  a working fix for the `BLK_K=256`-style copy-atom inefficiency (never
  achieved on either GPU generation) or zebin/asm-level profiling to find
  the true bottleneck -- both out of scope for a tile-shape/stage sweep.

## Files

- `tools/xmx_probe/xmx_probe.cpp`, `tools/bw_probe/bw_probe.cpp` -- fixed
  (8 chains) and built for Linux for the first time this pass.
- `kernel_bench/results/*_b70.log`, `*_b70_retune_*.log` -- new B70
  results, B60 originals untouched.
- `kernel_bench/esimd/fp16_gemm_nopf3_b70.cpp`,
  `fp16_gemm_nopf3_b70_big.cpp` -- the two falsified WG-tile-shape
  retune attempts, kept as correctness-verified references.
- `kernel_bench/sycltla/q4k_gemm/q4k_gemm_cutlass_mainloop.cpp` -- retuned
  in place for B70 (`TileShape=Shape<_64,_512,_32>`, `SGLayout=(1,32,1)`,
  `PipelineStages=4`); `backup/q4k_gemm_cutlass_mainloop.b70_{115tflops_baseline,119tflops_tuned}.{cpp,exe}`
  keep both the as-transplanted-from-B60 and the B70-tuned states.
- `kernel_bench.b60_backup/` (sibling of `kernel_bench/`) -- full pre-swap
  tree backup.
- `skills/HW/bmg-b70/SKILL.md` -- Linux-measured roofline section added.
- Memory: new `b70-linux-box-facts`; `b60-linux-box-facts` annotated as
  superseded for GPU identity.
