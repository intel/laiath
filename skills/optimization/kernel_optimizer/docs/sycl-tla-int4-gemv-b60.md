# int4 (W4A16) GEMV on B60: ESIMD baseline vs a hand-written sycl-tla-side kernel

Scope: `y[N] = W[N,K]_u4 @ x[K]_fp16` (M=1, weight-only int4 quantized decode
GEMV), N=K=4096, group_size=128, symmetric zero-point=8, row-major `[N,K]`
with K contiguous, on the same Intel B60 (Battlemage/Xe2, `Intel(R) Graphics
[0xe210]`) Linux box used throughout this repo's other GEMM investigations.
See `sycl-tla-gemm-performance-b60.md` (dense GEMM, a compute-bound problem)
and `sycl-tla-vs-esimd-mapping.md` (conceptual mapping) for the sibling
investigations this one follows the same rigor as. This doc covers the
opposite regime: GEMV is fully memory-bandwidth-bound, not compute-bound, so
none of the driver/IGC findings from the GEMM investigation apply here — the
questions and answers are entirely different.

## TL;DR

| Kernel | Config | BW (N=K=4096) | % of 444 GB/s roofline | % of ESIMD |
|---|---|---|---|---|
| ESIMD (production asset, as originally logged, N=16384) | R=4 VL=1024 K_SPLIT=1 | 308.5 GB/s | 69.5% | — |
| ESIMD, re-validated at N=K=4096, naive K-split | R=2 VL=1024 K_SPLIT=1 | 287.9 GB/s | 64.8% | — |
| **ESIMD, re-validated at N=K=4096, rows-per-thread (MLP)** | **R=32 VL=512 RPT=8** | **368.2 GB/s** | **82.9%** | **100%** |
| sycl-tla-side, plain SYCL, row-per-work-item (flawed mapping) | R=32 RPT=2 | 99.7 GB/s | 22.4% | 27.1% |
| sycl-tla-side, row-per-subgroup, naive (reduce every k-block) | SG/WG=8 RPT=4 | 348.1 GB/s | 78.4% | 94.6% |
| sycl-tla-side, row-per-subgroup, reduce hoisted out of hot loop | SG/WG=4 RPT=4 | 364.9 GB/s | 82.2% | 99.1% |
| **sycl-tla-side, row-per-subgroup, + MULT=4 block-fusion (current best)** | **SG/WG=1 RPT=4 MULT=4** | **376-378 GB/s** | **~85%** | **~103%** |

The sycl-tla-side kernel, once mapped correctly and iterated on twice more,
**exceeds** the hand-tuned ESIMD kernel by 2-3% — well past the original
">350 GB/s" ask, close to (though short of) a stretch 90%-roofline target.

## Part 1: re-validating the ESIMD baseline

The existing benchmark (`skills/.../esimd-quantized-gemv/assets/w4a16_simd_optimized.cpp`,
run at N=16384/K=4096) recorded 308.5 GB/s (69.5% of this box's 444 GB/s
roofline). The skill's own headline number is 571 GB/s, which looked like a
huge, unexplained gap.

**That 571 GB/s figure uses a 520 GB/s roofline, not this box's actual 444
GB/s** (`skills/HW/bmg-b60/SKILL.md`) — different platform/measurement
context, not directly comparable; it is not a regression on this box. The
308.5 GB/s number is real and reproducible (confirmed via an independent
memory-file measurement and re-run with explicit `ZE_AFFINITY_MASK=0` device
pinning, which changed nothing — the box's default device selection was
already correct).

**Re-running at N=K=4096 (rather than N=16384) made it *worse*, not better:
287.9 GB/s best.** Root cause: with K-split=1, total launched threads equal
N. At N=16384 that's 8x oversubscription of the platform's 2048 HW threads
(good DRAM-latency hiding); at N=4096 it's only 2x — not enough concurrent
in-flight loads to hide DRAM latency.

**Fix: rows-per-thread (RPT).** Instead of adding more HW threads (impossible
without changing N), give each thread `RPT` independent output rows and issue
all `RPT` rows' loads before computing any of them, raising per-thread
memory-level parallelism without needing more total threads. This is a real,
generalizable technique, not overfit to this run: it swept cleanly from 294
GB/s (RPT=2) up to 368 GB/s (RPT=8, R=32, VL=512), with RPT=16/32 collapsing
(91→22 GB/s) once register spill set in (confirmed via IGC's own `Spill
memory used` warnings) — exactly the tradeoff the skill's "VL=2048 causes
compiler stack overflow" warning already generalizes: more per-thread
parallelism helps until GRF pressure spills, then it collapses hard, not
gracefully.

**Final ESIMD ground truth for N=K=4096: 368.16 GB/s (82.9% roofline) at
R=32/VL=512/RPT=8**, correctness-verified against an fp32 CPU reference.
Asset: `kernel_bench/esimd/w4a16_simd_optimized_n4096.cpp`.

## Part 2: the sycl-tla-side kernel

The existing sycl-tla mixed-dtype example
(`examples/02_bmg_gemm_mixed_dtype/02_bmg_gemm_f16_u4_f16.cpp`, run at M=1)
is not a real comparison point: its `TileShape<_16,_64,_64>` forces a
minimum 16-row M-tile through `cutlass::gemm::device::GemmUniversalAdapter`,
so at M=1 it wastes 16x the necessary work and manages only 0.45 TFlop/s
(`kernel_bench/results/sycltla_w4a16_gemv_sweep.log`). A real comparison
needs a hand-written kernel, matching what the ESIMD side already is.

### Attempt 1 (flawed): row-per-work-item — 99.7 GB/s

The first, naive port (`kernel_bench/sycltla/gemv_w4a16_vector.cpp`) mapped
one output row to one SYCL work-item, mirroring the ESIMD kernel's "one
thread, one row" structure literally. Result: only ~100 GB/s (22% roofline,
27% of the ESIMD number) — *worse* than even ESIMD's own known-bad
scalar-loop baseline (289 GB/s, the pre-SIMD-select number from the skill's
optimization history).

**Root cause, and the key structural lesson of this investigation:** ESIMD's
execution model has one kernel invocation *be* one hardware thread, which
owns a private, native wide vector register and processes a genuinely
contiguous per-thread memory stream. Plain SPMD SYCL has no equivalent —
consecutive work-items are packed into one SIMD lane-group (a subgroup,
16 lanes on Xe2) that executes in lockstep, sharing the vector ALU *across*
work-items rather than giving each one its own. Mapping "row → work-item"
means 16 neighboring lanes each own a physically distant row, so every
"vectorized" load in that kernel is actually a 16-way divergent gather across
the subgroup — the opposite of what ESIMD's per-thread `block_load` does.
This is not a tuning problem; it is the wrong mapping for this execution
model, and no amount of RPT/VL sweeping fixes it (RPT made it *worse*: more
independent gathers per iteration, not fewer).

### Attempt 2 (correct mapping): row-per-subgroup — 348.1 GB/s, 94.6% of ESIMD

The structurally correct SYCL mapping is **one subgroup (16 lanes) per output
row** (times RPT rows per subgroup, for the same MLP reason as the ESIMD
side): lane `l` owns a contiguous `K/16`-element slice of that row, so every
subgroup-wide load is now coalesced (16 lanes reading 16 consecutive
addresses), and a `sycl::reduce_over_group` closes out the dot product
per row. This is also *why* CUTLASS/CuTe's 2D block-copy atoms are
subgroup-cooperative-tile primitives in the first place (see
`sgl-kernel-xpu`'s production `xe_gemm_4bits` decode-tile mainloop) — they
exist for exactly this "many lanes share one operand" shape, which a
correctly-mapped GEMV has too (per row), not only GEMM.

Sweeping `SG_PER_WG` and `RPT` converged at **SG/WG=8, RPT=4 → 348.13 GB/s
(78.4% roofline, 94.6% of the ESIMD ground truth)** — RPT=8 was worse here
(263 GB/s) than RPT=4, the opposite direction from the flawed attempt 1,
because in the correct mapping more RPT means more *redundant weight reads
become independent in-flight requests* (a real MLP win, capped by GRF),
whereas in the flawed mapping more RPT just added more divergent gathers.

### Round 2: stop reducing across lanes every k-block — 364.9 GB/s, 99.1% of ESIMD

94.6% of ESIMD wasn't a material enough shortfall to justify the optional
DPAS track in the original plan, but a further push toward a 90%-roofline
stretch target found one real remaining inefficiency: the kernel called
`sycl::reduce_over_group` once per row *per k-block* (RPT×K_BLOCKS = 4×32 =
128 cross-lane reductions per subgroup invocation). A group reduction is a
multi-step shuffle, not a cheap op, and doing it 32x more often than
necessary was the single biggest cost left. Fix: accumulate each lane's
partial dot product into a private register across the *entire* K-loop, and
reduce across the subgroup exactly once per row, after the loop ends —
cutting the reduction count by 32x. This alone moved the best config from
348.1 → 364.9 GB/s (82.2% roofline, 99.1% of ESIMD), with no correctness
change and no added register pressure (no spill warnings either before or
after).

### Round 3: fuse multiple dequant groups per outer-loop iteration — 376-378 GB/s, ~103% of ESIMD

The ESIMD side had already found VL=512 (4× the 128-wide dequant group) beat
VL=128/1024 — fewer, larger transactions per loop trip. The subgroup kernel
had been doing one 128-wide group per outer-loop trip; generalizing it to
fuse `MULT` groups per trip (splitting the 16 lanes into `MULT` sub-groups of
`16/MULT` lanes, each sub-group owning one of the fused groups and its own
scale value, while every lane still reads a contiguous slice so all loads
stay coalesced) reproduced the same sweet spot: **MULT=4 is the best value**,
consistent with ESIMD's VL=512 finding — not a coincidence, the same "128
elements is too small a transaction on this hardware, 512 is closer to right"
fact showing up on both sides independently. (`sycl::vec` only supports
sizes {1,2,3,4,8,16}, so the fused kernel chunks loads into fixed
16-half/8-byte pieces rather than one oversized vec when `MULT>2`.)

Final best: **SG/WG=1 (or 2), RPT=4, MULT=4 → 376-378 GB/s (~85% roofline,
~103% of the ESIMD ground truth)**, correctness-verified. RPT and MULT both
collapse hard past their optimum (RPT=8/16 and MULT=8/16 both fall to
~150-300 GB/s, sometimes with confirmed register spill) — this "helps until
it doesn't, then collapses" shape recurred at every level of this
investigation (ESIMD RPT, sycl-tla RPT, sycl-tla MULT) and is worth expecting
by default, not treating as a one-off.

Asset: `kernel_bench/sycltla/gemv_w4a16_subgroup.cpp` (`GemvW4A16SubgroupFused`,
the earlier non-fused `GemvW4A16Subgroup` is kept in the same file for the
before/after comparison).

**90% roofline was not reached** — `SG_PER_WG`/`RPT`/`MULT` all plateau in
the 84-85% band regardless of combination, suggesting a practical ceiling
for this kernel shape (per-row instruction/reduction overhead, scale-read
traffic, and launch overhead that a pure streaming-bandwidth probe doesn't
pay) rather than a further-tunable parameter. It's already *above* the ESIMD
ground truth (82.9%), so "close the gap to ESIMD" is no longer the open
question — only "is 90% reachable at all on this shape" is, and that would
need a structurally different approach (e.g. the DPAS track set aside below,
or redesigning the scale-read/reduction overhead), not more sweeping of the
present three knobs.

### Why no DPAS variant was built

The original plan reserved a DPAS-based track (porting `sgl-kernel-xpu`'s
`BLK_M=8` decode-tile pattern down to M=1) as an optional stretch, to be
attempted only if the vector path materially undershot the ESIMD number. It
never did (94.6% → 99.1% → 103% across the three rounds above), and
`quantized-gemm-gemv-patterns`'s own dispatch gate (`DPAS wins when M>=4 AND
nrows>=1024 AND ncols<=2048`) predicts DPAS would *lose* at pure M=1 anyway.
It remains the natural next step if 90% roofline is specifically required —
see "90% roofline was not reached" above.

## Reproduction

ESIMD ground truth:
```bash
source /opt/intel/oneapi/setvars.sh --force --version 2025.3
cd kernel_bench/esimd
icpx w4a16_simd_optimized_n4096.cpp -o w4a16_simd_optimized_n4096.exe \
  -fsycl -fsycl-targets=spir64_gen -Xs "-device bmg -options -doubleGRF"
ZE_AFFINITY_MASK=0 ./w4a16_simd_optimized_n4096.exe
```

sycl-tla-side (subgroup-per-row, with the fused MULT=4 variant) kernel:
```bash
source /opt/intel/oneapi/2026.1/oneapi-vars.sh
export PATH=/opt/intel/oneapi/2026.1/bin/compiler:/opt/intel/oneapi/2026.1/bin:$PATH
export LD_LIBRARY_PATH=/opt/intel/oneapi/2026.1/lib:/opt/intel/oneapi/umf/1.1/lib:$LD_LIBRARY_PATH
cd kernel_bench/sycltla
icpx gemv_w4a16_subgroup.cpp -o gemv_w4a16_subgroup.exe \
  -fsycl -fsycl-targets=spir64_gen -Xs "-device bmg -options -doubleGRF"
ZE_AFFINITY_MASK=0 ./gemv_w4a16_subgroup.exe
```

Both print correctness verification (fp32 CPU reference, same
`rel_error<=2%` threshold used throughout the `esimd-quantized-gemv` skill)
for both a mid-sweep and the final winning config before reporting
bandwidth, and both use 32 cache-busting weight copies — without that, GEMV
weight matrices this size fit in L2/L3 and any number measured is cache
bandwidth, not DRAM bandwidth.

## Takeaways for future int4 GEMV work on this box

- **The generic "measured on BMG" 520 GB/s / 571 GB/s figures in
  `esimd-quantized-gemv/SKILL.md` do not apply to this specific B60's 444
  GB/s roofline or to N=4096-scale problems** — re-tune per shape, don't
  assume the skill's headline numbers transfer.
- **Rows-per-thread (ESIMD) / rows-per-subgroup with RPT (plain SYCL) is a
  real, load-bearing lever at low-N GEMV**, not a micro-optimization — it
  was the difference between missing and clearing the target on both sides.
- **For plain-SYCL (non-ESIMD) memory-bound kernels on Xe2, map the unit of
  independent work to the *subgroup*, not the work-item**, whenever
  different units of work touch physically unrelated memory. Getting this
  wrong costs more than 3x throughput and looks like a tuning problem
  (sweeping VL/RPT on the wrong mapping makes it worse, not better) rather
  than a mapping bug.
- **A cross-lane/cross-thread reduction (`reduce_over_group`, SLM+barrier,
  etc.) is a real cost, not a free primitive** — hoist it out of any hot
  loop it doesn't strictly need to be inside; this was worth 17 GB/s (~5%)
  here and is easy to miss because the code still looks correct and is only
  wrong on performance.
- **The right transaction size (VL/MULT ≈ 512 elements = 4×128) generalizes
  across both ESIMD and plain-SYCL implementations of the same kernel** —
  when one side finds an optimal chunk size, try it on the other side first
  before re-deriving it from scratch.
- **RPT and MULT (and GRF-adjacent knobs generally) collapse hard past their
  optimum rather than degrading gracefully** — confirmed at three separate
  points in this investigation (ESIMD RPT, sycl-tla RPT, sycl-tla MULT).
  Expect this shape by default when sweeping any such knob.
