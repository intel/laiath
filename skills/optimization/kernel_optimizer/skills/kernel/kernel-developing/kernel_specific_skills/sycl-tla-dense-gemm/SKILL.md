---
name: sycl-tla-dense-gemm
description: Dense fp16/bf16 GEMM (large M) via sycl-tla (Intel's CUTLASS-for-SYCL) on Xe2 BMG (B60/B70). TileShape/SGLayout/PipelineStages sweep methodology, the SubgroupSize=16 silent-wrong-answer gotcha, the 32-subgroup/512-work-item hardware cap. Cross-platform pattern; numbers per-platform from skills/HW/. This is sycl-tla's RECOMMENDED path for dense GEMM in this repo (see optimization-strategy/SKILL.md) — the ESIMD equivalent is esimd-fp16-gemm.
---

# sycl-tla Dense GEMM (fp16/bf16, large M)

Recommended sycl-tla entry point for **dense** (no dequant) fp16/bf16 GEMM
with large M (prefill-scale, not decode-batch). For small-M or any
quantized-weight GEMM/GEMV, use `sycl-tla-quantized-gemv` instead. Read
`docs/sycl-tla-vs-esimd-mapping.md` first if you're porting an ESIMD idea
here — it maps every HW-intrinsic-level ESIMD concept (SIMD model, 2D block
load, DPAS, SLM, barriers, fusion, GRF) onto its sycl-tla mechanism in
full.

## The one mental-model correction that matters most

**Sub-group size is a hardware constant, `SubgroupSize=16`, not "1" like
ESIMD.** 16 work-items collectively execute as one hardware EU thread; the
compiler + CuTe layout algebra (`TiledMma`) decide per-lane register
assignment, not the programmer. Getting this wrong is a **silent
wrong-answer bug**, not a compile error (`media/docs/cpp/cute/
12_intel_performance_guide.md`: "Intel Xe always uses 16-wide subgroups...
A mismatch causes silent correctness failures.") Treat it with the same
care ESIMD skills treat alignment/offset pitfalls.

## The three sweep axes

Every sycl-tla GEMM's tuning surface is three compile-time template
parameters — no runtime knobs, no manual register variables:

| Axis | What it controls | Notes |
|---|---|---|
| `TileShape = Shape<BLK_M, BLK_N, BLK_K>` | Work-group tile | `BLK_M`/`BLK_N` must divide evenly by the DPAS atom's per-subgroup tile; not every `(BLK_N, SGLayout)` pair has a matching `Copy_Atom` — see `sycl-tla-build`'s build-failure table |
| `SGLayout = Layout<Shape<SgM, SgN, 1>, Stride<SgN, 1, 0>>` | Sub-groups per workgroup, `Num_SGs = SgM*SgN` | `SgN=16` matches the `XE_8x16x16` DPAS atom's N=16 width exactly — the dominant lever in every sweep done in this repo so far |
| `PipelineStages` | Prefetch depth (compile-time-unrolled software pipeline, not an SLM ring buffer — sycl-tla's GEMM mainloop uses NO SLM at all) | Typically flat across 2-4, regressing above ~4-5 from register pressure |

**Hard hardware cap, not a tuning target**: `Num_SGs * SubgroupSize <= 512`
work-items/workgroup. 32 subgroups (`Num_SGs=32`) is the practical ceiling
for `SubgroupSize=16` on this platform family — 64 subgroups crashes
outright at kernel launch ("Total number of work-items in a work-group
cannot exceed 512 for this kernel"), it does not just underperform.

## What's already been swept (dense GEMM specifically)

The stock example's default `TileShape<256,256,32>` / `SGLayout<8,4,1>`
(`assets/gemm_fp16_bench.cpp`) turned out to already BE the winning
config once the driver-level IGC bug was fixed (see below) — **96-97% of
roofline, beating the ESIMD equivalent** on this box (`sycl-tla-b60-evaluation`
memory). This is the one case in this repo's whole sycl-tla investigation
where the stock example needed zero tile-shape retuning; don't assume that
generalizes to other op families (Q4_K GEMM needed real sweeping — see
`sycl-tla-quantized-gemv`).

**The 22% "roofline gap" that looked like a tuning problem was actually an
IGC codegen bug (IGC 2.18.5)**, not something `TileShape`/`SGLayout`
sweeping can fix — IGC 2.22.2 (the version pin in `sycl-tla-build`) closes
it to 96%+ with the SAME tile shape. Check the driver/IGC version before
spending sweep budget on a dense GEMM that measures far below expected
roofline.

## Cross-platform vs per-platform

The pattern above (three axes, `SubgroupSize=16`, the 512-work-item cap)
is identical on B60 and B70 — core count and clock differ, not the DPAS
atom or sub-group model. Read the resolved `skills/HW/<platform>/SKILL.md`
for the platform's actual roofline (TFLOPS/BW) denominator; never copy a
numeric percentage from this skill or from `assets/gemm_fp16_bench.cpp`
verbatim across platforms.

## Related skills

| Skill | Relevance |
|---|---|
| `esimd-fp16-gemm` | The ESIMD equivalent (hand-written DPAS tiling); read `sycl-tla-vs-esimd-mapping.md` before porting ideas between them |
| `sycl-tla-quantized-gemv` | Small-M and/or quantized-weight GEMM/GEMV — different skill, different tuning story |
| `sycl-tla-build` | Compile flags, GRF setup, driver version pins |
| `dpas-operand-patterns` | The underlying DPAS operand contract both backends target |
| `optimization-strategy/SKILL.md` | Backend selection — sycl-tla is the recommended default for this op family |

## `assets/`

`gemm_fp16_bench.cpp` — the stock-tile-shape dense fp16 GEMM described
above, compilable via `sycl-tla-build`'s canonical command, correctness-
verified against CUTLASS's own reference GEMM.
