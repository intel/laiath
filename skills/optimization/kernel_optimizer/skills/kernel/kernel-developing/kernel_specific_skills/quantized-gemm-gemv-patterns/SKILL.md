---
name: quantized-gemm-gemv-patterns
description: >
  GGUF quantized GEMM/GEMV patterns mined from production across q4_0/q4_k/q5_k/
  q6_k/q8_0 and multiple M-range variants (GEMV decode, m-batched decode,
  weight-stationary prefill GEMM). Use this skill for choosing between
  in-register dequant and SLM weight-stationary dequant, DPAS tile-shape
  constraints per quant format, and M-range dispatch thresholds (when to
  switch from GEMV to GEMM). This extends gemv-gguf-quant (which covers the
  DRAM-roofline GEMV case on Xe2) with the DPAS/weight-stationary GEMM case
  and multi-M decode-batching case that skill doesn't cover — read both.
---

# Quantized GEMM/GEMV Patterns Beyond GEMV-Roofline

> Choosing by weight x activation pair (W4A4 / W8A8 / W8A16 / W4A16 / W4A8) and the compute-precision rule: see [quantized-matmul-wxa-selection](../quantized-matmul-wxa-selection/SKILL.md).

## 0. Decision first: oneDNN vs hand-written ESIMD

For a quantized GEMM the **FIRST attempt is the split pipeline**: a cheap
bandwidth-bound dequant kernel converting weights to bf16 once (O(N·K),
M-independent), then **oneDNN bf16×bf16 matmul** — whenever dequant cost <
the gap between oneDNN and a fused hand-written ESIMD kernel. PTL/Q4K
validation: fused ESIMD 26.93 ms vs oneDNN 19.55 ms (gap 7.4 ms); Q4K
dequant ≈ 2-3 ms (222 MB traffic @ ~104 GB/s) → split wins. It wins even
more with **large M** (dequant is M-independent) or **complex dequant**
(6-bit scale/min unpacking stays simple in its own kernel). Full rule with
numbers: `esimd-fp16-gemm` → Quick-Reference Rules → "First-try rule".
Hand-write the fused kernel only when the split's dequant cost dominates
(small M) or oneDNN is unavailable.
B70 prefill numbers (Q8_0: dequant + bf16 GEMM 167 TF vs oneDNN s8 WOQ 52–75 TF and twice the
error; pair GEMM; per-shape TF): [`references/q8_0-prefill-gemm-b70.md`](references/q8_0-prefill-gemm-b70.md). This section is the decision layer for
everything below and for the GEMV/GEMM skill family.

`gemv-gguf-quant` already covers >95%-DRAM-roofline Q4_K/Q5_K/Q6_K/Q8_0 GEMV on
Xe2 (single M row, pure bandwidth-bound). This skill adds what that one
doesn't: **DPAS-accelerated** GEMV/GEMM once M is large enough that ALU/dequant
cost — not just DRAM bandwidth — becomes the bottleneck, and the
weight-stationary GEMM redesign needed once M grows into the hundreds.

---

## 1. When does DPAS help a quantized GEMV, and how much?

Dequant-then-DPAS-dot on a GEMV (not GEMM — no weight-stationary tile yet)
gives a **modest** win over a well-tuned scalar/SIMD-reduce SOA GEMV — one
a production case measured only ~7% at typical chunk sizes. The reason: at GEMV
scale, dequant ALU cost is genuinely small relative to bandwidth already, so
moving the dot product onto the matrix engine has little left to gain.

DPAS-for-GEMV becomes a **large** win specifically for **decode-path,
clock-throttled, moderate-M multi-row batches** (M up to ~32, e.g. an
`lm_head` vocab projection under GPU-clock throttling) — a real measurement:
at M=3 a scalar SOA kernel hit 93% of the read roofline (fine, BW-bound), but
at M=9 it dropped to 68% (1.39x time for only 1.4% more bytes — i.e. pure
dequant-ALU cost growing with M, not a read cost). DPAS fixed this because the
per-super-block dequant is computed **once** and reused across all M
sub-tiles, rather than once per M row.

**Concrete dispatch gate documented in production** (Q8_0 m-batched decode
GEMV): DPAS wins when `M >= 4 AND nrows >= 1024 AND ncols <= 2048`; it loses on
deep-K (K>=4096, DPAS setup overhead not amortized) and narrow-N (N<1024, not
enough parallelism). Treat threshold values like this as *shape-specific
starting points to re-sweep*, not universal constants — they come from one
specific model's shapes.

**Operand dtype tradeoff**: decode-path DPAS GEMV in production code uses
**fp16** operands (not bf16) specifically for the accuracy/throughput
tradeoff at this shape — documented `max_diff` vs an fp32 CPU reference around
1e-2, explicitly NOT bit-stable against the SOA scalar kernel, gated on
"argmax preservation + an end-to-end accept-rate regression run," not a
per-kernel diff threshold. If a kernel's output feeds a downstream argmax/
speculative-decode-accept decision, that end-to-end gate is the correct bar to
set — a tight per-kernel numeric-diff threshold can reject a change that is
actually fine for the real consumer, or (per the fp32-ordering note in
`cross-arch-hw-optimization-patterns` section 3d) accept one that isn't.

---

## 2. Weight-stationary SLM dequant: the GEMM-scale redesign

A naive DPAS GEMM extension of the GEMV approach — one thread/work-item
dequantizing its own private weight tile per M-row — **regresses at high M**
(measured: 0.69x vs an oneDNN baseline at M=256) because dequant work is
redone per M-row: total dequant cost grows as O(M·N·K) instead of O(N·K).

**Fix — weight-stationary (WS) via SLM**: only a small subset of threads in
the workgroup (one per N-row of the current tile) cooperatively dequantize
their assigned weight row into SLM once per K-block; `barrier()`; then *every*
M-parallel sub-group in the workgroup reuses that same SLM-resident tile for
its own DPAS calls against different M-rows; `barrier()` again before the tile
is overwritten for the next K-block. This converts dequant cost to O(N·K),
independent of M, and is the single most impactful redesign in the mined
material — measured -40% on a full model's prefill stage, byte-identical
output vs. the pre-existing non-WS baseline (correctness preserved).

This is exactly the "weight-stationary shared cache" SLM role described in
`cross-arch-hw-optimization-patterns` section 4.2 — see that skill for the SLM
role taxonomy if you need to distinguish it from a LUT or a reduction
scratchpad.

**In-thread M-block reuse ("further amortize the SLM tile") is
format/shape-dependent — verify GO/NO-GO per format, don't assume it
generalizes.** Extending WS with an additional in-thread loop over multiple
M-blocks (reusing the same already-loaded SLM tile across e.g. 2-4 M-blocks
per thread) was a clear **win** for one quant format with a large N (more
weight-read amortization headroom) but a **measured loss** for a different
quant format with small N (extra per-thread register pressure lost more from
occupancy than it gained from further weight-read amortization) on the *same*
codebase. Also watch GRF spill directly: one production case capped the
M-block count down from 4 to 2 specifically because 4 caused a measured
GRF-spill regression. Treat the M-block-reuse count as a swept parameter per
(quant format, N size), not a constant.

**Strided/fused-tensor variant gotcha**: if multiple logical weight matrices
are stored fused/interleaved in one physical tensor (e.g. gate+up projections
concatenated), a WS kernel written against the non-fused layout will silently
corrupt output for any logical matrix beyond the first — the fix is an
explicit per-matrix stride + row-offset parameter threaded through the WS
dequant and DPAS calls, not an assumption that "N contiguous rows" always
means "N rows of the same logical matrix."

**Supply mechanism stays SLM (weight-stationary).** A no-SLM
direct-L1-gather variant (every thread re-gathering + re-dequantizing the
q4 tile, hoping for L1 hits) was proposed and RETRACTED as too extreme
(2026-08-25, operator): it removes SLM's guarantees (deterministic
cooperative staging, barrier-bounded reuse) and bets on L1 residency that
is not guaranteed at production N; the WS SLM staging above is the supply
mechanism. Direct per-thread reads remain only as a fallback within the
WS design (e.g. initial load path), never as a replacement for staging.

---

## 3. Quant-format-specific dequant reconstruction (reference)

All formats use a super-block affine dequant `weight = scale·uint_val - min`
(or `int_val · scale` for the symmetric int8 case), differing only in how
`uint_val`'s bits are packed:

| Format | Bit layout | Reconstruction |
|---|---|---|
| Q4_0 | 4-bit nibble, single fp16 scale/block, no min | `(nibble - 8) * scale` (symmetric, no zero-point) |
| Q4_K | 4-bit nibble + packed 6-bit sub-block scale/min | `nibble` directly (0-15) |
| Q5_K | 4-bit nibble + 1 extra high bit (`qh`) | `nibble | (qh_bit << 4)` (0-31) |
| Q6_K | 4-bit low + 2-bit high (`qh`) | `ql | (qh << 4)` (0-63) |
| Q8_0 | flat int8 + fp16 scale, no packing | `int8_value * scale` |
| AWQ / compressed-tensors W4A16 asym (group32) | INT32 `[N,K/8]` of unsigned nibbles (low → high = input columns), BF16 scale `[N,K/32]`, INT32 zero-point `[N/8,K/32]` packed along **output rows** | `(q − z) * scale`, q and z unsigned, **no implicit +1**, not `q − 8` |

Notes from the second decode megakernel family
(`megakernel-decode/references/case-qwen38-tp4-int4-awq.md`, observations):

- **`q − z` spans [−15, 15]**, so asymmetric INT4 cannot be rewritten losslessly as signed S4 with
  a folded offset. Keep q and z unpacked separately, or prove a zero-point correction exact.
  Never load an asymmetric checkpoint under a symmetric format flag (it silently changes the
  math).
- **Magic-number decode for Q4_0** (unsigned nibble − 8): put two nibbles into the mantissas
  of `0x6400` (= half 1024), then subtract half(1032). Both resulting FP16 integers are exact, with
  no int→float convert. Store the eight K values of a uint32 load as four striped half2 planes,
  matching the unpack order. (The same `0x6400 | n` trick is used for V in
  `quantized-kv-fused-sdp/tq-k3v4-decode-b70`.)
- **Specialize symmetric at compile time**: when a template instance is known symmetric, fix the
  zero-point pointer to null as a constant so the compiler drops the impossible branch. Math
  order and rounding points stay the same, and stand-alone kernels can still dispatch
  dynamically.
- **Group32 metadata is 4× the group128 metadata**: in case 2, a sub-group-wide read of an
  expert's scale/zero row plus shuffles to reuse it across lanes was added as an opt-in for the
  routed DOWN (no isolated number). Count metadata bytes in the roofline.
- AWQ in that model also kept dense / router / PLE in FP16 (not re-quantized), so its TPOT (13.43
  vs 9.19 ms SYM at 32K) mixes kernel quality with a larger byte count. Compare each format to
  its own byte roofline.

See `gemv-gguf-quant`'s buffer-layout table for the exact byte-level SOA
layout each format uses on Xe2 — that table is not repeated here.

**DPAS operand tile-shape is architecture/driver-constrained, not purely a
tuning choice.** A production Q4_0 DPAS GEMM specifically uses N=16 per DPAS
call (not N=8) with an explicit comment that "N=8 per DPAS is not a supported
XMX config in this driver/arch build" — i.e. some tile shapes are simply
unavailable on a given driver/arch combination, independent of what would be
theoretically optimal. Confirm a candidate DPAS tile shape actually
compiles/executes on the target before designing an optimization around it.

---

## 4. Bit-identity is a first-class design constraint, not an afterthought

When two kernels are meant to be numerically interchangeable (e.g. an SOA
rewrite of an AOS kernel, or a "candidate" swap-in replacement), do not assume
"same math" implies "same bits." Two concrete production incidents:

1. An SOA rewrite of two quant formats was bit-identical (0 diffs) to its AOS
   reference, while an SOA rewrite of two *other* formats in the very same
   commit differed by ~1e-6 purely from different compiler FMA scheduling
   between the AOS and SOA code shapes — and that tiny drift alone dropped an
   end-to-end speculative-decode accept rate from 97% to 75%. The formats that
   differed were gated off by default until fixed.
2. A "bit-identical" SOA clone was written to match the wrong reference
   kernel — it replicated the *scalar* dequant math when the actual hot-path
   kernel for that shape was a *different*, ESIMD SIMD-dot kernel with
   different partial-sum math. When multiple variants of the same op coexist
   in a codebase (a real risk for this workflow's own attempt-tree, where many
   nodes implement "the same" kernel differently), always confirm *which*
   node/kernel is actually the one being compared against before claiming
   bit-identity — "produces the same category of output" is not the same
   claim as "matches this specific reference bit-for-bit."

**The same incident, pinpointed to its actual file**: `esimd_dequant_matvec.cpp`
is the genuine production dispatch-path kernel referenced above — it contains
**two coexisting reduction-math styles**, not bit-identical to each other by
design:
- **Scalar rotating partial-sums** (older/AOS-parity style): 8 rotating
  `partial_sum` accumulators, used specifically to hide FMA latency by
  round-robining which accumulator each step's multiply-add targets, so no
  single accumulator's dependency chain stalls the pipeline.
- **Vector-accumulate** (newer, `_accum`/`vecacc`-suffixed variants): one
  persistent SIMD accumulator register plus a single final horizontal reduce
  at the end.

The in-code comments explicitly document these as NOT bit-identical by
design — for cross-device numerical determinism, not an oversight. This is
the concrete file behind incident 2 above: an earlier SOA-parity kernel was
validated against `dequant_matvec.cpp`'s **scalar** reference math when the
real hot path was this ESIMD file's genuinely different (rotating-partials)
reduction order. **When adding a new reduction-order variant to a GEMV/dot
kernel (for FMA-latency-hiding, vectorization, or any other reason), treat it
as a new numerically-distinct kernel requiring its own bit-identity
verification against the actual dispatch-path reference — never assume an
existing "reference" file is automatically the right bit-identity target
without confirming it's the one actually reached at runtime for this shape.**

---

## Cross-references

- [`references/exact-scale-folding.md`](references/exact-scale-folding.md) — Q4_K / Q5_K `sc·q`
  folded exactly into the f16 DPAS operand (f16 denormal nibble trick, 3-part bf16 min term),
  and why IQ4_XS has no exact f16 fold.
- [`references/q8_0-prefill-gemm-b70.md`](references/q8_0-prefill-gemm-b70.md) — dense Q8_0
  at prefill on B70.

- `gemv-gguf-quant` — the DRAM-roofline single-row GEMV case (host
  pre-shuffling, nibble unpacking mechanics) this skill builds on.
- `esimd-quantized-gemv`, `esimd-fp16-gemm` — non-quantized GEMV/GEMM DPAS tiling
  fundamentals.
- `cross-arch-hw-optimization-patterns` section 4 — the three SLM usage roles,
  including the weight-stationary cache role central to section 2 above.
- `moe-hybrid-decode-patterns` — the MoE-specific application of adaptive
  M-range dispatch and per-expert weight-stationary dequant.
- `sycl-persistent-decode-layer` / `kernel_basic_skills/sycl-simt-codegen` — INT4
  group128 GEMV written in plain SYCL SIMT (M=1 decode, B70): cold stages are
  bound by bytes in flight before the first wait, not by unpack instructions
  (MOVs 59→11 per 16 weights changed cold time by <1 µs); scale-load shape
  is a first-class cost (two `d16u32` scale loads/iter ≈ 10 µs on 4.2 MB).
