# INT4 small-M projections in SYCL

Code: `csrc/qwen38/int4_small_m.cpp:52-140, 251-262`, `gdn_sycl_projection.cpp:58-150`,
`moe_sycl_block.h:86`, `csrc/xpu/grouped_gemm/xe_2/grouped_gemm_xe2_interface.hpp:363-372` (all copied in [`../../sycl-persistent-decode-layer/assets/source/`](../../sycl-persistent-decode-layer/assets/source/README.md)).

## 1. DPAS path: build VNNI B fragments in registers

Each lane owns one nibble parity and two columns (lane/2 and lane/2+8), computes `(q − 8) * d`, rounds to
half and feeds DPAS. Because B is rounded to FP16 before the MMA, results differ from the FMA path — the
kernel is used only for dedicated shapes (BA48/96 projections, K5120) where that was validated.
Capability gate: `architecture == intel_gpu_bmg_g31` (thread_local cached) + in-order queue.

## 2. FMA path reproduces the ESIMD order

Dequant `q*s + (−8*s)`; 4 accumulators across 64 even/odd pairs; pairwise `shift_group_left` reduction.
Router: fixed 4 accumulators, FMA over the 20 scale groups in order regardless of vector width.

## 3. Fusing norm into the INT4 projection

Keep each TP configuration's historical boundary: TP8 stored normed values as FP16 before projecting, TP4
kept FP32 in SLM — `std::conditional_t<Heads == 6, half, float>`. See
`kernel_basic_skills/sycl-simt-codegen/references/fp16-rounding-boundaries.md`.

## 4. Grouped GEMM tile policy for compact MoE prefill

For FP16 / signed-S4, E512, K2560, N160 or 320, group128, no bias, routed rows ≤ 81920: use a 32×64 tile
instead of the generic 128×256 (which padded N320 to 512 and made M tiles too large). TP4 3381 → 1847 µs,
TP8 1732 → 1103 µs (large prefill).

## 5. Persistent-kernel INT4 lessons

Bytes in flight, scale-load shape and unpack MOV counts for SIMT INT4 GEMV at M=1:
`sycl-persistent-decode-layer/references/int4-gemv-phases.md`.
