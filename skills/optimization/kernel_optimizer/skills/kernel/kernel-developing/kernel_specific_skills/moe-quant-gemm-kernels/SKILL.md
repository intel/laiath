---
name: moe-quant-gemm-kernels
description: >
  Master skill for MoE (Mixture-of-Experts) and dense GEMM kernels with quantized
  weights on Intel Xe2 (Battlemage/BMG) GPUs. Covers three MoE implementation
  variants (A: ESIMD-GGEMV + per-expert oneDNN, B: XeTLA-style persistent GEMM,
  C: oneDNN experimental grouped-matmul) for six weight formats: int4 symmetric
  with group size 128 (vLLM-GPTQ), GGML Q4_0, Q4_K, Q5_K, Q6_K, Q8_0, all with
  group size 32 where applicable. Also covers equivalent dense GEMM patterns
  (shuffle+oneDNN for int4/Q4_0, dequant-to-fp16+oneDNN fp16×fp16 for K-quants,
  native oneDNN for Q8_0). Trigger for: "MoE grouped GEMM", "oneDNN grouped
  matmul", "DNNL_ARG_HINT_MAX_GROUP_SIZE", "K-quant MoE", "Q4_K Q5_K Q6_K Q8_0
  on Intel GPU", "nibble repack", "Q4_0 layout", "expert-level matmul",
  "per-expert weight dispatch", "BMG doubleGRF DPAS", or any question about
  which MoE GEMM strategy fits a particular M or quantization format.
---

# MoE + Dense Quant GEMM Kernels on Intel Xe2 (BMG)

> **Scope (read first).** Variant A (and the per-expert dispatch of variant C) fits few experts, GPTQ INT4 weights, and a pipeline where
> host-side routing is allowed. For **GGUF mixed-format MoE prefill with many experts (≥ 128) and
> top-k ≥ 8** (e.g. Qwen4-35B-A3B: 256 experts, top-8, Q4_K / IQ4_XS / Q5_K / Q6_K per layer) it is
> the slow path: on the Q5_K / Q6_K layers, host bucketing plus per-expert dispatch was ~11k launches
> and 149 ms per 4K prefill
> on B70; a grouped XMX kernel saved 143 ms. Use
> [`moe-kernels/moe-prefill-gguf-grouped/`](../moe-kernels/moe-prefill-gguf-grouped/SKILL.md) for that case. Kept, not deleted, for its own scope.

Unified reference for three MoE forward-pass implementations and their dense
GEMM counterparts, across the full W4/W5/W6/W8 + activation-fp16 quantization
spectrum. All kernels target BMG doubleGRF with the DPAS 16×8 tile.

## Pipeline

```
MoE forward (per layer):
  logits → topK → scatter → up_gate GEMM → silu·mul → down GEMM → gather
```

Three variants implement the two GEMMs differently; all share topK, scatter,
silu·mul, gather (in `assets/moe_common_gguf.h`).

## Dimensions used throughout

| Param | Value |
|---|---|
| `num_experts` (E) | 256 |
| `top_k` | 8 |
| `hidden` (K) | 2048 |
| `intermediate` (N) | 512 |
| `activation` / `scale` | fp16 |
| `group_size` (GS) | 128 for int4_gs128, 32 for all others |
| `routing` | plain top-K + softmax renorm |

Generalizes unchanged to other E/K/N.

## Supported weight formats

| Format | Storage (per expert, shape `[R, …]`) | Dequant formula |
|---|---|---|
| `int4_gs128` | `ql[R, K/2]` u4 interleaved, `scale[R, K/GS]` fp16 | `(nib − 8) · scale` |
| `q40_gs32` | `ql[R, K/2]` u8 in GGML-Q4_0 layout, `scale[R, K/GS]` fp16 | `(nib − 8) · scale` |
| `Q4_K` | `ql[R, K/2]` u8 nibble, `scale[R, K/GS]` fp16, `min[R, K/GS]` fp16 | `scale · nib − min` |
| `Q5_K` | `ql`, `qh[R, K/8]` u8 pre-shuffled 1-bit planes, `scale`, `min` | `scale · (nib \| qhbit<<4) − min` |
| `Q6_K` | `ql`, `qh[R, K/4]` u8 pre-shuffled 2-bit fields, `scale` (no min — symmetric) | `scale · ((nib \| qh2bit<<4) − 32)`  (signed int8 [-32, 31]) |
| `Q8_0` | `qs[R, K]` signed int8, `scale[R, K/GS]` fp16 | `scale · int8` |

**Q4_0 nibble layout**: each 32-elem group = 16 bytes, byte k.lo = elem[k],
byte k.hi = elem[k+16]. Different from the oneDNN u4 interleaved layout
(byte j.lo = elem[2j], byte j.hi = elem[2j+1]) → needs a repack kernel.

**K-quants** (Q4_K/Q5_K/Q6_K) assume the SOA pre-packed layout from the
`gemv-gguf-quant` skill: fp16 scale/min pre-computed on host (not 6-bit
packed), qh pre-shuffled so bit-planes / 2-bit fields are stride-1.

## The three MoE variants

| Variant | GEMM strategy | Per GEMM dispatches per layer | Best at |
|---|---|---|---|
| **A** | `nt ≤ 64`: ESIMD GGEMV (DPAS 8×8, doubleGRF). `nt > 64`: per-expert cached oneDNN matmul with K-grouped scale | up to 2 × NUM_EXPERTS | Small M (GGEMV wins), very large M (cached oneDNN amortizes) |
| **B** | Single persistent ESIMD kernel iterating all experts via cumsum + ballot + atomic work-stealing; inner tile is DPAS 16×8 with format-specific dequant in registers | 2 total (one per GEMM) | Dense small M (no scalar qh loops) |
| **C** | Single oneDNN grouped-matmul per GEMM (experimental in 3.12): `memory::desc::grouped(...)` for src/dst with variable M, dense `[E, K, N]` weights | 2 total | With `HINT_MAX_GROUP_SIZE`: mid M (2K-16K) for K-quants and Q8_0 |

### Variant C — critical caveat

`DNNL_ARG_HINT_MAX_GROUP_SIZE` is documented as optional but it is **mandatory
for competitive performance**. Omitting it costs 1.5–2.6× wall time at M≥2048
on oneDNN 3.12. See `references/grouped-matmul-hint.md`.

```cpp
auto hint_md  = memory::desc::host_scalar(memory::data_type::s32);
auto hint_mem = memory(hint_md, max_tokens_per_expert_this_iter);
args[DNNL_ARG_HINT_MAX_GROUP_SIZE] = hint_mem;
```

`max_tokens_per_expert` is the **max value** in the per-expert token counter
for the current iteration, NOT `num_experts` and NOT an arbitrary upper bound.
It must be ≥ the actual max (too small → wrong results per docs); a loose
upper bound works but tighter is faster.

## Weight handoff matrix (A and C)

oneDNN u4 accepts only the **interleaved nibble layout**. Q4_0 and K-quants
must be converted on-the-fly each iteration:

| Format | oneDNN weight dtype | Convert kernel | Scale handling |
|---|---|---|---|
| int4_gs128 | `u4` (native) | — | K-grouped scale, mask=`(1<<0)\|(1<<1)\|(1<<2)`, groups `{1,128,1}` |
| q40_gs32 | `u4` (after repack) | `convert_q40_repack` (nibble rearrange) | K-grouped scale, groups `{1,32,1}` |
| Q4_K | `f16` | `convert_q4k_to_fp16` (full dequant) | none (baked into fp16) |
| Q5_K | `f16` | `convert_q5k_to_fp16` | none |
| Q6_K | `s8` ((ql \| qh<<4) − 32, signed) | `convert_q6k_to_s8` | K-grouped scale, groups `{1,32,1}` — EXACT, no approximation |
| Q8_0 | `s8` (native) | — | K-grouped scale, groups `{1,32,1}` |

All converters are **single-launch** SIMD kernels. Fatal performance mistake:
per-expert convert loop (up to 2·E launches per iter). Use one launch per
tensor covering all E·R rows. Q4_K converter achieves ~50 GB/s at VL=512,
GPTH=32 (groups/thread).

## Performance summary (BMG doubleGRF, 100 iter, total_ms at M=8192)

| Format | A | B | C (with hint) |
|---|---:|---:|---:|
| int4_gs128 | 14.5 (28 TF) | 13.3 (31 TF) | **7.9 (52 TF)** |
| q40_gs32   | 21.2 (19 TF) | 13.3 (31 TF) | 13.7 (30 TF) |
| Q4_K       | 19.0 (22 TF) | 15.4 (27 TF) | **15.3 (27 TF)** |
| Q5_K       | 19.5 (21 TF) | 97.2 (4 TF)* | **15.7 (26 TF)** |
| Q6_K       | 21.4 (19 TF) | 99.4 (4 TF)* | **19.6 (21 TF)** |
| Q8_0       | 14.6 (28 TF) | 13.3 (31 TF) | **12.1 (34 TF)** |

\*B's Q5_K/Q6_K inner loop uses scalar qh bit-extract — a known optimization
opportunity (SIMD it with the pre-shuffled stride-1 layout).

Full table (all M = 200..65536) in `references/full-perf-table.md`.

## Dense GEMM counterparts

For non-MoE workloads (one matmul on one tensor), the same three strategies
simplify:

| Format | Recommended approach | Why |
|---|---|---|
| int4_gs128, q40_gs32 | oneDNN matmul with `set_scales(DNNL_ARG_WEIGHTS, mask=3, groups={GS,1}, f16)`; set `zero_points` to symmetric 8 for int4_gs128. Q4_0 needs `convert_q40_repack` first. | Direct u4 support |
| Q4_K, Q5_K | `convert_q*k_to_fp16` into fp16 scratch, then oneDNN fp16×fp16 | oneDNN can't model the `min` term; scale+min baked into fp16 |
| Q6_K | `convert_q6k_to_s8` into s8 scratch ((ql\|qh<<4)−32), oneDNN fp16×s8 with K-grouped scale (EXACT; Q6_K has no min) | signed int8 matches GGML's symmetric q∈[-32,31] |
| Q8_0 | Direct oneDNN fp16×s8 with K-grouped scale | Native |

Dense code drops the topK/scatter/silu/gather surrounding the GEMM but
otherwise reuses the same converters and oneDNN config. Single-primitive
cached on `(M, K, N)`. See `assets/dense/dense_quant_gemm.cpp`.

## Directory layout

```
moe-quant-gemm-kernels/
├── SKILL.md                     ← this file
├── assets/
│   ├── moe_common_gguf.h        ← shared kernels, converters, CPU ref
│   ├── moe_onednn_gguf_ult.cpp  ← Variant A (per-expert oneDNN + GGEMV)
│   ├── moe_xetla_gguf_ult.cpp   ← Variant B (persistent XeTLA-style)
│   ├── moe_onednn_group_ult.cpp ← Variant C (grouped matmul w/ hint)
│   ├── moe_common_q40.h         ← Q4_0-only variant (GS=32)
│   ├── moe_common.h             ← int4 GS=128 variant (GPTQ-style)
│   └── dense/
│       └── dense_quant_gemm.cpp ← dense GEMM reference impl for all 6 fmts
└── references/
    ├── variant-a-dispatch.md    ← A: GGEMV vs per-expert oneDNN decision
    ├── variant-b-persistent.md  ← B: XeTLA-style scheduler + DPAS tile
    ├── variant-c-grouped.md     ← C: oneDNN grouped-matmul API + hint
    ├── grouped-matmul-hint.md   ← DNNL_ARG_HINT_MAX_GROUP_SIZE deep dive
    ├── weight-convert-kernels.md ← fused SIMD converters per format
    ├── full-perf-table.md       ← all M × all formats × all variants
    └── build.md                 ← local oneDNN build w/ grouped memory
```

## Build

All sources build with the standard sycl-esimd-build recipe:

```bash
icpx -std=c++20 -fsycl -fsycl-targets=spir64_gen \
     -Xs "-device bmg -options \"-doubleGRF -cl-intel-256-GRF-per-thread\"" \
     -O3 -w -o <out>.exe <src>.cpp [-ldnnl]
```

Variant C additionally requires a local oneDNN built with
`DNNL_EXPERIMENTAL_GROUPED_MEMORY=ON`. See `references/build.md`.

## When to use each variant

1. **Targeting one M range, one format**: write the thinnest variant that
   fits. For mid M ≤ 8K, variant B is simplest (no oneDNN dep).
2. **Need to support a wide M range in one binary**: variant A with the
   ESIMD GGEMV ≤64 tokens / oneDNN >64 tokens split is the most universal.
3. **Format is Q8_0 or Q5_K/Q6_K, mid M**: variant C with hint is the fastest
   option today and has the simplest code (one execute() per GEMM).
4. **All three variants are now EXACT for all six formats.** Q4_K and Q5_K go
   through a full dequant-to-fp16 scratch path (baking in both `scale` and
   `min`). Q6_K is symmetric in GGML (no min) and lowers cleanly to signed
   int8 via `(ql|qh<<4) − 32`, which oneDNN consumes with a K-grouped fp16
   scale. No approximations. See `references/correctness-verification.md`.

### Dequant-to-scratch + oneDNN: when it pays, and the no-persistent-copy rule

The dequant-to-scratch path writes the dequantized weights once per call and
reads them back in the GEMM. It pays only when the GEMM reuses each weight
over enough rows. Quick check per weight matrix:

    extra_bytes  = K * N * (2 [write bf16/fp16] + 2 [read back])
    gemm_time    = 2 * M_rows * K * N / XMX_peak_at_measured_clock
    pays_off  if extra_bytes / BW  <<  gemm_time        (rule of thumb: < 20%)

- **Dense prefill GEMM** (M = chunk length, thousands of rows): it pays.
  Measured on Xe3 PTL 12XE, 4096-token chunk, Q4_K/Q6_K attention and
  shared-expert projections: dequant into a reused bf16 staging scratch +
  oneDNN was the largest single prefill win of the whole effort, with no
  persistent weight copy.
- **MoE experts at the same chunk**: it does not. 160 experts, top-16, 4096
  tokens -> ~410 rows per expert on average; the dequantized write is
  ~1 GB per layer per chunk, comparable to the GEMM time itself. The fused
  in-register Q3_K dequant + DPAS kernel (variant B style) stayed faster, so
  a hybrid (oneDNN for hot experts, fused kernel for the tail) only makes
  sense where the per-expert M is far above the average -- check the real
  routing distribution, not the mean, before building it.
- **Never keep the dequantized weights alive across calls** (a persistent
  bf16/fp16 copy of quantized weights). It hides the dequant cost in a
  benchmark but multiplies the weight memory (Q3_K -> bf16 is ~5x) and is
  not an acceptable deployment trade. "Cached" in variant A means the oneDNN
  primitive and its scratch, not a resident dequantized weight tensor.
- Grade both paths at the **measured** clock (`skills/roofline/SKILL.md`,
  "Locked vs measured clock"): an XMX-heavy path clocks lower than an
  XVE-heavy one under the same power cap on a power-limited GPU.

## Related skills

| Skill | Relevance |
|---|---|
| `moe-kernels` | Original GPTQ W4A16 MoE decode/prefill; this skill generalises to K-quants |
| `gemv-gguf-quant` | Dense GEMV SOA pre-packing for Q4_K/Q5_K/Q6_K/Q8_0 (same data layout) |
| `onednn-fp8-gemm` | oneDNN matmul API patterns: `set_scales`, `set_zero_points`, K-grouped quant |
| `dpas-operand-patterns` | DPAS operand loads used in variants A and B inner tiles |
| `esimd-fp16-gemm` | Baseline DPAS tiling that B's persistent kernel extends |
| `sycl-esimd-build` | Build flags + doubleGRF requirements |
| `intel-gpu-hw-info` | BMG peak: 96 TFLOPS FP16, ~450 GB/s DRAM, 20 Xe cores |
