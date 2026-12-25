---
name: moe-prefill
description: >
  MoE prefill ESIMD kernel for W4A16 GPTQ INT4 on Intel Xe2 GPU.
  Compute-bound pipeline: CPU routing → gather → GGEMV (≤64 tok) or oneDNN (>64 tok) → accumulate.
  Dual-path design: GGEMV uses DPAS 8x8 with doubleGRF, oneDNN uses W4A16 matmul primitive cache.
  Reported 136 TFLOPS at M=8192 (host wall time) is superseded and not credible as a hardware number; see moe-kernels section 2. Parent skill: moe-kernels.
---

# MoE Prefill Kernel — GGEMV + oneDNN (ESIMD)

> **Scope (read first).** This design fits few experts, GPTQ INT4 weights, and a pipeline where
> host-side routing is allowed. For **GGUF mixed-format MoE prefill with many experts (≥ 128) and
> top-k ≥ 8** (e.g. Qwen4-35B-A3B: 256 experts, top-8, Q4_K / IQ4_XS / Q5_K / Q6_K per layer) it is
> the slow path: on the Q5_K / Q6_K layers, host bucketing plus per-expert dispatch was ~11k launches
> and 149 ms per 4K prefill
> on B70; a grouped XMX kernel saved 143 ms. Use
> [`moe-kernels/moe-prefill-gguf-grouped/`](../moe-prefill-gguf-grouped/SKILL.md) for that case. Kept, not deleted, for its own scope.

Compute-bound prefill for M=64..8192. Dispatches each expert's tokens to either
GGEMV (doubleGRF DPAS, ≤64 tokens) or oneDNN W4A16 matmul (>64 tokens).

## Pipeline

```
CPU Routing (host-side):
  topk_ids [M, topk] → count tokens per expert → prefix sum → scatter indices
  → chunks[num_chunks, 3] = {expert_id, start_pos, num_tokens}

GPU Compute (per chunk):
  gather_states: hidden[M, K] → expert_states[num_tokens, K]  (via scatter index)

  if num_tokens ≤ 64:
    GGEMV (doubleGRF DPAS):
      expert_states × W13[2N, K] → gate_up[num_tokens, 2N]
      SiLU(gate) * up → intermediate[num_tokens, N]
      intermediate × W2[K, N] → expert_output[num_tokens, K]
  else:
    oneDNN W4A16 matmul (pre-cached primitives):
      Same math, different execution path

  accumulate: expert_output[num_tokens, K] → output[M, K]  (weighted by topk_weights)
```

## GGEMV Architecture (doubleGRF)

### Tiling Configuration
| Parameter | Value | Purpose |
|-----------|-------|---------|
| N | 32 | Output columns per work-item |
| MS | 4 | M-dimension tiles (4 × 16 = 64 max tokens) |
| NS | 4 | N-dimension tiles (4 × 8 = 32 output cols) |
| BS | 128 | K-dimension block size (matches group_size) |
| MAX_M | 64 | Maximum tokens per GGEMV launch |
| DPAS | 8×8 | XMX systolic array config |

### GRF Budget (doubleGRF: 256 GRF max)
| Component | GRF | Notes |
|-----------|-----|-------|
| Accumulators (MS×NS×128 floats) | 128 | 2048 float32 values |
| B tiles (input) | 32 | 4 × 256-element simd<fp16> |
| Scales + temp | 24 | Per-group scale loads |
| **Total** | **184** | 72 GRF headroom |

### DPAS Usage
```cpp
// A = input tile [16 tokens × 16 width] → 256 fp16 elements
// W = weight tile [16 × 8] packed → 128 fp16 elements (from INT4 dequant)
// acc += A × W → [16 tokens × 8 output cols] = 128 float32
acc = dpas<8, 8, float, float, fp16, fp16>(acc, b_tile_256, w_tile_128);
```

### 2D Weight Loads
```cpp
// Load 8×32 packed uint8 = 256 nibbles = 128 INT4 weights
auto w_raw = lsc_load_2d<uint8_t, 8, 32, ...>(w_surface_desc);
// Dequant to fp16: extract lo/hi nibbles, apply per-group scale
```

### Scale Access Pattern (Strided Gather)
GGEMV scales are non-transposed `[E, 2*N, K/GS]`. Access pattern uses stride:
```cpp
simd<uint32_t, N> scl_byte_off = simd<uint32_t, N>(0, 1, ..., N-1)
                                   * (nblocks * sizeof(fp16));
auto scales = gather<fp16, N>(scale_base + block_idx, scl_byte_off);
```

## oneDNN W4A16 Integration

### OneDNNShapeCache (Lazy Primitive Pool)
```cpp
class OneDNNShapeCache {
    // Pre-create primitives for M=1..init_max_m (indexed by M-1)
    std::vector<dnnl::matmul> cached_primitives_;
    // On-demand for M > init_max_m
    std::unordered_map<int, dnnl::matmul> overflow_cache_;

    dnnl::matmul& get(int M) {
        if (M <= init_max_m_) return cached_primitives_[M - 1];
        auto it = overflow_cache_.find(M);
        if (it != overflow_cache_.end()) return it->second;
        return overflow_cache_[M] = create_primitive(M);  // JIT compile
    }
};
```

### Scales Configuration
```cpp
// K-grouped + per-N quantization
matmul_attr.set_scales(DNNL_ARG_WEIGHTS,
    /* mask= */ (1 << 0) | (1 << 1),  // = 3
    /* groups= */ {group_size_, 1});
matmul_attr.set_zero_points(DNNL_ARG_WEIGHTS,
    /* mask= */ 3, /* groups= */ {group_size_, 1}, dnnl::memory::data_type::u4);
```

### Critical Gotcha: malloc_shared
```cpp
// WRONG: device malloc → DEVICE_LOST when oneDNN reads from host
auto zp_buf = sycl::malloc_device<uint8_t>(size, queue);

// CORRECT: shared malloc → accessible from both host and device
auto zp_buf = sycl::malloc_shared<uint8_t>(size, queue);
```

## Dual Scale Layout

| Path | Layout | Shape | Reason |
|------|--------|-------|--------|
| GGEMV | non-transposed | `[E, 2*N, K/GS]` | Strided gather along K/GS dim |
| oneDNN | transposed | `[E, K/GS, 2*N]` | `set_scales(mask=3, groups={GS,1})` convention |

Both stored in model; transposed created lazily by `_ensure_transposed_scales()`.

## CPU Routing (Replaces ESIMD gather_tokens)

Original ESIMD gather_tokens used SLM atomics but required total_seqlen ≥ 2048.
Replaced with CPU routing that works for any M:

```python
# In moe_prefill.sycl, called before GPU kernels:
for each token m, for each slot s in topk:
    expert_id = topk_ids[m][s]
    expert_counts[expert_id]++
prefix_sum(expert_counts) → expert_offsets
for each token, scatter to expert_offsets[expert_id]++
→ chunks[] = {expert_id, start, count} for each active expert
```

## Performance

| M | Time | TFLOPS | Dominant path |
|---|------|--------|---------------|
| 512 | 3.03ms | 17T | GGEMV (most experts ≤64 tokens) |
| 4096 | 3.31ms | 125T | Mixed (some experts >64) |
| 8192 | 6.06ms | 136T (host wall time; superseded, not credible) | oneDNN (most experts >64) |

FLOPs per MoE layer: `M × topk × (2×K×2N + 2×N×K)` = `M × 16 × 6,291,456`

## Build

Two extensions:
- `moe_prefill.sycl` → common_ops (standard GRF)
- `moe_prefill_lgrf.sycl` → common_ops_lgrf (**doubleGRF required**)

```bash
# doubleGRF in BOTH compile AND device-link steps (critical!)
# Handled by setup_sycl.py + esimd_build_extention.py
python setup_sycl.py install
```

## Known Gotchas

1. **Dependent-type `.template select<>`**: In GGEMV, `simd<dependent_type, N>.select<M,S>() = val`
   fails. Fix: add `.template` before `select<`.

2. **oneDNN JIT cold-start**: First call with new M value triggers JIT compilation (~500ms).
   Warmup with representative M values before benchmarking.

3. **CPU routing overhead**: ~0.1ms for M=8192, negligible vs GPU compute.
   But adds host-device sync point (GPU must wait for routing result).

4. **GGEMV token limit**: MAX_M=64 is hardcoded in tiling config. Exceeding causes
   out-of-bounds access in accumulator arrays.

## Assets

- [moe_prefill.h](assets/moe_prefill.h) — CPU routing, gather, oneDNN cache, accumulate (336 lines)
- [moe_prefill_lgrf.h](assets/moe_prefill_lgrf.h) — GGEMV DPAS kernel, doubleGRF (282 lines)
- [moe_prefill.sycl](assets/moe_prefill.sycl) — Master dispatch entry, oneDNN path (201 lines)
- [moe_prefill_lgrf.sycl](assets/moe_prefill_lgrf.sycl) — GGEMV ATen entry (62 lines)
- [test_moe_prefill_esimd.py](assets/test_moe_prefill_esimd.py) — ULT: correctness + perf benchmark

## References

- [ggemv-dpas-tiling.md](references/ggemv-dpas-tiling.md) — DPAS 8x8 tiling, GRF budget (184/256), 2D weight loads, scale gather
- [onednn-cache-design.md](references/onednn-cache-design.md) — OneDNNShapeCache: JIT avoidance, malloc_shared gotcha, warmup
- [dual-scale-layouts.md](references/dual-scale-layouts.md) — Non-transposed (GGEMV) vs transposed (oneDNN) scale layouts

## ULT

`test_moe_prefill_esimd.py`: M=512,4096,8192, rel_rms < 0.01, perf benchmark with TFLOPS.

## Related Skills
- `esimd-fp16-gemm` — DPAS tiling, 2D loads, payload CSE optimization
- `dpas-operand-patterns` — DPAS operand load patterns (Usage 1 vs 2)
- `onednn-fp8-gemm` — oneDNN matmul API, scales mask, primitive creation
- `kernel_xpu_integration_linux` — doubleGRF build, two-extension architecture
- `intel-gpu-hw-info` — BMG 96 TFLOPS FP16, compute roofline
