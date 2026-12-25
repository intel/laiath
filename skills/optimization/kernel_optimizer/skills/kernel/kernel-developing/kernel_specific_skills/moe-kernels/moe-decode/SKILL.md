---
name: moe-decode
description: >
  MoE decode ESIMD GEMV kernel for W4A16 GPTQ INT4 on Intel Xe2 GPU.
  Memory-bandwidth-bound pipeline: up_gate_silu → down → gather.
  Achieves 370 GB/s (82% of 450 peak) at M=8 on BMG.
  Parent skill: moe-kernels.
---

# MoE Decode Kernel — W4A16 GEMV (ESIMD)

Memory-bound decode for small batch (M=1..8). Three separate kernel launches,
each heavily fused internally via dequant_dot pattern.

## Pipeline

```
For each of topk=16 active experts:
  input [M, K=2048]
    ├─ up_gate_silu:  W13[2*N, K] → gate[M,N] + up[M,N] → silu(gate)*up → intermediate[M,N]
    └─ down:          W2[K, N]    → intermediate[M,N] → partial_output[M,K]

gather: weighted sum across topk experts → output[M, K]
  output[m, k] = Σ(topk_weight[m,i] * expert_output[m,i,k])
```

## Core Pattern: dequant_dot Fusion

The key optimization — fuse INT4 dequantization with dot product, never materializing
the full FP16 weight vector. Saves ~2KB registers per call vs separate dequant+dot.

```cpp
template <int GS, int VL>
float dequant_dot(const uint8_t* w_ptr, const fp16* scale_ptr,
                  simd<float, VL> input_vec) {
    float acc = 0.0f;
    for (int k = 0; k < VL; k += GS) {
        simd<uint8_t, GS/2> packed = block_load<uint8_t, GS/2>(w_ptr + k/2);
        simd<float, GS/2> lo = convert<float>(packed & 0x0F) - 8.0f;
        simd<float, GS/2> hi = convert<float>(packed >> 4) - 8.0f;
        float scale = float(scale_ptr[k / GS]);
        // Interleave lo/hi back to GS elements, multiply by input, accumulate
        simd<float, GS> weight;
        weight.template select<GS/2, 2>(0) = lo * scale;  // even indices
        weight.template select<GS/2, 2>(1) = hi * scale;  // odd indices
        acc += reduce<float>(weight * input_vec.template select<GS, 1>(k));
    }
    return acc;
}
```

## ROWS Batching

Each thread computes ROWS output rows (UP=4, DOWN=8), sharing a single input load
across all ROWS dequant_dot calls. Reduces memory traffic by factor of ROWS.

```
Thread workload:
  Load input[VL] once                       ← 1 load
  For row in 0..ROWS-1:
    dequant_dot(weight[row], scale[row], input)  ← ROWS × weight loads
    → output[row] = accumulated dot product

Effective BW amplification: (1 + ROWS) loads instead of (2 × ROWS) loads
```

## Template Parameters

| Parameter | Value | Purpose |
|-----------|-------|---------|
| `IT` | bf16/fp16 | Input/output data type |
| `GS` | 128 | GPTQ group size |
| `VL` | 512 | Vector length per iteration (K-dim chunk) |
| `ROWS` | 4 (up), 8 (down) | Output rows per thread |

## Transposed vs Non-transposed Scales

| Variant | Scale layout | Load pattern | Use case |
|---------|-------------|--------------|----------|
| Default | `[E, 2*N, K/GS]` | `block_load` contiguous | Faster for GEMV |
| `_ts` | `[E, K/GS, 2*N]` | Strided scalar | For oneDNN compatibility |

Non-transposed is default and faster because K/GS dimension is contiguous → block_load.
Transposed requires strided scalar loads: `scale_ptr[i * scale_stride]`.

## Performance

| M | Time | GB/s | % of 450 peak | Notes |
|---|------|------|----------------|-------|
| 1 | 88us | 295 | 65.6% | Single token |
| 4 | 292us | 357 | 79.3% | Typical batch |
| 8 | 563us | 370 | 82.2% | Max decode batch |

BW calculation: `weight_bytes = E_active × (w13 + w2) = 16 × (2×512×2048/2 + 2048×512/2) / 1e9`
per expert-token pair, summed over M tokens.

## Known Gotchas

1. **`const simd<T,N>&` parameter**: `select()` fails — needs non-const lvalue.
   Fix: copy to local `simd<T,N>` variable first.

2. **`lsc_block_load` max 64 elements**: Can't load VL=512 in one call.
   Use loop with VL/2 uint8_t loads (256 bytes per call).

3. **Gather kernel correctness**: Must handle `topk_ids` that can point to any of 160
   experts. Weighted accumulation must zero-init output before gathering.

4. **Dependent-type `.template select<>`**: When type depends on template parameter,
   compiler parses `<` as comparison. Add `.template` keyword before `select<M,S>()`.

## Build

Standard GRF (common_ops extension). No doubleGRF needed.
```bash
source ~/intel/oneapi/setvars.sh --force
export TORCH_XPU_ARCH_LIST=bmg-g21
python setup_sycl.py install
```

## Assets

- [moe_decode.h](assets/moe_decode.h) — ESIMD kernel: dequant_dot, up_gate_silu, down, gather (451 lines)
- [moe_decode.sycl](assets/moe_decode.sycl) — ATen entry points: 3 kernel launches (353 lines)
- [test_moe_decode_esimd.py](assets/test_moe_decode_esimd.py) — ULT: 13 configs, cache busting, perf benchmark

## References

- [dequant-dot-fusion.md](references/dequant-dot-fusion.md) — Fused INT4 dequant + dot product: register savings, nibble interleaving
- [rows-batching.md](references/rows-batching.md) — Input load amortization across ROWS output rows: 2.5-3.3x BW savings

## ULT

`test_moe_decode_esimd.py`: 13 configs, 32-buffer cache busting, rel_rms < 0.01.

## Related Skills
- `esimd-quantized-gemv` — W4A16 SIMD dequant pattern (571 GB/s standalone), K-split strategy
- `intel-esimd-base` — Register budget, SIMD width, thread config
- `intel-gpu-hw-info` — BMG 450 GB/s peak, 20 Xe cores
