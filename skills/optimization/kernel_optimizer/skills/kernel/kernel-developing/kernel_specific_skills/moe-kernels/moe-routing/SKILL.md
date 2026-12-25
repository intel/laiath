---
name: moe-routing
description: >
  Fused sigmoid+topK+renormalize ESIMD kernel for MoE routing on Intel Xe2 GPU.
  Replaces 3 PyTorch ops with 1 fused kernel. E=160, topk=16.
  Iterative max-and-mask with hmax32 tree reduction. 10.3x speedup.
  Parent skill: moe-kernels.
---

# Fused Sigmoid+TopK Routing Kernel (ESIMD)

> Internal platform notes: see `an internal-only file`.

Single-pass fused kernel replacing `torch.sigmoid` + `torch.topk` + renormalize.
Specifically designed for MiniCPM5 (E=160, topk=16) but pattern generalizes.

## What It Fuses

```
BEFORE (3 kernel launches + 2 intermediate buffers):
  scores = sigmoid(logits)                    ← kernel 1: element-wise
  scores += e_score_correction_bias           ← kernel 2 (or fused with 1)
  topk_weights, topk_ids = topk(scores, k=16) ← kernel 3: RadixSort (~42ms at 16K!)
  topk_weights /= sum(topk_weights)           ← kernel 4: renormalize

AFTER (1 kernel launch, 0 intermediate buffers):
  fused_sigmoid_topk(logits, bias, out_weights, out_ids)  ← single ESIMD kernel
```

## Algorithm

### Stage 1: Load & Sigmoid (5 × simd<float, 32>)
```cpp
// E=160 experts loaded as 5 segments of 32
simd<float, 32> seg[5];
for (int s = 0; s < 5; s++) {
    simd<fp16, 32> raw = block_load<fp16, 32>(logits + token * E + s * 32);
    seg[s] = 1.0f / (1.0f + exp(-convert<float>(raw)));  // sigmoid
    if (has_bias) seg[s] += block_load<float, 32>(bias + s * 32);
}
```

### Stage 2: Iterative TopK (16 rounds)
```cpp
for (int k = 0; k < 16; k++) {
    // Find global max across all 5 segments
    float seg_max[5];
    for (int s = 0; s < 5; s++) seg_max[s] = hmax32(seg[s]);

    int best_seg = argmax(seg_max);  // which segment has global max
    float best_val = seg_max[best_seg];

    // Find and mask the winning lane within the segment
    int lane = find_and_mask32(seg[best_seg], best_val);  // sets to -inf

    topk_ids[k] = best_seg * 32 + lane;
    topk_weights[k] = best_val;
    weight_sum += best_val;
}
```

### Stage 3: Renormalize
```cpp
for (int k = 0; k < 16; k++)
    topk_weights[k] /= weight_sum;
```

## Key Functions

### hmax32 — Tree Reduction (32 → 1)
```cpp
inline float hmax32(simd<float, 32> v) {
    // Merge-based tree: compare + max at each level
    simd<float, 16> a16 = max(v.select<16,1>(0), v.select<16,1>(16));
    simd<float, 8>  a8  = max(a16.select<8,1>(0), a16.select<8,1>(8));
    simd<float, 4>  a4  = max(a8.select<4,1>(0), a8.select<4,1>(4));
    simd<float, 2>  a2  = max(a4.select<2,1>(0), a4.select<2,1>(2));
    return max(a2[0], a2[1]);
}
```

### find_and_mask32 — Lane Finder
```cpp
inline int find_and_mask32(simd<float, 32>& seg, float target) {
    for (int i = 0; i < 32; i++) {
        if (seg[i] == target) {
            seg[i] = -INFINITY;  // mask out for next round
            return i;
        }
    }
    return -1;  // should never reach
}
```

## Design Decisions

### Why Not SLM?
Each work-item processes one token independently. E=160 fits in 5 × 32 = 160 registers
(640 bytes as float32). No cross-token communication needed → no SLM, no barriers.

### Why Iterative Max (Not Partial Sort)?
- E=160 is small enough that 16 × 5-segment scan (80 hmax operations) is fast
- Avoids sorting infrastructure (RadixSort is what made torch.topk slow: ~42ms at 16K!)
- hmax32 is 5 SIMD operations → ~80 ops total for all 16 rounds
- No auxiliary buffers needed

### Why 5 × simd<float, 32> (Not 1 × simd<float, 160>)?
- simd<float, 160> is not a power-of-2 and has poor codegen
- 5 × 32 allows efficient hmax32 tree reduction per segment
- Switch statement on best_seg (5 branches) has negligible cost

### E=160 Specialization
Kernel is hardcoded for E=160, topk=16. For different expert counts:
- E ≤ 128: 4 segments of 32
- E ≤ 256: 8 segments of 32
- E > 256: consider SLM-based approach or multi-pass

## Performance

| M | PyTorch (ms) | ESIMD (ms) | Speedup |
|---|-------------|------------|---------|
| 1 | 0.08 | 0.01 | 8x |
| 64 | 0.14 | 0.02 | 7x |
| 512 | 0.22 | 0.03 | 7.3x |
| 4096 | 0.47 | 0.06 | 7.8x |
| 16384 | 1.50 | 0.15 | **10.3x** |

Bottleneck in PyTorch: `torch.topk` uses RadixSort → O(E log E) per token.
ESIMD: O(E × topk) per token but with SIMD parallelism → effectively O(topk × 5).

## Correctness

9/9 PASS with **exact match** (weight_diff=0.000000):
- M=1,4,8,64,512,4096,16384 with bias
- M=64,4096 without bias

## Integration

Used by `_esimd_routing()` in minicpm5_moe.py for both decode and prefill:
```python
def _esimd_routing(self, router_logits, num_tokens):
    if num_experts == 160 and topk == 16:
        _esimd_moe_sigmoid_topk(logits.half(), bias, out_weights, out_ids, 160, 16)
    else:
        # PyTorch fallback
```

## Build

Standard GRF (common_ops extension). No doubleGRF needed.

## Known Gotchas

1. **Sigmoid precision**: Uses float32 for `exp()` even though input is fp16.
   Converting to float32 first avoids fp16 exp overflow.

2. **Bias handling**: Empty bias tensor (numel=0) must be checked before indexing.
   Kernel checks `has_bias` flag from caller.

3. **find_and_mask32 linear search**: O(32) per call. Could be optimized with
   `cmp + ctz` but 32 iterations is fast enough for topk=16.

## Assets

- [moe_sigmoid_topk.h](assets/moe_sigmoid_topk.h) — ESIMD kernel: fused sigmoid+topk+renorm (140 lines)
- [moe_sigmoid_topk.sycl](assets/moe_sigmoid_topk.sycl) — ATen entry point (41 lines)
- [test_moe_sigmoid_topk.py](assets/test_moe_sigmoid_topk.py) — ULT: 9 configs, exact match, perf

## References

- [iterative-topk-algorithm.md](references/iterative-topk-algorithm.md) — hmax32 tree reduction, 5-segment layout, complexity analysis vs RadixSort

## ULT

`test_moe_sigmoid_topk.py`: correctness vs PyTorch reference + perf benchmark.

## Related Skills
- `intel-esimd-fuse` — Fusion principles, vectorized exp, reduce pitfalls
- `intel-esimd-topk` — TopK selection patterns, softmax+topk fusion
- `intel-esimd-base` — Register budget, SIMD width selection

> Path legend: `an internal-only file...` is the repository-root `embargo/` mirror of internal-only
> kernel_optimizer files: `embargo/` in the standalone repo, `embargo/skills/optimization/kernel_optimizer/`
> from the LAIATH repository root (workflow agents: the EMBARGO_DIR input). `<ko>/...` is the
> kernel_optimizer root. An open-source tree has no `embargo/`; such paths are then absent by design.
