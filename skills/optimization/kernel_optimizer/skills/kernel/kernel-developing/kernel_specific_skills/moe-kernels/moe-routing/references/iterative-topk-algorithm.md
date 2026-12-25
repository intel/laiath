# Iterative Max-and-Mask TopK Algorithm

## Problem: PyTorch torch.topk Is Slow for E=160

`torch.topk(scores, k=16)` on E=160 experts uses RadixSort internally,
which is O(E log E) per token. At M=16384 tokens, this takes ~1.5ms — the single
most expensive operation in MoE routing, more than sigmoid and renormalization combined.

## Algorithm: Iterative Maximum Selection

Instead of sorting, find the top-16 values one at a time using SIMD max reduction:

```
For k = 0 to topk-1:
    1. Find global maximum across all E=160 scores
    2. Record its value and position
    3. Mask it out (set to -infinity)
    4. Repeat
```

### SIMD Layout: 5 Segments of 32

E=160 is divided into 5 × simd<float, 32> segments:
- `seg[0]`: experts 0-31
- `seg[1]`: experts 32-63
- `seg[2]`: experts 64-95
- `seg[3]`: experts 96-127
- `seg[4]`: experts 128-159

Each segment fits exactly in one SIMD register (32 × 4B = 128B).

### Finding Global Max: hmax32 Tree Reduction

```cpp
inline float hmax32(simd<float, 32> v) {
    simd<float, 16> a16 = max(v.select<16,1>(0), v.select<16,1>(16));  // 32→16
    simd<float, 8>  a8  = max(a16.select<8,1>(0), a16.select<8,1>(8));  // 16→8
    simd<float, 4>  a4  = max(a8.select<4,1>(0), a8.select<4,1>(4));    // 8→4
    simd<float, 2>  a2  = max(a4.select<2,1>(0), a4.select<2,1>(2));    // 4→2
    return max(a2[0], a2[1]);                                             // 2→1
}
```

5 operations per segment, 5 segments → 25 SIMD operations per topk round.
16 rounds → 400 SIMD operations total. At ~1ns per SIMD op → ~0.4us per token.

### Why hmax32 Instead of reduce<float>?

`reduce<float>(seg, maximum)` would work but generates less efficient ISA on Xe2.
The explicit tree reduction maps directly to SIMD `max` instructions without
intermediate memory spills.

### Lane Finding and Masking

```cpp
inline int find_and_mask32(simd<float, 32>& seg, float target) {
    for (int i = 0; i < 32; i++) {
        if (seg[i] == target) {
            seg[i] = -INFINITY;  // mask out for future rounds
            return i;
        }
    }
    return -1;
}
```

Linear scan over 32 elements. Could use `cmp + ctz` for O(1) lane finding,
but 32 scalar comparisons is fast enough for topk=16.

## Complexity Comparison

| Method | Per-token complexity | At M=16K |
|--------|---------------------|----------|
| RadixSort (torch.topk) | O(E log E) = O(160 × 7.3) | ~1.5ms |
| Partial sort (std::partial_sort) | O(E + k log k) | ~0.5ms (estimate) |
| Iterative max (this) | O(k × E/SIMD) = O(16 × 5) | **0.15ms** |

The SIMD parallelism (32-wide) turns O(k × E) into O(k × E/32) = O(k × 5).

## Design Choices

### Why Not SLM (Shared Local Memory)?
Each work-item processes one token independently. No cross-token communication needed.
E=160 fits entirely in 5 registers per work-item. SLM would add barrier overhead
for zero benefit.

### Why 5 × simd<float,32> Instead of simd<float,160>?
- `simd<float, 160>` is not a power of 2 — poor codegen, no efficient hmax
- 5 × 32 enables efficient per-segment hmax32 + 5-way comparison
- The 5-way `argmax(seg_max[5])` is just 4 scalar comparisons

### E=160 Specialization
The kernel is hardcoded for E=160. For other expert counts:
- E ≤ 32: 1 segment, trivial
- E ≤ 128: 4 segments
- E = 160: 5 segments (current)
- E ≤ 256: 8 segments
- E > 256: consider SLM cooperative approach

## Fused Operations

The kernel also fuses sigmoid and bias addition (before topk) and renormalization (after):
```
fused = sigmoid(logits) + bias → topk → renormalize
```

This eliminates 2 intermediate buffers (`sigmoid_output` and `biased_scores`)
and reduces global memory traffic from 4 passes to 1.
