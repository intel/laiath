# ROWS Batching: Amortizing Input Loads Across Output Rows

## Problem: Input Load Dominates Small-Batch GEMV

In MoE decode (M=1..8), each expert processes few tokens. For a single token (M=1),
the decode GEMV computes `output[n] = dot(weight[n,:], input[:])` for each output row n.

Without batching, each output row independently loads the input vector:
```
Row 0: load input[VL=512] → dequant_dot(weight[0], input) → output[0]
Row 1: load input[VL=512] → dequant_dot(weight[1], input) → output[1]
...
Row N: load input[VL=512] → dequant_dot(weight[N], input) → output[N]
```
Total loads: N × (input + weight) = N × (1KB + 256B) = N × 1.25KB

## Solution: ROWS Parameter

Load input once, reuse across ROWS consecutive output rows:
```cpp
// Thread processes ROWS output rows
simd<float, VL> input = block_load<float, VL>(input_ptr);  // 1 load

for (int r = 0; r < ROWS; r++) {
    output[base_row + r] = dequant_dot<GS, VL>(
        weight_ptr + (base_row + r) * K/2,
        scale_ptr + (base_row + r) * (K/GS),
        input);  // reused
}
```

Total loads: 1 × input + ROWS × weight = 1KB + ROWS × 256B

## Configuration

| Kernel | ROWS | Why |
|--------|------|-----|
| `up_gate_silu` | 4 | 2*N=1024 rows, need enough parallelism across WGs |
| `down` | 8 | K=2048 rows, can afford more rows per thread |

The difference is driven by output dimension size and register budget:
- UP has 2*N=1024 output cols → 1024/4 = 256 threads needed
- DOWN has K=2048 output cols → 2048/8 = 256 threads needed

## Bandwidth Savings

For UP kernel (VL=512, ROWS=4):
- Without batching: 4 input loads + 4 weight loads = 4×1KB + 4×256B = 5KB
- With ROWS=4: 1 input load + 4 weight loads = 1KB + 4×256B = 2KB
- Savings: **2.5x less memory traffic**

For DOWN kernel (VL=512, ROWS=8):
- Without: 8×1KB + 8×256B = 10KB
- With ROWS=8: 1KB + 8×256B = 3KB
- Savings: **3.3x less memory traffic**

## Interaction with dequant_dot Fusion

ROWS batching and dequant_dot fusion are complementary:
1. **dequant_dot** reduces register pressure per row (no full weight materialization)
2. **ROWS** reduces memory traffic (shared input load)

Together they enable the decode kernel to reach 370 GB/s (82% of 450 GB/s peak)
at M=8, which would be impossible with either optimization alone.

## Thread Count Calculation

```
Total threads = ceil(output_dim / ROWS) × num_active_experts × M
```

For UP kernel: `ceil(1024/4) × 16 × M = 256 × 16 × M = 4096 × M`
For DOWN kernel: `ceil(2048/8) × 16 × M = 256 × 16 × M = 4096 × M`
