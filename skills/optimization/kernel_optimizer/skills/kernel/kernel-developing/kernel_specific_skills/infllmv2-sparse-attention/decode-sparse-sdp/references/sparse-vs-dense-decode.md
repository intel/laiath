# Sparse vs Dense Decode Performance Comparison

## Memory Traffic Analysis

### Dense Decode
Traffic per query token per layer:
```
bytes = nkvh * kv_len * HD * 2 * 2
      = nkvh * kv_len * HD * 4   (K read + V read, 2 bytes each for bf16/fp16)
```
Grows **linearly** with kv_len. At kv_len=8192 with nkvh=8, HD=128:
```
8 * 8192 * 128 * 4 = 32 MB per layer
```

### Sparse Decode
Traffic per query token per layer:
```
bytes = nkvh * topk * sparse_block * HD * 2 * 2
      = 8 * 64 * 64 * 128 * 4 = 4 MB   (CONSTANT regardless of kv_len)
```
With topk=64, sparse_block=64: always reads exactly 4096 KV tokens worth of data.

Plus pattern computation overhead (~0.8ms for K pooling + topk selection).

## Bandwidth Efficiency Table

| Config | kv_len | Traffic | Measured BW | % of 456 GB/s peak | Latency |
|--------|--------|---------|-------------|---------------------|---------|
| Dense batch=1 | 8K | 32 MB | ~277 GB/s | 61% | ~0.12 ms |
| Dense batch=8 | 8K | 256 MB | ~277 GB/s | 61% | ~0.92 ms |
| Sparse batch=1 | any | 4 MB + pattern | ~94 GB/s | 21% | ~0.04 ms + 0.8 ms |
| Sparse batch=8 | any | 32 MB + pattern | ~200 GB/s | 44% | ~0.16 ms + 0.8 ms |

Notes:
- Sparse BW efficiency is lower because 4 MB is too small to saturate GDDR6 bandwidth
- Pattern overhead (K pooling + topk) dominates sparse decode latency at batch=1
- Batch=8 sparse amortizes pattern cost and improves BW utilization

## Crossover Analysis

When does sparse become faster than dense?

```
sparse_time = SDP_time + pattern_time
            = 4 MB / 94 GB/s + 0.8 ms
            = 0.043 ms + 0.8 ms
            = 0.843 ms

dense_time  = kv_bytes / 277 GB/s
            = (nkvh * kv_len * HD * 4) / 277 GB/s
```

Setting sparse_time = dense_time:
```
0.843 ms = (8 * kv_len * 128 * 4) / (277 * 10^9) * 10^3
0.843 ms = kv_len * 4096 / (277 * 10^6) ms
kv_len   = 0.843 * 277 * 10^6 / 4096
kv_len   ≈ 56,980 tokens (per KV head)
```

For GQA with 32Q/8KV (ratio=4), effective crossover at **~57K tokens**.

With optimized pattern (fused, no Python overhead), pattern_time could drop to ~0.1ms:
```
kv_len_optimized ≈ (0.043 + 0.1) * 277 * 10^6 / 4096 ≈ 9,670 tokens
```

Theoretical minimum crossover (pattern_time=0): **~229K tokens** (pure SDP kernel comparison).

## DENSE_LEN=8192 Threshold Rationale

InfLLMv2 uses dense attention for the first DENSE_LEN=8192 tokens, then switches to sparse. Reasons:

1. **Quality**: Short sequences have dense attention patterns; sparse selection has little to prune
2. **Memory**: At 8K tokens, dense decode traffic is 32 MB/layer -- still manageable
3. **Prefill benefit**: Dense prefill at 8K uses optimized DPAS kernel (~80 TFLOPS), no pattern overhead
4. **Conservative**: 8K is well below the crossover point, ensuring sparse never hurts performance
5. **init_blocks + local_blocks**: With init=2 + local=4, 6 blocks (384 tokens) are always dense anyway

## Paths to Improve Sparse Decode Performance

1. **Out-of-order queue**: Pipeline Phase1[i+1] with Phase2[i]. Benchmarks show 2x improvement (94 -> 199 GB/s at batch=1). Requires careful dependency management in vLLM.

2. **Fused pattern + SDP**: Eliminate Python K-extraction loop. Single kernel: read K cache -> pool -> topk -> sparse SDP. Saves ~0.8ms pattern overhead.

3. **Batch aggregation**: Group multiple sequences' sparse blocks into one large SDP launch. Improves GPU utilization and BW efficiency.

4. **L3-friendly block ordering**: Sort selected sparse blocks by physical block ID to maximize L3 cache hits. Adjacent blocks in physical memory share cache lines.

5. **Incremental K pooling**: Cache pooled K values, only update 1-2 blocks per decode step instead of full recompute. Reduces pattern overhead from O(kv_len) to O(1).

6. **Larger sparse_block**: 128 instead of 64 doubles traffic but improves BW efficiency due to larger transfers. Trade-off with quality.
