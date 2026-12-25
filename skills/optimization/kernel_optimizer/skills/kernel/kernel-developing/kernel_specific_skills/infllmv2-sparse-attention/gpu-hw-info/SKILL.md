---
name: infllmv2-gpu-hw-info
description: >
  Intel GPU hardware specifications relevant to InfLLMv2 sparse attention kernels.
  Covers Xe2 (Battlemage/BMG, Lunar Lake/LNL) and Xe3 (Panther Lake/PTL, PTLH)
  platforms with focus on parameters that affect sparse attention performance:
  memory bandwidth, XMX/DPAS throughput, GRF sizes, SLM limits, L3 cache,
  and thread configurations. Includes roofline analysis for sparse vs dense attention.
  Use when sizing kernels, choosing tile dimensions, or performing roofline analysis.
  Trigger for: "BMG specs for attention", "Xe2 bandwidth", "sparse attention roofline",
  "thread config sparse", "SLM size for bitmap". See intel-gpu-hw-info for full specs.
---

# Intel GPU Hardware for InfLLMv2 Sparse Attention

Hardware parameters critical to sparse attention kernel design on Xe2 and Xe3.

## Platform Overview

| Parameter | BMG (Xe2 dGPU) | LNL (Xe2 iGPU) | PTL (Xe3 iGPU) | PTLH (Xe3 iGPU) |
|-----------|----------------|-----------------|-----------------|-------------------|
| XE Cores | 20 | 8 | 12 | 12 |
| EUs/core | 8 | 8 | 8 | 8 |
| Threads/EU | 8 | 8 | 8 | 8 |
| Total Threads | 1280 | 512 | 768 | 768 |
| HW Threads/core | 64 | 64 | 64 | 64 |
| Memory BW (GB/s) | 456 | 102 | 112 | 112 |
| Memory Type | GDDR6 | LPDDR5x | LPDDR5x | LPDDR5x |
| FP16 XMX (TFLOPS) | 163.8 | 65.5 | 99.6 | 99.6 |
| BF16 XMX (TFLOPS) | 163.8 | 65.5 | 99.6 | 99.6 |
| L3 Cache | 18 MB | 8 MB | 16 MB | 16 MB |
| SLM/core | 160 KB | 160 KB | 192 KB | 192 KB |
| GRF/thread (std) | 128 regs (4 KB) | 128 regs | 128 regs | 128 regs |
| GRF/thread (dGRF) | 256 regs (8 KB) | 256 regs | 256 regs | 256 regs |
| Max threads (dGRF) | 640 | 256 | 384 | 384 |

## Sparse Attention Roofline

### Decode (Memory-Bound)

Sparse decode reads `topk * sparse_block * HD * 2 bytes` per KV head:
```
KV bytes = topk(64) * sparse_block(64) * HD(128) * 2(K+V) * sizeof(fp16)
         = 64 * 64 * 128 * 2 * 2 = 2 MB per KV head per batch element
Total for nkvh=2: 4 MB per batch element
```

**BMG**: 4 MB / 456 GB/s = 8.8 us minimum (theoretical)
**Measured**: ~94 GB/s (batch=1, in-order queue) — 20.6% of peak

Why <100% peak for decode:
1. Scattered page access (non-sequential physical addresses)
2. Small per-kernel launch overhead dominates at batch=1
3. In-order queue prevents pipelining
4. L3 cache thrashing from random block access pattern

### Prefill (Compute-Bound)

Sparse prefill FLOPs:
```
FLOPS = q_len * nh * kv_attended * HD * 4  (QK + SV, multiply-add=2)
      = 4096 * 32 * (64*64) * 128 * 4 = 2.75 TFLOPS
```

**BMG**: 2.75 TFLOPS / 163.8 TFLOPS peak = 16.8 ms minimum
**Measured**: ~25 TFLOPS (15% of XMX peak)

Why <100% peak for prefill:
1. Scattered KV block access (random pages, L3 misses)
2. Mask loading overhead (read sparse_mask per q_block)
3. Softmax normalization between blocks
4. Dense attention achieves ~84 TFLOPS on same hardware (sequential access)

## Key Parameters for Kernel Design

### GRF and DoubleGRF

| Mode | Regs/Thread | Threads/Core | Total Threads (BMG) | Use Case |
|------|-------------|--------------|---------------------|----------|
| Standard | 128 (4 KB) | 64 | 1280 | Simple kernels, high occupancy |
| DoubleGRF | 256 (8 KB) | 32 | 640 | SDP, pattern detection (many live values) |

**All InfLLMv2 kernels require doubleGRF** — the attention kernels maintain Q tiles,
K tiles, accumulator, and softmax state simultaneously.

### SLM Budget

| Kernel | SLM Usage | Notes |
|--------|-----------|-------|
| Mask convert (bitmap) | 4 KB | `MAX_KV_BLOCKS/8 = 32768/8 = 4096 bytes` |
| Softmax decode | `WG_SIZE * 8` bytes | `16 * 8 = 128 bytes` typical |
| Sparse prefill (V scatter) | `64 * HD * 2 = 16 KB` | V tile in VNNI format |
| Dense SDP (full) | Up to 64 KB | Ping-pong V buffers |

Max SLM per WG: 128 KB measured on B70 (`local_mem_size`); per Xe core 160 KB shared by the resident WGs (see `skills/HW/bmg-b70`). Budget carefully for sparse prefill.

### DPAS Tile Sizes (Xe2/Xe3)

| DPAS Config | M | K | N | Use in InfLLMv2 |
|-------------|---|---|---|-----------------|
| `dpas<8,8>` | 8 | 16 (fp16) | 8 | QK scoring in pattern detection |
| `dpas<8,8>` | 8 | 16 (fp16) | 8 | Attn@V in sparse SDP |

Both Xe2 and Xe3 use the same DPAS instruction format. Xe3 has same depth (8)
and systolic count per EU.

### 2D Surface Limits

| Dimension | Max Value | InfLLMv2 Usage |
|-----------|-----------|----------------|
| Surface width | 2^20 - 1 bytes | `nkvh * HD * sizeof(fp16) - 1` |
| Surface height | 2^22 - 1 rows | Set to `0x3FFFFF` (safe upper bound) |
| Block width | 64 bytes | 16 fp16 = 32 bytes (typical) |
| Block height | 32 rows | 16 rows typical for K/V tiles |

## Platform-Specific Notes

### BMG (Primary Target)
- GDDR6 with 456 GB/s — best bandwidth for decode
- 20 XE cores — enough parallelism for batch=8+ decode
- 18 MB L3 — can cache ~9K tokens of K+V (nkvh=2, HD=128, fp16)
- AOT target: `-fsycl-targets=spir64_gen -Xs "-device bmg -options -doubleGRF"`

### LNL (Secondary Target)
- 102 GB/s bandwidth — decode bottlenecked
- 8 XE cores — limited batch parallelism
- 8 MB L3 — ~4K tokens cached
- AOT target: `lnl` instead of `bmg`

### PTL/PTLH (Xe3 — Future Target)
- 112 GB/s — similar to LNL but more cores (12)
- Higher XMX throughput (99.6 vs 65.5 TFLOPS) — prefill benefits
- Same DPAS instruction format — kernels are source-compatible
- **Need testing**: DoubleGRF flag may differ for Xe3
- AOT target: `ptl` or `ptlh`

## Sparse vs Dense: When Sparse Wins

```
Dense attention:  O(q_len * kv_len)
Sparse attention: O(q_len * topk * sparse_block) + O(pattern_detection)

Crossover (decode):
  Dense:  kv_len * HD * 2 * sizeof(fp16) bytes  (K+V)
  Sparse: topk * sparse_block * HD * 2 * sizeof(fp16) bytes

  topk=64, sparse_block=64: sparse reads 4096 * HD * 2 * 2 = 2 MB/kvh
  Dense at kv_len=4096: same → crossover at ~4096 tokens
  Dense at kv_len=8192: 2x more → sparse 2x cheaper
  Dense at kv_len=128K: 32x more → sparse dominates
```

**In practice**, pattern detection overhead + scattered access means sparse
becomes beneficial at kv_len > 8192 (the `DENSE_LEN` threshold).

## Assets

| File | Purpose |
|------|---------|
| `assets/roofline_sparse.py` | Roofline calculator for sparse attention |

## References

| File | Purpose |
|------|---------|
| `references/platform-comparison.md` | Detailed Xe2 vs Xe3 comparison |

## Related Skills

| Skill | When to use |
|-------|-------------|
| `intel-gpu-hw-info` | Full hardware specs (all features, not sparse-specific) |
| `intel-gpu-kernel-opt` | General optimization methodology |
| `infllmv2-sparse-attention` | The kernels that use these hardware features |
