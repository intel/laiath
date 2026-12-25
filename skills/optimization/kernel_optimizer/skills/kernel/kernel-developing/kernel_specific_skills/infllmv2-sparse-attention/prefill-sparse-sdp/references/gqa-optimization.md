# GQA Optimization for Sparse Prefill SDP

## Problem: 93.75% Wasted Bandwidth in Per-Q-Head Kernel

MiniCPM4-8B has 32 Q heads and 2 KV heads, giving a GQA group_size of 16. In the original per-Q-head sparse prefill kernel, KV data is loaded independently for each Q head. Since all 16 Q heads in a group share the same KV head, this results in 16 redundant loads of identical data.

**Bandwidth accounting (per batch element):**
- Per-Q-head: 32 Q heads x 64 sparse blocks x 32KB per block = **64 MB**
- Only 2 unique KV heads exist, so 2 x 64 x 32KB = 4 MB is actually unique data
- Waste: 60 MB / 64 MB = **93.75% wasted bandwidth**

At BMG's ~450 GB/s peak, loading 64 MB takes ~142 us. Loading 4 MB takes ~9 us. The kernel is memory-bandwidth-bound for sparse attention, so eliminating redundant loads directly translates to speedup.

## Solution: GQA-Grouped Kernel

The GQA kernel loads KV once per KV head group instead of once per Q head:

- **2 KV groups x 64 sparse blocks x 32KB = 4 MB** total KV traffic
- **16x bandwidth reduction**

Each workgroup processes one KV head group (16 Q heads) together, amortizing the KV load cost across all Q heads in the group.

## Implementation Details

### Thread and Workgroup Layout

```
nd_range<2>({groupH, groupV * 16}, {1, 16})
```

- `groupH`: number of sparse block chunks to process (outer dimension)
- `groupV * 16`: 16 threads per workgroup, one per Q position
- Each thread handles **1 Q token position** but computes attention for **all 16 GQA heads** using registers

### Register Pressure

Each thread holds Q vectors and output accumulators for all 16 heads in a group:

| Data             | Size                              |
|------------------|-----------------------------------|
| Q vectors        | 16 heads x 128 dims x 2 bytes = 4 KB |
| Output accum     | 16 heads x 128 dims x 2 bytes = 4 KB |
| **Total**        | **8 KB per thread**               |

This exceeds the standard GRF (general register file) capacity, so the kernel **requires doubleGRF** mode (`-doubleGRF` flag in both compile and device-link steps).

### KV Loading Strategy

- **K cache**: Loaded via 2D surface VNNI load (`lsc_load_2d<uint32_t, ...>`). VNNI transposition is done at load time for efficient DPAS consumption. K is loaded once into registers/SLM and shared across all 16 Q heads.
- **V cache**: Loaded via 2D surface load as fp16, then scattered into SLM in DPAS-friendly layout. A barrier sync across the workgroup ensures all 16 threads see the complete V tile before the VS (V x softmax) DPAS step.

### Compute Flow per KV Block

1. All 16 threads cooperatively load one K block into SLM (each loads 1/16 of data)
2. Barrier sync
3. Each thread computes QK dot product for its Q position against the shared K block, for all 16 heads
4. Track running softmax max and sum across blocks (per head, per Q position)
5. All 16 threads cooperatively load one V block into SLM
6. Barrier sync
7. Each thread computes weighted V accumulation for all 16 heads

## Performance

| Metric           | Per-Q-Head Kernel | GQA Kernel     |
|------------------|-------------------|----------------|
| TFLOPS           | ~3.7              | ~25            |
| Speedup          | 1x                | **~7x**        |
| KV bandwidth     | 64 MB/batch       | 4 MB/batch     |

The speedup is ~7x rather than the theoretical 16x because:

- **Compute cost is unchanged**: The same number of DPAS operations execute (just with shared KV data). Compute is not reduced, only memory traffic is.
- **SLM overhead**: Cooperative KV loading through SLM adds scatter/barrier latency not present in the per-head kernel.
- **Scattered access patterns**: Sparse block indices are non-sequential, limiting effective memory bandwidth regardless of total traffic volume.

## When GQA Grouping Does Not Help

- **group_size = 1 (MHA)**: No KV sharing between Q heads. Every Q head has a unique KV head, so there is nothing to amortize.
- **Decode phase**: Already uses thread-striped access patterns where each thread processes different sequence positions. KV reuse across heads is handled differently (per-batch parallelism).
- **Dense prefill**: The standard dense DPAS prefill kernel already groups Q heads per KV head implicitly through its workgroup tiling. GQA grouping is specifically needed for sparse because the irregular block selection pattern breaks the standard tiling.
