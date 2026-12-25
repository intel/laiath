# OneDNNShapeCache: Avoiding JIT Latency in MoE Prefill

## Problem: oneDNN JIT Compilation Per Shape

oneDNN W4A16 matmul primitives require JIT compilation for each unique (M, N, K) shape.
First execution with a new M value triggers ~500ms JIT. In MoE prefill, each expert may
have a different number of tokens (M varies from 1 to max_num_batched_tokens), causing
repeated JIT compilations.

## Solution: Pre-Created Primitive Cache

```cpp
class OneDNNShapeCache {
    int init_max_m_;
    int N_, K_, group_size_;
    std::vector<dnnl::matmul> cached_primitives_;        // M=1..init_max_m
    std::unordered_map<int, dnnl::matmul> overflow_cache_; // M > init_max_m

public:
    OneDNNShapeCache(int init_max_m, int N, int K, int group_size)
        : init_max_m_(init_max_m), N_(N), K_(K), group_size_(group_size) {
        // Pre-create primitives for common M values
        cached_primitives_.reserve(init_max_m);
        for (int m = 1; m <= init_max_m; m++) {
            cached_primitives_.push_back(create_primitive(m));
        }
    }

    dnnl::matmul& get(int M) {
        if (M <= init_max_m_) return cached_primitives_[M - 1];
        auto it = overflow_cache_.find(M);
        if (it != overflow_cache_.end()) return it->second;
        // JIT compile on-demand for unseen M > init_max_m
        return overflow_cache_[M] = create_primitive(M);
    }
};
```

## Scales Configuration for W4A16

```cpp
dnnl::primitive_attr matmul_attr;
// K-grouped + per-N quantization: mask = (1<<0) | (1<<1) = 3
matmul_attr.set_scales(DNNL_ARG_WEIGHTS, 3, {group_size_, 1});
matmul_attr.set_zero_points(DNNL_ARG_WEIGHTS, 3,
    {group_size_, 1}, dnnl::memory::data_type::u4);
```

The `groups={group_size, 1}` means: 1 scale per `group_size` K-elements, 1 scale per N-column.
Combined mask=3 applies both K and N grouping simultaneously.

## Critical Gotcha: malloc_shared for Zero Points

```cpp
// WRONG — device-only memory causes DEVICE_LOST
auto zp_buf = sycl::malloc_device<uint8_t>(size, queue);

// CORRECT — shared memory accessible from both host and device
auto zp_buf = sycl::malloc_shared<uint8_t>(size, queue);
```

oneDNN internally accesses zero point buffers from the host during primitive execution setup.
Device-only allocation causes the host to read an invalid address, triggering `DEVICE_LOST`.
This manifests as a crash (not a graceful error) and is extremely hard to debug.

## Warmup Strategy

In E2E benchmarking, the first prefill chunk triggers JIT for any M values not pre-cached.
Always run 2 warmup iterations before timing:
- Warmup 1: triggers JIT for the specific M values in the prompt's chunked prefill
- Warmup 2: confirms steady-state performance

## Dual Scale Layouts

| Consumer | Layout | Shape | Created |
|----------|--------|-------|---------|
| GGEMV | non-transposed | `[E, 2*N, K/GS]` | At model load |
| oneDNN | transposed | `[E, K/GS, 2*N]` | Lazily by `_ensure_transposed_scales()` |

Both layouts are stored in the model. The transposed version is created once on first
prefill call via `permute(0, 2, 1).contiguous()`. This avoids the transpose cost during
every forward pass while not wasting memory if only decode is used.
