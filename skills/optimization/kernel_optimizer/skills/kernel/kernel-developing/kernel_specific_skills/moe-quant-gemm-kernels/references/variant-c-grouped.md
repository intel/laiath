# Variant C — oneDNN experimental grouped-matmul

Single oneDNN `matmul::execute` per MoE GEMM. Uses `memory::desc::grouped(...)`
for src and dst to carry the variable token-count-per-expert, and a dense
`[E, K, N]` weight tensor (all experts same shape).

## Requires local oneDNN build with experimental flag

The grouped-memory API is gated behind `DNNL_EXPERIMENTAL_GROUPED_MEMORY=ON`.
The pre-built oneDNN shipped with oneAPI 2025.3 does NOT have it. Build from
source — see `references/build.md`.

Test that the install has it:

```bash
grep DNNL_EXPERIMENTAL_GROUPED_MEMORY <install>/include/oneapi/dnnl/dnnl_config.h
# should print: #define DNNL_EXPERIMENTAL_GROUPED_MEMORY 1
```

## API

```cpp
using namespace dnnl;
// src: [total_tokens, K] with variable_dim_idx=0 and group_count=NUM_EXPERTS
auto src_md = memory::desc::grouped({total_tokens, K}, f16, 0, NUM_EXPERTS);
auto dst_md = memory::desc::grouped({total_tokens, N}, f16, 0, NUM_EXPERTS);
// weights: dense 3D [E, K, N] with format tag acb (physical: [E][N][K] contiguous)
auto wei_md = memory::desc({NUM_EXPERTS, K, N}, wdt, memory::format_tag::acb);

primitive_attr attr;
// K-grouped weight scale for int4/u8/s8 paths:
attr.set_scales(DNNL_ARG_WEIGHTS, (1<<0)|(1<<1)|(1<<2), {1, GS, 1}, f16);
auto sc_md = memory::desc({NUM_EXPERTS, K / GS, N}, f16, memory::format_tag::abc);

auto pd   = matmul::primitive_desc(eng, src_md, wei_md, dst_md, attr);
auto prim = matmul(pd);
```

## Offset buffer (slot 1 of src/dst memory)

Cumulative end-of-expert offsets, dtype s32, size = `NUM_EXPERTS`.

```cpp
// offsets[e] = total_tokens through expert e inclusive
int32_t offsets[NUM_EXPERTS] = { /* cumulative counts */ };
auto src_mem = memory(src_md, eng);
src_mem.set_data_handle(src_data, /*slot=*/0);
src_mem.set_data_handle(offsets,  /*slot=*/1);
auto dst_mem = memory(dst_md, eng);
dst_mem.set_data_handle(dst_data, 0);
dst_mem.set_data_handle(offsets,  1);  // same offsets for src and dst
```

## DNNL_ARG_HINT_MAX_GROUP_SIZE — mandatory for competitive perf

```cpp
auto hint_md  = memory::desc::host_scalar(memory::data_type::s32);
auto hint_mem = memory(hint_md, max_tokens_per_expert);  // value-ctor
args[DNNL_ARG_HINT_MAX_GROUP_SIZE] = hint_mem;
```

`max_tokens_per_expert` = max value across all experts' token counts in this
iteration. Without this, the primitive picks a worst-case-safe kernel and
wall time is 1.5-2.6× worse. See `references/grouped-matmul-hint.md`.

## Primitive cache (keyed on total_tokens)

Each distinct `total_tokens` value JITs a primitive. Caching per `total_tokens`
gives ~100% hit rate in benchmarks at fixed M.

```cpp
std::unordered_map<int64_t, std::unique_ptr<CachedPrim>> cache;
CachedPrim* get(int64_t total_tokens) {
    auto it = cache.find(total_tokens);
    if (it != cache.end()) return it->second.get();
    /* create and cache */
}
```

## Device memory pressure

The grouped path JITs a separate optimized kernel per primitive shape. Benchmarks
running multiple formats back-to-back at M_max=65536 hit device-OOM on BMG 12GB.
Workaround: run each format in its own process (`--fmt` CLI arg).

## Supported data types (oneDNN 3.12 grouped path)

Weight:  `f32, bf16, f16, u8, s8, u4, s4, f8_e5m2, f8_e4m3, f4_e2m1`
Source:  `f32, bf16, f16, u8, s8, f8 variants`
Dst:     `f32, bf16, f16`

u4 accepts interleaved layout only (byte j = elem[2j] | elem[2j+1]<<4).
Q4_0 needs repack.

## Limitations in 3.12 experimental

1. Only dimension 0 can vary across groups (M-variable only; not K-variable).
2. Source and destination MUST use identical grouping.
3. `min` term (Q4_K/Q5_K dequant) is not expressible — drop it or convert to fp16.
4. Peak throughput is below the non-grouped matmul path. Expected to improve
   as the grouped path matures.

## Correctness

Variant C matches variant A on every format to CPU reference L2-rel < 0.002,
including Q6_K (EXACT signed int8 path, no dropped min). The experimental
label is about performance, not correctness.
