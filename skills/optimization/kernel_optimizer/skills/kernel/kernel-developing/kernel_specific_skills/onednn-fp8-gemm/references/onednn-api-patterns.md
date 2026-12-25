# oneDNN API Patterns for Quantized GEMM

## FP8 Data Types

OneDNN supports two FP8 variants:
```cpp
memory::data_type::f8_e4m3  // 4-bit exponent, 3-bit mantissa (most common)
memory::data_type::f8_e5m2  // 5-bit exponent, 2-bit mantissa
```

## Engine and Stream Setup

### From raw SYCL queue
```cpp
sycl::queue q(sycl::gpu_selector_v);
dnnl::engine eng = dnnl::sycl_interop::make_engine(q.get_device(), q.get_context());
dnnl::stream s = dnnl::sycl_interop::make_stream(eng, q);
```

### From PyTorch XPU stream
```cpp
auto device = input.device();
sycl::queue& q = c10::xpu::getCurrentXPUStream(device.index()).queue();
dnnl::engine eng = dnnl::sycl_interop::make_engine(q.get_device(), q.get_context());
dnnl::stream s = dnnl::sycl_interop::make_stream(eng, q);
```

## Memory Descriptor for Transposed Weights

For weights B stored as `[N, K]` (transposed), use `format_tag::ba`:

```cpp
// Logical shape is [K, N], but stored as [N, K]
auto b_md = memory::desc(
    {K, N},                           // logical shape
    memory::data_type::f8_e4m3,       // FP8 weights
    memory::format_tag::ba            // transposed storage
);
```

## FP8 Per-N Scale Pattern

### Critical: set_scales_mask vs set_scales

```cpp
// CORRECT: JIT kernel
attr.set_scales_mask(DNNL_ARG_WEIGHTS, 2);

// WRONG: forces ocl:ref:any fallback
attr.set_scales(DNNL_ARG_WEIGHTS, 2, {}, dt::f32);
```

The `set_scales_mask` API uses an implicit f32 dtype and allows the JIT compiler to select
the optimal kernel. The `set_scales` API with explicit dtype constrains kernel selection
and results in the slow reference fallback for FP8.

### Scale mask values

For weights with logical shape `[K, N]`:
- `mask = 0`: Per-tensor (shape `[1]`)
- `mask = 1`: Per-K / per-input-channel (shape `[K]`)
- `mask = 2`: Per-N / per-output-channel (shape `[N]`)
- `mask = 3`: block-wise (groups along K, per-N within each group)

### Bias Fusion

Bias can be fused into the matmul with no additional attribute configuration:
```cpp
// Just add bias to the execution args
args.insert({DNNL_ARG_BIAS, dnnl::memory(bias_md, eng, ptr_bias)});
```

Bias dtype should match the activation dtype (FP16 bias for FP16 activations).

## INT4 Block-wise Scale Pattern

### Scale mask decomposition

For weights B with logical shape `[K, N]`:
- Mask bit 0 (value 1): per-K grouping
- Mask bit 1 (value 2): per-N grouping
- Mask 3 = both bits: block-wise (groups along K, individual N)

The `{block_size, 1}` group parameter means:
- Group `block_size` consecutive K values together
- Each N column has its own scale within each group

### Zero-point

Scalar zero-point (mask=0, no group):
```cpp
attr.set_zero_points(DNNL_ARG_WEIGHTS, 0, {}, dt::u8);
```

## Memory Allocation

All buffers must be SYCL device memory:
```cpp
auto* ptr = sycl::malloc_device<T>(count, queue);
queue.memcpy(ptr, host_data, count * sizeof(T));
queue.wait();
```

For INT4 (U4), the buffer size is `N * K / 2` bytes (2 values packed per byte).

## Complete USM Example (FP16 x FP8 per-N)

```cpp
#include <oneapi/dnnl/dnnl.hpp>
#include <oneapi/dnnl/dnnl_sycl.hpp>

using namespace dnnl;

void fp16_x_fp8_matmul(sycl::queue& sycl_q,
                       int M, int N, int K,
                       sycl::half* d_A,      // [M, K] FP16
                       uint8_t* d_B,          // [N, K] FP8
                       float* d_scale,        // [N] FP32
                       sycl::half* d_C)       // [M, N] FP16
{
    engine eng = sycl_interop::make_engine(sycl_q.get_device(), sycl_q.get_context());
    stream strm = sycl_interop::make_stream(eng, sycl_q);

    // Memory descriptors
    auto a_md = memory::desc({M, K}, memory::data_type::f16, memory::format_tag::ab);
    auto b_md = memory::desc({K, N}, memory::data_type::f8_e4m3, memory::format_tag::ba);
    auto c_md = memory::desc({M, N}, memory::data_type::f16, memory::format_tag::ab);
    auto scale_md = memory::desc({N}, memory::data_type::f32, memory::format_tag::a);

    // Per-N scale attribute
    primitive_attr attr;
    attr.set_scales_mask(DNNL_ARG_WEIGHTS, 2);

    // Create primitive
    auto matmul_pd = matmul::primitive_desc(eng, a_md, b_md, c_md, attr);
    auto matmul_prim = matmul(matmul_pd);

    // Wrap USM pointers
    auto a_mem = sycl_interop::make_memory(a_md, eng, sycl_interop::memory_kind::usm, d_A);
    auto b_mem = sycl_interop::make_memory(b_md, eng, sycl_interop::memory_kind::usm, d_B);
    auto c_mem = sycl_interop::make_memory(c_md, eng, sycl_interop::memory_kind::usm, d_C);
    auto scale_mem = sycl_interop::make_memory(scale_md, eng, sycl_interop::memory_kind::usm, d_scale);

    // Execute
    matmul_prim.execute(strm, {
        {DNNL_ARG_SRC, a_mem},
        {DNNL_ARG_WEIGHTS, b_mem},
        {DNNL_ARG_DST, c_mem},
        {DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS, scale_mem},
    });
    strm.wait();
}
```

## Checking Implementation Type

Always check whether an optimized kernel was selected:

```cpp
auto matmul_pd = matmul::primitive_desc(eng, a_md, b_md, c_md, attr);
std::string impl = matmul_pd.impl_info_str();

if (impl.find("jit") != std::string::npos) {
    // Optimized JIT kernel available
} else if (impl.find("ref") != std::string::npos) {
    // Fallback to slow reference implementation
    // Skip performance benchmarks!
}
```

## Execution Args Keys

| Key | Meaning |
|-----|---------|
| `DNNL_ARG_SRC` | Input activations A |
| `DNNL_ARG_WEIGHTS` | Quantized weights B |
| `DNNL_ARG_DST` | Output C |
| `DNNL_ARG_BIAS` | Optional bias vector |
| `DNNL_ARG_ATTR_SCALES \| DNNL_ARG_WEIGHTS` | Weight dequant scales |
| `DNNL_ARG_ATTR_ZERO_POINTS \| DNNL_ARG_WEIGHTS` | Weight zero points (INT4) |
