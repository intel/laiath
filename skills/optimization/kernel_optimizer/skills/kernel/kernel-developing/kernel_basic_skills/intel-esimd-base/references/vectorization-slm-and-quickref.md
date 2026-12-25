# Intel ESIMD Base — Data Types, Vectorization, SLM, Testing, Traps & Quick Reference

Extracted from [`../SKILL.md`](../SKILL.md) (Sections 6–14). Read alongside Sections 1–5 in `SKILL.md`.

## Data Types

### FP16 vs FP32

- **Use FP16** for weights, activations, intermediate results in neural network ops (`abs_err < 0.1` acceptable).
- **Use FP32** for accumulators summing >1000 terms (`simd<float, N> acc` even when inputs are FP16), numerical stability-critical paths, and softmax exponents:

```cpp
simd<sycl::half, 128> a = block_load<sycl::half, 128>(ptr_a);
simd<sycl::half, 128> b = block_load<sycl::half, 128>(ptr_b);
simd<float, 128> acc(0.f);
acc += convert<float>(a) * convert<float>(b);
float result = sycl::ext::intel::esimd::detail::sum<float, float, 128>(acc);
block_store<sycl::half, 1>(out, simd<sycl::half, 1>(sycl::half(result)));
```

---

## Vectorization Techniques

### Arithmetic & Implicit Scalar Broadcast

```cpp
simd<T, N> c = a + b;
simd<T, N> c = a * b + scalar;   // FMA when T=float
simd_mask<N> m = a > b;
simd<T, N> r = merge(a, b, m);   // r[i] = m[i] ? a[i] : b[i]

// GOOD: extract scalar from simd, multiply directly — implicit broadcast in FMA (no replicate_w shuffle!)
half k_val = k_tile[tt * SUB_HD + ii];
acc[ii] += k_val * v_row;
```

### Reductions (CRITICAL: use `detail::sum`, NEVER unqualified `reduce`)

With `using namespace sycl::ext::intel::esimd`, `reduce<T>(vec, std::plus<T>())` silently resolves to C++17 `std::reduce` and returns `0` with no compile error!

```cpp
float s = sycl::ext::intel::esimd::detail::sum<float, float, N>(vec);
sycl::half s = sycl::ext::intel::esimd::detail::sum<sycl::half, sycl::half, N>(vec);
sycl::half mx = hmax<sycl::half>(vec);
sycl::half mn = hmin<sycl::half>(vec);
float mx_fp32 = hmax<float>(convert<float>(vec));
```

### Sub-Range (`select`), Conversions, Constructors, `pack_mask` & `fbl`

```cpp
simd<T, COUNT> sub = vec.template select<COUNT, 1>(offset);       // contiguous read
simd<T, COUNT> str = vec.template select<COUNT, STRIDE>(offset);  // strided read
vec.template select<COUNT, 1>(offset) = other_vec;                // write

simd<float, N> fp32 = convert<float>(fp16_vec);
auto u32_vec = some_expression();                                 // lvalue required!
auto i32_vec = u32_vec.template bit_cast_view<int32_t>();

simd<float, N> zeros(0.f);
simd<int, 32> iota(0, 1);      // [0, 1, ..., 31]
simd<int, 32> strided(0, 4);   // [0, 4, ..., 124]

// First matching lane (pack_mask supports N = 8, 16, or 32; chunk larger N by 32):
uint32_t m = pack_mask(heap == min_val);
uint32_t pos = fbl(m);  // -1 if all zero
```

---

## Workgroup and SLM Patterns & Register File vs SLM

- **Pattern 1 (Independent threads, no SLM)**: use `sycl::range<D>` and `sycl::id<D>`.
- **Pattern 2 (Workgroup reduction via SLM)**: use `sycl::nd_range<1>(num_outputs * GROUP_SIZE, GROUP_SIZE)`, unconditional `slm_init<GROUP_SIZE * sizeof(float)>()`, `slm_block_store` → unconditional `barrier()` → thread 0 `slm_block_load` + `detail::sum`. Keep `GROUP_SIZE` around 4–8 when possible.
- **Register File (~1 cycle) vs SLM (~30 cycles + barrier)**: keep intra-thread working sets (≤ ~2 KB) in `simd` registers; use SLM strictly for **inter-thread** sharing.

---

## Loop Optimization & Hybrid Scalar/Vector Strategy

- Add `#pragma unroll` (or `#pragma unroll 4`) to every compile-time-bounded loop; hoist loop-invariant scale/address computations out of hot loops.
- For boundary/partial tiles, either clamp offsets branchlessly (`min(max(offs, 0), max_elem)` when duplicate reads are idempotent like `max`) or keep the hot path vectorized and handle edge elements in a short scalar tail.

---

## Testing New Kernels (Accuracy + Performance)

1. **Always include both accuracy and performance tests** seeded with `srand(42)` non-trivial random data.
2. **Accuracy test**: small input, single run vs CPU reference; check **both** `abs_err = |out - ref|` and `rel_err = abs_err / (|ref| + 1e-6)` (`pass = max_abs_err < 1e-2 || max_rel_err < 1e-3`), and print the worst-`abs_err` and worst-`rel_err` indices/values.
3. **Performance test**: large input, `sycl::property::queue::enable_profiling{}` event timing (`command_end - command_start` for kernel-only ns), best of 5 runs, reporting `ms`, `TFLOPS`, and `GB/s`.

---

## Common Performance & Compile Traps

- **1D range with manual ND `%`/`/` decode** → 10–35× slowdown (use `range<3>`).
- **Scalar element-wise loads** → replace with 128B/256B `block_load`.
- **Odd `half`/`bfloat16` or any `uint8_t` offset without `properties{alignment<2>}` / `alignment<1>`** → silent wrong values. Note: write `properties{alignment<2>}`, NEVER `properties{alignment<2>{}}` (parse error in templates).
- **Excessive barriers / conditional barriers** → batch writes before one unconditional `barrier()`.
- **Register spilling** → reuse temporaries or pass `-Xs "-doubleGRF"` (doubles GRF to 8 KB on Xe1 / 16 KB on Xe2+, halving max resident threads/EU).
- **Uninitialized `simd<T, N> v;`** → UB; always broadcast-init or load-init.
- **Inner lambdas inside `SYCL_ESIMD_KERNEL`** → must carry `[[intel::sycl_explicit_simd]]`.
- **`sycl::min` / `sycl::max` in ESIMD** → illegal; use `std::min` / `std::max` or `?:` on scalars and `esimd::min`/`max` or `merge` on `simd`.
- **`reduce<float>(vec, std::plus<float>())`** → silent `0` return; always call `sycl::ext::intel::esimd::detail::sum<float, float, N>(vec)`.

---

## Quick Reference & Compilation

```cpp
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
using namespace sycl::ext::intel::esimd;
using namespace sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
```

```bash
icpx -fsycl -O3 kernel.cpp -o kernel                 # Standard release
icpx -fsycl -O3 kernel.cpp -Xs "-doubleGRF" -o kernel # Large GRF mode (avoid spill)
icpx -fsycl -g -O0 kernel.cpp -o kernel_debug        # Debug
sycl-ls                                              # Enumerate SYCL devices
```

## External references

- ESIMD extension spec: `https://github.com/intel/llvm/blob/sycl/sycl/doc/extensions/supported/sycl_ext_intel_esimd/sycl_ext_intel_esimd.md`
- ESIMD functions reference: `https://github.com/intel/llvm/blob/sycl/sycl/doc/extensions/supported/sycl_ext_intel_esimd/sycl_ext_intel_esimd_functions.md`
- oneAPI GPU Optimization Guide 2025-2 (Explicit SIMD Kernels): `https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2025-2/optimizing-explicit-simd-kernels.html` (use `skills/HW/` for canonical Xe2/Xe3 per-SKU numbers).
