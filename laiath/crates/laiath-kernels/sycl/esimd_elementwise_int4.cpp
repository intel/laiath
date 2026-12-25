// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// ESIMD element-wise kernels for LAIATH — vectorized with block_load/store.
//
// Skill: intel-esimd-base (block_load, vectorization, template params)
//
// Each thread processes ELEMS_PER_THREAD=64 contiguous float elements.
// block_load<float, 64> → compute → block_store<float, 64>
// For n=2048: 2048/64 = 32 threads (minimal overhead).

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cstdio>
#include "ffi.h"

namespace esimd = sycl::ext::intel::esimd;
using esimd::simd;
using esimd::block_load;
using esimd::block_store;
using sycl::ext::oneapi::bfloat16;

extern sycl::queue& get_queue();

static constexpr int EPT = 64; // elements per thread

// Helper: load EPT bf16 values from u16*, return simd<float, EPT>.
// Uses block_load<uint16_t> + bit-shift to reconstruct f32.
template<int N>
inline simd<float, N> bf16_load(const uint16_t* ptr) {
    simd<uint16_t, N> raw = block_load<uint16_t, N>(ptr);
    simd<uint32_t, N> bits = raw;
    bits = bits << 16;
    return bits.template bit_cast_view<float>();
}

// Helper: store simd<float, N> as bf16 (u16) via truncation (round-to-nearest
// is done by the bfloat16 constructor, but for ESIMD the bit-shift truncation
// is adequate and matches the scalar kernel's behavior at the 7-bit mantissa
// boundary). True round-to-nearest would add +0x7FFF+lsb, but the 1-ULP
// difference is immaterial for activation buffers.
template<int N>
inline void bf16_store(uint16_t* ptr, simd<float, N> v) {
    simd<uint32_t, N> bits = v.template bit_cast_view<uint32_t>();
    // Round-to-nearest-even: add rounding bias (bit 15 + sticky OR of bits 0-14)
    simd<uint32_t, N> rounding = ((bits >> 16) & 1) + 0x7FFF;
    bits = bits + rounding;
    simd<uint16_t, N> out = (bits >> 16);
    block_store<uint16_t, N>(ptr, out);
}

// ============================================================================
// ESIMD Add: dst[i] = a[i] + b[i]
// ============================================================================
// ============================================================================
// ESIMD Mul: dst[i] = a[i] * b[i]
// ============================================================================
// ============================================================================
// ESIMD SiLU: dst[i] = x[i] / (1 + exp(-x[i]))
// ============================================================================
// ============================================================================
// ESIMD Sigmoid: dst[i] = 1 / (1 + exp(-x[i]))
// ============================================================================
// ============================================================================
// ESIMD SwiGLU: dst[i] = SiLU(gate[i]) * up[i]
// ============================================================================
// ============================================================================
// ESIMD RMSNorm: dst[i] = x[i] * rsqrt(mean(x^2) + eps) * weight[i]
// One thread per row. Each row has ncols elements.
// ============================================================================
// ============================================================================
// Step-2.2/3: ESIMD BF16 RMSNorm — 6× faster than the scalar bf16 variant.
// bf16 x → f32 compute → bf16 dst. Weight stays f32.
// One thread per row, same structure as esimd_rms_norm above.
// ============================================================================
extern "C" LAIATH_API
int laiath_esimd_rms_norm_bf16(
    const uint16_t* x, const float* weight, uint16_t* dst,
    int nrows, int ncols, float eps)
{
    try {
        auto& queue = get_queue();
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>(nrows),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    using namespace sycl::ext::intel::esimd;
                    const int row = (int)idx[0];
                    const uint16_t* row_x = x + row * ncols;
                    uint16_t* row_dst = dst + row * ncols;

                    float sq_sum = 0.0f;
                    for (int c = 0; c < ncols; c += EPT) {
                        int rem = ncols - c;
                        if (rem >= EPT) {
                            simd<float, EPT> v = bf16_load<EPT>(row_x + c);
                            sq_sum += detail::sum<float, float, EPT>(v * v);
                        } else {
                            for (int i = c; i < ncols; i++) {
                                float val = static_cast<float>(sycl::bit_cast<bfloat16>(row_x[i]));
                                sq_sum += val * val;
                            }
                        }
                    }

                    float rms_inv = 1.0f / sycl::sqrt(sq_sum / (float)ncols + eps);

                    for (int c = 0; c < ncols; c += EPT) {
                        int rem = ncols - c;
                        if (rem >= EPT) {
                            simd<float, EPT> v = bf16_load<EPT>(row_x + c);
                            simd<float, EPT> w = block_load<float, EPT>(weight + c);
                            bf16_store<EPT>(row_dst + c, v * rms_inv * w);
                        } else {
                            for (int i = c; i < ncols; i++) {
                                float val = static_cast<float>(sycl::bit_cast<bfloat16>(row_x[i]));
                                bfloat16 r = static_cast<bfloat16>(val * rms_inv * weight[i]);
                                row_dst[i] = sycl::bit_cast<uint16_t>(r);
                            }
                        }
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_rms_norm_bf16 error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_rms_norm_bf16 error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_rms_norm_bf16 unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// Step-2.2/3: ESIMD BF16 Add — dst[i] = a[i] + b[i], all bf16.
// ============================================================================
extern "C" LAIATH_API
int laiath_esimd_add_bf16(const uint16_t* a, const uint16_t* b, uint16_t* dst, int n)
{
    try {
        auto& queue = get_queue();
        int nthreads = (n + EPT - 1) / EPT;
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>(nthreads),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    using namespace sycl::ext::intel::esimd;
                    int base = (int)idx[0] * EPT;
                    if (base + EPT <= n) {
                        simd<float, EPT> va = bf16_load<EPT>((const uint16_t*)a + base);
                        simd<float, EPT> vb = bf16_load<EPT>((const uint16_t*)b + base);
                        bf16_store<EPT>((uint16_t*)dst + base, va + vb);
                    } else {
                        for (int i = base; i < n; i++) {
                            float av = static_cast<float>(sycl::bit_cast<bfloat16>(a[i]));
                            float bv = static_cast<float>(sycl::bit_cast<bfloat16>(b[i]));
                            bfloat16 r = static_cast<bfloat16>(av + bv);
                            dst[i] = sycl::bit_cast<uint16_t>(r);
                        }
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_add_bf16 error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_add_bf16 error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_add_bf16 unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// Step-2.2/3: ESIMD BF16↔F32 copy — vectorized with block_load/store.
// ============================================================================
extern "C" LAIATH_API
int laiath_esimd_f32_to_bf16_copy(const float* src, uint16_t* dst, int n)
{
    try {
        auto& queue = get_queue();
        int nthreads = (n + EPT - 1) / EPT;
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>(nthreads),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    using namespace sycl::ext::intel::esimd;
                    int base = (int)idx[0] * EPT;
                    if (base + EPT <= n) {
                        simd<float, EPT> v = block_load<float, EPT>(src + base);
                        bf16_store<EPT>(dst + base, v);
                    } else {
                        for (int i = base; i < n; i++) {
                            bfloat16 bv = static_cast<bfloat16>(src[i]);
                            dst[i] = sycl::bit_cast<uint16_t>(bv);
                        }
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_f32_to_bf16_copy error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_f32_to_bf16_copy error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_f32_to_bf16_copy unknown foreign exception\n");
        return -3;
    }
}

// N-array f32 -> bf16 copy in ONE launch (S3 KD fused N x M verify; was one
// laiath_esimd_f32_to_bf16_copy launch per co-batched session per GDN layer,
// re-deriving each session's bf16 GDN state shadow). src_ptrs / dst_ptrs are
// DEVICE arrays of n_arrays pointers (the verify GDN pointer bundle's f32 and
// bf16 state blocks); every array holds n elements. Per element the code is
// laiath_esimd_f32_to_bf16_copy's (same EPT chunking, same bf16_store / scalar
// tail), so the bytes equal the n_arrays separate calls.
extern "C" LAIATH_API
int laiath_esimd_f32_to_bf16_copy_nptr(
    const uint64_t* src_ptrs, const uint64_t* dst_ptrs, int n_arrays, int n)
{
    if (n_arrays <= 0 || n <= 0) return 0;
    if (!src_ptrs || !dst_ptrs) return -4;
    try {
        auto& queue = get_queue();
        int nthreads = (n + EPT - 1) / EPT;
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<2>((size_t)n_arrays, (size_t)nthreads),
                [=](sycl::id<2> idx) SYCL_ESIMD_KERNEL {
                    using namespace sycl::ext::intel::esimd;
                    const int a = (int)idx[0];
                    const float* src = reinterpret_cast<const float*>(src_ptrs[a]);
                    uint16_t* dst = reinterpret_cast<uint16_t*>(dst_ptrs[a]);
                    int base = (int)idx[1] * EPT;
                    if (base + EPT <= n) {
                        simd<float, EPT> v = block_load<float, EPT>(src + base);
                        bf16_store<EPT>(dst + base, v);
                    } else {
                        for (int i = base; i < n; i++) {
                            bfloat16 bv = static_cast<bfloat16>(src[i]);
                            dst[i] = sycl::bit_cast<uint16_t>(bv);
                        }
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_f32_to_bf16_copy_nptr error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_f32_to_bf16_copy_nptr error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_f32_to_bf16_copy_nptr unknown foreign exception\n");
        return -3;
    }
}

// bf16 round trip of an f32 buffer in ONE launch (qwen4moe batched FA rows): the
// bytes of laiath_esimd_f32_to_bf16_copy(x -> dst16) followed by
// laiath_esimd_bf16_to_f32_copy(dst16 -> x). Same EPT chunking; a full chunk
// writes bf16_store's RNE bits and then the f32 rebuilt from those bits
// (bf16_load = bits << 16); the tail chunk uses the two scalar casts. x is read
// before it is written, per element in one thread: no cross-thread dependency.
extern "C" LAIATH_API
int laiath_esimd_f32_bf16_roundtrip_dual(float* x, uint16_t* dst16, int n)
{
    if (n <= 0) return 0;
    if (!x || !dst16) return -4;
    try {
        auto& queue = get_queue();
        int nthreads = (n + EPT - 1) / EPT;
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>(nthreads),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    using namespace sycl::ext::intel::esimd;
                    int base = (int)idx[0] * EPT;
                    if (base + EPT <= n) {
                        simd<float, EPT> v = block_load<float, EPT>(x + base);
                        simd<uint32_t, EPT> bits = v.template bit_cast_view<uint32_t>();
                        simd<uint32_t, EPT> rounding = ((bits >> 16) & 1) + 0x7FFF;
                        bits = bits + rounding;
                        simd<uint16_t, EPT> out = (bits >> 16);
                        block_store<uint16_t, EPT>(dst16 + base, out);
                        simd<uint32_t, EPT> back = out;
                        back = back << 16;
                        block_store<float, EPT>(x + base, back.template bit_cast_view<float>());
                    } else {
                        for (int i = base; i < n; i++) {
                            bfloat16 bv = static_cast<bfloat16>(x[i]);
                            uint16_t u = sycl::bit_cast<uint16_t>(bv);
                            dst16[i] = u;
                            x[i] = static_cast<float>(sycl::bit_cast<bfloat16>(u));
                        }
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_f32_bf16_roundtrip_dual error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_f32_bf16_roundtrip_dual error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_f32_bf16_roundtrip_dual unknown foreign exception\n");
        return -3;
    }
}

extern "C" LAIATH_API
int laiath_esimd_bf16_to_f32_copy(const uint16_t* src, float* dst, int n)
{
    try {
        auto& queue = get_queue();
        int nthreads = (n + EPT - 1) / EPT;
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>(nthreads),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    using namespace sycl::ext::intel::esimd;
                    int base = (int)idx[0] * EPT;
                    if (base + EPT <= n) {
                        simd<float, EPT> v = bf16_load<EPT>(src + base);
                        block_store<float, EPT>(dst + base, v);
                    } else {
                        for (int i = base; i < n; i++) {
                            bfloat16 bv = sycl::bit_cast<bfloat16>(src[i]);
                            dst[i] = static_cast<float>(bv);
                        }
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_bf16_to_f32_copy error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_bf16_to_f32_copy error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_bf16_to_f32_copy unknown foreign exception\n");
        return -3;
    }
}

// K-M20: f32 -> bf16 rounding pair in ONE launch. Per element exactly
//   laiath_esimd_f32_to_bf16_copy(x, dst, n); laiath_esimd_bf16_to_f32_copy(dst, x, n);
// (same EPT chunking, the same bf16_store RNE bits / scalar bfloat16 tail; then x = the bf16 value widened),
// so dst and x hold the same bytes as after the two launches. x and dst must not overlap. Each element is read
// and written by one thread only.
extern "C" LAIATH_API
int laiath_esimd_f32_bf16_round_dual(float* x, uint16_t* dst, int n)
{
    if (n <= 0) return 0;
    if (!x || !dst) return -4;
    try {
        auto& queue = get_queue();
        int nthreads = (n + EPT - 1) / EPT;
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>(nthreads),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    using namespace sycl::ext::intel::esimd;
                    int base = (int)idx[0] * EPT;
                    if (base + EPT <= n) {
                        simd<float, EPT> v = block_load<float, EPT>(x + base);
                        simd<uint32_t, EPT> bits = v.template bit_cast_view<uint32_t>();
                        simd<uint32_t, EPT> rounding = ((bits >> 16) & 1) + 0x7FFF;
                        bits = bits + rounding;
                        simd<uint16_t, EPT> out = (bits >> 16);
                        block_store<uint16_t, EPT>(dst + base, out);
                        simd<uint32_t, EPT> wide = out;
                        wide = wide << 16;
                        block_store<float, EPT>(x + base, wide.template bit_cast_view<float>());
                    } else {
                        for (int i = base; i < n; i++) {
                            bfloat16 bv = static_cast<bfloat16>(x[i]);
                            dst[i] = sycl::bit_cast<uint16_t>(bv);
                            x[i] = static_cast<float>(sycl::bit_cast<bfloat16>(dst[i]));
                        }
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_f32_bf16_round_dual error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_f32_bf16_round_dual error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_f32_bf16_round_dual unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// ESIMD bf16-weight × bf16-input GEMV, f32 output.
//
// Router shape: [nrows=256, ncols=2048]. Each row is one expert; input is the
// current token's hidden state. A scalar warp-based bf16 matvec would use
// 16 lanes with scalar bit_cast loads → ~28 µs on B390. This ESIMD variant
// vectorizes with block_load<uint16_t, 64> and processes VL=512 elements per
// iter, ROWS=4 rows per workgroup, K_SPLIT=2 threads per row. Follows the
// same structure as Q4_0 SOA GEMV (submit_q4_0_soa_typed) but without any
// dequant — weight is already bf16.
// ============================================================================

template<int ROWS, int VL, int K_SPLIT>
static inline void submit_esimd_matvec_bf16(
    sycl::queue& queue,
    const uint16_t* weight,
    const uint16_t* input,
    float* output,
    int nrows, int ncols)
{
    const int K_PER_THREAD = ncols / K_SPLIT;
    const int num_groups   = (nrows + ROWS - 1) / ROWS;
    const int local_size   = ROWS * K_SPLIT;
    const int global_size  = num_groups * local_size;

    queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(global_size, local_size),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                using namespace sycl::ext::intel::esimd;
                constexpr int SLM_SIZE = ROWS * K_SPLIT * (int)sizeof(float);
                slm_init(SLM_SIZE);

                const int local_id = (int)it.get_local_id(0);
                const int group_id = (int)it.get_group(0);
                const int n_start  = group_id * ROWS;
                if (n_start >= nrows) return;

                const int k_tid   = local_id % K_SPLIT;
                const int row_tid = local_id / K_SPLIT;

                // 8 rotating accumulators for FMA latency hiding.
                simd<float, 8> partial_sums = 0.0f;
                int acc_idx = 0;

                if (row_tid < ROWS) {
                    const int n = n_start + row_tid;
                    if (n < nrows) {
                        const int k_start = k_tid * K_PER_THREAD;
                        const int k_end   = k_start + K_PER_THREAD;

                        const uint16_t* row_ptr = weight + (size_t)n * ncols;

                        for (int k_base = k_start; k_base < k_end; k_base += VL) {
                            // Load VL bf16 weights and VL bf16 inputs in 64-wide chunks.
                            simd<float, VL> w_f;
                            simd<float, VL> in_f;
                            #pragma unroll
                            for (int c = 0; c < VL / 64; c++) {
                                simd<uint16_t, 64> w_raw = block_load<uint16_t, 64>(
                                    row_ptr + k_base + c * 64);
                                simd<uint32_t, 64> w_bits = w_raw;
                                w_bits = w_bits << 16;
                                w_f.template select<64, 1>(c * 64) =
                                    w_bits.template bit_cast_view<float>();

                                simd<uint16_t, 64> in_raw = block_load<uint16_t, 64>(
                                    input + k_base + c * 64);
                                simd<uint32_t, 64> in_bits = in_raw;
                                in_bits = in_bits << 16;
                                in_f.template select<64, 1>(c * 64) =
                                    in_bits.template bit_cast_view<float>();
                            }

                            float dot = reduce<float>(w_f * in_f, std::plus<>());
                            partial_sums[acc_idx] += dot;
                            acc_idx = (acc_idx + 1) & 0x7;
                        }
                    }
                }

                float partial_sum = reduce<float>(partial_sums, std::plus<>());

                if (row_tid < ROWS) {
                    uint32_t slm_off = (row_tid * K_SPLIT + k_tid) * sizeof(float);
                    simd<float, 1> sv = partial_sum;
                    slm_block_store<float, 1>(slm_off, sv);
                }
                barrier();

                if (k_tid == 0 && row_tid < ROWS) {
                    const int n = n_start + row_tid;
                    if (n < nrows) {
                        uint32_t slm_base = row_tid * K_SPLIT * sizeof(float);
                        float result;
                        if constexpr (K_SPLIT == 1) {
                            simd<float, 1> r = slm_block_load<float, 1>(slm_base);
                            result = r[0];
                        } else if constexpr (K_SPLIT == 2) {
                            simd<float, 2> r = slm_block_load<float, 2>(slm_base);
                            result = r[0] + r[1];
                        } else {
                            simd<float, K_SPLIT> r = slm_block_load<float, K_SPLIT>(slm_base);
                            result = reduce<float>(r, std::plus<>());
                        }
                        output[n] = result;
                    }
                }
            });
    });
}

extern "C" LAIATH_API
int laiath_esimd_matvec_bf16(
    const uint16_t* weight, const uint16_t* input, float* output,
    int nrows, int ncols)
{
    try {
        auto& queue = get_queue();
        // Config selection identical to Q4_0 SOA. VL, K_SPLIT must divide ncols
        // and K_PER_THREAD must be >= VL.
        if (ncols >= 1024 && (ncols % 1024) == 0) {
            submit_esimd_matvec_bf16<4, 512, 2>(queue, weight, input, output, nrows, ncols);
        } else if (ncols >= 512 && (ncols % 512) == 0) {
            submit_esimd_matvec_bf16<4, 256, 2>(queue, weight, input, output, nrows, ncols);
        } else if (ncols >= 256 && (ncols % 256) == 0) {
            submit_esimd_matvec_bf16<4, 256, 1>(queue, weight, input, output, nrows, ncols);
        } else if (ncols >= 64 && (ncols % 64) == 0) {
            submit_esimd_matvec_bf16<4, 64, 1>(queue, weight, input, output, nrows, ncols);
        } else {
            std::fprintf(stderr,
                "[LAIATH] esimd_matvec_bf16: unsupported ncols=%d\n", ncols);
            return -1;
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_matvec_bf16 error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_matvec_bf16 error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_matvec_bf16 unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// Multi-M variant: one launch computes M router matvecs sharing the same
// weight matrix. Math-identical to calling `laiath_esimd_matvec_bf16` M times
// with `input + t*ncols`, `output + t*nrows` — same dot order, same partial
// accumulator scheme.
//
// Grid extension: `m * num_groups * local_size`. Flat group id = t * num_groups
// + group_id; each flat group picks its per-token input/output pointer then
// runs the exact same kernel body as the seq=1 template above.
// ============================================================================
template<int ROWS, int VL, int K_SPLIT>
static inline void submit_esimd_matvec_bf16_m(
    sycl::queue& queue,
    const uint16_t* weight,
    const uint16_t* input,
    float* output,
    int nrows, int ncols, int m)
{
    const int K_PER_THREAD = ncols / K_SPLIT;
    const int num_groups   = (nrows + ROWS - 1) / ROWS;
    const int local_size   = ROWS * K_SPLIT;
    const int global_size  = m * num_groups * local_size;

    queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(global_size, local_size),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                using namespace sycl::ext::intel::esimd;
                constexpr int SLM_SIZE = ROWS * K_SPLIT * (int)sizeof(float);
                slm_init(SLM_SIZE);

                const int local_id = (int)it.get_local_id(0);
                const int flat_gid = (int)it.get_group(0);
                const int t        = flat_gid / num_groups;
                const int group_id = flat_gid % num_groups;
                const int n_start  = group_id * ROWS;
                if (n_start >= nrows) return;

                const uint16_t* in_t  = input  + (size_t)t * ncols;
                float*          out_t = output + (size_t)t * nrows;

                const int k_tid   = local_id % K_SPLIT;
                const int row_tid = local_id / K_SPLIT;

                // 8 rotating accumulators for FMA latency hiding.
                simd<float, 8> partial_sums = 0.0f;
                int acc_idx = 0;

                if (row_tid < ROWS) {
                    const int n = n_start + row_tid;
                    if (n < nrows) {
                        const int k_start = k_tid * K_PER_THREAD;
                        const int k_end   = k_start + K_PER_THREAD;

                        const uint16_t* row_ptr = weight + (size_t)n * ncols;

                        for (int k_base = k_start; k_base < k_end; k_base += VL) {
                            // Load VL bf16 weights and VL bf16 inputs in 64-wide chunks.
                            simd<float, VL> w_f;
                            simd<float, VL> in_f;
                            #pragma unroll
                            for (int c = 0; c < VL / 64; c++) {
                                simd<uint16_t, 64> w_raw = block_load<uint16_t, 64>(
                                    row_ptr + k_base + c * 64);
                                simd<uint32_t, 64> w_bits = w_raw;
                                w_bits = w_bits << 16;
                                w_f.template select<64, 1>(c * 64) =
                                    w_bits.template bit_cast_view<float>();

                                simd<uint16_t, 64> in_raw = block_load<uint16_t, 64>(
                                    in_t + k_base + c * 64);
                                simd<uint32_t, 64> in_bits = in_raw;
                                in_bits = in_bits << 16;
                                in_f.template select<64, 1>(c * 64) =
                                    in_bits.template bit_cast_view<float>();
                            }

                            float dot = reduce<float>(w_f * in_f, std::plus<>());
                            partial_sums[acc_idx] += dot;
                            acc_idx = (acc_idx + 1) & 0x7;
                        }
                    }
                }

                float partial_sum = reduce<float>(partial_sums, std::plus<>());

                if (row_tid < ROWS) {
                    uint32_t slm_off = (row_tid * K_SPLIT + k_tid) * sizeof(float);
                    simd<float, 1> sv = partial_sum;
                    slm_block_store<float, 1>(slm_off, sv);
                }
                barrier();

                if (k_tid == 0 && row_tid < ROWS) {
                    const int n = n_start + row_tid;
                    if (n < nrows) {
                        uint32_t slm_base = row_tid * K_SPLIT * sizeof(float);
                        float result;
                        if constexpr (K_SPLIT == 1) {
                            simd<float, 1> r = slm_block_load<float, 1>(slm_base);
                            result = r[0];
                        } else if constexpr (K_SPLIT == 2) {
                            simd<float, 2> r = slm_block_load<float, 2>(slm_base);
                            result = r[0] + r[1];
                        } else {
                            simd<float, K_SPLIT> r = slm_block_load<float, K_SPLIT>(slm_base);
                            result = reduce<float>(r, std::plus<>());
                        }
                        out_t[n] = result;
                    }
                }
            });
    });
}

extern "C" LAIATH_API
int laiath_esimd_matvec_bf16_m(
    const uint16_t* weight, const uint16_t* input, float* output,
    int nrows, int ncols, int m)
{
    if (m <= 0) return 0;
    try {
        auto& queue = get_queue();
        // Config selection identical to the seq=1 wrapper.
        if (ncols >= 1024 && (ncols % 1024) == 0) {
            submit_esimd_matvec_bf16_m<4, 512, 2>(queue, weight, input, output, nrows, ncols, m);
        } else if (ncols >= 512 && (ncols % 512) == 0) {
            submit_esimd_matvec_bf16_m<4, 256, 2>(queue, weight, input, output, nrows, ncols, m);
        } else if (ncols >= 256 && (ncols % 256) == 0) {
            submit_esimd_matvec_bf16_m<4, 256, 1>(queue, weight, input, output, nrows, ncols, m);
        } else if (ncols >= 64 && (ncols % 64) == 0) {
            submit_esimd_matvec_bf16_m<4, 64, 1>(queue, weight, input, output, nrows, ncols, m);
        } else {
            std::fprintf(stderr,
                "[LAIATH] esimd_matvec_bf16_m: unsupported ncols=%d\n", ncols);
            return -1;
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_matvec_bf16_m error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_matvec_bf16_m error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_matvec_bf16_m unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// ESIMD bf16 dot-sigmoid: output[0] = 1 / (1 + exp(-sum(weight[i] * input[i]))).
//
// The former scalar bf16 kernel (removed, no caller) used 1 sub-group (16 lanes) doing
// scalar bit_cast loads — ~22 µs on B390 for n=2048. ESIMD variant uses
// block_load<float, 64> + block_load<uint16_t, 64> + bit-shift, VL=64 per
// iteration, 1 thread × ncols/64 iters summing into rotating accumulators.
// At n=2048 that's 32 iterations per thread. Single thread/workgroup is
// sufficient because the scalar-output reduction needs one lane at the end.
// ============================================================================
extern "C" LAIATH_API
int laiath_esimd_dot_sigmoid_bf16(
    const float* weight, const uint16_t* input_bf16, float* output,
    int n)
{
    try {
        auto& queue = get_queue();
        constexpr int VL = 64;
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>(1),
                [=](sycl::id<1>) SYCL_ESIMD_KERNEL {
                    using namespace sycl::ext::intel::esimd;
                    // 8 rotating accumulators for FMA latency hiding.
                    simd<float, 8> partial_sums = 0.0f;
                    int acc_idx = 0;

                    int base = 0;
                    for (; base + VL <= n; base += VL) {
                        simd<float, VL> w = block_load<float, VL>(weight + base);
                        simd<uint16_t, VL> raw = block_load<uint16_t, VL>(input_bf16 + base);
                        simd<uint32_t, VL> bits = raw;
                        bits = bits << 16;
                        simd<float, VL> x = bits.template bit_cast_view<float>();
                        float dot = reduce<float>(w * x, std::plus<>());
                        partial_sums[acc_idx] += dot;
                        acc_idx = (acc_idx + 1) & 0x7;
                    }

                    float sum = reduce<float>(partial_sums, std::plus<>());

                    // Tail (should be empty for n=2048 with VL=64).
                    for (int i = base; i < n; i++) {
                        float xv = static_cast<float>(sycl::bit_cast<bfloat16>(input_bf16[i]));
                        sum += weight[i] * xv;
                    }

                    output[0] = 1.0f / (1.0f + sycl::exp(-sum));
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_dot_sigmoid_bf16 error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_dot_sigmoid_bf16 error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_dot_sigmoid_bf16 unknown foreign exception\n");
        return -3;
    }
}
