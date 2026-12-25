// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// ESIMD fused kernels for LAIATH bf16 decode pipeline.
//
// Kernel 1: laiath_fused_add_rms_norm_bf16
//   Fuses residual add + rms_norm into a single kernel launch.
//   hidden[i] = hidden[i] + attn_out[i]  (residual add, stored back)
//   normed[i] = hidden[i] * rsqrt(mean(hidden^2) + eps) * weight[i]
//   Saves one kernel launch + one full read of hidden compared to
//   separate add_bf16 + rms_norm_bf16 calls.

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cstdio>
#include <cstdint>
#include "ffi.h"

namespace esimd = sycl::ext::intel::esimd;
using esimd::simd;
using esimd::block_load;
using esimd::block_store;
using sycl::ext::oneapi::bfloat16;

extern sycl::queue& get_queue();

static constexpr int EPT = 64; // elements per thread

// ---------------------------------------------------------------------------
// bf16 helpers (same as esimd_elementwise.cpp, inline templates)
// ---------------------------------------------------------------------------

template<int N>
inline simd<float, N> bf16_load(const uint16_t* ptr) {
    simd<uint16_t, N> raw = block_load<uint16_t, N>(ptr);
    simd<uint32_t, N> bits = raw;
    bits = bits << 16;
    return bits.template bit_cast_view<float>();
}

template<int N>
inline void bf16_store(uint16_t* ptr, simd<float, N> v) {
    simd<uint32_t, N> bits = v.template bit_cast_view<uint32_t>();
    simd<uint32_t, N> rounding = ((bits >> 16) & 1) + 0x7FFF;
    bits = bits + rounding;
    simd<uint16_t, N> out = (bits >> 16);
    block_store<uint16_t, N>(ptr, out);
}

// Round f32 to bf16 precision in-register (match bf16_store+bf16_load path).
// Used in fused kernels so Pass 1 sq_sum and Pass 2 re-read see same values.
template<int N>
inline simd<float, N> round_to_bf16(simd<float, N> v) {
    simd<uint32_t, N> bits = v.template bit_cast_view<uint32_t>();
    simd<uint32_t, N> rounding = ((bits >> 16) & 1) + 0x7FFF;
    bits = bits + rounding;
    bits = bits & 0xFFFF0000u;
    return bits.template bit_cast_view<float>();
}

// ============================================================================
// Kernel 1: Fused residual add + RMSNorm (bf16 I/O, f32 weight)
//
// Multi-thread per row: T=8 ESIMD threads collaborate on one row, each
// processing ncols/T elements. sq_sum partials are combined via SLM.
// For decode (nrows=1) this extracts 8× row-level parallelism that the
// original single-thread-per-row kernel could not. For prefill (nrows>=4)
// the per-row parallelism multiplies with the per-workgroup parallelism,
// and the hardware still schedules enough concurrent workgroups to keep
// all cores busy.
//
// Correctness: Pass 1 stores the bf16-rounded residual-add value back to
// `hidden` and accumulates sq_sum from that same rounded value (idempotent
// in-register round matches bf16_store + bf16_reload semantics). Pass 2
// re-reads `hidden` (now residual-added, bf16-rounded) and applies the
// RMSNorm + weight scale. Barriers ensure Pass 1 stores are visible to
// Pass 2 loads across threads within the workgroup.
// ============================================================================
static constexpr int FARN_T = 8;           // threads per row (workgroup size)
static constexpr int FARN_MAX_ROWS = 1;    // single-row workgroup (1D nd_range)

// One body for laiath_fused_add_rms_norm_bf16 (F32OUT=false) and
// laiath_fused_add_rms_norm_bf16_f32out (F32OUT=true). F32OUT only adds a
// store of the exact f32 widening of each rounded bf16 output element
// (bits << 16); the math and the bf16 stores are the same instructions.
// F32ADD (laiath_fused_add_rms_norm_f32add_bf16_f32out) reads the add operand
// as f32 (`add_f32`) and rounds it to bf16 bits in register with the integer
// RNE of bf16_store (the same rounding laiath_esimd_f32_to_bf16_copy applies
// to whole 64-element chunks), stores those bits to `add_bf16`, and widens
// them (bits << 16) into the value the bf16_load of `attn_out` would return.
// Everything after that load is unchanged.
template<int N>
inline simd<float, N> f32_to_bf16_widen_store(const float* src, uint16_t* dst_bf16) {
    simd<float, N> v = block_load<float, N>(src);
    simd<uint32_t, N> bits = v.template bit_cast_view<uint32_t>();
    simd<uint32_t, N> rounding = ((bits >> 16) & 1) + 0x7FFF;
    bits = bits + rounding;
    simd<uint16_t, N> b16 = (bits >> 16);
    block_store<uint16_t, N>(dst_bf16, b16);
    simd<uint32_t, N> wide = b16;
    wide = wide << 16;
    return wide.template bit_cast_view<float>();
}

template<bool F32OUT, bool F32ADD = false>
static int fused_add_rms_norm_bf16_impl(
    uint16_t* hidden,           // [nrows, ncols] bf16, read+write (residual add in-place)
    const uint16_t* attn_out,   // [nrows, ncols] bf16, read (!F32ADD only)
    const float* weight,        // [ncols] f32, read
    uint16_t* normed,           // [nrows, ncols] bf16, write
    float* normed_f32,          // [nrows, ncols] f32, write (F32OUT only; else unused)
    int nrows, int ncols, float eps,
    const float* add_f32 = nullptr,   // [nrows, ncols] f32, read (F32ADD only)
    uint16_t* add_bf16 = nullptr)     // [nrows, ncols] bf16, write (F32ADD only)
{
    try {
        auto& queue = get_queue();
        // Fast multi-thread path: each workgroup handles one row with T threads.
        // Requires ncols divisible by (T * EPT) and > 0 so all threads have
        // whole EPT chunks. Qwen3.6 hidden=2048 → 2048/(8*64)=4 chunks/thread.
        constexpr int T = FARN_T;
        const int chunks_per_row = ncols / EPT;                // e.g. 2048/64 = 32
        const bool mt_path_ok = (ncols > 0) && (ncols % (T * EPT) == 0);
        if (mt_path_ok) {
            queue.submit([&](sycl::handler& h) {
                h.parallel_for(
                    sycl::nd_range<1>(nrows * T, T),
                    [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                        using namespace sycl::ext::intel::esimd;
                        // SLM layout: [0, T) floats for sq_sum partials;
                        // slot T holds the broadcast rms_inv in Pass 2.
                        constexpr int SLM_FLOATS = T + 1;
                        slm_init(SLM_FLOATS * (int)sizeof(float));

                        const int row = (int)it.get_group(0);
                        const int tid = (int)it.get_local_id(0);

                        uint16_t* row_hidden = hidden + row * ncols;
                        uint16_t* row_normed = normed + row * ncols;

                        const int chunks_per_thread = chunks_per_row / T;
                        const int chunk_start = tid * chunks_per_thread;
                        const int chunk_end = chunk_start + chunks_per_thread;

                        // --- Pass 1: residual add + accumulate sq_sum --------
                        float partial_sq = 0.0f;
                        #pragma unroll 1
                        for (int ci = chunk_start; ci < chunk_end; ci++) {
                            int c = ci * EPT;
                            simd<float, EPT> vh = bf16_load<EPT>(row_hidden + c);
                            simd<float, EPT> va;
                            if constexpr (F32ADD) {
                                va = f32_to_bf16_widen_store<EPT>(
                                    add_f32 + (size_t)row * ncols + c,
                                    add_bf16 + (size_t)row * ncols + c);
                            } else {
                                va = bf16_load<EPT>(attn_out + row * ncols + c);
                            }
                            simd<float, EPT> sum = vh + va;
                            // In-register bf16 round (equivalent to store+reload):
                            simd<uint32_t, EPT> bits = sum.template bit_cast_view<uint32_t>();
                            simd<uint32_t, EPT> rbias = ((bits >> 16) & 1) + 0x7FFF;
                            bits = (bits + rbias) & 0xFFFF0000u;
                            simd<float, EPT> rounded = bits.template bit_cast_view<float>();
                            simd<uint16_t, EPT> out = (bits >> 16);
                            block_store<uint16_t, EPT>(row_hidden + c, out);
                            partial_sq += detail::sum<float, float, EPT>(rounded * rounded);
                        }

                        // Store partial into SLM slot [tid].
                        {
                            simd<float, 1> pv = partial_sq;
                            slm_block_store<float, 1>((uint32_t)(tid * sizeof(float)), pv);
                        }
                        barrier();

                        // Thread 0 reduces partials, computes rms_inv, stores
                        // it into SLM slot [T].
                        if (tid == 0) {
                            simd<float, T> parts =
                                slm_block_load<float, T>(0);
                            float total = reduce<float>(parts, std::plus<>());
                            float rms_inv = 1.0f / sycl::sqrt(total / (float)ncols + eps);
                            simd<float, 1> rv = rms_inv;
                            slm_block_store<float, 1>((uint32_t)(T * sizeof(float)), rv);
                        }
                        barrier();

                        // Broadcast read rms_inv.
                        float rms_inv;
                        {
                            simd<float, 1> rv =
                                slm_block_load<float, 1>((uint32_t)(T * sizeof(float)));
                            rms_inv = rv[0];
                        }

                        // --- Pass 2: normalize + weight -> normed output -----
                        #pragma unroll 1
                        for (int ci = chunk_start; ci < chunk_end; ci++) {
                            int c = ci * EPT;
                            simd<float, EPT> vh = bf16_load<EPT>(row_hidden + c);
                            simd<float, EPT> w = block_load<float, EPT>(weight + c);
                            if constexpr (F32OUT) {
                                // Same integer RNE as bf16_store, then the
                                // widened value of the stored bf16.
                                simd<float, EPT> v = vh * rms_inv * w;
                                simd<uint32_t, EPT> bits = v.template bit_cast_view<uint32_t>();
                                simd<uint32_t, EPT> rnd = ((bits >> 16) & 1) + 0x7FFF;
                                bits = bits + rnd;
                                simd<uint16_t, EPT> out = (bits >> 16);
                                block_store<uint16_t, EPT>(row_normed + c, out);
                                simd<uint32_t, EPT> wide = bits & 0xFFFF0000u;
                                block_store<float, EPT>(
                                    normed_f32 + (size_t)row * ncols + c,
                                    wide.template bit_cast_view<float>());
                            } else {
                                bf16_store<EPT>(row_normed + c, vh * rms_inv * w);
                            }
                        }
                    });
            });
            return 0;
        }

        // --- Legacy single-thread-per-row fallback (odd shapes) -------------
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>(nrows),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    using namespace sycl::ext::intel::esimd;
                    const int row = (int)idx[0];
                    uint16_t* row_hidden = hidden + row * ncols;
                    uint16_t* row_normed = normed + row * ncols;

                    float sq_sum = 0.0f;
                    for (int c = 0; c < ncols; c += EPT) {
                        int rem = ncols - c;
                        if (rem >= EPT) {
                            simd<float, EPT> vh = bf16_load<EPT>(row_hidden + c);
                            simd<float, EPT> va;
                            if constexpr (F32ADD) {
                                va = f32_to_bf16_widen_store<EPT>(
                                    add_f32 + (size_t)row * ncols + c,
                                    add_bf16 + (size_t)row * ncols + c);
                            } else {
                                va = bf16_load<EPT>(attn_out + row * ncols + c);
                            }
                            simd<float, EPT> sum = vh + va;
                            simd<uint32_t, EPT> bits = sum.template bit_cast_view<uint32_t>();
                            simd<uint32_t, EPT> rbias = ((bits >> 16) & 1) + 0x7FFF;
                            bits = (bits + rbias) & 0xFFFF0000u;
                            simd<float, EPT> rounded = bits.template bit_cast_view<float>();
                            simd<uint16_t, EPT> out = (bits >> 16);
                            block_store<uint16_t, EPT>(row_hidden + c, out);
                            sq_sum += detail::sum<float, float, EPT>(rounded * rounded);
                        } else {
                            for (int i = c; i < ncols; i++) {
                                float hv = static_cast<float>(sycl::bit_cast<bfloat16>(row_hidden[i]));
                                float av;
                                if constexpr (F32ADD) {
                                    // Unreachable (entry requires ncols % EPT == 0);
                                    // rounds as the f32_to_bf16_copy scalar tail.
                                    bfloat16 ab = static_cast<bfloat16>(add_f32[(size_t)row * ncols + i]);
                                    add_bf16[(size_t)row * ncols + i] = sycl::bit_cast<uint16_t>(ab);
                                    av = static_cast<float>(ab);
                                } else {
                                    av = static_cast<float>(sycl::bit_cast<bfloat16>(attn_out[row * ncols + i]));
                                }
                                bfloat16 r = static_cast<bfloat16>(hv + av);
                                row_hidden[i] = sycl::bit_cast<uint16_t>(r);
                                float s = static_cast<float>(r);
                                sq_sum += s * s;
                            }
                        }
                    }

                    float rms_inv = 1.0f / sycl::sqrt(sq_sum / (float)ncols + eps);

                    for (int c = 0; c < ncols; c += EPT) {
                        int rem = ncols - c;
                        if (rem >= EPT) {
                            simd<float, EPT> vh = bf16_load<EPT>(row_hidden + c);
                            simd<float, EPT> w = block_load<float, EPT>(weight + c);
                            if constexpr (F32OUT) {
                                simd<float, EPT> v = vh * rms_inv * w;
                                simd<uint32_t, EPT> bits = v.template bit_cast_view<uint32_t>();
                                simd<uint32_t, EPT> rnd = ((bits >> 16) & 1) + 0x7FFF;
                                bits = bits + rnd;
                                simd<uint16_t, EPT> out = (bits >> 16);
                                block_store<uint16_t, EPT>(row_normed + c, out);
                                simd<uint32_t, EPT> wide = bits & 0xFFFF0000u;
                                block_store<float, EPT>(
                                    normed_f32 + (size_t)row * ncols + c,
                                    wide.template bit_cast_view<float>());
                            } else {
                                bf16_store<EPT>(row_normed + c, vh * rms_inv * w);
                            }
                        } else {
                            for (int i = c; i < ncols; i++) {
                                float val = static_cast<float>(sycl::bit_cast<bfloat16>(row_hidden[i]));
                                bfloat16 nr = static_cast<bfloat16>(val * rms_inv * weight[i]);
                                row_normed[i] = sycl::bit_cast<uint16_t>(nr);
                                if constexpr (F32OUT) {
                                    uint32_t wb = (uint32_t)sycl::bit_cast<uint16_t>(nr) << 16;
                                    normed_f32[(size_t)row * ncols + i] = sycl::bit_cast<float>(wb);
                                }
                            }
                        }
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] fused_add_rms_norm_bf16 error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] fused_add_rms_norm_bf16 error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] fused_add_rms_norm_bf16 unknown foreign exception\n");
        return -3;
    }
}

extern "C" LAIATH_API
int laiath_fused_add_rms_norm_bf16(
    uint16_t* hidden, const uint16_t* attn_out, const float* weight,
    uint16_t* normed, int nrows, int ncols, float eps)
{
    return fused_add_rms_norm_bf16_impl<false>(
        hidden, attn_out, weight, normed, nullptr, nrows, ncols, eps);
}

// Same as laiath_fused_add_rms_norm_bf16 (hidden update and `normed` are
// bit-identical) plus `normed_f32[i] = (float)normed[i]` exactly (bf16 bits
// << 16, never the pre-rounding f32). Replaces a following bf16_to_f32_copy
// launch (MiniCPM5 m=1 decode). A separate entry rather than a nullable
// `normed_f32` on the existing one: the nullable form would touch 18 call
// sites in 7 files and add a branch to every caller's kernel; the templated
// body keeps one source of math.
extern "C" LAIATH_API
int laiath_fused_add_rms_norm_bf16_f32out(
    uint16_t* hidden, const uint16_t* attn_out, const float* weight,
    uint16_t* normed, float* normed_f32, int nrows, int ncols, float eps)
{
    if (!normed_f32) return -4;
    return fused_add_rms_norm_bf16_impl<true>(
        hidden, attn_out, weight, normed, normed_f32, nrows, ncols, eps);
}

// laiath_esimd_f32_to_bf16_copy(add_f32 -> add_bf16, nrows*ncols) followed by
// laiath_fused_add_rms_norm_bf16_f32out(hidden, add_bf16, ...), bit for bit,
// in one launch (MiniCPM5 m=1 decode: the f32 attn_out operand). add_bf16 (the
// attn_out bf16 mirror) is always written. ncols % 64 == 0 is required so every
// element is in a whole 64-element chunk of both the old copy and this kernel
// (the copy's scalar tail would otherwise map to different elements); other
// shapes return -5 and the caller keeps the two launches.
extern "C" LAIATH_API
int laiath_fused_add_rms_norm_f32add_bf16_f32out(
    uint16_t* hidden, const float* add_f32, const float* weight,
    uint16_t* normed, float* normed_f32, uint16_t* add_bf16,
    int nrows, int ncols, float eps)
{
    if (!normed_f32 || !add_f32 || !add_bf16) return -4;
    if (nrows <= 0 || ncols <= 0 || (ncols % EPT) != 0) return -5;
    return fused_add_rms_norm_bf16_impl<true, true>(
        hidden, nullptr, weight, normed, normed_f32, nrows, ncols, eps, add_f32, add_bf16);
}


// ============================================================================
// Kernel 3: Fused f32 add to bf16
//
// dst_bf16[i] = bf16( f32(dst_bf16[i]) + src_f32[i] )
//
// Replaces a separate f32->bf16 copy + bf16 add with a single kernel.
// Used for FA output: the output projection writes f32, and we need to
// add it into hidden_bf16. Instead of converting to bf16 first and then
// doing a bf16 add, this reads hidden_bf16, adds the f32 value, and
// writes back bf16 in one pass.
// ============================================================================
extern "C" LAIATH_API
int laiath_fused_f32_add_to_bf16(
    uint16_t* dst_bf16,         // [n] bf16, read+write
    const float* src_f32,       // [n] f32, read
    int n)
{
    try {
        auto& queue = get_queue();
        int nthreads = (n + EPT - 1) / EPT;
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>(nthreads),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    using namespace sycl::ext::intel::esimd;
                    int base = (int)idx[0] * EPT;
                    if (base >= n) return;

                    int rem = n - base;
                    if (rem >= EPT) {
                        simd<float, EPT> dst_f = bf16_load<EPT>(dst_bf16 + base);
                        simd<float, EPT> src_f = block_load<float, EPT>(src_f32 + base);
                        bf16_store<EPT>(dst_bf16 + base, dst_f + src_f);
                    } else {
                        // Scalar tail
                        for (int i = base; i < n; i++) {
                            float d = static_cast<float>(sycl::bit_cast<bfloat16>(dst_bf16[i]));
                            float s = src_f32[i];
                            bfloat16 r = static_cast<bfloat16>(d + s);
                            dst_bf16[i] = sycl::bit_cast<uint16_t>(r);
                        }
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] fused_f32_add_to_bf16 error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] fused_f32_add_to_bf16 error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] fused_f32_add_to_bf16 unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// Kernel 3b: Fused scaled f32 add to bf16.
//
// dst_bf16[i] = bf16(f32(dst_bf16[i]) + scalar_ptr[0] * src_f32[i])
//
// Used in MoE shared expert: replaces scaled_add_ptr (f32 accum += src*s)
// + merge (accum_bf16 += accum) with a single kernel that adds the
// scaled shared-expert output directly into accum_bf16.
// ============================================================================
extern "C" LAIATH_API
int laiath_fused_scaled_add_f32_to_bf16(
    uint16_t* dst_bf16,         // [n] bf16, read+write
    const float* src_f32,       // [n] f32
    const float* scalar_ptr,    // [1] f32 scale (device pointer)
    int n)
{
    try {
        auto& queue = get_queue();
        int nthreads = (n + EPT - 1) / EPT;
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>(nthreads),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    using namespace sycl::ext::intel::esimd;
                    int base = (int)idx[0] * EPT;
                    if (base >= n) return;
                    float s = scalar_ptr[0];
                    int rem = n - base;
                    if (rem >= EPT) {
                        simd<float, EPT> dst_f = bf16_load<EPT>(dst_bf16 + base);
                        simd<float, EPT> src_f = block_load<float, EPT>(src_f32 + base);
                        bf16_store<EPT>(dst_bf16 + base, dst_f + s * src_f);
                    } else {
                        for (int i = base; i < n; i++) {
                            float d = static_cast<float>(sycl::bit_cast<bfloat16>(dst_bf16[i]));
                            bfloat16 r = static_cast<bfloat16>(d + s * src_f32[i]);
                            dst_bf16[i] = sycl::bit_cast<uint16_t>(r);
                        }
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] fused_scaled_add_f32_to_bf16 error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] fused_scaled_add_f32_to_bf16 error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] fused_scaled_add_f32_to_bf16 unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// Kernel 4: Fused f32-add + RMSNorm (bf16 hidden + f32 addend → bf16 normed)
//
// hidden_bf16[i] = bf16(f32(hidden_bf16[i]) + src_f32[i])
// normed_bf16[i] = hidden_bf16[i] * rsqrt(mean(hidden^2) + eps) * weight[i]
//
// For FA layers: adds f32 attn_out into hidden_bf16 and norms in one pass.
// Eliminates the f32→bf16 conversion + separate add + separate norm.
// ============================================================================
// ============================================================================
// Kernel 5: Fused GDN 4-projection (Q4_0 SOA, bf16 I/O)
//
// Combines the 4 consecutive GDN decode projections (QKV, gate, alpha, beta)
// into a single parallel_for dispatch. All 4 projections share the same bf16
// input activation (hidden_size bf16 values, ~4KB for hidden_size=2048).
// The 4 projections normally read this input 4 times across 4 kernel launches;
// fusing them into one dispatch both (a) eliminates 3 kernel launch overheads
// (~3us each on in-order queue) and (b) keeps the input L1-cached across the
// entire 12352 output row workload.
//
// Dispatch layout (1D global):
//   rows [0,           qkv_rows)                     -> QKV weights   -> qkv_out[row]
//   rows [qkv_rows,    qkv_rows + gate_rows)         -> gate weights  -> gate_out[row-qkv_rows]
//   rows [..,          .. + alpha_rows)              -> alpha weights -> alpha_out[..]
//   rows [..,          .. + beta_rows)               -> beta  weights -> beta_out[..]
//
// Per-row: single-thread ROWS=1, VL=512 Q4_0 SOA GEMV (same math as
// submit_q4_0_soa_typed<1, 512, 1, uint16_t, uint16_t> minus the K-split
// reduction — one thread accumulates the full row).
// ============================================================================
extern "C" LAIATH_API
int laiath_fused_gdn_4proj_q4_0_bf16(
    // QKV projection (largest, first segment)
    const void* qkv_scales, const void* qkv_qs, int qkv_rows,
    uint16_t* qkv_out,
    // Gate projection
    const void* gate_scales, const void* gate_qs, int gate_rows,
    uint16_t* gate_out,
    // Alpha projection
    const void* alpha_scales, const void* alpha_qs, int alpha_rows,
    uint16_t* alpha_out,
    // Beta projection
    const void* beta_scales, const void* beta_qs, int beta_rows,
    uint16_t* beta_out,
    // Shared input
    const uint16_t* input_bf16,
    int ncols)
{
    try {
        auto& queue = get_queue();

        const sycl::half* qkv_sc   = (const sycl::half*)qkv_scales;
        const uint8_t*    qkv_qsp  = (const uint8_t*)qkv_qs;
        const sycl::half* gate_sc  = (const sycl::half*)gate_scales;
        const uint8_t*    gate_qsp = (const uint8_t*)gate_qs;
        const sycl::half* alpha_sc = (const sycl::half*)alpha_scales;
        const uint8_t*    alpha_qsp= (const uint8_t*)alpha_qs;
        const sycl::half* beta_sc  = (const sycl::half*)beta_scales;
        const uint8_t*    beta_qsp = (const uint8_t*)beta_qs;

        const int total_rows = qkv_rows + gate_rows + alpha_rows + beta_rows;
        const int seg1 = qkv_rows;                    // start of gate
        const int seg2 = seg1 + gate_rows;            // start of alpha
        const int seg3 = seg2 + alpha_rows;           // start of beta
        const int blocks_per_row = ncols / 32;

        constexpr int VL = 512;
        // Require ncols % VL == 0 and ncols >= VL. For hidden_size=2048 this is true.
        if (ncols % VL != 0 || ncols < VL) {
            std::fprintf(stderr,
                "[LAIATH] fused_gdn_4proj_q4_0_bf16: unsupported ncols=%d (need multiple of %d)\n",
                ncols, VL);
            return -1;
        }

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::range<1>(total_rows),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    using namespace sycl::ext::intel::esimd;

                    const int global_row = (int)idx[0];
                    int local_row;
                    const sycl::half* row_scales;
                    const uint8_t*    row_qs_base;
                    uint16_t*         row_out;

                    if (global_row < seg1) {
                        local_row   = global_row;
                        row_scales  = qkv_sc;
                        row_qs_base = qkv_qsp;
                        row_out     = qkv_out;
                    } else if (global_row < seg2) {
                        local_row   = global_row - seg1;
                        row_scales  = gate_sc;
                        row_qs_base = gate_qsp;
                        row_out     = gate_out;
                    } else if (global_row < seg3) {
                        local_row   = global_row - seg2;
                        row_scales  = alpha_sc;
                        row_qs_base = alpha_qsp;
                        row_out     = alpha_out;
                    } else {
                        local_row   = global_row - seg3;
                        row_scales  = beta_sc;
                        row_qs_base = beta_qsp;
                        row_out     = beta_out;
                    }

                    constexpr int BLOCKS_PER_ITER = VL / 32;  // = 16

                    simd<float, 8> partial_sums = 0.0f;
                    int acc_idx = 0;

                    for (int k_base = 0; k_base < ncols; k_base += VL) {
                        const int blk_base = k_base / 32;

                        // Load bf16 input and expand to f32 (same as bf16_in branch
                        // of submit_q4_0_soa_typed).
                        simd<float, VL> in_f;
                        #pragma unroll
                        for (int c = 0; c < VL / 64; c++) {
                            simd<uint16_t, 64> raw = block_load<uint16_t, 64>(
                                input_bf16 + k_base + c * 64);
                            simd<uint32_t, 64> bits = raw;
                            bits = bits << 16;
                            in_f.template select<64, 1>(c * 64) =
                                bits.template bit_cast_view<float>();
                        }

                        // Load Q4_0 packed nibbles: 16 bytes per block, 16 blocks per iter.
                        simd<uint8_t, VL/2> packed =
                            block_load<uint8_t, VL/2>(
                                row_qs_base + (size_t)local_row * blocks_per_row * 16
                                            + blk_base * 16);

                        // Load fp16 scales: one per block, 16 scales per iter.
                        simd<sycl::half, BLOCKS_PER_ITER> sc_h =
                            block_load<sycl::half, BLOCKS_PER_ITER>(
                                row_scales + (size_t)local_row * blocks_per_row + blk_base);

                        // Dequant to f32 weights.
                        simd<float, VL> w_f;
                        #pragma unroll
                        for (int b = 0; b < BLOCKS_PER_ITER; b++) {
                            sycl::half sh = sc_h[b];
                            float d = (float)sh;
                            auto p = packed.template select<16, 1>(b * 16);
                            simd<float, 16> lo = convert<float>(simd<int32_t, 16>(p & 0x0F)) - 8.0f;
                            simd<float, 16> hi = convert<float>(simd<int32_t, 16>((p >> 4) & 0x0F)) - 8.0f;
                            lo = lo * d;
                            hi = hi * d;
                            w_f.template select<16, 1>(b * 32 + 0)  = lo;
                            w_f.template select<16, 1>(b * 32 + 16) = hi;
                        }

                        float dot = reduce<float>(in_f * w_f, std::plus<>());
                        partial_sums[acc_idx] += dot;
                        acc_idx = (acc_idx + 1) & 0x7;
                    }

                    float result = reduce<float>(partial_sums, std::plus<>());
                    bfloat16 bv = static_cast<bfloat16>(result);
                    row_out[local_row] = sycl::bit_cast<uint16_t>(bv);
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] fused_gdn_4proj_q4_0_bf16 error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] fused_gdn_4proj_q4_0_bf16 error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] fused_gdn_4proj_q4_0_bf16 unknown foreign exception\n");
        return -3;
    }
}

extern "C" LAIATH_API
int laiath_fused_f32_add_rms_norm_bf16(
    uint16_t* hidden,           // [ncols] bf16, read+write
    const float* addend_f32,    // [ncols] f32 to add
    const float* weight,        // [ncols] f32 norm weight
    uint16_t* normed,           // [ncols] bf16 output
    int nrows, int ncols, float eps)
{
    try {
        auto& queue = get_queue();
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>(nrows),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    using namespace sycl::ext::intel::esimd;
                    const int row = (int)idx[0];
                    uint16_t* row_h = hidden + row * ncols;
                    const float* row_a = addend_f32 + row * ncols;
                    uint16_t* row_n = normed + row * ncols;

                    // sq_sum on bf16-rounded values. In-register round avoids
                    // store+reload (matches separate-kernel behavior exactly).
                    float sq_sum = 0.0f;
                    for (int c = 0; c < ncols; c += EPT) {
                        if (c + EPT <= ncols) {
                            simd<float, EPT> vh = bf16_load<EPT>(row_h + c);
                            simd<float, EPT> va = block_load<float, EPT>(row_a + c);
                            simd<float, EPT> sum = vh + va;
                            simd<uint32_t, EPT> bits = sum.template bit_cast_view<uint32_t>();
                            simd<uint32_t, EPT> rbias = ((bits >> 16) & 1) + 0x7FFF;
                            bits = (bits + rbias) & 0xFFFF0000u;
                            simd<float, EPT> rounded = bits.template bit_cast_view<float>();
                            simd<uint16_t, EPT> out = (bits >> 16);
                            block_store<uint16_t, EPT>(row_h + c, out);
                            sq_sum += detail::sum<float, float, EPT>(rounded * rounded);
                        } else {
                            for (int i = c; i < ncols; i++) {
                                float hv = static_cast<float>(sycl::bit_cast<bfloat16>(row_h[i]));
                                bfloat16 r = static_cast<bfloat16>(hv + row_a[i]);
                                row_h[i] = sycl::bit_cast<uint16_t>(r);
                                float s = static_cast<float>(r);
                                sq_sum += s * s;
                            }
                        }
                    }

                    float rms_inv = 1.0f / sycl::sqrt(sq_sum / (float)ncols + eps);

                    for (int c = 0; c < ncols; c += EPT) {
                        if (c + EPT <= ncols) {
                            simd<float, EPT> vh = bf16_load<EPT>(row_h + c);
                            simd<float, EPT> w = block_load<float, EPT>(weight + c);
                            bf16_store<EPT>(row_n + c, vh * rms_inv * w);
                        } else {
                            for (int i = c; i < ncols; i++) {
                                float v = static_cast<float>(sycl::bit_cast<bfloat16>(row_h[i]));
                                row_n[i] = sycl::bit_cast<uint16_t>(
                                    static_cast<bfloat16>(v * rms_inv * weight[i]));
                            }
                        }
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] fused_f32_add_rms_norm_bf16 error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] fused_f32_add_rms_norm_bf16 error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] fused_f32_add_rms_norm_bf16 unknown foreign exception\n");
        return -3;
    }
}
