// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Inkling-2-mini prefill MoE NVFP4 chunked grouped GEMM, bf16 in / bf16 out, DPAS
// (task 12-08-inkling-2-mini-enable-s1-perf, kernel_optimizer run
// s1p_prefill4k_moe_fp4_chunked_r7 node 6, config ROWS 8 / MT 4 / DQ_DPAS_INTERLEAVE 1, std GRF).
// New symbol only:
//   laiath_moe_fp4_chunked_prefill_bf16io(chunks, num_chunks, weight_base, expert_stride,
//                                         n_experts, scale, input, output, nrows, ncols, dtype)
// Same signature, layout and contract as laiath_esimd_moe_fp4_chunked_bf16io
// (esimd_moe_batched.cpp), which stays unchanged as the exact-path reference:
//   chunks i32 [num_chunks, 3] = (slot id, t0, nt); rows [t0, t0+nt)
//   weight: expert e row r at base + e*expert_stride + r*(ncols/64)*36 (NVFP4 dtype 40:
//           4 UE4M3 scale bytes, then 32 nibble bytes per 64-element block)
//   scale : nullable f32 [n_experts]; output row of expert e *= scale[e] after the K reduction
//   input bf16 [rows, ncols], output bf16 [rows, nrows]; slot id outside [0, n_experts) -> 0
//   returns -4 (nothing launched) on dtype != 40, ncols % 64 or nrows % 8.
//
// Work split: work-item = (chunk, 8 output rows) as a single-lane ESIMD thread. Per token pass
// (up to 4 16-token m-tiles, tail ladder 4 -> 2 -> 1) it walks the K blocks once: the 8 rows x 64
// NVFP4 block is loaded once, and per K16 group the activation B tiles of all m-tiles are gathered
// first (lsc_gather u32 x8 = VNNI), then the weight slice is dequantised to bf16 (fp16 bit build,
// exact) and fed to one dpas<8,8> per m-tile. So the weight dequant runs once per token pass instead
// of once per m-tile.
//
// NUMERICS: every routed row x every output row over the full K range (no row, block or expert
// skipping), exact bf16 dequant (E2M1 x UE4M3), f32 accumulation, bf16 output written once. Each
// accumulator receives its dpas in ascending (block, K16) order with no split-K and no atomics, so
// reruns are byte-identical (ULT: max_rel_err 0 vs the baseline kernel on gu4096, dn4096, gu2072).

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cstdio>
#include <cstdint>
#include "ffi.h"

using namespace sycl::ext::intel::esimd;

extern sycl::queue& get_queue();

namespace fp4cp {

using bf16 = sycl::ext::oneapi::bfloat16;

static constexpr int FP4_QK = 64;              // elements per NVFP4 block
static constexpr int NVFP4_BLOCK_BYTES = 36;   // 4 UE4M3 scale bytes + 32 nibble bytes
static constexpr int FP4_TM = 16;              // tokens per DPAS m-tile
static constexpr int ROWS = 8;                 // output rows per thread (one dpas A tile)
static constexpr int MT = 4;                   // m-tiles per token pass (ladder 4 -> 2 -> 1)

// Per-16-element block scale UE4M3(sb) as fp16 (bit 7 ignored, 0x7F -> 0).
// Exact: every UE4M3 value is fp16-representable.
template<int N>
static inline simd<sycl::half, N> fp4_block_scale(simd<uint32_t, N> sb) {
    simd<uint32_t, N> e = (sb >> 3) & 0xF;
    simd<uint32_t, N> m = sb & 7;
    simd<uint32_t, N> nb = ((e + 120u) << 23) | (m << 20);
    simd<float, N> v = nb.template bit_cast_view<float>();
    simd<float, N> sub = convert<float>(m) * (1.0f / 512.0f);
    v.merge(sub, e == 0);
    v.merge(simd<float, N>(0.0f), sb == 0x7F);
    return convert<sycl::half>(v);
}

// Dequantise one 8-row x K16 slice: q8 = 8 rows x 8 qs bytes (row-major), sv = per-element
// scale (8 rows x 16). Layout: K 0..7 = low nibbles of bytes 0..7, K 8..15 = high nibbles.
// The nibble is built as an fp16 E2M1 * 2^-14 bit pattern (subnormal covers e = 0), scaled by
// 2^14 and the block scale in fp16 (both exact), then converted to bf16 (exact).
static inline simd<bf16, 128> fp4_dq_slice(simd<uint8_t, 64> q8, simd<sycl::half, 128> sv) {
    const simd<uint16_t, 64> s = convert<uint16_t>(q8);
    simd<uint16_t, 128> h;
    auto h2 = h.template bit_cast_view<uint16_t, 8, 16>();
    h2.template select<8, 1, 8, 1>(0, 0) =
        ((s & (uint16_t)0x07) << 9) | ((s & (uint16_t)0x08) << 12);
    h2.template select<8, 1, 8, 1>(0, 8) =
        ((s & (uint16_t)0x70) << 5) | ((s & (uint16_t)0x80) << 8);
    const simd<sycl::half, 128> hv = h.template bit_cast_view<sycl::half>();
    simd<sycl::half, 128> x = hv * simd<sycl::half, 128>(sycl::half(16384.0f));
    x = x * sv;
    return convert<bf16>(simd<float, 128>(x));
}

// One token pass: MTP m-tiles (16*MTP tokens starting at tok0; rem tokens left, lanes past rem
// clamp to the last valid token and are never stored) x 8 rows.
template<int MTP>
static inline void fp4_pass(const uint8_t* wt, uint32_t row_bytes, int bpr, bool bad, float s_out,
                            const uint16_t* input, uint16_t* output, uint32_t ncols, uint32_t nrows,
                            uint32_t n_base, uint32_t tok0, int rem) SYCL_ESIMD_FUNCTION
{
    namespace xesimd = sycl::ext::intel::experimental::esimd;
    constexpr int BB = NVFP4_BLOCK_BYTES;
    constexpr int MTOK = FP4_TM * MTP;

    simd<uint32_t, MTOK> lane(0u, 1u);
    lane.merge(simd<uint32_t, MTOK>((uint32_t)(rem - 1)), lane >= (uint32_t)rem);
    simd<uint32_t, MTOK> m_off = (lane + tok0) * (ncols * (uint32_t)sizeof(uint16_t));

    simd<float, MTP * 128> acc(0.0f);
    if (!bad) {
        const simd<uint32_t, ROWS> sc_off = simd<uint32_t, ROWS>(0u, 1u) * row_bytes;
        for (int b = 0; b < bpr; b++) {
            const uint8_t* bp = wt + (uint32_t)b * (uint32_t)BB;
            simd<uint32_t, ROWS * 8> qd;
            #pragma unroll
            for (int n = 0; n < ROWS; n++)
                qd.template select<8, 1>(8 * n) = block_load<uint32_t, 8>(
                    (const uint32_t*)(bp + (uint32_t)n * row_bytes + 4u),
                    properties{alignment<4>});
            simd<uint32_t, ROWS> sd = gather<uint32_t, ROWS>((const uint32_t*)bp, sc_off);
            const simd<uint32_t, ROWS * 4> sb = convert<uint32_t>(
                simd<uint8_t, ROWS * 4>(sd.template bit_cast_view<uint8_t>()));
            simd<sycl::half, ROWS * 4> s32 = fp4_block_scale<ROWS * 4>(sb);
            auto q2 = qd.template bit_cast_view<uint8_t, ROWS, 32>();
            #pragma unroll
            for (int g = 0; g < 4; g++) {
                const uint32_t k_off = (uint32_t)((b * FP4_QK + 16 * g) * sizeof(uint16_t));
                // all MTP activation B tiles of this K16 step, loaded once
                simd<uint32_t, MTP * FP4_TM * 8> b_raw;
                #pragma unroll
                for (int t = 0; t < MTP; t++) {
                    const simd<uint32_t, FP4_TM> offs = m_off.template select<FP4_TM, 1>(FP4_TM * t) + k_off;
                    b_raw.template select<FP4_TM * 8, 1>(t * FP4_TM * 8) =
                        xesimd::lsc_gather<uint32_t, 8, xesimd::lsc_data_size::u32,
                            xesimd::cache_hint::cached, xesimd::cache_hint::cached,
                            FP4_TM, uint32_t>(reinterpret_cast<const uint32_t*>(input), offs);
                }
                simd<bf16, MTP * FP4_TM * 16> b_all = b_raw.template bit_cast_view<bf16>();
                // dequantise the 8 x K16 weight slice once, then MTP dpas on it
                const simd<bf16, 128> a = fp4_dq_slice(
                    simd<uint8_t, 64>(q2.template select<8, 1, 8, 1>(0, 8 * g)),
                    simd<sycl::half, 128>(s32.template replicate_vs_w_hs<8, 4, 16, 0>(g)));
                #pragma unroll
                for (int t = 0; t < MTP; t++) {
                    acc.template select<128, 1>(t * 128) =
                        xmx::dpas<8, 8, float, float, bf16, bf16>(
                            simd<float, 128>(acc.template select<128, 1>(t * 128)),
                            simd<bf16, FP4_TM * 16>(b_all.template select<FP4_TM * 16, 1>(t * FP4_TM * 16)),
                            a);
                }
            }
        }
    }
    // scale after the K reduction; store token-major rows of 8 bf16
    #pragma unroll
    for (int t = 0; t < MTP; t++) {
        simd<uint16_t, ROWS * FP4_TM> o;
        simd<bf16, 128> ob = convert<bf16>(acc.template select<128, 1>(t * 128) * s_out);
        o.template select<128, 1>(0) = ob.template bit_cast_view<uint16_t>();
        auto o2 = o.template bit_cast_view<uint16_t, ROWS, FP4_TM>();
        #pragma unroll
        for (int m = 0; m < FP4_TM; m++) {
            if (FP4_TM * t + m >= rem) break;
            const simd<uint16_t, ROWS> row = o2.template select<ROWS, 1, 1, 1>(0, m);
            block_store<uint16_t, ROWS>(
                output + (tok0 + (uint32_t)(FP4_TM * t + m)) * nrows + n_base, row);
        }
    }
}

static void submit(sycl::queue& q, const int* chunks, int num_chunks, const uint8_t* w_base,
                   long long expert_stride, int n_experts, const float* scale,
                   const uint16_t* input, uint16_t* output, int nrows, int ncols)
{
    const int bpr = ncols / FP4_QK;
    const uint32_t row_bytes = (uint32_t)bpr * NVFP4_BLOCK_BYTES;
    const int ntiles = nrows / ROWS;
    const bool has_scale = (scale != nullptr);
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<2>((size_t)num_chunks, (size_t)ntiles), [=](sycl::id<2> idx) SYCL_ESIMD_KERNEL {
            const int chunk = (int)idx[0];
            const uint32_t n_base = (uint32_t)idx[1] * ROWS;
            const int e  = chunks[chunk * 3 + 0];
            const int t0 = chunks[chunk * 3 + 1];
            const int nt = chunks[chunk * 3 + 2];
            if (nt <= 0) return;
            const bool bad = (e < 0 || e >= n_experts);
            const float s_out = (!bad && has_scale) ? scale[e] : 1.0f;
            const uint8_t* wt = w_base + (long long)(bad ? 0 : e) * expert_stride
                              + (long long)n_base * row_bytes;
            int m0 = 0;
            while (m0 < nt) {
                const int rem = nt - m0;
                const int tiles = (rem + FP4_TM - 1) / FP4_TM;
                const uint32_t tok0 = (uint32_t)(t0 + m0);
                if (tiles >= 3) {
                    fp4_pass<MT>(wt, row_bytes, bpr, bad, s_out, input, output,
                                 (uint32_t)ncols, (uint32_t)nrows, n_base, tok0, rem);
                    m0 += MT * FP4_TM;
                    continue;
                }
                if (tiles >= 2) {
                    fp4_pass<2>(wt, row_bytes, bpr, bad, s_out, input, output,
                                (uint32_t)ncols, (uint32_t)nrows, n_base, tok0, rem);
                    m0 += 2 * FP4_TM;
                    continue;
                }
                fp4_pass<1>(wt, row_bytes, bpr, bad, s_out, input, output,
                            (uint32_t)ncols, (uint32_t)nrows, n_base, tok0, rem);
                m0 += FP4_TM;
            }
        });
    });
}

}  // namespace fp4cp

extern "C" LAIATH_API
int laiath_moe_fp4_chunked_prefill_bf16io(
    const void* chunks_i32, int num_chunks,
    const void* weight_base, long long expert_stride, int n_experts, const float* scale,
    const uint16_t* input, uint16_t* output, int nrows, int ncols, int dtype)
{
    if (num_chunks <= 0 || nrows <= 0) return 0;
    if (dtype != 40 || ncols <= 0 || (ncols % fp4cp::FP4_QK) != 0 || (nrows % fp4cp::ROWS) != 0) return -4;
    try {
        auto& q = get_queue();
        fp4cp::submit(q, (const int*)chunks_i32, num_chunks, (const uint8_t*)weight_base,
                      expert_stride, n_experts, scale, input, output, nrows, ncols);
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] moe_fp4_chunked_prefill_bf16io error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] moe_fp4_chunked_prefill_bf16io error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] moe_fp4_chunked_prefill_bf16io unknown foreign exception\n");
        return -3;
    }
}
