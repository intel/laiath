// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// ============================================================================
// esimd_dequant_matvec_q4_k_soa_bf16in_m_hoist.cpp
//
// Bit-identical, faster drop-in replacement for
// `laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m`
// (esimd_dequant_matvec.cpp), wired via kernel_optimizer run
// qwen38-verify-q4k-gateup-l1-002 (base_node_id=1, verify_node3).
//
// NAMING NOTE: the Input Contract's `meta.kernel.name` for this run
// ("esimd_dequant_matvec_q4_k_soa_bf16in_m") is IDENTICAL to the baseline's
// own bare function name -- this candidate is an in-place optimization of
// the exact same op/shape family, not a differently-named alternative
// kernel. Applying the usual `laiath_<kernel.name>` rename verbatim would
// therefore collide with the baseline's own already-exported C symbol
// (duplicate extern "C" symbol, link error) since both live in the same
// `laiath_kernels` cdylib. integration_agent disambiguates by appending
// `_hoist` (matching the internal template name the candidate source
// itself already uses: `submit_q4_k_soa_bf16in_m_hoist`) -- the exported
// symbol is `laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m_hoist`.
//
// DELTA vs baseline `submit_q4_k_soa_bf16in_m` (dequant loop-nest interchange,
// verified bit-identical by verify_agent, node1+node3):
//   1. (node 1) k -> mi -> b  =>  k -> b -> dequant-once -> mi: the Q4_K
//      dequant (36 M-invariant ALU ops/block) is computed ONCE per weight
//      block per K-chunk instead of once per M-token.
//   2. (node 3, this file) the per-block scale/d/dmin metadata path is
//      batched: one block_load<uint8_t, BLOCKS_PER_ITER*12> for the packed
//      6-bit scales and one block_load<sycl::half, BLOCKS_PER_ITER> each for
//      d/dmin per K-chunk, replacing BLOCKS_PER_ITER*14 scalar sub-dword
//      global sends; the 6-bit scale/min unpack is re-expressed as vectorized
//      simd<uint8_t,4> mask/shift/convert ops instead of scalar ops.
// BIT-IDENTITY: every sc[j]/mn[j] is a small exactly-representable integer
// (0..63) whose vectorized unpack (&63, &0x0F, >>4, >>6, <<4, |) yields the
// IDENTICAL bit pattern as the baseline's scalar decode_q4k_scales_inline --
// only WHERE the metadata bytes come from and HOW the 6-bit fields are
// unpacked changed, never any float arithmetic or accumulation order. VL,
// K_SPLIT, ROWS=4, the 8x32-wide FMA order (lo0,hi0,lo1,hi1,lo2,hi2,lo3,hi3),
// the monolithic sum<float,float,32>, and the SLM reduce are all untouched
// from the baseline.
//
// VERIFIED SHAPE: nrows=17408, ncols=5120 (20 blocks/row, VL=512/K_SPLIT=2
// branch), m=3 -- the Qwen3.8-27B-Q4_K_M MTP verify-phase dense-FFN gate/up
// projection shape (test_perf_sweep_qwen38_mtp[1k]). The dispatch below
// mirrors the baseline's own `dispatch_q4_k_bf16in_m`/
// `laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m` VL/K_SPLIT/M_MAX branch
// structure exactly (same transformation applied uniformly across the same
// template parameterization the baseline already instantiates).
//
// CORRECTNESS COVERAGE: kernel_optimizer's verify_agent ULT only exercised
// (VL=512,K_SPLIT=2,M_MAX<=4). `tests/q4k_hoist_bit_identity_test.rs` closes
// that gap: bitwise (to_bits) hoist-vs-baseline parity over all 4 VL/K_SPLIT
// bands x all 5 M_MAX buckets (m in {1,2,3,4,8,15}) x even/ragged nrows
// (17408/17410), R2R x2 per point = 48 grid points.
// PERF COVERAGE: the 1.344x number is m=3 (M_MAX=4) only. M_MAX=8/15 keep the
// 8*BLOCKS_PER_ITER dequant simd<float,32> cache live across the whole mi
// loop (+~32 GRF over the baseline on top of M_MAX acc_v), so those bands are
// correctness-verified but NOT perf-verified -- re-measure before assuming a
// win at m>4.
// ============================================================================

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cstdio>
#include <cstdint>
#include "ffi.h"

using namespace sycl::ext::intel::esimd;

extern sycl::queue& get_queue();

static constexpr int QK_K_HOIST = 256;

// Vectorized decode of ONE Q4_K block's 12 packed 6-bit scale bytes into 8
// sc[] and 8 mn[] floats. Bit-identical to the baseline's scalar
// decode_q4k_scales_inline.
static inline void decode_q4k_scales_vec_hoist(simd<uint8_t, 12> b12, float sc[8], float mn[8]) {
    simd<uint8_t, 4> s0_3  = b12.select<4, 1>(0);
    simd<uint8_t, 4> s4_7  = b12.select<4, 1>(4);
    simd<uint8_t, 4> s8_11 = b12.select<4, 1>(8);

    simd<uint8_t, 4> sc03 = s0_3 & (uint8_t)63;
    simd<uint8_t, 4> mn03 = s4_7 & (uint8_t)63;
    simd<uint8_t, 4> sc47 = (s8_11 & (uint8_t)0x0F) | simd<uint8_t, 4>((s0_3 >> 6) << 4);
    simd<uint8_t, 4> mn47 = (s8_11 >> 4)            | simd<uint8_t, 4>((s4_7 >> 6) << 4);

    simd<float, 4> sc03_f = convert<float>(simd<int32_t, 4>(sc03));
    simd<float, 4> mn03_f = convert<float>(simd<int32_t, 4>(mn03));
    simd<float, 4> sc47_f = convert<float>(simd<int32_t, 4>(sc47));
    simd<float, 4> mn47_f = convert<float>(simd<int32_t, 4>(mn47));

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        sc[j]     = sc03_f[j];
        mn[j]     = mn03_f[j];
        sc[j + 4] = sc47_f[j];
        mn[j + 4] = mn47_f[j];
    }
}

// Dequantize ONE Q4_K 256-weight super-block into the 8 lo/hi simd<float,32>
// chunks. Identical decomposition/expressions to the baseline's
// q4k_block_dequant, taking already-decoded sc[8]/mn[8].
static inline void q4k_block_dequant_from_sc_hoist(
    simd<uint8_t, 64> qs_a,
    simd<uint8_t, 64> qs_b,
    const float sc[8], const float mn[8],
    float d_val, float dmin_val,
    simd<float, 32>& lo0, simd<float, 32>& hi0,
    simd<float, 32>& lo1, simd<float, 32>& hi1,
    simd<float, 32>& lo2, simd<float, 32>& hi2,
    simd<float, 32>& lo3, simd<float, 32>& hi3)
{
    {
        simd<uint8_t, 32> packed = qs_a.select<32, 1>(0);
        lo0 = convert<float>(simd<int32_t, 32>(packed & 0x0F));
        hi0 = convert<float>(simd<int32_t, 32>((packed >> 4) & 0x0F));
        lo0 = lo0 * (d_val * sc[0]) - dmin_val * mn[0];
        hi0 = hi0 * (d_val * sc[1]) - dmin_val * mn[1];
    }
    {
        simd<uint8_t, 32> packed = qs_a.select<32, 1>(32);
        lo1 = convert<float>(simd<int32_t, 32>(packed & 0x0F));
        hi1 = convert<float>(simd<int32_t, 32>((packed >> 4) & 0x0F));
        lo1 = lo1 * (d_val * sc[2]) - dmin_val * mn[2];
        hi1 = hi1 * (d_val * sc[3]) - dmin_val * mn[3];
    }
    {
        simd<uint8_t, 32> packed = qs_b.select<32, 1>(0);
        lo2 = convert<float>(simd<int32_t, 32>(packed & 0x0F));
        hi2 = convert<float>(simd<int32_t, 32>((packed >> 4) & 0x0F));
        lo2 = lo2 * (d_val * sc[4]) - dmin_val * mn[4];
        hi2 = hi2 * (d_val * sc[5]) - dmin_val * mn[5];
    }
    {
        simd<uint8_t, 32> packed = qs_b.select<32, 1>(32);
        lo3 = convert<float>(simd<int32_t, 32>(packed & 0x0F));
        hi3 = convert<float>(simd<int32_t, 32>((packed >> 4) & 0x0F));
        lo3 = lo3 * (d_val * sc[6]) - dmin_val * mn[6];
        hi3 = hi3 * (d_val * sc[7]) - dmin_val * mn[7];
    }
}

// FMA the already-dequantized block against ONE mi's 256 input floats.
// Same accumulation order as the baseline's q4k_block_fma_accum.
static inline void q4k_block_fma_accum_hoist(
    simd<float, 32> lo0, simd<float, 32> hi0,
    simd<float, 32> lo1, simd<float, 32> hi1,
    simd<float, 32> lo2, simd<float, 32> hi2,
    simd<float, 32> lo3, simd<float, 32> hi3,
    simd<float, 64> in0,
    simd<float, 64> in1,
    simd<float, 64> in2,
    simd<float, 64> in3,
    simd<float, 32>& acc)
{
    acc += lo0 * in0.select<32, 1>(0);
    acc += hi0 * in0.select<32, 1>(32);
    acc += lo1 * in1.select<32, 1>(0);
    acc += hi1 * in1.select<32, 1>(32);
    acc += lo2 * in2.select<32, 1>(0);
    acc += hi2 * in2.select<32, 1>(32);
    acc += lo3 * in3.select<32, 1>(0);
    acc += hi3 * in3.select<32, 1>(32);
}

// Multi-M Q4_K SOA GEMV (bf16 input, f32 output). Same loop-nest interchange
// as the baseline node-1 hoist (k -> b -> dequant-once -> mi-FMA), plus the
// batched metadata path (node 3) described above.
template<int ROWS, int VL, int K_SPLIT, int M_MAX>
static inline void submit_q4_k_soa_bf16in_m_hoist(
    sycl::queue& queue,
    const sycl::half* d_base,
    const sycl::half* dmin_base,
    const uint8_t*    scales_base,
    const uint8_t*    qs_base,
    const uint16_t*   input,    // [M, ncols]
    float*            output,   // [M, nrows]
    int nrows, int ncols, int m)
{
    static_assert(VL == 256 || VL == 512, "Q4_K bf16in_m_hoist only supports VL=256 or VL=512");
    constexpr int BLOCKS_PER_ITER = VL / QK_K_HOIST;

    const int blocks_per_row = ncols / QK_K_HOIST;
    const int K_PER_THREAD   = ncols / K_SPLIT;
    const int num_groups     = (nrows + ROWS - 1) / ROWS;
    const int local_size     = ROWS * K_SPLIT;
    const int global_size    = num_groups * local_size;

    queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(global_size, local_size),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                constexpr int SLM_SIZE = ROWS * K_SPLIT * M_MAX * (int)sizeof(float);
                slm_init(SLM_SIZE);

                const int local_id = (int)it.get_local_id(0);
                const int group_id = (int)it.get_group(0);
                const int n_start  = group_id * ROWS;
                if (n_start >= nrows) return;

                const int k_tid   = local_id % K_SPLIT;
                const int row_tid = local_id / K_SPLIT;

                simd<float, 32> acc_v[M_MAX];
                #pragma unroll
                for (int mi = 0; mi < M_MAX; mi++) acc_v[mi] = 0.0f;

                if (row_tid < ROWS) {
                    const int n = n_start + row_tid;
                    if (n < nrows) {
                        const int k_start = k_tid * K_PER_THREAD;
                        const int k_end   = k_start + K_PER_THREAD;

                        for (int k_base = k_start; k_base < k_end; k_base += VL) {
                            const int blk_base = k_base / QK_K_HOIST;

                            // Batched metadata loads (node 3): one block_load
                            // each for the packed scales (BLOCKS_PER_ITER*12
                            // contiguous bytes) and for d/dmin
                            // (BLOCKS_PER_ITER contiguous halves), instead of
                            // BLOCKS_PER_ITER * 14 scalar sub-dword global
                            // sends.
                            const uint8_t* sc_blk_ptr =
                                scales_base + (size_t)n * blocks_per_row * 12 + blk_base * 12;
                            simd<uint8_t, BLOCKS_PER_ITER * 12> scales_vec =
                                block_load<uint8_t, BLOCKS_PER_ITER * 12>(
                                    sc_blk_ptr, properties{alignment<1>});

                            const sycl::half* d_blk_ptr =
                                d_base + (size_t)n * blocks_per_row + blk_base;
                            const sycl::half* dmin_blk_ptr =
                                dmin_base + (size_t)n * blocks_per_row + blk_base;
                            simd<sycl::half, BLOCKS_PER_ITER> d_vec_h =
                                block_load<sycl::half, BLOCKS_PER_ITER>(
                                    d_blk_ptr, properties{alignment<2>});
                            simd<sycl::half, BLOCKS_PER_ITER> dmin_vec_h =
                                block_load<sycl::half, BLOCKS_PER_ITER>(
                                    dmin_blk_ptr, properties{alignment<2>});
                            simd<float, BLOCKS_PER_ITER> d_vec    = d_vec_h;
                            simd<float, BLOCKS_PER_ITER> dmin_vec = dmin_vec_h;

                            // Weight load once per K-chunk (node 1, amortized
                            // across M).
                            simd<uint8_t, 64> qs_a_cache[BLOCKS_PER_ITER];
                            simd<uint8_t, 64> qs_b_cache[BLOCKS_PER_ITER];

                            #pragma unroll
                            for (int b = 0; b < BLOCKS_PER_ITER; b++) {
                                const int blk = blk_base + b;
                                const uint8_t* qs_p = qs_base + (size_t)n * blocks_per_row * 128 + blk * 128;
                                qs_a_cache[b] = block_load<uint8_t, 64>(qs_p + 0);
                                qs_b_cache[b] = block_load<uint8_t, 64>(qs_p + 64);
                            }

                            // Dequantize each of the BLOCKS_PER_ITER blocks
                            // exactly ONCE per K-chunk (M-invariant, node 1),
                            // decoding sc/mn from the vectorized batched
                            // loads above.
                            simd<float, 32> lo0_c[BLOCKS_PER_ITER], hi0_c[BLOCKS_PER_ITER];
                            simd<float, 32> lo1_c[BLOCKS_PER_ITER], hi1_c[BLOCKS_PER_ITER];
                            simd<float, 32> lo2_c[BLOCKS_PER_ITER], hi2_c[BLOCKS_PER_ITER];
                            simd<float, 32> lo3_c[BLOCKS_PER_ITER], hi3_c[BLOCKS_PER_ITER];

                            #pragma unroll
                            for (int b = 0; b < BLOCKS_PER_ITER; b++) {
                                float sc[8], mn[8];
                                decode_q4k_scales_vec_hoist(scales_vec.template select<12, 1>(b * 12), sc, mn);
                                const float d_val    = d_vec[b];
                                const float dmin_val = dmin_vec[b];
                                q4k_block_dequant_from_sc_hoist(
                                    qs_a_cache[b], qs_b_cache[b], sc, mn, d_val, dmin_val,
                                    lo0_c[b], hi0_c[b], lo1_c[b], hi1_c[b],
                                    lo2_c[b], hi2_c[b], lo3_c[b], hi3_c[b]);
                            }

                            using sycl::ext::oneapi::bfloat16;
                            #pragma unroll
                            for (int mi = 0; mi < M_MAX; mi++) {
                                if (mi >= m) break;

                                #pragma unroll
                                for (int b = 0; b < BLOCKS_PER_ITER; b++) {
                                    const bfloat16* ib = reinterpret_cast<const bfloat16*>(
                                        input + (size_t)mi * ncols + k_base + b * QK_K_HOIST);
                                    simd<float, 64> x0 = block_load<bfloat16, 64>(ib + 0 * 64);
                                    simd<float, 64> x1 = block_load<bfloat16, 64>(ib + 1 * 64);
                                    simd<float, 64> x2 = block_load<bfloat16, 64>(ib + 2 * 64);
                                    simd<float, 64> x3 = block_load<bfloat16, 64>(ib + 3 * 64);

                                    q4k_block_fma_accum_hoist(
                                        lo0_c[b], hi0_c[b], lo1_c[b], hi1_c[b],
                                        lo2_c[b], hi2_c[b], lo3_c[b], hi3_c[b],
                                        x0, x1, x2, x3, acc_v[mi]);
                                }
                            }
                        }
                    }
                }

                #pragma unroll
                for (int mi = 0; mi < M_MAX; mi++) {
                    if (mi >= m) break;
                    float s = detail::sum<float, float, 32>(acc_v[mi]);
                    uint32_t slm_off =
                        ((row_tid * M_MAX + mi) * K_SPLIT + k_tid) * (uint32_t)sizeof(float);
                    simd<float, 1> sv = s;
                    slm_block_store<float, 1>(slm_off, sv);
                }
                barrier();

                if (k_tid == 0 && row_tid < ROWS) {
                    const int n = n_start + row_tid;
                    if (n < nrows) {
                        #pragma unroll
                        for (int mi = 0; mi < M_MAX; mi++) {
                            if (mi >= m) break;
                            uint32_t slm_base =
                                (row_tid * M_MAX + mi) * K_SPLIT * (uint32_t)sizeof(float);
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
                            ((float*)output)[(size_t)mi * nrows + n] = result;
                        }
                    }
                }
            });
    });
}

// Dispatch across M_MAX buckets -- mirrors the baseline's
// dispatch_q4_k_bf16in_m exactly (same VL/K_SPLIT template args reaching
// here), just instantiating submit_q4_k_soa_bf16in_m_hoist instead of
// submit_q4_k_soa_bf16in_m.
template<int VL, int K_SPLIT>
static inline int dispatch_q4_k_bf16in_m_hoist(
    sycl::queue& queue,
    const sycl::half* d, const sycl::half* dmin,
    const uint8_t* sc, const uint8_t* qs,
    const uint16_t* input, float* output,
    int nrows, int ncols, int m)
{
    if (m <= 2) {
        submit_q4_k_soa_bf16in_m_hoist<4, VL, K_SPLIT, 2>(queue, d, dmin, sc, qs, input, output, nrows, ncols, m);
    } else if (m <= 4) {
        submit_q4_k_soa_bf16in_m_hoist<4, VL, K_SPLIT, 4>(queue, d, dmin, sc, qs, input, output, nrows, ncols, m);
    } else if (m <= 8) {
        submit_q4_k_soa_bf16in_m_hoist<4, VL, K_SPLIT, 8>(queue, d, dmin, sc, qs, input, output, nrows, ncols, m);
    } else {
        submit_q4_k_soa_bf16in_m_hoist<4, VL, K_SPLIT, 15>(queue, d, dmin, sc, qs, input, output, nrows, ncols, m);
    }
    return 0;
}

// Public FFI: Q4_K SOA bf16 input [m, ncols] -> f32 output [m, nrows].
// `_hoist` disambiguation suffix per the file-header note above -- this is
// NOT the baseline symbol, but it IS what laiath-engine-base's
// quant_matvec_bf16in_kq_m dispatches to for Q4_K by default.
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m_hoist(
    const void* d_base,
    const void* dmin_base,
    const void* scales_base,
    const void* qs_base,
    const uint16_t* input,
    float* output,
    int nrows, int ncols, int m)
{
    try {
        if (m <= 0 || m > 15) return -1;
        // Mirror the baseline's m==1 delegation to the seq=1 kernel verbatim, so
        // hoist and baseline dispatch semantics are identical for m==1.
        if (m == 1) {
            return laiath_esimd_dequant_matvec_q4_k_soa_bf16in(
                d_base, dmin_base, scales_base, qs_base, input, output, nrows, ncols);
        }
        auto& queue = get_queue();
        const sycl::half* d    = (const sycl::half*)d_base;
        const sycl::half* dmin = (const sycl::half*)dmin_base;
        const uint8_t*    sc   = (const uint8_t*)scales_base;
        const uint8_t*    qs   = (const uint8_t*)qs_base;

        // INVARIANT for the batched metadata block_load<BLOCKS_PER_ITER*12>:
        // the K-loop must never straddle the end of a row, i.e.
        // (ncols/K_SPLIT) % VL == 0  <=>  ncols % (VL*K_SPLIT) == 0. Each band
        // predicate below IS that check -- its modulus is exactly VL*K_SPLIT
        // (2048=512*4, 1024=512*2, 512=512*1, 256=256*1) -- so blk_base +
        // BLOCKS_PER_ITER <= blocks_per_row holds on every iteration and the
        // batched load can never read past the row.
        if (ncols >= 4096 && (ncols % 2048) == 0) {
            return dispatch_q4_k_bf16in_m_hoist<512, 4>(queue, d, dmin, sc, qs, input, output, nrows, ncols, m);
        } else if (ncols >= 1024 && (ncols % 1024) == 0) {
            return dispatch_q4_k_bf16in_m_hoist<512, 2>(queue, d, dmin, sc, qs, input, output, nrows, ncols, m);
        } else if (ncols >= 512 && (ncols % 512) == 0) {
            return dispatch_q4_k_bf16in_m_hoist<512, 1>(queue, d, dmin, sc, qs, input, output, nrows, ncols, m);
        } else if (ncols >= 256 && (ncols % 256) == 0) {
            return dispatch_q4_k_bf16in_m_hoist<256, 1>(queue, d, dmin, sc, qs, input, output, nrows, ncols, m);
        } else {
            std::fprintf(stderr, "[LAIATH] q4_k_soa_bf16in_m_hoist: unsupported ncols=%d\n", ncols);
            return -1;
        }
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q4_k_soa_bf16in_m_hoist error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q4_k_soa_bf16in_m_hoist error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q4_k_soa_bf16in_m_hoist unknown foreign exception\n");
        return -3;
    }
}
