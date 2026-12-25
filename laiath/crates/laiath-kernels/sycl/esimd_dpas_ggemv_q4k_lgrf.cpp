// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// R97o: Q4_K DPAS GGEMV — doubleGRF chunked kernel for MoE prefill at chunk=512.
//
// Mirrors the Q4_0 variant in esimd_dpas_moe_ggemm_lgrf.cpp but with Q4_K
// super-block dequant. Current scalar GGEMV
// (submit_q4_k_soa_bf16in_chunked in esimd_dequant_matvec.cpp) is BW-bound
// and runs at ~28% of peak (per unitrace at chunk=512). This DPAS variant
// targets Xe2 systolic array (8x8 dpas) for 4-8× compute speedup at
// moderate M (up to 16 tokens per chunk).
//
// Pattern (xe2-dpas-patterns Case 3 Usage 2):
//   - A-operand (math) = ACTIVATION [M=16 tokens × K]; gathered as bf16
//     via lsc_gather<u32, 8, N=16> (SOA gives DPAS b_tile VNNI directly).
//   - B-operand (math) = WEIGHT [N=8 cols × K]; per-super-block dequant:
//       for each 32-element sub-block s (s=0..7):
//         w[i] = d * sc[s] * nibble[i] - dmin * mn[s]
//     Two K-subs per sub-block (16 K-elements each), 8 sub-blocks per
//     super-block, 16 DPAS calls per super-block per N_TILE.
//   - DPAS<8,8,float,float,bf16,bf16>(acc, b_tile, a_tile):
//       acc[n*16 + m] = sum_k act[m,k] * weight[n,k]   (transposed)
//
// I/O contract (matches submit_q4_k_soa_bf16in_chunked):
//   chunks_i32 [num_chunks * 3]  : (eid, t0, nt)
//   d_base    : fp16 [E, N_total, K/256]   per-super-block scale
//   dmin_base : fp16 [E, N_total, K/256]   per-super-block min
//   sc_base   : u8   [E, N_total, K/256, 12]  packed sub-block scales
//   qs_base   : u8   [E, N_total, K/256, 128] packed nibbles (256/2=128 B)
//   input     : bf16 [total_hits, K]
//   output    : bf16 [total_hits, N_total]
//
// Q4_K nibble layout (per 256-element super-block):
//   qs[0..127] holds 256 nibbles. Sub-block s ∈ [0..7] occupies bytes
//   qs[(s*32)..((s+1)*32)] for s ∈ {0..3} (low nibble = sub-block s,
//   high nibble = sub-block s+4)... actually it's:
//     For 32-element pair (s_lo=2c, s_hi=2c+1) at byte offset c*32..c*32+31:
//       nibble_low  → sub-block s_lo (32 elements)
//       nibble_high → sub-block s_hi (32 elements)
//   So sub-block 0 lives in bytes 0..31 (low nibbles), sub-block 1 in
//   the high nibbles of those same bytes.
//
// This file is in the LGRF satellite DLL — built with -doubleGRF (256 GRF).

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cstdio>
#include <cstdint>

#if defined(_WIN32)
  #define LAIATH_LGRF_API __declspec(dllexport)
#else
  #define LAIATH_LGRF_API __attribute__((visibility("default")))
#endif

namespace esimd  = sycl::ext::intel::esimd;
namespace xesimd = sycl::ext::intel::experimental::esimd;
namespace xmx_ns = sycl::ext::intel::esimd::xmx;
using esimd::simd;
using esimd::block_load;
using esimd::block_store;
using fp16 = sycl::half;
using bf16 = sycl::ext::oneapi::bfloat16;

extern "C" __declspec(dllimport) void* laiath_get_active_queue_ptr(void);

static sycl::queue& get_lgrf_queue_q4k() {
    // Always re-fetch the shared queue pointer fresh on every call — it must
    // NOT be cached across calls, since laiath_gpu_shutdown()/laiath_gpu_init()
    // can delete and replace the underlying queue within the same process
    // (2nd GPU-init would otherwise leave a dangling cached pointer here).
    void* p = laiath_get_active_queue_ptr();
    if (p) { return *reinterpret_cast<sycl::queue*>(p); }
    // Fallback: lazily create our own queue only if the shared one is
    // unavailable. This own queue is fine to keep static/cached.
    static sycl::queue* q = nullptr;
    if (!q) {
        try {
            auto dev = sycl::device{sycl::gpu_selector_v};
            q = new sycl::queue{dev, {sycl::property::queue::in_order{}}};
        } catch (const sycl::exception& e) {
            std::fprintf(stderr, "[LAIATH-LGRF q4k_dpas] queue init: %s\n", e.what());
            return *reinterpret_cast<sycl::queue*>(0);
        }
    }
    return *q;
}

static constexpr int Q4K_BLK_K  = 256;  // super-block K
static constexpr int Q4K_QS     = 128;  // bytes of nibbles per super-block
static constexpr int Q4K_SC     = 12;   // bytes of packed sub-scales
static constexpr int M_TILE     = 16;   // DPAS Usage 2 M dim
static constexpr int N_TILE     = 8;    // DPAS Usage 2 N dim
static constexpr int K_SUB      = 16;   // DPAS K per call
static constexpr int Q4K_SUBS   = 8;    // sub-blocks per super-block (8 × 32 K)

// Decode Q4_K packed sub-scales (12 bytes → 8 sc + 8 mn floats).
//   See ggml Q4_K spec: 6-bit packed scales/mins.
//   Implementation matches decode_q4k_scales_inline in the scalar GGEMV.
ESIMD_INLINE void decode_q4k_scales_lgrf(
    const uint8_t* sc12, float sc[8], float mn[8])
{
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        sc[j] = (float)(sc12[j] & 63);
        mn[j] = (float)(sc12[j + 4] & 63);
    }
    #pragma unroll
    for (int j = 4; j < 8; j++) {
        int j4 = j - 4;
        sc[j] = (float)((sc12[j + 4] & 0x0F) | ((sc12[j4] >> 6) << 4));
        mn[j] = (float)((sc12[j + 4] >> 4)   | ((sc12[j  ] >> 6) << 4));
    }
}

// Helper: load one super-block's qs (128 bytes = 256 nibbles) for ONE
// N row and dequant to bf16 weights [256 K-elements] using d, dmin,
// sc[8], mn[8].
//
// Returns simd<bf16, 256> in row-major K order: w[0..31] = sub-block 0,
// w[32..63] = sub-block 1, etc.
ESIMD_INLINE simd<bf16, Q4K_BLK_K> dequant_q4k_one_row(
    const uint8_t* qs128,
    float d, float dmin,
    const float sc[8], const float mn[8])
{
    using namespace esimd;
    simd<uint8_t, 128> qs = block_load<uint8_t, 128>(qs128);
    simd<bf16, Q4K_BLK_K> w;
    #pragma unroll
    for (int c = 0; c < 4; c++) {
        // Bytes c*32..c*32+31:  low nibble → sub-block 2c, high → 2c+1.
        auto chunk = qs.template select<32, 1>(c * 32);
        simd<uint8_t, 32> lo_u = chunk & (uint8_t)0x0F;
        simd<uint8_t, 32> hi_u = chunk >> 4;
        const int s_lo = 2 * c;
        const int s_hi = 2 * c + 1;
        const float ds_lo = d * sc[s_lo];
        const float dm_lo = dmin * mn[s_lo];
        const float ds_hi = d * sc[s_hi];
        const float dm_hi = dmin * mn[s_hi];
        simd<float, 32> lo_f = lo_u;
        simd<float, 32> hi_f = hi_u;
        simd<float, 32> lo_w = lo_f * ds_lo - dm_lo;
        simd<float, 32> hi_w = hi_f * ds_hi - dm_hi;
        // Convert f32 → bf16 (for DPAS a_tile).
        w.template select<32, 1>(s_lo * 32) = simd<bf16, 32>(lo_w);
        w.template select<32, 1>(s_hi * 32) = simd<bf16, 32>(hi_w);
    }
    return w;
}

// Main DPAS GGEMV. For each chunk (eid, t0, nt) with nt ∈ [1..M_TILE]:
//   - acc[N_TILE × M_TILE] accumulates per N_TILE-column tile
//   - For each super-block (K/256 of them):
//       - Load 8 N-rows of qs (128B × 8 = 1KB) via 2D load
//       - Decode sc/mn for each of 8 N rows
//       - Dequant to bf16 weight tile [N_TILE, 256]
//       - Inner: 16 K-subs × DPAS<8,8,bf16,bf16>
//   - Store transposed bf16 [M_TILE × N_TILE]
extern "C" LAIATH_LGRF_API
int laiath_esimd_dpas_ggemv_q4_k_chunked_lgrf(
    const void* chunks_ptr, int num_chunks,
    const void* d_base,        // fp16 [E, N_total, K/256]
    const void* dmin_base,     // fp16
    const void* sc_base,       // u8   [E, N_total, K/256, 12]
    const void* qs_base,       // u8   [E, N_total, K/256, 128]
    const void* input_bf16,    // u16  [total_hits, K]
    void*       output_bf16,   // u16  [total_hits, N_total]
    int N_total, int K)
{
    if ((K % Q4K_BLK_K) != 0 || (N_total % N_TILE) != 0) {
        std::fprintf(stderr,
            "[LAIATH-LGRF q4k_dpas] unsupported shape N=%d K=%d\n",
            N_total, K);
        return -1;
    }
    if (num_chunks <= 0) return 0;

    try {
        auto& queue = get_lgrf_queue_q4k();
        const fp16*    d_arr     = reinterpret_cast<const fp16*>(d_base);
        const fp16*    dm_arr    = reinterpret_cast<const fp16*>(dmin_base);
        const uint8_t* sc_arr    = reinterpret_cast<const uint8_t*>(sc_base);
        const uint8_t* qs_arr    = reinterpret_cast<const uint8_t*>(qs_base);
        const uint16_t* input    = reinterpret_cast<const uint16_t*>(input_bf16);
        uint16_t*       output   = reinterpret_cast<uint16_t*>(output_bf16);
        const int*      chunks_i = reinterpret_cast<const int*>(chunks_ptr);

        const int blocks_per_row    = K / Q4K_BLK_K;       // super-blocks
        const int threads_per_chunk = N_total / N_TILE;
        const int total             = num_chunks * threads_per_chunk;

        // Per-expert strides (same as scalar SOA layout).
        const size_t stride_d_per_exp  = (size_t)N_total * blocks_per_row;       // fp16 elems
        const size_t stride_sc_per_exp = (size_t)N_total * blocks_per_row * Q4K_SC; // bytes
        const size_t stride_qs_per_exp = (size_t)N_total * blocks_per_row * Q4K_QS; // bytes

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::range<1>(total),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    using namespace esimd;
                    const int wid      = (int)idx[0];
                    const int tid      = wid % threads_per_chunk;
                    const int chunk_id = wid / threads_per_chunk;

                    const int eid = chunks_i[chunk_id * 3 + 0];
                    const int t0  = chunks_i[chunk_id * 3 + 1];
                    const int nt  = chunks_i[chunk_id * 3 + 2];
                    if (nt <= 0) return;

                    const int n_base = tid * N_TILE;

                    // Per-row bf16 gather offsets (M_TILE rows; rows past nt
                    // replicate last valid row — pollutes acc but excess rows
                    // are skipped at store).
                    simd<uint32_t, M_TILE> m_row_off;
                    #pragma unroll
                    for (int m = 0; m < M_TILE; m++) {
                        int row = (m < nt) ? (t0 + m) : (t0 + nt - 1);
                        m_row_off[m] = (uint32_t)((size_t)row * K * sizeof(uint16_t));
                    }

                    // Float accumulator: layout acc[ni*16 + mj] = C[mj, ni].
                    simd<float, N_TILE * M_TILE> acc(0.0f);

                    // Per-expert weight bases.
                    const fp16*    d_e   = d_arr  + (size_t)eid * stride_d_per_exp;
                    const fp16*    dm_e  = dm_arr + (size_t)eid * stride_d_per_exp;
                    const uint8_t* sc_e  = sc_arr + (size_t)eid * stride_sc_per_exp;
                    const uint8_t* qs_e  = qs_arr + (size_t)eid * stride_qs_per_exp;

                    for (int blk = 0; blk < blocks_per_row; blk++) {
                        // Decode sc/mn for each of N_TILE N rows + load d/dmin.
                        // Storing as fp16 weights packed [N_TILE, 256].
                        simd<bf16, N_TILE * Q4K_BLK_K> w_tile;
                        #pragma unroll
                        for (int nrow = 0; nrow < N_TILE; nrow++) {
                            const int n_idx = n_base + nrow;
                            const fp16*    d_p   = d_e   + (size_t)n_idx * blocks_per_row + blk;
                            const fp16*    dm_p  = dm_e  + (size_t)n_idx * blocks_per_row + blk;
                            const uint8_t* sc_p  = sc_e  + ((size_t)n_idx * blocks_per_row + blk) * Q4K_SC;
                            const uint8_t* qs_p  = qs_e  + ((size_t)n_idx * blocks_per_row + blk) * Q4K_QS;
                            const float    d_v   = (float)(*d_p);
                            const float    dm_v  = (float)(*dm_p);
                            float sc_f[8], mn_f[8];
                            decode_q4k_scales_lgrf(sc_p, sc_f, mn_f);
                            simd<bf16, Q4K_BLK_K> w_row =
                                dequant_q4k_one_row(qs_p, d_v, dm_v, sc_f, mn_f);
                            w_tile.template select<Q4K_BLK_K, 1>(nrow * Q4K_BLK_K) = w_row;
                        }

                        // Inner K-loop: 16 K-subs × DPAS.
                        #pragma unroll
                        for (int ksub = 0; ksub < (Q4K_BLK_K / K_SUB); ksub++) {
                            // Build a_tile [N_TILE, K_SUB] = w[N_TILE, ksub*16 : ksub*16+16].
                            simd<bf16, N_TILE * K_SUB> a_tile;
                            #pragma unroll
                            for (int nrow = 0; nrow < N_TILE; nrow++) {
                                a_tile.template select<K_SUB, 1>(nrow * K_SUB) =
                                    w_tile.template select<K_SUB, 1>(nrow * Q4K_BLK_K + ksub * K_SUB);
                            }

                            // Gather b_tile [M_TILE, K_SUB] from input via VNNI.
                            const uint32_t k_off_bytes =
                                (uint32_t)((blk * Q4K_BLK_K + ksub * K_SUB) * sizeof(uint16_t));
                            simd<uint32_t, M_TILE * 8> raw_u32 =
                                xesimd::lsc_gather<uint32_t, 8,
                                    xesimd::lsc_data_size::u32,
                                    xesimd::cache_hint::cached,
                                    xesimd::cache_hint::cached,
                                    M_TILE, uint32_t>(
                                    reinterpret_cast<const uint32_t*>(input),
                                    m_row_off + k_off_bytes);
                            simd<bf16, M_TILE * K_SUB> b_tile =
                                raw_u32.template bit_cast_view<bf16>();

                            acc = xmx_ns::dpas<8, 8, float, float, bf16, bf16>(
                                acc, b_tile, a_tile);
                        }
                    }  // blk

                    // Transpose & store: per-row block_store<u16, 8>.
                    simd<bf16, N_TILE * M_TILE> acc_bf = convert<bf16>(acc);
                    simd<uint16_t, N_TILE * M_TILE> acc_u16 =
                        acc_bf.template bit_cast_view<uint16_t>();
                    #pragma unroll
                    for (int mj = 0; mj < M_TILE; mj++) {
                        if (mj >= nt) break;
                        simd<uint16_t, N_TILE> row;
                        #pragma unroll
                        for (int ni = 0; ni < N_TILE; ni++) {
                            row[ni] = acc_u16[ni * M_TILE + mj];
                        }
                        block_store<uint16_t, N_TILE>(
                            output + (size_t)(t0 + mj) * N_total + n_base, row);
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH-LGRF q4k_dpas] error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH-LGRF q4k_dpas] error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH-LGRF q4k_dpas] unknown foreign exception\n");
        return -3;
    }
}
