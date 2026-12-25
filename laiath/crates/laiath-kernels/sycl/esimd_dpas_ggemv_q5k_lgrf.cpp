// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// R97p: Q5_K DPAS GGEMV — doubleGRF chunked kernel for MoE prefill (down).
//
// Mirrors esimd_dpas_ggemv_q4k_lgrf.cpp but with Q5_K super-block dequant.
// Used by Qwen3.6-Q4_K_M MoE down projection (gate/up are Q4_K, down is Q5_K).
//
// Q5_K super-block layout (256 K elements, 192 bytes total per super-block):
//   d         : fp16  super-block scale
//   dmin      : fp16  super-block min
//   sc[12]    : u8    packed 8 × 6-bit sub-block scales + 8 × 6-bit sub-block mins
//   qh[32]    : u8    one bit per element high-bit (256 bits = 32 bytes)
//   qs[128]   : u8    256 nibbles (low + high in same byte for sub-block pairs)
//
// Dequant for sub-block s (32 elements):
//   weight[i] = d * sc[s] * (nibble[i] | (qh_bit[s,i] << 4)) - dmin * mn[s]
//
// The qs/qh packing for chunk c ∈ {0..3} (bytes c*32 .. c*32+31):
//   sub-block 2c+0 (low):  nibble = qs_byte & 0x0F, qh_bit = (qh_v >> (2c+0)) & 1
//   sub-block 2c+1 (high): nibble = qs_byte >> 4,   qh_bit = (qh_v >> (2c+1)) & 1
//
// Same DPAS pipeline as Q4_K: M_TILE=16, N_TILE=8, K_SUB=16,
// dpas<8,8,float,float,bf16,bf16>. 16 DPAS calls per super-block per N_TILE.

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

static sycl::queue& get_lgrf_queue_q5k() {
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
            std::fprintf(stderr, "[LAIATH-LGRF q5k_dpas] queue init: %s\n", e.what());
            return *reinterpret_cast<sycl::queue*>(0);
        }
    }
    return *q;
}

static constexpr int Q5K_BLK_K  = 256;  // super-block K
static constexpr int Q5K_QS     = 128;  // bytes of nibbles per super-block
static constexpr int Q5K_QH     = 32;   // bytes of high-bit per super-block
static constexpr int Q5K_SC     = 12;   // bytes of packed sub-scales
static constexpr int M_TILE     = 16;   // DPAS Usage 2 M dim
static constexpr int N_TILE     = 8;    // DPAS Usage 2 N dim
static constexpr int K_SUB      = 16;   // DPAS K per call

// Q4_K-style packed sub-scales decoder (Q5_K reuses the SAME 12-byte format).
ESIMD_INLINE void decode_q5k_scales_lgrf(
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

// Dequant ONE super-block (256 K elements) for ONE N row.
// Returns simd<bf16, 256> in row-major K order: w[s*32 + i] = sub-block s element i.
ESIMD_INLINE simd<bf16, Q5K_BLK_K> dequant_q5k_one_row(
    const uint8_t* qs128,
    const uint8_t* qh32,
    float d, float dmin,
    const float sc[8], const float mn[8])
{
    using namespace esimd;
    simd<uint8_t, 128> qs = block_load<uint8_t, 128>(qs128);
    simd<uint8_t, 32>  qh = block_load<uint8_t, 32> (qh32);
    simd<bf16, Q5K_BLK_K> w;
    #pragma unroll
    for (int c = 0; c < 4; c++) {
        // qs bytes c*32..c*32+31: low nibble → sub-block 2c, high → 2c+1.
        auto chunk = qs.template select<32, 1>(c * 32);
        simd<uint8_t, 32> lo_nib = chunk & (uint8_t)0x0F;
        simd<uint8_t, 32> hi_nib = chunk >> 4;
        // qh bits: (2c) for lo, (2c+1) for hi.
        simd<uint8_t, 32> qh_lo = (qh >> (2 * c    )) & (uint8_t)0x01;
        simd<uint8_t, 32> qh_hi = (qh >> (2 * c + 1)) & (uint8_t)0x01;
        // 5-bit weight: nibble | (qh_bit << 4) — range 0..31.
        simd<uint8_t, 32> w_lo_u = lo_nib | (qh_lo << 4);
        simd<uint8_t, 32> w_hi_u = hi_nib | (qh_hi << 4);
        const int s_lo = 2 * c;
        const int s_hi = 2 * c + 1;
        const float ds_lo = d * sc[s_lo];
        const float dm_lo = dmin * mn[s_lo];
        const float ds_hi = d * sc[s_hi];
        const float dm_hi = dmin * mn[s_hi];
        simd<float, 32> lo_f = w_lo_u;
        simd<float, 32> hi_f = w_hi_u;
        simd<float, 32> lo_w = lo_f * ds_lo - dm_lo;
        simd<float, 32> hi_w = hi_f * ds_hi - dm_hi;
        w.template select<32, 1>(s_lo * 32) = simd<bf16, 32>(lo_w);
        w.template select<32, 1>(s_hi * 32) = simd<bf16, 32>(hi_w);
    }
    return w;
}

extern "C" LAIATH_LGRF_API
int laiath_esimd_dpas_ggemv_q5_k_chunked_lgrf(
    const void* chunks_ptr, int num_chunks,
    const void* d_base,        // fp16 [E, N_total, K/256]
    const void* dmin_base,     // fp16
    const void* sc_base,       // u8   [E, N_total, K/256, 12]
    const void* qh_base,       // u8   [E, N_total, K/256, 32]
    const void* qs_base,       // u8   [E, N_total, K/256, 128]
    const void* input_bf16,    // u16  [total_hits, K]
    void*       output_bf16,   // u16  [total_hits, N_total]
    int N_total, int K)
{
    if ((K % Q5K_BLK_K) != 0 || (N_total % N_TILE) != 0) {
        std::fprintf(stderr,
            "[LAIATH-LGRF q5k_dpas] unsupported shape N=%d K=%d\n",
            N_total, K);
        return -1;
    }
    if (num_chunks <= 0) return 0;

    try {
        auto& queue = get_lgrf_queue_q5k();
        const fp16*    d_arr     = reinterpret_cast<const fp16*>(d_base);
        const fp16*    dm_arr    = reinterpret_cast<const fp16*>(dmin_base);
        const uint8_t* sc_arr    = reinterpret_cast<const uint8_t*>(sc_base);
        const uint8_t* qh_arr    = reinterpret_cast<const uint8_t*>(qh_base);
        const uint8_t* qs_arr    = reinterpret_cast<const uint8_t*>(qs_base);
        const uint16_t* input    = reinterpret_cast<const uint16_t*>(input_bf16);
        uint16_t*       output   = reinterpret_cast<uint16_t*>(output_bf16);
        const int*      chunks_i = reinterpret_cast<const int*>(chunks_ptr);

        const int blocks_per_row    = K / Q5K_BLK_K;
        const int threads_per_chunk = N_total / N_TILE;
        const int total             = num_chunks * threads_per_chunk;

        // Per-expert strides (same as scalar SOA layout for Q5_K).
        const size_t stride_d_per_exp  = (size_t)N_total * blocks_per_row;          // fp16 elems
        const size_t stride_sc_per_exp = (size_t)N_total * blocks_per_row * Q5K_SC; // bytes
        const size_t stride_qh_per_exp = (size_t)N_total * blocks_per_row * Q5K_QH; // bytes
        const size_t stride_qs_per_exp = (size_t)N_total * blocks_per_row * Q5K_QS; // bytes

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
                    // replicate last valid row).
                    simd<uint32_t, M_TILE> m_row_off;
                    #pragma unroll
                    for (int m = 0; m < M_TILE; m++) {
                        int row = (m < nt) ? (t0 + m) : (t0 + nt - 1);
                        m_row_off[m] = (uint32_t)((size_t)row * K * sizeof(uint16_t));
                    }

                    // Float accumulator: layout acc[ni*16 + mj] = C[mj, ni].
                    simd<float, N_TILE * M_TILE> acc(0.0f);

                    const fp16*    d_e   = d_arr  + (size_t)eid * stride_d_per_exp;
                    const fp16*    dm_e  = dm_arr + (size_t)eid * stride_d_per_exp;
                    const uint8_t* sc_e  = sc_arr + (size_t)eid * stride_sc_per_exp;
                    const uint8_t* qh_e  = qh_arr + (size_t)eid * stride_qh_per_exp;
                    const uint8_t* qs_e  = qs_arr + (size_t)eid * stride_qs_per_exp;

                    for (int blk = 0; blk < blocks_per_row; blk++) {
                        // Dequant N_TILE rows of the current super-block to bf16 weight tile.
                        simd<bf16, N_TILE * Q5K_BLK_K> w_tile;
                        #pragma unroll
                        for (int nrow = 0; nrow < N_TILE; nrow++) {
                            const int n_idx = n_base + nrow;
                            const fp16*    d_p   = d_e   + (size_t)n_idx * blocks_per_row + blk;
                            const fp16*    dm_p  = dm_e  + (size_t)n_idx * blocks_per_row + blk;
                            const uint8_t* sc_p  = sc_e  + ((size_t)n_idx * blocks_per_row + blk) * Q5K_SC;
                            const uint8_t* qh_p  = qh_e  + ((size_t)n_idx * blocks_per_row + blk) * Q5K_QH;
                            const uint8_t* qs_p  = qs_e  + ((size_t)n_idx * blocks_per_row + blk) * Q5K_QS;
                            const float    d_v   = (float)(*d_p);
                            const float    dm_v  = (float)(*dm_p);
                            float sc_f[8], mn_f[8];
                            decode_q5k_scales_lgrf(sc_p, sc_f, mn_f);
                            simd<bf16, Q5K_BLK_K> w_row =
                                dequant_q5k_one_row(qs_p, qh_p, d_v, dm_v, sc_f, mn_f);
                            w_tile.template select<Q5K_BLK_K, 1>(nrow * Q5K_BLK_K) = w_row;
                        }

                        // Inner K-loop: 16 K-subs × DPAS.
                        #pragma unroll
                        for (int ksub = 0; ksub < (Q5K_BLK_K / K_SUB); ksub++) {
                            simd<bf16, N_TILE * K_SUB> a_tile;
                            #pragma unroll
                            for (int nrow = 0; nrow < N_TILE; nrow++) {
                                a_tile.template select<K_SUB, 1>(nrow * K_SUB) =
                                    w_tile.template select<K_SUB, 1>(nrow * Q5K_BLK_K + ksub * K_SUB);
                            }

                            const uint32_t k_off_bytes =
                                (uint32_t)((blk * Q5K_BLK_K + ksub * K_SUB) * sizeof(uint16_t));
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
        std::fprintf(stderr, "[LAIATH-LGRF q5k_dpas] error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH-LGRF q5k_dpas] error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH-LGRF q5k_dpas] unknown foreign exception\n");
        return -3;
    }
}
