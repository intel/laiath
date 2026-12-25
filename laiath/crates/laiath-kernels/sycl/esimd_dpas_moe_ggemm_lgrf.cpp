// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// V3 GGEMV — doubleGRF chunked DPAS Q4_0 SOA MoE prefill kernel, Usage 2, BF16.
//
// Pattern (xe2-dpas-patterns Case 3 Usage 2):
//   - A-operand (math) = ACTIVATION [M=16 tokens × K]; loaded via
//     lsc_gather<uint32_t, 8, u32, N=16> → 16 M-lanes × 8 u32 = 16 bf16/row.
//     SOA gives DPAS b_tile VNNI layout natively (no repack).
//   - B-operand (math) = WEIGHT [N=8 cols × K]; lsc_load_2d of Q4_0 nibbles,
//     dequant + scale in-register to bf16 [N=8, K=16] as DPAS a_tile.
//   - DPAS<8, 8, float, float, bf16, bf16>(acc, b_tile, a_tile):
//       acc[n*16 + m] = sum_k act[m,k] * weight[n,k] = C[m, n]  (transposed)
//     Float accumulator → no fp16 saturation at K=2048.
//   - Per-row block_store<uint16_t, 8> transposes + stores bf16 output.
//
// I/O: bf16 activation + bf16 output. Q4_0 SOA weight.
//
// Q4_0 layout: byte j → {lo: weight[j] (K=0..15), hi: weight[j+16] (K=16..31)}.
// Two DPAS K-subs per Q4_0 block.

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

// Try to use the main DLL's queue if possible (avoids cross-queue fences);
// else fall back to our own queue on the same device.
extern "C" __declspec(dllimport) void* laiath_get_active_queue_ptr(void);

static sycl::queue& get_lgrf_queue() {
    // Always re-fetch the shared queue pointer fresh on every call — it must
    // NOT be cached across calls, since laiath_gpu_shutdown()/laiath_gpu_init()
    // can delete and replace the underlying queue within the same process
    // (2nd GPU-init would otherwise leave a dangling cached pointer here).
    // When the LGRF DLL is AOT-compiled, kernel binaries get registered in the
    // shared SYCL runtime image table under the same process, so submit to a
    // foreign queue should work. If it doesn't (NULL pointer), create our own.
    void* ptr = laiath_get_active_queue_ptr();
    if (ptr) {
        static bool logged_once = false;
        if (!logged_once) {
            logged_once = true;
            std::fprintf(stderr, "[LAIATH-LGRF] reusing main DLL queue\n");
        }
        return *reinterpret_cast<sycl::queue*>(ptr);
    }
    // Fallback: lazily create our own queue only if the shared one is
    // unavailable. This own queue is fine to keep static/cached.
    static sycl::queue* q = nullptr;
    if (!q) {
        try {
            auto dev = sycl::device{sycl::gpu_selector_v};
            q = new sycl::queue{dev,
                {sycl::property::queue::in_order{}}};
            std::fprintf(stderr, "[LAIATH-LGRF] own queue on: %s\n",
                         dev.get_info<sycl::info::device::name>().c_str());
        } catch (const sycl::exception& e) {
            std::fprintf(stderr, "[LAIATH-LGRF] queue init failed: %s\n", e.what());
            return *reinterpret_cast<sycl::queue*>(0);
        }
    }
    return *q;
}

static constexpr int Q4_0_BLK_K = 32;
static constexpr int M_TILE     = 16;   // Usage 2 M dim
static constexpr int N_TILE     = 8;    // Usage 2 N dim
static constexpr int K_SUB      = 16;   // DPAS K per call

extern "C" LAIATH_LGRF_API
int laiath_esimd_dpas_ggemm_q4_0_soa_chunked_lgrf(
    const void* chunks_ptr, int num_chunks,
    const void* scales_base,    // fp16 [E, N_total, K/32]
    const void* qs_base,        // uint8 [E, N_total, K/2]
    const void* input_bf16,     // uint16 (bf16) [total_hits, K]
    void*       output_bf16,    // uint16 (bf16) [total_hits, N_total]
    int N_total, int K)
{
    if ((K % Q4_0_BLK_K) != 0 || (N_total % N_TILE) != 0) {
        std::fprintf(stderr,
            "[LAIATH-LGRF] ggemm_lgrf: unsupported shape N=%d K=%d\n",
            N_total, K);
        return -1;
    }
    if (num_chunks <= 0) return 0;

    try {
        auto& queue = get_lgrf_queue();
        const fp16*     scales     = reinterpret_cast<const fp16*>(scales_base);
        const uint8_t*  qs         = reinterpret_cast<const uint8_t*>(qs_base);
        const uint16_t* input      = reinterpret_cast<const uint16_t*>(input_bf16);
        uint16_t*       output     = reinterpret_cast<uint16_t*>(output_bf16);
        const int*      chunks_i32 = reinterpret_cast<const int*>(chunks_ptr);

        const int blocks_per_row    = K / Q4_0_BLK_K;
        const int threads_per_chunk = N_total / N_TILE;
        const int total             = num_chunks * threads_per_chunk;

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::range<1>(total),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    const int wid      = (int)idx[0];
                    const int tid      = wid % threads_per_chunk;
                    const int chunk_id = wid / threads_per_chunk;

                    const int eid = chunks_i32[chunk_id * 3 + 0];
                    const int t0  = chunks_i32[chunk_id * 3 + 1];
                    const int nt  = chunks_i32[chunk_id * 3 + 2];
                    if (nt <= 0) return;

                    const int n_base = tid * N_TILE;

                    const size_t sc_exp_base = (size_t)eid * N_total * blocks_per_row;
                    const size_t qs_exp_base = (size_t)eid * N_total * (K / 2);

                    // Per-row bf16 gather offsets (16 M-lanes; rows past nt
                    // replicate last valid row — harmless).
                    simd<uint32_t, M_TILE> m_row_off;
                    #pragma unroll
                    for (int m = 0; m < M_TILE; m++) {
                        int row = (m < nt) ? (t0 + m) : (t0 + nt - 1);
                        m_row_off[m] = (uint32_t)((size_t)row * K * sizeof(uint16_t));
                    }

                    // Float accumulator: no K=2048 saturation.
                    // Layout: acc[ni * 16 + mj] = C[mj, ni] (transposed).
                    simd<float, N_TILE * M_TILE> acc(0.0f);

                    for (int blk = 0; blk < blocks_per_row; blk++) {
                        // Scales for 8 N rows via strided gather (fp16 bits).
                        simd<fp16, N_TILE> scale_cur;
                        {
                            simd<uint32_t, N_TILE> sc_off;
                            #pragma unroll
                            for (int p = 0; p < N_TILE; p++) {
                                sc_off[p] = (uint32_t)(p * blocks_per_row * sizeof(uint16_t));
                            }
                            const uint16_t* sc_base_u16 =
                                reinterpret_cast<const uint16_t*>(
                                    scales + sc_exp_base
                                    + n_base * blocks_per_row + blk);
                            simd<uint16_t, N_TILE> sc_bits =
                                xesimd::lsc_gather<uint16_t, 1,
                                    xesimd::lsc_data_size::u16,
                                    xesimd::cache_hint::cached,
                                    xesimd::cache_hint::cached,
                                    N_TILE, uint32_t>(sc_base_u16, sc_off);
                            scale_cur = sc_bits.template bit_cast_view<fp16>();
                        }

                        // Q4_0 nibbles: 16 bytes × 8 N rows via 2D block load.
                        xesimd::config_2d_mem_access<uint8_t, 16, 8, 1> payQ(
                            qs + qs_exp_base,
                            (uint32_t)(K / 2) - 1u,
                            (uint32_t)(N_total - 1),
                            (uint32_t)(K / 2) - 1u,
                            blk * 16,
                            n_base);
                        simd<uint8_t, 8 * 16> qw = xesimd::lsc_load_2d<
                            uint8_t, 16, 8, 1, false, false,
                            xesimd::cache_hint::cached,
                            xesimd::cache_hint::cached>(payQ);

                        // Dequant to bf16 [N=8, K=16] per K-sub.
                        // Convert nibble→fp16 first (faster path), scale,
                        // then convert fp16→bf16 for DPAS a_tile.
                        simd<fp16, N_TILE * K_SUB> w_lo_h = convert<fp16>(
                            simd<int32_t, N_TILE * K_SUB>(qw & (uint8_t)0x0F) - 8);
                        simd<fp16, N_TILE * K_SUB> w_hi_h = convert<fp16>(
                            simd<int32_t, N_TILE * K_SUB>((qw >> 4) & (uint8_t)0x0F) - 8);
                        #pragma unroll
                        for (int p = 0; p < N_TILE; p++) {
                            fp16 sv = scale_cur[p];
                            w_lo_h.template select<K_SUB, 1>(p * K_SUB) =
                                w_lo_h.template select<K_SUB, 1>(p * K_SUB) * sv;
                            w_hi_h.template select<K_SUB, 1>(p * K_SUB) =
                                w_hi_h.template select<K_SUB, 1>(p * K_SUB) * sv;
                        }
                        // fp16 → f32 → bf16 (direct fp16→bf16 not available).
                        simd<float, N_TILE * K_SUB> w_lo_f = convert<float>(w_lo_h);
                        simd<float, N_TILE * K_SUB> w_hi_f = convert<float>(w_hi_h);
                        simd<bf16,  N_TILE * K_SUB> w_lo   = convert<bf16>(w_lo_f);
                        simd<bf16,  N_TILE * K_SUB> w_hi   = convert<bf16>(w_hi_f);

                        // K-sub 0 (K=0..15 of block): gather input, DPAS.
                        {
                            const uint32_t k_off_bytes =
                                (uint32_t)(blk * Q4_0_BLK_K * sizeof(uint16_t));
                            simd<uint32_t, M_TILE * 8> raw_u32 =
                                xesimd::lsc_gather<uint32_t, 8,
                                    xesimd::lsc_data_size::u32,
                                    xesimd::cache_hint::cached,
                                    xesimd::cache_hint::cached,
                                    M_TILE, uint32_t>(
                                    reinterpret_cast<const uint32_t*>(input),
                                    m_row_off + k_off_bytes);
                            // SOA bf16 pairs → DPAS b_tile VNNI directly.
                            simd<bf16, M_TILE * K_SUB> b_tile =
                                raw_u32.template bit_cast_view<bf16>();
                            simd<bf16, N_TILE * K_SUB> a_tile = w_lo;
                            acc = xmx_ns::dpas<8, 8, float, float, bf16, bf16>(
                                acc, b_tile, a_tile);
                        }
                        // K-sub 1 (K=16..31 of block).
                        {
                            const uint32_t k_off_bytes =
                                (uint32_t)((blk * Q4_0_BLK_K + K_SUB) * sizeof(uint16_t));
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
                            simd<bf16, N_TILE * K_SUB> a_tile = w_hi;
                            acc = xmx_ns::dpas<8, 8, float, float, bf16, bf16>(
                                acc, b_tile, a_tile);
                        }
                    }  // blk

                    // Transpose & store: acc[ni * 16 + mj] = C[mj, ni].
                    // Per-row block_store<u16, N_TILE=8>. PTL lsc_scatter at
                    // this shape hits a VISA codegen bug; block_store works.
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
                        uint16_t* op = output + (size_t)(t0 + mj) * N_total + n_base;
                        block_store<uint16_t, N_TILE>(op, row);
                    }
                });
        });
        // No wait: the in-order queue (shared or own) enforces kernel ordering
        // against subsequent submits. Callers that need host sync must call
        // queue.wait() themselves.
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH-LGRF] ggemm_lgrf error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH-LGRF] ggemm_lgrf error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH-LGRF] ggemm_lgrf unknown foreign exception\n");
        return -3;
    }
}
