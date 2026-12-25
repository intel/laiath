// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// R98 (Gemma4 prefill TTFT, Round 4): in-register-dequant DPAS GEMM for Q4_K
// MoE prefill — DE-RISK ULT kernel.
//
// The Round-4 entry (laiath_esimd_dpas_ggemm_q4_k_soa_chunked_lgrf) and the
// Round-7 M-reuse entry (..._ws_strided_mreuse_lgrf) were removed: neither had
// a production caller. The header below still describes the shared frame.
//
// LEVER under test: today's high-nt MoE experts run through oneDNN
//   laiath_onednn_moe_expert_q4_k_bf16io, which DEQUANTS the Q4_K weight to a
//   bf16 DRAM scratch (N*K*2 bytes) and then runs a bf16×bf16 brgemm. A prior
//   round proved the bf16 scratch is L3-evicted before the brgemm reads it →
//   a full DRAM round-trip dominates. This kernel reads Q4_K blocks, dequants
//   them IN-REGISTER to a DPAS a_tile, runs xmx::dpas, and writes ONLY the
//   bf16 result. The dequanted bf16 weight NEVER touches DRAM (no L3 eviction).
//
// FRAME: lifted from esimd_dpas_ggemm_q4_0_soa_chunked_lgrf
//   (esimd_dpas_moe_ggemm_lgrf.cpp) — Usage-2 DPAS, bf16 I/O, doubleGRF —
//   plus an added m-tile dispatch dimension so a single launch covers M up to
//   MAX_M_PER_CHUNK=256 (the Q4_0 GGEMV-shaped frame caps M at M_TILE=16/thread).
//   The inner weight-load+dequant block is swapped for the Q4_K super-block
//   dequant lifted from esimd_dpas_ggemv_q4k_lgrf.cpp
//   (decode_q4k_scales_lgrf + dequant_q4k_one_row).
//
// DPAS pattern (xe2-dpas-patterns Usage 2):
//   - b_tile (math A) = ACTIVATION [M=16 tokens × K_SUB]; gathered as bf16
//     via lsc_gather<u32,8,N=16> → SOA gives DPAS VNNI layout natively.
//   - a_tile (math B) = WEIGHT [N=8 cols × K_SUB]; per-super-block in-register
//     Q4_K dequant to bf16.
//   - DPAS<8,8,float,float,bf16,bf16>(acc, b_tile, a_tile):
//       acc[ni*16 + mj] = sum_k act[mj,k]·weight[ni,k] = C[mj, ni]  (transposed)
//   - Per-row block_store<u16,8> transposes + stores bf16 output [M, N].
//
// I/O contract (matches the per-expert SOA layout the oneDNN baseline consumes
// via dequant_q4k_to_bf16 in prefill_gemm_quant.cpp):
//   chunks_i32 [num_chunks*3] : (eid, t0, nt)  — expert id, token-start, token-count
//   d_base     : fp16 [E, N_total, K/256]      per-super-block scale
//   dmin_base  : fp16 [E, N_total, K/256]      per-super-block min
//   sc_base    : u8   [E, N_total, K/256, 12]  packed 6-bit sub-scales/mins
//   qs_base    : u8   [E, N_total, K/256, 128] packed nibbles (256/2 = 128 B)
//   input_bf16 : u16  [total_m, K]
//   output_bf16: u16  [total_m, N_total]
//
// Q4_K super-block = 256 elems / 8 sub-blocks (×32) / 12-byte 6-bit packed
// scales. K dim steps in 256-elem super-blocks (16 DPAS K-subs each).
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

static sycl::queue& get_lgrf_queue_q4k_gemm() {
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
            std::fprintf(stderr, "[LAIATH-LGRF q4k_dpas_gemm] queue init: %s\n", e.what());
            return *reinterpret_cast<sycl::queue*>(0);
        }
    }
    return *q;
}

static constexpr int Q4K_BLK_K  = 256;  // super-block K
static constexpr int Q4K_QS     = 128;  // bytes of nibbles per super-block
static constexpr int Q4K_SC     = 12;   // bytes of packed sub-scales
static constexpr int N_TILE     = 8;    // DPAS Usage 2 N dim
static constexpr int K_SUB      = 16;   // DPAS K per call

// Decode Q4_K packed sub-scales (12 bytes → 8 sc + 8 mn floats).
// Matches decode_q4k_scales_lgrf / dequant_q4k_to_bf16 in prefill_gemm_quant.cpp.
ESIMD_INLINE void decode_q4k_scales_gemm(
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

// In-register dequant of one Q4_K super-block (128 qs bytes → 256 bf16 weights)
// for ONE N row. w[s*32 + i] = sub-block s, element i. Matches the oneDNN
// baseline's dequant_q4k_to_bf16 byte-for-byte in math.
ESIMD_INLINE simd<bf16, Q4K_BLK_K> dequant_q4k_one_row_gemm(
    const uint8_t* qs128,
    float d, float dmin,
    const float sc[8], const float mn[8])
{
    using namespace esimd;
    simd<uint8_t, 128> qs = block_load<uint8_t, 128>(qs128);
    simd<bf16, Q4K_BLK_K> w;
    #pragma unroll
    for (int c = 0; c < 4; c++) {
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
        w.template select<32, 1>(s_lo * 32) = simd<bf16, 32>(lo_w);
        w.template select<32, 1>(s_hi * 32) = simd<bf16, 32>(hi_w);
    }
    return w;
}

// ═════════════════════════════════════════════════════════════════════════════
// R98 Round 5: WEIGHT-STATIONARY (M-blocking) in-register-dequant DPAS GEMM.
// SLM-COOPERATIVE variant (design option b).
//
// WHY this exists — the Round-4 kernel above LOST at high M (0.69× @M=256 vs
// oneDNN). Measured root cause: it dispatches over (chunk, m_tile, n_tile) and
// each m-tile work-item RE-DEQUANTS the full N_TILE×K weight column from
// scratch → O(M·N·K/tile) dequant → time grows LINEAR with M.
//
// DESIGN-EXPLORATION NOTE (kept for the record): the first Round-5 attempt was
// option (a) — one work-item per (chunk, n_tile) holding acc[M·N_TILE] resident
// and an in-thread M-loop. That achieved O(N·K) dequant (the invariant held)
// but it MOVED the bottleneck: only num_chunks·n_tiles = 88 work-items exist on
// a 64-EU machine (≈256–512 EU-threads), and each one runs a SERIAL O(M) DPAS
// loop. Measured: WS-a was SLOWER than even Round-4 and still scaled linear with
// M (1080us @M=256). Amortizing dequant is necessary but NOT sufficient — you
// must keep M-parallelism. Option (a) is occupancy-dead at this N. → option (b).
//
// THE FIX (option b) — SLM-cooperative weight tile + M-parallel sub-groups:
//   * nd_range. One WORKGROUP per (chunk, n_tile). WG has WG_THREADS sub-groups;
//     sub-group `lid` owns M-rows [lid*16 .. lid*16+16) (DPAS Usage-2, M=16).
//   * Per K super-block:
//         - the WG cooperatively dequants weight[N_TILE,256] into SLM ONCE
//           (N-rows split across the first N_TILE threads), then barrier.
//         - every sub-group reads the SHARED dequanted weight from SLM and DPAS
//           its own 16 M-rows. M-parallel: up to WG_THREADS rows-blocks at once.
//   * Weight dequant count = blocks_per_row per WG = O(N·K), INDEPENDENT of M
//     (one WG per n_tile dequants the whole panel once; M is split across that
//     same WG's threads, NOT across separate WGs). ← invariant holds AND
//     occupancy is restored (88 WGs × WG_THREADS sub-groups fill the machine).
//   * Streamed operand = ACTIVATION (each sub-group gathers its 16 rows). NO
//     bf16 DRAM scratch (beats oneDNN's ~9MB scratch round-trip).
//
// WHY option (b) over (a): (a) couples "one worker = all M" which kills
// occupancy. (b) shares the single dequant across a WG's threads via SLM so the
// SAME dequant feeds many M-parallel DPAS sub-groups. The weight tile is only
// N_TILE×256 bf16 = 4 KB → trivially fits the 128 KB SLM with one barrier per
// super-block. This is the textbook persistent-GEMM weight-stationary pattern
// (variant-b-persistent.md): stationary B in shared memory, streamed A.
//
// MAX_M_PER_CHUNK_WS bounds M per chunk (= WG_THREADS·16). Host splits chunks
// with nt > this. WG_THREADS ≤ 32 (doubleGRF WG-thread limit).
// ═════════════════════════════════════════════════════════════════════════════

static constexpr int WG_THREADS_WS      = 16;   // M-sub-groups per WG (16×16=256 M)
static constexpr int MAX_M_PER_CHUNK_WS = WG_THREADS_WS * 16;  // 256
static constexpr int M_SUB16            = 16;   // DPAS Usage-2 M-dim per call
// N_PANEL = output columns per WG. We process 2 DPAS N-sub-tiles of N_TILE=8
// each (the DPAS Usage-2 N-dim is 8), so each thread emits 16 output cols per
// pass — wider DPAS work per SLM-weight reload, half the WG/barrier count per
// output column vs an 8-wide panel. Requires N_total % N_PANEL_WS == 0.
static constexpr int N_PANEL_WS         = 16;
static constexpr int N_SUB_WS           = N_PANEL_WS / N_TILE;  // 2
// SLM weight tile: N_PANEL_WS rows × 256 K, bf16. 16*256*2 = 8192 bytes.
static constexpr int SLM_W_ELEMS        = N_PANEL_WS * Q4K_BLK_K;  // 4096 bf16

extern "C" LAIATH_LGRF_API
int laiath_esimd_dpas_ggemm_q4_k_soa_chunked_ws_lgrf(
    const void* chunks_ptr, int num_chunks,
    const void* d_base,        // fp16 [E, N_total, K/256]
    const void* dmin_base,     // fp16
    const void* sc_base,       // u8   [E, N_total, K/256, 12]
    const void* qs_base,       // u8   [E, N_total, K/256, 128]
    const void* input_bf16,    // u16  [total_m, K]
    void*       output_bf16,   // u16  [total_m, N_total]
    int N_total, int K)
{
    if ((K % Q4K_BLK_K) != 0 || (N_total % N_PANEL_WS) != 0) {
        std::fprintf(stderr,
            "[LAIATH-LGRF q4k_dpas_gemm_ws] unsupported shape N=%d K=%d "
            "(need N%%%d==0)\n", N_total, K, N_PANEL_WS);
        return -1;
    }
    if (num_chunks <= 0) return 0;

    try {
        auto& queue = get_lgrf_queue_q4k_gemm();
        const fp16*    d_arr   = reinterpret_cast<const fp16*>(d_base);
        const fp16*    dm_arr  = reinterpret_cast<const fp16*>(dmin_base);
        const uint8_t* sc_arr  = reinterpret_cast<const uint8_t*>(sc_base);
        const uint8_t* qs_arr  = reinterpret_cast<const uint8_t*>(qs_base);
        const uint16_t* input  = reinterpret_cast<const uint16_t*>(input_bf16);
        uint16_t*       output = reinterpret_cast<uint16_t*>(output_bf16);
        const int*      chunks_i = reinterpret_cast<const int*>(chunks_ptr);

        const int blocks_per_row = K / Q4K_BLK_K;        // super-blocks
        const int n_tiles        = N_total / N_PANEL_WS; // 16-col panels
        // nd_range: one WG per (chunk, n_panel); WG_THREADS_WS sub-groups each.
        const size_t n_wgs   = (size_t)num_chunks * n_tiles;
        sycl::nd_range<1> ndr(
            sycl::range<1>(n_wgs * WG_THREADS_WS),
            sycl::range<1>(WG_THREADS_WS));

        const size_t stride_d_per_exp  = (size_t)N_total * blocks_per_row;
        const size_t stride_sc_per_exp = (size_t)N_total * blocks_per_row * Q4K_SC;
        const size_t stride_qs_per_exp = (size_t)N_total * blocks_per_row * Q4K_QS;

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                ndr,
                [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                    using namespace esimd;
                    slm_init<SLM_W_ELEMS * sizeof(bf16)>();

                    const int wg_id    = (int)it.get_group(0);
                    const int lid      = (int)it.get_local_id(0);
                    const int n_idx    = wg_id % n_tiles;
                    const int chunk_id = wg_id / n_tiles;

                    const int eid = chunks_i[chunk_id * 3 + 0];
                    const int t0  = chunks_i[chunk_id * 3 + 1];
                    const int nt  = chunks_i[chunk_id * 3 + 2];
                    if (nt <= 0) return;

                    const int n_base  = n_idx * N_PANEL_WS;
                    const int m_start = lid * M_SUB16;          // this thread's rows
                    // valid_m: how many of this thread's 16 rows are real.
                    const int valid_m = (m_start >= nt) ? 0
                                      : ((m_start + M_SUB16 <= nt) ? M_SUB16
                                                                   : (nt - m_start));
                    const int t_base  = t0 + m_start;

                    // Per-expert weight bases.
                    const fp16*    d_e  = d_arr  + (size_t)eid * stride_d_per_exp;
                    const fp16*    dm_e = dm_arr + (size_t)eid * stride_d_per_exp;
                    const uint8_t* sc_e = sc_arr + (size_t)eid * stride_sc_per_exp;
                    const uint8_t* qs_e = qs_arr + (size_t)eid * stride_qs_per_exp;

                    // Two f32 accumulators, one per N-sub (each N_TILE=8 wide):
                    // acc_s[ni*16 + mj] = C[m_start+mj, n_base + s*N_TILE + ni].
                    simd<float, N_TILE * M_SUB16> acc0(0.0f);
                    simd<float, N_TILE * M_SUB16> acc1(0.0f);

                    // Per-row gather offsets for this thread's 16 M-rows (rows
                    // past valid_m clamp to the last valid row; their acc lanes
                    // are never stored). Base offset is per-block; we add the
                    // k-offset per super-block.
                    simd<uint32_t, M_SUB16> m_row_base;
                    #pragma unroll
                    for (int m = 0; m < M_SUB16; m++) {
                        int row = (m < valid_m) ? (t_base + m)
                                                : (t_base + (valid_m > 0 ? valid_m - 1 : 0));
                        m_row_base[m] = (uint32_t)((size_t)row * K * sizeof(uint16_t));
                    }

                    for (int blk = 0; blk < blocks_per_row; blk++) {
                        // ===== Cooperative dequant weight[N_PANEL_WS,256] → SLM =====
                        // N_PANEL_WS rows split across the first N_PANEL_WS
                        // threads; each dequants ONE N-row → SLM. This is the ONLY
                        // dequant: blocks_per_row times per WG = O(N·K),
                        // INDEPENDENT of M. ✓
                        if (lid < N_PANEL_WS) {
                            const int n_idx_g = n_base + lid;
                            const fp16*    d_p  = d_e  + (size_t)n_idx_g * blocks_per_row + blk;
                            const fp16*    dm_p = dm_e + (size_t)n_idx_g * blocks_per_row + blk;
                            const uint8_t* sc_p = sc_e + ((size_t)n_idx_g * blocks_per_row + blk) * Q4K_SC;
                            const uint8_t* qs_p = qs_e + ((size_t)n_idx_g * blocks_per_row + blk) * Q4K_QS;
                            const float    d_v  = (float)(*d_p);
                            const float    dm_v = (float)(*dm_p);
                            float sc_f[8], mn_f[8];
                            decode_q4k_scales_gemm(sc_p, sc_f, mn_f);
                            simd<bf16, Q4K_BLK_K> w_row =
                                dequant_q4k_one_row_gemm(qs_p, d_v, dm_v, sc_f, mn_f);
                            slm_block_store<bf16, Q4K_BLK_K>(
                                (uint32_t)(lid * Q4K_BLK_K * sizeof(bf16)), w_row);
                        }
                        barrier();

                        // Idle threads (no valid rows) still hit the barrier
                        // (every WG thread must — equal barrier count) but skip
                        // the DPAS work.
                        if (valid_m > 0) {
                            // Read the shared dequanted weight panel from SLM once
                            // per super-block (N_PANEL_WS×256 bf16).
                            simd<bf16, SLM_W_ELEMS> w_tile =
                                slm_block_load<bf16, SLM_W_ELEMS>(0);

                            #pragma unroll
                            for (int ksub = 0; ksub < (Q4K_BLK_K / K_SUB); ksub++) {
                                const uint32_t k_off_bytes =
                                    (uint32_t)((blk * Q4K_BLK_K + ksub * K_SUB)
                                               * sizeof(uint16_t));
                                // b_tile is shared across both N-subs (same M rows,
                                // same K slice): gather ONCE per ksub.
                                simd<uint32_t, M_SUB16 * 8> raw_u32 =
                                    xesimd::lsc_gather<uint32_t, 8,
                                        xesimd::lsc_data_size::u32,
                                        xesimd::cache_hint::cached,
                                        xesimd::cache_hint::cached,
                                        M_SUB16, uint32_t>(
                                        reinterpret_cast<const uint32_t*>(input),
                                        m_row_base + k_off_bytes);
                                simd<bf16, M_SUB16 * K_SUB> b_tile =
                                    raw_u32.template bit_cast_view<bf16>();

                                // a_tile for N-sub 0 (SLM rows [0,N_TILE)).
                                simd<bf16, N_TILE * K_SUB> a_tile0;
                                #pragma unroll
                                for (int nrow = 0; nrow < N_TILE; nrow++) {
                                    a_tile0.template select<K_SUB, 1>(nrow * K_SUB) =
                                        w_tile.template select<K_SUB, 1>(
                                            nrow * Q4K_BLK_K + ksub * K_SUB);
                                }
                                acc0 = xmx_ns::dpas<8, 8, float, float, bf16, bf16>(
                                    acc0, b_tile, a_tile0);

                                // a_tile for N-sub 1 (SLM rows [N_TILE,2*N_TILE)).
                                simd<bf16, N_TILE * K_SUB> a_tile1;
                                #pragma unroll
                                for (int nrow = 0; nrow < N_TILE; nrow++) {
                                    a_tile1.template select<K_SUB, 1>(nrow * K_SUB) =
                                        w_tile.template select<K_SUB, 1>(
                                            (N_TILE + nrow) * Q4K_BLK_K + ksub * K_SUB);
                                }
                                acc1 = xmx_ns::dpas<8, 8, float, float, bf16, bf16>(
                                    acc1, b_tile, a_tile1);
                            }
                        }
                        // Re-sync before the next super-block overwrites SLM, so
                        // no thread reads stale/overwritten weight. Every WG
                        // thread executes this barrier too (equal count).
                        barrier();
                    }  // blk

                    // ===== Transpose & store this thread's valid rows × N_PANEL =====
                    if (valid_m > 0) {
                        simd<bf16, N_TILE * M_SUB16> acc0_bf = convert<bf16>(acc0);
                        simd<bf16, N_TILE * M_SUB16> acc1_bf = convert<bf16>(acc1);
                        simd<uint16_t, N_TILE * M_SUB16> acc0_u16 =
                            acc0_bf.template bit_cast_view<uint16_t>();
                        simd<uint16_t, N_TILE * M_SUB16> acc1_u16 =
                            acc1_bf.template bit_cast_view<uint16_t>();
                        #pragma unroll
                        for (int mj = 0; mj < M_SUB16; mj++) {
                            if (mj >= valid_m) break;
                            simd<uint16_t, N_PANEL_WS> row;
                            #pragma unroll
                            for (int ni = 0; ni < N_TILE; ni++) {
                                row[ni]          = acc0_u16[ni * M_SUB16 + mj];
                                row[N_TILE + ni] = acc1_u16[ni * M_SUB16 + mj];
                            }
                            block_store<uint16_t, N_PANEL_WS>(
                                output + (size_t)(t_base + mj) * N_total + n_base, row);
                        }
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH-LGRF q4k_dpas_gemm_ws] error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH-LGRF q4k_dpas_gemm_ws] error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH-LGRF q4k_dpas_gemm_ws] unknown foreign exception\n");
        return -3;
    }
}

// ═════════════════════════════════════════════════════════════════════════════
// R98 Round 7: STRIDE-AWARE sibling of the Round-5 weight-stationary Q4_K DPAS
// GEMM, for Gemma4's FUSED gate+up Q4_K SOA tensor.
//
// WHY this exists — the Round-5 kernel above computes each expert's weight base
// as  eid * (N_total * blocks_per_row)  internally. That is correct ONLY for a
// SINGLE-tensor per-expert layout where the per-expert spacing equals N_total
// rows. Gemma4's gate/up weight is a FUSED Q4_K SOA tensor: per-expert stride is
// over  nrows_full = 2*intermediate  rows (gate-half [0..intermediate) +
// up-half [intermediate..2*intermediate)), and a single GEMM call addresses
// only ONE half (N_total = intermediate) reached via a row offset. With the
// hardcoded stride the kernel advances eid*N_total*bpr while the real spacing is
// eid*nrows_full*bpr → correct only at eid=0, silent corruption for eid≥1.
//
// THE FIX — identical WS/SLM-cooperative frame, identical DPAS tiling, identical
// N_PANEL_WS=16 and identical correctness; ONLY the per-expert weight-base
// computation changes to take the 4 explicit params the strided GGEMV variant
// (laiath_esimd_ggemv_q4_k_soa_bf16io_chunked_strided) already established:
//   exp_stride_d_elems : per-expert stride for d/dmin in fp16 ELEMENTS
//                        (= nrows_full * blocks_per_row)
//   exp_stride_sc_bytes: per-expert stride for sc in BYTES
//                        (= nrows_full * blocks_per_row * 12)
//   exp_stride_qs_bytes: per-expert stride for qs in BYTES
//                        (= nrows_full * blocks_per_row * 128)
//   row_off_blocks     : row-offset in SUPER-BLOCKS to select the gate-half (0)
//                        vs the up-half (intermediate * blocks_per_row).
// The base block below mirrors submit_q4_k_soa_bf16in_chunked_strided
// (esimd_dequant_matvec.cpp:3928-3931) exactly:
//   d_e  = d_base  + eid*exp_stride_d_elems  + row_off_blocks         (fp16 elems)
//   dm_e = dm_base + eid*exp_stride_d_elems  + row_off_blocks
//   sc_e = sc_base + eid*exp_stride_sc_bytes + row_off_blocks*12      (bytes)
//   qs_e = qs_base + eid*exp_stride_qs_bytes + row_off_blocks*128     (bytes)
// Everything past the base computation — the cooperative SLM dequant, the DPAS
// inner loop, the transposed-acc store — is byte-for-byte the Round-5 kernel.
//
// The NON-strided Round-5 kernel above is kept INTACT: it is still correct for
// non-fused single-tensor use. Close-loop rule: add a variant, don't rewrite.
// ═════════════════════════════════════════════════════════════════════════════

extern "C" LAIATH_LGRF_API
int laiath_esimd_dpas_ggemm_q4_k_soa_chunked_ws_strided_lgrf(
    const void* chunks_ptr, int num_chunks,
    const void* d_base,        // fp16 [E, nrows_full, K/256]  (fused gate+up)
    const void* dmin_base,     // fp16
    const void* sc_base,       // u8   [E, nrows_full, K/256, 12]
    const void* qs_base,       // u8   [E, nrows_full, K/256, 128]
    const void* input_bf16,    // u16  [total_m, K]
    void*       output_bf16,   // u16  [total_m, N_total]
    int N_total, int K,
    long long exp_stride_d_elems,   // per-expert stride for d/dmin (fp16 elems)
    long long exp_stride_sc_bytes,  // per-expert stride for sc (bytes)
    long long exp_stride_qs_bytes,  // per-expert stride for qs (bytes)
    long long row_off_blocks)       // row offset in super-blocks (gate=0, up=N_total*bpr)
{
    if ((K % Q4K_BLK_K) != 0 || (N_total % N_PANEL_WS) != 0) {
        std::fprintf(stderr,
            "[LAIATH-LGRF q4k_dpas_gemm_ws_strided] unsupported shape N=%d K=%d "
            "(need N%%%d==0)\n", N_total, K, N_PANEL_WS);
        return -1;
    }
    if (num_chunks <= 0) return 0;

    try {
        auto& queue = get_lgrf_queue_q4k_gemm();
        const fp16*    d_arr   = reinterpret_cast<const fp16*>(d_base);
        const fp16*    dm_arr  = reinterpret_cast<const fp16*>(dmin_base);
        const uint8_t* sc_arr  = reinterpret_cast<const uint8_t*>(sc_base);
        const uint8_t* qs_arr  = reinterpret_cast<const uint8_t*>(qs_base);
        const uint16_t* input  = reinterpret_cast<const uint16_t*>(input_bf16);
        uint16_t*       output = reinterpret_cast<uint16_t*>(output_bf16);
        const int*      chunks_i = reinterpret_cast<const int*>(chunks_ptr);

        const int blocks_per_row = K / Q4K_BLK_K;        // super-blocks
        const int n_tiles        = N_total / N_PANEL_WS; // 16-col panels
        const size_t n_wgs   = (size_t)num_chunks * n_tiles;
        sycl::nd_range<1> ndr(
            sycl::range<1>(n_wgs * WG_THREADS_WS),
            sycl::range<1>(WG_THREADS_WS));

        // Explicit per-expert strides + row offset (NOT derived from N_total).
        const size_t s_d   = (size_t)exp_stride_d_elems;
        const size_t s_sc  = (size_t)exp_stride_sc_bytes;
        const size_t s_qs  = (size_t)exp_stride_qs_bytes;
        const size_t r_off = (size_t)row_off_blocks;

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                ndr,
                [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                    using namespace esimd;
                    slm_init<SLM_W_ELEMS * sizeof(bf16)>();

                    const int wg_id    = (int)it.get_group(0);
                    const int lid      = (int)it.get_local_id(0);
                    const int n_idx    = wg_id % n_tiles;
                    const int chunk_id = wg_id / n_tiles;

                    const int eid = chunks_i[chunk_id * 3 + 0];
                    const int t0  = chunks_i[chunk_id * 3 + 1];
                    const int nt  = chunks_i[chunk_id * 3 + 2];
                    if (nt <= 0) return;

                    const int n_base  = n_idx * N_PANEL_WS;
                    const int m_start = lid * M_SUB16;          // this thread's rows
                    const int valid_m = (m_start >= nt) ? 0
                                      : ((m_start + M_SUB16 <= nt) ? M_SUB16
                                                                   : (nt - m_start));
                    const int t_base  = t0 + m_start;

                    // Per-expert weight bases — STRIDED + row-offset. Mirrors
                    // submit_q4_k_soa_bf16in_chunked_strided exactly:
                    //   d/dmin add eid*s_d + r_off            (fp16 elems)
                    //   sc      adds eid*s_sc + r_off*12       (bytes)
                    //   qs      adds eid*s_qs + r_off*128      (bytes)
                    const fp16*    d_e  = d_arr  + (size_t)eid * s_d  + r_off;
                    const fp16*    dm_e = dm_arr + (size_t)eid * s_d  + r_off;
                    const uint8_t* sc_e = sc_arr + (size_t)eid * s_sc + r_off * Q4K_SC;
                    const uint8_t* qs_e = qs_arr + (size_t)eid * s_qs + r_off * Q4K_QS;

                    // Two f32 accumulators, one per N-sub (each N_TILE=8 wide):
                    // acc_s[ni*16 + mj] = C[m_start+mj, n_base + s*N_TILE + ni].
                    simd<float, N_TILE * M_SUB16> acc0(0.0f);
                    simd<float, N_TILE * M_SUB16> acc1(0.0f);

                    simd<uint32_t, M_SUB16> m_row_base;
                    #pragma unroll
                    for (int m = 0; m < M_SUB16; m++) {
                        int row = (m < valid_m) ? (t_base + m)
                                                : (t_base + (valid_m > 0 ? valid_m - 1 : 0));
                        m_row_base[m] = (uint32_t)((size_t)row * K * sizeof(uint16_t));
                    }

                    for (int blk = 0; blk < blocks_per_row; blk++) {
                        // ===== Cooperative dequant weight[N_PANEL_WS,256] → SLM =====
                        if (lid < N_PANEL_WS) {
                            const int n_idx_g = n_base + lid;
                            const fp16*    d_p  = d_e  + (size_t)n_idx_g * blocks_per_row + blk;
                            const fp16*    dm_p = dm_e + (size_t)n_idx_g * blocks_per_row + blk;
                            const uint8_t* sc_p = sc_e + ((size_t)n_idx_g * blocks_per_row + blk) * Q4K_SC;
                            const uint8_t* qs_p = qs_e + ((size_t)n_idx_g * blocks_per_row + blk) * Q4K_QS;
                            const float    d_v  = (float)(*d_p);
                            const float    dm_v = (float)(*dm_p);
                            float sc_f[8], mn_f[8];
                            decode_q4k_scales_gemm(sc_p, sc_f, mn_f);
                            simd<bf16, Q4K_BLK_K> w_row =
                                dequant_q4k_one_row_gemm(qs_p, d_v, dm_v, sc_f, mn_f);
                            slm_block_store<bf16, Q4K_BLK_K>(
                                (uint32_t)(lid * Q4K_BLK_K * sizeof(bf16)), w_row);
                        }
                        barrier();

                        if (valid_m > 0) {
                            simd<bf16, SLM_W_ELEMS> w_tile =
                                slm_block_load<bf16, SLM_W_ELEMS>(0);

                            #pragma unroll
                            for (int ksub = 0; ksub < (Q4K_BLK_K / K_SUB); ksub++) {
                                const uint32_t k_off_bytes =
                                    (uint32_t)((blk * Q4K_BLK_K + ksub * K_SUB)
                                               * sizeof(uint16_t));
                                simd<uint32_t, M_SUB16 * 8> raw_u32 =
                                    xesimd::lsc_gather<uint32_t, 8,
                                        xesimd::lsc_data_size::u32,
                                        xesimd::cache_hint::cached,
                                        xesimd::cache_hint::cached,
                                        M_SUB16, uint32_t>(
                                        reinterpret_cast<const uint32_t*>(input),
                                        m_row_base + k_off_bytes);
                                simd<bf16, M_SUB16 * K_SUB> b_tile =
                                    raw_u32.template bit_cast_view<bf16>();

                                simd<bf16, N_TILE * K_SUB> a_tile0;
                                #pragma unroll
                                for (int nrow = 0; nrow < N_TILE; nrow++) {
                                    a_tile0.template select<K_SUB, 1>(nrow * K_SUB) =
                                        w_tile.template select<K_SUB, 1>(
                                            nrow * Q4K_BLK_K + ksub * K_SUB);
                                }
                                acc0 = xmx_ns::dpas<8, 8, float, float, bf16, bf16>(
                                    acc0, b_tile, a_tile0);

                                simd<bf16, N_TILE * K_SUB> a_tile1;
                                #pragma unroll
                                for (int nrow = 0; nrow < N_TILE; nrow++) {
                                    a_tile1.template select<K_SUB, 1>(nrow * K_SUB) =
                                        w_tile.template select<K_SUB, 1>(
                                            (N_TILE + nrow) * Q4K_BLK_K + ksub * K_SUB);
                                }
                                acc1 = xmx_ns::dpas<8, 8, float, float, bf16, bf16>(
                                    acc1, b_tile, a_tile1);
                            }
                        }
                        barrier();
                    }  // blk

                    // ===== Transpose & store this thread's valid rows × N_PANEL =====
                    if (valid_m > 0) {
                        simd<bf16, N_TILE * M_SUB16> acc0_bf = convert<bf16>(acc0);
                        simd<bf16, N_TILE * M_SUB16> acc1_bf = convert<bf16>(acc1);
                        simd<uint16_t, N_TILE * M_SUB16> acc0_u16 =
                            acc0_bf.template bit_cast_view<uint16_t>();
                        simd<uint16_t, N_TILE * M_SUB16> acc1_u16 =
                            acc1_bf.template bit_cast_view<uint16_t>();
                        #pragma unroll
                        for (int mj = 0; mj < M_SUB16; mj++) {
                            if (mj >= valid_m) break;
                            simd<uint16_t, N_PANEL_WS> row;
                            #pragma unroll
                            for (int ni = 0; ni < N_TILE; ni++) {
                                row[ni]          = acc0_u16[ni * M_SUB16 + mj];
                                row[N_TILE + ni] = acc1_u16[ni * M_SUB16 + mj];
                            }
                            block_store<uint16_t, N_PANEL_WS>(
                                output + (size_t)(t_base + mj) * N_total + n_base, row);
                        }
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH-LGRF q4k_dpas_gemm_ws_strided] error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH-LGRF q4k_dpas_gemm_ws_strided] error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH-LGRF q4k_dpas_gemm_ws_strided] unknown foreign exception\n");
        return -3;
    }
}

// ═════════════════════════════════════════════════════════════════════════════
// R98 Round 6: Q5_1 sibling of the Round-5 WEIGHT-STATIONARY DPAS GEMM.
//
// SAME frame as laiath_esimd_dpas_ggemm_q4_k_soa_chunked_ws_lgrf above — only the
// in-SLM dequant block is swapped Q4_K → Q5_1. Target: Gemma4 MoE DOWN projection
// (the dominant ~37% prefill slice). Down shape is TRANSPOSED vs gate/up:
//   N_total = hidden       = 2816   (output rows / DPAS B-rows)
//   K       = intermediate = 704    (contraction; bpr = K/32 = 22)
//
// Q5_1 vs Q4_K differences that change the dequant step ONLY:
//   * Block = 32 elements (QK5_1), NOT a 256-elem super-block. bpr = K/32.
//   * Per block: d (fp16 scale) + m (fp16 min) — NO dmin / packed-6bit-scales.
//     Plus qh (4 bytes = 32 high bits, one per elem) + qs (16 bytes = 32 low
//     nibbles). 5-bit weight q5 = lo_nibble | (qh_bit << 4) ∈ [0,31];
//     w = q5 * d + m. (Bit-exact match to dequant_q5_1_to_bf16 in
//     prefill_gemm_quant.cpp — the math the oneDNN baseline consumes.)
//
// K-TILING: DPAS K_SUB=16, so ONE 32-elem Q5_1 block = 2 K_SUB DPAS steps. The
// WG cooperatively dequants weight[N_PANEL_WS, 32] (ONE block per N-row) into SLM
// once per Q5_1 block, barrier, then every sub-group runs its 16 M-rows through
// 2 DPAS K-subs against the shared SLM weight, for both N-subs.
//
// INVARIANT (mirrors the Q4_K WS argument): the weight dequant happens ONLY in
// the cooperative SLM-fill — bpr times per WG (one WG per (chunk, n_panel)).
// Total dequant work = num_chunks · n_panels · bpr · (N_PANEL_WS rows × 32) =
// O(N·K) PER CHUNK, INDEPENDENT of M. M is split across the SAME WG's
// WG_THREADS_WS sub-groups (each owns 16 M-rows), so adding M rows adds DPAS
// work but NOT dequant work. ← the Round-4 "re-dequant per m-tile" bug cannot
// reappear: only lid < N_PANEL_WS threads ever touch the quantized weight.
//
// SLM weight tile: N_PANEL_WS rows × QK5_1 (32) K, bf16 = 16*32*2 = 1024 bytes.
// (Far smaller than the Q4_K 8 KB tile — 32-elem block vs 256-elem super-block.)
// Activation b_tile gather/VNNI and the transposed-acc store are UNCHANGED from
// the Q4_K WS kernel.
// ═════════════════════════════════════════════════════════════════════════════

static constexpr int Q5_1_BLK_K  = 32;   // QK5_1 — Q5_1 block K
static constexpr int Q5_1_QH     = 4;    // bytes of high-bits per block
static constexpr int Q5_1_QS     = 16;   // bytes of low-nibbles per block
// K_SUB per Q5_1 block: 32 / 16 = 2 DPAS K-subs.
static constexpr int Q5_1_KSUBS  = Q5_1_BLK_K / K_SUB;  // 2
// SLM weight tile: N_PANEL_WS rows × 32 K, bf16. 16*32 = 512 bf16 = 1024 bytes.
static constexpr int SLM_W_ELEMS_Q5_1 = N_PANEL_WS * Q5_1_BLK_K;  // 512 bf16

// In-register dequant of ONE Q5_1 32-elem block (4 qh + 16 qs bytes → 32 bf16)
// for ONE N row. Bit-exact to dequant_q5_1_to_bf16 (prefill_gemm_quant.cpp:442):
//   q5[i] = lo_or_hi_nibble | (qh_bit_i << 4),  w[i] = q5[i] * d + m.
// qs byte b: lo nibble = elem b, hi nibble = elem b+16.
ESIMD_INLINE simd<bf16, Q5_1_BLK_K> dequant_q5_1_one_block_gemm(
    const uint8_t* qh4, const uint8_t* qs16, float d, float m)
{
    using namespace esimd;
    uint32_t qh_u32 = (uint32_t)qh4[0]
                    | ((uint32_t)qh4[1] << 8)
                    | ((uint32_t)qh4[2] << 16)
                    | ((uint32_t)qh4[3] << 24);

    simd<uint8_t, 16> qs_v = block_load<uint8_t, 16>(qs16);
    simd<int32_t, 16> lo_n = simd<int32_t, 16>(qs_v & (uint8_t)0x0F);
    simd<int32_t, 16> hi_n = simd<int32_t, 16>((qs_v >> 4) & (uint8_t)0x0F);

    simd<int32_t, 16> bit_idx_lo(0, 1);             // 0..15
    simd<int32_t, 16> bit_idx_hi = bit_idx_lo + 16; // 16..31
    simd<int32_t, 16> qh_lo_bit =
        (simd<int32_t, 16>((int32_t)qh_u32) >> bit_idx_lo) & 0x01;
    simd<int32_t, 16> qh_hi_bit =
        (simd<int32_t, 16>((int32_t)qh_u32) >> bit_idx_hi) & 0x01;
    simd<int32_t, 16> q5_lo = lo_n | (qh_lo_bit << 4);
    simd<int32_t, 16> q5_hi = hi_n | (qh_hi_bit << 4);

    simd<bf16, Q5_1_BLK_K> w;
    simd<float, 16> w_lo_f = convert<float>(q5_lo);
    simd<float, 16> w_hi_f = convert<float>(q5_hi);
    w.template select<16, 1>(0)  = w_lo_f * d + m;
    w.template select<16, 1>(16) = w_hi_f * d + m;
    return w;
}

extern "C" LAIATH_LGRF_API
int laiath_esimd_dpas_ggemm_q5_1_soa_chunked_ws_lgrf(
    const void* chunks_ptr, int num_chunks,
    const void* d_base,        // fp16 [E, N_total, K/32]
    const void* m_base,        // fp16 [E, N_total, K/32]
    const void* qh_base,       // u8   [E, N_total, K/32, 4]
    const void* qs_base,       // u8   [E, N_total, K/32, 16]
    const void* input_bf16,    // u16  [total_m, K]
    void*       output_bf16,   // u16  [total_m, N_total]
    int N_total, int K)
{
    if ((K % Q5_1_BLK_K) != 0 || (N_total % N_PANEL_WS) != 0) {
        std::fprintf(stderr,
            "[LAIATH-LGRF q5_1_dpas_gemm_ws] unsupported shape N=%d K=%d "
            "(need K%%%d==0, N%%%d==0)\n", N_total, K, Q5_1_BLK_K, N_PANEL_WS);
        return -1;
    }
    if (num_chunks <= 0) return 0;

    try {
        auto& queue = get_lgrf_queue_q4k_gemm();
        const fp16*    d_arr   = reinterpret_cast<const fp16*>(d_base);
        const fp16*    m_arr   = reinterpret_cast<const fp16*>(m_base);
        const uint8_t* qh_arr  = reinterpret_cast<const uint8_t*>(qh_base);
        const uint8_t* qs_arr  = reinterpret_cast<const uint8_t*>(qs_base);
        const uint16_t* input  = reinterpret_cast<const uint16_t*>(input_bf16);
        uint16_t*       output = reinterpret_cast<uint16_t*>(output_bf16);
        const int*      chunks_i = reinterpret_cast<const int*>(chunks_ptr);

        const int blocks_per_row = K / Q5_1_BLK_K;       // 32-elem blocks (bpr)
        const int n_tiles        = N_total / N_PANEL_WS; // 16-col panels
        const size_t n_wgs   = (size_t)num_chunks * n_tiles;
        sycl::nd_range<1> ndr(
            sycl::range<1>(n_wgs * WG_THREADS_WS),
            sycl::range<1>(WG_THREADS_WS));

        const size_t stride_d_per_exp  = (size_t)N_total * blocks_per_row;            // fp16 elems
        const size_t stride_qh_per_exp = (size_t)N_total * blocks_per_row * Q5_1_QH;  // bytes
        const size_t stride_qs_per_exp = (size_t)N_total * blocks_per_row * Q5_1_QS;  // bytes

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                ndr,
                [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                    using namespace esimd;
                    slm_init<SLM_W_ELEMS_Q5_1 * sizeof(bf16)>();

                    const int wg_id    = (int)it.get_group(0);
                    const int lid      = (int)it.get_local_id(0);
                    const int n_idx    = wg_id % n_tiles;
                    const int chunk_id = wg_id / n_tiles;

                    const int eid = chunks_i[chunk_id * 3 + 0];
                    const int t0  = chunks_i[chunk_id * 3 + 1];
                    const int nt  = chunks_i[chunk_id * 3 + 2];
                    if (nt <= 0) return;

                    const int n_base  = n_idx * N_PANEL_WS;
                    const int m_start = lid * M_SUB16;          // this thread's rows
                    const int valid_m = (m_start >= nt) ? 0
                                      : ((m_start + M_SUB16 <= nt) ? M_SUB16
                                                                   : (nt - m_start));
                    const int t_base  = t0 + m_start;

                    // Per-expert weight bases.
                    const fp16*    d_e  = d_arr  + (size_t)eid * stride_d_per_exp;
                    const fp16*    m_e  = m_arr  + (size_t)eid * stride_d_per_exp;
                    const uint8_t* qh_e = qh_arr + (size_t)eid * stride_qh_per_exp;
                    const uint8_t* qs_e = qs_arr + (size_t)eid * stride_qs_per_exp;

                    // Two f32 accumulators, one per N-sub (each N_TILE=8 wide):
                    // acc_s[ni*16 + mj] = C[m_start+mj, n_base + s*N_TILE + ni].
                    simd<float, N_TILE * M_SUB16> acc0(0.0f);
                    simd<float, N_TILE * M_SUB16> acc1(0.0f);

                    // Per-row gather offsets for this thread's 16 M-rows.
                    simd<uint32_t, M_SUB16> m_row_base;
                    #pragma unroll
                    for (int m = 0; m < M_SUB16; m++) {
                        int row = (m < valid_m) ? (t_base + m)
                                                : (t_base + (valid_m > 0 ? valid_m - 1 : 0));
                        m_row_base[m] = (uint32_t)((size_t)row * K * sizeof(uint16_t));
                    }

                    for (int blk = 0; blk < blocks_per_row; blk++) {
                        // ===== Cooperative dequant weight[N_PANEL_WS,32] → SLM =====
                        // N_PANEL_WS rows split across the first N_PANEL_WS threads;
                        // each dequants ONE N-row's 32-elem Q5_1 block → SLM. This
                        // is the ONLY dequant: blocks_per_row times per WG =
                        // O(N·K), INDEPENDENT of M. ✓
                        if (lid < N_PANEL_WS) {
                            const int n_idx_g = n_base + lid;
                            const fp16*    d_p  = d_e  + (size_t)n_idx_g * blocks_per_row + blk;
                            const fp16*    m_p  = m_e  + (size_t)n_idx_g * blocks_per_row + blk;
                            const uint8_t* qh_p = qh_e + ((size_t)n_idx_g * blocks_per_row + blk) * Q5_1_QH;
                            const uint8_t* qs_p = qs_e + ((size_t)n_idx_g * blocks_per_row + blk) * Q5_1_QS;
                            const float    d_v  = (float)(*d_p);
                            const float    m_v  = (float)(*m_p);
                            simd<bf16, Q5_1_BLK_K> w_row =
                                dequant_q5_1_one_block_gemm(qh_p, qs_p, d_v, m_v);
                            slm_block_store<bf16, Q5_1_BLK_K>(
                                (uint32_t)(lid * Q5_1_BLK_K * sizeof(bf16)), w_row);
                        }
                        barrier();

                        if (valid_m > 0) {
                            // Read the shared dequanted weight panel (N_PANEL_WS×32).
                            simd<bf16, SLM_W_ELEMS_Q5_1> w_tile =
                                slm_block_load<bf16, SLM_W_ELEMS_Q5_1>(0);

                            #pragma unroll
                            for (int ksub = 0; ksub < Q5_1_KSUBS; ksub++) {
                                const uint32_t k_off_bytes =
                                    (uint32_t)((blk * Q5_1_BLK_K + ksub * K_SUB)
                                               * sizeof(uint16_t));
                                // b_tile shared across both N-subs (same M rows,
                                // same K slice): gather ONCE per ksub.
                                simd<uint32_t, M_SUB16 * 8> raw_u32 =
                                    xesimd::lsc_gather<uint32_t, 8,
                                        xesimd::lsc_data_size::u32,
                                        xesimd::cache_hint::cached,
                                        xesimd::cache_hint::cached,
                                        M_SUB16, uint32_t>(
                                        reinterpret_cast<const uint32_t*>(input),
                                        m_row_base + k_off_bytes);
                                simd<bf16, M_SUB16 * K_SUB> b_tile =
                                    raw_u32.template bit_cast_view<bf16>();

                                // a_tile for N-sub 0 (SLM rows [0,N_TILE)).
                                // SLM row stride is Q5_1_BLK_K (32), ksub picks the
                                // K_SUB=16 slice within the 32-elem block.
                                simd<bf16, N_TILE * K_SUB> a_tile0;
                                #pragma unroll
                                for (int nrow = 0; nrow < N_TILE; nrow++) {
                                    a_tile0.template select<K_SUB, 1>(nrow * K_SUB) =
                                        w_tile.template select<K_SUB, 1>(
                                            nrow * Q5_1_BLK_K + ksub * K_SUB);
                                }
                                acc0 = xmx_ns::dpas<8, 8, float, float, bf16, bf16>(
                                    acc0, b_tile, a_tile0);

                                // a_tile for N-sub 1 (SLM rows [N_TILE,2*N_TILE)).
                                simd<bf16, N_TILE * K_SUB> a_tile1;
                                #pragma unroll
                                for (int nrow = 0; nrow < N_TILE; nrow++) {
                                    a_tile1.template select<K_SUB, 1>(nrow * K_SUB) =
                                        w_tile.template select<K_SUB, 1>(
                                            (N_TILE + nrow) * Q5_1_BLK_K + ksub * K_SUB);
                                }
                                acc1 = xmx_ns::dpas<8, 8, float, float, bf16, bf16>(
                                    acc1, b_tile, a_tile1);
                            }
                        }
                        // Re-sync before the next block overwrites SLM.
                        barrier();
                    }  // blk

                    // ===== Transpose & store this thread's valid rows × N_PANEL =====
                    if (valid_m > 0) {
                        simd<bf16, N_TILE * M_SUB16> acc0_bf = convert<bf16>(acc0);
                        simd<bf16, N_TILE * M_SUB16> acc1_bf = convert<bf16>(acc1);
                        simd<uint16_t, N_TILE * M_SUB16> acc0_u16 =
                            acc0_bf.template bit_cast_view<uint16_t>();
                        simd<uint16_t, N_TILE * M_SUB16> acc1_u16 =
                            acc1_bf.template bit_cast_view<uint16_t>();
                        #pragma unroll
                        for (int mj = 0; mj < M_SUB16; mj++) {
                            if (mj >= valid_m) break;
                            simd<uint16_t, N_PANEL_WS> row;
                            #pragma unroll
                            for (int ni = 0; ni < N_TILE; ni++) {
                                row[ni]          = acc0_u16[ni * M_SUB16 + mj];
                                row[N_TILE + ni] = acc1_u16[ni * M_SUB16 + mj];
                            }
                            block_store<uint16_t, N_PANEL_WS>(
                                output + (size_t)(t_base + mj) * N_total + n_base, row);
                        }
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH-LGRF q5_1_dpas_gemm_ws] error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH-LGRF q5_1_dpas_gemm_ws] error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH-LGRF q5_1_dpas_gemm_ws] unknown foreign exception\n");
        return -3;
    }
}

// ═════════════════════════════════════════════════════════════════════════════
// R98 Lever A: M-REUSE variant of the Q5_1 weight-stationary DPAS GEMM.
//
// WHY — the Round-6 WS kernel above caps M at WS_MAX_M=256 rows per chunk
// (WG_THREADS_WS=16 sub-groups × M_SUB16=16 rows). An expert with nt>256 is
// host-split into ceil(nt/256) chunks, and EACH chunk becomes a fresh WG that
// RE-READS the same expert weights from GLOBAL memory in its cooperative SLM
// dequant. That per-chunk weight re-read is the Gemma-4 prefill reload-floor
// ceiling (MOE_PREDEQUANT_VERDICT_2026-07-17.md): larger prefill chunks push
// more tokens/expert past 256, inflating total weight reads.
//
// THE FIX — an in-thread M-block loop. Each WG now covers
// M_BLOCKS_WS_Q5_1 × 256 rows: the SAME cooperatively-dequanted SLM weight tile
// (built ONCE per Q5_1 block) is reused by M_BLOCKS_WS_Q5_1 m-blocks. Loop order
// is K-outer / m-block-inner so the O(N·K) weight-dequant invariant is
// UNTOUCHED — only DPAS + activation gathers scale with M. 16-way M-parallelism
// per WG is retained, so this is NOT the Round-5 option-(a) occupancy-death
// (which collapsed ALL M into one serial thread); the aggregate WG count across
// all active experts still fills the machine.
//
// NUMERICS — per (row, n) the DPAS f32-accumulation order is IDENTICAL to the WS
// kernel above (same block order, same ksub order). An m-block is exactly the
// old kernel's 256-row chunk, so a given row's output is INDEPENDENT of
// M_BLOCKS_WS_Q5_1 ⇒ bit-identical to the WS kernel for rows an M≤256 chunk
// would produce. Caller splits nt > M_BLOCKS_WS_Q5_1*256.
//
// REGISTER BUDGET (Q5_1, low risk): acc = 2 × (N_TILE·M_SUB16) × M_BLOCKS f32;
// @M_BLOCKS=4 = 4 KB, + 1 KB SLM w_tile + ~1 KB temporaries ≈ 6 KB, comfortable
// in the 256-GRF (16 KB) doubleGRF file.
// ═════════════════════════════════════════════════════════════════════════════

static constexpr int M_BLOCKS_WS_Q5_1 = 4;   // in-thread m-blocks (each 256 rows)
static constexpr int MAX_M_PER_CHUNK_WS_Q5_1_MREUSE =
    MAX_M_PER_CHUNK_WS * M_BLOCKS_WS_Q5_1;   // 1024

extern "C" LAIATH_LGRF_API
int laiath_esimd_dpas_ggemm_q5_1_soa_chunked_ws_mreuse_lgrf(
    const void* chunks_ptr, int num_chunks,
    const void* d_base,        // fp16 [E, N_total, K/32]
    const void* m_base,        // fp16 [E, N_total, K/32]
    const void* qh_base,       // u8   [E, N_total, K/32, 4]
    const void* qs_base,       // u8   [E, N_total, K/32, 16]
    const void* input_bf16,    // u16  [total_m, K]
    void*       output_bf16,   // u16  [total_m, N_total]
    int N_total, int K)
{
    if ((K % Q5_1_BLK_K) != 0 || (N_total % N_PANEL_WS) != 0) {
        std::fprintf(stderr,
            "[LAIATH-LGRF q5_1_dpas_gemm_ws_mreuse] unsupported shape N=%d K=%d "
            "(need K%%%d==0, N%%%d==0)\n", N_total, K, Q5_1_BLK_K, N_PANEL_WS);
        return -1;
    }
    if (num_chunks <= 0) return 0;

    try {
        auto& queue = get_lgrf_queue_q4k_gemm();
        const fp16*    d_arr   = reinterpret_cast<const fp16*>(d_base);
        const fp16*    m_arr   = reinterpret_cast<const fp16*>(m_base);
        const uint8_t* qh_arr  = reinterpret_cast<const uint8_t*>(qh_base);
        const uint8_t* qs_arr  = reinterpret_cast<const uint8_t*>(qs_base);
        const uint16_t* input  = reinterpret_cast<const uint16_t*>(input_bf16);
        uint16_t*       output = reinterpret_cast<uint16_t*>(output_bf16);
        const int*      chunks_i = reinterpret_cast<const int*>(chunks_ptr);

        const int blocks_per_row = K / Q5_1_BLK_K;       // 32-elem blocks (bpr)
        const int n_tiles        = N_total / N_PANEL_WS; // 16-col panels
        const size_t n_wgs   = (size_t)num_chunks * n_tiles;
        sycl::nd_range<1> ndr(
            sycl::range<1>(n_wgs * WG_THREADS_WS),
            sycl::range<1>(WG_THREADS_WS));

        const size_t stride_d_per_exp  = (size_t)N_total * blocks_per_row;            // fp16 elems
        const size_t stride_qh_per_exp = (size_t)N_total * blocks_per_row * Q5_1_QH;  // bytes
        const size_t stride_qs_per_exp = (size_t)N_total * blocks_per_row * Q5_1_QS;  // bytes

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                ndr,
                [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                    using namespace esimd;
                    slm_init<SLM_W_ELEMS_Q5_1 * sizeof(bf16)>();

                    const int wg_id    = (int)it.get_group(0);
                    const int lid      = (int)it.get_local_id(0);
                    const int n_idx    = wg_id % n_tiles;
                    const int chunk_id = wg_id / n_tiles;

                    const int eid = chunks_i[chunk_id * 3 + 0];
                    const int t0  = chunks_i[chunk_id * 3 + 1];
                    const int nt  = chunks_i[chunk_id * 3 + 2];
                    if (nt <= 0) return;

                    const int n_base = n_idx * N_PANEL_WS;

                    // ---- Per-mblock valid-row count, token base, gather offsets ----
                    // m-block mb, thread lid owns rows [mb*256 + lid*16 .. +16).
                    int valid_m[M_BLOCKS_WS_Q5_1];
                    int t_base_mb[M_BLOCKS_WS_Q5_1];
                    simd<uint32_t, M_SUB16> m_row_base[M_BLOCKS_WS_Q5_1];
                    bool any_valid = false;
                    #pragma unroll
                    for (int mb = 0; mb < M_BLOCKS_WS_Q5_1; mb++) {
                        const int m_start = mb * MAX_M_PER_CHUNK_WS + lid * M_SUB16;
                        const int vm = (m_start >= nt) ? 0
                                     : ((m_start + M_SUB16 <= nt) ? M_SUB16
                                                                  : (nt - m_start));
                        valid_m[mb]  = vm;
                        t_base_mb[mb] = t0 + m_start;
                        if (vm > 0) any_valid = true;
                        #pragma unroll
                        for (int m = 0; m < M_SUB16; m++) {
                            int row = (m < vm) ? (t_base_mb[mb] + m)
                                               : (t_base_mb[mb] + (vm > 0 ? vm - 1 : 0));
                            m_row_base[mb][m] =
                                (uint32_t)((size_t)row * K * sizeof(uint16_t));
                        }
                    }

                    // Per-expert weight bases.
                    const fp16*    d_e  = d_arr  + (size_t)eid * stride_d_per_exp;
                    const fp16*    m_e  = m_arr  + (size_t)eid * stride_d_per_exp;
                    const uint8_t* qh_e = qh_arr + (size_t)eid * stride_qh_per_exp;
                    const uint8_t* qs_e = qs_arr + (size_t)eid * stride_qs_per_exp;

                    // One wide accumulator per N-sub, sliced per m-block:
                    // acc0[mb*128 + ni*16 + mj] = C[row(mb,mj), n_base + ni].
                    simd<float, N_TILE * M_SUB16 * M_BLOCKS_WS_Q5_1> acc0(0.0f);
                    simd<float, N_TILE * M_SUB16 * M_BLOCKS_WS_Q5_1> acc1(0.0f);
                    constexpr int ACC_MB = N_TILE * M_SUB16;  // 128 lanes / m-block

                    for (int blk = 0; blk < blocks_per_row; blk++) {
                        // ===== Cooperative dequant weight[N_PANEL_WS,32] → SLM =====
                        // UNCHANGED from the WS kernel: N_PANEL_WS rows split across
                        // the first N_PANEL_WS threads, each dequants ONE N-row's
                        // 32-elem Q5_1 block. blocks_per_row times per WG = O(N·K),
                        // INDEPENDENT of M (now amortized over M_BLOCKS m-blocks). ✓
                        if (lid < N_PANEL_WS) {
                            const int n_idx_g = n_base + lid;
                            const fp16*    d_p  = d_e  + (size_t)n_idx_g * blocks_per_row + blk;
                            const fp16*    m_p  = m_e  + (size_t)n_idx_g * blocks_per_row + blk;
                            const uint8_t* qh_p = qh_e + ((size_t)n_idx_g * blocks_per_row + blk) * Q5_1_QH;
                            const uint8_t* qs_p = qs_e + ((size_t)n_idx_g * blocks_per_row + blk) * Q5_1_QS;
                            const float    d_v  = (float)(*d_p);
                            const float    m_v  = (float)(*m_p);
                            simd<bf16, Q5_1_BLK_K> w_row =
                                dequant_q5_1_one_block_gemm(qh_p, qs_p, d_v, m_v);
                            slm_block_store<bf16, Q5_1_BLK_K>(
                                (uint32_t)(lid * Q5_1_BLK_K * sizeof(bf16)), w_row);
                        }
                        barrier();

                        if (any_valid) {
                            // Shared dequanted weight panel (N_PANEL_WS×32), loaded
                            // ONCE per block and reused across ALL m-blocks.
                            simd<bf16, SLM_W_ELEMS_Q5_1> w_tile =
                                slm_block_load<bf16, SLM_W_ELEMS_Q5_1>(0);

                            #pragma unroll
                            for (int ksub = 0; ksub < Q5_1_KSUBS; ksub++) {
                                const uint32_t k_off_bytes =
                                    (uint32_t)((blk * Q5_1_BLK_K + ksub * K_SUB)
                                               * sizeof(uint16_t));
                                // a_tiles depend only on (w_tile, ksub), NOT on the
                                // m-block — build ONCE, reuse across m-blocks.
                                simd<bf16, N_TILE * K_SUB> a_tile0;
                                #pragma unroll
                                for (int nrow = 0; nrow < N_TILE; nrow++) {
                                    a_tile0.template select<K_SUB, 1>(nrow * K_SUB) =
                                        w_tile.template select<K_SUB, 1>(
                                            nrow * Q5_1_BLK_K + ksub * K_SUB);
                                }
                                simd<bf16, N_TILE * K_SUB> a_tile1;
                                #pragma unroll
                                for (int nrow = 0; nrow < N_TILE; nrow++) {
                                    a_tile1.template select<K_SUB, 1>(nrow * K_SUB) =
                                        w_tile.template select<K_SUB, 1>(
                                            (N_TILE + nrow) * Q5_1_BLK_K + ksub * K_SUB);
                                }

                                #pragma unroll
                                for (int mb = 0; mb < M_BLOCKS_WS_Q5_1; mb++) {
                                    if (valid_m[mb] <= 0) continue;
                                    // b_tile: this m-block's 16 rows × K_SUB (VNNI).
                                    simd<uint32_t, M_SUB16 * 8> raw_u32 =
                                        xesimd::lsc_gather<uint32_t, 8,
                                            xesimd::lsc_data_size::u32,
                                            xesimd::cache_hint::cached,
                                            xesimd::cache_hint::cached,
                                            M_SUB16, uint32_t>(
                                            reinterpret_cast<const uint32_t*>(input),
                                            m_row_base[mb] + k_off_bytes);
                                    simd<bf16, M_SUB16 * K_SUB> b_tile =
                                        raw_u32.template bit_cast_view<bf16>();

                                    simd<float, ACC_MB> a0 =
                                        acc0.template select<ACC_MB, 1>(mb * ACC_MB);
                                    a0 = xmx_ns::dpas<8, 8, float, float, bf16, bf16>(
                                        a0, b_tile, a_tile0);
                                    acc0.template select<ACC_MB, 1>(mb * ACC_MB) = a0;

                                    simd<float, ACC_MB> a1 =
                                        acc1.template select<ACC_MB, 1>(mb * ACC_MB);
                                    a1 = xmx_ns::dpas<8, 8, float, float, bf16, bf16>(
                                        a1, b_tile, a_tile1);
                                    acc1.template select<ACC_MB, 1>(mb * ACC_MB) = a1;
                                }
                            }
                        }
                        // Re-sync before the next block overwrites SLM.
                        barrier();
                    }  // blk

                    // ===== Transpose & store each m-block's valid rows × N_PANEL ==
                    #pragma unroll
                    for (int mb = 0; mb < M_BLOCKS_WS_Q5_1; mb++) {
                        if (valid_m[mb] <= 0) continue;
                        simd<float, ACC_MB> a0 =
                            acc0.template select<ACC_MB, 1>(mb * ACC_MB);
                        simd<float, ACC_MB> a1 =
                            acc1.template select<ACC_MB, 1>(mb * ACC_MB);
                        simd<bf16, ACC_MB> acc0_bf = convert<bf16>(a0);
                        simd<bf16, ACC_MB> acc1_bf = convert<bf16>(a1);
                        simd<uint16_t, ACC_MB> acc0_u16 =
                            acc0_bf.template bit_cast_view<uint16_t>();
                        simd<uint16_t, ACC_MB> acc1_u16 =
                            acc1_bf.template bit_cast_view<uint16_t>();
                        #pragma unroll
                        for (int mj = 0; mj < M_SUB16; mj++) {
                            if (mj >= valid_m[mb]) break;
                            simd<uint16_t, N_PANEL_WS> row;
                            #pragma unroll
                            for (int ni = 0; ni < N_TILE; ni++) {
                                row[ni]          = acc0_u16[ni * M_SUB16 + mj];
                                row[N_TILE + ni] = acc1_u16[ni * M_SUB16 + mj];
                            }
                            block_store<uint16_t, N_PANEL_WS>(
                                output + (size_t)(t_base_mb[mb] + mj) * N_total + n_base,
                                row);
                        }
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH-LGRF q5_1_dpas_gemm_ws_mreuse] error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH-LGRF q5_1_dpas_gemm_ws_mreuse] error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH-LGRF q5_1_dpas_gemm_ws_mreuse] unknown foreign exception\n");
        return -3;
    }
}

// ═════════════════════════════════════════════════════════════════════════════
// R98 (Gemma4 prefill TTFT): Q8_0 sibling of the Round-6 WEIGHT-STATIONARY DPAS
// GEMM. Target: Gemma4 MoE DOWN projection for the ONE layer (layer 29) whose
// down-proj is Q8_0 (all other layers are Q5_1). That layer's high-nt experts
// today fall straight to the per-expert oneDNN loop
// (laiath_onednn_moe_expert_q8_0_bf16io) — the same per-expert submit-storm the
// Q5_1 WS kernel already eliminated for layers 0..28. This kernel closes that
// last gap so the Q8_0 down branch gains the identical ws_dpas_down fast path.
//
// SAME frame as laiath_esimd_dpas_ggemm_q5_1_soa_chunked_ws_lgrf above — the
// SLM-cooperative WS tiling, the nd_range (one WG per (chunk, n_panel), 16
// M-sub-groups), the activation gather/VNNI, the two-N-sub DPAS, and the
// transposed-acc store are byte-for-byte identical. ONLY the in-SLM dequant
// block is swapped Q5_1 → Q8_0. Down shape (identical to Q5_1 down):
//   N_total = hidden       = 2816   (output rows / DPAS B-rows)
//   K       = intermediate = 704    (contraction; bpr = K/32 = 22)
//
// Q8_0 vs Q5_1 differences that change the dequant step ONLY:
//   * Block = 32 elements (QK8_0), bpr = K/32 — SAME block K as Q5_1, so ONE
//     block is still exactly 2 DPAS K-subs (K_SUB=16). No K-tiling change.
//   * Per block: ONE fp16 scale `d` and 32 int8 values. NO min, NO qh high-bit
//     plane, NO nibble unpack. w[i] = (float)v_i8[i] * d  — the simplest of the
//     three formats. Bit-exact to the s8×scale reconstruction in
//     laiath_esimd_q8_0_soa_chunked_bf16io (the LOW-nt GGEMV path in the SAME
//     down stage, esimd_dequant_matvec.cpp:5130) and to the oneDNN baseline's
//     PGQ_BF16_S8_SCALE contract.
//
// SOA layout / per-expert strides (matches the Q8_0 GGEMV + the moe_gemma4.rs
// non-WS Q8_0 arm's de_stride_sc / de_stride_v exactly):
//   scales : fp16 [E, N_total, bpr]   per-expert stride = N_total*bpr  (fp16 elems)
//   values : i8   [E, N_total, K]     per-expert stride = N_total*K    (i8 bytes)
//   per-N-row: scale + n_idx_g*bpr ; values + n_idx_g*K  (i8, K bytes/row)
//
// INVARIANT (mirrors the Q5_1 WS argument): the weight dequant happens ONLY in
// the cooperative SLM-fill — bpr times per WG (one WG per (chunk, n_panel)).
// Total dequant = O(N·K) PER CHUNK, INDEPENDENT of M. M is split across the SAME
// WG's WG_THREADS_WS sub-groups (each owns 16 M-rows). Only lid < N_PANEL_WS
// threads ever touch the quantized weight → the Round-4 "re-dequant per m-tile"
// bug cannot reappear.
//
// SLM weight tile: N_PANEL_WS rows × 32 K bf16 = 16*32*2 = 1024 bytes
// (identical size to the Q5_1 tile). Activation gather/VNNI and the transposed
// store are UNCHANGED from the Q5_1 WS kernel.
// ═════════════════════════════════════════════════════════════════════════════

static constexpr int Q8_0_BLK_K = 32;   // QK8_0 — Q8_0 block K
// K_SUB per Q8_0 block: 32 / 16 = 2 DPAS K-subs (same as Q5_1).
static constexpr int Q8_0_KSUBS = Q8_0_BLK_K / K_SUB;  // 2
// SLM weight tile: N_PANEL_WS rows × 32 K, bf16 = 16*32 = 512 bf16 = 1024 bytes.
static constexpr int SLM_W_ELEMS_Q8_0 = N_PANEL_WS * Q8_0_BLK_K;  // 512 bf16

// In-register dequant of ONE Q8_0 32-elem block (32 int8 values + 1 fp16 scale
// → 32 bf16) for ONE N row. Bit-exact to the s8×scale reconstruction in
// laiath_esimd_q8_0_soa_chunked_bf16io: w[i] = (float)v[i] * d.
ESIMD_INLINE simd<bf16, Q8_0_BLK_K> dequant_q8_0_one_block_gemm(
    const int8_t* v32, float d)
{
    using namespace esimd;
    simd<int8_t, Q8_0_BLK_K> qv = block_load<int8_t, Q8_0_BLK_K>(v32);
    simd<float, Q8_0_BLK_K> w_f = convert<float>(qv) * d;
    simd<bf16, Q8_0_BLK_K> w = w_f;
    return w;
}

extern "C" LAIATH_LGRF_API
int laiath_esimd_dpas_ggemm_q8_0_soa_chunked_ws_lgrf(
    const void* chunks_ptr, int num_chunks,
    const void* scales_base,   // fp16 [E, N_total, K/32]
    const void* values_base,   // i8   [E, N_total, K]
    const void* input_bf16,    // u16  [total_m, K]
    void*       output_bf16,   // u16  [total_m, N_total]
    int N_total, int K)
{
    if ((K % Q8_0_BLK_K) != 0 || (N_total % N_PANEL_WS) != 0) {
        std::fprintf(stderr,
            "[LAIATH-LGRF q8_0_dpas_gemm_ws] unsupported shape N=%d K=%d "
            "(need K%%%d==0, N%%%d==0)\n", N_total, K, Q8_0_BLK_K, N_PANEL_WS);
        return -1;
    }
    if (num_chunks <= 0) return 0;

    try {
        auto& queue = get_lgrf_queue_q4k_gemm();
        const fp16*    sc_arr  = reinterpret_cast<const fp16*>(scales_base);
        const int8_t*  v_arr   = reinterpret_cast<const int8_t*>(values_base);
        const uint16_t* input  = reinterpret_cast<const uint16_t*>(input_bf16);
        uint16_t*       output = reinterpret_cast<uint16_t*>(output_bf16);
        const int*      chunks_i = reinterpret_cast<const int*>(chunks_ptr);

        const int blocks_per_row = K / Q8_0_BLK_K;       // 32-elem blocks (bpr)
        const int n_tiles        = N_total / N_PANEL_WS; // 16-col panels
        const size_t n_wgs   = (size_t)num_chunks * n_tiles;
        sycl::nd_range<1> ndr(
            sycl::range<1>(n_wgs * WG_THREADS_WS),
            sycl::range<1>(WG_THREADS_WS));

        const size_t stride_sc_per_exp = (size_t)N_total * blocks_per_row; // fp16 elems
        const size_t stride_v_per_exp  = (size_t)N_total * K;              // i8 bytes

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                ndr,
                [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                    using namespace esimd;
                    slm_init<SLM_W_ELEMS_Q8_0 * sizeof(bf16)>();

                    const int wg_id    = (int)it.get_group(0);
                    const int lid      = (int)it.get_local_id(0);
                    const int n_idx    = wg_id % n_tiles;
                    const int chunk_id = wg_id / n_tiles;

                    const int eid = chunks_i[chunk_id * 3 + 0];
                    const int t0  = chunks_i[chunk_id * 3 + 1];
                    const int nt  = chunks_i[chunk_id * 3 + 2];
                    if (nt <= 0) return;

                    const int n_base  = n_idx * N_PANEL_WS;
                    const int m_start = lid * M_SUB16;          // this thread's rows
                    const int valid_m = (m_start >= nt) ? 0
                                      : ((m_start + M_SUB16 <= nt) ? M_SUB16
                                                                   : (nt - m_start));
                    const int t_base  = t0 + m_start;

                    // Per-expert weight bases.
                    const fp16*   sc_e = sc_arr + (size_t)eid * stride_sc_per_exp;
                    const int8_t* v_e  = v_arr  + (size_t)eid * stride_v_per_exp;

                    // Two f32 accumulators, one per N-sub (each N_TILE=8 wide):
                    // acc_s[ni*16 + mj] = C[m_start+mj, n_base + s*N_TILE + ni].
                    simd<float, N_TILE * M_SUB16> acc0(0.0f);
                    simd<float, N_TILE * M_SUB16> acc1(0.0f);

                    // Per-row gather offsets for this thread's 16 M-rows.
                    simd<uint32_t, M_SUB16> m_row_base;
                    #pragma unroll
                    for (int m = 0; m < M_SUB16; m++) {
                        int row = (m < valid_m) ? (t_base + m)
                                                : (t_base + (valid_m > 0 ? valid_m - 1 : 0));
                        m_row_base[m] = (uint32_t)((size_t)row * K * sizeof(uint16_t));
                    }

                    for (int blk = 0; blk < blocks_per_row; blk++) {
                        // ===== Cooperative dequant weight[N_PANEL_WS,32] → SLM =====
                        // N_PANEL_WS rows split across the first N_PANEL_WS threads;
                        // each dequants ONE N-row's 32-elem Q8_0 block → SLM. This
                        // is the ONLY dequant: blocks_per_row times per WG =
                        // O(N·K), INDEPENDENT of M. ✓
                        if (lid < N_PANEL_WS) {
                            const int n_idx_g = n_base + lid;
                            const fp16*   sc_p = sc_e + (size_t)n_idx_g * blocks_per_row + blk;
                            const int8_t* v_p  = v_e  + (size_t)n_idx_g * K + (size_t)blk * Q8_0_BLK_K;
                            const float   d_v  = (float)(*sc_p);
                            simd<bf16, Q8_0_BLK_K> w_row =
                                dequant_q8_0_one_block_gemm(v_p, d_v);
                            slm_block_store<bf16, Q8_0_BLK_K>(
                                (uint32_t)(lid * Q8_0_BLK_K * sizeof(bf16)), w_row);
                        }
                        barrier();

                        if (valid_m > 0) {
                            // Read the shared dequanted weight panel (N_PANEL_WS×32).
                            simd<bf16, SLM_W_ELEMS_Q8_0> w_tile =
                                slm_block_load<bf16, SLM_W_ELEMS_Q8_0>(0);

                            #pragma unroll
                            for (int ksub = 0; ksub < Q8_0_KSUBS; ksub++) {
                                const uint32_t k_off_bytes =
                                    (uint32_t)((blk * Q8_0_BLK_K + ksub * K_SUB)
                                               * sizeof(uint16_t));
                                // b_tile shared across both N-subs (same M rows,
                                // same K slice): gather ONCE per ksub.
                                simd<uint32_t, M_SUB16 * 8> raw_u32 =
                                    xesimd::lsc_gather<uint32_t, 8,
                                        xesimd::lsc_data_size::u32,
                                        xesimd::cache_hint::cached,
                                        xesimd::cache_hint::cached,
                                        M_SUB16, uint32_t>(
                                        reinterpret_cast<const uint32_t*>(input),
                                        m_row_base + k_off_bytes);
                                simd<bf16, M_SUB16 * K_SUB> b_tile =
                                    raw_u32.template bit_cast_view<bf16>();

                                // a_tile for N-sub 0 (SLM rows [0,N_TILE)).
                                // SLM row stride is Q8_0_BLK_K (32), ksub picks the
                                // K_SUB=16 slice within the 32-elem block.
                                simd<bf16, N_TILE * K_SUB> a_tile0;
                                #pragma unroll
                                for (int nrow = 0; nrow < N_TILE; nrow++) {
                                    a_tile0.template select<K_SUB, 1>(nrow * K_SUB) =
                                        w_tile.template select<K_SUB, 1>(
                                            nrow * Q8_0_BLK_K + ksub * K_SUB);
                                }
                                acc0 = xmx_ns::dpas<8, 8, float, float, bf16, bf16>(
                                    acc0, b_tile, a_tile0);

                                // a_tile for N-sub 1 (SLM rows [N_TILE,2*N_TILE)).
                                simd<bf16, N_TILE * K_SUB> a_tile1;
                                #pragma unroll
                                for (int nrow = 0; nrow < N_TILE; nrow++) {
                                    a_tile1.template select<K_SUB, 1>(nrow * K_SUB) =
                                        w_tile.template select<K_SUB, 1>(
                                            (N_TILE + nrow) * Q8_0_BLK_K + ksub * K_SUB);
                                }
                                acc1 = xmx_ns::dpas<8, 8, float, float, bf16, bf16>(
                                    acc1, b_tile, a_tile1);
                            }
                        }
                        // Re-sync before the next block overwrites SLM.
                        barrier();
                    }  // blk

                    // ===== Transpose & store this thread's valid rows × N_PANEL =====
                    if (valid_m > 0) {
                        simd<bf16, N_TILE * M_SUB16> acc0_bf = convert<bf16>(acc0);
                        simd<bf16, N_TILE * M_SUB16> acc1_bf = convert<bf16>(acc1);
                        simd<uint16_t, N_TILE * M_SUB16> acc0_u16 =
                            acc0_bf.template bit_cast_view<uint16_t>();
                        simd<uint16_t, N_TILE * M_SUB16> acc1_u16 =
                            acc1_bf.template bit_cast_view<uint16_t>();
                        #pragma unroll
                        for (int mj = 0; mj < M_SUB16; mj++) {
                            if (mj >= valid_m) break;
                            simd<uint16_t, N_PANEL_WS> row;
                            #pragma unroll
                            for (int ni = 0; ni < N_TILE; ni++) {
                                row[ni]          = acc0_u16[ni * M_SUB16 + mj];
                                row[N_TILE + ni] = acc1_u16[ni * M_SUB16 + mj];
                            }
                            block_store<uint16_t, N_PANEL_WS>(
                                output + (size_t)(t_base + mj) * N_total + n_base, row);
                        }
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH-LGRF q8_0_dpas_gemm_ws] error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH-LGRF q8_0_dpas_gemm_ws] error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH-LGRF q8_0_dpas_gemm_ws] unknown foreign exception\n");
        return -3;
    }
}
