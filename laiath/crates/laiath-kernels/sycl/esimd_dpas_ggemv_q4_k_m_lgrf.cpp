// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// DPAS-fp16 Q4_K m-batched GEMV — doubleGRF LGRF satellite kernel.
//
// WHY THIS FILE EXISTS (DFlash2 real-MxN continuous batching):
//   `utils.rs::quant_matvec_bf16in_kq_m` can only issue a SINGLE dispatch for
//   m>15 when a wide-m DPAS kernel exists for the dtype. Before this file only
//   Q8_0 (esimd_dpas_ggemv_q8_0_m_lgrf.cpp) and Q6_K
//   (esimd_dpas_ggemv_q6_k_m_lgrf.cpp) had one; Q4_K/Q5_K were SOA-only, and
//   the SOA `_bf16in_m` kernels hard-cap at m<=15. So any co-batched
//   (N>=2 sessions x 8 verify rows = m_total>=16) Q4_K GEMV recursively split
//   into 8+8 and RE-READ the whole weight matrix once per sub-call. On a
//   weight-bandwidth-bound decode that exactly cancels the batching win
//   (measured: gemv kernel count 369 -> 738 going N=1 -> N=2, per-round verify
//   time 1.92x for 2x the sessions).
//
//   This kernel gives Q4_K the same "read the weight ONCE for all m" property
//   the Q8_0/Q6_K wide-m kernels already have.
//
// RELATION TO esimd_dpas_ggemv_q4k_lgrf.cpp:
//   That file is the MoE **chunked** (expert-routed, bf16-out, m<=16) variant.
//   Same Q4_K dequant arithmetic, different I/O contract — it cannot serve the
//   flat dense `_m` signature. The dequant math here is the same as
//   `dequant_q4k_one_row` there, re-emitted as fp16 (not bf16) to match the
//   precision convention of the sibling flat `_m` DPAS kernels (Q6_K/Q8_0):
//   fp16 operands carry a 10-bit mantissa vs bf16's 8, and this path feeds the
//   MTP/DFlash2 verify GEMVs where logit perturbation flips near-tied argmaxes.
//
// Layout (xe2-dpas-patterns Usage 2 — identical to the Q6_K/Q8_0 `_m` kernels):
//   acc[ni*M_TILE + mj] = sum_k act[mj,k] * weight[n,k]
//   a_tile = WEIGHT [N_TILE=8 x K_SUB=16] fp16  (dequant Q4_K, K-natural order)
//   b_tile = ACT    [M_TILE=16 x K_SUB=16] fp16 (lsc_gather VNNI, bf16 upcast)
//   dpas<8,8,float,float,half,half>(acc, b_tile, a_tile)
//
// Numerics: fp16 DPAS operands, f32 accumulate. NOT bit-identical to the SOA
//   `_m` reference (which is f32 x f32 -> f32). The gate is the same as for
//   Q6_K/Q8_0: (a) bit-identical to THIS kernel run m=1 sequentially, and
//   (b) bounded rel_l2 / argmax preservation vs SOA at production shapes
//   (tests/dpas_vs_soa_accuracy_prod.rs, tests/q4k_q5k_dpas_m_ult.rs).
//
// I/O matches laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m EXACTLY (drop-in):
//   d fp16 [N*K/256], dmin fp16 [N*K/256], scales u8 [N*K/256*12],
//   qs u8 [N*K/256*128], input bf16 [m, K], output f32 [m, N].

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
using fp16 = sycl::half;
using bf16 = sycl::ext::oneapi::bfloat16;

extern "C" __declspec(dllimport) void* laiath_get_active_queue_ptr(void);

static sycl::queue& get_lgrf_queue_q4km() {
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
            std::fprintf(stderr, "[LAIATH-LGRF q4_k_dpas_m] queue init: %s\n", e.what());
            return *reinterpret_cast<sycl::queue*>(0);
        }
    }
    return *q;
}

static constexpr int QK_K    = 256; // Q4_K super-block K
static constexpr int Q4K_QS  = 128; // bytes of nibbles per super-block
static constexpr int Q4K_SC  = 12;  // bytes of packed sub-block scales/mins
static constexpr int M_TILE  = 16;  // DPAS Usage-2 M (b_tile rows)
static constexpr int N_TILE  = 8;   // DPAS Usage-2 N (a_tile rows)
static constexpr int K_SUB   = 16;  // DPAS K per call (fp16: SD=8 * 2)

// Decode Q4_K packed sub-scales (12 bytes -> 8 sc + 8 mn floats).
// Byte-for-byte the same unpack as `decode_q4k_scales_lgrf` in
// esimd_dpas_ggemv_q4k_lgrf.cpp / `decode_q4k_scales_inline` in the scalar
// SOA GEMV / ggml's `get_scale_min_k4`.
ESIMD_INLINE void decode_q4k_scales_m_lgrf(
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

// Dequant ONE Q4_K super-block (256 K elements) for ONE N row into a
// contiguous simd<fp16, 256> in natural K order (matching the activation
// layout), so w[s*32 + i] is K element s*32+i.
//
// ggml order: for byte-chunk c in 0..3, bytes qs[c*32 .. c*32+31]
//   low  nibble -> K positions c*64 +  0 .. +31 (sub-block 2c)
//   high nibble -> K positions c*64 + 32 .. +63 (sub-block 2c+1)
ESIMD_INLINE simd<fp16, QK_K> dequant_q4k_one_row_fp16(
    const uint8_t* qs128, float d, float dmin,
    const float sc[8], const float mn[8])
{
    using namespace esimd;
    simd<uint8_t, Q4K_QS> qs = block_load<uint8_t, Q4K_QS>(qs128);
    simd<fp16, QK_K> w;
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
        w.template select<32, 1>(s_lo * 32) = simd<fp16, 32>(lo_w);
        w.template select<32, 1>(s_hi * 32) = simd<fp16, 32>(hi_w);
    }
    return w;
}

// One thread computes N_TILE=8 output rows for all m (<= M_TILE*M_SUBS) query
// rows. K iterates one Q4_K super-block (256) at a time; 16 DPAS calls per
// block per M_SUBS. M_SUBS in {1,2}: M_SUBS=1 is the m<=16 body; M_SUBS=2
// handles m in (16,32] via a second M_TILE=16 sub-tile that SHARES the same
// per-blk w_tile dequant (computed once, not duplicated) — that sharing is the
// whole point: the weight is read and dequantised ONCE for the full m.
//
// NOTE ON `ncols`: nothing in this body scales with ncols except the trip count
// of the `blk` loop. Register pressure is fixed per iteration (w_tile is
// N_TILE*QK_K fp16 = 4 KiB = 64 GRF of the 256 available under -doubleGRF;
// acc is M_SUBS*128 f32 = 8..16 GRF). Deep-K therefore costs iterations, not
// registers — there is no architectural ncols ceiling here beyond
// `ncols % QK_K == 0` and the u32 activation byte offset
// (m*ncols*2 < 2^32 => ncols < 67M at m=32).
template<int M_SUBS>
static void submit_q4_k_dpas_m_fp16(
    sycl::queue& queue,
    const fp16* d_base, const fp16* dmin_base,
    const uint8_t* sc_base, const uint8_t* qs_base,
    const uint16_t* input, float* output,
    int nrows, int ncols, int m)
{
    static_assert(M_SUBS == 1 || M_SUBS == 2, "M_SUBS must be 1 or 2");
    const int blocks_per_row = ncols / QK_K;
    const int threads        = nrows / N_TILE;   // requires nrows % 8 == 0

    queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::range<1>(threads),
            [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                using namespace esimd;
                const int tid    = (int)idx[0];
                const int n_base = tid * N_TILE;

                // Per-(M) row byte offsets into input (pad rows >= m to row 0),
                // one M_TILE-wide offset vector per sub-tile.
                simd<uint32_t, M_TILE> m_row_off[M_SUBS];
                #pragma unroll
                for (int sub = 0; sub < M_SUBS; sub++) {
                    #pragma unroll
                    for (int mm = 0; mm < M_TILE; mm++) {
                        int row = sub * M_TILE + mm;
                        row = (row < m) ? row : 0;
                        m_row_off[sub][mm] = (uint32_t)((size_t)row * ncols * sizeof(uint16_t));
                    }
                }

                // acc[sub][ni*M_TILE + mj] = C[mj + sub*M_TILE, ni] (Usage-2 transposed)
                simd<float, N_TILE * M_TILE> acc[M_SUBS];
                #pragma unroll
                for (int sub = 0; sub < M_SUBS; sub++) acc[sub] = 0.0f;

                for (int blk = 0; blk < blocks_per_row; blk++) {
                    const int k0 = blk * QK_K;

                    // ---- dequant N_TILE rows of this super-block to fp16 tile —
                    // ONCE per blk, shared across all M_SUBS sub-tiles below. ----
                    simd<fp16, N_TILE * QK_K> w_tile;
                    #pragma unroll
                    for (int nrow = 0; nrow < N_TILE; nrow++) {
                        const int n = n_base + nrow;
                        const size_t bi = (size_t)n * blocks_per_row + blk;
                        const float d_v  = (float)d_base[bi];
                        const float dm_v = (float)dmin_base[bi];
                        float sc_f[8], mn_f[8];
                        decode_q4k_scales_m_lgrf(sc_base + bi * Q4K_SC, sc_f, mn_f);
                        w_tile.template select<QK_K, 1>(nrow * QK_K) =
                            dequant_q4k_one_row_fp16(qs_base + bi * Q4K_QS,
                                                     d_v, dm_v, sc_f, mn_f);
                    }

                    // ---- inner DPAS over K_SUB chunks (16 per super-block) ----
                    #pragma unroll
                    for (int ks = 0; ks < (QK_K / K_SUB); ks++) {
                        simd<fp16, N_TILE * K_SUB> a_tile;
                        #pragma unroll
                        for (int nrow = 0; nrow < N_TILE; nrow++)
                            a_tile.template select<K_SUB, 1>(nrow * K_SUB) =
                                w_tile.template select<K_SUB, 1>(nrow * QK_K + ks * K_SUB);

                        const uint32_t koff =
                            (uint32_t)((k0 + ks * K_SUB) * sizeof(uint16_t));

                        #pragma unroll
                        for (int sub = 0; sub < M_SUBS; sub++) {
                            simd<uint32_t, M_TILE * 8> raw = xesimd::lsc_gather<uint32_t, 8,
                                xesimd::lsc_data_size::u32,
                                xesimd::cache_hint::cached, xesimd::cache_hint::cached,
                                M_TILE, uint32_t>(
                                reinterpret_cast<const uint32_t*>(input), m_row_off[sub] + koff);
                            // upcast bf16 input -> f32 -> fp16 (10-bit mantissa b_tile)
                            simd<bf16, M_TILE * K_SUB> bin = raw.template bit_cast_view<bf16>();
                            simd<float, M_TILE * K_SUB> bf = bin;
                            simd<fp16, M_TILE * K_SUB> b_tile = simd<fp16, M_TILE * K_SUB>(bf);

                            acc[sub] = xmx_ns::dpas<8, 8, float, float, fp16, fp16>(acc[sub], b_tile, a_tile);
                        }
                    }
                }

                // store: output[(mj+sub*M_TILE)*nrows + n] = acc[sub][ni*M_TILE + mj]
                #pragma unroll
                for (int sub = 0; sub < M_SUBS; sub++) {
                    #pragma unroll
                    for (int mj = 0; mj < M_TILE; mj++) {
                        const int row = sub * M_TILE + mj;
                        if (row >= m) break;
                        #pragma unroll
                        for (int ni = 0; ni < N_TILE; ni++)
                            output[(size_t)row * nrows + (n_base + ni)] = acc[sub][ni * M_TILE + mj];
                    }
                }
            });
    });
}

// Public FFI: bf16 input [m, ncols] -> f32 output [m, nrows], Q4_K SOA, DPAS-fp16.
// Preconditions (caller's dispatch should already satisfy them):
//   nrows % N_TILE(8) == 0, m in [1,32], ncols % QK_K(256) == 0.
// m<=16 selects M_SUBS=1; 17<=m<=32 selects M_SUBS=2 (second M_TILE=16
// sub-tile, shared w_tile dequant).
extern "C" LAIATH_LGRF_API
int laiath_esimd_dpas_ggemv_q4_k_m_fp16_lgrf(
    const void* d_base,       // fp16 [nrows * ncols/256]
    const void* dmin_base,    // fp16 [nrows * ncols/256]
    const void* scales_base,  // u8   [nrows * ncols/256 * 12]
    const void* qs_base,      // u8   [nrows * ncols/256 * 128]
    const uint16_t* input,    // [m, ncols] bf16
    float* output,            // [m, nrows] f32
    int nrows, int ncols, int m)
{
    if (m < 1 || m > M_TILE * 2) return -1;
    if ((nrows % N_TILE) != 0) return -2;
    if ((ncols % QK_K) != 0)   return -3;
    try {
        auto& queue = get_lgrf_queue_q4km();
        const fp16*    d    = reinterpret_cast<const fp16*>(d_base);
        const fp16*    dmin = reinterpret_cast<const fp16*>(dmin_base);
        const uint8_t* sc   = reinterpret_cast<const uint8_t*>(scales_base);
        const uint8_t* qs   = reinterpret_cast<const uint8_t*>(qs_base);
        if (m > M_TILE)
            submit_q4_k_dpas_m_fp16<2>(queue, d, dmin, sc, qs, input, output, nrows, ncols, m);
        else
            submit_q4_k_dpas_m_fp16<1>(queue, d, dmin, sc, qs, input, output, nrows, ncols, m);
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH-LGRF q4_k_dpas_m] error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH-LGRF q4_k_dpas_m] error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH-LGRF q4_k_dpas_m] unknown foreign exception\n");
        return -3;
    }
}
