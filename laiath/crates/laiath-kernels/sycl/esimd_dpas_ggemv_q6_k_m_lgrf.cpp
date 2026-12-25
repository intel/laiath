// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// DPAS-fp16 Q6_K m-batched GEMV — doubleGRF LGRF satellite kernel.
//
// Motivation (measured, throttled PTL/B390 ~99-112 GB/s):
//   The scalar SOA kernel submit_q6_k_soa_bf16in_m (esimd_dequant_matvec.cpp)
//   reads the ~417 MB Q6_K vocab weight ONCE for all m, but does `m` serial XVE
//   monolithic reduce(w_blk*x) per super-block. The Q6_K dequant ALU (4-bit
//   nibble + 2-bit high-bit recombine + per-sub-block int8 scale, 8 chunks/
//   block) is heavy, and under throttle it can't hide behind the read at m>=6.
//   Measured lm_head shape (N=248320 K=2048):
//     m=3: 4.02 ms = 104.5 GB/s = 93% roofline  (AT the read roofline)
//     m=9: 5.59 ms =  76.2 GB/s = 68% roofline  (1.39x of m=3 for ~1.4% more
//          bytes -> the extra wall is PURE dequant-ALU, not read = ALU-bound)
//
//   This DPAS variant computes all m output partials per K-tile in the XMX
//   systolic array (fp16 operands, f32 accumulate), so wall time is ~flat in m.
//   The Q6_K weight is still read & dequant'd ONCE per N_TILE row (same byte
//   traffic as SOA), but the m-fanout dot products move from serial XVE FMA to
//   one DPAS per K_SUB — sustaining throughput when the clock throttles.
//
// Numerics: fp16 DPAS operands (10-bit mantissa) vs the SOA kernel's f32
//   accumulate of f32 operands. max_diff vs fp32 CPU ref ~1e-2 (irreducible for
//   any XMX path). NOT bit-stable with SOA; the gate is argmax preservation +
//   the E2E WL-11 MTP accept-rate run, not a per-kernel diff.
//
// Layout (xe2-dpas-patterns Usage 2, mirrors esimd_dpas_ggemv_q5k_lgrf.cpp and
// esimd_dpas_ggemv_q8_0_m_lgrf.cpp):
//   acc[ni*M_TILE + mj] = sum_k act[mj,k] * weight[n,k]
//   a_tile = WEIGHT [N_TILE=8 x K_SUB=16] fp16  (dequant Q6_K, K-natural order)
//   b_tile = ACT    [M_TILE=16 x K_SUB=16] fp16  (gathered VNNI, upcast bf16)
//   dpas<8,8,float,float,half,half>(acc, b_tile, a_tile)
//
// I/O matches laiath_esimd_dequant_matvec_q6_k_soa_bf16in_m EXACTLY (drop-in):
//   ql u8 [N, K/256*128], qh u8 [N, K/256*64], scales int8 [N, K/256*16],
//   d fp16 [N, K/256], input bf16 [m, K], output f32 [m, N].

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
using esimd::convert;
using fp16 = sycl::half;
using bf16 = sycl::ext::oneapi::bfloat16;

extern "C" __declspec(dllimport) void* laiath_get_active_queue_ptr(void);

static sycl::queue& get_lgrf_queue_q6m() {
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
            std::fprintf(stderr, "[LAIATH-LGRF q6_k_dpas_m] queue init: %s\n", e.what());
            return *reinterpret_cast<sycl::queue*>(0);
        }
    }
    return *q;
}

static constexpr int QK_K   = 256; // Q6_K super-block K
static constexpr int Q6K_QL = 128; // bytes of low-nibble per super-block
static constexpr int Q6K_QH = 64;  // bytes of high-2-bit per super-block
static constexpr int Q6K_SC = 16;  // int8 sub-block scales per super-block
static constexpr int M_TILE = 16;  // DPAS Usage-2 M (b_tile rows)
static constexpr int N_TILE = 8;   // DPAS Usage-2 N (a_tile rows)
static constexpr int K_SUB  = 16;  // DPAS K per call (fp16: SD=8 * 2)

// Dequant ONE Q6_K super-block (256 K elements) for ONE N row into a contiguous
// simd<fp16, 256> in natural K-order (matching the activation layout). This is
// the SAME arithmetic as q6k_block_decode_bf16in in esimd_dequant_matvec.cpp:
//   chunk c uses ql[c*64 .. c*64+64], qh[c*32 .. c*32+32], sc[c*8 .. c*8+8]
//   within chunk: w0<-ql_a lo|qh[0:2], w1<-ql_a hi|qh[2:4],
//                 w2<-(ql_a lo>>4)|qh[4:6], w3<-(ql_a hi>>4)|qh[6:8]
//   weight = (int6 - 32) * (d * sc[s]); sc index pairs per 16-lane half.
ESIMD_INLINE simd<fp16, QK_K> dequant_q6k_one_row(
    const uint8_t* ql_p, const uint8_t* qh_p, const int8_t* sc, float d)
{
    using namespace esimd;
    simd<uint8_t, Q6K_QL> ql = block_load<uint8_t, Q6K_QL>(ql_p);
    simd<uint8_t, Q6K_QH> qh = block_load<uint8_t, Q6K_QH>(qh_p);
    simd<fp16, QK_K> w;

    #pragma unroll
    for (int c = 0; c < 2; c++) {
        simd<uint8_t, 32> ql_lo = ql.template select<32, 1>(c * 64);
        simd<uint8_t, 32> ql_hi = ql.template select<32, 1>(c * 64 + 32);
        simd<uint8_t, 32> qh_v  = qh.template select<32, 1>(c * 32);
        const int sb = c * 8;

        simd<float, 32> w0 = convert<float>(
            simd<int32_t, 32>((ql_lo & 0x0F) | ((qh_v & 0x03) << 4)) - 32);
        simd<float, 32> w1 = convert<float>(
            simd<int32_t, 32>((ql_hi & 0x0F) | (((qh_v >> 2) & 0x03) << 4)) - 32);
        simd<float, 32> w2 = convert<float>(
            simd<int32_t, 32>(((ql_lo >> 4) & 0x0F) | (((qh_v >> 4) & 0x03) << 4)) - 32);
        simd<float, 32> w3 = convert<float>(
            simd<int32_t, 32>(((ql_hi >> 4) & 0x0F) | (((qh_v >> 6) & 0x03) << 4)) - 32);

        w0.template select<16,1>(0) *= d * (float)sc[sb+0];
        w0.template select<16,1>(16)*= d * (float)sc[sb+1];
        w1.template select<16,1>(0) *= d * (float)sc[sb+2];
        w1.template select<16,1>(16)*= d * (float)sc[sb+3];
        w2.template select<16,1>(0) *= d * (float)sc[sb+4];
        w2.template select<16,1>(16)*= d * (float)sc[sb+5];
        w3.template select<16,1>(0) *= d * (float)sc[sb+6];
        w3.template select<16,1>(16)*= d * (float)sc[sb+7];

        const int base = c * 128;
        w.template select<32,1>(base +  0) = simd<fp16,32>(w0);
        w.template select<32,1>(base + 32) = simd<fp16,32>(w1);
        w.template select<32,1>(base + 64) = simd<fp16,32>(w2);
        w.template select<32,1>(base + 96) = simd<fp16,32>(w3);
    }
    return w;
}

// One thread computes N_TILE=8 output rows for all m (<=M_TILE*M_SUBS) query
// rows. K iterates one Q6_K super-block (256) at a time; 16 DPAS calls per
// block. M_SUBS in {1,2}: M_SUBS=1 reduces to the original m<=16 kernel body
// bit-for-bit; M_SUBS=2 handles m in (16,32] via a second M_TILE=16 sub-tile
// sharing the SAME per-blk w_tile dequant (computed once, not duplicated).
template<int M_SUBS>
static void submit_q6_k_dpas_m_fp16(
    sycl::queue& queue,
    const uint8_t* ql_base, const uint8_t* qh_base,
    const int8_t* sc_base, const fp16* d_base,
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

                // acc[sub][ni*M_TILE + mj] = C[mj + sub*M_TILE, ni]  (Usage-2 transposed)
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
                        const uint8_t* ql_p =
                            ql_base + (size_t)n * blocks_per_row * Q6K_QL + (size_t)blk * Q6K_QL;
                        const uint8_t* qh_p =
                            qh_base + (size_t)n * blocks_per_row * Q6K_QH + (size_t)blk * Q6K_QH;
                        const int8_t* sc_p =
                            sc_base + (size_t)n * blocks_per_row * Q6K_SC + (size_t)blk * Q6K_SC;
                        const float d =
                            (float)d_base[(size_t)n * blocks_per_row + blk];
                        w_tile.template select<QK_K, 1>(nrow * QK_K) =
                            dequant_q6k_one_row(ql_p, qh_p, sc_p, d);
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

// Public FFI: bf16 input [m, ncols] -> f32 output [m, nrows], Q6_K SOA, DPAS-fp16.
// Preconditions (caller's dispatch should already satisfy them):
//   nrows % N_TILE(8) == 0, m in [1,32], ncols % QK_K(256) == 0.
// m<=16 selects M_SUBS=1 (bit-identical to the original m<=16-only kernel);
// 17<=m<=32 selects M_SUBS=2 (second M_TILE=16 sub-tile, shared w_tile dequant).
extern "C" LAIATH_LGRF_API
int laiath_esimd_dpas_ggemv_q6_k_m_fp16_lgrf(
    const void* ql_base,
    const void* qh_base,
    const void* scales_base,
    const void* d_base,
    const uint16_t* input,   // [m, ncols] bf16
    float* output,           // [m, nrows] f32
    int nrows, int ncols, int m)
{
    if (m < 1 || m > M_TILE * 2) return -1;
    if ((nrows % N_TILE) != 0) return -2;
    if ((ncols % QK_K) != 0)  return -3;
    try {
        auto& queue = get_lgrf_queue_q6m();
        const uint8_t* ql = reinterpret_cast<const uint8_t*>(ql_base);
        const uint8_t* qh = reinterpret_cast<const uint8_t*>(qh_base);
        const int8_t*  sc = reinterpret_cast<const int8_t*>(scales_base);
        const fp16*    d  = reinterpret_cast<const fp16*>(d_base);
        if (m > M_TILE)
            submit_q6_k_dpas_m_fp16<2>(queue, ql, qh, sc, d, input, output, nrows, ncols, m);
        else
            submit_q6_k_dpas_m_fp16<1>(queue, ql, qh, sc, d, input, output, nrows, ncols, m);
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH-LGRF q6_k_dpas_m] error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH-LGRF q6_k_dpas_m] error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH-LGRF q6_k_dpas_m] unknown foreign exception\n");
        return -3;
    }
}
