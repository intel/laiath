// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// DPAS-fp16 Q8_0 m-batched GEMV — doubleGRF LGRF satellite kernel.
//
// Motivation (measured, throttled PTL/B390 ~99 GB/s):
//   The scalar SOA kernel submit_q8_0_soa_bf16in_m (esimd_dequant_matvec.cpp)
//   is at the DRAM roofline for m<=3 (weight read hides the dot-products), but
//   becomes ALU-bound at m>=6: it does `m` serial XVE reduce(in_f*w_f) per
//   K-chunk, and under throttle the ALU can't hide behind the read. m=3->m=9
//   nearly doubles wall time while the BW limit barely moves.
//
//   This DPAS variant computes all m output partials per K-tile in the XMX
//   systolic array, so wall time is nearly flat in m. Measured wins at m=9 on
//   the WL-11 Qwen3.6 MTP verify Q8_0 shapes (hidden=2048):
//     N=2048 K=2048: 80.9 -> 60.6 us  (-25%)
//     N=1024 K=2048: 48.3 -> 43.8 us  (-9%)
//     N=4096 K=2048: 142.5 -> 109.8 us (-23%)
//     N=2048 K=512 (shexp gate/up): 42.9 -> 18.7 us (-56%)
//   Loses on deep-K (K>=4096, ksplit8 SOA path) and narrow-N (N<1024); the
//   Rust dispatch (utils.rs quant_matvec_bf16in_kq_m) routes only the wins:
//     DPAS iff  m >= 6  AND  nrows >= 1024  AND  ncols <= 2048.
//
// Numerics: fp16 DPAS operands (10-bit mantissa) vs the SOA kernel's f32
//   accumulate of f32 operands. max_diff vs fp32 CPU ref ~1-2e-2 (irreducible
//   for any XMX path — bf16/fp16/tf32 are all <=10-bit). NOT bit-stable with
//   SOA; the gate is the E2E WL-11 MTP accept-rate run, not a per-kernel diff.
//
// Layout (xe2-dpas-patterns Usage 2, mirrors esimd_dpas_ggemv_q4k_lgrf.cpp):
//   acc[n*M_TILE + mj] = sum_k act[mj,k] * weight[n,k]
//   a_tile = WEIGHT [N_TILE=8 x K_SUB=16] fp16  (dequant int8*scale)
//   b_tile = ACT    [M_TILE=16 x K_SUB=16] fp16  (gathered VNNI, upcast from bf16)
//   dpas<8,8,float,float,half,half>(acc, b_tile, a_tile)
//
// I/O matches laiath_esimd_dequant_matvec_q8_0_soa_bf16in_m:
//   scales fp16 [N, K/32], values int8 [N, K] (SOA), input bf16 [m, K],
//   output f32 [m, N].

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cstdio>
#include <cstdint>
#include <type_traits>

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

static sycl::queue& get_lgrf_queue_q8m() {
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
            std::fprintf(stderr, "[LAIATH-LGRF q8_0_dpas_m] queue init: %s\n", e.what());
            return *reinterpret_cast<sycl::queue*>(0);
        }
    }
    return *q;
}

static constexpr int QK8_0  = 32;
static constexpr int M_TILE = 16;  // DPAS Usage-2 M (b_tile rows) — one sub-tile
static constexpr int N_TILE = 8;   // DPAS Usage-2 N (a_tile rows)
static constexpr int K_SUB  = 16;  // DPAS K per call (fp16: SD=8 * 2)

// One thread computes N_TILE=8 output rows for all m (<=M_TILE*M_SUBS) query
// rows. K processed K_BLK at a time (multiple of QK8_0 and of K_SUB).
// M_SUBS in {1,2}: M_SUBS=1 reduces to the original m<=16 kernel body
// bit-for-bit (verified sub-tile, unchanged); M_SUBS=2 handles m in (16,32]
// by processing a second M_TILE=16 sub-tile sharing the SAME per-kb w_tile
// dequant (computed once, not duplicated).
//
// OutputT selects the final store: float writes raw f32 (original path);
// uint16_t writes bf16 (bit_cast of static_cast<bfloat16>(acc)), matching
// the SOA bf16io kernels' exact rounding convention (round-to-nearest via
// the sycl bfloat16 cast, same as laiath_esimd_f32_to_bf16_copy). The DPAS
// f32-accumulate compute path above is completely unchanged; only the
// store step differs by OutputT.
template<int K_BLK, int M_SUBS, typename OutputT>
static void submit_q8_0_dpas_m_fp16(
    sycl::queue& queue,
    const fp16* scales, const int8_t* values,
    const uint16_t* input, OutputT* output,
    int nrows, int ncols, int m)
{
    static_assert(M_SUBS == 1 || M_SUBS == 2, "M_SUBS must be 1 or 2");
    const int blocks_per_row   = ncols / QK8_0;
    const int threads          = nrows / N_TILE;        // requires nrows % 8 == 0
    const int kblks            = ncols / K_BLK;
    constexpr int SUBS_PER_BLK = K_BLK / QK8_0;
    constexpr int KSUB_PER_BLK = K_BLK / K_SUB;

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

                for (int kb = 0; kb < kblks; kb++) {
                    const int k0 = kb * K_BLK;
                    // ---- dequant weight tile [N_TILE, K_BLK] fp16 — ONCE per kb,
                    // shared across all M_SUBS sub-tiles below (not re-fetched). ----
                    simd<fp16, N_TILE * K_BLK> w_tile;
                    #pragma unroll
                    for (int nrow = 0; nrow < N_TILE; nrow++) {
                        const int n = n_base + nrow;
                        simd<int8_t, K_BLK> qv = block_load<int8_t, K_BLK>(
                            values + (size_t)n * ncols + k0);
                        simd<fp16, SUBS_PER_BLK> sc = block_load<fp16, SUBS_PER_BLK>(
                            scales + (size_t)n * blocks_per_row + k0 / QK8_0);
                        #pragma unroll
                        for (int s = 0; s < SUBS_PER_BLK; s++) {
                            fp16 sh = sc[s];
                            float d = (float)sh;
                            simd<int8_t, QK8_0> qsel = qv.template select<QK8_0, 1>(s * QK8_0);
                            simd<float, QK8_0> wf = convert<float>(qsel) * d;
                            w_tile.template select<QK8_0, 1>(nrow * K_BLK + s * QK8_0) =
                                simd<fp16, QK8_0>(wf);
                        }
                    }

                    // ---- inner DPAS over K_SUB chunks ----
                    #pragma unroll
                    for (int ks = 0; ks < KSUB_PER_BLK; ks++) {
                        simd<fp16, N_TILE * K_SUB> a_tile;
                        #pragma unroll
                        for (int nrow = 0; nrow < N_TILE; nrow++)
                            a_tile.template select<K_SUB, 1>(nrow * K_SUB) =
                                w_tile.template select<K_SUB, 1>(nrow * K_BLK + ks * K_SUB);

                        const uint32_t koff = (uint32_t)((k0 + ks * K_SUB) * sizeof(uint16_t));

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
                        for (int ni = 0; ni < N_TILE; ni++) {
                            const float v = acc[sub][ni * M_TILE + mj];
                            if constexpr (std::is_same_v<OutputT, float>) {
                                output[(size_t)row * nrows + (n_base + ni)] = v;
                            } else {
                                bf16 bv = static_cast<bf16>(v);
                                output[(size_t)row * nrows + (n_base + ni)] =
                                    sycl::bit_cast<uint16_t>(bv);
                            }
                        }
                    }
                }
            });
    });
}

// Public FFI: bf16 input [m, ncols] -> f32 output [m, nrows], Q8_0 SOA, DPAS-fp16.
// Preconditions enforced here (caller's dispatch should already satisfy them):
//   nrows % N_TILE(8) == 0, m in [1,32], ncols % QK8_0 == 0.
// K_BLK is chosen from ncols (must divide ncols and be a multiple of QK8_0).
// m<=16 selects M_SUBS=1 (bit-identical to the original m<=16-only kernel);
// 17<=m<=32 selects M_SUBS=2 (second M_TILE=16 sub-tile, shared w_tile dequant).
extern "C" LAIATH_LGRF_API
int laiath_esimd_dpas_ggemv_q8_0_m_fp16_lgrf(
    const void* scales_base,
    const void* values_base,
    const uint16_t* input,   // [m, ncols] bf16
    float* output,           // [m, nrows] f32
    int nrows, int ncols, int m)
{
    if (m < 1 || m > M_TILE * 2) return -1;
    if ((nrows % N_TILE) != 0) return -2;
    if ((ncols % QK8_0) != 0) return -3;
    try {
        auto& queue = get_lgrf_queue_q8m();
        const fp16*   sc = reinterpret_cast<const fp16*>(scales_base);
        const int8_t* vv = reinterpret_cast<const int8_t*>(values_base);
        const bool wide = m > M_TILE;
        // K_BLK: bigger amortizes the dequant loop; must divide ncols.
        if ((ncols % 256) == 0) {
            if (wide) submit_q8_0_dpas_m_fp16<256, 2, float>(queue, sc, vv, input, output, nrows, ncols, m);
            else      submit_q8_0_dpas_m_fp16<256, 1, float>(queue, sc, vv, input, output, nrows, ncols, m);
        } else if ((ncols % 128) == 0) {
            if (wide) submit_q8_0_dpas_m_fp16<128, 2, float>(queue, sc, vv, input, output, nrows, ncols, m);
            else      submit_q8_0_dpas_m_fp16<128, 1, float>(queue, sc, vv, input, output, nrows, ncols, m);
        } else {
            if (wide) submit_q8_0_dpas_m_fp16<32, 2, float>(queue, sc, vv, input, output, nrows, ncols, m);
            else      submit_q8_0_dpas_m_fp16<32, 1, float>(queue, sc, vv, input, output, nrows, ncols, m);
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH-LGRF q8_0_dpas_m] error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH-LGRF q8_0_dpas_m] error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH-LGRF q8_0_dpas_m] unknown foreign exception\n");
        return -3;
    }
}

// Public FFI: bf16 input [m, ncols] -> bf16 output [m, nrows], Q8_0 SOA, DPAS-fp16.
// Same compute path as laiath_esimd_dpas_ggemv_q8_0_m_fp16_lgrf (f32-accumulate,
// fp16 DPAS operands); only the final store differs (bf16 cast + bit_cast,
// matching laiath_esimd_dequant_matvec_q8_0_soa_bf16io_m's rounding convention
// exactly). Added for the FA O-proj bf16io tier (Bug #B, m>15 DPAS coverage).
extern "C" LAIATH_LGRF_API
int laiath_esimd_dpas_ggemv_q8_0_m_bf16io_fp16_lgrf(
    const void* scales_base,
    const void* values_base,
    const uint16_t* input,   // [m, ncols] bf16
    uint16_t* output,        // [m, nrows] bf16
    int nrows, int ncols, int m)
{
    if (m < 1 || m > M_TILE * 2) return -1;
    if ((nrows % N_TILE) != 0) return -2;
    if ((ncols % QK8_0) != 0) return -3;
    try {
        auto& queue = get_lgrf_queue_q8m();
        const fp16*   sc = reinterpret_cast<const fp16*>(scales_base);
        const int8_t* vv = reinterpret_cast<const int8_t*>(values_base);
        const bool wide = m > M_TILE;
        if ((ncols % 256) == 0) {
            if (wide) submit_q8_0_dpas_m_fp16<256, 2, uint16_t>(queue, sc, vv, input, output, nrows, ncols, m);
            else      submit_q8_0_dpas_m_fp16<256, 1, uint16_t>(queue, sc, vv, input, output, nrows, ncols, m);
        } else if ((ncols % 128) == 0) {
            if (wide) submit_q8_0_dpas_m_fp16<128, 2, uint16_t>(queue, sc, vv, input, output, nrows, ncols, m);
            else      submit_q8_0_dpas_m_fp16<128, 1, uint16_t>(queue, sc, vv, input, output, nrows, ncols, m);
        } else {
            if (wide) submit_q8_0_dpas_m_fp16<32, 2, uint16_t>(queue, sc, vv, input, output, nrows, ncols, m);
            else      submit_q8_0_dpas_m_fp16<32, 1, uint16_t>(queue, sc, vv, input, output, nrows, ncols, m);
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH-LGRF q8_0_dpas_m_bf16io] error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH-LGRF q8_0_dpas_m_bf16io] error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH-LGRF q8_0_dpas_m_bf16io] unknown foreign exception\n");
        return -3;
    }
}
