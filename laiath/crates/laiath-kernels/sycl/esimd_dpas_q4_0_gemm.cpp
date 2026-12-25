// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// ESIMD DPAS GEMM kernel for Q4_0 SOA weights on Intel Xe2 (Arc B390 / PTL iGPU).
//
// Signature:
//   laiath_esimd_dpas_gemm_q4_0_soa(scales, qs, input, output, M, nrows, ncols)
//     scales: fp16 [nrows, ncols/32]      (device)
//     qs:     u8   [nrows, ncols/2]       (device; 16 bytes per 32-weight block,
//                                          byte j low nibble -> weight[j],
//                                          byte j high nibble -> weight[j+16])
//     input:  f32  [M, ncols]             (device, row-major, M contiguous)
//     output: f32  [M, nrows]             (device, row-major)
//
// Purpose: replace the per-token GEMV loop used at prefill sites
//   for t in 0..seq_len { laiath_esimd_dequant_matvec_q4_0_soa(...) }
// with a batched DPAS GEMM that amortizes weight-load bandwidth across M rows.
// Dispatched only when M >= threshold (caller's choice, typically 16).
//
// Design (targets 128-GRF, zero spill; N=16 per DPAS call matches the proven
// pattern in esimd_attention.cpp — N=8 per DPAS is not a supported XMX config
// in this driver/arch build):
//   - WG tile: M_TILE=8, N_TILE=32 (2 DPAS N-sub-tiles of 16 cols each).
//   - Each WG: one thread computing C[m0:m0+8, n0:n0+32] from A[m0:m0+8, 0:ncols]
//     and W[n0:n0+32, 0:ncols] (dequant on the fly).
//   - DPAS: xmx::dpas<8,8,float,float,half,half>(acc, b_tile, a_tile)
//       a_tile [8 M x 16 K]  = 128 half, row-major  -> 4 GRF
//       b_tile [16 K x 16 N] = 256 half, VNNI packed as uint32[kp*16 + n]
//                                                     -> 8 GRF
//       acc    [8 M x 16 N]  = 128 float -> 8 GRF (2 accumulators => 16 GRF)
//   - K iterated in 32-K Q4_0 blocks; each block contributes 2 DPAS K-steps of 16.
//   - Inputs for a K-sub are loaded as 8 rows x 16 floats (one block_load<float,16>
//     per row), then converted to fp16 row-major = a_tile layout directly.
//   - Weights for a K-sub are assembled per-N-col via per-row block_load of
//     16 nibble bytes, split into lo/hi halves, and scale-multiplied.
//     VNNI packing is done via scalar fp16 writes into a flat 256-half register.

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <cstdio>
#include <cstdint>
#include "ffi.h"

using namespace sycl::ext::intel::esimd;
namespace xesimd = sycl::ext::intel::experimental::esimd;
namespace xmx_ns = sycl::ext::intel::esimd::xmx;

extern sycl::queue& get_queue();

// ============================================================================
// DPAS GEMM: Q4_0 SOA, M x [W_SOA: nrows, ncols] -> [M, nrows]
// ============================================================================

static constexpr int Q4_0_BLK_K   = 32;   // K per Q4_0 block
static constexpr int M_TILE       = 8;
static constexpr int N_TILE       = 32;
static constexpr int N_SUB        = 16;   // per DPAS call
static constexpr int K_SUB        = 16;   // per DPAS call
static constexpr int N_SUB_COUNT  = N_TILE / N_SUB;   // 2

extern "C" LAIATH_API
int laiath_esimd_dpas_gemm_q4_0_soa(
    const void* scales_base,   // fp16 [nrows, ncols/32]
    const void* qs_base,       // u8   [nrows, ncols/2]  (16 bytes per block)
    const float* input,        // f32  [M, ncols]
    float*       output,       // f32  [M, nrows]
    int M, int nrows, int ncols)
{
    if ((ncols % Q4_0_BLK_K) != 0 || (nrows % N_TILE) != 0) {
        std::fprintf(stderr,
            "[LAIATH] dpas_gemm_q4_0_soa: unsupported shape "
            "M=%d nrows=%d ncols=%d (need nrows%%%d==0 && ncols%%%d==0)\n",
            M, nrows, ncols, N_TILE, Q4_0_BLK_K);
        return -1;
    }
    try {
        auto& queue = get_queue();
        const sycl::half* scales = reinterpret_cast<const sycl::half*>(scales_base);
        const uint8_t*    qs     = reinterpret_cast<const uint8_t*>(qs_base);

        const int blocks_per_row = ncols / Q4_0_BLK_K;
        const int m_groups       = (M + M_TILE - 1) / M_TILE;
        const int n_groups       = nrows / N_TILE;
        const int total_wg       = m_groups * n_groups;

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::range<1>(total_wg),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    const int wg  = (int)idx[0];
                    const int mg  = wg / n_groups;
                    const int ng  = wg % n_groups;
                    const int m0  = mg * M_TILE;
                    const int n0  = ng * N_TILE;

                    // Accumulators: 2 N-sub-tiles of 8M x 16N = 128 floats each.
                    simd<float, M_TILE * N_SUB> acc0(0.0f);
                    simd<float, M_TILE * N_SUB> acc1(0.0f);

                    const int valid_m = (m0 + M_TILE <= M) ? M_TILE : (M - m0);

                    for (int blk = 0; blk < blocks_per_row; blk++) {
                        // ----------------------------------------------------
                        // 1. Load input tile: [M_TILE, 32] f32 -> half.
                        //    a_full[m*32 + k] = input[m0+m, blk*32 + k]
                        // ----------------------------------------------------
                        simd<sycl::half, M_TILE * 32> a_full;
                        #pragma unroll
                        for (int m = 0; m < M_TILE; m++) {
                            const int mrow = (m < valid_m) ? (m0 + m) : (m0 + valid_m - 1);
                            const float* ip = input + (size_t)mrow * ncols + blk * 32;
                            simd<float, 32> in_f = block_load<float, 32>(ip);
                            a_full.template select<32, 1>(m * 32) =
                                convert<sycl::half>(in_f);
                        }

                        // Per-K-sub a_tile extract.
                        simd<sycl::half, M_TILE * K_SUB> a_tile_lo;  // K = 0..15
                        simd<sycl::half, M_TILE * K_SUB> a_tile_hi;  // K = 16..31
                        #pragma unroll
                        for (int m = 0; m < M_TILE; m++) {
                            a_tile_lo.template select<16, 1>(m * 16) =
                                a_full.template select<16, 1>(m * 32 + 0);
                            a_tile_hi.template select<16, 1>(m * 16) =
                                a_full.template select<16, 1>(m * 32 + 16);
                        }

                        // ----------------------------------------------------
                        // 2. Scales for 32 N-rows at this block.
                        // ----------------------------------------------------
                        simd<sycl::half, N_TILE> scl_vec;
                        #pragma unroll 8
                        for (int n = 0; n < N_TILE; n++) {
                            scl_vec[n] = scales[(size_t)(n0 + n) * blocks_per_row + blk];
                        }

                        // ----------------------------------------------------
                        // 3. For each of 2 N-sub-tiles (16 N each): dequant
                        //    weights, build VNNI b_tile, run DPAS lo/hi.
                        //
                        //    b_tile VNNI layout (for N=16 per DPAS call):
                        //      uint32[kp*16 + n] = pack(w[n, 2*kp], w[n, 2*kp+1])
                        //    In fp16 units: b[kp*32 + n*2 + r] = w[n, 2*kp + r]
                        // ----------------------------------------------------
                        #pragma unroll
                        for (int ns = 0; ns < N_SUB_COUNT; ns++) {
                            // Dequant N_SUB=16 N-rows of weights.
                            // w_lo[ni, 0..15] = weight[n0+ns*16+ni, 0..15]
                            // w_hi[ni, 0..15] = weight[n0+ns*16+ni, 16..31]
                            simd<sycl::half, N_SUB * K_SUB> w_lo;
                            simd<sycl::half, N_SUB * K_SUB> w_hi;
                            #pragma unroll
                            for (int ni = 0; ni < N_SUB; ni++) {
                                const int n = ns * N_SUB + ni;
                                const uint8_t* qp =
                                    qs + (size_t)(n0 + n) * blocks_per_row * 16
                                       + blk * 16;
                                simd<uint8_t, 16> packed =
                                    block_load<uint8_t, 16>(qp, properties{alignment<1>});
                                simd<sycl::half, 16> lo = convert<sycl::half>(
                                    simd<int32_t, 16>(packed & 0x0F) - 8);
                                simd<sycl::half, 16> hi = convert<sycl::half>(
                                    simd<int32_t, 16>((packed >> 4) & 0x0F) - 8);
                                sycl::half sv = scl_vec[n];
                                lo *= sv;
                                hi *= sv;
                                w_lo.template select<16, 1>(ni * 16) = lo;
                                w_hi.template select<16, 1>(ni * 16) = hi;
                            }

                            // VNNI-pack for 16 N-cols: uint32[kp*16 + n] =
                            //   pack(w_lo[ni, 2*kp], w_lo[ni, 2*kp+1])
                            // = fp16 pair at bt_lo[kp*32 + ni*2 + 0..1].
                            // b_tile total: 16K × 16N = 256 halfs = 128 uint32.
                            simd<sycl::half, 256> bt_lo(sycl::half(0.0f));
                            simd<sycl::half, 256> bt_hi(sycl::half(0.0f));
                            #pragma unroll
                            for (int kp = 0; kp < 8; kp++) {
                                #pragma unroll
                                for (int ni = 0; ni < N_SUB; ni++) {
                                    bt_lo[kp * 32 + ni * 2 + 0] =
                                        w_lo[ni * 16 + kp * 2 + 0];
                                    bt_lo[kp * 32 + ni * 2 + 1] =
                                        w_lo[ni * 16 + kp * 2 + 1];
                                    bt_hi[kp * 32 + ni * 2 + 0] =
                                        w_hi[ni * 16 + kp * 2 + 0];
                                    bt_hi[kp * 32 + ni * 2 + 1] =
                                        w_hi[ni * 16 + kp * 2 + 1];
                                }
                            }

                            if (ns == 0) {
                                acc0 = xmx_ns::dpas<8, 8, float, float,
                                    sycl::half, sycl::half>(acc0, bt_lo, a_tile_lo);
                                acc0 = xmx_ns::dpas<8, 8, float, float,
                                    sycl::half, sycl::half>(acc0, bt_hi, a_tile_hi);
                            } else {
                                acc1 = xmx_ns::dpas<8, 8, float, float,
                                    sycl::half, sycl::half>(acc1, bt_lo, a_tile_lo);
                                acc1 = xmx_ns::dpas<8, 8, float, float,
                                    sycl::half, sycl::half>(acc1, bt_hi, a_tile_hi);
                            }
                        }
                    }

                    // --------------------------------------------------------
                    // 4. Store C[valid_m rows × 32 N].
                    //    acc_ns is [8M × 16N]; acc[m*16 + n] = C[m0+m, n0+ns*16+n]
                    // --------------------------------------------------------
                    #pragma unroll
                    for (int m = 0; m < M_TILE; m++) {
                        if (m >= valid_m) break;
                        simd<float, N_TILE> row;
                        row.template select<16, 1>(0)  = acc0.template select<16, 1>(m * 16);
                        row.template select<16, 1>(16) = acc1.template select<16, 1>(m * 16);
                        float* op = output + (size_t)(m0 + m) * nrows + n0;
                        block_store<float, N_TILE>(op, row);
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr,
            "[LAIATH] dpas_gemm_q4_0_soa kernel error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr,
            "[LAIATH] dpas_gemm_q4_0_soa kernel error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] dpas_gemm_q4_0_soa kernel unknown foreign exception\n");
        return -3;
    }
}
