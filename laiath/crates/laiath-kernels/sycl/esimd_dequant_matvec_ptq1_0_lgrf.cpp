// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// ESIMD PTQ1_0 (ggml type 143) decode GEMV (M=1) for Intel Xe2/Xe3 iGPU -- doubleGRF LGRF
// satellite kernel (laiath_kernels_lgrf.dll; built with -doubleGRF, the GRF mode it was measured in).
//
// Block layout (28 bytes, read in place, no repack / no SOA split), 128 weights:
//   qs[0..15]  : 16 bytes, 5 trits each (plane A) -> elements   0..79
//   qs[16..23] :  8 bytes, 5 trits each (plane B) -> elements  80..119
//   qh[0..1]   :  2 bytes, 4 trits each (plane H) -> elements 120..127
//   d (f16)    : bytes 26..27
//
// Source: kernel_optimizer run laiath_ptq1_0_matvec_17408x5120_s1perf_r4, node 6 config c5
// (PTQ_DPAS=1 PTQ_DNB=2 PTQ_NGRP=1 PTQ_D_RT=8 PTQ_D_KS=2, double GRF): 17408x5120 0.184 ms vs
// 0.361 ms for the previous main-DLL std-GRF kernel (ULT, PTL B390).
// Paths (dispatch in ptq1_t::dispatch):
//   nrows > 2048 and ncols % 256 == 0 : DPAS-offloaded telescoped trit decode (ptq1_d), 16 rows per
//                                       DPAS lane group, fp16 A coefficients, fp32 accumulate.
//   otherwise                         : node-5 XVE telescoped decode (ptq1_t), nrows-keyed ladder.
//   LAIATH_PTQ1_0_GEMV_DPAS=0 forces the XVE ladder for every shape (opt-out of the DPAS path).
// Numerics: the DPAS path uses fp16 activation coefficients (c[n] = 3x_n - x_{n-1}), each 128-block
//   pre-scaled by a power of two so max|x| is in [1,2) (PTQ_COEF_SCALE=1, fp16 range guard);
//   ULT max_rel_err vs the previous kernel 1.8e-2 (tolerance 5e-2). Fixed-order SLM K-split
//   reduction: run-to-run deterministic.
// Entry: laiath_esimd_dequant_matvec_ptq1_0 (unchanged FFI; -1 bad shape, -2 misaligned).

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>

// ---- node 6 tunables --------------------------------------------------------
#ifndef PTQ_DPAS
#define PTQ_DPAS 1        // 0 = node-5 XVE path, 1 = DPAS-offloaded decode
#endif
#ifndef PTQ_NGRP
#define PTQ_NGRP 1        // 16-row DPAS groups per thread (1 or 2)
#endif
#ifndef PTQ_COEF_SCALE
#define PTQ_COEF_SCALE 1  // per-block power-of-two activation scale (fp16 range guard; 0 overflows
                          // fp16 coefficients 3x_n - x_{n-1} once |x| > ~21.8k -> NaN/Inf rows)
#endif
#ifndef PTQ_DNB
#define PTQ_DNB 2         // blocks per K chunk for the DPAS path (1,2,4)
#endif
#ifndef PTQ_D_RT
#define PTQ_D_RT 8        // DPAS path: threads per row group, nrows > SMALLN_MAX
#endif
#ifndef PTQ_D_KS
#define PTQ_D_KS 2        // DPAS path: K split, nrows > SMALLN_MAX (kernel_optimizer sweep best, c5)
#endif
#ifndef PTQ_D_SMALL_RT
#define PTQ_D_SMALL_RT 4  // DPAS path: threads per row group, nrows <= SMALLN_MAX
#endif
#ifndef PTQ_D_SMALL_KS
#define PTQ_D_SMALL_KS 2  // DPAS path: K split, nrows <= SMALLN_MAX
#endif

#ifndef PTQ_R
#define PTQ_R 8
#endif
#ifndef PTQ_XROW_H
#define PTQ_XROW_H 1
#endif
#ifndef PTQ_ROW_THREADS
#define PTQ_ROW_THREADS 8
#endif
#ifndef PTQ_K_SPLIT
#define PTQ_K_SPLIT 1
#endif
#ifndef PTQ_NB
#define PTQ_NB 4
#endif
// small-nrows path (nrows <= PTQ_SMALLN_MAX)
#ifndef PTQ_SMALLN_MAX
#define PTQ_SMALLN_MAX 6144
#endif
#ifndef PTQ_SMALLN_R
#define PTQ_SMALLN_R 8
#endif
#ifndef PTQ_SMALLN_RT
#define PTQ_SMALLN_RT 8
#endif
// tiny-nrows tier (nrows <= PTQ_TINY_MAX)
#ifndef PTQ_TINY_MAX
#define PTQ_TINY_MAX 2048
#endif
#ifndef PTQ_TINY_R
#define PTQ_TINY_R 4
#endif
#ifndef PTQ_TINY_RT
#define PTQ_TINY_RT 4
#endif
#ifndef PTQ_TINY_KS
#define PTQ_TINY_KS 2
#endif
#ifndef PTQ_SMALLN_KS
#define PTQ_SMALLN_KS 2
#endif

using namespace sycl::ext::intel::esimd;

#define PTQ_WPROPS sycl::ext::oneapi::experimental::properties{alignment<4>}

namespace ptq1_t {

// 3^n mod 256 for n = 0..5
static constexpr uint16_t KM[6] = {1, 3, 9, 27, 81, 243};

// plane dot: acc += sum_{n=0..NT} P_n * c[n]  (c laid out [n][W], W = NB*LANES)
template<int W, int NT>
static inline void plane_acc(simd<float, W>& acc, simd<uint16_t, W> P0,
                             simd<float, (NT + 1) * W> c)
{
    acc += simd<float, W>(P0) * c.template select<W, 1>(0);
    #pragma unroll
    for (int n = 1; n <= NT; n++) {
        simd<uint16_t, W> pr = P0 * KM[n];
        simd<uint8_t, W> lo = pr.template bit_cast_view<uint8_t>().template select<W, 2>(0);
        acc += simd<float, W>(lo) * c.template select<W, 1>(n * W);
    }
}

// Build the coefficients for one K chunk of NB blocks (activation x at xp, NB*128 floats).
template<int NB>
static inline void build_coef(const float* xp,
                              simd<float, 6 * NB * 16>& cA,
                              simd<float, 6 * NB * 8>&  cB,
                              simd<float, 5 * NB * 2>&  cH,
                              simd<float, NB * 16>&     nsx)
{
    #pragma unroll
    for (int b = 0; b < NB; b++) {
        simd<float, 128> xb;
        xb.template select<64, 1>(0)  = block_load<float, 64>(xp + b * 128);
        xb.template select<64, 1>(64) = block_load<float, 64>(xp + b * 128 + 64);
        #pragma unroll
        for (int n = 0; n <= 5; n++) {
            simd<float, 16> v = 0.0f;
            if (n < 5) v = xb.template select<16, 1>(n * 16) * 3.0f;
            if (n >= 1) v -= xb.template select<16, 1>((n - 1) * 16);
            cA.template select<16, 1>((n * NB + b) * 16) = v;
        }
        #pragma unroll
        for (int n = 0; n <= 5; n++) {
            simd<float, 8> v = 0.0f;
            if (n < 5) v = xb.template select<8, 1>(80 + n * 8) * 3.0f;
            if (n >= 1) v -= xb.template select<8, 1>(80 + (n - 1) * 8);
            cB.template select<8, 1>((n * NB + b) * 8) = v;
        }
        #pragma unroll
        for (int n = 0; n <= 4; n++) {
            simd<float, 2> v = 0.0f;
            if (n < 4) v = xb.template select<2, 1>(120 + n * 2) * 3.0f;
            if (n >= 1) v -= xb.template select<2, 1>(120 + (n - 1) * 2);
            cH.template select<2, 1>((n * NB + b) * 2) = v;
        }
        simd<float, 16> s = xb.template select<16, 1>(0);
        #pragma unroll
        for (int k = 1; k < 8; k++) s += xb.template select<16, 1>(k * 16);
        nsx.template select<16, 1>(b * 16) = s * -256.0f;
    }
}

// NB*7 dwords of one row (NB consecutive 28-byte blocks), 4-byte aligned only.
template<int NB>
static inline simd<uint32_t, NB * 7> load_row_blocks(const uint32_t* wp)
{
    simd<uint32_t, NB * 7> wd;
    if constexpr (NB == 8) {
        wd.template select<32, 1>(0)  = block_load<uint32_t, 32>(wp,      PTQ_WPROPS);
        wd.template select<16, 1>(32) = block_load<uint32_t, 16>(wp + 32, PTQ_WPROPS);
        wd.template select<8, 1>(48)  = block_load<uint32_t, 8>(wp + 48,  PTQ_WPROPS);
    } else if constexpr (NB == 4) {
        wd.template select<16, 1>(0)  = block_load<uint32_t, 16>(wp,      PTQ_WPROPS);
        wd.template select<8, 1>(16)  = block_load<uint32_t, 8>(wp + 16,  PTQ_WPROPS);
        wd.template select<4, 1>(24)  = block_load<uint32_t, 4>(wp + 24,  PTQ_WPROPS);
    } else if constexpr (NB == 2) {
        wd.template select<8, 1>(0)   = block_load<uint32_t, 8>(wp,       PTQ_WPROPS);
        wd.template select<4, 1>(8)   = block_load<uint32_t, 4>(wp + 8,   PTQ_WPROPS);
        wd.template select<2, 1>(12)  = block_load<uint32_t, 2>(wp + 12,  PTQ_WPROPS);
    } else {
        wd.template select<4, 1>(0)   = block_load<uint32_t, 4>(wp,       PTQ_WPROPS);
        wd.template select<2, 1>(4)   = block_load<uint32_t, 2>(wp + 4,   PTQ_WPROPS);
        wd.template select<1, 1>(6)   = block_load<uint32_t, 1>(wp + 6,   PTQ_WPROPS);
    }
    return wd;
}

// Per-row accumulate.  XH=true: plane-H and d are handled outside (cross-row); dd comes in.
template<int NB, bool XH>
static inline void row_accumulate(simd<uint32_t, NB * 7> wd,
                                  simd<float, 6 * NB * 16> cA,
                                  simd<float, 6 * NB * 8>  cB,
                                  simd<float, 5 * NB * 2>  cH,
                                  simd<float, NB * 16>     nsx,
                                  simd<float, NB>          ddx,
                                  simd<float, 16> &acc)
{
    auto wb = wd.template bit_cast_view<uint8_t, NB, 28>();

    simd<uint16_t, NB * 16> A = wb.template select<NB, 1, 16, 1>(0, 0).read();
    simd<uint16_t, NB * 8>  B = wb.template select<NB, 1, 8, 1>(0, 16).read();

    simd<float, NB * 16> pa = nsx;
    simd<float, NB * 8>  pb = 0.0f;
    plane_acc<NB * 16, 5>(pa, A, cA);
    plane_acc<NB * 8, 5>(pb, B, cB);

    auto pa2 = pa.template bit_cast_view<float, NB, 16>();
    auto pb2 = pb.template bit_cast_view<float, NB, 8>();
    pa2.template select<NB, 1, 8, 1>(0, 0) += pb2;

    simd<float, NB> dd;
    if constexpr (XH) {
        dd = ddx;
    } else {
        auto ww = wd.template bit_cast_view<uint16_t>();
        simd<uint16_t, NB> dbits = ww.template select<NB, 14>(13);
        simd<sycl::half, NB> dh = dbits.template bit_cast_view<sycl::half>();
        dd = simd<float, NB>(dh) * (1.0f / 256.0f);
        simd<uint16_t, NB * 2> H = wb.template select<NB, 1, 2, 1>(0, 24).read();
        simd<float, NB * 2> ph = 0.0f;
        plane_acc<NB * 2, 4>(ph, H, cH);
        auto ph2 = ph.template bit_cast_view<float, NB, 2>();
        pa2.template select<NB, 1, 2, 1>(0, 0) += ph2;
    }

    #pragma unroll
    for (int b = 0; b < NB; b++) {
        simd<float, 16> rowv = pa2.row(b);
        float db = dd[b]; acc += rowv * db;
    }
}

// Requires ncols % (NB*128) == 0.
template<int R, int RT, int KS, int NB, bool XH>
static inline sycl::event submit(sycl::queue& queue,
                                 const uint8_t* packed, const float* input,
                                 float* output, int nrows, int ncols)
{
    static_assert(R >= 1 && R <= 16 && RT >= 1 && KS >= 1 && KS <= 8, "bad tile");
    static_assert(NB == 1 || NB == 2 || NB == 4 || NB == 8, "bad NB");
    constexpr int VL = NB * 128;

    const int blocks_per_row = ncols / 128;
    const int nchunks        = ncols / VL;
    const int rows_per_wg    = RT * R;
    const int num_groups     = (nrows + rows_per_wg - 1) / rows_per_wg;
    const int local_size     = RT * KS;
    const int global_size    = num_groups * local_size;

    return queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(global_size, local_size),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                if constexpr (KS > 1) slm_init<RT * KS * R * sizeof(float)>();

                const int lid = (int)it.get_local_id(0);
                const int wg  = (int)it.get_group(0);
                const int rt  = lid / KS;
                const int ks  = lid % KS;
                const int n0  = wg * rows_per_wg + rt * R;

                size_t roff[R];
                #pragma unroll
                for (int j = 0; j < R; j++) {
                    int nj = n0 + j;
                    nj = nj < nrows ? nj : nrows - 1;
                    roff[j] = (size_t)nj * (size_t)blocks_per_row * 28;
                }

                simd<float, R * 16> acc = 0.0f;
                simd<float, R * NB * 2> accH = 0.0f;   // used only when XH

                for (int c = ks; c < nchunks; c += KS) {
                    simd<uint32_t, NB * 7> wd[R];
                    #pragma unroll
                    for (int j = 0; j < R; j++) {
                        const uint32_t* wp =
                            (const uint32_t*)(packed + roff[j] + (size_t)c * NB * 28);
                        wd[j] = load_row_blocks<NB>(wp);
                    }
                    simd<float, 6 * NB * 16> cA;
                    simd<float, 6 * NB * 8>  cB;
                    simd<float, 5 * NB * 2>  cH;
                    simd<float, NB * 16>     nsx;
                    build_coef<NB>(input + (size_t)c * VL, cA, cB, cH, nsx);

                    simd<float, R * NB> D = 0.0f;
                    if constexpr (XH) {
                        // gather dword 6 of every block: {qh0,qh1,d_lo,d_hi}, layout [j][b]
                        simd<uint32_t, R * NB> G;
                        #pragma unroll
                        for (int j = 0; j < R; j++)
                            G.template select<NB, 1>(j * NB) = wd[j].template select<NB, 7>(6);
                        auto gb = G.template bit_cast_view<uint8_t, R * NB, 4>();
                        simd<uint16_t, R * NB * 2> H = gb.template select<R * NB, 1, 2, 1>(0, 0).read();
                        simd<uint16_t, R * NB> dbits =
                            G.template bit_cast_view<uint16_t>().template select<R * NB, 2>(1);
                        simd<sycl::half, R * NB> dh = dbits.template bit_cast_view<sycl::half>();
                        D = simd<float, R * NB>(dh) * (1.0f / 256.0f);

                        // plane-H decode at full width, cH replicated over rows
                        constexpr int W = R * NB * 2;
                        simd<float, NB * 2> c0 = cH.template select<NB * 2, 1>(0);
                        simd<float, W> ph = simd<float, W>(H) * c0.template replicate<R>();
                        #pragma unroll
                        for (int n = 1; n <= 4; n++) {
                            simd<uint16_t, W> pr = H * KM[n];
                            simd<uint8_t, W> lo = pr.template bit_cast_view<uint8_t>().template select<W, 2>(0);
                            simd<float, NB * 2> cn = cH.template select<NB * 2, 1>(n * NB * 2);
                            ph += simd<float, W>(lo) * cn.template replicate<R>();
                        }
                        accH += ph * D.template replicate_vs_w_hs<R * NB, 1, 2, 0>(0);
                    }
                    #pragma unroll
                    for (int j = 0; j < R; j++) {
                        simd<float, 16> a = acc.template select<16, 1>(j * 16);
                        simd<float, NB> dj = D.template select<NB, 1>(j * NB);
                        row_accumulate<NB, XH>(wd[j], cA, cB, cH, nsx, dj, a);
                        acc.template select<16, 1>(j * 16) = a;
                    }
                }

                auto acc2 = acc.template bit_cast_view<float, R, 16>();
                if constexpr (XH) {
                    auto h2 = accH.template bit_cast_view<float, R, NB * 2>();
                    simd<float, R * 2> hs = h2.template select<R, 1, 2, 1>(0, 0);
                    auto hs2 = hs.template bit_cast_view<float, R, 2>();
                    #pragma unroll
                    for (int b = 1; b < NB; b++) hs2 += h2.template select<R, 1, 2, 1>(0, 2 * b);
                    acc2.template select<R, 1, 2, 1>(0, 0) += hs2;
                }

                // fixed-order lane reduction 16 -> 1 for all R rows
                simd<float, R * 8> a8 = acc2.template select<R, 1, 8, 1>(0, 0) +
                                        acc2.template select<R, 1, 8, 1>(0, 8);
                auto a8v = a8.template bit_cast_view<float, R, 8>();
                simd<float, R * 4> a4 = a8v.template select<R, 1, 4, 1>(0, 0) +
                                        a8v.template select<R, 1, 4, 1>(0, 4);
                auto a4v = a4.template bit_cast_view<float, R, 4>();
                simd<float, R * 2> a2 = a4v.template select<R, 1, 2, 1>(0, 0) +
                                        a4v.template select<R, 1, 2, 1>(0, 2);
                auto a2v = a2.template bit_cast_view<float, R, 2>();
                simd<float, R> s = a2v.template select<R, 1, 1, 1>(0, 0) +
                                   a2v.template select<R, 1, 1, 1>(0, 1);

                if constexpr (KS == 1) {
                    #pragma unroll
                    for (int j = 0; j < R; j++) {
                        if (n0 + j < nrows) output[n0 + j] = s[j];
                    }
                } else {
                    slm_block_store<float, R>((uint32_t)((rt * KS + ks) * R * sizeof(float)), s);
                    barrier();
                    if (ks == 0) {
                        const uint32_t base = (uint32_t)(rt * KS * R * sizeof(float));
                        simd<float, R> tot = slm_block_load<float, R>(base);
                        #pragma unroll
                        for (int k = 1; k < KS; k++) {
                            tot += slm_block_load<float, R>(base + (uint32_t)(k * R * sizeof(float)));
                        }
                        #pragma unroll
                        for (int j = 0; j < R; j++) {
                            if (n0 + j < nrows) output[n0 + j] = tot[j];
                        }
                    }
                }
            });
    });
}

} // namespace ptq1_t

// =============================== DPAS path ====================================
// Per 16-row group and 128-weight block: 10 dpas (RepeatCount 1, K=16, N=16 lanes = rows).
//   plane A: 6 digits x (16 bytes)  -> 6 dpas;  plane B: 6 digits x 8 bytes -> 3 dpas;
//   plane H: 5 digits x (qh0,qh1)   -> 1 dpas (kp 5..7 padded, A = 0).
// B dword = fp16 pair {1024 + P_n(byte_lo), 1024 + P_n(byte_hi)}  (magic 0x6400 | P), P_n = (b*3^n) mod 256.
// The +1024 is removed after the dpas with corr = -256*sum(x) - 1024*sum(fp16 A) (shared by all rows).
// A (fp16) holds the telescoped coefficients c[n] = 3x_n - x_{n-1} in the byte order the B pairing needs.
namespace ptq1_d {
using fp16 = sycl::half;
using ptq1_t::KM;
static constexpr uint32_t MSK = 0x00FF00FFu;
static constexpr uint32_t MAG = 0x64006400u;

// Build the 10 fp16 A vectors (160 halves) per block, plus scalar corr and scale.
//  A layout per block: [0..95] plane A digits 0..5 (16 each), [96..143] plane B pairs 0..2 (16 each), [144..159] plane H.
template<int NB>
static inline void build_A(const float* xp, simd<fp16, 160 * NB>& A, simd<float, NB>& corr,
                           simd<float, NB>& scl)
{
    #pragma unroll
    for (int b = 0; b < NB; b++) {
        simd<float, 128> xb;
        xb.template select<64, 1>(0)  = block_load<float, 64>(xp + b * 128);
        xb.template select<64, 1>(64) = block_load<float, 64>(xp + b * 128 + 64);
        float sc = 1.0f;
#if PTQ_COEF_SCALE
        {
            // Explicit esimd:: template args: unqualified abs/max on simd_view are ambiguous.
            namespace E = sycl::ext::intel::esimd;
            simd<float, 16> m = E::abs<float, 16>(simd<float, 16>(xb.template select<16, 1>(0)));
            #pragma unroll
            for (int k = 1; k < 8; k++)
                m = E::max<float, 16>(m, E::abs<float, 16>(simd<float, 16>(xb.template select<16, 1>(k * 16))));
            simd<float, 8> m8 = E::max<float, 8>(simd<float, 8>(m.template select<8, 1>(0)),
                                                 simd<float, 8>(m.template select<8, 1>(8)));
            simd<float, 4> m4 = E::max<float, 4>(simd<float, 4>(m8.template select<4, 1>(0)),
                                                 simd<float, 4>(m8.template select<4, 1>(4)));
            float mx = std::max(std::max((float)m4[0], (float)m4[1]), std::max((float)m4[2], (float)m4[3]));
            // Scale rule (sc = 2^e, inv = 2^-e, e = exponent of max|x|, so max|x|*inv in [1,2)):
            //  - Inf/NaN max (exponent field 0xFF): no scaling (inv = sc = 1); the block stays
            //    non-finite, as the fp32 reference sum is (0*Inf / Inf-Inf -> NaN, else +-Inf).
            //    Unclamped this gave inv = -Inf (0x7F000000 - 0x7F800000 wraps to 0xFF800000).
            //  - all-zero / denormal-only max (exponent field 0): clamp e to -126 (sc = 2^-126,
            //    inv = 2^126). Unclamped this gave sc = 0, zeroing every denormal block.
            //  - max >= 2^127 (exponent field 0xFE): clamp e to 126 (inv = 2^-126, max*inv in
            //    [2,4), fp16-safe). Unclamped this gave inv = 0, zeroing the block.
            //  Exponent fields 1..253 (every normal block below 2^127) are unchanged.
            uint32_t mb = sycl::bit_cast<uint32_t>(mx) & 0x7F800000u;
            // Branchless selects: an if/else around the 128-wide multiply cost 4-12% GEMV time (RT-26).
            const bool nf = (mb == 0x7F800000u);
            const uint32_t mc = mb < 0x00800000u ? 0x00800000u : (mb > 0x7E800000u ? 0x7E800000u : mb);
            const float inv = nf ? 1.0f : sycl::bit_cast<float>(0x7F000000u - mc);
            sc = nf ? 1.0f : sycl::bit_cast<float>(mc);
            xb = xb * inv;
        }
#endif
        simd<fp16, 160> Ab;
        // plane A: A[8eo+2w+s] <- c[4w+eo+2s]
        #pragma unroll
        for (int n = 0; n <= 5; n++) {
            simd<float, 16> v = 0.0f;
            if (n < 5) v = xb.template select<16, 1>(n * 16) * 3.0f;
            if (n >= 1) v -= xb.template select<16, 1>((n - 1) * 16);
            simd<float, 16> p;
            p.template select<4, 2>(0)  = v.template select<4, 4>(0);
            p.template select<4, 2>(1)  = v.template select<4, 4>(2);
            p.template select<4, 2>(8)  = v.template select<4, 4>(1);
            p.template select<4, 2>(9)  = v.template select<4, 4>(3);
            Ab.template select<16, 1>(n * 16) = simd<fp16, 16>(p);
        }
        // plane B: per digit 8 floats, A_j'[4eo+2w'+s] <- c[4w'+eo+2s]; pair m = digits 2m, 2m+1
        #pragma unroll
        for (int m = 0; m < 3; m++) {
            simd<float, 16> p;
            #pragma unroll
            for (int t = 0; t < 2; t++) {
                const int n = 2 * m + t;
                simd<float, 8> v = 0.0f;
                if (n < 5) v = xb.template select<8, 1>(80 + n * 8) * 3.0f;
                if (n >= 1) v -= xb.template select<8, 1>(80 + (n - 1) * 8);
                p.template select<2, 2>(t * 8 + 0) = v.template select<2, 4>(0);
                p.template select<2, 2>(t * 8 + 1) = v.template select<2, 4>(2);
                p.template select<2, 2>(t * 8 + 4) = v.template select<2, 4>(1);
                p.template select<2, 2>(t * 8 + 5) = v.template select<2, 4>(3);
            }
            Ab.template select<16, 1>(96 + m * 16) = simd<fp16, 16>(p);
        }
        // plane H: A[2n+s] = 3x_n' - x_{n-1}' for element 120 + 2n + s; kp 5..7 zero
        {
            simd<float, 16> p = 0.0f;
            #pragma unroll
            for (int n = 0; n <= 4; n++) {
                simd<float, 2> v = 0.0f;
                if (n < 4) v = xb.template select<2, 1>(120 + n * 2) * 3.0f;
                if (n >= 1) v -= xb.template select<2, 1>(120 + (n - 1) * 2);
                p.template select<2, 1>(n * 2) = v;
            }
            Ab.template select<16, 1>(144) = simd<fp16, 16>(p);
        }
        // corr = -256*sum(x) - 1024*sum(float(A_fp16))
        simd<float, 16> xs = xb.template select<16, 1>(0);
        #pragma unroll
        for (int k = 1; k < 8; k++) xs += xb.template select<16, 1>(k * 16);
        simd<float, 160> Af = simd<float, 160>(Ab);
        simd<float, 16> as = Af.template select<16, 1>(0);
        #pragma unroll
        for (int k = 1; k < 10; k++) as += Af.template select<16, 1>(k * 16);
        simd<float, 16> t16 = xs * -256.0f + as * -1024.0f;
        simd<float, 8> t8 = t16.template select<8, 1>(0) + t16.template select<8, 1>(8);
        simd<float, 4> t4 = t8.template select<4, 1>(0) + t8.template select<4, 1>(4);
        simd<float, 2> t2 = t4.template select<2, 1>(0) + t4.template select<2, 1>(2);
        corr[b] = t2[0] + t2[1];
        scl[b]  = sc;
        A.template select<160, 1>(b * 160) = Ab;
    }
}

// Gather NB blocks (NB*7 dwords) of 16 rows: result [dw][lane], offs = per-row byte offsets from base.
template<int NB>
static inline simd<uint32_t, NB * 7 * 16> load_chunk(const uint8_t* base, simd<uint32_t, 16> offs)
{
    constexpr int T = NB * 7;
    simd<uint32_t, T * 16> W;
    const uint32_t* p = (const uint32_t*)base;
    constexpr int T4 = T / 4;
    #pragma unroll
    for (int i = 0; i < T4; i++)
        W.template select<64, 1>(i * 64) = gather<uint32_t, 64, 4>(p, offs + (uint32_t)(i * 16));
    constexpr int R4 = T % 4;
    if constexpr (R4 >= 2) {
        W.template select<32, 1>(T4 * 64) = gather<uint32_t, 32, 2>(p, offs + (uint32_t)(T4 * 16));
    }
    if constexpr (R4 == 1 || R4 == 3) {
        constexpr int d0 = T4 * 4 + (R4 >= 2 ? 2 : 0);
        W.template select<16, 1>(d0 * 16) = gather<uint32_t, 16>(p, offs + (uint32_t)(d0 * 4));
    }
    return W;
}

// One 16-row group, one block: returns lane-wise (acc += (dpas+corr) * d * scl)
template<int NB>
static inline void block_step(simd<uint32_t, NB * 7 * 16> W, int b,
                              simd<fp16, 160 * NB> A, float corr, float scl,
                              simd<float, 16>& acc)
{
    simd<uint32_t, 64> sA = W.template select<64, 1>(b * 112);
    simd<uint32_t, 32> sB = W.template select<32, 1>(b * 112 + 64);
    simd<uint32_t, 16> d6 = W.template select<16, 1>(b * 112 + 96);

    simd<uint32_t, 64> eA = sA & MSK;
    simd<uint32_t, 64> oA = (sA >> 8) & MSK;
    simd<float, 16> dp;
    #pragma unroll
    for (int n = 0; n <= 5; n++) {
        simd<uint32_t, 128> Bt;
        if (n == 0) {
            Bt.template select<64, 1>(0)  = eA | MAG;
            Bt.template select<64, 1>(64) = oA | MAG;
        } else {
            Bt.template select<64, 1>(0)  = ((eA * (uint32_t)KM[n]) & MSK) | MAG;
            Bt.template select<64, 1>(64) = ((oA * (uint32_t)KM[n]) & MSK) | MAG;
        }
        simd<fp16, 256> Bh = Bt.template bit_cast_view<fp16>();
        simd<fp16, 16> a = A.template select<16, 1>(b * 160 + n * 16);
        if (n == 0) dp = xmx::dpas<8, 1, float>(Bh, a);
        else        dp = xmx::dpas<8, 1, float>(dp, Bh, a);
    }
    simd<uint32_t, 32> eB = sB & MSK;
    simd<uint32_t, 32> oB = (sB >> 8) & MSK;
    #pragma unroll
    for (int m = 0; m < 3; m++) {
        simd<uint32_t, 128> Bt;
        #pragma unroll
        for (int t = 0; t < 2; t++) {
            const int n = 2 * m + t;
            if (n == 0) {
                Bt.template select<32, 1>(0)  = eB | MAG;
                Bt.template select<32, 1>(32) = oB | MAG;
            } else {
                Bt.template select<32, 1>(t * 64)      = ((eB * (uint32_t)KM[n]) & MSK) | MAG;
                Bt.template select<32, 1>(t * 64 + 32) = ((oB * (uint32_t)KM[n]) & MSK) | MAG;
            }
        }
        simd<fp16, 256> Bh = Bt.template bit_cast_view<fp16>();
        simd<fp16, 16> a = A.template select<16, 1>(b * 160 + 96 + m * 16);
        dp = xmx::dpas<8, 1, float>(dp, Bh, a);
    }
    {
        simd<uint32_t, 16> v = d6 & 0xFFFFu;
        simd<uint32_t, 16> x32 = (v | (v << 8)) & MSK;
        simd<uint32_t, 128> Bt;
        #pragma unroll
        for (int n = 0; n <= 4; n++) {
            if (n == 0) Bt.template select<16, 1>(0) = x32 | MAG;
            else        Bt.template select<16, 1>(n * 16) = ((x32 * (uint32_t)KM[n]) & MSK) | MAG;
        }
        Bt.template select<48, 1>(80) = MAG;
        simd<fp16, 256> Bh = Bt.template bit_cast_view<fp16>();
        simd<fp16, 16> a = A.template select<16, 1>(b * 160 + 144);
        dp = xmx::dpas<8, 1, float>(dp, Bh, a);
    }
    simd<uint16_t, 16> db = simd<uint16_t, 16>(d6 >> 16);
    simd<fp16, 16> dh = db.template bit_cast_view<fp16>();
    simd<float, 16> ddf = simd<float, 16>(dh) * scl;
    acc += (dp + corr) * ddf;
}

template<int NGRP, int RT, int KS, int NB>
static inline sycl::event submit(sycl::queue& queue, const uint8_t* packed, const float* input,
                                 float* output, int nrows, int ncols)
{
    static_assert(NGRP >= 1 && NGRP <= 4 && RT >= 1 && KS >= 1 && KS <= 8, "bad tile");
    static_assert(NB == 1 || NB == 2 || NB == 4, "bad NB");
    constexpr int R = 16 * NGRP;
    constexpr int VL = NB * 128;
    const int blocks_per_row = ncols / 128;
    const int nchunks        = ncols / VL;
    const int rows_per_wg    = RT * R;
    const int num_groups     = (nrows + rows_per_wg - 1) / rows_per_wg;
    const int local_size     = RT * KS;
    const int global_size    = num_groups * local_size;
    const uint32_t row_bytes = (uint32_t)blocks_per_row * 28u;

    return queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(global_size, local_size),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                if constexpr (KS > 1) slm_init<RT * KS * R * sizeof(float)>();
                const int lid = (int)it.get_local_id(0);
                const int wg  = (int)it.get_group(0);
                const int rt  = lid / KS;
                const int ks  = lid % KS;
                const int n0  = wg * rows_per_wg + rt * R;

                simd<uint32_t, 16> lane(0, 1);
                simd<uint32_t, 16> offs[NGRP];
                #pragma unroll
                for (int g = 0; g < NGRP; g++) {
                    simd<int, 16> r = (simd<int, 16>)(n0 + g * 16) + simd<int, 16>(lane);
                    r = min(r, simd<int, 16>(nrows - 1));
                    offs[g] = simd<uint32_t, 16>(r) * row_bytes;
                }
                simd<float, 16> acc[NGRP];
                #pragma unroll
                for (int g = 0; g < NGRP; g++) acc[g] = 0.0f;

                simd<uint32_t, NB * 7 * 16> Wc[NGRP];
                if (ks < nchunks) {
                    #pragma unroll
                    for (int g = 0; g < NGRP; g++)
                        Wc[g] = load_chunk<NB>(packed + (size_t)ks * NB * 28, offs[g]);
                }
                for (int c = ks; c < nchunks; c += KS) {
                    simd<uint32_t, NB * 7 * 16> Wn[NGRP];
                    const int cn = c + KS;
                    if (cn < nchunks) {
                        #pragma unroll
                        for (int g = 0; g < NGRP; g++)
                            Wn[g] = load_chunk<NB>(packed + (size_t)cn * NB * 28, offs[g]);
                    }
                    simd<fp16, 160 * NB> A;
                    simd<float, NB> corr, scl;
                    build_A<NB>(input + (size_t)c * VL, A, corr, scl);
                    #pragma unroll
                    for (int b = 0; b < NB; b++) {
                        #pragma unroll
                        for (int g = 0; g < NGRP; g++)
                            block_step<NB>(Wc[g], b, A, corr[b], scl[b], acc[g]);
                    }
                    #pragma unroll
                    for (int g = 0; g < NGRP; g++) Wc[g] = Wn[g];
                }

                simd<float, R> res;
                #pragma unroll
                for (int g = 0; g < NGRP; g++)
                    res.template select<16, 1>(g * 16) = acc[g] * (1.0f / 256.0f);

                if constexpr (KS > 1) {
                    slm_block_store<float, R>((uint32_t)((rt * KS + ks) * R * sizeof(float)), res);
                    barrier();
                    if (ks != 0) return;
                    const uint32_t base = (uint32_t)(rt * KS * R * sizeof(float));
                    res = slm_block_load<float, R>(base);
                    #pragma unroll
                    for (int k = 1; k < KS; k++)
                        res += slm_block_load<float, R>(base + (uint32_t)(k * R * sizeof(float)));
                }
                #pragma unroll
                for (int g = 0; g < NGRP; g++) {
                    const int row0 = n0 + g * 16;
                    if (row0 + 16 <= nrows) {
                        block_store<float, 16>(output + row0, res.template select<16, 1>(g * 16));
                    } else if (row0 < nrows) {
                        simd<uint32_t, 16> ob = (simd<uint32_t, 16>(lane) + (uint32_t)row0) * 4u;
                        simd_mask<16> mk = (simd<int, 16>(lane) + row0) < nrows;
                        scatter<float, 16>(output, ob, res.template select<16, 1>(g * 16), mk);
                    }
                }
            });
    });
}
} // namespace ptq1_d

namespace ptq1_t {
static inline sycl::event dispatch(sycl::queue& q, const uint8_t* packed, const float* input,
                                   float* output, int nrows, int ncols, bool use_dpas)
{
    constexpr bool XH = (PTQ_XROW_H != 0);
#if PTQ_DPAS
    if (use_dpas && nrows > PTQ_TINY_MAX && (ncols % (PTQ_DNB * 128)) == 0) {
        if (nrows <= PTQ_SMALLN_MAX)
            return ptq1_d::submit<PTQ_NGRP, PTQ_D_SMALL_RT, PTQ_D_SMALL_KS, PTQ_DNB>(q, packed, input, output, nrows, ncols);
        return ptq1_d::submit<PTQ_NGRP, PTQ_D_RT, PTQ_D_KS, PTQ_DNB>(q, packed, input, output, nrows, ncols);
    }
#endif
    if ((ncols % (PTQ_NB * 128)) == 0) {
        if (nrows <= PTQ_TINY_MAX)
            return submit<PTQ_TINY_R, PTQ_TINY_RT, PTQ_TINY_KS, PTQ_NB, XH>(q, packed, input, output, nrows, ncols);
        if (nrows <= PTQ_SMALLN_MAX)
            return submit<PTQ_SMALLN_R, PTQ_SMALLN_RT, PTQ_SMALLN_KS, PTQ_NB, XH>(q, packed, input, output, nrows, ncols);
        return submit<PTQ_R, PTQ_ROW_THREADS, PTQ_K_SPLIT, PTQ_NB, XH>(q, packed, input, output, nrows, ncols);
    }
    if ((ncols % 512) == 0)
        return submit<4, 4, 1, 4, false>(q, packed, input, output, nrows, ncols);
    if ((ncols % 256) == 0)
        return submit<4, 4, 1, 2, false>(q, packed, input, output, nrows, ncols);
    return submit<4, 4, 1, 1, false>(q, packed, input, output, nrows, ncols);
}
} // namespace ptq1_t

extern "C" __declspec(dllimport) void* laiath_get_active_queue_ptr(void);

#if defined(_WIN32)
  #define LAIATH_LGRF_API __declspec(dllexport)
#else
  #define LAIATH_LGRF_API __attribute__((visibility("default")))
#endif

static sycl::queue& get_lgrf_queue_ptq1_0() {
    // Re-fetch the shared queue on every call (laiath_gpu_shutdown()/init() may replace it).
    void* p = laiath_get_active_queue_ptr();
    if (p) { return *reinterpret_cast<sycl::queue*>(p); }
    // No local device-selector fallback: device selection is owned by laiath_gpu_init(device_index).
    throw std::runtime_error("no active LAIATH SYCL queue: call laiath_gpu_init first");
}

// LAIATH_PTQ1_0_GEMV_DPAS=0 (or "off") routes every shape to the XVE telescoped-decode
// ladder (ptq1_t::submit, fp32 coefficients, no DPAS); default on. Read once per process.
static bool ptq1_0_gemv_dpas_enabled() {
    static const bool en = [] {
        const char* v = std::getenv("LAIATH_PTQ1_0_GEMV_DPAS");
        return !(v && (std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0));
    }();
    return en;
}

static int ptq1_0_matvec_entry(const uint8_t* packed, const float* input, float* output,
                               int nrows, int ncols, bool use_dpas)
{
    if (nrows <= 0 || ncols <= 0 || (ncols % 128) != 0) {
        return -1;
    }
    if ((((uintptr_t)packed) % 4) != 0 || (((uintptr_t)input) % 16) != 0) {
        return -2;
    }
    try {
        auto& queue = get_lgrf_queue_ptq1_0();
        ptq1_t::dispatch(queue, packed, input, output, nrows, ncols, use_dpas);
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH-LGRF] esimd ptq1_0 kernel error: %s\n", e.what());
        return -3;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH-LGRF] esimd ptq1_0 error: %s\n", e.what());
        return -3;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH-LGRF] esimd ptq1_0 unknown foreign exception\n");
        return -3;
    }
}

extern "C" LAIATH_LGRF_API int laiath_esimd_dequant_matvec_ptq1_0(
    const uint8_t* packed,   // nrows * (ncols/128) * 28 bytes, row-major blocks
    const float*   input,    // ncols f32
    float*         output,   // nrows f32
    int nrows, int ncols)
{
    return ptq1_0_matvec_entry(packed, input, output, nrows, ncols, ptq1_0_gemv_dpas_enabled());
}

// Same contract, always the XVE (non-DPAS) path regardless of LAIATH_PTQ1_0_GEMV_DPAS;
// reference entry for the R2R DPAS-vs-XVE agreement test.
extern "C" LAIATH_LGRF_API int laiath_esimd_dequant_matvec_ptq1_0_xve(
    const uint8_t* packed, const float* input, float* output, int nrows, int ncols)
{
    return ptq1_0_matvec_entry(packed, input, output, nrows, ncols, false);
}

// =============================== K1m: multi-row (m = 1..64) ===================================
// laiath_esimd_dequant_matvec_ptq1_0_m (C-K143M, task 12-10-bonsai27b-mtp-enable WP-S1qK1).
// Reuse note: an `m` parameter on laiath_esimd_dequant_matvec_ptq1_0 (K1) was rejected because
// it changes K1's FFI for every caller; this sibling entry keeps K1 and every helper K1 calls
// byte-unchanged and calls build_coef / row_accumulate / load_row_blocks / build_A / load_chunk
// as they are.
// Contract: output[i*nrows + r] is bit-identical to K1 on input row i, for every i < m <= 64.
// That holds because K1m picks the same arm as K1 for the shape (same knob, same shape rule),
// and per output row keeps K1's block size NB, chunk-to-K-split assignment (c = ks, ks+KS, ...),
// per-lane accumulation order, 16->1 lane reduction and fixed-order SLM K-split reduction. Only
// the row tile and the activation-row tile (MT rows of x per thread) differ; rows and activation
// rows never mix in one accumulator.
//   DPAS arm: the weight B operand is decoded ONCE per (16 rows, block) and fed to one
//             dpas<8, MT> whose A operand holds MT activation rows (K1: dpas<8, 1>). A rows
//             past m are zero and never built from memory (no read of input past row m-1).
//   XVE arm : the weight dwords of R rows are loaded ONCE per chunk and reused for MT
//             activation rows (row_accumulate per activation row, plane-H/d decode hoisted).
// Weights are read once per (MT-row activation tile); the activation tiles of one row group
// are adjacent work-groups, so for m > MT the re-reads hit L3.
#ifndef PTQ_M_DPAS_MT
#define PTQ_M_DPAS_MT 8   // activation rows per thread, DPAS arm (= dpas RepeatCount, 1..8)
#endif
#ifndef PTQ_M_DPAS_NGRP
#define PTQ_M_DPAS_NGRP 1 // 16-row groups per thread, DPAS arm
#endif
#ifndef PTQ_M_XVE_MT
#define PTQ_M_XVE_MT 4    // activation rows per thread, XVE arm
#endif
// tiny-nrows decode-hoisted XVE arm (submit_x, t319)
#ifndef PTQ_TX
#define PTQ_TX 1          // 0 = tiny tier uses submit<> (decode per activation row)
#endif
#ifndef PTQ_TX_MMIN
#define PTQ_TX_MMIN 9     // smallest m routed to submit_x
#endif
#ifndef PTQ_TX_MMAX
#define PTQ_TX_MMAX 16    // largest m routed to submit_x (only m <= 16 measured)
#endif
#ifndef PTQ_TX_R
#define PTQ_TX_R 8        // rows per thread (even)
#endif
#ifndef PTQ_TX_RT
#define PTQ_TX_RT 2       // row threads per work-group
#endif
#ifndef PTQ_TX_MT
#define PTQ_TX_MT 4       // activation rows per thread
#endif

namespace ptq1_tm {
using ptq1_t::KM;
using ptq1_t::build_coef;
using ptq1_t::load_row_blocks;
using ptq1_t::row_accumulate;

template<int R, int RT, int KS, int NB, bool XH, int MT>
static inline sycl::event submit(sycl::queue& queue,
                                 const uint8_t* packed, const float* input,
                                 float* output, int m, int nrows, int ncols)
{
    static_assert(R >= 1 && R <= 16 && RT >= 1 && KS >= 1 && KS <= 8, "bad tile");
    static_assert(NB == 1 || NB == 2 || NB == 4 || NB == 8, "bad NB");
    static_assert(MT >= 1 && MT <= 8, "bad MT");
    constexpr int VL = NB * 128;

    const int blocks_per_row = ncols / 128;
    const int nchunks        = ncols / VL;
    const int rows_per_wg    = RT * R;
    const int num_groups     = (nrows + rows_per_wg - 1) / rows_per_wg;
    const int num_mt         = (m + MT - 1) / MT;
    const int local_size     = RT * KS;
    const size_t global_size = (size_t)num_groups * (size_t)num_mt * (size_t)local_size;

    return queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(global_size, local_size),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                if constexpr (KS > 1) slm_init<RT * KS * MT * R * sizeof(float)>();

                const int lid = (int)it.get_local_id(0);
                const int wgl = (int)it.get_group(0);
                const int mt  = wgl % num_mt;          // activation tiles of one row group adjacent
                const int wg  = wgl / num_mt;
                const int m0  = mt * MT;
                const int mc  = (m - m0) < MT ? (m - m0) : MT;   // uniform per work-group
                const int rt  = lid / KS;
                const int ks  = lid % KS;
                const int n0  = wg * rows_per_wg + rt * R;

                size_t roff[R];
                #pragma unroll
                for (int j = 0; j < R; j++) {
                    int nj = n0 + j;
                    nj = nj < nrows ? nj : nrows - 1;
                    roff[j] = (size_t)nj * (size_t)blocks_per_row * 28;
                }

                simd<float, R * 16> acc[MT];
                simd<float, R * NB * 2> accH[MT];   // used only when XH
                #pragma unroll
                for (int mi = 0; mi < MT; mi++) { acc[mi] = 0.0f; accH[mi] = 0.0f; }

                for (int c = ks; c < nchunks; c += KS) {
                    simd<uint32_t, NB * 7> wd[R];
                    #pragma unroll
                    for (int j = 0; j < R; j++) {
                        const uint32_t* wp =
                            (const uint32_t*)(packed + roff[j] + (size_t)c * NB * 28);
                        wd[j] = load_row_blocks<NB>(wp);
                    }

                    // weight-only plane-H / d decode (K1 does this per chunk; values identical)
                    constexpr int W = R * NB * 2;
                    simd<float, R * NB> D = 0.0f;
                    simd<float, W> fH[5];
                    simd<float, W> Dr;
                    if constexpr (XH) {
                        simd<uint32_t, R * NB> G;
                        #pragma unroll
                        for (int j = 0; j < R; j++)
                            G.template select<NB, 1>(j * NB) = wd[j].template select<NB, 7>(6);
                        auto gb = G.template bit_cast_view<uint8_t, R * NB, 4>();
                        simd<uint16_t, W> H = gb.template select<R * NB, 1, 2, 1>(0, 0).read();
                        simd<uint16_t, R * NB> dbits =
                            G.template bit_cast_view<uint16_t>().template select<R * NB, 2>(1);
                        simd<sycl::half, R * NB> dh = dbits.template bit_cast_view<sycl::half>();
                        D = simd<float, R * NB>(dh) * (1.0f / 256.0f);
                        fH[0] = simd<float, W>(H);
                        #pragma unroll
                        for (int n = 1; n <= 4; n++) {
                            simd<uint16_t, W> pr = H * KM[n];
                            simd<uint8_t, W> lo = pr.template bit_cast_view<uint8_t>().template select<W, 2>(0);
                            fH[n] = simd<float, W>(lo);
                        }
                        Dr = D.template replicate_vs_w_hs<R * NB, 1, 2, 0>(0);
                    }

                    #pragma unroll
                    for (int mi = 0; mi < MT; mi++) {
                        if (mi < mc) {
                            simd<float, 6 * NB * 16> cA;
                            simd<float, 6 * NB * 8>  cB;
                            simd<float, 5 * NB * 2>  cH;
                            simd<float, NB * 16>     nsx;
                            build_coef<NB>(input + (size_t)(m0 + mi) * (size_t)ncols + (size_t)c * VL,
                                           cA, cB, cH, nsx);
                            if constexpr (XH) {
                                simd<float, NB * 2> c0 = cH.template select<NB * 2, 1>(0);
                                simd<float, W> ph = fH[0] * c0.template replicate<R>();
                                #pragma unroll
                                for (int n = 1; n <= 4; n++) {
                                    simd<float, NB * 2> cn = cH.template select<NB * 2, 1>(n * NB * 2);
                                    ph += fH[n] * cn.template replicate<R>();
                                }
                                accH[mi] += ph * Dr;
                            }
                            #pragma unroll
                            for (int j = 0; j < R; j++) {
                                simd<float, 16> a = acc[mi].template select<16, 1>(j * 16);
                                simd<float, NB> dj = D.template select<NB, 1>(j * NB);
                                row_accumulate<NB, XH>(wd[j], cA, cB, cH, nsx, dj, a);
                                acc[mi].template select<16, 1>(j * 16) = a;
                            }
                        }
                    }
                }

                #pragma unroll
                for (int mi = 0; mi < MT; mi++) {
                    auto acc2 = acc[mi].template bit_cast_view<float, R, 16>();
                    if constexpr (XH) {
                        auto h2 = accH[mi].template bit_cast_view<float, R, NB * 2>();
                        simd<float, R * 2> hs = h2.template select<R, 1, 2, 1>(0, 0);
                        auto hs2 = hs.template bit_cast_view<float, R, 2>();
                        #pragma unroll
                        for (int b = 1; b < NB; b++) hs2 += h2.template select<R, 1, 2, 1>(0, 2 * b);
                        acc2.template select<R, 1, 2, 1>(0, 0) += hs2;
                    }
                    simd<float, R * 8> a8 = acc2.template select<R, 1, 8, 1>(0, 0) +
                                            acc2.template select<R, 1, 8, 1>(0, 8);
                    auto a8v = a8.template bit_cast_view<float, R, 8>();
                    simd<float, R * 4> a4 = a8v.template select<R, 1, 4, 1>(0, 0) +
                                            a8v.template select<R, 1, 4, 1>(0, 4);
                    auto a4v = a4.template bit_cast_view<float, R, 4>();
                    simd<float, R * 2> a2 = a4v.template select<R, 1, 2, 1>(0, 0) +
                                            a4v.template select<R, 1, 2, 1>(0, 2);
                    auto a2v = a2.template bit_cast_view<float, R, 2>();
                    simd<float, R> s = a2v.template select<R, 1, 1, 1>(0, 0) +
                                       a2v.template select<R, 1, 1, 1>(0, 1);
                    if constexpr (KS == 1) {
                        if (mi < mc) {
                            float* orow = output + (size_t)(m0 + mi) * (size_t)nrows;
                            #pragma unroll
                            for (int j = 0; j < R; j++) {
                                if (n0 + j < nrows) orow[n0 + j] = s[j];
                            }
                        }
                    } else {
                        slm_block_store<float, R>(
                            (uint32_t)((((rt * KS + ks) * MT) + mi) * R * sizeof(float)), s);
                    }
                }
                if constexpr (KS > 1) {
                    barrier();
                    if (ks == 0) {
                        #pragma unroll
                        for (int mi = 0; mi < MT; mi++) {
                            if (mi < mc) {
                                const uint32_t base = (uint32_t)(((rt * KS * MT) + mi) * R * sizeof(float));
                                simd<float, R> tot = slm_block_load<float, R>(base);
                                #pragma unroll
                                for (int k = 1; k < KS; k++) {
                                    tot += slm_block_load<float, R>(
                                        base + (uint32_t)(k * MT * R * sizeof(float)));
                                }
                                float* orow = output + (size_t)(m0 + mi) * (size_t)nrows;
                                #pragma unroll
                                for (int j = 0; j < R; j++) {
                                    if (n0 + j < nrows) orow[n0 + j] = tot[j];
                                }
                            }
                        }
                    }
                }
            });
    });
}

// Tiny-nrows XVE arm, decode hoisted over activation rows (t319). Same per-output-row arithmetic
// as submit<R, RT, KS, NB, true, MT> above (and K1's tiny tier): same NB / KS, same chunk-to-K-split
// assignment, per lane the same mul/add sequence (pa = nsx; pa += fA_n * cA_n, n = 0..5; pb = 0;
// pb += fB_n * cB_n; pa[0:8] += pb; acc += pa * d, blocks ascending; plane H as accH += ph * D),
// same 16->1 reduction and fixed-order SLM K-split reduction. Only the loop nest differs: per
// (chunk, block) the trit digits of the R rows are decoded to float ONCE and reused for all MT
// activation rows, and the coefficients of one (activation row, block) are built once and reused
// for all R rows (submit<> redoes the decode per activation row). Plane B of two rows shares one
// 16-lane vector (lanes are independent, so per-lane values are unchanged).
template<int R, int RT, int KS, int NB, int MT>
static inline sycl::event submit_x(sycl::queue& queue,
                                   const uint8_t* packed, const float* input,
                                   float* output, int m, int nrows, int ncols)
{
    static_assert(R >= 2 && R <= 8 && (R % 2) == 0 && RT >= 1 && KS >= 1 && KS <= 8, "bad tile");
    static_assert(NB == 1 || NB == 2 || NB == 4 || NB == 8, "bad NB");
    static_assert(MT >= 1 && MT <= 16, "bad MT");
    constexpr int VL = NB * 128;
    constexpr int RP = R / 2;

    const int blocks_per_row = ncols / 128;
    const int nchunks        = ncols / VL;
    const int rows_per_wg    = RT * R;
    const int num_groups     = (nrows + rows_per_wg - 1) / rows_per_wg;
    const int num_mt         = (m + MT - 1) / MT;
    const int local_size     = RT * KS;
    const size_t global_size = (size_t)num_groups * (size_t)num_mt * (size_t)local_size;

    return queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(global_size, local_size),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                if constexpr (KS > 1) slm_init<RT * KS * MT * R * sizeof(float)>();

                const int lid = (int)it.get_local_id(0);
                const int wgl = (int)it.get_group(0);
                const int mt  = wgl % num_mt;
                const int wg  = wgl / num_mt;
                const int m0  = mt * MT;
                const int mc  = (m - m0) < MT ? (m - m0) : MT;   // uniform per work-group
                const int rt  = lid / KS;
                const int ks  = lid % KS;
                const int n0  = wg * rows_per_wg + rt * R;

                size_t roff[R];
                #pragma unroll
                for (int j = 0; j < R; j++) {
                    int nj = n0 + j;
                    nj = nj < nrows ? nj : nrows - 1;
                    roff[j] = (size_t)nj * (size_t)blocks_per_row * 28;
                }

                simd<float, R * 16> acc[MT];
                simd<float, R * NB * 2> accH[MT];   // layout [j][b][e], as submit<>
                #pragma unroll
                for (int mi = 0; mi < MT; mi++) { acc[mi] = 0.0f; accH[mi] = 0.0f; }

                // weight dwords double-buffered: chunk c + KS is loaded while chunk c computes
                simd<uint32_t, NB * 7> wn[R];
                if (ks < nchunks) {
                    #pragma unroll
                    for (int j = 0; j < R; j++)
                        wn[j] = load_row_blocks<NB>((const uint32_t*)(packed + roff[j] + (size_t)ks * NB * 28));
                }
                for (int c = ks; c < nchunks; c += KS) {
                    simd<uint32_t, NB * 7> wd[R];
                    #pragma unroll
                    for (int j = 0; j < R; j++) wd[j] = wn[j];
                    if (c + KS < nchunks) {
                        #pragma unroll
                        for (int j = 0; j < R; j++)
                            wn[j] = load_row_blocks<NB>(
                                (const uint32_t*)(packed + roff[j] + (size_t)(c + KS) * NB * 28));
                    }

                    #pragma unroll
                    for (int b = 0; b < NB; b++) {
                        // activation block b of all MT rows, issued before the decode (latency hiding)
                        simd<float, 128> xbs[MT];
                        #pragma unroll
                        for (int mi = 0; mi < MT; mi++) {
                            if (mi < mc) {
                                const float* xp = input + (size_t)(m0 + mi) * (size_t)ncols +
                                                  (size_t)c * VL + (size_t)b * 128;
                                xbs[mi].template select<64, 1>(0)  = block_load<float, 64>(xp);
                                xbs[mi].template select<64, 1>(64) = block_load<float, 64>(xp + 64);
                            }
                        }
                        // ---- weight decode for block b of the R rows (once per chunk, block) ----
                        simd<float, 16> fA[R][6];
                        simd<float, 16> fB[RP][6];          // rows 2p (lanes 0..7), 2p+1 (8..15)
                        simd<uint16_t, R * 2> H;            // layout [j][e]
                        simd<float, R> Db;
                        #pragma unroll
                        for (int j = 0; j < R; j++) {
                            auto wb = wd[j].template bit_cast_view<uint8_t>();
                            simd<uint16_t, 16> A = wb.template select<16, 1>(b * 28).read();
                            fA[j][0] = simd<float, 16>(A);
                            #pragma unroll
                            for (int n = 1; n <= 5; n++) {
                                simd<uint16_t, 16> pr = A * KM[n];
                                simd<uint8_t, 16> lo = pr.template bit_cast_view<uint8_t>().template select<16, 2>(0);
                                fA[j][n] = simd<float, 16>(lo);
                            }
                            H.template select<2, 1>(j * 2) = wb.template select<2, 1>(b * 28 + 24).read();
                            simd<uint16_t, 1> dbits = wd[j].template bit_cast_view<uint16_t>().template select<1, 1>(b * 14 + 13);
                            simd<sycl::half, 1> dh = dbits.template bit_cast_view<sycl::half>();
                            Db.template select<1, 1>(j) = simd<float, 1>(dh) * (1.0f / 256.0f);
                        }
                        #pragma unroll
                        for (int p = 0; p < RP; p++) {
                            simd<uint16_t, 16> Bp;
                            Bp.template select<8, 1>(0) =
                                wd[2 * p].template bit_cast_view<uint8_t>().template select<8, 1>(b * 28 + 16).read();
                            Bp.template select<8, 1>(8) =
                                wd[2 * p + 1].template bit_cast_view<uint8_t>().template select<8, 1>(b * 28 + 16).read();
                            fB[p][0] = simd<float, 16>(Bp);
                            #pragma unroll
                            for (int n = 1; n <= 5; n++) {
                                simd<uint16_t, 16> pr = Bp * KM[n];
                                simd<uint8_t, 16> lo = pr.template bit_cast_view<uint8_t>().template select<16, 2>(0);
                                fB[p][n] = simd<float, 16>(lo);
                            }
                        }
                        simd<float, R * 2> fH[5];
                        fH[0] = simd<float, R * 2>(H);
                        #pragma unroll
                        for (int n = 1; n <= 4; n++) {
                            simd<uint16_t, R * 2> pr = H * KM[n];
                            simd<uint8_t, R * 2> lo = pr.template bit_cast_view<uint8_t>().template select<R * 2, 2>(0);
                            fH[n] = simd<float, R * 2>(lo);
                        }
                        simd<float, R * 2> Dr = Db.template replicate_vs_w_hs<R, 1, 2, 0>(0);

                        #pragma unroll
                        for (int mi = 0; mi < MT; mi++) {
                            if (mi < mc) {
                                // ---- coefficients of (activation row m0+mi, block b): build_coef's
                                //      expressions for one block ----
                                simd<float, 128> xb = xbs[mi];
                                simd<float, 16> cA[6];
                                #pragma unroll
                                for (int n = 0; n <= 5; n++) {
                                    simd<float, 16> v = 0.0f;
                                    if (n < 5) v = xb.template select<16, 1>(n * 16) * 3.0f;
                                    if (n >= 1) v -= xb.template select<16, 1>((n - 1) * 16);
                                    cA[n] = v;
                                }
                                simd<float, 16> cB[6];
                                #pragma unroll
                                for (int n = 0; n <= 5; n++) {
                                    simd<float, 8> v = 0.0f;
                                    if (n < 5) v = xb.template select<8, 1>(80 + n * 8) * 3.0f;
                                    if (n >= 1) v -= xb.template select<8, 1>(80 + (n - 1) * 8);
                                    cB[n] = v.template replicate<2>();
                                }
                                simd<float, 2> cH[5];
                                #pragma unroll
                                for (int n = 0; n <= 4; n++) {
                                    simd<float, 2> v = 0.0f;
                                    if (n < 4) v = xb.template select<2, 1>(120 + n * 2) * 3.0f;
                                    if (n >= 1) v -= xb.template select<2, 1>(120 + (n - 1) * 2);
                                    cH[n] = v;
                                }
                                simd<float, 16> s = xb.template select<16, 1>(0);
                                #pragma unroll
                                for (int k = 1; k < 8; k++) s += xb.template select<16, 1>(k * 16);
                                simd<float, 16> nsx = s * -256.0f;

                                // ---- plane H (cross-row), lanes (j, b, e) of accH ----
                                {
                                    simd<float, R * 2> ph = fH[0] * cH[0].template replicate<R>();
                                    #pragma unroll
                                    for (int n = 1; n <= 4; n++) ph += fH[n] * cH[n].template replicate<R>();
                                    auto h2 = accH[mi].template bit_cast_view<float, R, NB * 2>();
                                    simd<float, R * 2> hv = h2.template select<R, 1, 2, 1>(0, 2 * b);
                                    hv += ph * Dr;
                                    h2.template select<R, 1, 2, 1>(0, 2 * b) = hv;
                                }

                                // ---- planes A / B per row ----
                                simd<float, 16> pb[RP];
                                #pragma unroll
                                for (int p = 0; p < RP; p++) {
                                    pb[p] = 0.0f;
                                    #pragma unroll
                                    for (int n = 0; n <= 5; n++) pb[p] += fB[p][n] * cB[n];
                                }
                                #pragma unroll
                                for (int j = 0; j < R; j++) {
                                    simd<float, 16> pa = nsx;
                                    #pragma unroll
                                    for (int n = 0; n <= 5; n++) pa += fA[j][n] * cA[n];
                                    pa.template select<8, 1>(0) += pb[j / 2].template select<8, 1>((j % 2) * 8);
                                    float db = Db[j];
                                    simd<float, 16> a = acc[mi].template select<16, 1>(j * 16);
                                    a += pa * db;
                                    acc[mi].template select<16, 1>(j * 16) = a;
                                }
                            }
                        }
                    }
                }

                #pragma unroll
                for (int mi = 0; mi < MT; mi++) {
                    auto acc2 = acc[mi].template bit_cast_view<float, R, 16>();
                    {
                        auto h2 = accH[mi].template bit_cast_view<float, R, NB * 2>();
                        simd<float, R * 2> hs = h2.template select<R, 1, 2, 1>(0, 0);
                        auto hs2 = hs.template bit_cast_view<float, R, 2>();
                        #pragma unroll
                        for (int b = 1; b < NB; b++) hs2 += h2.template select<R, 1, 2, 1>(0, 2 * b);
                        acc2.template select<R, 1, 2, 1>(0, 0) += hs2;
                    }
                    simd<float, R * 8> a8 = acc2.template select<R, 1, 8, 1>(0, 0) +
                                            acc2.template select<R, 1, 8, 1>(0, 8);
                    auto a8v = a8.template bit_cast_view<float, R, 8>();
                    simd<float, R * 4> a4 = a8v.template select<R, 1, 4, 1>(0, 0) +
                                            a8v.template select<R, 1, 4, 1>(0, 4);
                    auto a4v = a4.template bit_cast_view<float, R, 4>();
                    simd<float, R * 2> a2 = a4v.template select<R, 1, 2, 1>(0, 0) +
                                            a4v.template select<R, 1, 2, 1>(0, 2);
                    auto a2v = a2.template bit_cast_view<float, R, 2>();
                    simd<float, R> s = a2v.template select<R, 1, 1, 1>(0, 0) +
                                       a2v.template select<R, 1, 1, 1>(0, 1);
                    if constexpr (KS == 1) {
                        if (mi < mc) {
                            float* orow = output + (size_t)(m0 + mi) * (size_t)nrows;
                            #pragma unroll
                            for (int j = 0; j < R; j++) {
                                if (n0 + j < nrows) orow[n0 + j] = s[j];
                            }
                        }
                    } else {
                        slm_block_store<float, R>(
                            (uint32_t)((((rt * KS + ks) * MT) + mi) * R * sizeof(float)), s);
                    }
                }
                if constexpr (KS > 1) {
                    barrier();
                    if (ks == 0) {
                        #pragma unroll
                        for (int mi = 0; mi < MT; mi++) {
                            if (mi < mc) {
                                const uint32_t base = (uint32_t)(((rt * KS * MT) + mi) * R * sizeof(float));
                                simd<float, R> tot = slm_block_load<float, R>(base);
                                #pragma unroll
                                for (int k = 1; k < KS; k++) {
                                    tot += slm_block_load<float, R>(
                                        base + (uint32_t)(k * MT * R * sizeof(float)));
                                }
                                float* orow = output + (size_t)(m0 + mi) * (size_t)nrows;
                                #pragma unroll
                                for (int j = 0; j < R; j++) {
                                    if (n0 + j < nrows) orow[n0 + j] = tot[j];
                                }
                            }
                        }
                    }
                }
            });
    });
}
} // namespace ptq1_tm

namespace ptq1_dm {
using fp16 = sycl::half;
using ptq1_t::KM;
using ptq1_d::MSK;
using ptq1_d::MAG;
using ptq1_d::build_A;
using ptq1_d::load_chunk;

// A operand slots per block: 0..5 plane A digits, 6..8 plane B pairs, 9 plane H (as K1's 160-half
// block layout, slot s = halves [s*16, s*16+16)). Aall layout [b][s][mi][16] so the dpas<8, MT>
// A operand of (b, s) is one contiguous MT x 16 run.
template<int NB, int MT>
static inline void block_step_m(simd<uint32_t, NB * 7 * 16> W, int b,
                                simd<fp16, MT * 160 * NB> Aall,
                                simd<float, MT * NB> corr, simd<float, MT * NB> scl,
                                simd<float, MT * 16>& acc, int mc)
{
    simd<uint32_t, 64> sA = W.template select<64, 1>(b * 112);
    simd<uint32_t, 32> sB = W.template select<32, 1>(b * 112 + 64);
    simd<uint32_t, 16> d6 = W.template select<16, 1>(b * 112 + 96);

    simd<uint32_t, 64> eA = sA & MSK;
    simd<uint32_t, 64> oA = (sA >> 8) & MSK;
    simd<float, MT * 16> dp;
    #pragma unroll
    for (int n = 0; n <= 5; n++) {
        simd<uint32_t, 128> Bt;
        if (n == 0) {
            Bt.template select<64, 1>(0)  = eA | MAG;
            Bt.template select<64, 1>(64) = oA | MAG;
        } else {
            Bt.template select<64, 1>(0)  = ((eA * (uint32_t)KM[n]) & MSK) | MAG;
            Bt.template select<64, 1>(64) = ((oA * (uint32_t)KM[n]) & MSK) | MAG;
        }
        simd<fp16, 256> Bh = Bt.template bit_cast_view<fp16>();
        simd<fp16, MT * 16> a = Aall.template select<MT * 16, 1>((b * 10 + n) * MT * 16);
        if (n == 0) dp = xmx::dpas<8, MT, float>(Bh, a);
        else        dp = xmx::dpas<8, MT, float>(dp, Bh, a);
    }
    simd<uint32_t, 32> eB = sB & MSK;
    simd<uint32_t, 32> oB = (sB >> 8) & MSK;
    #pragma unroll
    for (int mm = 0; mm < 3; mm++) {
        simd<uint32_t, 128> Bt;
        #pragma unroll
        for (int t = 0; t < 2; t++) {
            const int n = 2 * mm + t;
            if (n == 0) {
                Bt.template select<32, 1>(0)  = eB | MAG;
                Bt.template select<32, 1>(32) = oB | MAG;
            } else {
                Bt.template select<32, 1>(t * 64)      = ((eB * (uint32_t)KM[n]) & MSK) | MAG;
                Bt.template select<32, 1>(t * 64 + 32) = ((oB * (uint32_t)KM[n]) & MSK) | MAG;
            }
        }
        simd<fp16, 256> Bh = Bt.template bit_cast_view<fp16>();
        simd<fp16, MT * 16> a = Aall.template select<MT * 16, 1>((b * 10 + 6 + mm) * MT * 16);
        dp = xmx::dpas<8, MT, float>(dp, Bh, a);
    }
    {
        simd<uint32_t, 16> v = d6 & 0xFFFFu;
        simd<uint32_t, 16> x32 = (v | (v << 8)) & MSK;
        simd<uint32_t, 128> Bt;
        #pragma unroll
        for (int n = 0; n <= 4; n++) {
            if (n == 0) Bt.template select<16, 1>(0) = x32 | MAG;
            else        Bt.template select<16, 1>(n * 16) = ((x32 * (uint32_t)KM[n]) & MSK) | MAG;
        }
        Bt.template select<48, 1>(80) = MAG;
        simd<fp16, 256> Bh = Bt.template bit_cast_view<fp16>();
        simd<fp16, MT * 16> a = Aall.template select<MT * 16, 1>((b * 10 + 9) * MT * 16);
        dp = xmx::dpas<8, MT, float>(dp, Bh, a);
    }
    simd<uint16_t, 16> db = simd<uint16_t, 16>(d6 >> 16);
    simd<fp16, 16> dh = db.template bit_cast_view<fp16>();
    #pragma unroll
    for (int mi = 0; mi < MT; mi++) {
        if (mi < mc) {
            const float s = scl[mi * NB + b];
            const float cr = corr[mi * NB + b];
            simd<float, 16> ddf = simd<float, 16>(dh) * s;
            simd<float, 16> am = acc.template select<16, 1>(mi * 16);
            simd<float, 16> dpm = dp.template select<16, 1>(mi * 16);
            am += (dpm + cr) * ddf;
            acc.template select<16, 1>(mi * 16) = am;
        }
    }
}

template<int NGRP, int RT, int KS, int NB, int MT>
static inline sycl::event submit(sycl::queue& queue, const uint8_t* packed, const float* input,
                                 float* output, int m, int nrows, int ncols)
{
    static_assert(NGRP >= 1 && NGRP <= 4 && RT >= 1 && KS >= 1 && KS <= 8, "bad tile");
    static_assert(NB == 1 || NB == 2 || NB == 4, "bad NB");
    static_assert(MT >= 1 && MT <= 8, "bad MT (dpas RepeatCount 1..8)");
    constexpr int R = 16 * NGRP;
    constexpr int VL = NB * 128;
    const int blocks_per_row = ncols / 128;
    const int nchunks        = ncols / VL;
    const int rows_per_wg    = RT * R;
    const int num_groups     = (nrows + rows_per_wg - 1) / rows_per_wg;
    const int num_mt         = (m + MT - 1) / MT;
    const int local_size     = RT * KS;
    const size_t global_size = (size_t)num_groups * (size_t)num_mt * (size_t)local_size;
    const uint32_t row_bytes = (uint32_t)blocks_per_row * 28u;

    return queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(global_size, local_size),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                if constexpr (KS > 1) slm_init<RT * KS * MT * R * sizeof(float)>();
                const int lid = (int)it.get_local_id(0);
                const int wgl = (int)it.get_group(0);
                const int mt  = wgl % num_mt;
                const int wg  = wgl / num_mt;
                const int m0  = mt * MT;
                const int mc  = (m - m0) < MT ? (m - m0) : MT;   // uniform per work-group
                const int rt  = lid / KS;
                const int ks  = lid % KS;
                const int n0  = wg * rows_per_wg + rt * R;

                simd<uint32_t, 16> lane(0, 1);
                simd<uint32_t, 16> offs[NGRP];
                #pragma unroll
                for (int g = 0; g < NGRP; g++) {
                    simd<int, 16> r = (simd<int, 16>)(n0 + g * 16) + simd<int, 16>(lane);
                    r = min(r, simd<int, 16>(nrows - 1));
                    offs[g] = simd<uint32_t, 16>(r) * row_bytes;
                }
                simd<float, MT * 16> acc[NGRP];
                #pragma unroll
                for (int g = 0; g < NGRP; g++) acc[g] = 0.0f;

                simd<uint32_t, NB * 7 * 16> Wc[NGRP];
                if (ks < nchunks) {
                    #pragma unroll
                    for (int g = 0; g < NGRP; g++)
                        Wc[g] = load_chunk<NB>(packed + (size_t)ks * NB * 28, offs[g]);
                }
                for (int c = ks; c < nchunks; c += KS) {
                    simd<uint32_t, NB * 7 * 16> Wn[NGRP];
                    const int cn = c + KS;
                    if (cn < nchunks) {
                        #pragma unroll
                        for (int g = 0; g < NGRP; g++)
                            Wn[g] = load_chunk<NB>(packed + (size_t)cn * NB * 28, offs[g]);
                    }
                    simd<fp16, MT * 160 * NB> Aall;
                    simd<float, MT * NB> corr = 0.0f, scl = 0.0f;
                    #pragma unroll
                    for (int mi = 0; mi < MT; mi++) {
                        if (mi < mc) {
                            simd<fp16, 160 * NB> Am;
                            simd<float, NB> cm, sm;
                            build_A<NB>(input + (size_t)(m0 + mi) * (size_t)ncols + (size_t)c * VL,
                                        Am, cm, sm);
                            #pragma unroll
                            for (int b = 0; b < NB; b++) {
                                #pragma unroll
                                for (int s = 0; s < 10; s++)
                                    Aall.template select<16, 1>(((b * 10 + s) * MT + mi) * 16) =
                                        Am.template select<16, 1>(b * 160 + s * 16);
                            }
                            corr.template select<NB, 1>(mi * NB) = cm;
                            scl.template select<NB, 1>(mi * NB)  = sm;
                        } else {
                            // padded activation row: zero operand, never read from memory (RT-28)
                            #pragma unroll
                            for (int b = 0; b < NB; b++) {
                                #pragma unroll
                                for (int s = 0; s < 10; s++)
                                    Aall.template select<16, 1>(((b * 10 + s) * MT + mi) * 16) = fp16(0.0f);
                            }
                        }
                    }
                    #pragma unroll
                    for (int b = 0; b < NB; b++) {
                        #pragma unroll
                        for (int g = 0; g < NGRP; g++)
                            block_step_m<NB, MT>(Wc[g], b, Aall, corr, scl, acc[g], mc);
                    }
                    #pragma unroll
                    for (int g = 0; g < NGRP; g++) Wc[g] = Wn[g];
                }

                // res layout [mi][R] (R = 16 * NGRP), as K1's res per activation row
                simd<float, MT * R> res;
                #pragma unroll
                for (int mi = 0; mi < MT; mi++) {
                    #pragma unroll
                    for (int g = 0; g < NGRP; g++)
                        res.template select<16, 1>(mi * R + g * 16) =
                            acc[g].template select<16, 1>(mi * 16) * (1.0f / 256.0f);
                }

                if constexpr (KS > 1) {
                    #pragma unroll
                    for (int mi = 0; mi < MT; mi++)
                        slm_block_store<float, R>(
                            (uint32_t)((((rt * KS + ks) * MT) + mi) * R * sizeof(float)),
                            res.template select<R, 1>(mi * R));
                    barrier();
                    if (ks != 0) return;
                    #pragma unroll
                    for (int mi = 0; mi < MT; mi++) {
                        const uint32_t base = (uint32_t)(((rt * KS * MT) + mi) * R * sizeof(float));
                        simd<float, R> t = slm_block_load<float, R>(base);
                        #pragma unroll
                        for (int k = 1; k < KS; k++)
                            t += slm_block_load<float, R>(base + (uint32_t)(k * MT * R * sizeof(float)));
                        res.template select<R, 1>(mi * R) = t;
                    }
                }
                #pragma unroll
                for (int mi = 0; mi < MT; mi++) {
                    if (mi >= mc) continue;
                    float* orow = output + (size_t)(m0 + mi) * (size_t)nrows;
                    #pragma unroll
                    for (int g = 0; g < NGRP; g++) {
                        const int row0 = n0 + g * 16;
                        simd<float, 16> v = res.template select<16, 1>(mi * R + g * 16);
                        simd<uint32_t, 16> ob = (simd<uint32_t, 16>(lane) + (uint32_t)row0) * 4u;
                        simd_mask<16> mk = (simd<int, 16>(lane) + row0) < nrows;
                        // scatter (dword-aligned): orow is only 4-B aligned when nrows % 4 != 0
                        scatter<float, 16>(orow, ob, v, mk);
                    }
                }
            });
    });
}
} // namespace ptq1_dm

namespace ptq1_tm {
// Arm and tier selection identical to ptq1_t::dispatch (same conditions, same NB / KS / XH per
// shape); MT is the activation-row tile.
static inline sycl::event dispatch_m(sycl::queue& q, const uint8_t* packed, const float* input,
                                     float* output, int m, int nrows, int ncols, bool use_dpas)
{
    constexpr bool XH = (PTQ_XROW_H != 0);
    constexpr int MT = PTQ_M_XVE_MT;
#if PTQ_DPAS
    if (use_dpas && nrows > PTQ_TINY_MAX && (ncols % (PTQ_DNB * 128)) == 0) {
        if (nrows <= PTQ_SMALLN_MAX)
            return ptq1_dm::submit<PTQ_M_DPAS_NGRP, PTQ_D_SMALL_RT, PTQ_D_SMALL_KS, PTQ_DNB, PTQ_M_DPAS_MT>(
                q, packed, input, output, m, nrows, ncols);
        return ptq1_dm::submit<PTQ_M_DPAS_NGRP, PTQ_D_RT, PTQ_D_KS, PTQ_DNB, PTQ_M_DPAS_MT>(
            q, packed, input, output, m, nrows, ncols);
    }
#endif
    if ((ncols % (PTQ_NB * 128)) == 0) {
        if constexpr (XH && PTQ_TX != 0) {
            // R = 8 rows per thread halves the coefficient build per weight row; below m = 9 it
            // measured no gain over submit<> (PTL 1024x5120 microbench, t319)
            if (nrows <= PTQ_TINY_MAX && m >= PTQ_TX_MMIN && m <= PTQ_TX_MMAX)
                return submit_x<PTQ_TX_R, PTQ_TX_RT, PTQ_TINY_KS, PTQ_NB, PTQ_TX_MT>(q, packed, input, output, m, nrows, ncols);
        }
        if (nrows <= PTQ_TINY_MAX)
            return submit<PTQ_TINY_R, PTQ_TINY_RT, PTQ_TINY_KS, PTQ_NB, XH, MT>(q, packed, input, output, m, nrows, ncols);
        if (nrows <= PTQ_SMALLN_MAX)
            return submit<PTQ_SMALLN_R, PTQ_SMALLN_RT, PTQ_SMALLN_KS, PTQ_NB, XH, MT>(q, packed, input, output, m, nrows, ncols);
        return submit<PTQ_R, PTQ_ROW_THREADS, PTQ_K_SPLIT, PTQ_NB, XH, MT>(q, packed, input, output, m, nrows, ncols);
    }
    if ((ncols % 512) == 0)
        return submit<4, 4, 1, 4, false, MT>(q, packed, input, output, m, nrows, ncols);
    if ((ncols % 256) == 0)
        return submit<4, 4, 1, 2, false, MT>(q, packed, input, output, m, nrows, ncols);
    return submit<4, 4, 1, 1, false, MT>(q, packed, input, output, m, nrows, ncols);
}
} // namespace ptq1_tm

#if PTQ_DPAS
// Fused K1m arms (ptq1_pm helpers, ptq1_pf single-phase + K-phased) are DPAS-only: with PTQ_DPAS=0
// they are compiled out and the entry calls ptq1_tm::dispatch_m directly (runtime
// LAIATH_PTQ1_0_GEMV_DPAS=0 also skips them and reaches ptq1_tm::dispatch_m).
// =============================== K1m fast path (kernel_optimizer run laiath_ptq1_0_m_17408x5120_m3_s1perf_r3) ====
// ptq1_pm (prepared-A building blocks) + ptq1_pf (single-launch fused K1m, m <= 4). The entry point
// below calls ptq1_pf::dispatch first and falls back to ptq1_tm::dispatch_m; the ptq1_pm two-stage
// dispatch (needs a per-call scratch) is kept for its helpers and is not called from the entry.
// 17408x5120 m=3 on PTL @2100 MHz: 0.319 ms -> 0.194 ms (97% of BW roofline), bitwise equal to K1 rows.
// Round 2 (kernel_optimizer run laiath_ptq1_0_m_5120x17408_m3_s1perf_r4, node 2 config c2): K-phased
// fused arm ptq1_pf::submit_ph for shapes whose A does not fit 131072 B of SLM in one piece
// (5120x17408 m=3/4). 5120x17408 m=3: 0.396 ms -> 0.200 ms (93.75% of BW roofline), bitwise equal to K1.
// =============================== node 1: prepared-A two-stage K1m ==============================
// Stage 1 (prologue): K1's build_A (verbatim, NB=1 per block) once per (activation row, 128-col block)
//   -> fp16 DPAS-A coefficients [m][nblk][160] + (corr, scl) float pairs [m][nblk][2] in a per-call scratch.
// Stage 2 (main): ptq1_dm's DPAS main loop with build_A replaced by block_loads of the prepared tiles,
//   dpas RepeatCount MT matched to m (MT=4 for m<=4). Every per-row arithmetic step is unchanged.
#ifndef PTQ_PM_NGRP
#define PTQ_PM_NGRP 1     // prepared-A path: 16-row groups per thread (row grouping only; per-row order unchanged)
#endif
#ifndef PTQ_PM_RT
#define PTQ_PM_RT 8       // prepared-A / fused path: threads per row group, nrows > SMALLN_MAX (kernel_optimizer sweep best)
#endif
#ifndef PTQ_PM_SNGRP
#define PTQ_PM_SNGRP 2    // prepared-A path: 16-row groups per thread, nrows <= SMALLN_MAX
#endif
#ifndef PTQ_PM_SN1_NCOLS
#define PTQ_PM_SN1_NCOLS 12288 // small-N shapes with ncols >= this use 1 group per thread (measured: down 5120x17408)
#endif
#ifndef PTQ_PM_PFD
#define PTQ_PM_PFD 1      // weight lsc-prefetch distance in K chunks (0 = off)
#endif
#ifndef PTQ_PM_NOPRO
#define PTQ_PM_NOPRO 0
#endif
namespace ptq1_pm {
using fp16 = sycl::half;
using ptq1_t::KM;
using ptq1_d::MSK;
using ptq1_d::MAG;
using ptq1_d::build_A;
using ptq1_d::load_chunk;
using ptq1_dm::block_step_m;

template<int NB>
static inline void prefetch_chunk(const uint8_t* base, simd<uint32_t, 16> offs)
{
    const uint32_t* p = (const uint32_t*)base;
    prefetch<uint32_t, 16, 1>(p, offs, properties{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>});
    prefetch<uint32_t, 16, 1>(p, offs + (uint32_t)((NB * 7 - 1) * 4), properties{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>});
}

static inline size_t half_bytes(int m, int ncols) {
    size_t hb = (size_t)m * (size_t)(ncols / 128) * 160u * 2u;
    return (hb + 63u) & ~(size_t)63u;
}
static inline size_t scratch_bytes(int m, int ncols) {
    return half_bytes(m, ncols) + (size_t)m * (size_t)(ncols / 128) * 8u;
}

static inline sycl::event prologue(sycl::queue& queue, const float* input, uint8_t* scratch, int m, int ncols)
{
    const int nblk = ncols / 128;
    const size_t total = (size_t)m * (size_t)nblk;
    fp16* Ah = (fp16*)scratch;
    float* Sc = (float*)(scratch + half_bytes(m, ncols));
    const size_t ncols_s = (size_t)ncols;
    return queue.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>(total), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
            const size_t i  = id[0];
            const size_t mi = i / (size_t)nblk;
            const size_t bk = i % (size_t)nblk;
            simd<fp16, 160> A;
            simd<float, 1> corr, scl;
            build_A<1>(input + mi * ncols_s + bk * 128, A, corr, scl);

            block_store<fp16, 128>(Ah + i * 160, A.template select<128, 1>(0));
            block_store<fp16, 32>(Ah + i * 160 + 128, A.template select<32, 1>(128));
            simd<float, 2> v;
            v[0] = corr[0];
            v[1] = scl[0];
            block_store<float, 2>(Sc + i * 2, v);
        });
    });
}

template<int NGRP, int RT, int KS, int NB, int MT>
static inline sycl::event submit(sycl::queue& queue, const uint8_t* packed, const uint8_t* scratch,
                                 float* output, int m, int nrows, int ncols)
{
    static_assert(NGRP >= 1 && NGRP <= 4 && RT >= 1 && KS >= 1 && KS <= 8, "bad tile");
    static_assert(NB == 2, "prepared-A path is NB=2 (PTQ_DNB)");
    static_assert(MT >= 1 && MT <= 8, "bad MT (dpas RepeatCount 1..8)");
    constexpr int R = 16 * NGRP;
    constexpr int VL = NB * 128;
    const int blocks_per_row = ncols / 128;
    const int nchunks        = ncols / VL;
    const int rows_per_wg    = RT * R;
    const int num_groups     = (nrows + rows_per_wg - 1) / rows_per_wg;
    const int num_mt         = (m + MT - 1) / MT;
    const int local_size     = RT * KS;
    const size_t global_size = (size_t)num_groups * (size_t)num_mt * (size_t)local_size;
    const uint32_t row_bytes = (uint32_t)blocks_per_row * 28u;
    const fp16* Ah = (const fp16*)scratch;
    const float* Sc = (const float*)(scratch + half_bytes(m, ncols));

    return queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(global_size, local_size),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                if constexpr (KS > 1) slm_init<RT * KS * MT * R * sizeof(float)>();
                const int lid = (int)it.get_local_id(0);
                const int wgl = (int)it.get_group(0);
                const int mt  = wgl % num_mt;
                const int wg  = wgl / num_mt;
                const int m0  = mt * MT;
                const int mc  = (m - m0) < MT ? (m - m0) : MT;   // uniform per work-group
                const int rt  = lid / KS;
                const int ks  = lid % KS;
                const int n0  = wg * rows_per_wg + rt * R;

                simd<uint32_t, 16> lane(0, 1);
                simd<uint32_t, 16> offs[NGRP];
                #pragma unroll
                for (int g = 0; g < NGRP; g++) {
                    simd<int, 16> r = (simd<int, 16>)(n0 + g * 16) + simd<int, 16>(lane);
                    r = min(r, simd<int, 16>(nrows - 1));
                    offs[g] = simd<uint32_t, 16>(r) * row_bytes;
                }
                simd<float, MT * 16> acc[NGRP];
                #pragma unroll
                for (int g = 0; g < NGRP; g++) acc[g] = 0.0f;

                simd<uint32_t, NB * 7 * 16> Wc[NGRP];
                if (ks < nchunks) {
                    #pragma unroll
                    for (int g = 0; g < NGRP; g++)
                        Wc[g] = load_chunk<NB>(packed + (size_t)ks * NB * 28, offs[g]);
                }
                for (int c = ks; c < nchunks; c += KS) {
                    simd<uint32_t, NB * 7 * 16> Wn[NGRP];
                    const int cn = c + KS;
                    if (cn < nchunks) {
                        #pragma unroll
                        for (int g = 0; g < NGRP; g++)
                            Wn[g] = load_chunk<NB>(packed + (size_t)cn * NB * 28, offs[g]);
                    }
                    if constexpr (PTQ_PM_PFD > 0) {
                        const int cp = c + (1 + PTQ_PM_PFD) * KS;
                        if (cp < nchunks) {
                            #pragma unroll
                            for (int g = 0; g < NGRP; g++)
                                prefetch_chunk<NB>(packed + (size_t)cp * NB * 28, offs[g]);
                        }
                    }
                    simd<fp16, MT * 160 * NB> Aall;
                    simd<float, MT * NB> corr = 0.0f, scl = 0.0f;
                    #pragma unroll
                    for (int mi = 0; mi < MT; mi++) {
                        if (mi < mc) {
                            const size_t i0 = (size_t)(m0 + mi) * (size_t)blocks_per_row + (size_t)c * NB;
                            simd<float, 2 * NB> sc = block_load<float, 2 * NB>(Sc + i0 * 2);
                            #pragma unroll
                            for (int b = 0; b < NB; b++) {
                                simd<fp16, 160> Am;
                                Am.template select<128, 1>(0)   = block_load<fp16, 128>(Ah + (i0 + b) * 160);
                                Am.template select<32, 1>(128)  = block_load<fp16, 32>(Ah + (i0 + b) * 160 + 128);
                                #pragma unroll
                                for (int s = 0; s < 10; s++)
                                    Aall.template select<16, 1>(((b * 10 + s) * MT + mi) * 16) =
                                        Am.template select<16, 1>(s * 16);
                                corr[mi * NB + b] = sc[2 * b];
                                scl[mi * NB + b]  = sc[2 * b + 1];
                            }
                        } else {
                            #pragma unroll
                            for (int b = 0; b < NB; b++) {
                                #pragma unroll
                                for (int s = 0; s < 10; s++)
                                    Aall.template select<16, 1>(((b * 10 + s) * MT + mi) * 16) = fp16(0.0f);
                            }
                        }
                    }
                    #pragma unroll
                    for (int b = 0; b < NB; b++) {
                        #pragma unroll
                        for (int g = 0; g < NGRP; g++)
                            block_step_m<NB, MT>(Wc[g], b, Aall, corr, scl, acc[g], mc);
                    }
                    #pragma unroll
                    for (int g = 0; g < NGRP; g++) Wc[g] = Wn[g];
                }

                simd<float, MT * R> res;
                #pragma unroll
                for (int mi = 0; mi < MT; mi++) {
                    #pragma unroll
                    for (int g = 0; g < NGRP; g++)
                        res.template select<16, 1>(mi * R + g * 16) =
                            acc[g].template select<16, 1>(mi * 16) * (1.0f / 256.0f);
                }

                if constexpr (KS > 1) {
                    #pragma unroll
                    for (int mi = 0; mi < MT; mi++)
                        slm_block_store<float, R>(
                            (uint32_t)((((rt * KS + ks) * MT) + mi) * R * sizeof(float)),
                            res.template select<R, 1>(mi * R));
                    barrier();
                    if (ks != 0) return;
                    #pragma unroll
                    for (int mi = 0; mi < MT; mi++) {
                        const uint32_t base = (uint32_t)(((rt * KS * MT) + mi) * R * sizeof(float));
                        simd<float, R> t = slm_block_load<float, R>(base);
                        #pragma unroll
                        for (int k = 1; k < KS; k++)
                            t += slm_block_load<float, R>(base + (uint32_t)(k * MT * R * sizeof(float)));
                        res.template select<R, 1>(mi * R) = t;
                    }
                }
                #pragma unroll
                for (int mi = 0; mi < MT; mi++) {
                    if (mi >= mc) continue;
                    float* orow = output + (size_t)(m0 + mi) * (size_t)nrows;
                    #pragma unroll
                    for (int g = 0; g < NGRP; g++) {
                        const int row0 = n0 + g * 16;
                        simd<float, 16> v = res.template select<16, 1>(mi * R + g * 16);
                        simd<uint32_t, 16> ob = (simd<uint32_t, 16>(lane) + (uint32_t)row0) * 4u;
                        simd_mask<16> mk = (simd<int, 16>(lane) + row0) < nrows;
                        scatter<float, 16>(orow, ob, v, mk);
                    }
                }
            });
    });
}

// Returns true when the prepared-A DPAS arm applies (same condition as ptq1_tm::dispatch_m's DPAS arm).
static inline bool dispatch(sycl::queue& q, const uint8_t* packed, const float* input,
                            float* output, uint8_t* scratch, size_t scratch_cap,
                            int m, int nrows, int ncols)
{
    if (!(nrows > PTQ_TINY_MAX && (ncols % (PTQ_DNB * 128)) == 0)) return false;
    if (scratch == nullptr || scratch_bytes(m, ncols) > scratch_cap) return false;
    if (!PTQ_PM_NOPRO) prologue(q, input, scratch, m, ncols);
    if (m <= 4) {
        if (nrows <= PTQ_SMALLN_MAX)
            if (ncols >= PTQ_PM_SN1_NCOLS)
                submit<1, PTQ_D_SMALL_RT, PTQ_D_SMALL_KS, PTQ_DNB, 4>(q, packed, scratch, output, m, nrows, ncols);
            else
                submit<PTQ_PM_SNGRP, PTQ_D_SMALL_RT, PTQ_D_SMALL_KS, PTQ_DNB, 4>(q, packed, scratch, output, m, nrows, ncols);
        else
            submit<PTQ_PM_NGRP, PTQ_PM_RT, PTQ_D_KS, PTQ_DNB, 4>(q, packed, scratch, output, m, nrows, ncols);
    } else {
        if (nrows <= PTQ_SMALLN_MAX)
            if (ncols >= PTQ_PM_SN1_NCOLS)
                submit<1, PTQ_D_SMALL_RT, PTQ_D_SMALL_KS, PTQ_DNB, 8>(q, packed, scratch, output, m, nrows, ncols);
            else
                submit<PTQ_PM_SNGRP, PTQ_D_SMALL_RT, PTQ_D_SMALL_KS, PTQ_DNB, 8>(q, packed, scratch, output, m, nrows, ncols);
        else
            submit<PTQ_PM_NGRP, PTQ_PM_RT, PTQ_D_KS, PTQ_DNB, 8>(q, packed, scratch, output, m, nrows, ncols);
    }
    return true;
}
} // namespace ptq1_pm


// =============================== node 3: single-launch fused K1m ===============================
// One kernel: each work-group prepares the m x ncols activation (K1's build_A, verbatim, one thread per
// 128-block, round-robin over the WG's RT*KS threads) into SLM in exactly the layout node 2's prologue
// wrote to global scratch, one barrier, then ptq1_pm's main loop reads A / (corr, scl) from SLM.
// Per-row arithmetic (fp16 coefficient, pow2 scale, DPAS K grouping, fp32 accumulation, K-split SLM
// reduction order) is unchanged => bitwise equal to node 2 / K1.
#ifndef PTQ_FUSE_SLM_MAX
#define PTQ_FUSE_SLM_MAX 131072 // SLM bytes per WG up to which the fused path is used (else two-stage)
#endif
#ifndef PTQ_PM_EARLY_LOADS
#define PTQ_PM_EARLY_LOADS 1    // 1 = issue the first weight chunk before the cooperative prep
#endif
#ifndef PTQ_PF_WGS
#define PTQ_PF_WGS 24           // target work-groups per launch (resident WG slots): each WG loops over ceil(ntiles/WGS) row tiles, A prepared once per WG
#endif
namespace ptq1_pf {
using fp16 = sycl::half;
using ptq1_d::build_A;
using ptq1_d::load_chunk;
using ptq1_dm::block_step_m;
using ptq1_pm::prefetch_chunk;

static constexpr int MTF = 4; // fused path handles m <= 4 (DPAS RepeatCount 4)

template<int NGRP, int RT, int KS, int NB, int SLMB>
static inline sycl::event submit(sycl::queue& queue, const uint8_t* packed, const float* input,
                                 float* output, int m, int nrows, int ncols)
{
    static_assert(NB == 2, "fused path is NB=2");
    constexpr int MT = MTF;
    constexpr int R = 16 * NGRP;
    constexpr int VL = NB * 128;
    constexpr int T = RT * KS;
    constexpr uint32_t REDB = (uint32_t)((RT * KS * MT * R * sizeof(float) + 63u) & ~63u);
    static_assert(REDB < (uint32_t)SLMB, "slm class");
    const int blocks_per_row = ncols / 128;
    const int nchunks        = ncols / VL;
    const int rows_per_tile  = RT * R;
    const int ntiles         = (nrows + rows_per_tile - 1) / rows_per_tile;
    const int TPW            = (ntiles + PTQ_PF_WGS - 1) / PTQ_PF_WGS;
    const int num_wg         = (ntiles + TPW - 1) / TPW;
    const size_t global_size = (size_t)num_wg * (size_t)T;
    const uint32_t row_bytes = (uint32_t)blocks_per_row * 28u;
    const int mc = m;                       // m <= MT
    const uint32_t a_bytes = (uint32_t)mc * (uint32_t)blocks_per_row * 320u;

    return queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(global_size, T),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                slm_init<SLMB>();
                const int lid = (int)it.get_local_id(0);
                const int wg  = (int)it.get_group(0);
                const int rt  = lid / KS;
                const int ks  = lid % KS;
                constexpr uint32_t AOFF = REDB;
                const uint32_t SOFF = AOFF + a_bytes;

                simd<uint32_t, 16> lane(0, 1);

                // ---- first tile's weight offsets + early weight loads (overlap DRAM latency with prep)
                simd<uint32_t, 16> offs[NGRP];
                simd<uint32_t, NB * 7 * 16> Wc[NGRP];
                {
                    const int n0 = (wg * TPW) * rows_per_tile + rt * R;
                    #pragma unroll
                    for (int g = 0; g < NGRP; g++) {
                        simd<int, 16> r = (simd<int, 16>)(n0 + g * 16) + simd<int, 16>(lane);
                        r = min(r, simd<int, 16>(nrows - 1));
                        offs[g] = simd<uint32_t, 16>(r) * row_bytes;
                    }
                    if constexpr (PTQ_PM_EARLY_LOADS) {
                        if (ks < nchunks) {
                            #pragma unroll
                            for (int g = 0; g < NGRP; g++)
                                Wc[g] = load_chunk<NB>(packed + (size_t)ks * NB * 28, offs[g]);
                        }
                    }
                }

                // ---- cooperative A prep -> SLM (one thread per 128-block, round robin)
                for (int mi = 0; mi < mc; mi++) {
                    const float* xrow = input + (size_t)mi * (size_t)ncols;
                    for (int bk = lid; bk < blocks_per_row; bk += T) {
                        simd<fp16, 160> A;
                        simd<float, 1> corr, scl;
                        build_A<1>(xrow + (size_t)bk * 128, A, corr, scl);
                        const uint32_t i = (uint32_t)(mi * blocks_per_row + bk);
                        slm_block_store<fp16, 128>(AOFF + i * 320u, A.template select<128, 1>(0));
                        slm_block_store<fp16, 32>(AOFF + i * 320u + 256u, A.template select<32, 1>(128));
                        simd<float, 2> v;
                        v[0] = corr[0];
                        v[1] = scl[0];
                        slm_scatter<float, 2>(simd<uint32_t, 2>(SOFF + i * 8u, 4u), v);
                    }
                }
                barrier();

                for (int tl = 0; tl < TPW; tl++) {
                    const int n0 = (wg * TPW + tl) * rows_per_tile + rt * R;
                    if (tl > 0 || !PTQ_PM_EARLY_LOADS) {
                        #pragma unroll
                        for (int g = 0; g < NGRP; g++) {
                            simd<int, 16> r = (simd<int, 16>)(n0 + g * 16) + simd<int, 16>(lane);
                            r = min(r, simd<int, 16>(nrows - 1));
                            offs[g] = simd<uint32_t, 16>(r) * row_bytes;
                        }
                        if (ks < nchunks) {
                            #pragma unroll
                            for (int g = 0; g < NGRP; g++)
                                Wc[g] = load_chunk<NB>(packed + (size_t)ks * NB * 28, offs[g]);
                        }
                    }
                    simd<float, MT * 16> acc[NGRP];
                    #pragma unroll
                    for (int g = 0; g < NGRP; g++) acc[g] = 0.0f;

                    for (int c = ks; c < nchunks; c += KS) {
                        simd<uint32_t, NB * 7 * 16> Wn[NGRP];
                        const int cn = c + KS;
                        if (cn < nchunks) {
                            #pragma unroll
                            for (int g = 0; g < NGRP; g++)
                                Wn[g] = load_chunk<NB>(packed + (size_t)cn * NB * 28, offs[g]);
                        }
                        if constexpr (PTQ_PM_PFD > 0) {
                            const int cp = c + (1 + PTQ_PM_PFD) * KS;
                            if (cp < nchunks) {
                                #pragma unroll
                                for (int g = 0; g < NGRP; g++)
                                    prefetch_chunk<NB>(packed + (size_t)cp * NB * 28, offs[g]);
                            }
                        }
                        simd<fp16, MT * 160 * NB> Aall;
                        simd<float, MT * NB> corr = 0.0f, scl = 0.0f;
                        #pragma unroll
                        for (int mi = 0; mi < MT; mi++) {
                            if (mi < mc) {
                                const uint32_t i0 = (uint32_t)(mi * blocks_per_row + c * NB);
                                simd<float, 2 * NB> sc = slm_block_load<float, 2 * NB>(SOFF + i0 * 8u);
                                #pragma unroll
                                for (int b = 0; b < NB; b++) {
                                    simd<fp16, 160> Am;
                                    Am.template select<128, 1>(0)  = slm_block_load<fp16, 128>(AOFF + (i0 + b) * 320u);
                                    Am.template select<32, 1>(128) = slm_block_load<fp16, 32>(AOFF + (i0 + b) * 320u + 256u);
                                    #pragma unroll
                                    for (int s = 0; s < 10; s++)
                                        Aall.template select<16, 1>(((b * 10 + s) * MT + mi) * 16) =
                                            Am.template select<16, 1>(s * 16);
                                    corr[mi * NB + b] = sc[2 * b];
                                    scl[mi * NB + b]  = sc[2 * b + 1];
                                }
                            } else {
                                #pragma unroll
                                for (int b = 0; b < NB; b++) {
                                    #pragma unroll
                                    for (int s = 0; s < 10; s++)
                                        Aall.template select<16, 1>(((b * 10 + s) * MT + mi) * 16) = fp16(0.0f);
                                }
                            }
                        }
                        #pragma unroll
                        for (int b = 0; b < NB; b++) {
                            #pragma unroll
                            for (int g = 0; g < NGRP; g++)
                                block_step_m<NB, MT>(Wc[g], b, Aall, corr, scl, acc[g], mc);
                        }
                        #pragma unroll
                        for (int g = 0; g < NGRP; g++) Wc[g] = Wn[g];
                    }

                    simd<float, MT * R> res;
                    #pragma unroll
                    for (int mi = 0; mi < MT; mi++) {
                        #pragma unroll
                        for (int g = 0; g < NGRP; g++)
                            res.template select<16, 1>(mi * R + g * 16) =
                                acc[g].template select<16, 1>(mi * 16) * (1.0f / 256.0f);
                    }

                    #pragma unroll
                    for (int mi = 0; mi < MT; mi++)
                        slm_block_store<float, R>(
                            (uint32_t)((((rt * KS + ks) * MT) + mi) * R * sizeof(float)),
                            res.template select<R, 1>(mi * R));
                    barrier();
                    if (ks == 0) {
                        #pragma unroll
                        for (int mi = 0; mi < MT; mi++) {
                            const uint32_t base = (uint32_t)(((rt * KS * MT) + mi) * R * sizeof(float));
                            simd<float, R> t = slm_block_load<float, R>(base);
                            #pragma unroll
                            for (int k = 1; k < KS; k++)
                                t += slm_block_load<float, R>(base + (uint32_t)(k * MT * R * sizeof(float)));
                            res.template select<R, 1>(mi * R) = t;
                        }
                        #pragma unroll
                        for (int mi = 0; mi < MT; mi++) {
                            if (mi >= mc) continue;
                            float* orow = output + (size_t)mi * (size_t)nrows;
                            #pragma unroll
                            for (int g = 0; g < NGRP; g++) {
                                const int row0 = n0 + g * 16;
                                simd<float, 16> v = res.template select<16, 1>(mi * R + g * 16);
                                simd<uint32_t, 16> ob = (simd<uint32_t, 16>(lane) + (uint32_t)row0) * 4u;
                                simd_mask<16> mk = (simd<int, 16>(lane) + row0) < nrows;
                                scatter<float, 16>(orow, ob, v, mk);
                            }
                        }
                    }
                    if (tl + 1 < TPW) barrier(); // reduction buffer reused by the next tile
                }
            });
    });
}

// ---------------------------------------------------------------------------------------------
// K-phased fused arm (round 2): A is staged in P phases (P >= 2) when m*nblk*328 B does not fit the
// SLM budget.  Phase p covers the chunk range [cb[p], cb[p+1]) with cb[p] = KS*((p*I)/P) (I = max
// per-thread iteration count), a multiple of KS, so thread ks walks exactly the chunks it walks in the
// unphased kernel (c = ks, ks+KS, ...) in the same order into the same live fp32 accumulators.
// A phase builds (K1's build_A verbatim) only the blocks of its chunk range.  Each WG owns NT_PH row
// tiles whose accumulators stay live across phases, so every A block is built once per WG.  The K-split
// SLM reduction runs once per tile after the last phase (same order as the unphased kernel).
#ifndef PTQ_PH_RT
#define PTQ_PH_RT 8   // phased small-N (ncols >= SN1_NCOLS) threads per row group: more threads share the A prep
#endif
#ifndef PTQ_PH_PRE
#define PTQ_PH_PRE 1   // phased arm: chunks per thread prefetched into L2 before the A prep of each phase
#endif
#ifndef PTQ_PF_MAXPH
#define PTQ_PF_MAXPH 4          // max A phases (compile-time cap for pick)
#endif
#ifndef NT_PH_CFG
#define NT_PH_CFG 2      // sweep best c2
#endif
static constexpr int NT_PH = NT_PH_CFG;  // max row tiles per WG whose accumulators stay live across phases
#ifndef PTQ_PF_MINPH
#define PTQ_PF_MINPH 4   // minimum phase count when P=1 does not fit (sweep best c2: 4 -> 49152 B class)
#endif

#ifndef PTQ_PH_WGS
#define PTQ_PH_WGS 0             // 0 = one work-group per Xe core (device EU count / 8); else a fixed target
#endif
// Target work-group count of the phased arm: one WG per Xe core (measured on PTL 12XE: 10-12 WGs of
// 16-24 threads beat 20-40 WGs, which rebuild A more often and leave cores unevenly loaded).
static inline int ph_wg_target(sycl::queue& q)
{
    if (PTQ_PH_WGS > 0) return PTQ_PH_WGS;
    static const int cores = [&q]() {    // thread-safe one-time init (one queue / device per process)
        int eus = 0;
        try { eus = (int)q.get_device().get_info<sycl::info::device::max_compute_units>(); } catch (...) { eus = 0; }
        return eus >= 8 ? eus / 8 : 12;
    }();
    return cores;
}

template<int NGRP, int RT, int KS, int NB, int SLMB>
static inline sycl::event submit_ph(sycl::queue& queue, const uint8_t* packed, const float* input,
                                    float* output, int m, int nrows, int ncols, int P)
{
    static_assert(NB == 2, "fused path is NB=2");
    constexpr int MT = MTF;
    constexpr int R = 16 * NGRP;
    constexpr int VL = NB * 128;
    constexpr int T = RT * KS;
    constexpr uint32_t REDB = (uint32_t)((RT * KS * MT * R * sizeof(float) + 63u) & ~63u);
    static_assert(REDB < (uint32_t)SLMB, "slm class");
    const int blocks_per_row = ncols / 128;
    const int nchunks        = ncols / VL;
    const int rows_per_tile  = RT * R;
    const int ntiles         = (nrows + rows_per_tile - 1) / rows_per_tile;
    const int wgs_target = ph_wg_target(queue);
    int TPW = (ntiles + wgs_target - 1) / wgs_target;
    if (TPW > NT_PH) TPW = NT_PH;
    const int num_wg         = (ntiles + TPW - 1) / TPW;
    const size_t global_size = (size_t)num_wg * (size_t)T;
    const uint32_t row_bytes = (uint32_t)blocks_per_row * 28u;
    const int mc = m;                                  // m <= MT
    const int imax = (nchunks + KS - 1) / KS;          // max per-thread iterations
    const uint32_t pb = (uint32_t)((((imax + P - 1) / P) * KS) * NB);   // max blocks per phase per row
    const uint32_t a_bytes = (uint32_t)mc * pb * 320u;

    return queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(global_size, T),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                slm_init<SLMB>();
                const int lid = (int)it.get_local_id(0);
                const int wg  = (int)it.get_group(0);
                const int rt  = lid / KS;
                const int ks  = lid % KS;
                constexpr uint32_t AOFF = REDB;
                const uint32_t SOFF = AOFF + a_bytes;

                simd<uint32_t, 16> lane(0, 1);
                simd<float, MT * 16> acc[NT_PH][NGRP];
                #pragma unroll
                for (int t = 0; t < NT_PH; t++)
                    #pragma unroll
                    for (int g = 0; g < NGRP; g++) acc[t][g] = 0.0f;

                simd<uint32_t, NB * 7 * 16> Wc[NGRP];

                for (int p = 0; p < P; p++) {
                    const int c0 = KS * ((p * imax) / P);
                    int c1 = KS * (((p + 1) * imax) / P);
                    if (c1 > nchunks) c1 = nchunks;
                    const int bk0 = c0 * NB;
                    const int nb  = (c1 - c0) * NB;

                    // ---- tile 0: early weight load (phase 0) + deep L2 prefetch of the phase's first chunks,
                    //      issued before the A prep so DRAM streams while the WG builds A
                    {
                        const int n0 = (wg * TPW) * rows_per_tile + rt * R;
                        simd<uint32_t, 16> offs0[NGRP];
                        #pragma unroll
                        for (int g = 0; g < NGRP; g++) {
                            simd<int, 16> r = (simd<int, 16>)(n0 + g * 16) + simd<int, 16>(lane);
                            r = min(r, simd<int, 16>(nrows - 1));
                            offs0[g] = simd<uint32_t, 16>(r) * row_bytes;
                        }
                        if (p == 0 && ks < nchunks) {
                            #pragma unroll
                            for (int g = 0; g < NGRP; g++)
                                Wc[g] = load_chunk<NB>(packed + (size_t)ks * NB * 28, offs0[g]);
                        }
                        for (int j = (p == 0 ? 1 : 0); j < PTQ_PH_PRE; j++) {
                            const int cp = c0 + ks + j * KS;
                            if (cp < c1) {
                                #pragma unroll
                                for (int g = 0; g < NGRP; g++)
                                    prefetch_chunk<NB>(packed + (size_t)cp * NB * 28, offs0[g]);
                            }
                        }
                    }

                    // ---- cooperative A prep for the phase's blocks -> SLM
                    for (int mi = 0; mi < mc; mi++) {
                        const float* xrow = input + (size_t)mi * (size_t)ncols;
                        for (int lb = lid; lb < nb; lb += T) {
                            simd<fp16, 160> A;
                            simd<float, 1> corr, scl;
                            build_A<1>(xrow + (size_t)(bk0 + lb) * 128, A, corr, scl);
                            const uint32_t i = (uint32_t)mi * pb + (uint32_t)lb;
                            slm_block_store<fp16, 128>(AOFF + i * 320u, A.template select<128, 1>(0));
                            slm_block_store<fp16, 32>(AOFF + i * 320u + 256u, A.template select<32, 1>(128));
                            simd<float, 2> v;
                            v[0] = corr[0];
                            v[1] = scl[0];
                            slm_scatter<float, 2>(simd<uint32_t, 2>(SOFF + i * 8u, 4u), v);
                        }
                    }
                    barrier();

                    #pragma unroll
                    for (int tl = 0; tl < NT_PH; tl++) {
                        if (tl >= TPW) continue;     // uniform per WG
                        const int n0 = (wg * TPW + tl) * rows_per_tile + rt * R;
                        simd<uint32_t, 16> offs[NGRP];
                        #pragma unroll
                        for (int g = 0; g < NGRP; g++) {
                            simd<int, 16> r = (simd<int, 16>)(n0 + g * 16) + simd<int, 16>(lane);
                            r = min(r, simd<int, 16>(nrows - 1));
                            offs[g] = simd<uint32_t, 16>(r) * row_bytes;
                        }
                        if (!(p == 0 && tl == 0)) {
                            if (c0 + ks < c1) {
                                #pragma unroll
                                for (int g = 0; g < NGRP; g++)
                                    Wc[g] = load_chunk<NB>(packed + (size_t)(c0 + ks) * NB * 28, offs[g]);
                            }
                        }
                        for (int c = c0 + ks; c < c1; c += KS) {
                            simd<uint32_t, NB * 7 * 16> Wn[NGRP];
                            const int cn = c + KS;
                            if (cn < c1) {
                                #pragma unroll
                                for (int g = 0; g < NGRP; g++)
                                    Wn[g] = load_chunk<NB>(packed + (size_t)cn * NB * 28, offs[g]);
                            }
                            if constexpr (PTQ_PM_PFD > 0) {
                                const int cp = c + (1 + PTQ_PM_PFD) * KS;
                                if (cp < nchunks) {
                                    #pragma unroll
                                    for (int g = 0; g < NGRP; g++)
                                        prefetch_chunk<NB>(packed + (size_t)cp * NB * 28, offs[g]);
                                }
                            }
                            const uint32_t lc = (uint32_t)((c - c0) * NB);   // phase-local block index
                            simd<fp16, MT * 160 * NB> Aall;
                            simd<float, MT * NB> corr = 0.0f, scl = 0.0f;
                            #pragma unroll
                            for (int mi = 0; mi < MT; mi++) {
                                if (mi < mc) {
                                    const uint32_t i0 = (uint32_t)mi * pb + lc;
                                    simd<float, 2 * NB> sc = slm_block_load<float, 2 * NB>(SOFF + i0 * 8u);
                                    #pragma unroll
                                    for (int b = 0; b < NB; b++) {
                                        simd<fp16, 160> Am;
                                        Am.template select<128, 1>(0)  = slm_block_load<fp16, 128>(AOFF + (i0 + b) * 320u);
                                        Am.template select<32, 1>(128) = slm_block_load<fp16, 32>(AOFF + (i0 + b) * 320u + 256u);
                                        #pragma unroll
                                        for (int s = 0; s < 10; s++)
                                            Aall.template select<16, 1>(((b * 10 + s) * MT + mi) * 16) =
                                                Am.template select<16, 1>(s * 16);
                                        corr[mi * NB + b] = sc[2 * b];
                                        scl[mi * NB + b]  = sc[2 * b + 1];
                                    }
                                } else {
                                    #pragma unroll
                                    for (int b = 0; b < NB; b++) {
                                        #pragma unroll
                                        for (int s = 0; s < 10; s++)
                                            Aall.template select<16, 1>(((b * 10 + s) * MT + mi) * 16) = fp16(0.0f);
                                    }
                                }
                            }
                            #pragma unroll
                            for (int b = 0; b < NB; b++) {
                                #pragma unroll
                                for (int g = 0; g < NGRP; g++)
                                    block_step_m<NB, MT>(Wc[g], b, Aall, corr, scl, acc[tl][g], mc);
                            }
                            #pragma unroll
                            for (int g = 0; g < NGRP; g++) Wc[g] = Wn[g];
                        }
                    }
                    if (p + 1 < P) barrier();   // guard: next phase's prep overwrites the A buffer
                }

                // ---- K-split reduction + store, once per tile, after the last phase
                #pragma unroll
                for (int tl = 0; tl < NT_PH; tl++) {
                    if (tl >= TPW) continue;
                    const int n0 = (wg * TPW + tl) * rows_per_tile + rt * R;
                    simd<float, MT * R> res;
                    #pragma unroll
                    for (int mi = 0; mi < MT; mi++) {
                        #pragma unroll
                        for (int g = 0; g < NGRP; g++)
                            res.template select<16, 1>(mi * R + g * 16) =
                                acc[tl][g].template select<16, 1>(mi * 16) * (1.0f / 256.0f);
                    }
                    #pragma unroll
                    for (int mi = 0; mi < MT; mi++)
                        slm_block_store<float, R>(
                            (uint32_t)((((rt * KS + ks) * MT) + mi) * R * sizeof(float)),
                            res.template select<R, 1>(mi * R));
                    barrier();
                    if (ks == 0) {
                        #pragma unroll
                        for (int mi = 0; mi < MT; mi++) {
                            const uint32_t base = (uint32_t)(((rt * KS * MT) + mi) * R * sizeof(float));
                            simd<float, R> t = slm_block_load<float, R>(base);
                            #pragma unroll
                            for (int k = 1; k < KS; k++)
                                t += slm_block_load<float, R>(base + (uint32_t)(k * MT * R * sizeof(float)));
                            res.template select<R, 1>(mi * R) = t;
                        }
                        #pragma unroll
                        for (int mi = 0; mi < MT; mi++) {
                            if (mi >= mc) continue;
                            float* orow = output + (size_t)mi * (size_t)nrows;
                            #pragma unroll
                            for (int g = 0; g < NGRP; g++) {
                                const int row0 = n0 + g * 16;
                                simd<float, 16> v = res.template select<16, 1>(mi * R + g * 16);
                                simd<uint32_t, 16> ob = (simd<uint32_t, 16>(lane) + (uint32_t)row0) * 4u;
                                simd_mask<16> mk = (simd<int, 16>(lane) + row0) < nrows;
                                scatter<float, 16>(orow, ob, v, mk);
                            }
                        }
                    }
                    if (tl + 1 < TPW) barrier(); // reduction buffer reused by the next tile
                }
            });
    });
}

template<int NGRP, int RT, int KS, int RTP>
static inline bool pick(sycl::queue& q, const uint8_t* packed, const float* input, float* output,
                        int m, int nrows, int ncols)
{
    constexpr uint32_t REDB = (uint32_t)((RT * KS * MTF * 16 * NGRP * sizeof(float) + 63u) & ~63u);
    const uint32_t need = REDB + (uint32_t)m * (uint32_t)(ncols / 128) * 328u;
    if (need <= (uint32_t)PTQ_FUSE_SLM_MAX) {
        if (need <= 49152u)       submit<NGRP, RT, KS, PTQ_DNB, 49152>(q, packed, input, output, m, nrows, ncols);
        else if (need <= 65536u)  submit<NGRP, RT, KS, PTQ_DNB, 65536>(q, packed, input, output, m, nrows, ncols);
        else if (need <= 98304u)  submit<NGRP, RT, KS, PTQ_DNB, 98304>(q, packed, input, output, m, nrows, ncols);
        else                      submit<NGRP, RT, KS, PTQ_DNB, 131072>(q, packed, input, output, m, nrows, ncols);
        return true;
    }
    // A does not fit in one piece: smallest phase count P whose per-phase buffer fits
    constexpr uint32_t REDP = (uint32_t)((RTP * KS * MTF * 16 * NGRP * sizeof(float) + 63u) & ~63u);
    const int nchunks = ncols / (PTQ_DNB * 128);
    const int imax = (nchunks + KS - 1) / KS;
    for (int P = (PTQ_PF_MINPH < 2 ? 2 : PTQ_PF_MINPH); P <= PTQ_PF_MAXPH && P <= imax; P++) {
        const uint32_t pb = (uint32_t)((((imax + P - 1) / P) * KS) * PTQ_DNB);
        const uint32_t nd = REDP + (uint32_t)m * pb * 328u;
        if (nd > (uint32_t)PTQ_FUSE_SLM_MAX) continue;
        if (nd <= 49152u)       submit_ph<NGRP, RTP, KS, PTQ_DNB, 49152>(q, packed, input, output, m, nrows, ncols, P);
        else if (nd <= 65536u)  submit_ph<NGRP, RTP, KS, PTQ_DNB, 65536>(q, packed, input, output, m, nrows, ncols, P);
        else if (nd <= 98304u)  submit_ph<NGRP, RTP, KS, PTQ_DNB, 98304>(q, packed, input, output, m, nrows, ncols, P);
        else                    submit_ph<NGRP, RTP, KS, PTQ_DNB, 131072>(q, packed, input, output, m, nrows, ncols, P);
        return true;
    }
    return false;
}

// true when the fused arm applied (DPAS arm, m <= 4, A fits the SLM budget)
static inline bool dispatch(sycl::queue& q, const uint8_t* packed, const float* input, float* output,
                            int m, int nrows, int ncols)
{
    if (!(nrows > PTQ_TINY_MAX && (ncols % (PTQ_DNB * 128)) == 0)) return false;
    if (m < 1 || m > MTF) return false;
    if (nrows <= PTQ_SMALLN_MAX) {
        if (ncols >= PTQ_PM_SN1_NCOLS) return pick<1, PTQ_D_SMALL_RT, PTQ_D_SMALL_KS, PTQ_PH_RT>(q, packed, input, output, m, nrows, ncols);
        return pick<PTQ_PM_SNGRP, PTQ_D_SMALL_RT, PTQ_D_SMALL_KS, PTQ_D_SMALL_RT>(q, packed, input, output, m, nrows, ncols);
    }
    return pick<PTQ_PM_NGRP, PTQ_PM_RT, PTQ_D_KS, PTQ_PM_RT>(q, packed, input, output, m, nrows, ncols);
}
} // namespace ptq1_pf

// =============================== wide-m fused arm (MTF < m <= 16) ===============================
// Design: .laiath/tasks/12-12-bonsai27b-batch-decode/kernel-design/ptq1_0_m16.md.
// m is padded to MP in {8, 12, 16}. Per 16-row weight group and 128-block the trit decode (B operand of
// each of the 10 K slots) is computed ONCE and fed to dpas<8,8> (+ dpas<8,4> or a second dpas<8,8>),
// so the weights are read and decoded once for all m rows. A (K1's build_A, verbatim) is built ONCE per
// call by a small prologue kernel into a device buffer laid out slot-major ((k*10 + s)*MP + mi)*16 halves,
// and the main kernel reads each A operand straight from that buffer (one contiguous block_load per slot,
// L1/L3 resident: the whole buffer is MP*2.5 KB per 128 columns). t294: the old per-WG SLM copy of A
// forced K into P phases at the 64 KB SLM cap (P=4 at ncols 5120, P=12 at 17408, MP=12) with an fp32
// accumulator stash round trip and two barriers per phase; reading A from global removes the phases
// (single pass over K, each thread walks c = ks, ks+KS, ... in K1 order), the stash and the copy.
// Weight chunks stream across the WG's tiles without a cold restart; the WG count stays at ~2 per Xe core.
// Per row: same DPAS slot chain, same epilogue expression, same K-split
// SLM reduction order => bitwise equal to K1 (contract C-ROWEQ).
#ifndef PTQ_PW_MMAX
#define PTQ_PW_MMAX 16          // wide arm: largest m (MP = 16)
#endif
#ifndef PTQ_PW_RT
#define PTQ_PW_RT 8             // wide arm: threads per K-split row group (rows per tile = RT*16*NGRP)
#endif
#ifndef PTQ_PW_NGRP
#define PTQ_PW_NGRP 1           // wide arm: 16-row groups per thread (1 or 2)
#endif
#ifndef PTQ_PW_WGS
#define PTQ_PW_WGS 0            // wide arm: target work-groups (0 = 2 per Xe core)
#endif
#ifndef PTQ_PW_SLMB
#define PTQ_PW_SLMB 65536       // wide arm: SLM bytes per WG (only the K-split reduction buffer is used;
                                // 65536 is the class the t294 bench measured)
#endif
#ifndef PTQ_PW_AG_MIN
#define PTQ_PW_AG_MIN (1u << 20) // wide arm: minimum prepared-A buffer bytes (ncols 17408 MP=16: 0.7 MB)
#endif
namespace ptq1_pw {
using fp16 = sycl::half;
using ptq1_t::KM;
using ptq1_d::MSK;
using ptq1_d::MAG;
using ptq1_d::build_A;
using ptq1_d::load_chunk;
using ptq1_pm::prefetch_chunk;

static_assert(PTQ_PW_MMAX > ptq1_pf::MTF && PTQ_PW_MMAX <= 16, "wide arm covers MTF < m <= 16");static_assert(PTQ_PW_SLMB == 65536 || PTQ_PW_SLMB == 98304, "wide arm SLM classes are 65536 / 98304");

// One 16-row group x NGRP, one block b of the chunk words W: dp = sum over the 10 K slots of
// dpas(B_slot, A_slot) for the MP activation rows (rows 0..7: dpas<8,8>; rows 8..MP-1: dpas<8,MP-8>),
// then acc_mi += (dp_mi + corr_mi) * (d * scl_mi) for every padded row mi < MP (K1 block_step order).
// The epilogue is branch-free: pad rows m <= mi < MP have A = 0, corr = 0, scl = 0 in the prologue
// buffer, so they accumulate exact zeros and are never stored (t294: the per-row branch cost 1-4%).
// gab = global address of the block's slot-major A tile; corr / scl = the block's 16 per-row scalars.
template<int NB, int MP, int NGRP>
static inline void block_step_w(simd<uint32_t, NB * 7 * 16> (&W)[NGRP], int b, const uint8_t* gab,
                                simd<float, 16> corr, simd<float, 16> scl,
                                simd<float, MP * 16> (&acc)[NGRP])
{
    constexpr int R0  = MP < 8 ? MP : 8;        // rows of the first m sub-tile (dpas RepeatCount)
    constexpr int R1  = MP - R0;                // rows of the second m sub-tile (0, 2, 4, 8)
    constexpr int R1S = R1 > 0 ? R1 : 8;        // storage size when R1 == 0 (unused)
    simd<uint32_t, 64> eA[NGRP], oA[NGRP];
    simd<uint32_t, 32> eB[NGRP], oB[NGRP];
    simd<uint32_t, 16> xH[NGRP], d6[NGRP];
    #pragma unroll
    for (int g = 0; g < NGRP; g++) {
        simd<uint32_t, 64> sA = W[g].template select<64, 1>(b * 112);
        simd<uint32_t, 32> sB = W[g].template select<32, 1>(b * 112 + 64);
        d6[g] = W[g].template select<16, 1>(b * 112 + 96);
        eA[g] = sA & MSK;
        oA[g] = (sA >> 8) & MSK;
        eB[g] = sB & MSK;
        oB[g] = (sB >> 8) & MSK;
        simd<uint32_t, 16> v = d6[g] & 0xFFFFu;
        xH[g] = (v | (v << 8)) & MSK;
    }
    simd<float, R0 * 16> d0[NGRP];
    simd<float, R1S * 16> d1[NGRP];
    #pragma unroll
    for (int s = 0; s < 10; s++) {
        const fp16* ap = (const fp16*)(gab + s * MP * 32);
        simd<fp16, R0 * 16> a0 = block_load<fp16, R0 * 16>(ap, properties{alignment<16>});
        simd<fp16, R1S * 16> a1;
        if constexpr (R1 > 0) a1 = block_load<fp16, R1S * 16>(ap + R0 * 16, properties{alignment<16>});
        #pragma unroll
        for (int g = 0; g < NGRP; g++) {
            simd<uint32_t, 128> Bt;
            if (s < 6) {                         // plane A digit n = s
                const int n = s;
                if (n == 0) {
                    Bt.template select<64, 1>(0)  = eA[g] | MAG;
                    Bt.template select<64, 1>(64) = oA[g] | MAG;
                } else {
                    Bt.template select<64, 1>(0)  = ((eA[g] * (uint32_t)KM[n]) & MSK) | MAG;
                    Bt.template select<64, 1>(64) = ((oA[g] * (uint32_t)KM[n]) & MSK) | MAG;
                }
            } else if (s < 9) {                  // plane B digit pair mm = s - 6
                const int mm = s - 6;
                #pragma unroll
                for (int t = 0; t < 2; t++) {
                    const int n = 2 * mm + t;
                    if (n == 0) {
                        Bt.template select<32, 1>(0)  = eB[g] | MAG;
                        Bt.template select<32, 1>(32) = oB[g] | MAG;
                    } else {
                        Bt.template select<32, 1>(t * 64)      = ((eB[g] * (uint32_t)KM[n]) & MSK) | MAG;
                        Bt.template select<32, 1>(t * 64 + 32) = ((oB[g] * (uint32_t)KM[n]) & MSK) | MAG;
                    }
                }
            } else {                             // plane H
                #pragma unroll
                for (int n = 0; n <= 4; n++) {
                    if (n == 0) Bt.template select<16, 1>(0) = xH[g] | MAG;
                    else        Bt.template select<16, 1>(n * 16) = ((xH[g] * (uint32_t)KM[n]) & MSK) | MAG;
                }
                Bt.template select<48, 1>(80) = MAG;
            }
            simd<fp16, 256> Bh = Bt.template bit_cast_view<fp16>();
            if (s == 0) {
                d0[g] = xmx::dpas<8, R0, float>(Bh, a0);
                if constexpr (R1 > 0) d1[g] = xmx::dpas<8, R1, float>(Bh, a1);
            } else {
                d0[g] = xmx::dpas<8, R0, float>(d0[g], Bh, a0);
                if constexpr (R1 > 0) d1[g] = xmx::dpas<8, R1, float>(d1[g], Bh, a1);
            }
        }
    }
    #pragma unroll
    for (int g = 0; g < NGRP; g++) {
        simd<uint16_t, 16> db = simd<uint16_t, 16>(d6[g] >> 16);
        simd<fp16, 16> dh = db.template bit_cast_view<fp16>();
        #pragma unroll
        for (int mi = 0; mi < MP; mi++) {
            const float s = scl[mi];
            const float cr = corr[mi];
            simd<float, 16> ddf = simd<float, 16>(dh) * s;
            simd<float, 16> am = acc[g].template select<16, 1>(mi * 16);
            simd<float, 16> dpm;
            if constexpr (R1 == 0) {
                dpm = d0[g].template select<16, 1>(mi * 16);   // MP == 8: every row is in the first sub-tile
            } else {
                if (mi < R0) dpm = d0[g].template select<16, 1>(mi * 16);
                else         dpm = d1[g].template select<16, 1>((mi - R0) * 16);
            }
            am += (dpm + cr) * ddf;
            acc[g].template select<16, 1>(mi * 16) = am;
        }
    }
}

// A prologue (one small kernel per call): K1's build_A (verbatim, NB=1) once per (row mi < m, block k),
// written in the layout the main kernel reads (one contiguous A tile per block):
// ag[k*ABLK + s*MP*32 + mi*32] = slot s of A (16 halves); corr at Cg[k*16+mi], scl at Sg[k*16+mi]
// (Cg = ag + nblk*ABLK, Sg = Cg + nblk*16). Pad rows m <= mi < MP are written as zeros (A, corr, scl):
// no stale data reaches the XMX, the branch-free epilogue accumulates exact zeros for them, and their
// outputs are never stored.
static inline size_t ag_bytes(int MP, int ncols)
{
    return (size_t)(ncols / 128) * (size_t)(MP * 320 + 128);
}

template<int MP>
static inline sycl::event prologue(sycl::queue& queue, const float* input, uint8_t* ag, int m, int ncols)
{
    constexpr uint32_t ABLK = (uint32_t)(MP * 320);
    const int nblk = ncols / 128;
    const size_t total = (size_t)MP * (size_t)nblk;
    const size_t ncols_s = (size_t)ncols;
    const uint32_t cgo = (uint32_t)nblk * ABLK;
    return queue.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>(total), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
            const size_t i  = id[0];
            const size_t mi = i / (size_t)nblk;
            const size_t k  = i % (size_t)nblk;
            simd<fp16, 160> A = 0;
            simd<float, 1> corr = 0.0f, scl = 0.0f;
            if (mi < (size_t)m) build_A<1>(input + mi * ncols_s + k * 128, A, corr, scl);
            fp16* ap = (fp16*)(ag + k * ABLK + mi * 32u);
            #pragma unroll
            for (int s = 0; s < 10; s++)
                block_store<fp16, 16>(ap + s * MP * 16, A.template select<16, 1>(s * 16));
            simd<uint32_t, 2> so;
            so[0] = cgo + (uint32_t)((k * 16 + mi) * 4);
            so[1] = so[0] + (uint32_t)nblk * 64u;
            simd<float, 2> v;
            v[0] = corr[0];
            v[1] = scl[0];
            scatter<float, 2>((float*)ag, so, v);
        });
    });
}

template<int NGRP, int RT, int KS, int NB, int MP, int SLMB>
static inline sycl::event submit(sycl::queue& queue, const uint8_t* packed, const uint8_t* ag,
                                 float* output, int m, int nrows, int ncols, int TPW)
{
    static_assert(NB == 2, "wide fused arm is NB=2 (K1 chunking)");
    static_assert(MP == 8 || MP == 12 || MP == 16, "MP must be 8, 12 or 16 (dpas RC 8 [+4|+8])");
    static_assert(NGRP >= 1 && NGRP <= 2 && RT >= 1 && KS >= 1 && KS <= 8, "bad tile");
    constexpr int R  = 16 * NGRP;
    constexpr int VL = NB * 128;
    constexpr int T  = RT * KS;
    constexpr uint32_t REDB = (uint32_t)((T * MP * R * sizeof(float) + 63u) & ~63u);
    constexpr uint32_t ABLK = (uint32_t)(MP * 320);   // bytes of one block's A (10 slots x MP rows)
    static_assert(REDB <= (uint32_t)SLMB, "slm class");
    const int blocks_per_row = ncols / 128;
    const int nchunks        = ncols / VL;
    const int rows_per_tile  = RT * R;
    const int ntiles         = (nrows + rows_per_tile - 1) / rows_per_tile;
    const int num_wg         = (ntiles + TPW - 1) / TPW;
    const size_t global_size = (size_t)num_wg * (size_t)T;
    const uint32_t row_bytes = (uint32_t)blocks_per_row * 28u;
    const int mc = m;                                     // MTF < m <= MP
    const float* cg = (const float*)(ag + (size_t)blocks_per_row * ABLK);   // corr [nblk][16]
    const float* sg = cg + (size_t)blocks_per_row * 16;                     // scl  [nblk][16]

    return queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(global_size, T),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                slm_init<SLMB>();
                const int lid = (int)it.get_local_id(0);
                const int wg  = (int)it.get_group(0);
                const int rt  = lid / KS;
                const int ks  = lid % KS;

                simd<uint32_t, 16> lane(0, 1);
                simd<float, MP * 16> acc[NGRP];
                simd<uint32_t, NB * 7 * 16> Wc[NGRP];
                simd<uint32_t, 16> offs[NGRP];

                // ---- tile 0's first weight chunk
                {
                    const int n0 = (wg * TPW) * rows_per_tile + rt * R;
                    #pragma unroll
                    for (int g = 0; g < NGRP; g++) {
                        simd<int, 16> r = (simd<int, 16>)(n0 + g * 16) + simd<int, 16>(lane);
                        r = min(r, simd<int, 16>(nrows - 1));
                        offs[g] = simd<uint32_t, 16>(r) * row_bytes;
                    }
                    if (ks < nchunks) {
                        #pragma unroll
                        for (int g = 0; g < NGRP; g++)
                            Wc[g] = load_chunk<NB>(packed + (size_t)ks * NB * 28, offs[g]);
                    }
                }

                // weight chunks run as one stream across the WG's tiles: the last iteration of a tile
                // loads (and the lsc prefetch runs ahead into) the next tile's first chunks.
                const int cf = ks;                                        // first chunk of this thread
                const int nit = cf < nchunks ? (nchunks - cf + KS - 1) / KS : 0; // iterations per tile
                for (int tl = 0; tl < TPW; tl++) {
                    const int tile = wg * TPW + tl;
                    if (tile >= ntiles) break;           // uniform per WG
                    const int n0 = tile * rows_per_tile + rt * R;
                    const bool nxt = (tl + 1 < TPW) && (tile + 1 < ntiles);
                    simd<uint32_t, 16> offn[NGRP];
                    #pragma unroll
                    for (int g = 0; g < NGRP; g++) {
                        simd<int, 16> r = (simd<int, 16>)(n0 + rows_per_tile + g * 16) + simd<int, 16>(lane);
                        r = min(r, simd<int, 16>(nrows - 1));
                        offn[g] = simd<uint32_t, 16>(r) * row_bytes;
                    }
                    #pragma unroll
                    for (int g = 0; g < NGRP; g++) acc[g] = 0.0f;

                    for (int it2 = 0; it2 < nit; it2++) {
                        const int c = cf + it2 * KS;
                        simd<uint32_t, NB * 7 * 16> Wn[NGRP];
                        if (it2 + 1 < nit) {
                            #pragma unroll
                            for (int g = 0; g < NGRP; g++)
                                Wn[g] = load_chunk<NB>(packed + (size_t)(c + KS) * NB * 28, offs[g]);
                        } else if (nxt) {
                            #pragma unroll
                            for (int g = 0; g < NGRP; g++)
                                Wn[g] = load_chunk<NB>(packed + (size_t)cf * NB * 28, offn[g]);
                        }

                        if constexpr (PTQ_PM_PFD > 0) {
                            const int ip = it2 + 1 + PTQ_PM_PFD;
                            if (ip < nit) {
                                #pragma unroll
                                for (int g = 0; g < NGRP; g++)
                                    prefetch_chunk<NB>(packed + (size_t)(cf + ip * KS) * NB * 28, offs[g]);
                            } else if (nxt && ip - nit < nit) {
                                #pragma unroll
                                for (int g = 0; g < NGRP; g++)
                                    prefetch_chunk<NB>(packed + (size_t)(cf + (ip - nit) * KS) * NB * 28, offn[g]);
                            }
                        }
                        #pragma unroll
                        for (int b = 0; b < NB; b++) {
                            const size_t gb = (size_t)c * NB + (size_t)b;      // global block index
                            simd<float, 16> cr = block_load<float, 16>(cg + gb * 16, properties{alignment<16>});
                            simd<float, 16> sc = block_load<float, 16>(sg + gb * 16, properties{alignment<16>});
                            block_step_w<NB, MP, NGRP>(Wc, b, ag + gb * ABLK, cr, sc, acc);
                        }
                        #pragma unroll
                        for (int g = 0; g < NGRP; g++) Wc[g] = Wn[g];
                    }
                    #pragma unroll
                    for (int g = 0; g < NGRP; g++) offs[g] = offn[g];

                    // ---- K-split SLM reduction (K1 order) + store of rows mi < m
                    simd<float, MP * R> res;
                    #pragma unroll
                    for (int mi = 0; mi < MP; mi++) {
                        #pragma unroll
                        for (int g = 0; g < NGRP; g++)
                            res.template select<16, 1>(mi * R + g * 16) =
                                acc[g].template select<16, 1>(mi * 16) * (1.0f / 256.0f);
                    }
                    #pragma unroll
                    for (int mi = 0; mi < MP; mi++) {
                        if (mi < mc)
                            slm_block_store<float, R>(
                                (uint32_t)((((rt * KS + ks) * MP) + mi) * R * sizeof(float)),
                                res.template select<R, 1>(mi * R));
                    }
                    barrier();
                    if (ks == 0) {
                        #pragma unroll
                        for (int mi = 0; mi < MP; mi++) {
                            if (mi >= mc) continue;
                            const uint32_t base = (uint32_t)(((rt * KS * MP) + mi) * R * sizeof(float));
                            simd<float, R> t = slm_block_load<float, R>(base);
                            #pragma unroll
                            for (int k = 1; k < KS; k++)
                                t += slm_block_load<float, R>(base + (uint32_t)(k * MP * R * sizeof(float)));
                            float* orow = output + (size_t)mi * (size_t)nrows;
                            #pragma unroll
                            for (int g = 0; g < NGRP; g++) {
                                const int row0 = n0 + g * 16;
                                simd<float, 16> v = t.template select<16, 1>(g * 16);
                                simd<uint32_t, 16> ob = (simd<uint32_t, 16>(lane) + (uint32_t)row0) * 4u;
                                simd_mask<16> mk = (simd<int, 16>(lane) + row0) < nrows;
                                scatter<float, 16>(orow, ob, v, mk);
                            }
                        }
                    }
                    if (tl + 1 < TPW) barrier();        // reduction buffer reused by the next tile
                }
            });
    });
}

// Prepared-A buffer: process-static grow-only device buffer (one active LAIATH queue; kernels on the
// in-order queue serialize its use). Re-allocated only when a call needs more or the SYCL context changed.
static std::mutex g_ag_mtx;
static uint8_t* g_ag = nullptr;
static size_t g_ag_bytes = 0;
static sycl::context* g_ag_ctx = nullptr;

static uint8_t* ag_get(sycl::queue& q, size_t need)
{
    std::lock_guard<std::mutex> lk(g_ag_mtx);
    sycl::context ctx = q.get_context();
    if (g_ag && (!(*g_ag_ctx == ctx) || need > g_ag_bytes)) {
        if (*g_ag_ctx == ctx) q.wait();   // a queued kernel may still use the old block
        sycl::free(g_ag, *g_ag_ctx);
        g_ag = nullptr;
        g_ag_bytes = 0;
        delete g_ag_ctx;
        g_ag_ctx = nullptr;
    }
    if (!g_ag) {
        size_t alloc = std::max(need, (size_t)PTQ_PW_AG_MIN);
        alloc = (alloc + ((size_t)1 << 20) - 1) & ~(((size_t)1 << 20) - 1);
        g_ag = sycl::malloc_device<uint8_t>(alloc, q);
        if (!g_ag) {
            std::fprintf(stderr, "[LAIATH-LGRF] ptq1_0_m wide-arm A buffer alloc failed (%zu B), tm fallback\n", alloc);
            return nullptr;
        }
        g_ag_bytes = alloc;
        g_ag_ctx = new sycl::context(ctx);
    }
    return g_ag;
}

template<int NGRP, int RT, int KS, int MP>
static inline bool pick(sycl::queue& q, const uint8_t* packed, const float* input, float* output,
                        int m, int nrows, int ncols)
{
    constexpr int R = 16 * NGRP;
    const int rows_per_tile = RT * R;
    const int ntiles = (nrows + rows_per_tile - 1) / rows_per_tile;
    const int wgs = PTQ_PW_WGS > 0 ? PTQ_PW_WGS : 2 * ptq1_pf::ph_wg_target(q);
    const int TPW = (ntiles + wgs - 1) / wgs;
    uint8_t* ag = ag_get(q, ag_bytes(MP, ncols));
    if (!ag) return false;
    prologue<MP>(q, input, ag, m, ncols);
    submit<NGRP, RT, KS, PTQ_DNB, MP, PTQ_PW_SLMB>(q, packed, ag, output, m, nrows, ncols, TPW);
    return true;
}

template<int NGRP, int RT, int KS>
static inline bool pick_mp(sycl::queue& q, const uint8_t* packed, const float* input, float* output,
                           int m, int nrows, int ncols)
{
    if (m <= 8)  return pick<NGRP, RT, KS, 8>(q, packed, input, output, m, nrows, ncols);
    if (m <= 12) return pick<NGRP, RT, KS, 12>(q, packed, input, output, m, nrows, ncols);
    return pick<NGRP, RT, KS, 16>(q, packed, input, output, m, nrows, ncols);
}

// true when the wide fused arm applied (DPAS arm, MTF < m <= PTQ_PW_MMAX, shape rule of K1's DPAS path)
static inline bool dispatch(sycl::queue& q, const uint8_t* packed, const float* input, float* output,
                            int m, int nrows, int ncols)
{
    if (!(nrows > PTQ_TINY_MAX && (ncols % (PTQ_DNB * 128)) == 0)) return false;
    if (m <= ptq1_pf::MTF || m > PTQ_PW_MMAX) return false;
    // K split = K1's for the shape class (bitwise contract)
    if (nrows <= PTQ_SMALLN_MAX) return pick_mp<PTQ_PW_NGRP, PTQ_PW_RT, PTQ_D_SMALL_KS>(q, packed, input, output, m, nrows, ncols);
    return pick_mp<PTQ_PW_NGRP, PTQ_PW_RT, PTQ_D_KS>(q, packed, input, output, m, nrows, ncols);
}
} // namespace ptq1_pw
#endif // PTQ_DPAS

// K1m entry (C-K143M). m in 1..=64 (callers keep the K1 loop above 64); -1 bad shape / m,
// -2 misaligned (same checks as K1; row i of input starts at a 512-B multiple from input),
// -3 SYCL error. Reads LAIATH_PTQ1_0_GEMV_DPAS through ptq1_0_gemv_dpas_enabled() before the
// shape rule, exactly as K1.
extern "C" LAIATH_LGRF_API int laiath_esimd_dequant_matvec_ptq1_0_m(
    const uint8_t* packed,   // nrows * (ncols/128) * 28 bytes, row-major blocks
    const float*   input,    // m x ncols f32
    float*         output,   // m x nrows f32
    int m, int nrows, int ncols)
{
    if (m < 1 || m > 64 || nrows <= 0 || ncols <= 0 || (ncols % 128) != 0) {
        return -1;
    }
    if ((((uintptr_t)packed) % 4) != 0 || (((uintptr_t)input) % 16) != 0 ||
        (((uintptr_t)output) % 4) != 0) {
        return -2;
    }
    const bool use_dpas = ptq1_0_gemv_dpas_enabled();
    try {
        auto& queue = get_lgrf_queue_ptq1_0();
#if PTQ_DPAS
        if (use_dpas && ptq1_pf::dispatch(queue, packed, input, output, m, nrows, ncols)) return 0;
        if (use_dpas && ptq1_pw::dispatch(queue, packed, input, output, m, nrows, ncols)) return 0;
#endif
        ptq1_tm::dispatch_m(queue, packed, input, output, m, nrows, ncols, use_dpas);
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH-LGRF] esimd ptq1_0_m kernel error: %s\n", e.what());
        return -3;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH-LGRF] esimd ptq1_0_m error: %s\n", e.what());
        return -3;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH-LGRF] esimd ptq1_0_m unknown foreign exception\n");
        return -3;
    }
}
