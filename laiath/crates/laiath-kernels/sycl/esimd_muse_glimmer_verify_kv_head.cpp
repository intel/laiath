// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Muse-Glimmer m-row verify entries for the K/V projections and the lm_head (speculative-verify forward, m = 1..16
// rows, f32 x in, f32 y out). New symbol only (main DLL):
//   laiath_muse_glimmer_verify_q4k_lm_head (Q4_K SoA planes, output.weight 202048 x 6656)
// Layout: input f32 [m, 6656] row-major, output f32 [m, 202048] row-major.
// rc 0 ok; -1 declined before any launch (nrows != 202048, ncols != 6656, m outside 1..16, a null pointer, sc or
// output not 4-byte, qs or input not 16-byte, d or dmin not 2-byte aligned; output untouched); -2..-4 on an exception
// (as laiath_muse_glimmer_q4k_lm_head_m1_soa).
//
// K/V projections (Q8_0 256 x 6656): no entry here. The existing row-invariant laiath_q8_0_matvec_decode_m_soa
// (esimd_q8_0_matvec_decode_m1_soa.cpp) serves the shape: at ncols 6656 it runs one decode m = 1 launch per input row,
// so row r is bit-equal across m and run to run; its rows are within a stated tolerance (not bit-equal) of the muse
// m = 1 K/V entry laiath_muse_glimmer_q8_0_kv_decode_m1_soa. That entry is reused, not duplicated.
//
// lm_head, existing entries considered and rejected (reuse before new):
//   - laiath_dequant_matvec_q4_k_soa_aosparity_m (esimd_dequant_matvec.cpp, f32 input, row-invariant m-row): serves a
//     fixed shape list (4096x2048, 2048x4096, 2048x512, 512x2048, 256x2048, 1024x2048) and returns -2 at
//     202048 x 6656; widening that list is a change to a shared entry (other models' dispatch), and its rows follow
//     submit_q4k_soa_mgrid_rows, not the muse m = 1 lm_head kernel the AR decode runs.
//   - laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m (and the _hoist / bf16io variants): bf16 input, while the verify
//     hidden is f32 (a bf16 cast of the final-norm row is not the AR decode operation).
//   - laiath_muse_glimmer_q4k_lm_head_m1_soa (the AR decode entry): one input row per launch; per-row calls would read
//     the 756 MB weight m times. This file keeps its per-row source arithmetic (q4kk::q4k_gemv_ks<BPR 26, KS 2,
//     RPT 2, RG 2>) and adds the input-row loop, so the weight is read once per chunk of MJ input rows.
//
// Work split: a work-group of RG * KS = 4 threads owns 4 consecutive rows (2 row groups x RPT 2 rows); thread (rg, kid)
// owns k slice kid (super-blocks [13 kid, 13 kid + 13)) of its 2 rows. A launch covers MJ input rows (MJ 1, 2, 4 or
// 8 by m); grid = (row groups) x (m chunks of MJ), the chunk index fastest so the chunks of one row group run together
// and share the weight lines in cache. For each of its 13 super-blocks the thread loads and dequantizes the block of
// both rows once (scales decoded, qs kept in registers), then for each input row jj of the chunk loads the 256 input
// values of that block and accumulates, forming the weights at each use in the q4k_gemv_ks expression shape. A last
// partial chunk clamps its load row to m - 1 and never stores it.
//
// NUMERICS: the accumulator of (input row, weight row) follows the q4k_gemv_ks source sequence: acc (16 lanes) = 0,
// then for super-block bb ascending, sub-pair c 0..3, half hh 0..1: acc += wlo * y_lo; acc += whi * y_hi with
// wlo = (d * sc) * lo - dmin * mn, then the fixed 16 -> 1 tree, then the k-slice sum part(k 0) + part(k 1) through SLM
// after one barrier. Row r's result depends only on input row r (no term crosses input rows; the source operation
// sequence of a row is the same in every chunk and slot), no atomics, so reruns are byte-identical. MJ selects a
// separately compiled kernel instance, so bit-equality of row r across m (across instances) is an empirical property,
// asserted for every m in 1..=16 by gpu_muse_glimmer_verify_rows_test, not a consequence of the source alone.
// Not bit-identical to laiath_muse_glimmer_q4k_lm_head_m1_soa: the ESIMD backend forms mad from a multiply feeding an
// add even under fp contract off, and in that entry it does so differently for the two rows of a thread (measured on
// B70: only rows with row % 4 in {0, 2}, the first row of each thread, differ; rows 1 and 3 match); rounding every
// accumulate product here made all first rows differ. Stated tolerance vs that entry: |verify - AR| <= 1e-5 * max |AR|
// of the input row (measured 1.1e-7, at most 1 ulp of the largest logit).
// Not tuned for speed (one super-block of weights in flight per thread); the perf child owns tuning.

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdio>
#include <cstdint>
#include "ffi.h"

using namespace sycl::ext::intel::esimd;

extern sycl::queue& get_queue();

namespace mg_vfy_lm {

constexpr int QK_K = 256;
constexpr int NROWS = 202048;
constexpr int NCOLS = 6656;
constexpr int MMAX = 16;

// BPR super-blocks per row, KS k slices per row, RPT rows per thread, RG row groups per work-group (q4kk::Cfg).
template <int BPR, int KS, int RPT, int RG>
struct Cfg {
    static_assert(BPR % KS == 0, "KS must divide the super-blocks per row");
    static constexpr int BPT = BPR / KS;
    static constexpr int WG = RG * KS;
    static constexpr int ROWS_PER_WG = RG * RPT;
};

// The m = 1 lm_head config (laiath_muse_glimmer_q4k_lm_head_m1_soa): changing KS changes the k slices and so the bits.
using C = Cfg<NCOLS / QK_K, 2, 2, 2>;
static_assert(NCOLS % QK_K == 0, "ncols must be whole super-blocks");
static_assert(NROWS % C::ROWS_PER_WG == 0, "no row tail: ROWS_PER_WG must divide nrows");
static_assert(C::BPT == 13 && C::WG == 4, "k slice of 13 super-blocks, 4-thread work-group");

#ifdef LAIATH_MG_VFY_LM_NEGATIVE_CONTROL
using C_BAD = Cfg<NCOLS / QK_K, 4, 2, 2>;  // 26 super-blocks do not split into 4 k slices: must fail the static_assert
static_assert(C_BAD::BPT > 0, "negative control");
#endif

template <int MJ>
static void submit(sycl::queue& q, const sycl::half* d_base, const sycl::half* dmin_base, const uint8_t* sc_base,
                   const uint8_t* qs_base, const float* input, float* output, int m)
{
    constexpr int BPR = NCOLS / QK_K;
    constexpr int KS = 2, RPT = 2, RG = 2;
    constexpr int BPT = C::BPT;
    constexpr int WG = C::WG;
    constexpr int NP = MJ * RPT;                         // partials per thread
    constexpr int SLM_BYTES = WG * NP * (int)sizeof(float);
    constexpr int SLOT_AL = NP * 4 >= 16 ? 16 : NP * 4;  // slot offsets are multiples of NP * 4 bytes
    static_assert(MJ == 1 || MJ == 2 || MJ == 4 || MJ == 8, "MJ in {1, 2, 4, 8}");
    static_assert(MJ * RPT * 16 <= 256, "accumulators <= 16 GRF");

    const int nchunk = (m + MJ - 1) / MJ;
    const int groups = (NROWS / C::ROWS_PER_WG) * nchunk;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t)groups * WG, WG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            slm_init<SLM_BYTES>();
            const int lid = (int)it.get_local_id(0);
            const int g = (int)it.get_group(0);
            const int rgi = g / nchunk;
            const int c0 = g - rgi * nchunk;
            const int rg = lid / KS;
            const int kid = lid % KS;
            const int row0 = (rgi * RG + rg) * RPT;
            const int b0 = kid * BPT;
            const int j0 = c0 * MJ;

            int ioff[MJ];
#pragma unroll
            for (int jj = 0; jj < MJ; ++jj) {
                const int j = j0 + jj < m ? j0 + jj : m - 1;  // clamped load row, never stored
                ioff[jj] = j * NCOLS;
            }

            simd<float, MJ * RPT * 16> acc = 0.0f;  // (jj, r) at [(jj * RPT + r) * 16, + 16)

#pragma unroll 1
            for (int bb = 0; bb < BPT; ++bb) {
                // Load and decode the scales of super-block b0 + bb of both rows once; the weights themselves are
                // formed at each use, in the expression shape of q4k_gemv_ks.
                simd<float, RPT * 8> dscv, dmnv;
                simd<uint8_t, RPT * 128> qbv;
#pragma unroll
                for (int r = 0; r < RPT; ++r) {
                    const size_t bi = (size_t)(row0 + r) * BPR + (size_t)(b0 + bb);
                    const float d = (float)d_base[bi];
                    const float dmin = (float)dmin_base[bi];
                    simd<uint32_t, 3> s3 = block_load<uint32_t, 3>((const uint32_t*)(sc_base + bi * 12));
                    simd<uint32_t, 32> qw = block_load<uint32_t, 32>((const uint32_t*)(qs_base + bi * 128));
                    simd<uint8_t, 12> s = s3.template bit_cast_view<uint8_t>();
                    simd<uint8_t, 4> s0 = s.template select<4, 1>(0);
                    simd<uint8_t, 4> s4 = s.template select<4, 1>(4);
                    simd<uint8_t, 4> s8 = s.template select<4, 1>(8);
                    simd<uint8_t, 8> sc8, mn8;
                    sc8.template select<4, 1>(0) = s0 & (uint8_t)63;
                    mn8.template select<4, 1>(0) = s4 & (uint8_t)63;
                    sc8.template select<4, 1>(4) = (s8 & (uint8_t)0x0F) | ((s0 >> 6) << 4);
                    mn8.template select<4, 1>(4) = (s8 >> 4) | ((s4 >> 6) << 4);
                    simd<float, 8> scf = sc8, mnf = mn8;
                    simd<float, 8> dsc = d * scf, dmn = dmin * mnf;
                    dscv.template select<8, 1>(r * 8) = dsc;
                    dmnv.template select<8, 1>(r * 8) = dmn;
                    qbv.template select<128, 1>(r * 128) = qw.template bit_cast_view<uint8_t>();
                }
#pragma unroll
                for (int jj = 0; jj < MJ; ++jj) {
                    simd<float, 256> y;
                    const float* yp = input + ioff[jj] + (b0 + bb) * QK_K;
#pragma unroll
                    for (int k = 0; k < 4; ++k) y.template select<64, 1>(k * 64) = block_load<float, 64>(yp + k * 64);
#pragma unroll
                    for (int r = 0; r < RPT; ++r) {
                        simd<float, 8> dsc = dscv.template select<8, 1>(r * 8);
                        simd<float, 8> dmn = dmnv.template select<8, 1>(r * 8);
                        simd<uint8_t, 128> q = qbv.template select<128, 1>(r * 128);
                        auto a = acc.template select<16, 1>((jj * RPT + r) * 16);
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
#pragma unroll
                            for (int hh = 0; hh < 2; ++hh) {
                                simd<uint8_t, 16> by = q.template select<16, 1>(c * 32 + hh * 16);
                                simd<float, 16> lo = by & (uint8_t)0x0F;
                                simd<float, 16> hi = by >> 4;
                                simd<float, 16> wlo = (float)dsc[2 * c] * lo - (float)dmn[2 * c];
                                simd<float, 16> whi = (float)dsc[2 * c + 1] * hi - (float)dmn[2 * c + 1];
                                a += wlo * y.template select<16, 1>((2 * c) * 32 + hh * 16);
                                a += whi * y.template select<16, 1>((2 * c + 1) * 32 + hh * 16);
                            }
                        }
                    }
                }
            }

            // Per (jj, r): the fixed 16 -> 1 tree of q4k_gemv_ks.
            simd<float, NP> part;
#pragma unroll
            for (int p = 0; p < NP; ++p) {
                simd<float, 16> a = acc.template select<16, 1>(p * 16);
                simd<float, 8> t8 = a.template select<8, 1>(0) + a.template select<8, 1>(8);
                simd<float, 4> t4 = t8.template select<4, 1>(0) + t8.template select<4, 1>(4);
                simd<float, 2> t2 = t4.template select<2, 1>(0) + t4.template select<2, 1>(2);
                part[p] = t2[0] + t2[1];
            }

            // k-slice sum: slot (rg, kid) holds NP floats; kid 0 adds slot k 1 to slot k 0 (the m = 1 order).
            constexpr auto slot_al = properties{alignment<SLOT_AL>};
            slm_block_store<float, NP>((uint32_t)((rg * KS + kid) * NP * 4), part, slot_al);
            barrier();  // both k-slice partials of every (jj, r) stored; the SLM is not written again
            if (kid == 0) {
                simd<float, NP> tot = slm_block_load<float, NP>((uint32_t)((rg * KS) * NP * 4), slot_al);
#pragma unroll
                for (int k = 1; k < KS; ++k)
                    tot += slm_block_load<float, NP>((uint32_t)((rg * KS + k) * NP * 4), slot_al);
#pragma unroll
                for (int jj = 0; jj < MJ; ++jj) {
                    const int j = j0 + jj;
#pragma unroll
                    for (int r = 0; r < RPT; ++r)
                        if (j < m) output[(size_t)j * NROWS + row0 + r] = tot[jj * RPT + r];
                }
            }
        });
    });
}

}  // namespace mg_vfy_lm

extern "C" LAIATH_API
int laiath_muse_glimmer_verify_q4k_lm_head(
    const void* d_base,       // fp16 [nrows * 26]
    const void* dmin_base,    // fp16 [nrows * 26]
    const void* scales_base,  // u8   [nrows * 26 * 12]
    const void* qs_base,      // u8   [nrows * 26 * 128]
    const float* input,       // f32  [m, 6656]
    float* output,            // f32  [m, nrows]
    int m, int nrows, int ncols)
{
    if (nrows != mg_vfy_lm::NROWS || ncols != mg_vfy_lm::NCOLS || m < 1 || m > mg_vfy_lm::MMAX) return -1;
    if (!d_base || !dmin_base || !scales_base || !qs_base || !input || !output) return -1;
    if ((reinterpret_cast<uintptr_t>(scales_base) & 3u) != 0 || (reinterpret_cast<uintptr_t>(output) & 3u) != 0 ||
        (reinterpret_cast<uintptr_t>(qs_base) & 15u) != 0 || (reinterpret_cast<uintptr_t>(input) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(d_base) & 1u) != 0 || (reinterpret_cast<uintptr_t>(dmin_base) & 1u) != 0)
        return -1;
    try {
        auto& queue = get_queue();
        const auto* d = (const sycl::half*)d_base;
        const auto* dm = (const sycl::half*)dmin_base;
        const auto* sc = (const uint8_t*)scales_base;
        const auto* qs = (const uint8_t*)qs_base;
        if (m == 1)
            mg_vfy_lm::submit<1>(queue, d, dm, sc, qs, input, output, m);
        else if (m == 2)
            mg_vfy_lm::submit<2>(queue, d, dm, sc, qs, input, output, m);
        else if (m <= 4)
            mg_vfy_lm::submit<4>(queue, d, dm, sc, qs, input, output, m);
        else
            mg_vfy_lm::submit<8>(queue, d, dm, sc, qs, input, output, m);
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] muse_glimmer_verify_q4k_lm_head error: %s\n", e.what());
        return -2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] muse_glimmer_verify_q4k_lm_head error: %s\n", e.what());
        return -3;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] muse_glimmer_verify_q4k_lm_head unknown foreign exception\n");
        return -4;
    }
}
