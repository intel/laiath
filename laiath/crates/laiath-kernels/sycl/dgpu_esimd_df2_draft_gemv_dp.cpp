// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// dGPU (B70) DFlash2 drafter m-row (m <= 8) Q4_K / Q6_K GEMV on XMX with EXACT operands.
//
// y[r][n] = sum_k W[n][k] * x[r][k], x = bf16 activations [m][K] (the model's own bf16 rounding, unchanged), y f32
// [m][N] (or bf16 swiglu(g, u) for the gate/up pair). The drafter always runs q_len 8, so every launch processes the
// rows as the DPAS A operand (repeat count 8, rows >= m padded with a copy of row m - 1 and never stored).
//
// Exactness: the B operand is the raw quant code as an exactly-representable bf16, built by an exponent OR:
//   Q4_K: 16 + q (q in 0..15, bf16 0x4180 | q << 3), Q6_K: 64 + q (q in 0..63, bf16 0x4280 | q << 1).
// Products (bf16 x small integer) are exact in f32; DPAS accumulates in f32. Per sub-block (Q4_K: 32, Q6_K: 16):
//   Q4_K: acc += (d sc) C - (16 d sc + dmin mn) S        C = sum_k (16 + q) x,  S = sum_k x
//   Q6_K: acc += (d sc) C - 96 (d sc) S                  C = sum_k (64 + q) x
// S comes from a DPAS with B = 1.0 (exact). No operand is rounded below its stored precision (no downcast).
//
// Determinism / row independence: DPAS output row r depends only on A row r; every row runs the same instructions
// for every m; the K split over the threads of a work-group is reduced through SLM in a fixed order. => bit-exact
// run to run, row r independent of the other rows and of m.
//
// Layout (SOA, as the engine's KQuantSoa): Q4_K d/dmin f16 [N*nb], scales u8 [N*nb*12], qs u8 [N*nb*128];
// Q6_K ql [N*nb*128], qh [N*nb*64], scales i8 [N*nb*16], d f16 [N*nb]; block index = n * nb + b, nb = K / 256.
//
// Work decomposition: one work-group per 16 output columns (DPAS N), threads = NMAT x (K split). Each thread owns
// 16 columns x CPT Q4_K chunks (chunk = 64 K = 2 sub-blocks = 32 B of qs per column) or CPT Q6_K halves (128 K).

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include "ffi.h"

// This TU is an LGRF DLL source (256 GRF): export with the LGRF DLL's own macro, not the main DLL's LAIATH_API, and
// on Windows reach the main DLL's queue through its exported C accessor (the C++ get_queue() is not exported there;
// as sdp_q4m_fa_prefill_lgrf.cpp / esimd_qwen4moe_moe_pf_v1_lgrf.cpp).
#if defined(_WIN32)
  #define LAIATH_LGRF_API __declspec(dllexport)
extern "C" __declspec(dllimport) void* laiath_get_active_queue_ptr(void);
static sycl::queue& get_queue() {
    void* ptr = laiath_get_active_queue_ptr();
    if (!ptr) {
        std::fprintf(stderr, "[LAIATH-LGRF-DF2GEMV] FATAL: main DLL active queue is null (laiath_gpu_init not called)\n");
        std::abort();
    }
    return *reinterpret_cast<sycl::queue*>(ptr);
}
#else
  #define LAIATH_LGRF_API __attribute__((visibility("default")))
extern sycl::queue& get_queue();
#endif

namespace df2_gemv_dp {
using namespace sycl::ext::intel::esimd;
namespace xe = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using bf16 = sycl::ext::oneapi::bfloat16;

template <int B, int E, typename F> ESIMD_INLINE void sfor(F&& f) {
    if constexpr (B < E) {
        f(std::integral_constant<int, B>{});
        sfor<B + 1, E>(f);
    }
}

ESIMD_INLINE simd<float, 16> h16(const void* base, simd<uint32_t, 16> boff) {
    simd<uint16_t, 16> v = gather<uint16_t, 16>((const uint16_t*)base, boff);
    simd<sycl::half, 16> hv = v.template bit_cast_view<sycl::half>();
    return convert<float>(hv);
}
// N consecutive dwords per lane, result [dword v][lane].
template <int N>
ESIMD_INLINE simd<uint32_t, 16 * N> gN(const void* base, simd<uint32_t, 16> boff) {
    return xe::lsc_gather<uint32_t, N, xe::lsc_data_size::u32, xe::cache_hint::cached, xe::cache_hint::cached, 16,
                          uint32_t>((const uint32_t*)base, boff);
}
ESIMD_INLINE simd<float, 128> dp8(simd<uint32_t, 128> b, simd<uint16_t, 128> a) {
    simd<bf16, 256> bb = b.template bit_cast_view<bf16>();
    simd<bf16, 128> aa = a.template bit_cast_view<bf16>();
    return xmx::dpas<8, 8, float, bf16, bf16>(bb, aa);
}
ESIMD_INLINE simd<float, 128> dp8(simd<float, 128> c, simd<uint32_t, 128> b, simd<uint16_t, 128> a) {
    simd<bf16, 256> bb = b.template bit_cast_view<bf16>();
    simd<bf16, 128> aa = a.template bit_cast_view<bf16>();
    return xmx::dpas<8, 8, float, float, bf16, bf16>(c, bb, aa);
}
constexpr uint32_t ONES = 0x3F803F80u;                         // bf16 1.0 pair
constexpr uint32_t Q4C = 0x41804180u, Q4MSK = 0x00780078u;     // bf16 16 + q (q << 3 into the mantissa)
constexpr uint32_t Q6C = 0x42804280u;                          // bf16 64 + q (q << 1 into the mantissa)

// K-quant 6-bit scale / min of sub-block S from the 12 scale bytes (w0 = bytes 0..3, w1 = 4..7, w2 = 8..11).
template <int S> ESIMD_INLINE void kq_scale(simd<uint32_t, 16> w0, simd<uint32_t, 16> w1, simd<uint32_t, 16> w2,
                                            simd<float, 16>& sc, simd<float, 16>& mn) {
    if constexpr (S < 4) {
        sc = convert<float>((w0 >> (8 * S)) & 63u);
        mn = convert<float>((w1 >> (8 * S)) & 63u);
    } else {
        constexpr int J = S - 4;
        sc = convert<float>(((w2 >> (8 * J)) & 15u) | (((w0 >> (8 * J + 6)) & 3u) << 4));
        mn = convert<float>(((w2 >> (8 * J + 4)) & 15u) | (((w1 >> (8 * J + 6)) & 3u) << 4));
    }
}

// x rows [8][W] bf16 at column k0 (rows >= m read row m - 1).
template <int W>
ESIMD_INLINE simd<uint16_t, 8 * W> load_x(const uint16_t* x, int K, int k0, int m) {
    simd<uint16_t, 8 * W> xa;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int rr = r < m ? r : m - 1;
        xa.template select<W, 1>(r * W) = block_load<uint16_t, W>(x + (size_t)rr * K + k0, properties{alignment<16>});
    }
    return xa;
}

// x rows [8][W] at k0 via 2D block loads (W / 32 loads of [8 rows][32], rows >= m read as 0) when L2D, else
// per-row block loads (rows >= m read row m - 1). Either way rows >= m only feed DPAS rows that are never stored.
template <int W, bool L2D>
ESIMD_INLINE simd<uint16_t, 8 * W> load_xk(const uint16_t* x, int K, int k0, int m) {
    if constexpr (L2D) {
        simd<uint16_t, 8 * W> xa;
        auto xm = xa.template bit_cast_view<uint16_t, 8, W>();
        sfor<0, W / 32>([&](auto B) {
            constexpr int b = decltype(B)::value;
            simd<uint16_t, 256> t = xe::lsc_load_2d<uint16_t, 32, 8, 1, false, false, xe::cache_hint::cached,
                                                    xe::cache_hint::cached>(x, K * 2 - 1, m - 1, K * 2 - 1, k0 + 32 * b, 0);
            xm.template select<8, 1, 32, 1>(0, 32 * b) = t.template bit_cast_view<uint16_t, 8, 32>();
        });
        return xa;
    } else {
        return load_x<W>(x, K, k0, m);
    }
}
// [8 dwords][16 rows] of a row-major byte matrix (row pitch `pitch` bytes, `rows` rows) at dword column xd, row y.
template <bool L2D>
ESIMD_INLINE simd<uint32_t, 128> load_w8(const uint8_t* base, int pitch, int rows, int xd, int y) {
    if constexpr (L2D) {
        return xe::lsc_load_2d<uint32_t, 8, 16, 1, true, false, xe::cache_hint::cached, xe::cache_hint::cached>(
            (const uint32_t*)base, pitch - 1, rows - 1, pitch - 1, xd, y);
    } else {
        const simd<uint32_t, 16> lane(0, 1);
        return gN<8>(base, ((uint32_t)y + lane) * (uint32_t)pitch + (uint32_t)(xd * 4));
    }
}

// One Q4_K chunk (64 K): A operand (x rows, [evens | odds] per 32-group) + S (row sums) shared by NT 16-column
// tiles; per tile: acc[8 rows][16 cols] += W x.
struct Q4A { simd<uint16_t, 128> a0, a1, a2, a3; simd<float, 128> slo, shi; };
ESIMD_INLINE Q4A q4k_prep(simd<uint16_t, 512> xa) {
    Q4A p;
    auto xm = xa.template bit_cast_view<uint16_t, 8, 64>();
    p.a0 = xm.template select<8, 1, 16, 2>(0, 0);
    p.a1 = xm.template select<8, 1, 16, 2>(0, 1);
    p.a2 = xm.template select<8, 1, 16, 2>(0, 32);
    p.a3 = xm.template select<8, 1, 16, 2>(0, 33);
    const simd<uint32_t, 128> ones = ONES;
    p.slo = dp8(ones, p.a0);
    p.slo = dp8(p.slo, ones, p.a1);
    p.shi = dp8(ones, p.a2);
    p.shi = dp8(p.shi, ones, p.a3);
    return p;
}
template <typename ACC>
ESIMD_INLINE void q4k_tile(ACC acc, simd<uint32_t, 128> d, Q4A& p,
                           simd<float, 16> d0, simd<float, 16> k0, simd<float, 16> d1, simd<float, 16> k1) {
    simd<float, 128> clo = dp8(((d << 3) & Q4MSK) | Q4C, p.a0);
    clo = dp8(clo, ((d >> 5) & Q4MSK) | Q4C, p.a1);
    simd<float, 128> chi = dp8(((d >> 1) & Q4MSK) | Q4C, p.a2);
    chi = dp8(chi, ((d >> 9) & Q4MSK) | Q4C, p.a3);
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        simd<float, 16> a = acc.template select<16, 1>(r * 16);
        a = a + (simd<float, 16>(clo.template select<16, 1>(r * 16)) * d0 - k0 * simd<float, 16>(p.slo.template select<16, 1>(r * 16)));
        a = a + (simd<float, 16>(chi.template select<16, 1>(r * 16)) * d1 - k1 * simd<float, 16>(p.shi.template select<16, 1>(r * 16)));
        acc.template select<16, 1>(r * 16) = a;
    }
}

// Thread body: NT 16-column tiles (n0 + 16 t) x chunks [c0, c0 + CPT) of one Q4_K matrix. acc [tile][row][16].
template <int CPT, int NT, bool L2D>
ESIMD_INLINE simd<float, 128 * NT> q4k_thread(const sycl::half* dd, const sycl::half* dm, const uint8_t* sc, const uint8_t* qs,
                                              const uint16_t* x, int N, int K, int m, int n0, int c0) {
    const int nb = K >> 8;
    const simd<uint32_t, 16> lane(0, 1);
    constexpr int NBLK = (CPT + 3) / 4;   // blocks touched (CPT % 4 == 0 or 4 % CPT == 0, chunk-aligned)
    simd<uint32_t, 128> q[NT][CPT];
    simd<uint32_t, 48> w[NT][NBLK];
    simd<float, 16> df[NT][NBLK], mf[NT][NBLK];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const simd<uint32_t, 16> rowblk = ((uint32_t)(n0 + 16 * t) + lane) * (uint32_t)nb;
#pragma unroll
        for (int i = 0; i < CPT; ++i) {
            const int c = c0 + i;
            q[t][i] = load_w8<L2D>(qs, K / 2, N, c * 8, n0 + 16 * t);
        }
#pragma unroll
        for (int j = 0; j < NBLK; ++j) {
            const simd<uint32_t, 16> blk = rowblk + (uint32_t)((c0 >> 2) + j);
            w[t][j] = gN<3>(sc, blk * 12u);
            df[t][j] = h16(dd, blk * 2u);
            mf[t][j] = h16(dm, blk * 2u);
        }
    }
    simd<float, 128 * NT> acc = 0.0f;
    sfor<0, CPT>([&](auto I) {
        constexpr int i = decltype(I)::value;
        const int c = c0 + i;
        const int j = i / 4;
        Q4A p = q4k_prep(load_xk<64, L2D>(x, K, c * 64, m));
        // sub-block index within the block = 2 * (c & 3) (+1); CPT >= 4 => (c & 3) == i & 3 (compile time)
        const int cb = (CPT >= 4) ? (i & 3) : (c & 3);
        sfor<0, NT>([&](auto T) {
            constexpr int t = decltype(T)::value;
            const simd<uint32_t, 16> w0 = w[t][j].template select<16, 1>(0), w1 = w[t][j].template select<16, 1>(16),
                                     w2 = w[t][j].template select<16, 1>(32);
            simd<float, 16> s0, m0, s1, m1;
            switch (cb) {
                case 0: kq_scale<0>(w0, w1, w2, s0, m0); kq_scale<1>(w0, w1, w2, s1, m1); break;
                case 1: kq_scale<2>(w0, w1, w2, s0, m0); kq_scale<3>(w0, w1, w2, s1, m1); break;
                case 2: kq_scale<4>(w0, w1, w2, s0, m0); kq_scale<5>(w0, w1, w2, s1, m1); break;
                default: kq_scale<6>(w0, w1, w2, s0, m0); kq_scale<7>(w0, w1, w2, s1, m1); break;
            }
            const simd<float, 16> d0 = s0 * df[t][j], d1 = s1 * df[t][j];
            const simd<float, 16> k0 = d0 * 16.0f + m0 * mf[t][j], k1 = d1 * 16.0f + m1 * mf[t][j];
            q4k_tile(acc.template select<128, 1>(t * 128), q[t][i], p, d0, k0, d1, k1);
        });
    });
    return acc;
}

// Q6_K: one sub-block (16 K) B operand from 4 ql dwords (rows of qd starting at QO) and 4 qh dwords (rows of hd
// starting at HO); nibble shift SL (0 low / 4 high), qh shift SH (0, 2, 4, 6). B rows 0..3 = (4i, 4i+2), 4..7 = (4i+1, 4i+3).
template <int SL, int SH>
ESIMD_INLINE simd<uint32_t, 128> q6_b(simd<uint32_t, 64> qd, simd<uint32_t, 64> hd) {
    simd<uint32_t, 128> b;
    simd<uint32_t, 64> hev;
    if constexpr (SH <= 5) hev = (hd << (5 - SH)) & 0x00600060u; else hev = (hd >> (SH - 5)) & 0x00600060u;
    simd<uint32_t, 64> nev;
    if constexpr (SL == 0) nev = (qd << 1) & 0x001E001Eu; else nev = (qd >> (SL - 1)) & 0x001E001Eu;
    b.template select<64, 1>(0) = nev | hev | Q6C;
    b.template select<64, 1>(64) = ((qd >> (SL + 7)) & 0x001E001Eu) | ((hd >> (SH + 3)) & 0x00600060u) | Q6C;
    return b;
}

// Thread body: NT 16-column tiles x Q6_K halves [h0, h0 + HPT) (half = 128 K: ql 64 B, qh 32 B, 8 scales).
template <int HPT, int NT, bool L2D>
ESIMD_INLINE simd<float, 128 * NT> q6k_thread(const uint8_t* ql, const uint8_t* qh, const int8_t* sc, const sycl::half* dd,
                                              const uint16_t* x, int N, int K, int m, int n0, int h0) {
    const int nb = K >> 8;
    const simd<uint32_t, 16> lane(0, 1);
    constexpr int NBLK = (HPT + 1) / 2;
    simd<uint32_t, 256> qlv[NT][HPT];
    simd<uint32_t, 128> qhv[NT][HPT];
    simd<uint32_t, 64> sw[NT][NBLK];
    simd<float, 16> df[NT][NBLK];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const simd<uint32_t, 16> rowblk = ((uint32_t)(n0 + 16 * t) + lane) * (uint32_t)nb;
#pragma unroll
        for (int i = 0; i < HPT; ++i) {
            const int hh = h0 + i;
            const simd<uint32_t, 16> blk = rowblk + (uint32_t)(hh >> 1);
            qlv[t][i].template select<128, 1>(0) = load_w8<L2D>(ql, K / 2, N, hh * 16, n0 + 16 * t);
            qlv[t][i].template select<128, 1>(128) = load_w8<L2D>(ql, K / 2, N, hh * 16 + 8, n0 + 16 * t);
            qhv[t][i] = load_w8<L2D>(qh, K / 4, N, hh * 8, n0 + 16 * t);
        }
#pragma unroll
        for (int j = 0; j < NBLK; ++j) {
            const simd<uint32_t, 16> blk = rowblk + (uint32_t)((h0 >> 1) + j);
            sw[t][j] = gN<4>(sc, blk * 16u);
            df[t][j] = h16(dd, blk * 2u);
        }
    }
    simd<float, 128 * NT> acc = 0.0f;
    const simd<uint32_t, 128> ones = ONES;
    sfor<0, HPT>([&](auto I) {
        constexpr int i = decltype(I)::value;
        const int hh = h0 + i;
        const int j = i / 2;
        const int hb = (HPT >= 2) ? (i & 1) : (hh & 1);
        sfor<0, 4>([&](auto G) {           // group g: elements 32 g + l, l = 0..31
            constexpr int g = decltype(G)::value;
            constexpr int SL = (g >= 2) ? 4 : 0;
            constexpr int SH = 2 * g;
            constexpr int QO = (g & 1) ? 8 : 0;   // ql dword row offset (bytes 32 + l for g = 1, 3)
            simd<uint16_t, 256> xa = load_xk<32, L2D>(x, K, hh * 128 + 32 * g, m);
            auto xm = xa.template bit_cast_view<uint16_t, 8, 32>();
            sfor<0, 2>([&](auto S) {
                constexpr int s = decltype(S)::value;
                // A: elements 32 g + 16 s + [0,2,..,14 | 1,3,..,15]
                simd<uint16_t, 128> a;
                auto am = a.template bit_cast_view<uint16_t, 8, 16>();
                am.template select<8, 1, 8, 1>(0, 0) = xm.template select<8, 1, 8, 2>(0, 16 * s);
                am.template select<8, 1, 8, 1>(0, 8) = xm.template select<8, 1, 8, 2>(0, 16 * s + 1);
                simd<float, 128> sx = dp8(ones, a);
                constexpr int SI = 2 * g + s;   // scale index within the half (0..7)
                sfor<0, NT>([&](auto T) {
                    constexpr int t = decltype(T)::value;
                    const simd<uint32_t, 64> qd = qlv[t][i].template select<64, 1>((QO + 4 * s) * 16);
                    const simd<uint32_t, 64> hd = qhv[t][i].template select<64, 1>((4 * s) * 16);
                    simd<float, 128> c = dp8(q6_b<SL, SH>(qd, hd), a);
                    // scales of this half: bytes hb*8 .. hb*8+7 of the block's 16 = dwords 2 hb, 2 hb + 1
                    simd<int32_t, 16> wv = sw[t][j].template select<16, 1>((2 * hb + (SI >> 2)) * 16).template bit_cast_view<int32_t>();
                    simd<int32_t, 16> sci = (wv << (24 - 8 * (SI & 3))) >> 24;   // sign-extend byte
                    const simd<float, 16> ds = convert<float>(sci) * df[t][j];
                    const simd<float, 16> ks = ds * 96.0f;
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        simd<float, 16> av = acc.template select<16, 1>(t * 128 + r * 16);
                        av = av + (simd<float, 16>(c.template select<16, 1>(r * 16)) * ds - ks * simd<float, 16>(sx.template select<16, 1>(r * 16)));
                        acc.template select<16, 1>(t * 128 + r * 16) = av;
                    }
                });
            });
        });
    });
    return acc;
}

ESIMD_INLINE simd<uint16_t, 16> f32_to_bf16_rne(simd<float, 16> v) {
    simd<uint32_t, 16> bits = v.template bit_cast_view<uint32_t>();
    simd<uint32_t, 16> bias = ((bits >> 16) & 1u) + 0x7FFFu;
    simd<uint32_t, 16> rounded = (bits + bias) >> 16;
    return convert<uint16_t>(rounded);
}

struct Q4W { const sycl::half* d; const sycl::half* dm; const uint8_t* sc; const uint8_t* qs; };
struct Q6W { const uint8_t* ql; const uint8_t* qh; const int8_t* sc; const sycl::half* d; };

enum Epi { EPI_F32 = 0, EPI_SWIGLU = 1 };

// Work-group: NMAT x TPM threads (TPM = K split per matrix); NT 16-column tiles; fixed-order SLM reduce over the
// TPM partials; one thread per output (mat, tile, row) entry.
// IS6 = 1 => matrix 1 is Q6_K (Q4_K/Q6_K pair, e.g. k (Q4_K) + v (Q6_K)); IS6 = 2 => single Q6_K matrix.
// 32: in the LGRF DLL the kernel runs at 256 GRF = 4 threads / XVE = 32 threads / Xe-core; NTH 40 (fc K = 10240,
// CPT 4) HUNG the GPU on B70 (59, 12-22) instead of failing the launch.
constexpr int MAX_NTH = 32;
template <int NMAT, int CPT, int NT, int EPI, int IS6, bool L2D>
sycl::event launch(sycl::queue& q, Q4W w0, Q4W w1, Q6W v0, Q6W v1, const uint16_t* x, float* o0, float* o1,
                   uint16_t* ob, int N, int K, int m) {
    // units per matrix: Q4_K chunks (K / 64, CPT per thread) or Q6_K halves (K / 128, CPT / 2 per thread)
    const int TPM = (K / 64) / CPT;
    const int NTH = NMAT * TPM;
    const size_t ngrp = (size_t)(N / (16 * NT));
    return q.submit([&](sycl::handler& h) {
        auto body = [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            slm_init<MAX_NTH * NT * 8 * 64>();
            const int lid = (int)it.get_local_id(0);
            const int n0 = (int)it.get_group(0) * 16 * NT;
            const int mat = lid / TPM, kt = lid % TPM;
            simd<float, 128 * NT> acc;
            if constexpr (IS6 == 2) {
                acc = q6k_thread<CPT / 2, NT, L2D>(v0.ql, v0.qh, v0.sc, v0.d, x, N, K, m, n0, kt * (CPT / 2));
            } else if constexpr (IS6 == 1) {
                if (mat == 0) acc = q4k_thread<CPT, NT, L2D>(w0.d, w0.dm, w0.sc, w0.qs, x, N, K, m, n0, kt * CPT);
                else acc = q6k_thread<CPT / 2, NT, L2D>(v1.ql, v1.qh, v1.sc, v1.d, x, N, K, m, n0, kt * (CPT / 2));
            } else {
                const Q4W& w = (NMAT == 2 && mat == 1) ? w1 : w0;
                acc = q4k_thread<CPT, NT, L2D>(w.d, w.dm, w.sc, w.qs, x, N, K, m, n0, kt * CPT);
            }
            // SLM slot of (thread, tile t, row r) = (lid * NT + t) * 8 + r, 64 B each
#pragma unroll
            for (int e = 0; e < NT * 8; ++e)
                slm_block_store<float, 16>((uint32_t)((lid * NT * 8 + e) * 64), acc.template select<16, 1>(e * 16));
            barrier();
            if constexpr (EPI == EPI_SWIGLU) {
                for (int e = lid; e < NT * 8; e += NTH) {
                    const int t = e >> 3, r = e & 7;
                    if (r < m) {
                        simd<float, 16> g = slm_block_load<float, 16>((uint32_t)((0 * NT * 8 + e) * 64));
                        simd<float, 16> u = slm_block_load<float, 16>((uint32_t)((TPM * NT * 8 + e) * 64));
                        for (int k = 1; k < TPM; ++k) {
                            g = g + slm_block_load<float, 16>((uint32_t)((k * NT * 8 + e) * 64));
                            u = u + slm_block_load<float, 16>((uint32_t)(((TPM + k) * NT * 8 + e) * 64));
                        }
                        simd<float, 16> v = (g / (1.0f + exp(-g))) * u;
                        block_store<uint16_t, 16>(ob + (size_t)r * N + n0 + 16 * t, f32_to_bf16_rne(v));
                    }
                }
            } else {
                for (int f = lid; f < NMAT * NT * 8; f += NTH) {
                    const int mm = f / (NT * 8), e = f % (NT * 8), t = e >> 3, r = e & 7;
                    if (r < m) {
                        simd<float, 16> v = slm_block_load<float, 16>((uint32_t)(((mm * TPM) * NT * 8 + e) * 64));
                        for (int k = 1; k < TPM; ++k)
                            v = v + slm_block_load<float, 16>((uint32_t)(((mm * TPM + k) * NT * 8 + e) * 64));
                        block_store<float, 16>((mm ? o1 : o0) + (size_t)r * N + n0 + 16 * t, v);
                    }
                }
            }
        };
        if constexpr (NT >= 2) {   // NT = 2 keeps 2 x the weight tiles live: 256 GRF (128 GRF spills)
            sycl::ext::oneapi::experimental::properties props{sycl::ext::intel::experimental::grf_size<256>};
            h.parallel_for(sycl::nd_range<1>(ngrp * NTH, NTH), props, body);
        } else {
            h.parallel_for(sycl::nd_range<1>(ngrp * NTH, NTH), body);
        }
    });
}

inline bool shape_ok(int N, int K, int m) {
    return m >= 1 && m <= 8 && N >= 16 && (N % 16) == 0 && K >= 256 && (K % 256) == 0;
}

static int env_int(const char* name) {
    const char* s = std::getenv(name);
    return s ? std::atoi(s) : 0;
}

template <int NMAT, int EPI, int IS6>
int run(Q4W w0, Q4W w1, Q6W v0, Q6W v1, const uint16_t* x, float* o0, float* o1, uint16_t* ob, int N, int K, int m) {
    if (!shape_ok(N, K, m)) return -1;
    auto& q = get_queue();
    static const int ecpt = env_int("LAIATH_DF2_GEMV_DP_CPT"), ent = env_int("LAIATH_DF2_GEMV_DP_NT");
    static const int el2d = env_int("LAIATH_DF2_GEMV_DP_L2D");   // 0 default (on when aligned), -1 forces gathers
    auto a64 = [](const void* p) { return ((uintptr_t)p & 63u) == 0; };
    bool l2d = el2d >= 0 && a64(x) && a64(w0.qs) && a64(w1.qs) && a64(v0.ql) && a64(v0.qh) && a64(v1.ql) && a64(v1.qh);
    int cpt = ecpt, nt = ent;
    if (cpt != 2 && cpt != 4 && cpt != 8) cpt = (NMAT * (K / 64) / 4 <= MAX_NTH) ? 4 : 8;
    // default NT 1. (12-22, B70 59 GPU0 + local card 2, LGRF 256-GRF build: gate/up+swiglu NT 1 28.9 / 29.8 us vs NT 2
    // 37.9 / 34.6 us; the old NT 2 default came from a 128-GRF build.)
    if (nt != 1 && nt != 2) nt = 1;
    if (N % (16 * nt) != 0) nt = 1;
    if ((K / 64) % cpt != 0 || NMAT * (K / 64 / cpt) > MAX_NTH) return -2;
    try {
#define DF2_L(C, T) (l2d ? launch<NMAT, C, T, EPI, IS6, true>(q, w0, w1, v0, v1, x, o0, o1, ob, N, K, m) \
                         : launch<NMAT, C, T, EPI, IS6, false>(q, w0, w1, v0, v1, x, o0, o1, ob, N, K, m))
        if (nt == 1) {
            switch (cpt) { case 2: DF2_L(2, 1); break; case 4: DF2_L(4, 1); break; default: DF2_L(8, 1); break; }
        } else {
            switch (cpt) { case 2: DF2_L(2, 2); break; case 4: DF2_L(4, 2); break; default: DF2_L(8, 2); break; }
        }
#undef DF2_L
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] df2_gemv_dp error: %s\n", e.what());
        return -3;
    }
    return 0;
}

} // namespace df2_gemv_dp

using namespace df2_gemv_dp;
#define DF2_H(p) ((const sycl::half*)(p))

extern "C" LAIATH_LGRF_API int laiath_df2_gemv_q4k_dp_m(const void* d, const void* dmin, const uint8_t* sc, const uint8_t* qs,
                                                     const uint16_t* x, float* out, int N, int K, int m) {
    Q4W w{DF2_H(d), DF2_H(dmin), sc, qs};
    return run<1, EPI_F32, 0>(w, w, Q6W{}, Q6W{}, x, out, out, nullptr, N, K, m);
}

extern "C" LAIATH_LGRF_API int laiath_df2_gemv_q6k_dp_m(const uint8_t* ql, const uint8_t* qh, const void* sc, const void* d,
                                                     const uint16_t* x, float* out, int N, int K, int m) {
    Q6W v{ql, qh, (const int8_t*)sc, DF2_H(d)};
    return run<1, EPI_F32, 2>(Q4W{}, Q4W{}, v, v, x, out, out, nullptr, N, K, m);
}

// Two Q4_K matrices of the same shape sharing the input (e.g. k / v, gate / up), f32 outputs.
extern "C" LAIATH_LGRF_API int laiath_df2_gemv_q4k_pair_dp_m(const void* ad, const void* admin, const uint8_t* asc, const uint8_t* aqs,
                                                          const void* bd, const void* bdmin, const uint8_t* bsc, const uint8_t* bqs,
                                                          const uint16_t* x, float* oa, float* ob, int N, int K, int m) {
    Q4W a{DF2_H(ad), DF2_H(admin), asc, aqs}, b{DF2_H(bd), DF2_H(bdmin), bsc, bqs};
    return run<2, EPI_F32, 0>(a, b, Q6W{}, Q6W{}, x, oa, ob, nullptr, N, K, m);
}

// Q4_K (a) + Q6_K (b) of the same shape sharing the input, f32 outputs.
extern "C" LAIATH_LGRF_API int laiath_df2_gemv_q4k_q6k_pair_dp_m(const void* ad, const void* admin, const uint8_t* asc, const uint8_t* aqs,
                                                              const uint8_t* bql, const uint8_t* bqh, const void* bsc, const void* bd,
                                                              const uint16_t* x, float* oa, float* ob, int N, int K, int m) {
    Q4W a{DF2_H(ad), DF2_H(admin), asc, aqs};
    Q6W b{bql, bqh, (const int8_t*)bsc, DF2_H(bd)};
    return run<2, EPI_F32, 1>(a, Q4W{}, Q6W{}, b, x, oa, ob, nullptr, N, K, m);
}

// gate / up Q4_K pair with the swiglu epilogue: out_bf16[r][n] = bf16_rne(silu(g) * u) (the same f32 formula and
// rounding as laiath_esimd_swiglu_bf16_out).
extern "C" LAIATH_LGRF_API int laiath_df2_gemv_q4k_swiglu_dp_m(const void* gd, const void* gdmin, const uint8_t* gsc, const uint8_t* gqs,
                                                            const void* ud, const void* udmin, const uint8_t* usc, const uint8_t* uqs,
                                                            const uint16_t* x, uint16_t* out_bf16, int N, int K, int m) {
    Q4W g{DF2_H(gd), DF2_H(gdmin), gsc, gqs}, u{DF2_H(ud), DF2_H(udmin), usc, uqs};
    return run<2, EPI_SWIGLU, 0>(g, u, Q6W{}, Q6W{}, x, nullptr, nullptr, out_bf16, N, K, m);
}

// ---------------------------------------------------------------------------------------------------------------
// q4m_dec G4 (12-23): job-table launch = several df2_gemv_dp launches that share x [m][K] fused into ONE launch
// (intel-esimd-fuse "same input, several weights"; launch-count cut for the launch-bound drafter). Each job is a
// range of work-groups; every work-group runs exactly the per-thread body (q4k_thread / q6k_thread, CPT 4, NT 1, L2D)
// and the fixed-order SLM reduce of the 2-matrix launch above, so every output column is bit-identical to the
// unfused launches (which pick CPT 4, NT 1, L2D for these shapes; the host checks that before using this).
// Job kinds: a pair job = two matrices of the same shape (mat 0 / mat 1 = k / v), a split job = one matrix whose
// 32 columns per work-group are split as two 16-column halves (mat 0 = n0, mat 1 = n0 + 16) so a single matrix
// runs at the 2 x TPM work-group size of the pair jobs.
// ---------------------------------------------------------------------------------------------------------------
namespace df2_gemv_dp {
constexpr int JT_MAX = 8;
struct JtMat { const void* p0; const void* p1; const void* p2; const void* p3; float* out; int is6; int coloff; };
struct JtJob { JtMat m[2]; int N; int g0; int gstride; };
struct JtTable { JtJob j[JT_MAX]; int njobs; };

// NT 2 (each thread 2 adjacent 16-column tiles; per column the same instructions as NT 1 -> same bits) keeps the
// thread count at 2 x TPM x (columns / 32) per matrix pair: the 5-layer ingest = 640 threads = one wave of the
// 1024 thread slots at 256 GRF (NT 1 = 1280 threads = 2 waves, measured 14.5 us vs ~6 us for one pair launch).
template <int CPT, int NT>
sycl::event launch_jt(sycl::queue& q, const JtTable tb, const uint16_t* x, int K, int m, int ngrp) {
    const int TPM = (K / 64) / CPT;
    const int NTH = 2 * TPM;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t)ngrp * NTH, NTH), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            slm_init<MAX_NTH * NT * 8 * 64>();
            const int lid = (int)it.get_local_id(0);
            const int g = (int)it.get_group(0);
            // job / matrix fields picked with compile-time indices only (no dynamic indexing of the argument
            // struct -> no private-memory copy of the table)
            JtMat ma = tb.j[0].m[0], mb = tb.j[0].m[1];
            int jN = tb.j[0].N, jg0 = tb.j[0].g0, jgs = tb.j[0].gstride;
#pragma unroll
            for (int k = 1; k < JT_MAX; ++k)
                if (k < tb.njobs && g >= tb.j[k].g0) {
                    ma = tb.j[k].m[0]; mb = tb.j[k].m[1]; jN = tb.j[k].N; jg0 = tb.j[k].g0; jgs = tb.j[k].gstride;
                }
            const int mat = lid / TPM, kt = lid % TPM;
            const JtMat mm = mat ? mb : ma;
            const int n0 = (g - jg0) * 16 * NT * jgs + mm.coloff;
            simd<float, 128 * NT> acc;
            if (mm.is6) {
                acc = q6k_thread<CPT / 2, NT, true>((const uint8_t*)mm.p0, (const uint8_t*)mm.p1, (const int8_t*)mm.p2,
                                                    (const sycl::half*)mm.p3, x, jN, K, m, n0, kt * (CPT / 2));
            } else {
                acc = q4k_thread<CPT, NT, true>((const sycl::half*)mm.p0, (const sycl::half*)mm.p1, (const uint8_t*)mm.p2,
                                                (const uint8_t*)mm.p3, x, jN, K, m, n0, kt * CPT);
            }
            // SLM slot of (thread, tile t, row r) = (lid * NT + t) * 8 + r, 64 B each (as launch())
#pragma unroll
            for (int e = 0; e < NT * 8; ++e)
                slm_block_store<float, 16>((uint32_t)((lid * NT * 8 + e) * 64), acc.template select<16, 1>(e * 16));
            barrier();
            for (int f = lid; f < 2 * NT * 8; f += NTH) {
                const int ms = f / (NT * 8), e = f % (NT * 8), t = e >> 3, r = e & 7;
                if (r < m) {
                    simd<float, 16> v = slm_block_load<float, 16>((uint32_t)(((ms * TPM) * NT * 8 + e) * 64));
                    for (int k = 1; k < TPM; ++k)
                        v = v + slm_block_load<float, 16>((uint32_t)(((ms * TPM + k) * NT * 8 + e) * 64));
                    const JtMat& mo = ms ? mb : ma;
                    const int nn = (g - jg0) * 16 * NT * jgs + mo.coloff + 16 * t;
                    block_store<float, 16>(mo.out + (size_t)r * jN + nn, v);
                }
            }
        });
    });
}
} // namespace df2_gemv_dp

// Job-table entry (C ABI). kind 0 = pair (a: Q4_K, b: Q4_K or Q6_K by b_is6), kind 1 = split single matrix (a only,
// Q4_K or Q6_K by a_is6; b ignored). Q4_K pointers: d, dmin, scales, qs; Q6_K: ql, qh, scales, d. N = rows of the
// matrix (= output row stride).
struct LaiathDf2JtJob {
    int kind; int a_is6; int b_is6; int N;
    const void* a[4]; const void* b[4];
    float* oa; float* ob;
};

// All jobs share x bf16 [m][K]. Returns 0 on success, < 0 when unsupported (caller runs the per-job launches).
extern "C" LAIATH_LGRF_API int laiath_df2_gemv_jt_dp_m(const LaiathDf2JtJob* jobs, int njobs, const uint16_t* x, int K, int m) {
    using namespace df2_gemv_dp;
    if (njobs <= 0 || njobs > JT_MAX) return -1;
    if (m < 1 || m > 8 || K < 256 || (K % 256) != 0) return -1;
    // the unfused launches pick CPT 4 / NT 1 for 2-matrix launches when 2 * (K / 64) / 4 <= MAX_NTH (and for the
    // 1-matrix launch when (K / 64) / 4 <= MAX_NTH, implied); env overrides would change that -> decline.
    if (2 * (K / 64) / 4 > MAX_NTH || env_int("LAIATH_DF2_GEMV_DP_CPT") != 0 || env_int("LAIATH_DF2_GEMV_DP_NT") != 0
        || env_int("LAIATH_DF2_GEMV_DP_L2D") < 0) return -2;
    auto a64 = [](const void* p) { return ((uintptr_t)p & 63u) == 0; };
    if (!a64(x)) return -2;
    // NT: 1 = measured in e2e (snap_g4a, 12-23); 2 = LAIATH_G4_JT_NT=2 (one wave for the 5-layer ingest; built, NOT yet
    // ULT-verified bitwise / timed -> do not enable before df2_g4_fuse_ult passes with it).
    static const int NTJ = env_int("LAIATH_G4_JT_NT") == 2 ? 2 : 1;
    JtTable tb{};
    int g = 0;
    for (int i = 0; i < njobs; ++i) {
        const LaiathDf2JtJob& s = jobs[i];
        const int per = (s.kind == 1 ? 32 : 16) * NTJ;
        if (s.N < per || (s.N % per) != 0) return -1;
        JtJob& d = tb.j[i];
        d.N = s.N; d.g0 = g; d.gstride = s.kind == 1 ? 2 : 1;
        for (int mt = 0; mt < 2; ++mt) {
            const bool single = s.kind == 1;
            const void* const* p = (mt == 0 || single) ? s.a : s.b;
            const int is6 = (mt == 0 || single) ? s.a_is6 : s.b_is6;
            // L2D surfaces: qs (Q4_K) / ql + qh (Q6_K) must be 64 B aligned, as in run()
            if (is6 ? !(a64(p[0]) && a64(p[1])) : !a64(p[3])) return -2;
            d.m[mt] = JtMat{p[0], p[1], p[2], p[3], (single || mt == 0) ? s.oa : s.ob, is6, single ? 16 * NTJ * mt : 0};
        }
        g += s.N / per;
    }
    tb.njobs = njobs;
    try {
        if (NTJ == 2) launch_jt<4, 2>(get_queue(), tb, x, K, m, g);
        else launch_jt<4, 1>(get_queue(), tb, x, K, m, g);
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] df2_gemv_jt error: %s\n", e.what());
        return -3;
    }
    return 0;
}
