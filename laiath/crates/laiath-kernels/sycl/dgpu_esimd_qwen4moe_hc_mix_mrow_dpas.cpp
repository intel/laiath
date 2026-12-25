// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// laiath_qwen4moe_hc_mix_mrow_dpas_q8_dgpu (df2-hc-opt, task "DFlash2/MTP verify kernel re-optimisation on B70"): qwen4moe
// hyper-connection mix steps A-E over m = 2..20 rows (the DFlash2 / MTP verify chunk) with XMX (bf16 x bf16 -> f32), one
// persistent launch per group of <= 8 rows (m = 8: one launch; the `_dgpu` m-row kernel needs two). Same signature and
// argument contract as laiath_qwen4moe_hc_mix_mrow_q8_dgpu (dgpu_esimd_qwen4moe_hc_mix_mrow.cpp, left unchanged as the
// fallback / A-B base); the caller-provided `scratch` is not used (a module-owned device scratch holds the cross-WG
// partials, written and read only inside one launch; launches are ordered by the in-order queue).
//
// Numeric contract (relaxed verify contract §3.2: tolerance vs the m = 1 AR kernel, row r independent of m and of the
// other rows, run-to-run deterministic):
//   - xn = bf16_rne(rn * rinv * gamma) and lo = bf16_rne(silu(. / 4)) as the AR kernel; the Q8_0 weights enter the DPAS
//     as their exact int8 values (exact in bf16) and the fp16 block scale multiplies the f32 DPAS result of that block
//     (s * sum(q * x) instead of sum(bf16_rne(q * s) * x)): closer to the exact Q8_0 product than the AR kernel's
//     bf16-rounded weights (measured vs an f64 oracle: mixed 4.1e-4 vs AR 5.9e-3 rel-to-max), so mixed differs from the
//     AR kernel by up to ~1.2e-2 rel-to-max; res is bit-identical (same expressions), inj_out ~1e-6 (f32, own order).
//   - every row is one DPAS lane (repeat count fixed at 8 for every m) or one thread's own vector, every reduction is a
//     fixed order: row r's bits do not depend on m, on which group it lands in, or on the other rows' contents.
//
// Grid: NWG = 32 work-groups x T = 32 threads (one WG per Xe core; residency checked once, -5 if not co-resident),
// one grid barrier (partials published with atomic stores, arrival counter, bounded atomic-load poll -> NaN mixed on
// timeout; scratch + counter rotate over NSLOT slots, one per launch).
// Phase 1 (WG w: stream s = w / 8, o-block og = w % 8 -> W_down rows 32 og .. 32 og + 31 over the 2048 k of stream s;
//   thread t owns k = 64 t .. 64 t + 63 of the stream): activation loads first, then W_down (two transposed 2D loads
//   [8 dw][32 rows]); rn = res + bo * wv, per-thread sum of squares -> SLM -> rinv (fixed order); A tiles = bf16 xn
//   (rows = tokens, pair order x0 x2 x1 x3 matching the VNNI pairs (byte 0, byte 2) / (byte 1, byte 3)); 8 DPAS ->
//   per-block scale -> SLM -> fixed-order sum over the 32 threads -> P[s][tok][o] (scratch); inject: threads
//   4 og .. 4 og + 3 dot the unrounded xn with bf16_rne(q * s) W_inject (f32, as the AR kernel) -> per-WG partials.
//   The W_up prefetch (L1 + L3) is issued once a thread's W_down bytes are consumed.
// Phase 2 (WG w: hidden columns 64 w .. 64 w + 63 of the 4 streams; thread (jb = t / 8, kq = t % 8)): lo -> SLM A tiles;
//   W_up rows (s, 16 j) x 32 k (one Q8 block) via transposed 2D loads -> 8 DPAS -> scale -> SLM -> thread (jb, tok)
//   sums the 8 k parts (fixed order), sigmoid, collapse (s = 0..3 in order) -> mixed; res written (own columns).
// Returns 0; -4 bad args (no launch, same checks as the `_dgpu` kernel); -5 grid not co-resident or W_down / W_up q not
// 64 B aligned (no launch: the caller falls back to the `_dgpu` kernel); -1/-2/-3 SYCL / std / foreign exception.

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <limits>
#include <mutex>
#include "ffi.h"

extern sycl::queue& get_queue();



namespace q4m_hc_mrow_dpas_dgpu {
using namespace sycl::ext::intel::esimd;
namespace xesimd = sycl::ext::intel::experimental::esimd;
using CH = xesimd::cache_hint;
namespace xmx = sycl::ext::intel::esimd::xmx;
using bf16 = sycl::ext::oneapi::bfloat16;

enum Mode : int { NORM_ONLY = 0, COMBINE = 1, INIT = 2 };
constexpr int HC = 4, HIDDEN = 2048, LR = 256, WIDE = HC * HIDDEN;
constexpr int NWG = 32, T = 32, MT = 8;
constexpr int DROW = WIDE / 32, UROW = LR / 32;
// global scratch (floats)
constexpr int G_P = 0;                       // [4 s][8 tok][256 o]
constexpr int G_RINV = G_P + HC * MT * LR;   // [4 s][8 tok]
constexpr int G_INJ = G_RINV + HC * MT;      // [32 w][8 tok][4]
constexpr int G_TS = G_INJ + NWG * MT * HC;     // [32 w][8] u64 timestamps (Q4M_HC_DPAS_TS)
constexpr int G_TOTAL = G_TS + NWG * 16;
// SLM (bytes)
constexpr int S_SS = 0;                      // [32 t][8 tok] f32
constexpr int S_INJ = S_SS + T * MT * 4;     // [4][8 tok][4] f32
constexpr int S_DP = 2048;                   // [32 t][2 n][8 tok][16] f32 (phase 1) / S_UP [4 jb][8 kq][4 s][8 tok][16] f32
constexpr int S_UP = 2048;
constexpr int S_LO = S_UP + 4 * 8 * 4 * MT * 16 * 4;  // [16 u][8 tok][16] bf16
constexpr int S_FLAG = S_LO + 16 * MT * 16 * 2;  // u32 grid-barrier ok flag (lid 0 -> WG)
constexpr int S_TOTAL = S_FLAG + 16;
static_assert(S_DP + T * 2 * MT * 16 * 4 <= S_LO, "slm");

#ifndef Q4M_HC_DPAS_PF
#define Q4M_HC_DPAS_PF 1
#endif
#ifndef Q4M_HC_DPAS_B0
#define Q4M_HC_DPAS_B0 0
#endif
#ifndef Q4M_HC_DPAS_TS
#define Q4M_HC_DPAS_TS 0
#endif
#if Q4M_HC_DPAS_TS
#define TS(i) if (t == 0) tsv[i] = rdtsc();
#else
#define TS(i)
#endif

template <int N>
ESIMD_INLINE simd<float, N> h2f(simd<uint16_t, N> d) {
    simd<sycl::half, N> h = d.template bit_cast_view<sycl::half>();
    return convert<float>(h);
}
template <int N>
ESIMD_INLINE simd<float, N> bf16_rne(simd<float, N> v) {
    simd<uint32_t, N> u = v.template bit_cast_view<uint32_t>();
    simd<uint32_t, N> lsb = (u >> 16) & 1;
    u = (u + 0x7FFFu + lsb) & 0xFFFF0000u;
    return u.template bit_cast_view<float>();
}
// pair order x0 x2 x1 x3 inside every group of 4 (matches the VNNI pairs (byte 0, byte 2), (byte 1, byte 3))
template <int N>
ESIMD_INLINE simd<uint16_t, N> perm4(simd<uint16_t, N> x) {
    simd<uint16_t, N> p;
    p.template select<N / 4, 4>(0) = x.template select<N / 4, 4>(0);
    p.template select<N / 4, 4>(1) = x.template select<N / 4, 4>(2);
    p.template select<N / 4, 4>(2) = x.template select<N / 4, 4>(1);
    p.template select<N / 4, 4>(3) = x.template select<N / 4, 4>(3);
    return p;
}
// raw-q B tile (q exact in bf16; the Q8 block scale is applied to the DPAS result)
template <int LANES>
ESIMD_INLINE simd<bf16, 256> btile_raw(simd<uint32_t, 8 * LANES>& w, int kq0, int l0) {
    simd<uint16_t, 256> b;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        simd<uint32_t, 16> d = w.template select<16, 1>((kq0 + k) * LANES + l0);
        simd<int16_t, 32> h = d.template bit_cast_view<int16_t>();
        simd<int16_t, 32> sh = h << 8;
        simd<int16_t, 32> lo = sh >> 8;
        simd<int16_t, 32> hi = h >> 8;
        simd<float, 32> flo = convert<float>(lo);
        simd<float, 32> fhi = convert<float>(hi);
        b.template select<32, 1>((2 * k) * 32) = flo.template bit_cast_view<uint16_t>().template select<32, 2>(1);
        b.template select<32, 1>((2 * k + 1) * 32) = fhi.template bit_cast_view<uint16_t>().template select<32, 2>(1);
    }
    return b.template bit_cast_view<bf16>();
}
// cross-WG publish: N floats as atomic stores (ordered with the arrival RMW, see the grid barrier)
template <int N>
ESIMD_INLINE void publish(float* p, simd<float, N> v) {
    simd<uint32_t, N> off(0, 4);
    atomic_update<atomic_op::store, uint32_t, N>((uint32_t*)p, off, v.template bit_cast_view<uint32_t>().read(), simd_mask<N>(1));
}
template <int N>
ESIMD_INLINE simd<uint16_t, N> cvbf(simd<float, N> v) {
    simd<bf16, N> b = convert<bf16>(v);  // hardware RNE
    return b.template bit_cast_view<uint16_t>();
}
ESIMD_INLINE void body(int t, int w, int mode, int m, float* res, const float* bo, const float* ip, const float* gamma,
                       const uint16_t* wid, const int8_t* wiq, const uint16_t* wdd, const int8_t* wdq, const uint16_t* wud,
                       const int8_t* wuq, float* mixed, float* inj_out, float eps, float* gs, uint64_t* cnt, bool has_inj) {
    simd<uint64_t, 8> tsv = 0;
    TS(0)
    const int s = w >> 3, og = w & 7;
    const int k0 = s * HIDDEN + 64 * t;  // first k of this thread (phase 1), in the 8192-wide row
    // ---- activation loads first (critical path), then the weight stream
    simd<float, 64> xr[MT], br[MT];
#pragma unroll
    for (int r = 0; r < MT; ++r) {
        if (r < m) {
            if (mode != NORM_ONLY) br[r] = block_load<float, 64>(bo + (size_t)r * HIDDEN + 64 * t);
            if (mode != INIT) xr[r] = block_load<float, 64>(res + (size_t)r * WIDE + k0);
        }
    }
    simd<float, MT> ipv = 0.0f;
    if (mode == COMBINE) {
        simd<uint32_t, MT> r(0, 1);
        simd_mask<MT> mk = r < (uint32_t)m;
        ipv = gather<float, MT>(ip, (r * HC + (uint32_t)s) * 4u, mk);
    }
    simd<float, 64> gm = block_load<float, 64>(gamma + k0);
    // W_inject (cold, 4 of 32 threads per WG) issued with the activations, not after the rinv barrier
    const bool inj_t = has_inj && (t >> 2) == og;
    simd<int8_t, 64> wiqv[HC];
    simd<uint16_t, 2 * HC> wis;
    if (inj_t) {
#pragma unroll
        for (int s2 = 0; s2 < HC; ++s2) {
            wiqv[s2] = block_load<int8_t, 64>(wiq + (size_t)s2 * WIDE + k0, properties{alignment<16>});
            wis.template select<2, 1>(2 * s2) = block_load<uint16_t, 2>(wid + (size_t)s2 * DROW + k0 / 32, properties{alignment<4>});
        }
    }
#if Q4M_HC_DPAS_B0
    barrier();  // every thread's activation requests enter the per-core queue before any W_down request
#endif
    // ---- W_down: rows 32 og .. +31, k0 .. k0 + 63: two transposed loads [8 dw][32 rows]
    simd<uint32_t, 256> wd0 = xesimd::lsc_load_2d<uint32_t, 8, 32, 1, true, false, CH::uncached, CH::cached>(
        (const uint32_t*)wdq, WIDE - 1, LR - 1, WIDE - 1, k0 / 4, 32 * og);
    simd<uint32_t, 256> wd1 = xesimd::lsc_load_2d<uint32_t, 8, 32, 1, true, false, CH::uncached, CH::cached>(
        (const uint32_t*)wdq, WIDE - 1, LR - 1, WIDE - 1, k0 / 4 + 8, 32 * og);
    simd<uint32_t, 32> dsc;
    {
        simd<uint32_t, 32> row(0, 1);
        simd<uint32_t, 32> off = (row + (uint32_t)(32 * og)) * (uint32_t)(DROW * 2) + (uint32_t)(k0 / 32 * 2);
        dsc = gather<uint32_t, 32>((const uint32_t*)wdd, off);
    }
    // phase-2 roles
    const int jb = t >> 3, kq = t & 7;
    const int j0 = 64 * w + 16 * jb;
#if Q4M_HC_DPAS_PF == 3
#pragma unroll
    for (int s2 = 0; s2 < HC; ++s2) {
        xesimd::lsc_prefetch_2d<uint32_t, 8, 16, 1, CH::cached, CH::cached>(
            (const uint32_t*)wuq, LR - 1, WIDE - 1, LR - 1, 8 * kq, s2 * HIDDEN + j0);
        if (kq == 0) xesimd::lsc_prefetch<uint32_t, 64, xesimd::lsc_data_size::default_size, CH::cached, CH::cached>((const uint32_t*)(wud + (size_t)(s2 * HIDDEN + j0) * UROW));
    }
#endif
    simd<float, MT> wvs = 1.0f;
    if (mode == COMBINE) wvs = 2.0f / (1.0f + exp(-ipv * 0.25f));
    // ---- rn (own 64 k, all rows), sum of squares
    simd<float, 64> rn[MT];
    simd<float, MT> ssp = 0.0f;
#pragma unroll
    for (int r = 0; r < MT; ++r) {
        rn[r] = 0.0f;
        if (r < m) {
            if (mode == INIT) {
                rn[r] = br[r];
            } else {
                simd<float, 64> x = xr[r];
                if (mode == COMBINE) x += br[r] * float(wvs[r]);
                rn[r] = x;
            }
            simd<float, 64> q = rn[r] * rn[r];
            simd<float, 16> a = q.template select<16, 1>(0);
            a += q.template select<16, 1>(16);
            a += q.template select<16, 1>(32);
            a += q.template select<16, 1>(48);
            ssp[r] = reduce<float>(a, std::plus<>());
        }
    }
    TS(1)
    slm_block_store<float, MT>(S_SS + t * MT * 4, ssp);
    barrier();
    // all 32 partials in one go (4 independent SLM block loads), then the same fixed-order sum (i = 0..31)
    simd<float, T * MT> ssa;
#pragma unroll
    for (int i = 0; i < T * MT / 64; ++i) ssa.template select<64, 1>(64 * i) = slm_block_load<float, 64>(S_SS + i * 256);
    simd<float, MT> tot = ssa.template select<MT, 1>(0);
#pragma unroll
    for (int i = 1; i < T; ++i) tot += ssa.template select<MT, 1>(i * MT);
    simd<float, MT> rinv = 1.0f / sqrt(tot * (1.0f / (float)HIDDEN) + eps);

    // ---- A tiles (4 k-steps) and inject partials
    simd<uint16_t, 128> at[4];
    simd<float, MT * HC> ipart = 0.0f;
    simd<float, 64> dk[HC];
    if (inj_t) {
#pragma unroll
        for (int s2 = 0; s2 < HC; ++s2) {
            simd<float, 2> sc = h2f<2>(wis.template select<2, 1>(2 * s2));
            simd<float, 64> scv = sc.template replicate_vs_w_hs<2, 1, 32, 0>(0);
            dk[s2] = bf16_rne<64>(convert<float>(wiqv[s2]) * scv);
        }
    }
#pragma unroll
    for (int r = 0; r < MT; ++r) {
        simd<float, 64> xn = rn[r] * float(rinv[r]) * gm;
        simd<uint16_t, 64> xp = perm4<64>(cvbf<64>(xn));
#pragma unroll
        for (int u = 0; u < 4; ++u) at[u].template select<16, 1>(r * 16) = xp.template select<16, 1>(16 * u);
        if (inj_t && r < m) {
#pragma unroll
            for (int s2 = 0; s2 < HC; ++s2) {
                simd<float, 64> p = xn * dk[s2];
                simd<float, 16> a = p.template select<16, 1>(0);
                a += p.template select<16, 1>(16);
                a += p.template select<16, 1>(32);
                a += p.template select<16, 1>(48);
                ipart[r * HC + s2] = reduce<float>(a, std::plus<>());
            }
        }
    }
    if (inj_t) slm_block_store<float, MT * HC>(S_INJ + (t & 3) * MT * HC * 4, ipart);

    // ---- W_down DPAS: 2 n-groups x 4 k-steps
    simd<float, 128> c0 = 0.0f, c1 = 0.0f;
    {
        simd<float, 32> sA = h2f<32>(dsc.template bit_cast_view<uint16_t>().template select<32, 2>(0));  // block of wd0
        simd<float, 32> sB = h2f<32>(dsc.template bit_cast_view<uint16_t>().template select<32, 2>(1));  // block of wd1
        simd<float, 128> c0b = 0.0f, c1b = 0.0f;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            simd<uint32_t, 256>& wsrc = u < 2 ? wd0 : wd1;
            const int kqo = (u & 1) * 4;
            simd<bf16, 128> a = at[u].template bit_cast_view<bf16>();
            simd<bf16, 256> b0 = btile_raw<32>(wsrc, kqo, 0);
            simd<bf16, 256> b1 = btile_raw<32>(wsrc, kqo, 16);
            if (u < 2) {
                c0 = xmx::dpas<8, 8, float, float, bf16, bf16>(c0, b0, a);
                c1 = xmx::dpas<8, 8, float, float, bf16, bf16>(c1, b1, a);
            } else {
                c0b = xmx::dpas<8, 8, float, float, bf16, bf16>(c0b, b0, a);
                c1b = xmx::dpas<8, 8, float, float, bf16, bf16>(c1b, b1, a);
            }
        }
        simd<float, 16> sA0 = sA.template select<16, 1>(0), sA1 = sA.template select<16, 1>(16);
        simd<float, 16> sB0 = sB.template select<16, 1>(0), sB1 = sB.template select<16, 1>(16);
        c0 = c0 * sA0.template replicate<8>() + c0b * sB0.template replicate<8>();
        c1 = c1 * sA1.template replicate<8>() + c1b * sB1.template replicate<8>();
    }
    TS(2)
#if Q4M_HC_DPAS_PF == 1
#pragma unroll
    for (int s2 = 0; s2 < HC; ++s2) {
        xesimd::lsc_prefetch_2d<uint32_t, 8, 16, 1, CH::cached, CH::cached>(
            (const uint32_t*)wuq, LR - 1, WIDE - 1, LR - 1, 8 * kq, s2 * HIDDEN + j0);
        if (kq == 0) xesimd::lsc_prefetch<uint32_t, 64, xesimd::lsc_data_size::default_size, CH::cached, CH::cached>((const uint32_t*)(wud + (size_t)(s2 * HIDDEN + j0) * UROW));
    }
#endif
    slm_block_store<float, 128>(S_DP + (t * 2 + 0) * 512, c0);
    slm_block_store<float, 128>(S_DP + (t * 2 + 1) * 512, c1);
    barrier();
    {
        const int r = t & 7, ob = t >> 3, n = ob >> 1, l0 = (ob & 1) * 8;
        // 32 independent SLM loads (distinct registers), then the fixed-order sum (i = 0..31)
        simd<float, 8 * T> pa;
        const uint32_t pab = S_DP + n * 512 + (r * 16 + l0) * 4;
#pragma unroll
        for (int i = 0; i < T; ++i) pa.template select<8, 1>(8 * i) = slm_block_load<float, 8>(pab + i * 1024);
        simd<float, 8> sum = pa.template select<8, 1>(0);
#pragma unroll
        for (int i = 1; i < T; ++i) sum += pa.template select<8, 1>(8 * i);
        if (r < m) publish<8>(gs + G_P + (s * MT + r) * LR + 32 * og + 8 * ob, sum);
        if (has_inj && t < MT && t < m) {
            simd<float, HC> a = slm_block_load<float, HC>(S_INJ + (0 * MT + t) * HC * 4);
#pragma unroll
            for (int i = 1; i < 4; ++i) a += slm_block_load<float, HC>(S_INJ + (i * MT + t) * HC * 4);
            publish<HC>(gs + G_INJ + (w * MT + t) * HC, a);
        }
        if (og == 0 && t == 0) publish<MT>(gs + G_RINV + s * MT, rinv);
    }
    // The cross-WG partials above are published with atomic stores (as the `_dgpu` kernel's lo_act; defensive, see
    // megakernel-decode "a standalone fence does not order a hand-off": a control build with plain stores here passed
    // the same ULT + stress, df2-hc-opt 12-16).
    fence<memory_kind::global, fence_flush_op::none, fence_scope::gpu>();
    barrier();
    const simd<uint32_t, 1> zoff = 0;
    simd<uint64_t, 1> arrived = 0;
    TS(3)
    if (t == 0) arrived = atomic_update<atomic_op::add, uint64_t, 1>(cnt, zoff, simd<uint64_t, 1>(1), simd_mask<1>(1));
#if Q4M_HC_DPAS_PF == 2
#pragma unroll
    for (int s2 = 0; s2 < HC; ++s2) {
        xesimd::lsc_prefetch_2d<uint32_t, 8, 16, 1, CH::cached, CH::cached>(
            (const uint32_t*)wuq, LR - 1, WIDE - 1, LR - 1, 8 * kq, s2 * HIDDEN + j0);
        if (kq == 0) xesimd::lsc_prefetch<uint32_t, 64, xesimd::lsc_data_size::default_size, CH::cached, CH::cached>((const uint32_t*)(wud + (size_t)(s2 * HIDDEN + j0) * UROW));
    }
#endif

    // ---- phase-2 preloads: W_up (4 s x [8 dw][16 rows]) + scales, final-step inputs
    simd<uint32_t, 128> wu[HC];
    simd<float, 16> usc[HC];
#pragma unroll
    for (int s2 = 0; s2 < HC; ++s2) {
        wu[s2] = xesimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false, CH::cached, CH::cached>(
            (const uint32_t*)wuq, LR - 1, WIDE - 1, LR - 1, 8 * kq, s2 * HIDDEN + j0);
        simd<uint16_t, 128> sv = block_load<uint16_t, 128>(wud + (size_t)(s2 * HIDDEN + j0) * UROW, properties{alignment<16>});
        usc[s2] = h2f<16>(sv.template select<16, 8>(kq));
    }
    const int rf = t & 7;  // final-step token
    simd<float, 16> rnf[HC], gmf[HC];
    simd<float, HC> wvf = 1.0f;
    if (rf < m) {
        if (mode == COMBINE) {
            simd<float, HC> v = block_load<float, HC>(ip + rf * HC);
            wvf = 2.0f / (1.0f + exp(-v * 0.25f));
        }
        simd<float, 16> b = 0.0f;
        if (mode != NORM_ONLY) b = block_load<float, 16>(bo + (size_t)rf * HIDDEN + j0);
#pragma unroll
        for (int s2 = 0; s2 < HC; ++s2) {
            if (mode == INIT) {
                rnf[s2] = b;
            } else {
                simd<float, 16> x = block_load<float, 16>(res + (size_t)rf * WIDE + s2 * HIDDEN + j0);
                if (mode == COMBINE) x += b * float(wvf[s2]);
                rnf[s2] = x;
            }
            gmf[s2] = block_load<float, 16>(gamma + s2 * HIDDEN + j0);
        }
    }

    TS(4)
    // ---- grid barrier wait
    if (t == 0) {
        const uint64_t target = (arrived[0] / (uint64_t)NWG + 1) * (uint64_t)NWG;
        // The poll MUST be an atomic load (lowered to atomic_or: the compiler keeps it inside the loop). The first
        // version polled with a plain L1-uncached lsc_block_load: the compiler saw a side-effect-free bounded loop over
        // a non-volatile load and deleted it (ISA: one load, no compare, no back edge), so a WG never waited and read
        // another launch's partials from the scratch slot (Rust ULT m-invariance / R2R failures, df2-hc-opt 12-16).
        // Bounded (fail-stop, never a hang; the residency check makes it unreachable in practice): ~2^20 polls, then
        // the WG writes NaN to its mixed columns so a broken barrier is visible instead of plausible.
        uint32_t ok = 0;
        for (uint32_t it = 0; it < (1u << 20); ++it) {
            simd<uint64_t, 1> c = atomic_update<atomic_op::load, uint64_t, 1>(cnt, zoff, simd_mask<1>(1));
            if (c[0] >= target) {
                ok = 1;
                break;
            }
        }
        fence<fence_mask::global_coherent_fence | fence_mask::l1_flush_ro_data>();
        slm_block_store<uint32_t, 4>(S_FLAG, simd<uint32_t, 4>(ok));
    }
    barrier();

    TS(5)
    // ---- lo -> SLM A tiles: thread t owns o = 8 t .. 8 t + 7 for every token
    {
        // all 4 s x 8 tok partials of this thread's 8 o in ONE 2D load ([32 rows (s, tok)][8 o], L1 bypass); the first
        // version issued 4 m dependent block loads (one L3 round trip each, serialised by register reuse)
        simd<float, HC * MT * 8> pv = xesimd::lsc_load_2d<float, 8, HC * MT, 1, false, false, CH::uncached, CH::cached>(
            gs + G_P, LR * 4 - 1, HC * MT - 1, LR * 4 - 1, 8 * t, 0);
#pragma unroll
        for (int r = 0; r < MT; ++r) {
            simd<float, 8> v = pv.template select<8, 1>((0 * MT + r) * 8);
#pragma unroll
            for (int s2 = 1; s2 < HC; ++s2) v += pv.template select<8, 1>((s2 * MT + r) * 8);
            simd<float, 8> x = v * 0.25f;
            simd<float, 8> y = x / (1.0f + exp(-x));
            simd<uint16_t, 8> lb = perm4<8>(cvbf<8>(y));
            if (r >= m) lb = 0;
            slm_block_store<uint16_t, 8>(S_LO + (((t >> 1) * MT + r) * 16 + (t & 1) * 8) * 2, lb);
        }
        if (has_inj && w == 0 && t < m && t < MT) {
            simd<float, HC * NWG> v;
#pragma unroll
            for (int i = 0; i < NWG; ++i)
                v.template select<HC, 1>(i * HC) = xesimd::lsc_block_load<float, HC, xesimd::lsc_data_size::default_size, CH::uncached, CH::cached>(gs + G_INJ + (i * MT + t) * HC);
            simd<float, HC> a = v.template select<HC, 1>(0);
#pragma unroll
            for (int i = 1; i < NWG; ++i) a += v.template select<HC, 1>(i * HC);
            block_store<float, HC>(inj_out + t * HC, a);
        }
    }
    simd<float, HC * MT> rva = xesimd::lsc_block_load<float, HC * MT, xesimd::lsc_data_size::default_size, CH::uncached, CH::cached>(gs + G_RINV);
    barrier();

    TS(6)
    // ---- W_up DPAS: 4 s x 2 k-steps (k = 32 kq .. 32 kq + 31)
    {
        simd<uint16_t, 128> a0u = slm_block_load<uint16_t, 128>(S_LO + (2 * kq) * MT * 16 * 2);
        simd<uint16_t, 128> a1u = slm_block_load<uint16_t, 128>(S_LO + (2 * kq + 1) * MT * 16 * 2);
        simd<bf16, 128> a0 = a0u.template bit_cast_view<bf16>();
        simd<bf16, 128> a1 = a1u.template bit_cast_view<bf16>();
#pragma unroll
        for (int s2 = 0; s2 < HC; ++s2) {
            simd<bf16, 256> b0 = btile_raw<16>(wu[s2], 0, 0);
            simd<float, 128> c = xmx::dpas<8, 8, float, bf16, bf16>(b0, a0);
            simd<bf16, 256> b1 = btile_raw<16>(wu[s2], 4, 0);
            c = xmx::dpas<8, 8, float, float, bf16, bf16>(c, b1, a1);
            c = c * usc[s2].template replicate<8>();
            slm_block_store<float, 128>(S_UP + (((jb * 8 + kq) * HC + s2) * 128) * 4, c);
        }
    }
    barrier();
    if (rf < m) {
        simd<float, 16> tt[HC];
#pragma unroll
        for (int s2 = 0; s2 < HC; ++s2) {
            simd<float, 16 * 8> ga;
#pragma unroll
            for (int i = 0; i < 8; ++i) ga.template select<16, 1>(16 * i) = slm_block_load<float, 16>(S_UP + (((jb * 8 + i) * HC + s2) * 128 + rf * 16) * 4);
            simd<float, 16> g = ga.template select<16, 1>(0);
#pragma unroll
            for (int i = 1; i < 8; ++i) g += ga.template select<16, 1>(16 * i);
            simd<float, 16> sig = 1.0f / (1.0f + exp(-g));
            simd<float, 16> xe = rnf[s2] * float(rva[s2 * MT + rf]) * gmf[s2];
            tt[s2] = xe * sig;
            if (mode != NORM_ONLY) block_store<float, 16>(res + (size_t)rf * WIDE + s2 * HIDDEN + j0, rnf[s2]);
        }
        simd<float, 16> a2 = tt[0];
        a2 += tt[1];
        a2 += tt[2];
        a2 += tt[3];
        simd<float, 16> out = a2 * 0.25f;
        if (slm_block_load<uint32_t, 4>(S_FLAG)[0] == 0) out = std::numeric_limits<float>::quiet_NaN();  // barrier timed out
        block_store<float, 16>(mixed + (size_t)rf * HIDDEN + j0, out);
    }
#if Q4M_HC_DPAS_TS
    if (t == 0) { tsv[7] = rdtsc(); block_store<uint64_t, 8>((uint64_t*)(gs + G_TS) + w * 8, tsv); }
#endif
}

class HcMrowDpasK;
#if Q4M_HC_DPAS_TS
inline sycl::event g_hcx_last;
#endif
// Scratch + arrival-counter slots, one per launch in turn (NSLOT apart before a slot is reused).
constexpr int NSLOT = 4;
struct Env {
    float* gs = nullptr;
    uint64_t* cnt = nullptr;
    uint32_t next = 0;
    bool fits = false;
    sycl::context* ctx = nullptr;
};
inline Env& env(sycl::queue& q) {
    static std::mutex mu;
    static Env e;
    std::lock_guard<std::mutex> lk(mu);
    if (e.ctx && q.get_context() != *e.ctx) e = Env{};
    if (!e.ctx) {
        namespace syclex = sycl::ext::oneapi::experimental;
        bool fits = false;
        try {
            auto kb = sycl::get_kernel_bundle<sycl::bundle_state::executable>(q.get_context(), {q.get_device()},
                                                                              {sycl::get_kernel_id<HcMrowDpasK>()});
            const size_t mx = kb.template get_kernel<HcMrowDpasK>()
                .template ext_oneapi_get_info<syclex::info::kernel_queue_specific::max_num_work_groups>(q, sycl::range<1>(T), (size_t)S_TOTAL);
            fits = (size_t)NWG <= mx;
            if (laiath_diag_getenv("LAIATH_HC_MROW_DEBUG"))
                std::fprintf(stderr, "[LAIATH] hc_mix_mrow_dpas max_num_work_groups %zu (needs %d)\n", mx, NWG);
        } catch (...) {
            fits = false;
        }
        e.gs = sycl::malloc_device<float>((size_t)G_TOTAL * NSLOT, q);
        e.cnt = sycl::malloc_device<uint64_t>(8 * NSLOT, q);
        q.memset(e.cnt, 0, 64 * NSLOT).wait();
        q.memset(e.gs, 0, (size_t)G_TOTAL * NSLOT * 4).wait();
        e.fits = fits && e.gs && e.cnt;
        e.ctx = new sycl::context(q.get_context());
    }
    return e;
}

inline sycl::event launch(sycl::queue& q, int mode, int m, float* res, const float* bo, const float* ip, const float* gamma,
                          const uint16_t* wid, const int8_t* wiq, const uint16_t* wdd, const int8_t* wdq, const uint16_t* wud,
                          const int8_t* wuq, float* mixed, float* inj_out, float eps, float* gs, uint64_t* cnt) {
    const bool has_inj = wiq != nullptr;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for<HcMrowDpasK>(sycl::nd_range<1>((size_t)NWG * T, T), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            slm_init<S_TOTAL>();
            body((int)it.get_local_id(0), (int)it.get_group(0), mode, m, res, bo, ip, gamma, wid, wiq, wdd, wdq, wud, wuq,
                 mixed, inj_out, eps, gs, cnt, has_inj);
        });
    });
}
}  // namespace q4m_hc_mrow_dpas_dgpu


namespace q4m_hc_mrow_dpas_dgpu {
struct Range {
    const void* p;
    size_t n;
};
inline bool overlap(const Range& a, const Range& b) {
    if (!a.p || !b.p) return false;
    const uintptr_t a0 = (uintptr_t)a.p, b0 = (uintptr_t)b.p;
    return a0 < b0 + b.n && b0 < a0 + a.n;
}
constexpr int MG_MAX = 20;
}  // namespace q4m_hc_mrow_dpas_dgpu

extern "C" LAIATH_API
int laiath_qwen4moe_hc_mix_mrow_dpas_q8_dgpu(
    int mode, int m, float* res, const float* block_out, const float* inj_prev, const float* gamma,
    const uint16_t* w_inject_d, const int8_t* w_inject_q, const uint16_t* w_down_d, const int8_t* w_down_q,
    const uint16_t* w_up_d, const int8_t* w_up_q, float* scratch, float* mixed, float* inj_out,
    int hc, int hidden, int low_rank, float eps)
{
    using namespace q4m_hc_mrow_dpas_dgpu;
    if (hc != HC || hidden != HIDDEN || low_rank != LR) return -4;
    if (m < 2 || m > MG_MAX) return -4;
    if (mode != NORM_ONLY && mode != COMBINE && mode != INIT) return -4;
    if (!res || !gamma || !w_down_d || !w_down_q || !w_up_d || !w_up_q || !scratch || !mixed) return -4;
    if ((w_inject_d == nullptr) != (w_inject_q == nullptr)) return -4;
    if (mode != NORM_ONLY && !block_out) return -4;
    if (mode == COMBINE && !inj_prev) return -4;
    const bool has_inj = w_inject_q != nullptr;
    if (has_inj && !inj_out) return -4;
    if (!has_inj) inj_out = nullptr;
    if (mode != COMBINE) inj_prev = nullptr;
    if (mode == NORM_ONLY) block_out = nullptr;
    if (!(eps > 0.0f)) return -4;
    const uintptr_t a16 = (uintptr_t)res | (uintptr_t)gamma | (uintptr_t)w_down_d | (uintptr_t)w_down_q
        | (uintptr_t)w_up_d | (uintptr_t)w_up_q | (uintptr_t)scratch | (uintptr_t)block_out | (uintptr_t)inj_prev
        | (uintptr_t)w_inject_d | (uintptr_t)w_inject_q | (uintptr_t)mixed;
    if ((a16 & 15) || ((uintptr_t)inj_out & 3)) return -4;
    constexpr size_t F = sizeof(float);
    const size_t mm = (size_t)m;
    const Range rd[] = {
        {block_out, mm * HIDDEN * F}, {inj_prev, mm * HC * F}, {gamma, (size_t)WIDE * F},
        {w_inject_d, (size_t)HC * DROW * 2}, {w_inject_q, (size_t)HC * WIDE},
        {w_down_d, (size_t)LR * DROW * 2}, {w_down_q, (size_t)LR * WIDE},
        {w_up_d, (size_t)WIDE * UROW * 2}, {w_up_q, (size_t)WIDE * LR}};
    const Range wr[] = {
        {res, mm * WIDE * F}, {mixed, mm * HIDDEN * F}, {inj_out, mm * HC * F}};
    for (size_t i = 0; i < sizeof(wr) / sizeof(wr[0]); i++) {
        for (size_t j = i + 1; j < sizeof(wr) / sizeof(wr[0]); j++)
            if (overlap(wr[i], wr[j])) return -4;
        for (const auto& r : rd)
            if (overlap(wr[i], r)) return -4;
    }
    try {
        sycl::queue& q = get_queue();
        Env& e = env(q);
        // 2D block loads need a 64 B aligned surface base: a 16 B aligned weight that is not 64 B aligned is a valid
        // argument of the `_dgpu` kernel, so it is -5 (caller falls back), not -4.
        if (!e.fits || (((uintptr_t)w_down_q | (uintptr_t)w_up_q) & 63)) return -5;
        for (int r0 = 0; r0 < m; r0 += MT) {
            const int g = m - r0 < MT ? m - r0 : MT;
            const uint32_t slot = e.next++ % NSLOT;
#if Q4M_HC_DPAS_TS
            g_hcx_last =
#endif
            launch(q, mode, g, res + (size_t)r0 * WIDE, block_out ? block_out + (size_t)r0 * HIDDEN : nullptr,
                   inj_prev ? inj_prev + r0 * HC : nullptr, gamma, w_inject_d, w_inject_q, w_down_d, w_down_q, w_up_d, w_up_q,
                   mixed + (size_t)r0 * HIDDEN, inj_out ? inj_out + r0 * HC : nullptr, eps, e.gs + (size_t)slot * G_TOTAL,
                   e.cnt + 8 * slot);
        }
        return 0;
    } catch (const sycl::exception& ex) {
        std::fprintf(stderr, "[LAIATH] qwen4moe hc mix mrow dpas q8 SYCL error: %s\n", ex.what());
        return -1;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "[LAIATH] qwen4moe hc mix mrow dpas q8 error: %s\n", ex.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] qwen4moe hc mix mrow dpas q8 unknown error\n");
        return -3;
    }
}
