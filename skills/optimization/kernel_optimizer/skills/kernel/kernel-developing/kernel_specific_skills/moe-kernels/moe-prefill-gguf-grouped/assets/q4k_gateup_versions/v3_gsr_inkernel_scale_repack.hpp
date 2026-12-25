// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <type_traits>
// Shared v1 kernels of the qwen4moe MoE prefill (12-08 MoE round): the 256-GRF Q5_K down (used by the Q4_K and the
// IQ4_XS layers) and the combine over sorted positions. Included by esimd_qwen4moe_moe_kq_prefill.cpp and
// esimd_qwen4moe_moe_iq4_prefill.cpp (each TU gets its own copy; internal linkage via the anonymous-free inline
// templates in namespace q4m_pfv1).
#pragma once
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cstdint>

namespace q4m_pfv1 {
namespace {   // internal linkage: every including TU gets its own copy (and its own kernel names)
using namespace sycl::ext::intel::esimd;
namespace xesimd = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using bf16 = sycl::ext::oneapi::bfloat16;
using half = sycl::half;
using xesimd::lsc_data_size;
using CH = xesimd::cache_hint;
constexpr int HIDDEN = 2048, FFN = 512, TOPK = 8;

// 6-bit (scale, min) of sub-block j (0..7) from the three scale words of a K-quant block (get_scale_min_k4).
template <int N>
ESIMD_INLINE void q4k_scale_min(simd<uint32_t, N> w0, simd<uint32_t, N> w1, simd<uint32_t, N> w2, int j,
                                simd<uint32_t, N>& sc, simd<uint32_t, N>& mn) {
    const uint32_t sh = (uint32_t)(8 * (j & 3));
    simd<uint32_t, N> q0 = (w0 >> sh) & 0xFFu;
    simd<uint32_t, N> q4 = (w1 >> sh) & 0xFFu;
    if (j < 4) {
        sc = q0 & 63u;
        mn = q4 & 63u;
    } else {
        simd<uint32_t, N> q8 = (w2 >> sh) & 0xFFu;
        sc = (q8 & 0xFu) | ((q0 >> 6) << 4);
        mn = (q8 >> 4) | ((q4 >> 6) << 4);
    }
}


// byte-parallel form of q4k_scale_min (local-140 track, OPT 1<<24): pk[0] = sc j 0..3, pk[1] = sc j 4..7, pk[2] = min
// j 0..3, pk[3] = min j 4..7, one byte each; exact (same integers as q4k_scale_min).
template <int N>
ESIMD_INLINE void q4k_pack(simd<uint32_t, N> w0, simd<uint32_t, N> w1, simd<uint32_t, N> w2, simd<uint32_t, N> (&pk)[4]) {
    pk[0] = w0 & 0x3F3F3F3Fu;
    pk[2] = w1 & 0x3F3F3F3Fu;
    pk[1] = (w2 & 0x0F0F0F0Fu) | ((w0 >> 2) & 0x30303030u);
    pk[3] = ((w2 >> 4) & 0x0F0F0F0Fu) | ((w1 >> 2) & 0x30303030u);
}
template <int N>
ESIMD_INLINE void q4k_pk_get(simd<uint32_t, N> (&pk)[4], int j, simd<uint32_t, N>& sc, simd<uint32_t, N>& mn) {
    if (j < 4) {
        sc = convert<uint32_t>(simd<uint8_t, N>(pk[0].template bit_cast_view<uint8_t>().template select<N, 4>(j)));
        mn = convert<uint32_t>(simd<uint8_t, N>(pk[2].template bit_cast_view<uint8_t>().template select<N, 4>(j)));
    } else {
        sc = convert<uint32_t>(simd<uint8_t, N>(pk[1].template bit_cast_view<uint8_t>().template select<N, 4>(j - 4)));
        mn = convert<uint32_t>(simd<uint8_t, N>(pk[3].template bit_cast_view<uint8_t>().template select<N, 4>(j - 4)));
    }
}


constexpr int TN = 32, QB = 8, NSB = HIDDEN / 32, Q4_ROW_QS = QB * 128, GR = 16;

// K-quant SOA planes of one matrix (qh only for Q5_K, legacy verbatim layout).
struct KPlanes {
    const uint16_t* d;
    const uint16_t* dmin;
    const uint8_t* sc;
    const uint8_t* qh;
    const uint8_t* qs;
};

template <int N>
ESIMD_INLINE simd<uint16_t, N> f2bf(simd<float, N> v) {
    simd<uint32_t, N> u = v.template bit_cast_view<uint32_t>();
    simd<uint32_t, N> r = (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
    r.merge(simd<uint32_t, N>(0x7FC0u), (u & 0x7FFFFFFFu) > 0x7F800000u);
    return convert<uint16_t>(r);
}
template <int N>
ESIMD_INLINE simd<float, N> bf2f(simd<uint16_t, N> b) {
    simd<uint32_t, N> u = convert<uint32_t>(b) << 16;
    return u.template bit_cast_view<float>();
}

struct TileTok {
    int e, nv;
    simd<uint32_t, TN> pc;
    simd<uint32_t, TN> pid;
};
ESIMD_INLINE TileTok load_tile(const int* tiles, const int* list, int ti) {
    TileTok T;
    simd<int, 4> tl = block_load<int, 4>(tiles + (size_t)ti * 4);
    T.e = tl[0];
    const int st = tl[1];
    T.nv = tl[2];
    simd<uint32_t, TN> lane(0, 1);
    simd<uint32_t, TN> last((uint32_t)(T.nv - 1));
    lane.merge(last, lane > last);
    T.pc = lane + (uint32_t)st;
    simd<int, TN> p = gather<int, TN>(list, T.pc * 4u);
    T.pid = simd<uint32_t, TN>(p);
    return T;
}

// x prep: thread = one token row (256 GRF holds the row). xh f16 bits of x * 2^e (sub-block order: words 0..7 =
// (x[4i], x[4i+2]), words 8..15 = (x[4i+1], x[4i+3])), xs[t, sb] = tree sum of the 32 scaled f32 x, xinv[t] = 2^-e.
// cz (dn v2): also zero the fused down's arrival counters cz[m * 64] and its ticket word (+ 15 pad words).
sycl::event launch_xprep_v1(sycl::queue& q, const float* x, uint16_t* xh, uint32_t* xs3, float* xinv, int m,
                            uint32_t* cz = nullptr) {
    sycl::ext::oneapi::experimental::properties props{sycl::ext::intel::experimental::grf_size<256>};
    const size_t items = ((size_t)m + 7) / 8 * 8;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(items, 8), props, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const int t = (int)it.get_global_id(0);
            if (t >= m) return;
            if (cz) {
                block_store<uint32_t, 64>(cz + (size_t)t * 64, simd<uint32_t, 64>(0u));
                if (t == 0) block_store<uint32_t, 16>(cz + (size_t)m * 64, simd<uint32_t, 16>(0u));
            }
            simd<float, HIDDEN> v;
#pragma unroll
            for (int c = 0; c < HIDDEN / 128; ++c)
                v.template select<128, 1>(c * 128) = block_load<float, 128>(x + (size_t)t * HIDDEN + c * 128);
            simd<float, HIDDEN> av = abs(v);
            simd<float, 256> mx = av.template select<256, 1>(0);
#pragma unroll
            for (int c = 1; c < HIDDEN / 256; ++c) mx = max<float, 256>(mx, simd<float, 256>(av.template select<256, 1>(c * 256)));
            float mxs = hmax<float>(mx);              // NaN-free max (a NaN row keeps scale 1 below via the bits test)
            uint32_t mb = sycl::bit_cast<uint32_t>(mxs);
            int ex = (int)((mb >> 23) & 0xFFu);       // biased exponent of max |x|
            int se = 127;                             // scale 2^(se - 127)
            if (ex > 0 && ex < 255) { se = 127 + 14 - (ex - 127); se = se > 254 ? 254 : se; }  // ex <= 254 -> se >= 14: no low clamp
            const float s = sycl::bit_cast<float>((uint32_t)se << 23);
            const float sinv = sycl::bit_cast<float>((uint32_t)(254 - se) << 23);
            v = v * s;
            simd<half, HIDDEN> hv = convert<half>(v);     // RNE
            simd<half, HIDDEN> o;
            auto hm = hv.template bit_cast_view<half, HIDDEN / 32, 32>();
            auto om = o.template bit_cast_view<half, HIDDEN / 32, 32>();
            om.template select<HIDDEN / 32, 1, 8, 2>(0, 0) = hm.template select<HIDDEN / 32, 1, 8, 4>(0, 0);
            om.template select<HIDDEN / 32, 1, 8, 2>(0, 1) = hm.template select<HIDDEN / 32, 1, 8, 4>(0, 2);
            om.template select<HIDDEN / 32, 1, 8, 2>(0, 16) = hm.template select<HIDDEN / 32, 1, 8, 4>(0, 1);
            om.template select<HIDDEN / 32, 1, 8, 2>(0, 17) = hm.template select<HIDDEN / 32, 1, 8, 4>(0, 3);
            simd<uint16_t, HIDDEN> ob = o.template bit_cast_view<uint16_t>();
#pragma unroll
            for (int c = 0; c < HIDDEN / 256; ++c)
                block_store<uint16_t, 256>(xh + (size_t)t * HIDDEN + c * 256, ob.template select<256, 1>(c * 256));
            auto vm = v.template bit_cast_view<float, HIDDEN / 32, 32>();
            simd<float, HIDDEN / 2> s16 = vm.template select<HIDDEN / 32, 1, 16, 1>(0, 0) + vm.template select<HIDDEN / 32, 1, 16, 1>(0, 16);
            auto m16 = s16.template bit_cast_view<float, HIDDEN / 32, 16>();
            simd<float, HIDDEN / 4> s8 = m16.template select<HIDDEN / 32, 1, 8, 1>(0, 0) + m16.template select<HIDDEN / 32, 1, 8, 1>(0, 8);
            auto m8 = s8.template bit_cast_view<float, HIDDEN / 32, 8>();
            simd<float, HIDDEN / 8> s4 = m8.template select<HIDDEN / 32, 1, 4, 1>(0, 0) + m8.template select<HIDDEN / 32, 1, 4, 1>(0, 4);
            auto m4 = s4.template bit_cast_view<float, HIDDEN / 32, 4>();
            simd<float, HIDDEN / 16> s2 = m4.template select<HIDDEN / 32, 1, 2, 1>(0, 0) + m4.template select<HIDDEN / 32, 1, 2, 1>(0, 2);
            simd<float, NSB> s1 = s2.template select<NSB, 2>(0) + s2.template select<NSB, 2>(1);
            // xs3[t, b] = 32 bf16: the exact 3-part split (hi, mid, lo) of xs[b * 8 + j] at 8 * part + j, then 8 zeros.
            simd<uint16_t, NSB> p0 = f2bf<NSB>(s1);
            simd<float, NSB> r1 = s1 - bf2f<NSB>(p0);
            simd<uint16_t, NSB> p1 = f2bf<NSB>(r1);
            simd<float, NSB> r2 = r1 - bf2f<NSB>(p1);
            simd<uint16_t, NSB> p2 = f2bf<NSB>(r2);
            simd<uint16_t, QB * 32> o3 = 0;
            auto o3m = o3.template bit_cast_view<uint16_t, QB, 32>();
            o3m.template select<QB, 1, 8, 1>(0, 0) = p0.template bit_cast_view<uint16_t, QB, 8>();
            o3m.template select<QB, 1, 8, 1>(0, 8) = p1.template bit_cast_view<uint16_t, QB, 8>();
            o3m.template select<QB, 1, 8, 1>(0, 16) = p2.template bit_cast_view<uint16_t, QB, 8>();
            block_store<uint32_t, QB * 16>(xs3 + (size_t)t * QB * 16, o3.template bit_cast_view<uint32_t>());
            simd<float, 1> iv = sinv;
            block_store<float, 1>(xinv + t, iv);
        });
    });
}

// Stage x (f16 operand pairs) and the min-term operand of block bb of the tile into SLM buffer base: thread k of the
// 16-thread work-group copies k-half k & 1 of sub-block k >> 1 for both 16-pair halves; threads k < 2 * ntt copy
// half k & 1 of the xs3 operand of pair half k >> 1.

// ---------------- gate/up v2: swapped MMA orientation ----------------
// thread = one tile x 16 ffn rows of gate AND up. MMA A = x rows of 8 pairs ([8 pairs][16 k] f16, from SLM), B = the
// 16 weight rows ([8 k-pairs][16 rows], one transposed 2D load per 32-byte qs chunk), so every per-row factor (scale,
// d, dmin) is a lane vector. acc index (g * 2 + mat) * 128 + t * 16 + n: g = 8-pair group, t pair, n ffn row lane.
// SLM per buffer: X [16 c = sb * 2 + k-half][4 g][8 t][8 k-pairs] u32 (16 KB), XM [2 k-half][4 g][8 t][8] u32 (2 KB).
constexpr int XB2 = 16384 + 2048;

ESIMD_INLINE void gu2_fetch(simd<uint32_t, 128> (&px)[2], simd<uint32_t, 16> (&pm)[2], const uint16_t* xh,
                            const uint32_t* xs3, simd<uint32_t, TN> tok, int k, int bb) {
    simd<uint32_t, 16> c(0u, 1u);
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const uint32_t t = tok[2 * k + u];
        px[u] = xesimd::lsc_gather<uint32_t, 8, lsc_data_size::u32, CH::cached, CH::cached, 16, uint32_t>(
            (const uint32_t*)xh, c * 32u + (t * (uint32_t)(HIDDEN * 2) + (uint32_t)(bb * 512)));
        pm[u] = block_load<uint32_t, 16>(xs3 + (size_t)t * (QB * 16) + bb * 16);
    }
}
template <bool MIN2 = false>
ESIMD_INLINE void gu2_store(simd<uint32_t, 128> (&px)[2], simd<uint32_t, 16> (&pm)[2], int k, uint32_t base) {
    simd<uint32_t, 16> c(0u, 1u);
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int t = 2 * k + u, g = t >> 3, tl = t & 7;
        xesimd::lsc_slm_scatter<uint32_t, 8, lsc_data_size::u32, 16>(c * 1024u + (base + (uint32_t)(g * 256 + tl * 32)), px[u]);
        slm_block_store<uint32_t, 8>(base + 16384u + (uint32_t)(g * 256 + tl * 32), pm[u].template select<8, 1>(0));
        if constexpr (!MIN2) slm_block_store<uint32_t, 8>(base + 16384u + 1024u + (uint32_t)(g * 256 + tl * 32), pm[u].template select<8, 1>(8));
    }
}

// OPT bits (LAIATH_MOE_GU_OPT, moe2 round): 1 = loop specialised on ng (2 or 4 groups, no per-dpas branches),
// 2 = triple-buffered x with a split barrier (threads may drift by one block), 4 = scale/min words decoded once.
template <bool Q5, bool ACT16 = false, int OPT = 0>
sycl::event launch_gate_up_kq_v1(sycl::queue& q, KPlanes G, KPlanes U, const uint16_t* xh, const uint32_t* xs3,
                              const float* xinv, const int* tiles, const int* list, const int* meta, uint16_t* act,
                              float* asum, int maxt, float* dbg = nullptr) {
    sycl::ext::oneapi::experimental::properties props{sycl::ext::intel::experimental::grf_size<256>};
    const size_t items = (size_t)maxt * (FFN / GR);
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(items, 16), props, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const int gid = (int)it.get_global_id(0);
            const int ti = gid / (FFN / GR);
            if (ti >= meta[0]) return;                     // work-group uniform
            const int i0 = (gid % (FFN / GR)) * GR;
            const int k = (int)it.get_local_id(0);
            TileTok T = load_tile(tiles, list, ti);
            const int ng = (T.nv + 7) / 8;
            simd<uint32_t, TN> tok = T.pid >> 3;
            const size_t blk0 = ((size_t)T.e * FFN + (size_t)i0) * QB;
            const uint32_t* scb[2] = {(const uint32_t*)(G.sc + blk0 * 12), (const uint32_t*)(U.sc + blk0 * 12)};
            const uint32_t* qsb[2] = {(const uint32_t*)(G.qs + blk0 * 128), (const uint32_t*)(U.qs + blk0 * 128)};
            const uint32_t* qhb[2] = {(const uint32_t*)(G.qh + blk0 * 32), (const uint32_t*)(U.qh + blk0 * 32)};
            simd<uint16_t, GR * QB> dh[2], mh[2];          // [16 rows][8 blocks] fp16 bits
            dh[0] = block_load<uint16_t, GR * QB>(G.d + blk0);
            dh[1] = block_load<uint16_t, GR * QB>(U.d + blk0);
            mh[0] = block_load<uint16_t, GR * QB>(G.dmin + blk0);
            mh[1] = block_load<uint16_t, GR * QB>(U.dmin + blk0);
            simd<uint32_t, GR> rows(0u, 1u);
            constexpr bool SB3 = (OPT & 2) != 0, SCX = (OPT & 4) != 0, LEAN = (OPT & 8) != 0, RAWPF = (OPT & 16) != 0;
            // g1 track: 64 = urem fix (bit-table SB3 slot), 128 = min term 2-part xs split (1 dpas), 256 = acc rescale
            // folded into the min-term update at block end (d of block b+1 prefetched), 512 = debug f32 g/u dump.
            constexpr bool UFIX = (OPT & 64) != 0, MIN2 = (OPT & 128) != 0, FOLD = (OPT & 256) != 0, DBG = (OPT & 512) != 0;
            // local-140 ablations (timing only, results wrong): 1<<14 no scale decode (+ no sw gathers), 1<<15 no nibble
            // dequant, 1<<16 no min term, 1<<17 no block-end staging + barrier, 1<<18 barrier only removed, 1<<19 no SLM
            // x loads, 1<<20 no acc rescale, 1<<21 reduced epilogue, 1<<22 no qs loads, 1<<23 main DPAS -> xor
            constexpr bool A_DEC = (OPT & (1 << 14)) != 0, A_DQ = (OPT & (1 << 15)) != 0, A_MIN = (OPT & (1 << 16)) != 0,
                           A_STG = (OPT & (1 << 17)) != 0, A_BAR = (OPT & (1 << 18)) != 0, A_SLM = (OPT & (1 << 19)) != 0,
                           A_RES = (OPT & (1 << 20)) != 0, A_EPI = (OPT & (1 << 21)) != 0, A_QS = (OPT & (1 << 22)) != 0,
                           A_DP = (OPT & (1 << 23)) != 0;
            constexpr bool PKD = (OPT & (1 << 24)) != 0;   // byte-parallel scale decode
            // MV (SB3 only): staging moved into the block. Block b top: split-barrier wait; before the dpas of sp 0: store
            // x(b+1) (gathered at the end of block b-1) to slot (b+1)%3, fence, signal; block end: gather x(b+2).
            constexpr bool MV = SB3 && (OPT & (1 << 26)) != 0;
            slm_init<(SB3 ? 3 : 2) * XB2>();
            simd<uint32_t, 128> px[2];
            simd<uint32_t, 16> pm[2];
            gu2_fetch(px, pm, xh, xs3, tok, k, 0);
            gu2_store<MIN2>(px, pm, k, 0u);
            if constexpr (SB3) {
                if constexpr (!MV) {
                gu2_fetch(px, pm, xh, xs3, tok, k, 1);
                gu2_store<MIN2>(px, pm, k, (uint32_t)XB2);
                }
                barrier();
                gu2_fetch(px, pm, xh, xs3, tok, k, MV ? 1 : 2);
                xesimd::split_barrier<xesimd::split_barrier_action::signal>();
            } else {
                barrier();
            }
            // acc = (sum over blocks so far of d 2^14 T - dmin mt) / s_b, s_b = d_b 2^14 (previous s when d_b = 0).
            simd<uint32_t, GR> sw[2][3];                   // scale words of the current block
            simd<float, 1024> acc = 0.0f;
            simd<float, GR> sprev[2];
            sprev[0] = 1.0f;
            sprev[1] = 1.0f;
            simd<uint16_t, GR> dnx[2];                     // FOLD + LEAN: d of the next block (prefetched)
            if constexpr (FOLD && LEAN) {
#pragma unroll
                for (int mat = 0; mat < 2; ++mat)
                    dnx[mat] = gather<uint16_t, GR>(mat ? U.d + blk0 : G.d + blk0, rows * (uint32_t)(QB * 2));
            }
            simd<uint32_t, 128> rawn[2];                   // RAWPF: qs chunk of the next (block, sp)
            if constexpr (RAWPF && !A_QS) {
#pragma unroll
                for (int mat = 0; mat < 2; ++mat)
                    rawn[mat] = xesimd::lsc_load_2d<uint32_t, 8, GR, 1, true, false, CH::cached, CH::cached>(
                        qsb[mat], (uint32_t)(Q4_ROW_QS - 1), (uint32_t)(GR - 1), (uint32_t)(Q4_ROW_QS - 1), 0, 0);
            }
            auto run = [&](auto ngc) SYCL_ESIMD_FUNCTION {
            constexpr int NGC = decltype(ngc)::value;     // 0: dynamic ng
            const int ngv = NGC ? NGC : ng;
#pragma unroll 1
            for (int b = 0; b < QB; ++b) {
                const uint32_t xbase = SB3 ? (UFIX ? (uint32_t)(((0x24924u >> (2 * b)) & 3u) * XB2) : (uint32_t)((b % 3) * XB2))
                                           : (uint32_t)((b & 1) * XB2);
                if (!SB3 && b + 1 < QB) gu2_fetch(px, pm, xh, xs3, tok, k, b + 1);
                if constexpr (MV) xesimd::split_barrier<xesimd::split_barrier_action::wait>();
                simd<float, GR> nz[2], dmf[2];
                simd<uint32_t, 128> qhr[2];                // Q5: [8 words][16 rows] qh bytes of block b
                if constexpr (Q5) {
#pragma unroll
                    for (int mat = 0; mat < 2; ++mat)
                        qhr[mat] = xesimd::lsc_load_2d<uint32_t, 8, GR, 1, true, false, CH::cached, CH::cached>(
                            qhb[mat], (uint32_t)(QB * 32 - 1), (uint32_t)(GR - 1), (uint32_t)(QB * 32 - 1), b * 8, 0);
                }
#pragma unroll
                for (int mat = 0; mat < 2; ++mat)
#pragma unroll
                    for (int w = 0; w < 3; ++w)
                        if constexpr (!A_DEC) sw[mat][w] = gather<uint32_t, GR>(scb[mat], rows * (uint32_t)(QB * 12) + (uint32_t)(b * 12 + w * 4));
                simd<uint32_t, GR> pk[2][4];
                if constexpr (PKD) {
#pragma unroll
                    for (int mat = 0; mat < 2; ++mat) q4k_pack<GR>(sw[mat][0], sw[mat][1], sw[mat][2], pk[mat]);
                }
                simd<uint32_t, 128> bm[2];                 // min-term B: [8 k-pairs][16 rows] bf16 (m_2p, m_2p+1)
                simd<half, 256> s2a[2];                    // [j][16 rows x 2] f16 sc_j * 2^10 (j even) / 2^6 (j odd), 0 if d = 0
                simd<uint32_t, GR> so = rows * (uint32_t)(QB * 12) + (uint32_t)(b * 12);
#pragma unroll
                for (int mat = 0; mat < 2; ++mat) {
                    simd<uint16_t, GR> d16, m16;
                    if constexpr (LEAN) {
                        if constexpr (FOLD) {
                            d16 = dnx[mat];
                            if (b + 1 < QB) dnx[mat] = gather<uint16_t, GR>(mat ? U.d + blk0 : G.d + blk0, rows * (uint32_t)(QB * 2) + (uint32_t)((b + 1) * 2));
                        } else
                        d16 = gather<uint16_t, GR>(mat ? U.d + blk0 : G.d + blk0, rows * (uint32_t)(QB * 2) + (uint32_t)(b * 2));
                        m16 = gather<uint16_t, GR>(mat ? U.dmin + blk0 : G.dmin + blk0, rows * (uint32_t)(QB * 2) + (uint32_t)(b * 2));
                    } else {
                        d16 = dh[mat].template select<GR, QB>(b);
                        m16 = mh[mat].template select<GR, QB>(b);
                    }
                    simd<float, GR> dv = convert<float>(simd<half, GR>(d16.template bit_cast_view<half>())) * 16384.0f;
                    nz[mat] = 1.0f;
                    nz[mat].merge(simd<float, GR>(0.0f), dv == 0.0f);
                    simd<float, GR> scur = dv;
                    scur.merge(sprev[mat], dv == 0.0f);
                    dmf[mat] = convert<float>(simd<half, GR>(m16.template bit_cast_view<half>())) / scur;
                    simd<float, GR> ratio = sprev[mat] / scur;
                    sprev[mat] = scur;
                    if (!FOLD && !A_RES && b > 0) {
                        simd<float, 128> rr = ratio.template replicate<8>();
#pragma unroll
                        for (int g = 0; g < 4; ++g) acc.template select<128, 1>((g * 2 + mat) * 128) *= rr;
                    }
                    if constexpr (A_DEC) { s2a[mat] = convert<half>(simd<float, 256>(nz[mat][0])); } else
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        simd<uint32_t, GR> s0, m0, s1, m1;
                        if constexpr (PKD) q4k_pk_get<GR>(pk[mat], 2 * p, s0, m0); else q4k_scale_min<GR>(sw[mat][0], sw[mat][1], sw[mat][2], 2 * p, s0, m0);
                        if constexpr (PKD) q4k_pk_get<GR>(pk[mat], 2 * p + 1, s1, m1); else q4k_scale_min<GR>(sw[mat][0], sw[mat][1], sw[mat][2], 2 * p + 1, s1, m1);
                        if constexpr (SCX) {
                            simd<float, GR> f0 = convert<float>(m0), f1 = convert<float>(m1);
                            simd<uint32_t, GR> pr = (f0.template bit_cast_view<uint32_t>() >> 16) |
                                                    (f1.template bit_cast_view<uint32_t>() & 0xFFFF0000u);
                            bm[mat].template select<GR, 1>(p * GR) = pr;
                            bm[mat].template select<GR, 1>((p + 4) * GR) = pr;
                        }

                        simd<float, GR> g0 = convert<float>(s0) * nz[mat] * 1024.0f;
                        simd<float, GR> g1 = convert<float>(s1) * nz[mat] * 64.0f;
                        s2a[mat].template select<32, 1>(2 * p * 32) = convert<half>(g0.template replicate_vs_w_hs<GR, 1, 2, 0>(0));
                        s2a[mat].template select<32, 1>((2 * p + 1) * 32) = convert<half>(g1.template replicate_vs_w_hs<GR, 1, 2, 0>(0));
                    }
                }
#pragma unroll (OPT & 32 ? 1 : 4)
                for (int sp = 0; sp < 4; ++sp) {
                    simd<uint32_t, 128> raw[2];           // [8 words][16 rows]: qs bytes 32 sp .. 32 sp + 31
                    if constexpr (A_QS) {
                        raw[0] = (uint32_t)(k * 0x01010101 + b * 3 + sp); raw[1] = (uint32_t)(k * 0x01030101 + b + sp);
                    } else if constexpr (RAWPF) {
#pragma unroll
                        for (int mat = 0; mat < 2; ++mat) {
                            raw[mat] = rawn[mat];
                            const int nb = sp < 3 ? b : b + 1, nsp = sp < 3 ? sp + 1 : 0;
                            if (nb < QB)
                                rawn[mat] = xesimd::lsc_load_2d<uint32_t, 8, GR, 1, true, false, CH::cached, CH::cached>(
                                    qsb[mat], (uint32_t)(Q4_ROW_QS - 1), (uint32_t)(GR - 1), (uint32_t)(Q4_ROW_QS - 1),
                                    nb * 32 + nsp * 8, 0);
                        }
                    } else {
#pragma unroll
                    for (int mat = 0; mat < 2; ++mat)
                        raw[mat] = xesimd::lsc_load_2d<uint32_t, 8, GR, 1, true, false, CH::cached, CH::cached>(
                            qsb[mat], (uint32_t)(Q4_ROW_QS - 1), (uint32_t)(GR - 1), (uint32_t)(Q4_ROW_QS - 1),
                            b * 32 + sp * 8, 0);
                    }
                    if constexpr (MV) {
                        if (sp == 0) {
                            if (b + 1 < QB) gu2_store<MIN2>(px, pm, k, (uint32_t)(((0x24924u >> (2 * (b + 1))) & 3u) * XB2));
                            fence<memory_kind::local>();
                            xesimd::split_barrier<xesimd::split_barrier_action::signal>();
                        }
                    }
#pragma unroll
                    for (int s = 0; s < 2; ++s) {
                        const int j = sp * 2 + s;
                        simd<half, 256> B[2][2];          // [mat][k-half]
#pragma unroll
                        for (int mat = 0; mat < 2; ++mat) {
                            simd<half, 32> s2 = s2a[mat].template select<32, 1>(j * 32);
                            if constexpr (A_DQ) {
                                B[mat][0] = raw[mat].template bit_cast_view<half>();
                                B[mat][1] = raw[mat].template bit_cast_view<half>();
                                if constexpr (!A_DEC) B[mat][1].template select<32, 1>(0) = s2;
                                continue;
                            }
                            const uint32_t mk = s ? 0x00F000F0u : 0x000F000Fu;
                            simd<uint32_t, 128> p0 = raw[mat] & mk;
                            simd<uint32_t, 128> p1 = (raw[mat] >> 8) & mk;
                            if constexpr (Q5) {                // 5th bit: qh byte l bit j, at bit 4 (low) / 8 (high nibble)
                                simd<uint32_t, 128> hb = qhr[mat] >> (uint32_t)j;
                                const uint32_t hs = s ? 8u : 4u;
                                p0 |= (hb & 0x00010001u) << hs;
                                p1 |= ((hb >> 8) & 0x00010001u) << hs;
                            }
                            simd<half, 256> h0 = p0.template bit_cast_view<half>();
                            simd<half, 256> h1 = p1.template bit_cast_view<half>();
#pragma unroll
                            for (int kp = 0; kp < 8; ++kp) {
                                B[mat][0].template select<32, 1>(kp * 32) = h0.template select<32, 1>(kp * 32) * s2;
                                B[mat][1].template select<32, 1>(kp * 32) = h1.template select<32, 1>(kp * 32) * s2;
                            }
                        }
                        simd<uint32_t, 256> axx[2];       // [k-half] 4 groups x [8 pairs][16 k]
#pragma unroll
                        for (int kh = 0; kh < 2; ++kh) {
                            if constexpr (A_SLM) { axx[kh] = (uint32_t)(0x3c003c00u + k + j + kh); continue; }
                            axx[kh].template select<128, 1>(0) = slm_block_load<uint32_t, 128>(xbase + (uint32_t)(((j * 2 + kh) * 4) * 256));
                            if (ngv > 2) axx[kh].template select<128, 1>(128) = slm_block_load<uint32_t, 128>(xbase + (uint32_t)(((j * 2 + kh) * 4 + 2) * 256));
                        }
                        // k-half outer: the 8 accumulator chains (g, mat) interleave, no back-to-back dependent dpas.
#pragma unroll
                        for (int kh = 0; kh < 2; ++kh)
#pragma unroll
                            for (int g = 0; g < 4; ++g)
                                if (g < ngv)
#pragma unroll
                                    for (int mat = 0; mat < 2; ++mat) {
                                        const int ab = (g * 2 + mat) * 128;
                                        if constexpr (A_DP) {
                                            auto au = acc.template select<128, 1>(ab).template bit_cast_view<uint32_t>();
                                            au ^= B[mat][kh].template bit_cast_view<uint32_t>();
                                            au.template select<64, 1>(0) ^= axx[kh].template select<64, 1>(g * 64);
                                        } else
                                        acc.template select<128, 1>(ab) = xmx::dpas<8, 8, float, float, half, half>(
                                            simd<float, 128>(acc.template select<128, 1>(ab)), B[mat][kh],
                                            simd<half, 128>(axx[kh].template select<64, 1>(g * 64).template bit_cast_view<half>()));
                                    }
                    }
                }
                if constexpr (A_DEC) { bm[0] = 0x3f803f80u; bm[1] = 0x3f803f80u; } else
                if constexpr (!SCX)
#pragma unroll
                for (int mat = 0; mat < 2; ++mat)
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        simd<uint32_t, GR> s0, m0, s1, m1;
                        if constexpr (PKD) q4k_pk_get<GR>(pk[mat], 2 * p, s0, m0); else q4k_scale_min<GR>(sw[mat][0], sw[mat][1], sw[mat][2], 2 * p, s0, m0);
                        if constexpr (PKD) q4k_pk_get<GR>(pk[mat], 2 * p + 1, s1, m1); else q4k_scale_min<GR>(sw[mat][0], sw[mat][1], sw[mat][2], 2 * p + 1, s1, m1);
                        simd<float, GR> f0 = convert<float>(m0), f1 = convert<float>(m1);
                        simd<uint32_t, GR> pr = (f0.template bit_cast_view<uint32_t>() >> 16) |
                                                (f1.template bit_cast_view<uint32_t>() & 0xFFFF0000u);   // exact bf16
                        bm[mat].template select<GR, 1>(p * GR) = pr;
                        bm[mat].template select<GR, 1>((p + 4) * GR) = pr;
                    }
                // min term of block b: mt [8 pairs][16 rows] = xs3 (bf16 3-part split) . m_j (bf16), acc -= mt dmin / s_b.
                // FOLD: acc = acc * r - mt * (dmin / s_b) * r with r = s_b / s_{b+1} (the rescale of block b+1).
                simd<float, GR> rn[2], dmr[2];
                bool fr = false;
                if constexpr (FOLD) {
                    constexpr bool NB = (OPT & 2048) != 0;   // branch-free: r = 1 on the last block, always fold
                    fr = NB || b + 1 < QB;
                    if (fr) {
#pragma unroll
                        for (int mat = 0; mat < 2; ++mat) {
                            simd<uint16_t, GR> d16n;
                            if constexpr (LEAN) d16n = dnx[mat];
                            else d16n = dh[mat].template select<GR, QB>(b + 1 < QB ? b + 1 : b);
                            simd<float, GR> dvn = convert<float>(simd<half, GR>(d16n.template bit_cast_view<half>())) * 16384.0f;
                            simd<float, GR> snext = dvn;
                            snext.merge(sprev[mat], dvn == 0.0f);
                            rn[mat] = sprev[mat] / snext;
                            if (NB && b + 1 >= QB) rn[mat] = 1.0f;
                            dmr[mat] = dmf[mat] * rn[mat];
                        }
                    }
                }
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    if (!A_MIN && g < ngv) {
                        simd<uint32_t, 64> m0 = slm_block_load<uint32_t, 64>(xbase + 16384u + (uint32_t)(g * 256));
                        simd<uint32_t, 64> m1;
                        if constexpr (!MIN2) m1 = slm_block_load<uint32_t, 64>(xbase + 16384u + 1024u + (uint32_t)(g * 256));
#pragma unroll
                        for (int mat = 0; mat < 2; ++mat) {
                            const int ab = (g * 2 + mat) * 128;
                            simd<bf16, 256> bb = bm[mat].template bit_cast_view<bf16>();
                            simd<float, 128> mt = xmx::dpas<8, 8, float, bf16, bf16>(bb, simd<bf16, 128>(m0.template bit_cast_view<bf16>()));
                            if constexpr (!MIN2) mt = xmx::dpas<8, 8, float, float, bf16, bf16>(mt, bb, simd<bf16, 128>(m1.template bit_cast_view<bf16>()));
                            if constexpr (FOLD) {
                                if (fr) acc.template select<128, 1>(ab) = acc.template select<128, 1>(ab) * rn[mat].template replicate<8>() - mt * dmr[mat].template replicate<8>();
                                else acc.template select<128, 1>(ab) -= mt * dmf[mat].template replicate<8>();
                            } else
                            acc.template select<128, 1>(ab) -= mt * dmf[mat].template replicate<8>();
                        }
                    }
                }
                if constexpr (MV) {
                    if (b + 2 < QB) gu2_fetch(px, pm, xh, xs3, tok, k, b + 2);
                } else if constexpr (SB3 && A_STG) {
                } else if constexpr (SB3) {
                    if constexpr (!A_BAR) xesimd::split_barrier<xesimd::split_barrier_action::wait>();
                    if (b + 2 < QB) gu2_store<MIN2>(px, pm, k, UFIX ? (uint32_t)(((0x24924u >> (2 * (b + 2))) & 3u) * XB2) : (uint32_t)(((b + 2) % 3) * XB2));
                    if (b + 3 < QB) gu2_fetch(px, pm, xh, xs3, tok, k, b + 3);
                    fence<memory_kind::local>();
                    if constexpr (!A_BAR) xesimd::split_barrier<xesimd::split_barrier_action::signal>();
                } else {
                    if (b + 1 < QB) gu2_store<MIN2>(px, pm, k, (uint32_t)(((b + 1) & 1) * XB2));
                    barrier();
                }
            }
            };
            if constexpr ((OPT & 1) != 0) {
                if (ng > 2) run(std::integral_constant<int, 4>{});
                else run(std::integral_constant<int, 2>{});
            } else {
                run(std::integral_constant<int, 0>{});
            }
            if constexpr (SB3) xesimd::split_barrier<xesimd::split_barrier_action::wait>();
            // * s_7 * 2^-e_t, SwiGLU -> bf16 act rows (2D stores clipped at the tile end) in the v1 down order, plus the
            // 16-column sum of the bf16 act per pair.
            simd<float, TN> ivt = gather<float, TN>(xinv, tok * 4u);
            const int st = (int)T.pc[0];
            const uint32_t hgt = (uint32_t)(T.nv - 1);
            // first u32 word of chunk A in the act row (ACT16: chunk B follows chunk A, else it is 8 words later)
            const int cA = (i0 / 32) * 16 + ((i0 % 32) / 16) * (ACT16 ? 8 : 4);
            constexpr int cBo = ACT16 ? 4 : 8;
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                if (g < ng) {
                    simd<float, 128> gv = acc.template select<128, 1>((g * 2 + 0) * 128) * sprev[0].template replicate<8>();
                    simd<float, 128> uv = acc.template select<128, 1>((g * 2 + 1) * 128) * sprev[1].template replicate<8>();
#pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        const float iv = ivt[g * 8 + t];
                        gv.template select<16, 1>(t * 16) *= iv;
                        uv.template select<16, 1>(t * 16) *= iv;
                    }
                    if constexpr (DBG) {
#pragma unroll
                        for (int t = 0; t < 8; ++t)
                            if (g * 8 + t < T.nv) {
                                block_store<float, 16>(dbg + (size_t)(st + g * 8 + t) * 1024 + i0, gv.template select<16, 1>(t * 16));
                                block_store<float, 16>(dbg + (size_t)(st + g * 8 + t) * 1024 + 512 + i0, uv.template select<16, 1>(t * 16));
                            }
                    }
                    simd<float, 128> av;
                    if constexpr (A_EPI) av = gv + uv; else
                    av = gv / (1.0f + exp(-gv)) * uv;
                    simd<uint16_t, 128> ab = f2bf<128>(av);
                    simd<float, 128> af = bf2f<128>(ab);
                    auto am = ab.template bit_cast_view<uint16_t, 8, 16>();
                    simd<uint32_t, 32> ca, cb;            // [8 pairs][4 words]
                    auto cam = ca.template bit_cast_view<uint32_t, 8, 4>();
                    auto cbm = cb.template bit_cast_view<uint32_t, 8, 4>();
                    cam = convert<uint32_t>(simd<uint16_t, 32>(am.template select<8, 1, 4, 4>(0, 0))) |
                          (convert<uint32_t>(simd<uint16_t, 32>(am.template select<8, 1, 4, 4>(0, 2))) << 16);
                    cbm = convert<uint32_t>(simd<uint16_t, 32>(am.template select<8, 1, 4, 4>(0, 1))) |
                          (convert<uint32_t>(simd<uint16_t, 32>(am.template select<8, 1, 4, 4>(0, 3))) << 16);
                    xesimd::lsc_store_2d<uint32_t, 4, 8, CH::none, CH::none>((uint32_t*)(act + (size_t)st * FFN),
                        (uint32_t)(FFN * 2 - 1), hgt, (uint32_t)(FFN * 2 - 1), cA, g * 8, ca);
                    xesimd::lsc_store_2d<uint32_t, 4, 8, CH::none, CH::none>((uint32_t*)(act + (size_t)st * FFN),
                        (uint32_t)(FFN * 2 - 1), hgt, (uint32_t)(FFN * 2 - 1), cA + cBo, g * 8, cb);
                    auto afm = af.template bit_cast_view<float, 8, 16>();
                    simd<float, 64> h8 = afm.template select<8, 1, 8, 1>(0, 0) + afm.template select<8, 1, 8, 1>(0, 8);
                    auto h8m = h8.template bit_cast_view<float, 8, 8>();
                    simd<float, 32> h4 = h8m.template select<8, 1, 4, 1>(0, 0) + h8m.template select<8, 1, 4, 1>(0, 4);
                    auto h4m = h4.template bit_cast_view<float, 8, 4>();
                    simd<float, 16> h2 = h4m.template select<8, 1, 2, 1>(0, 0) + h4m.template select<8, 1, 2, 1>(0, 2);
                    simd<float, 8> h1 = h2.template select<8, 2>(0) + h2.template select<8, 2>(1);
                    simd<uint32_t, 8> tl(0u, 1u);
                    simd_mask<8> lv = (tl + (uint32_t)(g * 8)) < (uint32_t)T.nv;
                    simd<uint32_t, 8> ao = ((tl + (uint32_t)(st + g * 8)) * (uint32_t)(FFN / 16) + (uint32_t)(i0 / 16)) * 4u;
                    scatter<float, 8>(asum, ao, h1, lv);
                }
            }
        });
    });
}


// ---------------- g1 E5: 64-pair super-tiles (port of moe2 v3 onto the E1 base) ----------------
// super-tile = tiles k, k + 1 of one expert (k even, tiles[ti * 4 + 3] = k), up to 64 pairs; odd tiles return false.
struct TileTok64 {
    int e, nv, st;
    simd<uint32_t, 64> tok;
};
ESIMD_INLINE bool load_tile64(const int* tiles, const int* list, int ti, int ntiles, TileTok64& T) {
    simd<int, 4> t0 = block_load<int, 4>(tiles + (size_t)ti * 4);
    if (t0[3] & 1) return false;                    // odd tile of an expert: covered by tile k - 1
    T.e = t0[0];
    T.st = t0[1];
    T.nv = t0[2];
    if (ti + 1 < ntiles) {
        simd<int, 4> t1 = block_load<int, 4>(tiles + (size_t)(ti + 1) * 4);
        if (t1[0] == T.e && t1[3] == t0[3] + 1) T.nv += t1[2];
    }
    simd<uint32_t, 64> lane(0, 1);
    simd<uint32_t, 64> last((uint32_t)(T.nv - 1));
    lane.merge(last, lane > last);
    lane += (uint32_t)T.st;
    simd<int, 64> p;
    p.template select<32, 1>(0) = gather<int, 32>(list, lane.template select<32, 1>(0) * 4u);
    p.template select<32, 1>(32) = gather<int, 32>(list, lane.template select<32, 1>(32) * 4u);
    T.tok = simd<uint32_t, 64>(p) >> 3;
    return true;
}

// work-group = one super-tile x all 512 ffn rows: 32 threads x 16 rows of gate AND up, 256 GRF (1 WG per Xe core).
// x staged per block in SLM (triple-buffered, split barrier), X [16 c][8 g][8 t][8 kp] u32 (32 KB) + XM [2][8 g][8 t][8]
// u32 (4 KB) per buffer. Numerics identical to v1 with the same OPT bits (128 = 2-part min term, 256 = folded rescale).
// OPT 1024: split fetch (b+3) / store (b+2) of the staging like v1 SB3 (px / pm held in registers across a block).
constexpr int XB3 = 32768 + 4096;

template <bool MIN2, CH XL1 = CH::cached>
ESIMD_INLINE void gu3_fetch(simd<uint32_t, 128> (&px)[2], simd<uint32_t, 16> (&pm)[2], const uint16_t* xh,
                            const uint32_t* xs3, simd<uint32_t, 64> tok, int k, int bb) {
    simd<uint32_t, 16> c(0u, 1u);
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const uint32_t tt = tok[2 * k + u];
        px[u] = xesimd::lsc_gather<uint32_t, 8, lsc_data_size::u32, XL1, CH::cached, 16, uint32_t>(
            (const uint32_t*)xh, c * 32u + (tt * (uint32_t)(HIDDEN * 2) + (uint32_t)(bb * 512)));
        if constexpr (MIN2) pm[u].template select<8, 1>(0) = block_load<uint32_t, 8>(xs3 + (size_t)tt * (QB * 16) + bb * 16);
        else pm[u] = block_load<uint32_t, 16>(xs3 + (size_t)tt * (QB * 16) + bb * 16);
    }
}
template <bool MIN2>
ESIMD_INLINE void gu3_store(simd<uint32_t, 128> (&px)[2], simd<uint32_t, 16> (&pm)[2], int k, uint32_t base) {
    simd<uint32_t, 16> c(0u, 1u);
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int t = 2 * k + u, g = t >> 3, tl = t & 7;
        xesimd::lsc_slm_scatter<uint32_t, 8, lsc_data_size::u32, 16>(c * 2048u + (base + (uint32_t)(g * 256 + tl * 32)), px[u]);
        slm_block_store<uint32_t, 8>(base + 32768u + (uint32_t)(g * 256 + tl * 32), pm[u].template select<8, 1>(0));
        if constexpr (!MIN2) slm_block_store<uint32_t, 8>(base + 32768u + 2048u + (uint32_t)(g * 256 + tl * 32), pm[u].template select<8, 1>(8));
    }
}

inline uint32_t g_gsr_gen = 0;   // track F GSRF: per-launch generation token (a launch parameter in a real integration)
template <bool Q5, bool ACT16 = false, int OPT = 0, int OPT2 = 0, int OPT3 = 0>
sycl::event launch_gate_up_kq_v3(sycl::queue& q, KPlanes G, KPlanes U, const uint16_t* xh, const uint32_t* xs3,
                                 const float* xinv, const int* tiles, const int* list, const int* meta, uint16_t* act,
                                 float* asum, int maxt, float* dbg = nullptr) {
    sycl::ext::oneapi::experimental::properties props{sycl::ext::intel::experimental::grf_size<256>};
    const size_t items = (size_t)maxt * (FFN / GR);
    const uint32_t gsr_gen = (OPT3 & 1024) ? ++g_gsr_gen : 0u;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(items, FFN / GR), props, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            constexpr bool MIN2 = (OPT & 128) != 0, FOLD = (OPT & 256) != 0, DBG = (OPT & 512) != 0, SPLIT = (OPT & 1024) != 0;
            constexpr bool ST2 = MIN2 && (OPT & 8192) == 0;   // 8192: keep the 3-part staging (loads / stores) with the 2-part dpas
            // local-140 ablations (timing only): same bits as v1 (1<<14 .. 1<<23)
            constexpr bool A_DEC = (OPT & (1 << 14)) != 0, A_DQ = (OPT & (1 << 15)) != 0, A_MIN = (OPT & (1 << 16)) != 0,
                           A_STG = (OPT & (1 << 17)) != 0, A_BAR = (OPT & (1 << 18)) != 0, A_SLM = (OPT & (1 << 19)) != 0,
                           A_RES = (OPT & (1 << 20)) != 0, A_EPI = (OPT & (1 << 21)) != 0, A_QS = (OPT & (1 << 22)) != 0,
                           A_DP = (OPT & (1 << 23)) != 0;
            constexpr bool PKD = (OPT & (1 << 24)) != 0;   // byte-parallel scale decode
            constexpr bool EF = (OPT & (1 << 25)) != 0;    // v3: x of block b+2 gathered at the top of block b
            // MS: staging moved into the block: top of block b = split-barrier wait + gather x(b+1); after the DPAS of
            // sp 0: store x(b+1) (slot (b+1)%3, free since every thread passed block b-2), fence, signal.
            constexpr bool MS = (OPT & (1 << 26)) != 0, RPF = (OPT & (1 << 27)) != 0;   // RPF: qs one sp step ahead
            constexpr int MSP = (OPT & (1 << 28)) ? 1 : 0;   // sp after which MS stores (0 or 1)
            constexpr bool MSB = (OPT & (1 << 29)) != 0;     // MS: store before the dpas of sp 0 (after its qs loads)
            constexpr bool MSE = (OPT & (1 << 30)) != 0;     // MS: gather x(b+1) at the end of block b-1 (prologue for b=0)
            // track B (local 140): block-top chain. BT 1: all scale gathers (sw + d/dmin, both mats) issued first, rescale
            // branch-free (ratio 1 at b = 0), MS x(b+1) fetch / store unconditional (clamped block, slot (b+1)%3 is free);
            // QH 2: qs loads of sp 0 issued at the block top (before the scale gathers); S2D 4: sw as one transposed 2D
            // load per matrix; QUC 8: qs L1-uncached; XUC 16: x fetch L1-uncached; PFS 32: L1 prefetch of block b+1's
            // sw / d / dmin lines after sp 1 (no destination registers).
            constexpr bool BT = (OPT & 1) != 0, QH = (OPT & 2) != 0, S2D = (OPT & 4) != 0, QUC = (OPT & 8) != 0,
                           XUC = (OPT & 16) != 0, PFS = (OPT & 32) != 0, QH2 = (OPT & 64) != 0;   // QH2: as QH, after the scale gathers + x fetch
            // OPT2 (track B): 1 SWD = d/dmin of block b+1 gathered right after block b's decode (carried, 2 GRF);
            // 2 SWS = sw of block b+1 gathered right after block b's bm build (carried, 6 GRF). Both need BT.
            constexpr bool SWD = BT && (OPT2 & 1) != 0, SWS = BT && (OPT2 & 2) != 0 && !S2D;
            // OPT2 4 PKS (LAYOUT CONTRACT CHANGE, experiment): packed scale records in the (Q4_K-unused) qh plane pointer:
            // per (matrix, expert, 16-row group, block) 256 B = sw0[16] | sw1[16] | sw2[16] | (d | dmin << 16)[16] (u32);
            // one 256 B block load per matrix per block instead of 6 + 4 gathers. Needs BT. Numerics unchanged.
            constexpr bool PKS = BT && ((OPT2 & 4) != 0 || (OPT3 & 512) != 0);
            // OPT3 512 GSR (track F, layout unchanged): the PKS records are BUILT IN THE KERNEL at tile start from the
            // unchanged d / dmin / sc planes (3 transposed 2D loads + 2 x 256 B block loads per matrix, 16 x 256 B block
            // stores per thread) into a per-expert global workspace passed in the qh slot (idempotent: every tile of an
            // expert writes identical bytes; each thread reads back only its own rows), then read like PKS.
            constexpr bool GSR = BT && (OPT3 & 512) != 0;
            // OPT3 1024 GSRF: per (expert, thread) validity flag after the G records (16 MB): a thread builds its records only
            // if the flag != this launch's generation; builder: stores, fence (gpu scope), flag store. Readers load the flag
            // L1-uncached. Concurrent builders write identical bytes.
            constexpr bool GSRF = GSR && (OPT3 & 1024) != 0;
            // GSR sub-bits: 65536 GLATE = build after the x(0) fetch is issued; 131072 GNOF = no fence (diagnostic, unsafe);
            // 262144 GPRED = no branch around the build, GSRF skip via predicated stores
            constexpr bool GBOTH = GSR && (OPT3 & 524288) != 0;   // GSR: both matrices' loads issued before any store
            constexpr bool GLATE = GSR && (OPT3 & 65536) != 0, GNOF = GSR && (OPT3 & 131072) != 0, GPRED = GSRF && (OPT3 & 262144) != 0;
            // OPT2 8 SW3: sw as one 3-element-per-lane gather per matrix (u32 x3, result [3][16] = sw[0..2]); layout unchanged.
            constexpr bool SW3 = (OPT2 & 8) != 0;
            // OPT2 16 PKSD: only d|dmin from the packed record (one 64 B load per matrix), sw gathered; 32 PKSW: only sw
            // from the record (192 B load), d/dmin gathered. Attribution experiments for PKS.
            constexpr bool PKSD = BT && (OPT2 & 16) != 0, PKSW = BT && (OPT2 & 32) != 0;
            // OPT2 64 DF: BT order d/dmin gathers before sw; 128 XF: BT order x(b+1) fetch before the scale gathers.
            // OPT2 256 PFT: L1 prefetch of the whole tile's scale lines (sw 2 x 1536 B, d / dmin 4 x 256 B per thread) in
            // the prologue (no destination registers); pair with QUC (qs L1-uncached) so the qs stream does not evict them.
            constexpr bool PFT = (OPT2 & 256) != 0;
            constexpr bool A_PRO = (OPT2 & 1024) != 0;
            // OPT2 2048 W2L: the two sw word-2 gathers (needed from j = 4) are issued at sp 1 instead of the block top.
            constexpr bool W2L = BT && (OPT2 & 2048) != 0 && !PKS && !PKSW && !S2D && !SW3 && !SWS;   // ablation (timing only): no prologue x(0) fetch / store / barrier()
            constexpr bool DF = BT && !PKS && !PKSD && !SWD && (OPT2 & 64) != 0, XF = BT && MS && !MSE && (OPT2 & 128) != 0;
            constexpr CH QL1 = QUC ? CH::uncached : CH::cached;
            constexpr CH XL1 = XUC ? CH::uncached : CH::cached;
            // OPT3 (track F, layout-free PKS): 1 SLR = per-thread SLM scale record (one block ahead, 256 B per matrix,
            // slot at 3 * XB3 + k * 512), read at the block top with one SLM block load per matrix; filled for block b+1
            // during block b from the unchanged planes. 2 S2F: fill sw with one non-transposed 2D load [16 rows][4 words]
            // (record = [16 rows][sw0 sw1 sw2 d|dmin<<16]); else 3 gathers (record = PKS layout). Fill issue at sp FG
            // (bits 4 / 8), compose + store at sp FG + 1 (4 = after the sp loop); 32 FTOP: issue at the block top, store
            // at sp 0 before the MSB fence.
            constexpr bool SLR = BT && !PKS && !PKSW && !PKSD && !SWD && !SWS && !DF && (OPT3 & 1) != 0;
            constexpr bool S2F = SLR && (OPT3 & 2) != 0;
            constexpr bool FTOP = SLR && (OPT3 & 32) != 0;
            constexpr int FG = FTOP ? -1 : ((OPT3 >> 2) & 3);
            // OPT3 64 DBL: d / dmin of block b from 1D block loads of the thread's whole 256 B d / dmin planes (dynamic
            // select); 128 S2N: sw via one NON-transposed 2D load [16 rows][4 words] per matrix at the block top;
            // 256 SW2: sw via 2 gathers (u64 + u32, parity-dependent split) per matrix. All need BT, layout unchanged.
            constexpr bool DBL = BT && !SLR && !PKS && !PKSD && !SWD && !DF && (OPT3 & 64) != 0;
            constexpr bool S2N = BT && !SLR && !PKS && !PKSW && !SWS && (OPT3 & 128) != 0;
            constexpr bool SW2 = BT && !SLR && !PKS && !PKSW && !SWS && !S2N && (OPT3 & 256) != 0;
            // track C port (C7 = SWP + HPF + QUC): OPT3 1<<20 SWP (software-pipelined K block, 16 half-steps, B = Bc / Bn),
            // 1<<21 HPF (block b+1's sp-0 qs loaded after the min term; prologue loads block 0's), QUC = track B OPT bit 8.
            constexpr bool SWP = (OPT3 & (1 << 20)) != 0 && !SLR && !RPF && !QH && !QH2 && !W2L && !PFS && !Q5 && !PKD && !FOLD;
            constexpr bool HPF = SWP && (OPT3 & (1 << 21)) != 0 && !A_QS;
            const int ti = (int)it.get_group(0);
            const int ntiles = meta[0];
            if (ti >= ntiles) return;                      // work-group uniform
            const int k = (int)it.get_local_id(0);
            const int i0 = k * GR;
            TileTok64 T;
            if (!load_tile64(tiles, list, ti, ntiles, T)) return;
            const int ng = (T.nv + 7) / 8;
            const size_t blk0 = ((size_t)T.e * FFN + (size_t)i0) * QB;
            const uint32_t* scb[2] = {(const uint32_t*)(G.sc + blk0 * 12), (const uint32_t*)(U.sc + blk0 * 12)};
            const uint32_t* qsb[2] = {(const uint32_t*)(G.qs + blk0 * 128), (const uint32_t*)(U.qs + blk0 * 128)};
            const uint32_t* qhb[2] = {(const uint32_t*)(G.qh + blk0 * 32), (const uint32_t*)(U.qh + blk0 * 32)};
            const uint16_t* dpl[2] = {G.d + blk0, U.d + blk0};
            const uint16_t* mpl[2] = {G.dmin + blk0, U.dmin + blk0};
            simd<uint32_t, GR> rows(0u, 1u);
            uint32_t* gflg = (uint32_t*)(G.qh + (size_t)256 * 512 / 16 * 8 * 256) + T.e * 32 + k;
            bool gbuild = true;
            if constexpr (GSRF) {
                simd<uint32_t, 1> fv = xesimd::lsc_block_load<uint32_t, 1, lsc_data_size::default_size, CH::uncached, CH::cached>(gflg);
                gbuild = fv[0] != gsr_gen;
                if constexpr ((OPT3 & 16384) != 0) gbuild = true;   // diagnostic: always build (flag ops kept)
                if constexpr ((OPT3 & 32768) != 0) gbuild = fv[0] != gsr_gen + 7u;   // diagnostic: runtime always-build, branch kept
            }
            auto gsr_build = [&]() SYCL_ESIMD_FUNCTION {
            if constexpr (GSR) if (GPRED || gbuild) {
                simd<uint32_t, 64> dqa[2], mqa[2];
                simd<uint32_t, 128> s8a[2][3];
                auto gld = [&](int mat) SYCL_ESIMD_FUNCTION {
                    dqa[mat] = block_load<uint32_t, 64>((const uint32_t*)dpl[mat]);   // [16 rows][8 blocks] u16
                    mqa[mat] = block_load<uint32_t, 64>((const uint32_t*)mpl[mat]);
#pragma unroll
                    for (int c = 0; c < 3; ++c)                                         // [8 words][16 rows]
                        s8a[mat][c] = xesimd::lsc_load_2d<uint32_t, 8, GR, 1, true, false, CH::cached, CH::cached>(
                            scb[mat], (uint32_t)(QB * 12 - 1), (uint32_t)(GR - 1), (uint32_t)(QB * 12 - 1), c * 8, 0);
                };
                if constexpr (GBOTH) { gld(0); gld(1); }
#pragma unroll
                for (int mat = 0; mat < 2; ++mat) {
                    uint32_t* rb = (uint32_t*)(mat ? U.qh : G.qh) + (blk0 / (GR * QB)) * QB * 64;
                    if constexpr (!GBOTH) gld(mat);
                    auto& dq = dqa[mat]; auto& mq = mqa[mat]; auto& s8 = s8a[mat];
                    auto dv = dq.template bit_cast_view<uint16_t>();
                    auto mv = mq.template bit_cast_view<uint16_t>();
#pragma unroll
                    for (int bb = 0; bb < QB; ++bb) {
                        simd<uint32_t, 64> rec;
#pragma unroll
                        for (int w = 0; w < 3; ++w) {
                            const int W = 3 * bb + w;
                            rec.template select<GR, 1>(w * GR) = s8[W / 8].template select<GR, 1>((W % 8) * GR);
                        }
                        rec.template select<GR, 1>(3 * GR) = convert<uint32_t>(simd<uint16_t, GR>(dv.template select<GR, QB>(bb))) |
                                                             (convert<uint32_t>(simd<uint16_t, GR>(mv.template select<GR, QB>(bb))) << 16);
                        if constexpr (GPRED) xesimd::lsc_block_store<uint32_t, 64>(rb + bb * 64, rec, simd_mask<1>(gbuild ? 1 : 0)); else block_store<uint32_t, 64>(rb + bb * 64, rec);
                    }
                }
                if constexpr (GSRF) {
                    if constexpr ((OPT3 & 8192) != 0) fence<memory_kind::global>();   // diagnostic: group scope
                    else fence<memory_kind::global, fence_flush_op::none, fence_scope::gpu>();
                    xesimd::lsc_block_store<uint32_t, 1, lsc_data_size::default_size, CH::uncached, CH::write_back>(gflg, simd<uint32_t, 1>(gsr_gen));
                } else
                if constexpr (!GNOF) fence<memory_kind::global>();
            }
            };
            if constexpr (!GLATE) gsr_build();
            slm_init<3 * XB3 + (SLR ? 32 * 512 : 0)>();
            const uint32_t sslot = (uint32_t)(3 * XB3) + (uint32_t)k * 512u;
            // track F fill: issue (loads into fsw / fd / fm), then compose + SLM store
            simd<uint32_t, 64> fsw[2];
            simd<uint16_t, GR> fd[2], fm[2];
            auto f_issue = [&](int bn) SYCL_ESIMD_FUNCTION {
#pragma unroll
                for (int mat = 0; mat < 2; ++mat) {
                    if constexpr (S2F) {
                        fsw[mat] = xesimd::lsc_load_2d<uint32_t, 4, GR, 1, false, false, CH::cached, CH::cached>(
                            scb[mat], (uint32_t)(QB * 12 - 1), (uint32_t)(GR - 1), (uint32_t)(QB * 12 - 1), bn * 3, 0);
                    } else {
#pragma unroll
                        for (int w = 0; w < 3; ++w)
                            fsw[mat].template select<GR, 1>(w * GR) = gather<uint32_t, GR>(scb[mat], rows * (uint32_t)(QB * 12) + (uint32_t)(bn * 12 + w * 4));
                    }
                    fd[mat] = gather<uint16_t, GR>(dpl[mat], rows * (uint32_t)(QB * 2) + (uint32_t)(bn * 2));
                    fm[mat] = gather<uint16_t, GR>(mpl[mat], rows * (uint32_t)(QB * 2) + (uint32_t)(bn * 2));
                }
            };
            auto f_store = [&]() SYCL_ESIMD_FUNCTION {
#pragma unroll
                for (int mat = 0; mat < 2; ++mat) {
                    simd<uint32_t, GR> dmw = convert<uint32_t>(fd[mat]) | (convert<uint32_t>(fm[mat]) << 16);
                    if constexpr (S2F) fsw[mat].template select<GR, 4>(3) = dmw;
                    else fsw[mat].template select<GR, 1>(3 * GR) = dmw;
                    slm_block_store<uint32_t, 64>(sslot + (uint32_t)(mat * 256), fsw[mat]);
                }
            };
            simd<uint32_t, 128> px[2];
            simd<uint32_t, 16> pm[2];
            if constexpr (!A_PRO) {
            gu3_fetch<ST2, XL1>(px, pm, xh, xs3, T.tok, k, 0);
            if constexpr (GLATE) gsr_build();
            gu3_store<ST2>(px, pm, k, 0u);
            }
            if constexpr (!MS) {
            gu3_fetch<ST2, XL1>(px, pm, xh, xs3, T.tok, k, 1);
            gu3_store<ST2>(px, pm, k, (uint32_t)XB3);
            }
            if constexpr (SLR) { f_issue(0); f_store(); }
            if constexpr (!A_PRO) barrier();
            if constexpr (MS && MSE) gu3_fetch<ST2, XL1>(px, pm, xh, xs3, T.tok, k, 1);
            if constexpr (SPLIT) gu3_fetch<ST2, XL1>(px, pm, xh, xs3, T.tok, k, 2);
            xesimd::split_barrier<xesimd::split_barrier_action::signal>();
            simd<float, 2048> acc = 0.0f;                  // (g * 2 + mat) * 128 + t * 16 + n
            simd<float, GR> sprev[2];
            sprev[0] = 1.0f;
            sprev[1] = 1.0f;
            simd<uint16_t, GR> dnx[2];
            if constexpr (FOLD) {
#pragma unroll
                for (int mat = 0; mat < 2; ++mat) dnx[mat] = gather<uint16_t, GR>(dpl[mat], rows * (uint32_t)(QB * 2));
            }
            simd<uint32_t, 128> rawn[2];
            if constexpr (RPF || HPF) {
#pragma unroll
                for (int mat = 0; mat < 2; ++mat)
                    rawn[mat] = xesimd::lsc_load_2d<uint32_t, 8, GR, 1, true, false, CH::cached, CH::cached>(
                        qsb[mat], (uint32_t)(Q4_ROW_QS - 1), (uint32_t)(GR - 1), (uint32_t)(Q4_ROW_QS - 1), 0, 0);
            }
            if constexpr (PFT) {
#pragma unroll
                for (int mat = 0; mat < 2; ++mat) {
#pragma unroll
                    for (int c = 0; c < 6; ++c)
                        xesimd::lsc_prefetch<uint32_t, 64, lsc_data_size::default_size, CH::cached, CH::cached>(scb[mat] + c * 64);
                    xesimd::lsc_prefetch<uint32_t, 64, lsc_data_size::default_size, CH::cached, CH::cached>((const uint32_t*)dpl[mat]);
                    xesimd::lsc_prefetch<uint32_t, 64, lsc_data_size::default_size, CH::cached, CH::cached>((const uint32_t*)mpl[mat]);
                }
            }
            simd<uint16_t, GR> d16c[2], m16c[2];
            simd<uint32_t, GR> swc[2][3];
            if constexpr (SWD) {
#pragma unroll
                for (int mat = 0; mat < 2; ++mat) {
                    d16c[mat] = gather<uint16_t, GR>(dpl[mat], rows * (uint32_t)(QB * 2));
                    m16c[mat] = gather<uint16_t, GR>(mpl[mat], rows * (uint32_t)(QB * 2));
                }
            }
            if constexpr (SWS && !A_DEC) {
#pragma unroll
                for (int mat = 0; mat < 2; ++mat)
#pragma unroll
                    for (int w = 0; w < 3; ++w) swc[mat][w] = gather<uint32_t, GR>(scb[mat], rows * (uint32_t)(QB * 12) + (uint32_t)(w * 4));
            }
            auto run = [&](auto ngc) SYCL_ESIMD_FUNCTION {
            constexpr int NG = decltype(ngc)::value;
#pragma unroll 1
            for (int b = 0; b < QB; ++b) {
                const uint32_t xbase = (uint32_t)(((0x24924u >> (2 * b)) & 3u) * XB3);
                const int bn1 = b + 1 < QB ? b + 1 : b;   // clamped next block (branch-free prefetch)
                if constexpr (EF && !SPLIT && !MS) { if (b + 2 < QB) gu3_fetch<ST2, XL1>(px, pm, xh, xs3, T.tok, k, b + 2); }
                if constexpr (MS) {
                    if constexpr (!A_BAR) xesimd::split_barrier<xesimd::split_barrier_action::wait>();
                    if constexpr (!MSE && !BT) { if (b + 1 < QB) gu3_fetch<ST2, XL1>(px, pm, xh, xs3, T.tok, k, b + 1); }
                }
                simd<uint32_t, 128> raw0[2];
                if constexpr (QH && !A_QS && !RPF) {
#pragma unroll
                    for (int mat = 0; mat < 2; ++mat)
                        raw0[mat] = xesimd::lsc_load_2d<uint32_t, 8, GR, 1, true, false, QL1, CH::cached>(
                            qsb[mat], (uint32_t)(Q4_ROW_QS - 1), (uint32_t)(GR - 1), (uint32_t)(Q4_ROW_QS - 1), b * 32, 0);
                }
                simd<uint32_t, 128> qhr[2];
                if constexpr (Q5) {
#pragma unroll
                    for (int mat = 0; mat < 2; ++mat)
                        qhr[mat] = xesimd::lsc_load_2d<uint32_t, 8, GR, 1, true, false, CH::cached, CH::cached>(
                            qhb[mat], (uint32_t)(QB * 32 - 1), (uint32_t)(GR - 1), (uint32_t)(QB * 32 - 1), b * 8, 0);
                }
                if constexpr (XF) gu3_fetch<ST2, XL1>(px, pm, xh, xs3, T.tok, k, bn1);
                simd<uint32_t, GR> sw[2][3];
                simd<uint16_t, GR> d16a[2], m16a[2];
                if constexpr (DF) {
#pragma unroll
                    for (int mat = 0; mat < 2; ++mat) {
                        d16a[mat] = gather<uint16_t, GR>(dpl[mat], rows * (uint32_t)(QB * 2) + (uint32_t)(b * 2));
                        m16a[mat] = gather<uint16_t, GR>(mpl[mat], rows * (uint32_t)(QB * 2) + (uint32_t)(b * 2));
                    }
                }
                if constexpr (SLR) {
#pragma unroll
                    for (int mat = 0; mat < 2; ++mat) {
                        simd<uint32_t, 64> rec = slm_block_load<uint32_t, 64>(sslot + (uint32_t)(mat * 256));
                        if constexpr (S2F) {
#pragma unroll
                            for (int w = 0; w < 3; ++w) sw[mat][w] = rec.template select<GR, 4>(w);
                            simd<uint32_t, GR> dmw = rec.template select<GR, 4>(3);
                            d16a[mat] = dmw & 0xFFFFu;
                            m16a[mat] = dmw >> 16;
                        } else {
#pragma unroll
                            for (int w = 0; w < 3; ++w) sw[mat][w] = rec.template select<GR, 1>(w * GR);
                            auto dmv = rec.template select<GR, 1>(3 * GR).template bit_cast_view<uint16_t>();
                            d16a[mat] = dmv.template select<GR, 2>(0);
                            m16a[mat] = dmv.template select<GR, 2>(1);
                        }
                    }
                    if constexpr (FTOP) f_issue(bn1);
                } else
                if constexpr (PKS) {
#pragma unroll
                    for (int mat = 0; mat < 2; ++mat) {
                        const uint32_t* pkb = (const uint32_t*)(mat ? U.qh : G.qh) + ((blk0 / (GR * QB)) * QB + (size_t)b) * 64;
                        simd<uint32_t, 64> rec = block_load<uint32_t, 64>(pkb);
#pragma unroll
                        for (int w = 0; w < 3; ++w) sw[mat][w] = rec.template select<GR, 1>(w * GR);
                        auto dmv = rec.template select<GR, 1>(3 * GR).template bit_cast_view<uint16_t>();
                        d16a[mat] = dmv.template select<GR, 2>(0);
                        m16a[mat] = dmv.template select<GR, 2>(1);
                    }
                } else
                if constexpr (S2N) {
#pragma unroll
                    for (int mat = 0; mat < 2; ++mat) {
                        simd<uint32_t, 4 * GR> s4 = xesimd::lsc_load_2d<uint32_t, 4, GR, 1, false, false, CH::cached, CH::cached>(
                            scb[mat], (uint32_t)(QB * 12 - 1), (uint32_t)(GR - 1), (uint32_t)(QB * 12 - 1), b * 3, 0);
#pragma unroll
                        for (int w = 0; w < 3; ++w) sw[mat][w] = s4.template select<GR, 4>(w);
                    }
                } else if constexpr (SW2) {
                    const uint32_t od = (uint32_t)(b & 1);
                    const uint32_t o64 = (uint32_t)(b * 12) + 4u * od, o32 = (uint32_t)(b * 12) + 8u * (1u - od);
#pragma unroll
                    for (int mat = 0; mat < 2; ++mat) {
                        simd<uint64_t, GR> q64 = gather<uint64_t, GR>((const uint64_t*)scb[mat], rows * (uint32_t)(QB * 12) + o64);
                        simd<uint32_t, GR> q32 = gather<uint32_t, GR>(scb[mat], rows * (uint32_t)(QB * 12) + o32);
                        auto qv = q64.template bit_cast_view<uint32_t>();
                        simd<uint32_t, GR> lo = qv.template select<GR, 2>(0), hi = qv.template select<GR, 2>(1);
                        if (od) { sw[mat][0] = q32; sw[mat][1] = lo; sw[mat][2] = hi; }
                        else { sw[mat][0] = lo; sw[mat][1] = hi; sw[mat][2] = q32; }
                    }
                } else
                if constexpr (S2D && !A_DEC) {
#pragma unroll
                    for (int mat = 0; mat < 2; ++mat) {
                        simd<uint32_t, 4 * GR> s4 = xesimd::lsc_load_2d<uint32_t, 4, GR, 1, true, false, CH::cached, CH::cached>(
                            scb[mat], (uint32_t)(QB * 12 - 1), (uint32_t)(GR - 1), (uint32_t)(QB * 12 - 1), b * 3, 0);
#pragma unroll
                        for (int w = 0; w < 3; ++w) sw[mat][w] = s4.template select<GR, 1>(w * GR);
                    }
                } else if constexpr (PKSW) {
#pragma unroll
                    for (int mat = 0; mat < 2; ++mat) {
                        const uint32_t* pkb = (const uint32_t*)(mat ? U.qh : G.qh) + ((blk0 / (GR * QB)) * QB + (size_t)b) * 64;
                        simd<uint32_t, 48> rec = block_load<uint32_t, 48>(pkb);
#pragma unroll
                        for (int w = 0; w < 3; ++w) sw[mat][w] = rec.template select<GR, 1>(w * GR);
                    }
                } else if constexpr (SW3 && !A_DEC) {
#pragma unroll
                    for (int mat = 0; mat < 2; ++mat) {
                        simd<uint32_t, 3 * GR> s3 = xesimd::lsc_gather<uint32_t, 3, lsc_data_size::u32, CH::cached, CH::cached, GR, uint32_t>(
                            scb[mat], rows * (uint32_t)(QB * 12) + (uint32_t)(b * 12));
#pragma unroll
                        for (int w = 0; w < 3; ++w) sw[mat][w] = s3.template select<GR, 1>(w * GR);
                    }
                } else if constexpr (SWS) {
#pragma unroll
                    for (int mat = 0; mat < 2; ++mat)
#pragma unroll
                        for (int w = 0; w < 3; ++w) sw[mat][w] = swc[mat][w];
                } else
#pragma unroll
                for (int mat = 0; mat < 2; ++mat)
#pragma unroll
                    for (int w = 0; w < (W2L ? 2 : 3); ++w)
                        if constexpr (!A_DEC) sw[mat][w] = gather<uint32_t, GR>(scb[mat], rows * (uint32_t)(QB * 12) + (uint32_t)(b * 12 + w * 4));
                if constexpr (PKS || DF || SLR) {
                } else if constexpr (DBL) {
#pragma unroll
                    for (int mat = 0; mat < 2; ++mat) {
                        simd<uint16_t, GR * QB> dp = block_load<uint16_t, GR * QB>(dpl[mat]);
                        simd<uint16_t, GR * QB> mp = block_load<uint16_t, GR * QB>(mpl[mat]);
                        d16a[mat] = dp.template select<GR, QB>(b);
                        m16a[mat] = mp.template select<GR, QB>(b);
                    }
                } else if constexpr (PKSD) {
#pragma unroll
                    for (int mat = 0; mat < 2; ++mat) {
                        const uint32_t* pkb = (const uint32_t*)(mat ? U.qh : G.qh) + ((blk0 / (GR * QB)) * QB + (size_t)b) * 64;
                        simd<uint32_t, GR> dm = block_load<uint32_t, GR>(pkb + 48);
                        auto dmv = dm.template bit_cast_view<uint16_t>();
                        d16a[mat] = dmv.template select<GR, 2>(0);
                        m16a[mat] = dmv.template select<GR, 2>(1);
                    }
                } else
                if constexpr (SWD) {
#pragma unroll
                    for (int mat = 0; mat < 2; ++mat) { d16a[mat] = d16c[mat]; m16a[mat] = m16c[mat]; }
                } else
                if constexpr (BT && !FOLD) {
#pragma unroll
                    for (int mat = 0; mat < 2; ++mat) {
                        d16a[mat] = gather<uint16_t, GR>(dpl[mat], rows * (uint32_t)(QB * 2) + (uint32_t)(b * 2));
                        m16a[mat] = gather<uint16_t, GR>(mpl[mat], rows * (uint32_t)(QB * 2) + (uint32_t)(b * 2));
                    }
                }
                if constexpr (MS && BT && !MSE && !XF) gu3_fetch<ST2, XL1>(px, pm, xh, xs3, T.tok, k, b + 1 < QB ? b + 1 : b);
                if constexpr (QH2 && !A_QS && !RPF) {
#pragma unroll
                    for (int mat = 0; mat < 2; ++mat)
                        raw0[mat] = xesimd::lsc_load_2d<uint32_t, 8, GR, 1, true, false, QL1, CH::cached>(
                            qsb[mat], (uint32_t)(Q4_ROW_QS - 1), (uint32_t)(GR - 1), (uint32_t)(Q4_ROW_QS - 1), b * 32, 0);
                }
                simd<uint32_t, GR> pk[2][4];
                if constexpr (PKD) {
#pragma unroll
                    for (int mat = 0; mat < 2; ++mat) q4k_pack<GR>(sw[mat][0], sw[mat][1], sw[mat][2], pk[mat]);
                }
                simd<float, GR> nz[2], dmf[2];
#pragma unroll
                for (int mat = 0; mat < 2; ++mat) {
                    simd<uint16_t, GR> d16;
                    if constexpr (FOLD) {
                        d16 = dnx[mat];
                        if (b + 1 < QB) dnx[mat] = gather<uint16_t, GR>(dpl[mat], rows * (uint32_t)(QB * 2) + (uint32_t)((b + 1) * 2));
                    } else if constexpr (BT) d16 = d16a[mat]; else
                    d16 = gather<uint16_t, GR>(dpl[mat], rows * (uint32_t)(QB * 2) + (uint32_t)(b * 2));
                    simd<uint16_t, GR> m16;
                    if constexpr (BT && !FOLD) m16 = m16a[mat]; else
                    m16 = gather<uint16_t, GR>(mpl[mat], rows * (uint32_t)(QB * 2) + (uint32_t)(b * 2));
                    simd<float, GR> dv = convert<float>(simd<half, GR>(d16.template bit_cast_view<half>())) * 16384.0f;
                    nz[mat] = 1.0f;
                    nz[mat].merge(simd<float, GR>(0.0f), dv == 0.0f);
                    simd<float, GR> scur = dv;
                    scur.merge(sprev[mat], dv == 0.0f);
                    dmf[mat] = convert<float>(simd<half, GR>(m16.template bit_cast_view<half>())) / scur;
                    simd<float, GR> ratio = sprev[mat] / scur;
                    sprev[mat] = scur;
                    if constexpr (BT && !FOLD && !A_RES) {
                        ratio.merge(simd<float, GR>(1.0f), simd<uint32_t, GR>((uint32_t)b) == 0u);
                        simd<float, 128> rr = ratio.template replicate<8>();
#pragma unroll
                        for (int g = 0; g < NG; ++g) acc.template select<128, 1>((g * 2 + mat) * 128) *= rr;
                    } else
                    if (!FOLD && !A_RES && b > 0) {
                        simd<float, 128> rr = ratio.template replicate<8>();
#pragma unroll
                        for (int g = 0; g < NG; ++g) acc.template select<128, 1>((g * 2 + mat) * 128) *= rr;
                    }
                }
                if constexpr (SWD) {
#pragma unroll
                    for (int mat = 0; mat < 2; ++mat) {
                        d16c[mat] = gather<uint16_t, GR>(dpl[mat], rows * (uint32_t)(QB * 2) + (uint32_t)(bn1 * 2));
                        m16c[mat] = gather<uint16_t, GR>(mpl[mat], rows * (uint32_t)(QB * 2) + (uint32_t)(bn1 * 2));
                    }
                }
                if constexpr (SWP) {
                    auto ld_qs = [&](int mat, int spn) SYCL_ESIMD_FUNCTION {
                        if constexpr (A_QS) return simd<uint32_t, 128>((uint32_t)(k * 0x01010101 + b * 3 + spn + mat));
                        else return xesimd::lsc_load_2d<uint32_t, 8, GR, 1, true, false, QL1, CH::cached>(
                            qsb[mat], (uint32_t)(Q4_ROW_QS - 1), (uint32_t)(GR - 1), (uint32_t)(Q4_ROW_QS - 1), b * 32 + spn * 8, 0);
                    };
                    auto scl = [&](int mat, int j) SYCL_ESIMD_FUNCTION {
                        if constexpr (A_DEC) return simd<half, 32>(convert<half>(simd<float, 32>(nz[mat][0])));
                        simd<uint32_t, GR> scj, mnj;
                        q4k_scale_min<GR>(sw[mat][0], sw[mat][1], sw[mat][2], j, scj, mnj);
                        simd<float, GR> gj = convert<float>(scj) * nz[mat] * ((j & 1) ? 64.0f : 1024.0f);
                        return simd<half, 32>(convert<half>(gj.template replicate_vs_w_hs<GR, 1, 2, 0>(0)));
                    };
                    auto deq = [&](const simd<uint32_t, 128>& r, int j, int kh, simd<half, 32> s2) SYCL_ESIMD_FUNCTION {
                        if constexpr (A_DQ) { simd<uint32_t, 128> rr = r; simd<half, 256> o = rr.template bit_cast_view<half>(); o.template select<32, 1>(0) = s2; return o; }
                        const uint32_t mk = (j & 1) ? 0x00F000F0u : 0x000F000Fu;
                        simd<uint32_t, 128> p;
                        if (kh) p = (r >> 8) & mk; else p = r & mk;
                        simd<half, 256> hp = p.template bit_cast_view<half>();
                        simd<half, 256> o;
#pragma unroll
                        for (int kp = 0; kp < 8; ++kp) o.template select<32, 1>(kp * 32) = hp.template select<32, 1>(kp * 32) * s2;
                        return o;
                    };
                    simd<uint32_t, 128> raw[2], rawq[2];
                    if constexpr (HPF) { raw[0] = rawn[0]; raw[1] = rawn[1]; }
                    else { raw[0] = ld_qs(0, 0); raw[1] = ld_qs(1, 0); }
                    if constexpr (MS && MSB) {
                        if (BT || b + 1 < QB) gu3_store<ST2>(px, pm, k, (uint32_t)(((0x24924u >> (2 * (b + 1))) & 3u) * XB3));
                        fence<memory_kind::local>();
                        if constexpr (!A_BAR) xesimd::split_barrier<xesimd::split_barrier_action::signal>();
                    }
                    simd<half, 32> s2[2];
                    simd<half, 256> Bc[2], Bn[2];
#pragma unroll
                    for (int mat = 0; mat < 2; ++mat) { s2[mat] = scl(mat, 0); Bc[mat] = deq(raw[mat], 0, 0, s2[mat]); }
#pragma unroll
                    for (int h = 0; h < 16; ++h) {
                        const int j = h >> 1, kh = h & 1, hn = h + 1, jn = hn >> 1, khn = hn & 1;
                        if (hn < 16 && (hn & 3) == 0) { raw[0] = rawq[0]; raw[1] = rawq[1]; }
                        auto nextdq = [&](int mat) SYCL_ESIMD_FUNCTION {
                            if (hn < 16) {
                                if (khn == 0) s2[mat] = scl(mat, jn);
                                Bn[mat] = deq(raw[mat], jn, khn, s2[mat]);
                                if ((hn & 3) == 3 && (hn >> 2) < 3) rawq[mat] = ld_qs(mat, (hn >> 2) + 1);
                            }
                        };
#pragma unroll
                        for (int gh = 0; gh < (NG + 3) / 4; ++gh) {
                            constexpr int GN = NG < 4 ? NG : 4;
                            simd<uint32_t, GN * 64> axx;
                            const uint32_t ao = xbase + (uint32_t)(((j * 2 + kh) * 8 + gh * 4) * 256);
                            if constexpr (A_SLM) axx = (uint32_t)(0x3c003c00u + k + j + kh + gh); else {
                            axx.template select<128, 1>(0) = slm_block_load<uint32_t, 128>(ao);
                            if (GN > 2 && NG - gh * 4 > 2) axx.template select<128, 1>(128) = slm_block_load<uint32_t, 128>(ao + 512u); }
#pragma unroll
                            for (int gg = 0; gg < GN; ++gg)
#pragma unroll
                                for (int mat = 0; mat < 2; ++mat) {
                                    const int ab = ((gh * 4 + gg) * 2 + mat) * 128;
                                    if (gh * 4 + gg >= NG) continue;
                                    if constexpr (A_DP) {
                                        auto au = acc.template select<128, 1>(ab).template bit_cast_view<uint32_t>();
                                        au.template select<64, 1>(0) ^= axx.template select<64, 1>(gg * 64);
                                        au.template select<64, 1>(64) ^= Bc[mat].template bit_cast_view<uint32_t>().template select<64, 1>(0);
                                    } else
                                    acc.template select<128, 1>(ab) = xmx::dpas<8, 8, float, float, half, half>(
                                        simd<float, 128>(acc.template select<128, 1>(ab)), Bc[mat],
                                        simd<half, 128>(axx.template select<64, 1>(gg * 64).template bit_cast_view<half>()));
                                }
                        }
                        nextdq(0); nextdq(1);
                        if (hn < 16) { Bc[0] = Bn[0]; Bc[1] = Bn[1]; }
                    }
                } else
#pragma unroll
                for (int sp = 0; sp < 4; ++sp) {
                    simd<uint32_t, 128> raw[2];           // [8 words][16 rows]: qs bytes 32 sp .. 32 sp + 31
                    if constexpr (A_QS) {
                        raw[0] = (uint32_t)(k * 0x01010101 + b * 3 + sp); raw[1] = (uint32_t)(k * 0x01030101 + b + sp);
                    } else if constexpr (RPF) {
#pragma unroll
                        for (int mat = 0; mat < 2; ++mat) {
                            raw[mat] = rawn[mat];
                            const int nb = sp < 3 ? b : b + 1, nsp = sp < 3 ? sp + 1 : 0;
                            if (nb < QB)
                                rawn[mat] = xesimd::lsc_load_2d<uint32_t, 8, GR, 1, true, false, CH::cached, CH::cached>(
                                    qsb[mat], (uint32_t)(Q4_ROW_QS - 1), (uint32_t)(GR - 1), (uint32_t)(Q4_ROW_QS - 1),
                                    nb * 32 + nsp * 8, 0);
                        }
                    } else if ((QH || QH2) && sp == 0) {
                        raw[0] = raw0[0]; raw[1] = raw0[1];
                    } else
#pragma unroll
                    for (int mat = 0; mat < 2; ++mat)
                        raw[mat] = xesimd::lsc_load_2d<uint32_t, 8, GR, 1, true, false, QL1, CH::cached>(
                            qsb[mat], (uint32_t)(Q4_ROW_QS - 1), (uint32_t)(GR - 1), (uint32_t)(Q4_ROW_QS - 1),
                            b * 32 + sp * 8, 0);
                    if constexpr (W2L && !A_DEC) {
                        if (sp == 1) {
#pragma unroll
                            for (int mat = 0; mat < 2; ++mat)
                                sw[mat][2] = gather<uint32_t, GR>(scb[mat], rows * (uint32_t)(QB * 12) + (uint32_t)(b * 12 + 8));
                        }
                    }
                    if constexpr (PFS && !A_DEC) {
                        if (sp == 1) {
                            const int bn = b + 1 < QB ? b + 1 : b;
#pragma unroll
                            for (int mat = 0; mat < 2; ++mat) {
                                xesimd::lsc_prefetch<uint32_t, 1, lsc_data_size::u32, CH::cached, CH::cached, GR>(
                                    scb[mat], rows * (uint32_t)(QB * 12) + (uint32_t)(bn * 12));
                                xesimd::lsc_prefetch<uint16_t, 1, lsc_data_size::u16, CH::cached, CH::cached, GR>(
                                    dpl[mat], rows * (uint32_t)(QB * 2) + (uint32_t)(bn * 2));
                                xesimd::lsc_prefetch<uint16_t, 1, lsc_data_size::u16, CH::cached, CH::cached, GR>(
                                    mpl[mat], rows * (uint32_t)(QB * 2) + (uint32_t)(bn * 2));
                            }
                        }
                    }
                    if constexpr (SLR && !FTOP) {
                        if (sp == FG + 1) f_store();
                    }
                    if constexpr (MS && MSB) {
                        if (sp == 0) {
                            if (BT || b + 1 < QB) gu3_store<ST2>(px, pm, k, (uint32_t)(((0x24924u >> (2 * (b + 1))) & 3u) * XB3));
                            if constexpr (FTOP) f_store();
                            fence<memory_kind::local>();
                            if constexpr (!A_BAR) xesimd::split_barrier<xesimd::split_barrier_action::signal>();
                        }
                    }
                    if constexpr (SLR && !FTOP) {
                        if (sp == FG) f_issue(bn1);
                    }
#pragma unroll
                    for (int s = 0; s < 2; ++s) {
                        const int j = sp * 2 + s;
                        simd<half, 256> B[2][2];          // [mat][k-half]
#pragma unroll
                        for (int mat = 0; mat < 2; ++mat) {
                            simd<half, 32> s2;
                            if constexpr (A_DEC) s2 = convert<half>(simd<float, 32>(nz[mat][0])); else {
                            simd<uint32_t, GR> scj, mnj;
                            if constexpr (PKD) q4k_pk_get<GR>(pk[mat], j, scj, mnj); else q4k_scale_min<GR>(sw[mat][0], sw[mat][1], sw[mat][2], j, scj, mnj);
                            simd<float, GR> gj = convert<float>(scj) * nz[mat] * (s ? 64.0f : 1024.0f);
                            s2 = convert<half>(gj.template replicate_vs_w_hs<GR, 1, 2, 0>(0)); }
                            if constexpr (A_DQ) {
                                B[mat][0] = raw[mat].template bit_cast_view<half>();
                                B[mat][1] = raw[mat].template bit_cast_view<half>();
                                if constexpr (!A_DEC) B[mat][1].template select<32, 1>(0) = s2;
                                continue;
                            }
                            const uint32_t mk = s ? 0x00F000F0u : 0x000F000Fu;
                            simd<uint32_t, 128> p0 = raw[mat] & mk;
                            simd<uint32_t, 128> p1 = (raw[mat] >> 8) & mk;
                            if constexpr (Q5) {
                                simd<uint32_t, 128> hb = qhr[mat] >> (uint32_t)j;
                                const uint32_t hs = s ? 8u : 4u;
                                p0 |= (hb & 0x00010001u) << hs;
                                p1 |= ((hb >> 8) & 0x00010001u) << hs;
                            }
                            simd<half, 256> h0 = p0.template bit_cast_view<half>();
                            simd<half, 256> h1 = p1.template bit_cast_view<half>();
#pragma unroll
                            for (int kp = 0; kp < 8; ++kp) {
                                B[mat][0].template select<32, 1>(kp * 32) = h0.template select<32, 1>(kp * 32) * s2;
                                B[mat][1].template select<32, 1>(kp * 32) = h1.template select<32, 1>(kp * 32) * s2;
                            }
                        }
#pragma unroll
                        for (int kh = 0; kh < 2; ++kh)
#pragma unroll
                            for (int gh = 0; gh < (NG + 3) / 4; ++gh) {
                                constexpr int GN = NG < 4 ? NG : 4;
                                simd<uint32_t, GN * 64> axx;      // GN groups x [8 pairs][16 k]
                                const uint32_t ao = xbase + (uint32_t)(((j * 2 + kh) * 8 + gh * 4) * 256);
                                if constexpr (A_SLM) axx = (uint32_t)(0x3c003c00u + k + j + kh + gh); else {
                                axx.template select<128, 1>(0) = slm_block_load<uint32_t, 128>(ao);
                                if constexpr (GN > 2) axx.template select<128, 1>(128) = slm_block_load<uint32_t, 128>(ao + 512u); }
#pragma unroll
                                for (int gg = 0; gg < GN; ++gg)
#pragma unroll
                                    for (int mat = 0; mat < 2; ++mat) {
                                        const int ab = ((gh * 4 + gg) * 2 + mat) * 128;
                                        if constexpr (A_DP) {
                                            auto au = acc.template select<128, 1>(ab).template bit_cast_view<uint32_t>();
                                            au ^= B[mat][kh].template bit_cast_view<uint32_t>();
                                            au.template select<64, 1>(0) ^= axx.template select<64, 1>(gg * 64);
                                        } else
                                        acc.template select<128, 1>(ab) = xmx::dpas<8, 8, float, float, half, half>(
                                            simd<float, 128>(acc.template select<128, 1>(ab)), B[mat][kh],
                                            simd<half, 128>(axx.template select<64, 1>(gg * 64).template bit_cast_view<half>()));
                                    }
                            }
                    }
                    if constexpr (MS && !MSB) {
                        if (sp == MSP) {
                            if (b + 1 < QB) gu3_store<ST2>(px, pm, k, (uint32_t)(((0x24924u >> (2 * (b + 1))) & 3u) * XB3));
                            fence<memory_kind::local>();
                            if constexpr (!A_BAR) xesimd::split_barrier<xesimd::split_barrier_action::signal>();
                        }
                    }
                }
                if constexpr (SLR && !FTOP && FG == 3) f_store();
                simd<uint32_t, 128> bm[2];                 // min-term B: [8 k-pairs][16 rows] bf16 (m_2p, m_2p+1)
                if constexpr (A_DEC) { bm[0] = 0x3f803f80u; bm[1] = 0x3f803f80u; } else
#pragma unroll
                for (int mat = 0; mat < 2; ++mat)
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        simd<uint32_t, GR> s0, m0, s1, m1;
                        if constexpr (PKD) q4k_pk_get<GR>(pk[mat], 2 * p, s0, m0); else q4k_scale_min<GR>(sw[mat][0], sw[mat][1], sw[mat][2], 2 * p, s0, m0);
                        if constexpr (PKD) q4k_pk_get<GR>(pk[mat], 2 * p + 1, s1, m1); else q4k_scale_min<GR>(sw[mat][0], sw[mat][1], sw[mat][2], 2 * p + 1, s1, m1);
                        simd<float, GR> f0 = convert<float>(m0), f1 = convert<float>(m1);
                        simd<uint32_t, GR> pr = (f0.template bit_cast_view<uint32_t>() >> 16) |
                                                (f1.template bit_cast_view<uint32_t>() & 0xFFFF0000u);   // exact bf16
                        bm[mat].template select<GR, 1>(p * GR) = pr;
                        bm[mat].template select<GR, 1>((p + 4) * GR) = pr;
                    }
                if constexpr (SWS && !A_DEC) {
#pragma unroll
                    for (int mat = 0; mat < 2; ++mat)
#pragma unroll
                        for (int w = 0; w < 3; ++w)
                            swc[mat][w] = gather<uint32_t, GR>(scb[mat], rows * (uint32_t)(QB * 12) + (uint32_t)(bn1 * 12 + w * 4));
                }
                simd<float, GR> rn[2], dmr[2];
                bool fr = false;
                if constexpr (FOLD) {
                    fr = b + 1 < QB;
                    if (fr) {
#pragma unroll
                        for (int mat = 0; mat < 2; ++mat) {
                            simd<float, GR> dvn = convert<float>(simd<half, GR>(dnx[mat].template bit_cast_view<half>())) * 16384.0f;
                            simd<float, GR> snext = dvn;
                            snext.merge(sprev[mat], dvn == 0.0f);
                            rn[mat] = sprev[mat] / snext;
                            dmr[mat] = dmf[mat] * rn[mat];
                        }
                    }
                }
                constexpr bool MBAT = MIN2 && (OPT & 4096) != 0;   // min term: 4 dpas into separate temps, then 4 updates
                if constexpr (MBAT) {
#pragma unroll
                    for (int g2 = 0; g2 < NG; g2 += 2) {
                        simd<uint32_t, 128> m01 = slm_block_load<uint32_t, 128>(xbase + 32768u + (uint32_t)(g2 * 256));
                        simd<float, 512> mt4;
#pragma unroll
                        for (int gg = 0; gg < 2; ++gg)
#pragma unroll
                            for (int mat = 0; mat < 2; ++mat)
                                mt4.template select<128, 1>((gg * 2 + mat) * 128) = xmx::dpas<8, 8, float, bf16, bf16>(
                                    simd<bf16, 256>(bm[mat].template bit_cast_view<bf16>()),
                                    simd<bf16, 128>(m01.template select<64, 1>(gg * 64).template bit_cast_view<bf16>()));
#pragma unroll
                        for (int gg = 0; gg < 2; ++gg)
#pragma unroll
                            for (int mat = 0; mat < 2; ++mat) {
                                const int ab = ((g2 + gg) * 2 + mat) * 128;
                                simd<float, 128> mt = mt4.template select<128, 1>((gg * 2 + mat) * 128);
                                if constexpr (FOLD) {
                                    if (fr) acc.template select<128, 1>(ab) = acc.template select<128, 1>(ab) * rn[mat].template replicate<8>() - mt * dmr[mat].template replicate<8>();
                                    else acc.template select<128, 1>(ab) -= mt * dmf[mat].template replicate<8>();
                                } else
                                acc.template select<128, 1>(ab) -= mt * dmf[mat].template replicate<8>();
                            }
                    }
                } else if constexpr (!A_MIN)
#pragma unroll
                for (int g = 0; g < NG; ++g) {
                    simd<uint32_t, 64> m0 = slm_block_load<uint32_t, 64>(xbase + 32768u + (uint32_t)(g * 256));
                    simd<uint32_t, 64> m1;
                    if constexpr (!MIN2) m1 = slm_block_load<uint32_t, 64>(xbase + 32768u + 2048u + (uint32_t)(g * 256));
#pragma unroll
                    for (int mat = 0; mat < 2; ++mat) {
                        const int ab = (g * 2 + mat) * 128;
                        simd<bf16, 256> bb = bm[mat].template bit_cast_view<bf16>();
                        simd<float, 128> mt = xmx::dpas<8, 8, float, bf16, bf16>(bb, simd<bf16, 128>(m0.template bit_cast_view<bf16>()));
                        if constexpr (!MIN2) mt = xmx::dpas<8, 8, float, float, bf16, bf16>(mt, bb, simd<bf16, 128>(m1.template bit_cast_view<bf16>()));
                        if constexpr (FOLD) {
                            if (fr) acc.template select<128, 1>(ab) = acc.template select<128, 1>(ab) * rn[mat].template replicate<8>() - mt * dmr[mat].template replicate<8>();
                            else acc.template select<128, 1>(ab) -= mt * dmf[mat].template replicate<8>();
                        } else
                        acc.template select<128, 1>(ab) -= mt * dmf[mat].template replicate<8>();
                    }
                }
                if constexpr (HPF) {
                    if (b + 1 < QB) {
#pragma unroll
                        for (int mat = 0; mat < 2; ++mat)
                            rawn[mat] = xesimd::lsc_load_2d<uint32_t, 8, GR, 1, true, false, QL1, CH::cached>(
                                qsb[mat], (uint32_t)(Q4_ROW_QS - 1), (uint32_t)(GR - 1), (uint32_t)(Q4_ROW_QS - 1), (b + 1) * 32, 0);
                    }
                }
                if constexpr (MS && MSE) { if (b + 2 < QB) gu3_fetch<ST2, XL1>(px, pm, xh, xs3, T.tok, k, b + 2); }
                if constexpr (!A_STG && !MS) {
                if constexpr (!A_BAR) xesimd::split_barrier<xesimd::split_barrier_action::wait>();
                if constexpr (SPLIT) {
                    if (b + 2 < QB) gu3_store<ST2>(px, pm, k, (uint32_t)(((0x24924u >> (2 * (b + 2))) & 3u) * XB3));
                    if (b + 3 < QB) gu3_fetch<ST2, XL1>(px, pm, xh, xs3, T.tok, k, b + 3);
                } else if (b + 2 < QB) {
                    if constexpr (!EF) gu3_fetch<ST2, XL1>(px, pm, xh, xs3, T.tok, k, b + 2);
                    gu3_store<ST2>(px, pm, k, (uint32_t)(((0x24924u >> (2 * (b + 2))) & 3u) * XB3));
                }
                fence<memory_kind::local>();
                if constexpr (!A_BAR) xesimd::split_barrier<xesimd::split_barrier_action::signal>();
                }
            }
            };
            if (ng > 4) run(std::integral_constant<int, 8>{});
            else if (ng > 2) run(std::integral_constant<int, 4>{});
            else run(std::integral_constant<int, 2>{});
            xesimd::split_barrier<xesimd::split_barrier_action::wait>();
            const int st = T.st;
            const uint32_t hgt = (uint32_t)(T.nv - 1);
            const int cA = (i0 / 32) * 16 + ((i0 % 32) / 16) * (ACT16 ? 8 : 4);
            constexpr int cBo = ACT16 ? 4 : 8;
            simd<uint32_t, 64> tokv = T.tok;
#pragma unroll
            for (int g = 0; g < 8; ++g) {
                if (g < ng) {
                    simd<float, 8> ivt = gather<float, 8>(xinv, tokv.template select<8, 1>(g * 8) * 4u);
                    simd<float, 128> gv = acc.template select<128, 1>((g * 2 + 0) * 128) * sprev[0].template replicate<8>();
                    simd<float, 128> uv = acc.template select<128, 1>((g * 2 + 1) * 128) * sprev[1].template replicate<8>();
#pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        const float iv = ivt[t];
                        gv.template select<16, 1>(t * 16) *= iv;
                        uv.template select<16, 1>(t * 16) *= iv;
                    }
                    if constexpr (DBG) {
#pragma unroll
                        for (int t = 0; t < 8; ++t)
                            if (g * 8 + t < T.nv) {
                                block_store<float, 16>(dbg + (size_t)(st + g * 8 + t) * 1024 + i0, gv.template select<16, 1>(t * 16));
                                block_store<float, 16>(dbg + (size_t)(st + g * 8 + t) * 1024 + 512 + i0, uv.template select<16, 1>(t * 16));
                            }
                    }
                    simd<float, 128> av;
                    if constexpr (A_EPI) av = gv + uv; else
                    av = gv / (1.0f + exp(-gv)) * uv;
                    simd<uint16_t, 128> ab = f2bf<128>(av);
                    simd<float, 128> af = bf2f<128>(ab);
                    auto am = ab.template bit_cast_view<uint16_t, 8, 16>();
                    simd<uint32_t, 32> ca, cb;            // [8 pairs][4 words]
                    auto cam = ca.template bit_cast_view<uint32_t, 8, 4>();
                    auto cbm = cb.template bit_cast_view<uint32_t, 8, 4>();
                    cam = convert<uint32_t>(simd<uint16_t, 32>(am.template select<8, 1, 4, 4>(0, 0))) |
                          (convert<uint32_t>(simd<uint16_t, 32>(am.template select<8, 1, 4, 4>(0, 2))) << 16);
                    cbm = convert<uint32_t>(simd<uint16_t, 32>(am.template select<8, 1, 4, 4>(0, 1))) |
                          (convert<uint32_t>(simd<uint16_t, 32>(am.template select<8, 1, 4, 4>(0, 3))) << 16);
                    xesimd::lsc_store_2d<uint32_t, 4, 8, CH::none, CH::none>((uint32_t*)(act + (size_t)st * FFN),
                        (uint32_t)(FFN * 2 - 1), hgt, (uint32_t)(FFN * 2 - 1), cA, g * 8, ca);
                    xesimd::lsc_store_2d<uint32_t, 4, 8, CH::none, CH::none>((uint32_t*)(act + (size_t)st * FFN),
                        (uint32_t)(FFN * 2 - 1), hgt, (uint32_t)(FFN * 2 - 1), cA + cBo, g * 8, cb);
                    auto afm = af.template bit_cast_view<float, 8, 16>();
                    simd<float, 64> h8 = afm.template select<8, 1, 8, 1>(0, 0) + afm.template select<8, 1, 8, 1>(0, 8);
                    auto h8m = h8.template bit_cast_view<float, 8, 8>();
                    simd<float, 32> h4 = h8m.template select<8, 1, 4, 1>(0, 0) + h8m.template select<8, 1, 4, 1>(0, 4);
                    auto h4m = h4.template bit_cast_view<float, 8, 4>();
                    simd<float, 16> h2 = h4m.template select<8, 1, 2, 1>(0, 0) + h4m.template select<8, 1, 2, 1>(0, 2);
                    simd<float, 8> h1 = h2.template select<8, 2>(0) + h2.template select<8, 2>(1);
                    simd<uint32_t, 8> tl(0u, 1u);
                    simd_mask<8> lv = (tl + (uint32_t)(g * 8)) < (uint32_t)T.nv;
                    simd<uint32_t, 8> ao = ((tl + (uint32_t)(st + g * 8)) * (uint32_t)(FFN / 16) + (uint32_t)(i0 / 16)) * 4u;
                    scatter<float, 8>(asum, ao, h1, lv);
                }
            }
        });
    });
}

constexpr int IQ4_ROW = 8 * 136;                         // 1088 B per IQ4_XS row (2048 values)
constexpr long long IQ4_EXP = (long long)FFN * IQ4_ROW;  // 557056 B per expert
constexpr int KV_IQ4NL[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// ============================ v1 gate/up (12-08 MoE round, LAIATH_MOE_PF_V1) ============================
// thread = one tile x 16 ffn rows of gate AND up, 256 GRF, MMA A = x rows of 8 pairs ([8 pairs][16 k] f16 from SLM),
// B = the IQ4_XS code pairs of the 16 weight rows ([8 k-pairs][16 rows] f16, from a 256-entry byte -> (kv[lo],
// kv[hi]) table in SLM; the codes are exact in f16). x enters as f16(RNE) of x * 2^e_t (one power of two per token,
// max |x * 2^e_t| < 2^15), d * (ls - 32) per row is applied in f32 after each 32-element sub-block, acc * 2^-e_t at
// the end. act / asum in the v1 down layout (q4m_pfv1::launch_down_q5k_v1<false>).
constexpr int XBI = 16384;                                 // SLM bytes per x buffer

// x prep: thread = one token row; xh f16 bits of x * 2^e in the IQ4_XS sub-block pair order (word j = (x[j],
// x[j + 16]), j < 16), xinv[t] = 2^-e.
sycl::event launch_xprep_iq4_v1(sycl::queue& q, const float* x, uint16_t* xh, float* xinv, int m,
                                uint32_t* cz = nullptr) {
    sycl::ext::oneapi::experimental::properties props{sycl::ext::intel::experimental::grf_size<256>};
    const size_t items = ((size_t)m + 7) / 8 * 8;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(items, 8), props, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const int t = (int)it.get_global_id(0);
            if (t >= m) return;
            if (cz) {
                block_store<uint32_t, 64>(cz + (size_t)t * 64, simd<uint32_t, 64>(0u));
                if (t == 0) block_store<uint32_t, 16>(cz + (size_t)m * 64, simd<uint32_t, 16>(0u));
            }
            simd<float, HIDDEN> v;
#pragma unroll
            for (int c = 0; c < HIDDEN / 128; ++c)
                v.template select<128, 1>(c * 128) = block_load<float, 128>(x + (size_t)t * HIDDEN + c * 128);
            simd<float, HIDDEN> av = abs(v);
            simd<float, 256> mx = av.template select<256, 1>(0);
#pragma unroll
            for (int c = 1; c < HIDDEN / 256; ++c) mx = max<float, 256>(mx, simd<float, 256>(av.template select<256, 1>(c * 256)));
            float mxs = hmax<float>(mx);
            uint32_t mb = sycl::bit_cast<uint32_t>(mxs);
            int ex = (int)((mb >> 23) & 0xFFu);
            int se = 127;
            if (ex > 0 && ex < 255) { se = 127 + 14 - (ex - 127); se = se > 254 ? 254 : se; }  // ex <= 254 -> se >= 14: no low clamp
            const float s = sycl::bit_cast<float>((uint32_t)se << 23);
            const float sinv = sycl::bit_cast<float>((uint32_t)(254 - se) << 23);
            v = v * s;
            simd<half, HIDDEN> hv = convert<half>(v);
            simd<half, HIDDEN> o;
            auto hm = hv.template bit_cast_view<half, HIDDEN / 32, 32>();
            auto om = o.template bit_cast_view<half, HIDDEN / 32, 32>();
            om.template select<HIDDEN / 32, 1, 16, 2>(0, 0) = hm.template select<HIDDEN / 32, 1, 16, 1>(0, 0);
            om.template select<HIDDEN / 32, 1, 16, 2>(0, 1) = hm.template select<HIDDEN / 32, 1, 16, 1>(0, 16);
            simd<uint16_t, HIDDEN> ob = o.template bit_cast_view<uint16_t>();
#pragma unroll
            for (int c = 0; c < HIDDEN / 256; ++c)
                block_store<uint16_t, 256>(xh + (size_t)t * HIDDEN + c * 256, ob.template select<256, 1>(c * 256));
            simd<float, 1> iv = sinv;
            block_store<float, 1>(xinv + t, iv);
        });
    });
}

ESIMD_INLINE void gi_fetch(simd<uint32_t, 128> (&px)[2], const uint16_t* xh, simd<uint32_t, TN> tok, int k, int bb) {
    simd<uint32_t, 16> c(0u, 1u);
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const uint32_t t = tok[2 * k + u];
        px[u] = xesimd::lsc_gather<uint32_t, 8, lsc_data_size::u32, CH::cached, CH::cached, 16, uint32_t>(
            (const uint32_t*)xh, c * 32u + (t * (uint32_t)(HIDDEN * 2) + (uint32_t)(bb * 512)));
    }
}
ESIMD_INLINE void gi_store(simd<uint32_t, 128> (&px)[2], int k, uint32_t base) {
    simd<uint32_t, 16> c(0u, 1u);
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int t = 2 * k + u, g = t >> 3, tl = t & 7;
        xesimd::lsc_slm_scatter<uint32_t, 8, lsc_data_size::u32, 16>(c * 1024u + (base + (uint32_t)(g * 256 + tl * 32)), px[u]);
    }
}

// OPT bits (moe2): 1 = sp loop unrolled, 2 = triple-buffered x with a split barrier.
template <int OPT = 0>
sycl::event launch_gate_up_iq4_v1_t(sycl::queue& q, const uint8_t* gate, const uint8_t* up, const uint16_t* xh,
                              const float* xinv, const int* tiles, const int* list, const int* meta, uint16_t* act,
                              float* asum, int maxt) {
    sycl::ext::oneapi::experimental::properties props{sycl::ext::intel::experimental::grf_size<256>};
    const size_t items = (size_t)maxt * (FFN / GR);
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(items, 16), props, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const int gid = (int)it.get_global_id(0);
            const int ti = gid / (FFN / GR);
            if (ti >= meta[0]) return;                     // work-group uniform
            const int i0 = (gid % (FFN / GR)) * GR;
            const int k = (int)it.get_local_id(0);
            constexpr bool SB3 = (OPT & 2) != 0;
            constexpr uint32_t TBL = (SB3 ? 3 : 2) * XBI;
            slm_init<(SB3 ? 3 : 2) * XBI + 1024>();
            {   // byte -> (f16 kv[lo], f16 kv[hi]); thread k writes bytes 16 k .. 16 k + 15
                simd<float, 16> kf;
#pragma unroll
                for (int i = 0; i < 16; ++i) kf[i] = (float)KV_IQ4NL[i];
                simd<half, 16> khf = convert<half>(kf);
                simd<uint16_t, 16> kh = khf.template bit_cast_view<uint16_t>();
                simd<uint32_t, 16> lo = convert<uint32_t>(kh);
                simd<uint32_t, 16> hi((uint32_t)kh[k] << 16);
                slm_block_store<uint32_t, 16>(TBL + (uint32_t)k * 64u, lo | hi);
            }
            TileTok T = load_tile(tiles, list, ti);
            const int ng = (T.nv + 7) / 8;
            simd<uint32_t, TN> tok = T.pid >> 3;
            const uint8_t* wb[2] = {gate + (size_t)T.e * IQ4_EXP + (size_t)i0 * IQ4_ROW,
                                    up + (size_t)T.e * IQ4_EXP + (size_t)i0 * IQ4_ROW};
            simd<uint32_t, GR> roff = simd<uint32_t, GR>(0u, 1u) * (uint32_t)IQ4_ROW;
            simd<uint32_t, 128> px[2];
            gi_fetch(px, xh, tok, k, 0);
            gi_store(px, k, 0u);
            if constexpr (SB3) {
                gi_fetch(px, xh, tok, k, 1);
                gi_store(px, k, (uint32_t)XBI);
                barrier();
                gi_fetch(px, xh, tok, k, 2);
                xesimd::split_barrier<xesimd::split_barrier_action::signal>();
            } else {
                barrier();
            }
            simd<float, 1024> acc = 0.0f;                  // (g * 2 + mat) * 128 + t * 16 + n
#pragma unroll 1
            for (int b = 0; b < 8; ++b) {
                const uint32_t xbase = SB3 ? (uint32_t)((b % 3) * XBI) : (uint32_t)((b & 1) * XBI);
                if (!SB3 && b + 1 < 8) gi_fetch(px, xh, tok, k, b + 1);
                simd<float, GR> dfl[2];
                simd<uint32_t, GR> shw[2], slw[2];
#pragma unroll
                for (int mat = 0; mat < 2; ++mat) {
                    simd<uint32_t, GR> w0 = gather<uint32_t, GR>((const uint32_t*)wb[mat], roff + (uint32_t)(b * 136));
                    slw[mat] = gather<uint32_t, GR>((const uint32_t*)wb[mat], roff + (uint32_t)(b * 136 + 4));
                    simd<uint16_t, GR> d16 = convert<uint16_t>(w0 & 0xFFFFu);
                    dfl[mat] = convert<float>(simd<half, GR>(d16.template bit_cast_view<half>()));
                    shw[mat] = w0 >> 16;
                }
#pragma unroll (OPT & 1 ? 4 : 1)
                for (int sp = 0; sp < 4; ++sp) {
                    simd<uint32_t, 128> raw[2];           // [8 words][16 rows]: qs bytes 32 sp .. 32 sp + 31 of block b
#pragma unroll
                    for (int mat = 0; mat < 2; ++mat)
                        raw[mat] = xesimd::lsc_load_2d<uint32_t, 8, GR, 1, true, false, CH::cached, CH::cached>(
                            (const uint32_t*)wb[mat], (uint32_t)(IQ4_ROW - 1), (uint32_t)(GR - 1), (uint32_t)(IQ4_ROW - 1),
                            b * 34 + 2 + sp * 8, 0);
#pragma unroll
                    for (int s = 0; s < 2; ++s) {
                        const int ib = sp * 2 + s;          // sub-block in the block
                        const int j = b * 8 + ib;           // sub-block in the row (x SLM c = j % 8 * 2 + kh)
                        simd<half, 256> B[2][2];
                        simd<float, GR> dl[2];
#pragma unroll
                        for (int mat = 0; mat < 2; ++mat) {
                            simd<uint32_t, GR> ls = ((slw[mat] >> (uint32_t)(4 * ib)) & 0xFu) | (((shw[mat] >> (uint32_t)(2 * ib)) & 3u) << 4);
                            dl[mat] = dfl[mat] * (convert<float>(simd<int, GR>(ls)) - 32.0f);
#pragma unroll
                            for (int kh = 0; kh < 2; ++kh) {
                                simd<uint32_t, 128> bw;
#pragma unroll
                                for (int kp = 0; kp < 8; kp += 2) {
                                    simd<uint32_t, 2 * GR> ix;
#pragma unroll
                                    for (int u = 0; u < 2; ++u) {
                                        const int byte = kh * 8 + kp + u;
                                        simd<uint32_t, GR> w = raw[mat].template select<GR, 1>((s * 4 + byte / 4) * GR);
                                        ix.template select<GR, 1>(u * GR) = (w >> (uint32_t)(8 * (byte & 3))) & 0xFFu;
                                    }
                                    bw.template select<2 * GR, 1>(kp * GR) = slm_gather<uint32_t, 2 * GR>(ix * 4u + TBL);
                                }
                                B[mat][kh] = bw.template bit_cast_view<half>();
                            }
                        }
                        simd<uint32_t, 256> axx[2];       // [k-half] 4 groups x [8 pairs][16 k]
#pragma unroll
                        for (int kh = 0; kh < 2; ++kh) {
                            axx[kh].template select<128, 1>(0) = slm_block_load<uint32_t, 128>(xbase + (uint32_t)(((ib * 2 + kh) * 4) * 256));
                            if (ng > 2) axx[kh].template select<128, 1>(128) = slm_block_load<uint32_t, 128>(xbase + (uint32_t)(((ib * 2 + kh) * 4 + 2) * 256));
                        }
#pragma unroll
                        for (int g = 0; g < 4; ++g)
                            if (g < ng)
#pragma unroll
                                for (int mat = 0; mat < 2; ++mat) {
                                    const int ab = (g * 2 + mat) * 128;
                                    simd<float, 128> tp = xmx::dpas<8, 8, float, half, half>(B[mat][0], simd<half, 128>(axx[0].template select<64, 1>(g * 64).template bit_cast_view<half>()));
                                    tp = xmx::dpas<8, 8, float, float, half, half>(tp, B[mat][1], simd<half, 128>(axx[1].template select<64, 1>(g * 64).template bit_cast_view<half>()));
                                    acc.template select<128, 1>(ab) += tp * dl[mat].template replicate<8>();
                                }
                        (void)j;
                    }
                }
                if constexpr (SB3) {
                    xesimd::split_barrier<xesimd::split_barrier_action::wait>();
                    if (b + 2 < 8) gi_store(px, k, (uint32_t)(((b + 2) % 3) * XBI));
                    if (b + 3 < 8) gi_fetch(px, xh, tok, k, b + 3);
                    fence<memory_kind::local>();
                    xesimd::split_barrier<xesimd::split_barrier_action::signal>();
                } else {
                    if (b + 1 < 8) gi_store(px, k, (uint32_t)(((b + 1) & 1) * XBI));
                    barrier();
                }
            }
            if constexpr (SB3) xesimd::split_barrier<xesimd::split_barrier_action::wait>();
            // * 2^-e_t, SwiGLU -> bf16 act rows (2D stores clipped at the tile end, v1 down order), 16-column sums.
            simd<float, TN> ivt = gather<float, TN>(xinv, tok * 4u);
            const int st = (int)T.pc[0];
            const uint32_t hgt = (uint32_t)(T.nv - 1);
            const int cA = (i0 / 32) * 16 + ((i0 % 32) / 16) * 4;
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                if (g < ng) {
                    simd<float, 128> gv = acc.template select<128, 1>((g * 2 + 0) * 128);
                    simd<float, 128> uv = acc.template select<128, 1>((g * 2 + 1) * 128);
#pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        const float iv = ivt[g * 8 + t];
                        gv.template select<16, 1>(t * 16) *= iv;
                        uv.template select<16, 1>(t * 16) *= iv;
                    }
                    simd<float, 128> av = gv / (1.0f + exp(-gv)) * uv;
                    simd<uint16_t, 128> ab = f2bf<128>(av);
                    simd<float, 128> af = bf2f<128>(ab);
                    auto am = ab.template bit_cast_view<uint16_t, 8, 16>();
                    simd<uint32_t, 32> ca, cb;
                    auto cam = ca.template bit_cast_view<uint32_t, 8, 4>();
                    auto cbm = cb.template bit_cast_view<uint32_t, 8, 4>();
                    cam = convert<uint32_t>(simd<uint16_t, 32>(am.template select<8, 1, 4, 4>(0, 0))) |
                          (convert<uint32_t>(simd<uint16_t, 32>(am.template select<8, 1, 4, 4>(0, 2))) << 16);
                    cbm = convert<uint32_t>(simd<uint16_t, 32>(am.template select<8, 1, 4, 4>(0, 1))) |
                          (convert<uint32_t>(simd<uint16_t, 32>(am.template select<8, 1, 4, 4>(0, 3))) << 16);
                    xesimd::lsc_store_2d<uint32_t, 4, 8, CH::none, CH::none>((uint32_t*)(act + (size_t)st * FFN),
                        (uint32_t)(FFN * 2 - 1), hgt, (uint32_t)(FFN * 2 - 1), cA, g * 8, ca);
                    xesimd::lsc_store_2d<uint32_t, 4, 8, CH::none, CH::none>((uint32_t*)(act + (size_t)st * FFN),
                        (uint32_t)(FFN * 2 - 1), hgt, (uint32_t)(FFN * 2 - 1), cA + 8, g * 8, cb);
                    auto afm = af.template bit_cast_view<float, 8, 16>();
                    simd<float, 64> h8 = afm.template select<8, 1, 8, 1>(0, 0) + afm.template select<8, 1, 8, 1>(0, 8);
                    auto h8m = h8.template bit_cast_view<float, 8, 8>();
                    simd<float, 32> h4 = h8m.template select<8, 1, 4, 1>(0, 0) + h8m.template select<8, 1, 4, 1>(0, 4);
                    auto h4m = h4.template bit_cast_view<float, 8, 4>();
                    simd<float, 16> h2 = h4m.template select<8, 1, 2, 1>(0, 0) + h4m.template select<8, 1, 2, 1>(0, 2);
                    simd<float, 8> h1 = h2.template select<8, 2>(0) + h2.template select<8, 2>(1);
                    simd<uint32_t, 8> tl(0u, 1u);
                    simd_mask<8> lv = (tl + (uint32_t)(g * 8)) < (uint32_t)T.nv;
                    simd<uint32_t, 8> ao = ((tl + (uint32_t)(st + g * 8)) * (uint32_t)(FFN / 16) + (uint32_t)(i0 / 16)) * 4u;
                    scatter<float, 8>(asum, ao, h1, lv);
                }
            }
        });
    });
}
sycl::event launch_gate_up_iq4_v1(sycl::queue& q, const uint8_t* gate, const uint8_t* up, const uint16_t* xh,
                              const float* xinv, const int* tiles, const int* list, const int* meta, uint16_t* act,
                              float* asum, int maxt) {
    return launch_gate_up_iq4_v1_t<0>(q, gate, up, xh, xinv, tiles, list, meta, act, asum, maxt);
}


// OLDACT: act / asum in the round-P1/P2 layout (sub-block words 2i, 2i + 1 = column pairs (4i, 4i + 2), (4i + 1,
// 4i + 3); asum per 8 columns); else the v1 layout (words i, 8 + i; asum per 16 columns).
// down v1 (Q5_K): thread = one tile x 32 output rows. acc ((g * 2 + hr) * 128) + t * 16 + n: g = 8-pair group, hr =
// 16-row half, t pair in the group, n row lane.
template <bool OLDACT>
sycl::event launch_down_q5k_v1(sycl::queue& q, const uint16_t* dd, const uint16_t* dmn, const uint8_t* scales,
                           const uint8_t* qh, const uint8_t* qs, const uint16_t* act, const float* asum,
                           const int* tiles, const int* meta, float* down, int maxt) {
    sycl::ext::oneapi::experimental::properties props{sycl::ext::intel::experimental::grf_size<256>};
    const size_t items = (size_t)maxt * (HIDDEN / 32);
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(items, 16), props, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const int gid = (int)it.get_global_id(0);
            const int ti = gid / (HIDDEN / 32);
            const int r0 = (gid % (HIDDEN / 32)) * 32;
            if (ti >= meta[0]) return;
            simd<int, 4> tl = block_load<int, 4>(tiles + (size_t)ti * 4);
            const int e = tl[0], st = tl[1], nv = tl[2];
            const int ng = (nv + 7) / 8;
            const uint32_t hgt = (uint32_t)(nv - 1);
            const uint16_t* actb = act + (size_t)st * FFN;
            const float* asb = asum + (size_t)st * (OLDACT ? FFN / 8 : FFN / 16);
            const size_t rb = (size_t)e * HIDDEN + (size_t)r0;
            simd<uint32_t, 32> dw = block_load<uint32_t, 32>((const uint32_t*)dd + rb);
            simd<uint32_t, 32> mw = block_load<uint32_t, 32>((const uint32_t*)dmn + rb);
            const uint32_t* scp = (const uint32_t*)(scales + rb * 24);
            const uint8_t* qs_b = qs + rb * 256;
            const uint8_t* qh_b = qh + rb * 64;
            simd<uint32_t, 16> rw(0u, 6u);
            simd<float, 1024> acc = 0.0f;
#pragma unroll 1
            for (int b = 0; b < 2; ++b) {
                simd<float, 16> dbf[2], mbf[2];
                simd<uint32_t, 16> W0[2], W1[2], W2[2];
                simd<uint32_t, 128> qhr[2];
#pragma unroll
                for (int hr = 0; hr < 2; ++hr) {
                    simd<uint32_t, 16> dws = dw.template select<16, 1>(hr * 16);
                    simd<uint32_t, 16> mws = mw.template select<16, 1>(hr * 16);
                    simd<uint16_t, 16> d16 = convert<uint16_t>((dws >> (16 * b)) & 0xFFFFu);
                    simd<uint16_t, 16> m16 = convert<uint16_t>((mws >> (16 * b)) & 0xFFFFu);
                    dbf[hr] = convert<float>(simd<half, 16>(d16.template bit_cast_view<half>()));
                    mbf[hr] = convert<float>(simd<half, 16>(m16.template bit_cast_view<half>()));
                    simd<uint32_t, 16> ro = (rw + (uint32_t)(hr * 16 * 6 + b * 3)) * 4u;
                    W0[hr] = gather<uint32_t, 16>(scp, ro);
                    W1[hr] = gather<uint32_t, 16>(scp, ro + 4u);
                    W2[hr] = gather<uint32_t, 16>(scp, ro + 8u);
                    qhr[hr] = xesimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false, CH::cached, CH::cached>(
                        (const uint32_t*)qh_b, 63u, 31u, 63u, b * 8, hr * 16);       // [8 words][16 rows]
                }
#pragma unroll 1
                for (int sp = 0; sp < 4; ++sp) {
                    simd<uint32_t, 128> qsr[2];
#pragma unroll
                    for (int hr = 0; hr < 2; ++hr)
                        qsr[hr] = xesimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false, CH::cached, CH::cached>(
                            (const uint32_t*)qs_b, 255u, 31u, 255u, b * 32 + sp * 8, hr * 16);
#pragma unroll
                    for (int s = 0; s < 2; ++s) {
                        const int j = sp * 2 + s;
                        const int S = b * 8 + j;           // 32-column act sub-block
                        // act rows st .. st + 31 of the sub-block: block 0 = words 0..7, block 1 = words 8..15.
                        simd<uint32_t, 512> A = xesimd::lsc_load_2d<uint32_t, 8, 32, 2, false, false, CH::cached,
                            CH::cached>((const uint32_t*)actb, (uint32_t)(FFN * 2 - 1), hgt, (uint32_t)(FFN * 2 - 1), S * 16, 0);
                        simd<float, 32> Ssum;
                        if constexpr (OLDACT) {               // asum per 8 columns
                            simd<float, 128> s4 = xesimd::lsc_load_2d<float, 4, 32, 1, false, false, CH::cached,
                                CH::cached>(asb, (uint32_t)((FFN / 8) * 4 - 1), hgt, (uint32_t)((FFN / 8) * 4 - 1), S * 4, 0);
                            Ssum = (s4.template select<32, 4>(0) + s4.template select<32, 4>(1)) +
                                   (s4.template select<32, 4>(2) + s4.template select<32, 4>(3));
                        } else {                              // asum per 16 columns
                            simd<float, 64> s2 = xesimd::lsc_load_2d<float, 2, 32, 1, false, false, CH::cached,
                                CH::cached>(asb, (uint32_t)((FFN / 16) * 4 - 1), hgt, (uint32_t)((FFN / 16) * 4 - 1), S * 2, 0);
                            Ssum = s2.template select<32, 2>(0) + s2.template select<32, 2>(1);
                        }
#pragma unroll
                        for (int hr = 0; hr < 2; ++hr) {
                            simd<uint32_t, 16> scu, mnu;
                            q4k_scale_min<16>(W0[hr], W1[hr], W2[hr], j, scu, mnu);
                            simd<float, 16> ds = dbf[hr] * convert<float>(scu);
                            simd<float, 16> dm = mbf[hr] * convert<float>(mnu) + 128.0f * ds;
                            simd<uint32_t, 128> w = qsr[hr];
                            if (s) w = w >> 4;
                            simd<uint32_t, 128> hb = qhr[hr] >> j;
                            simd<uint32_t, 128> Pa = (w & 0x000F000Fu) | ((hb & 0x00010001u) << 4) | 0x43004300u;
                            simd<uint32_t, 128> Pb = ((w >> 8) & 0x000F000Fu) | (((hb >> 8) & 0x00010001u) << 4) | 0x43004300u;
                            simd<uint32_t, 128> B0, B1;
                            if constexpr (OLDACT) {
                                // act words 2i / 2i + 1 = pairs (4i, 4i + 2) / (4i + 1, 4i + 3): interleave the k-pair rows.
#pragma unroll
                                for (int i = 0; i < 4; ++i) {
                                    B0.template select<16, 1>(2 * i * 16) = Pa.template select<16, 1>(i * 16);
                                    B0.template select<16, 1>((2 * i + 1) * 16) = Pb.template select<16, 1>(i * 16);
                                    B1.template select<16, 1>(2 * i * 16) = Pa.template select<16, 1>((i + 4) * 16);
                                    B1.template select<16, 1>((2 * i + 1) * 16) = Pb.template select<16, 1>((i + 4) * 16);
                                }
                            } else {
                                B0 = Pa;
                                B1 = Pb;
                            }
                            simd<bf16, 256> b0 = B0.template bit_cast_view<bf16>();
                            simd<bf16, 256> b1 = B1.template bit_cast_view<bf16>();
                            simd<float, 128> dsr = ds.template replicate<8>();
                            simd<float, 128> dmr = dm.template replicate<8>();
#pragma unroll
                            for (int g = 0; g < 4; ++g) {
                                if (g < ng) {
                                    simd<bf16, 128> a0 = A.template select<64, 1>(g * 64).template bit_cast_view<bf16>();
                                    simd<bf16, 128> a1 = A.template select<64, 1>(256 + g * 64).template bit_cast_view<bf16>();
                                    simd<float, 128> tp = xmx::dpas<8, 8, float, bf16, bf16>(b0, a0);
                                    tp = xmx::dpas<8, 8, float, float, bf16, bf16>(tp, b1, a1);
                                    const int ab = (g * 2 + hr) * 128;
                                    simd<float, 128> v = acc.template select<128, 1>(ab);
                                    v += tp * dsr;
#pragma unroll
                                    for (int t = 0; t < 8; ++t)
                                        v.template select<16, 1>(t * 16) -= dm * (float)Ssum[g * 8 + t];
                                    acc.template select<128, 1>(ab) = v;
                                }
                            }
                        }
                    }
                }
            }
            float* db = down + (size_t)st * HIDDEN;
#pragma unroll
            for (int g = 0; g < 4; ++g)
                if (g < ng)
#pragma unroll
                    for (int hr = 0; hr < 2; ++hr)
                        xesimd::lsc_store_2d<float, 16, 8, CH::none, CH::none>(db, (uint32_t)(HIDDEN * 4 - 1), hgt,
                            (uint32_t)(HIDDEN * 4 - 1), r0 + hr * 16, g * 8,
                            simd<float, 128>(acc.template select<128, 1>((g * 2 + hr) * 128)));
        });
    });
}

// down v1 (Q6_K, Q5_K layers): thread = one tile x 32 output rows, 256 GRF, A = act rows of the tile (ACT16 layout:
// 16-column group h of sub-block S at words S * 16 + 8 h: (c 4i, c 4i + 2) then (c 4i + 1, c 4i + 3), i < 4), B = the
// exact bf16 128 + q of the 6-bit code, one K = 16 MMA per 16-element scale sub-block, then acc += d sc * dot -
// 160 d sc * S16 in f32 (S16 = sum of the bf16 act of the sub-block). Same arithmetic per output as round Q5.
sycl::event launch_down_q6k_v1(sycl::queue& q, const uint8_t* ql, const uint8_t* qh, const int8_t* scales,
                               const uint16_t* dd, const uint16_t* act, const float* asum, const int* tiles,
                               const int* meta, float* down, int maxt) {
    sycl::ext::oneapi::experimental::properties props{sycl::ext::intel::experimental::grf_size<256>};
    const size_t items = (size_t)maxt * (HIDDEN / 32);
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(items, 16), props, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const int gid = (int)it.get_global_id(0);
            const int ti = gid / (HIDDEN / 32);
            const int r0 = (gid % (HIDDEN / 32)) * 32;
            if (ti >= meta[0]) return;
            simd<int, 4> tl = block_load<int, 4>(tiles + (size_t)ti * 4);
            const int e = tl[0], st = tl[1], nv = tl[2];
            const int ng = (nv + 7) / 8;
            const uint32_t hgt = (uint32_t)(nv - 1);
            const uint16_t* actb = act + (size_t)st * FFN;
            const float* asb = asum + (size_t)st * (FFN / 16);
            const size_t rb = (size_t)e * HIDDEN + (size_t)r0;
            simd<uint32_t, 32> dw = block_load<uint32_t, 32>((const uint32_t*)dd + rb);   // row r: d of blocks 0 | 1
            const uint32_t* scp = (const uint32_t*)(scales + rb * 32);                    // 32 rows x 8 words
            const uint8_t* ql_b = ql + rb * 256;
            const uint8_t* qh_b = qh + rb * 128;
            simd<uint32_t, 16> rw(0u, 8u);
            simd<float, 1024> acc = 0.0f;               // (g * 2 + hr) * 128 + t * 16 + n
#pragma unroll 1
            for (int b = 0; b < 2; ++b) {
                simd<float, 16> dbf[2];
#pragma unroll
                for (int hr = 0; hr < 2; ++hr) {
                    simd<uint32_t, 16> dws = dw.template select<16, 1>(hr * 16);
                    simd<uint16_t, 16> d16 = convert<uint16_t>((dws >> (16 * b)) & 0xFFFFu);
                    dbf[hr] = convert<float>(simd<half, 16>(d16.template bit_cast_view<half>()));
                }
#pragma unroll 1
                for (int hf = 0; hf < 2; ++hf) {
                    simd<uint32_t, 16> SW[2][2];
                    simd<uint32_t, 128> qhr[2];
#pragma unroll
                    for (int hr = 0; hr < 2; ++hr) {
                        simd<uint32_t, 16> ro = (rw + (uint32_t)(hr * 16 * 8 + b * 4 + hf * 2)) * 4u;
                        SW[hr][0] = gather<uint32_t, 16>(scp, ro);
                        SW[hr][1] = gather<uint32_t, 16>(scp, ro + 4u);
                        qhr[hr] = xesimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false, CH::cached, CH::cached>(
                            (const uint32_t*)qh_b, 127u, 31u, 127u, b * 16 + hf * 8, hr * 16);
                    }
#pragma unroll 1
                    for (int kk = 0; kk < 2; ++kk) {     // ql chunk (k & 1)
                        simd<uint32_t, 128> qlr[2];
#pragma unroll
                        for (int hr = 0; hr < 2; ++hr)
                            qlr[hr] = xesimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false, CH::cached, CH::cached>(
                                (const uint32_t*)ql_b, 255u, 31u, 255u, b * 32 + hf * 16 + kk * 8, hr * 16);
#pragma unroll
                        for (int kh = 0; kh < 2; ++kh) {
                            const int k = kh * 2 + kk;       // nibble kh of the chunk, qh bits 2 k
                            const int S = b * 8 + hf * 4 + k;
                            simd<uint32_t, 512> A = xesimd::lsc_load_2d<uint32_t, 8, 32, 2, false, false, CH::cached,
                                CH::cached>((const uint32_t*)actb, (uint32_t)(FFN * 2 - 1), hgt, (uint32_t)(FFN * 2 - 1), S * 16, 0);
                            simd<float, 64> s2 = xesimd::lsc_load_2d<float, 2, 32, 1, false, false, CH::cached,
                                CH::cached>(asb, (uint32_t)((FFN / 16) * 4 - 1), hgt, (uint32_t)((FFN / 16) * 4 - 1), S * 2, 0);
#pragma unroll
                            for (int lh = 0; lh < 2; ++lh) {
                                simd<float, 32> Ss = s2.template select<32, 2>(lh);
#pragma unroll
                                for (int hr = 0; hr < 2; ++hr) {
                                    const int si = 2 * k + lh;    // scale index in the half (0..7)
                                    simd<uint32_t, 16> sw = SW[hr][si >> 2];
                                    simd<uint32_t, 16> swl = sw << (uint32_t)(24 - 8 * (si & 3));
                                    simd<int32_t, 16> sv = swl.template bit_cast_view<int32_t>();
                                    sv = sv >> 24;
                                    simd<float, 16> ds = dbf[hr] * convert<float>(sv);
                                    simd<float, 16> dm = 160.0f * ds;
                                    simd<uint32_t, 64> w = qlr[hr].template select<64, 1>(lh * 64);   // words 4 lh .. 4 lh + 3
                                    simd<uint32_t, 64> hb = qhr[hr].template select<64, 1>(lh * 64);
                                    if (kh) w = w >> 4;
                                    hb = hb >> (uint32_t)(2 * k);
                                    simd<uint32_t, 128> B;
                                    B.template select<64, 1>(0) = (w & 0x000F000Fu) | ((hb & 0x00030003u) << 4) | 0x43004300u;
                                    B.template select<64, 1>(64) = ((w >> 8) & 0x000F000Fu) | (((hb >> 8) & 0x00030003u) << 4) | 0x43004300u;
                                    simd<bf16, 256> bb = B.template bit_cast_view<bf16>();
                                    simd<float, 128> dsr = ds.template replicate<8>();
#pragma unroll
                                    for (int g = 0; g < 4; ++g) {
                                        if (g < ng) {
                                            simd<bf16, 128> a = A.template select<64, 1>(lh * 256 + g * 64).template bit_cast_view<bf16>();
                                            simd<float, 128> tp = xmx::dpas<8, 8, float, bf16, bf16>(bb, a);
                                            const int ab = (g * 2 + hr) * 128;
                                            simd<float, 128> v = acc.template select<128, 1>(ab);
                                            v += tp * dsr;
#pragma unroll
                                            for (int t = 0; t < 8; ++t)
                                                v.template select<16, 1>(t * 16) -= dm * (float)Ss[g * 8 + t];
                                            acc.template select<128, 1>(ab) = v;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            float* db = down + (size_t)st * HIDDEN;
#pragma unroll
            for (int g = 0; g < 4; ++g)
                if (g < ng)
#pragma unroll
                    for (int hr = 0; hr < 2; ++hr)
                        xesimd::lsc_store_2d<float, 16, 8, CH::none, CH::none>(db, (uint32_t)(HIDDEN * 4 - 1), hgt,
                            (uint32_t)(HIDDEN * 4 - 1), r0 + hr * 16, g * 8,
                            simd<float, 128>(acc.template select<128, 1>((g * 2 + hr) * 128)));
        });
    });
}

sycl::event launch_combine_v1(sycl::queue& q, const float* down, const int* pos, const float* wgt, float* out, int m) {
    const size_t items = (size_t)m * (HIDDEN / 256);
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(items, HIDDEN / 256), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const int gid = (int)it.get_global_id(0);
            const int t = gid / (HIDDEN / 256);
            const int c0 = (gid % (HIDDEN / 256)) * 256;
            simd<float, 8> w = block_load<float, 8>(wgt + (size_t)t * TOPK);
            simd<int, 8> p = block_load<int, 8>(pos + (size_t)t * TOPK);
            simd<float, 256> acc = block_load<float, 256>(down + (size_t)p[0] * HIDDEN + c0) * (float)w[0];
#pragma unroll
            for (int j = 1; j < TOPK; ++j) {
                simd<float, 256> d = block_load<float, 256>(down + (size_t)p[j] * HIDDEN + c0);
                acc += d * (float)w[j];
            }
            block_store<float, 256>(out + (size_t)t * HIDDEN + c0, acc);
        });
    });
}

}  // namespace
}  // namespace q4m_pfv1
