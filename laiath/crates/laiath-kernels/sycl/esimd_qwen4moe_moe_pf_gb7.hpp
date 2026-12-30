// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <type_traits>
// q4m_dec I (12-23): Q4_K MoE prefill gate/up "g_b7" = launch_gate_up_kq_v3p<QE1, 9> (12-21 gate_up study, track G:
// persistent 64-pair super-tiles with atomic tile tickets + BT branch-free block top + C7 16 half-step software
// pipeline, qs L1-uncached), copied from the study harness header (KO_intro/notes/gu_trackG/pf_d.hpp, namespace
// renamed q4m_d -> q4m_gb7). Same tiles / list / meta / xprep inputs and act / asum outputs as q4m_pfv1
// launch_gate_up_kq_v1; min term = 2-part xs split (E2: hi + mid of xs3, f64 rel_l2 unchanged 2.18e-4).
// Used only by esimd_qwen4moe_moe_pf_v1_lgrf.cpp (LAIATH_MOE_GU_B7).
#pragma once
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cstdint>

namespace q4m_gb7 {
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

template <bool MIN2>
ESIMD_INLINE void gu3_fetch(simd<uint32_t, 128> (&px)[2], simd<uint32_t, 16> (&pm)[2], const uint16_t* xh,
                            const uint32_t* xs3, simd<uint32_t, 64> tok, int k, int bb) {
    simd<uint32_t, 16> c(0u, 1u);
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const uint32_t tt = tok[2 * k + u];
        px[u] = xesimd::lsc_gather<uint32_t, 8, lsc_data_size::u32, CH::cached, CH::cached, 16, uint32_t>(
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

template <bool Q5, bool ACT16 = false, int OPT = 0, int DOPT = 0>
sycl::event launch_gate_up_kq_v3(sycl::queue& q, KPlanes G, KPlanes U, const uint16_t* xh, const uint32_t* xs3,
                                 const float* xinv, const int* tiles, const int* list, const int* meta, uint16_t* act,
                                 float* asum, int maxt, float* dbg = nullptr) {
    sycl::ext::oneapi::experimental::properties props{sycl::ext::intel::experimental::grf_size<256>};
    const size_t items = (size_t)maxt * (FFN / GR);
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
            slm_init<3 * XB3>();
            simd<uint32_t, 128> px[2];
            simd<uint32_t, 16> pm[2];
            gu3_fetch<ST2>(px, pm, xh, xs3, T.tok, k, 0);
            gu3_store<ST2>(px, pm, k, 0u);
            if constexpr (!MS) {
            gu3_fetch<ST2>(px, pm, xh, xs3, T.tok, k, 1);
            gu3_store<ST2>(px, pm, k, (uint32_t)XB3);
            }
            barrier();
            if constexpr (MS && MSE) gu3_fetch<ST2>(px, pm, xh, xs3, T.tok, k, 1);
            if constexpr (SPLIT) gu3_fetch<ST2>(px, pm, xh, xs3, T.tok, k, 2);
            xesimd::split_barrier<xesimd::split_barrier_action::signal>();
            // track D stagger: DOPT bits 0-2 = thread class function, bits 4-15 = delay iterations per class step
            constexpr int DCF = DOPT & 7, DIT = (DOPT >> 4) & 0xFFF;
            if constexpr (DCF != 0 && DIT > 0) {
                int cls = DCF == 1 ? (k & 1) : DCF == 2 ? ((k >> 3) & 1) : DCF == 3 ? (((k >> 3) + k) & 3)
                        : DCF == 4 ? ((k >> 2) & 1) : DCF == 5 ? ((k >> 4) & 1) : 0;
                uint32_t z = (uint32_t)k + 1u;
                const int n = cls * DIT;
#pragma unroll 1
                for (int i = 0; i < n; ++i) z = z * 1664525u + 1013904223u;
                if (z == 0x7A3C9E15u) { simd<float, 1> zz = 0.0f; block_store<float, 1>(asum, zz); }   // keep the chain alive
            }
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
            if constexpr (RPF) {
#pragma unroll
                for (int mat = 0; mat < 2; ++mat)
                    rawn[mat] = xesimd::lsc_load_2d<uint32_t, 8, GR, 1, true, false, CH::cached, CH::cached>(
                        qsb[mat], (uint32_t)(Q4_ROW_QS - 1), (uint32_t)(GR - 1), (uint32_t)(Q4_ROW_QS - 1), 0, 0);
            }
            auto run = [&](auto ngc) SYCL_ESIMD_FUNCTION {
            constexpr int NG = decltype(ngc)::value;
            constexpr int KR = (DOPT & (1 << 16)) ? 2 : 1;   // timing-only ablation: run the K loop KR times
#pragma unroll 1
            for (int bi = 0; bi < QB * KR; ++bi) {
                const int b = KR == 1 ? bi : (bi & (QB - 1));
                const uint32_t xbase = KR == 1 ? (uint32_t)(((0x24924u >> (2 * b)) & 3u) * XB3) : (uint32_t)((bi % 3) * XB3);
                if constexpr (EF && !SPLIT && !MS) { if (b + 2 < QB) gu3_fetch<ST2>(px, pm, xh, xs3, T.tok, k, b + 2); }
                if constexpr (MS) {
                    if constexpr (!A_BAR) xesimd::split_barrier<xesimd::split_barrier_action::wait>();
                    if constexpr (!MSE) { if (bi + 1 < QB * KR) gu3_fetch<ST2>(px, pm, xh, xs3, T.tok, k, (bi + 1) & (QB - 1)); }
                }
                simd<uint32_t, 128> qhr[2];
                if constexpr (Q5) {
#pragma unroll
                    for (int mat = 0; mat < 2; ++mat)
                        qhr[mat] = xesimd::lsc_load_2d<uint32_t, 8, GR, 1, true, false, CH::cached, CH::cached>(
                            qhb[mat], (uint32_t)(QB * 32 - 1), (uint32_t)(GR - 1), (uint32_t)(QB * 32 - 1), b * 8, 0);
                }
                simd<uint32_t, GR> sw[2][3];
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
                simd<float, GR> nz[2], dmf[2];
#pragma unroll
                for (int mat = 0; mat < 2; ++mat) {
                    simd<uint16_t, GR> d16;
                    if constexpr (FOLD) {
                        d16 = dnx[mat];
                        if (b + 1 < QB) dnx[mat] = gather<uint16_t, GR>(dpl[mat], rows * (uint32_t)(QB * 2) + (uint32_t)((b + 1) * 2));
                    } else
                    d16 = gather<uint16_t, GR>(dpl[mat], rows * (uint32_t)(QB * 2) + (uint32_t)(b * 2));
                    simd<uint16_t, GR> m16 = gather<uint16_t, GR>(mpl[mat], rows * (uint32_t)(QB * 2) + (uint32_t)(b * 2));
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
                        for (int g = 0; g < NG; ++g) acc.template select<128, 1>((g * 2 + mat) * 128) *= rr;
                    }
                }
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
                    } else
#pragma unroll
                    for (int mat = 0; mat < 2; ++mat)
                        raw[mat] = xesimd::lsc_load_2d<uint32_t, 8, GR, 1, true, false, CH::cached, CH::cached>(
                            qsb[mat], (uint32_t)(Q4_ROW_QS - 1), (uint32_t)(GR - 1), (uint32_t)(Q4_ROW_QS - 1),
                            b * 32 + sp * 8, 0);
                    if constexpr (MS && MSB) {
                        if (sp == 0) {
                            if (bi + 1 < QB * KR) gu3_store<ST2>(px, pm, k, KR == 1 ? (uint32_t)(((0x24924u >> (2 * (b + 1))) & 3u) * XB3) : (uint32_t)(((bi + 1) % 3) * XB3));
                            fence<memory_kind::local>();
                            if constexpr (!A_BAR) xesimd::split_barrier<xesimd::split_barrier_action::signal>();
                        }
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
                if constexpr (MS && MSE) { if (b + 2 < QB) gu3_fetch<ST2>(px, pm, xh, xs3, T.tok, k, b + 2); }
                if constexpr (!A_STG && !MS) {
                if constexpr (!A_BAR) xesimd::split_barrier<xesimd::split_barrier_action::wait>();
                if constexpr (SPLIT) {
                    if (b + 2 < QB) gu3_store<ST2>(px, pm, k, (uint32_t)(((0x24924u >> (2 * (b + 2))) & 3u) * XB3));
                    if (b + 3 < QB) gu3_fetch<ST2>(px, pm, xh, xs3, T.tok, k, b + 3);
                } else if (b + 2 < QB) {
                    if constexpr (!EF) gu3_fetch<ST2>(px, pm, xh, xs3, T.tok, k, b + 2);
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
            simd<uint32_t, 64> tokv;
            if constexpr ((DOPT >> 21) & 1) {             // reload the tile's tokens (T.tok not live across the K loop)
                simd<uint32_t, 64> lane(0, 1);
                simd<uint32_t, 64> last(hgt);
                lane.merge(last, lane > last);
                lane += (uint32_t)st;
                simd<int, 64> pl;
                pl.template select<32, 1>(0) = gather<int, 32>(list, lane.template select<32, 1>(0) * 4u);
                pl.template select<32, 1>(32) = gather<int, 32>(list, lane.template select<32, 1>(32) * 4u);
                tokv = simd<uint32_t, 64>(pl) >> 3;
            } else tokv = T.tok;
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


// ---------------- track D: persistent v3 (one WG per Xe core loops over super-tiles) ----------------
// Same per-tile math as v3 OPT 128|4096|MS|MSB (bitwise). The next tile's x(0) is gathered at the top of block 7 and
// stored at its sp 0 (slot (base + 8) % 3), so the next tile starts with a split-barrier wait only: no full barrier,
// and one thread's epilogue / block-top chain can overlap another thread's DPAS across the tile boundary.
// DOPT: bits 0-2 / 4-15 = start stagger (as v3); bits 17-18 = schedule (0 static ti += nwg).
ESIMD_INLINE void gu3_fetch2(simd<uint32_t, 128> (&px)[2], simd<uint32_t, 16> (&pm)[2], const uint16_t* xh,
                             const uint32_t* xs3, uint32_t t0, uint32_t t1, int bb) {
    simd<uint32_t, 16> c(0u, 1u);
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const uint32_t tt = u ? t1 : t0;
        px[u] = xesimd::lsc_gather<uint32_t, 8, lsc_data_size::u32, CH::cached, CH::cached, 16, uint32_t>(
            (const uint32_t*)xh, c * 32u + (tt * (uint32_t)(HIDDEN * 2) + (uint32_t)(bb * 512)));
        pm[u].template select<8, 1>(0) = block_load<uint32_t, 8>(xs3 + (size_t)tt * (QB * 16) + bb * 16);
    }
}
struct TileHdr { int e, st, nv; uint32_t t0, t1; };
// first valid super-tile at index >= ti in steps of nw (odd tiles of an expert are covered by tile k - 1)
ESIMD_INLINE int next_tile64(const int* tiles, int ti, int nw, int ntiles) {
#pragma unroll 1
    while (ti < ntiles) {
        simd<int, 4> t0 = block_load<int, 4>(tiles + (size_t)ti * 4);
        if (!(t0[3] & 1)) break;
        ti += nw;
    }
    return ti;
}
ESIMD_INLINE TileHdr tile_hdr64(const int* tiles, const int* list, int ti, int ntiles, int k) {
    TileHdr H;
    simd<int, 4> t0 = block_load<int, 4>(tiles + (size_t)ti * 4);
    H.e = t0[0];
    H.st = t0[1];
    H.nv = t0[2];
    if (ti + 1 < ntiles) {
        simd<int, 4> t1 = block_load<int, 4>(tiles + (size_t)(ti + 1) * 4);
        if (t1[0] == H.e && t1[3] == t0[3] + 1) H.nv += t1[2];
    }
    const int l0 = (2 * k < H.nv - 1 ? 2 * k : H.nv - 1), l1 = (2 * k + 1 < H.nv - 1 ? 2 * k + 1 : H.nv - 1);
    simd<uint32_t, 2> li;
    li[0] = (uint32_t)(H.st + l0);
    li[1] = (uint32_t)(H.st + l1);
    simd<int, 2> p = gather<int, 2>(list, li * 4u);
    H.t0 = (uint32_t)p[0] >> 3;
    H.t1 = (uint32_t)p[1] >> 3;
    return H;
}

inline uint64_t*& ts_buf() { static uint64_t* p = nullptr; return p; }
constexpr int TS_TILES = 96, TS_N = 16;
// track G (merge on v3p), GOPT bits (all 0 = track D's v3p unchanged):
//   1 BT  (track B): branch-free block top: all scale gathers (sw + d/dmin, both mats) first, unconditional rescale
//         (ratio 1 at b = 0), unconditional x(b+1) / next-tile x(0) fetch + store (clamped: at the last block of the
//         last tile it re-fetches the current tile's x(0) into the free slot, so signals / waits stay 1:1)
//   2 XF  (track B): with BT, the x fetch before the scale gathers (without XF: after them)
//   4 PKS (track B, WEIGHT-LAYOUT CONTRACT CHANGE): 256 B packed scale record per (mat, expert, 16-row group, block)
//         through the Q4_K-unused qh pointer
//   8 C7  (track C BEST|37): K block in 16 software-pipelined half-steps, qs of sp+1 after the last dequant of sp,
//         block b+1's sp 0 after the min term, qs L1-uncached
//  16 EPF full-tile (ng == 8) epilogue without per-group branches
//  32 C7X with C7: at the last block, the next tile's block-0 sp-0 qs is loaded after the min term (carried over the
//         epilogue) instead of at the next tile's top
//  64 PK2 epilogue bf16 packing as strided u16 copies (bitwise the same as convert / shift / or)
// 128 NSF with BT (not PKS): the next tile's block-0 sw / d / dmin are gathered after block 7's min term (carried over
//         the epilogue) instead of at the next tile's block-0 top
template <int DOPT = 0, int GOPT = 0>
sycl::event launch_gate_up_kq_v3p(sycl::queue& q, KPlanes G, KPlanes U, const uint16_t* xh, const uint32_t* xs3,
                                  const float* xinv, const int* tiles, const int* list, const int* meta, uint16_t* act,
                                  float* asum, int maxt, int nwg) {
    constexpr bool G_BT = (GOPT & 1) != 0, G_XF = G_BT && (GOPT & 2) != 0, G_PKS = G_BT && (GOPT & 4) != 0;
    constexpr bool G_C7 = (GOPT & 8) != 0, G_EPF = (GOPT & 16) != 0, G_C7X = G_C7 && (GOPT & 32) != 0;
    constexpr bool G_PK2 = (GOPT & 64) != 0, G_NSF = G_BT && !G_PKS && (GOPT & 128) != 0;
    constexpr CH QLC = G_C7 ? CH::uncached : CH::cached;
    static_assert(GOPT == 0 || (DOPT & (1 << 16)) == 0, "track G bits assume KR == 1");
    sycl::ext::oneapi::experimental::properties props{sycl::ext::intel::experimental::grf_size<256>};
    static uint32_t* ctr_s = nullptr;             // [0] tile ticket, [1] finished WGs; the last WG resets both to 0
    if (!ctr_s) { ctr_s = sycl::malloc_device<uint32_t>(16, q); q.memset(ctr_s, 0, 64).wait(); }
    uint32_t* ctr = ctr_s;
    constexpr bool DYN = ((DOPT >> 17) & 3) == 1;
    constexpr bool TS = (DOPT >> 22) & 1;           // per-thread rdtsc stamps (analysis only)
    if (TS && !ts_buf()) ts_buf() = sycl::malloc_device<uint64_t>((size_t)64 * TS_TILES * 32 * TS_N, q);
    uint64_t* tsb = ts_buf();
    const size_t items = (size_t)(maxt < nwg ? maxt : nwg) * (FFN / GR);
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(items, FFN / GR), props, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            constexpr bool ST2 = true;
            constexpr uint32_t SLOT = 0x24924924u;        // n % 3 for n = 0..15, 2 bits each
            const int nw = (int)it.get_group_range(0);
            const int ntiles = meta[0];
            const int k = (int)it.get_local_id(0);
            const int i0 = k * GR;
            constexpr uint32_t TKO = 3 * XB3;              // SLM word: next tile index (written by thread 0)
            slm_init<3 * XB3 + 64>();
            auto ticket = [&]() SYCL_ESIMD_FUNCTION -> int {   // thread 0 only: next valid super-tile (dynamic)
                simd<uint32_t, 1> z0 = 0u;
                int t = (int)atomic_update<atomic_op::inc, uint32_t, 1>(ctr, z0)[0];
#pragma unroll 1
                while (t < ntiles) {
                    simd<int, 4> t0 = block_load<int, 4>(tiles + (size_t)t * 4);
                    if (!(t0[3] & 1)) break;
                    t = (int)atomic_update<atomic_op::inc, uint32_t, 1>(ctr, z0)[0];
                }
                return t;
            };
            auto finish = [&]() SYCL_ESIMD_FUNCTION {         // thread 0 only, once per WG: last WG resets the counters
                simd<uint32_t, 1> z1 = 4u;
                uint32_t d = atomic_update<atomic_op::inc, uint32_t, 1>(ctr, z1)[0];
                if (d == (uint32_t)nw - 1u) { simd<uint32_t, 2> zz = 0u; block_store<uint32_t, 2>(ctr, zz); }
            };
            int ti;
            if constexpr (DYN) {
                if (k == 0) { int t = ticket(); slm_scalar_store<uint32_t>(TKO, (uint32_t)t); if (t >= ntiles) finish(); }
                barrier();
                ti = (int)slm_scalar_load<uint32_t>(TKO);
            } else ti = next_tile64(tiles, (int)it.get_group(0), nw, ntiles);
            if (ti >= ntiles) return;                      // work-group uniform
            TileHdr T = tile_hdr64(tiles, list, ti, ntiles, k);
            simd<uint32_t, GR> rows(0u, 1u);
            simd<uint32_t, 128> px[2];
            simd<uint32_t, 16> pm[2];
            gu3_fetch2(px, pm, xh, xs3, T.t0, T.t1, 0);
            gu3_store<ST2>(px, pm, k, 0u);
            barrier();
            xesimd::split_barrier<xesimd::split_barrier_action::signal>();
            constexpr int DCF = DOPT & 7, DIT = (DOPT >> 4) & 0xFFF;
            if constexpr (DCF != 0 && DIT > 0) {
                int cls = DCF == 1 ? (k & 1) : DCF == 2 ? ((k >> 3) & 1) : DCF == 3 ? (((k >> 3) + k) & 3)
                        : DCF == 4 ? ((k >> 2) & 1) : DCF == 5 ? ((k >> 4) & 1) : 0;
                if constexpr ((DOPT >> 25) & 1) {         // rdtsc spin: cls * DIT * 16 cycles
                    const uint64_t t0 = rdtsc(), dl = (uint64_t)(cls * DIT * 16);
#pragma unroll 1
                    while (rdtsc() - t0 < dl) {}
                } else {
                uint32_t z = (uint32_t)k + 1u;
                const int n = cls * DIT;
#pragma unroll 1
                for (int i = 0; i < n; ++i) z = z * 1664525u + 1013904223u;
                if (z == 0x7A3C9E15u) { simd<float, 1> zz = 0.0f; block_store<float, 1>(asum, zz); }
                }
            }
            uint32_t base = 0;                             // slot of block 0 of the current tile
            int tcount = 0;
            simd<uint64_t, TS_N> tsv = 0;
            simd<uint64_t, 8> tsv2 = 0;
            simd<float, 2048> acc;                         // (g * 2 + mat) * 128 + t * 16 + n
            simd<uint32_t, 128> rawn[2];                   // C7: sp-0 qs of the next block (C7X: carried across tiles)
            simd<uint32_t, GR> nsw[2][3];                  // NSF: next tile's block-0 scale words (carried)
            simd<uint16_t, GR> nd16[2], nm16[2];
            bool nsv = false;
            if constexpr (G_C7X) {
                const size_t b0 = ((size_t)T.e * FFN + (size_t)i0) * QB;
#pragma unroll
                for (int mat = 0; mat < 2; ++mat)
                    rawn[mat] = xesimd::lsc_load_2d<uint32_t, 8, GR, 1, true, false, CH::cached, CH::cached>(
                        (const uint32_t*)((mat ? U.qs : G.qs) + b0 * 128), (uint32_t)(Q4_ROW_QS - 1), (uint32_t)(GR - 1),
                        (uint32_t)(Q4_ROW_QS - 1), 0, 0);
            }
#pragma unroll 1
            while (true) {
                int tn = 0;
                bool hn = false;
                TileHdr N;
                N.t0 = T.t0; N.t1 = T.t1;
                if constexpr (!DYN) {
                    tn = next_tile64(tiles, ti + nw, nw, ntiles);
                    hn = tn < ntiles;
                    if (hn) N = tile_hdr64(tiles, list, tn, ntiles, k);
                }
                if constexpr (TS) tsv[0] = rdtsc();
                const int ng = (T.nv + 7) / 8;
                const size_t blk0 = ((size_t)T.e * FFN + (size_t)i0) * QB;
                const uint32_t* scb[2] = {(const uint32_t*)(G.sc + blk0 * 12), (const uint32_t*)(U.sc + blk0 * 12)};
                const uint32_t* qsb[2] = {(const uint32_t*)(G.qs + blk0 * 128), (const uint32_t*)(U.qs + blk0 * 128)};
                const uint16_t* dpl[2] = {G.d + blk0, U.d + blk0};
                const uint16_t* mpl[2] = {G.dmin + blk0, U.dmin + blk0};
                constexpr bool EV1 = (DOPT >> 23) & 1, EV2 = (DOPT >> 24) & 1;   // xinv: one 64-lane gather (EV1), issued in block 7 (EV2)
                simd<float, 64> ivall;
                auto xinv_gather = [&]() SYCL_ESIMD_FUNCTION {
                    simd<uint32_t, 64> lane(0, 1);
                    simd<uint32_t, 64> last((uint32_t)(T.nv - 1));
                    lane.merge(last, lane > last);
                    lane += (uint32_t)T.st;
                    simd<int, 64> pl;
                    pl.template select<32, 1>(0) = gather<int, 32>(list, lane.template select<32, 1>(0) * 4u);
                    pl.template select<32, 1>(32) = gather<int, 32>(list, lane.template select<32, 1>(32) * 4u);
                    simd<uint32_t, 64> tv = (simd<uint32_t, 64>(pl) >> 3) * 4u;
                    ivall.template select<32, 1>(0) = gather<float, 32>(xinv, tv.template select<32, 1>(0));
                    ivall.template select<32, 1>(32) = gather<float, 32>(xinv, tv.template select<32, 1>(32));
                };
                if constexpr (G_C7 && !G_C7X) {
#pragma unroll
                    for (int mat = 0; mat < 2; ++mat)
                        rawn[mat] = xesimd::lsc_load_2d<uint32_t, 8, GR, 1, true, false, CH::cached, CH::cached>(
                            qsb[mat], (uint32_t)(Q4_ROW_QS - 1), (uint32_t)(GR - 1), (uint32_t)(Q4_ROW_QS - 1), 0, 0);
                }
                acc = 0.0f;
                simd<float, GR> sprev[2];
                sprev[0] = 1.0f;
                sprev[1] = 1.0f;
                auto run = [&](auto ngc) SYCL_ESIMD_FUNCTION {
                constexpr int NG = decltype(ngc)::value;
                constexpr int KR = (DOPT & (1 << 16)) ? 2 : 1;   // timing-only ablation: K loop twice
                uint32_t slr = base;
#pragma unroll 1
                for (int bi = 0; bi < QB * KR; ++bi) {
                    const int b = KR == 1 ? bi : (bi & (QB - 1));
                    const uint32_t slc = KR == 1 ? ((SLOT >> (2 * (base + b))) & 3u) : slr;
                    const uint32_t sln = KR == 1 ? ((SLOT >> (2 * (base + b + 1))) & 3u) : (slr == 2u ? 0u : slr + 1u);
                    slr = sln;
                    const uint32_t xbase = slc * (uint32_t)XB3;
                    const bool lastb = bi + 1 >= QB * KR;
                    if constexpr (TS) { if (bi == 4) tsv2[5] = rdtsc(); }
                    if constexpr (TS) tsv[1 + bi] = rdtsc();   // before the wait
                    xesimd::split_barrier<xesimd::split_barrier_action::wait>();
                    if constexpr (TS) tsv[9 + (bi & 1)] = rdtsc();  // after the wait (blocks 6, 7 kept)
                    if constexpr (DYN) {
                        if (bi == 0 && k == 0) { int t = ticket(); slm_scalar_store<uint32_t>(TKO, (uint32_t)t); }   // before S_0's fence
                        if (bi == 1) {                     // every thread passed S_0 of thread 0: the ticket is visible
                            tn = (int)slm_scalar_load<uint32_t>(TKO);
                            hn = tn < ntiles;
                            if (hn) N = tile_hdr64(tiles, list, tn, ntiles, k);
                        }
                    }
                    const bool st_next = !lastb || hn;
                    if constexpr (G_BT) {
                        if constexpr (G_XF) gu3_fetch2(px, pm, xh, xs3, lastb ? N.t0 : T.t0, lastb ? N.t1 : T.t1, lastb ? 0 : b + 1);
                    } else
                    if (st_next) gu3_fetch2(px, pm, xh, xs3, lastb ? N.t0 : T.t0, lastb ? N.t1 : T.t1, lastb ? 0 : ((bi + 1) & (QB - 1)));
                    simd<uint32_t, GR> sw[2][3];
                    simd<uint16_t, GR> d16a[2], m16a[2];
                    if constexpr (G_PKS) {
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
                    } else {
                    auto gath = [&]() SYCL_ESIMD_FUNCTION {
#pragma unroll
                    for (int mat = 0; mat < 2; ++mat)
#pragma unroll
                        for (int w = 0; w < 3; ++w)
                            sw[mat][w] = gather<uint32_t, GR>(scb[mat], rows * (uint32_t)(QB * 12) + (uint32_t)(b * 12 + w * 4));
                    if constexpr (G_BT) {
#pragma unroll
                        for (int mat = 0; mat < 2; ++mat) {
                            d16a[mat] = gather<uint16_t, GR>(dpl[mat], rows * (uint32_t)(QB * 2) + (uint32_t)(b * 2));
                            m16a[mat] = gather<uint16_t, GR>(mpl[mat], rows * (uint32_t)(QB * 2) + (uint32_t)(b * 2));
                        }
                    }
                    };
                    if constexpr (G_NSF) {
                        if (b == 0 && nsv) {
#pragma unroll
                            for (int mat = 0; mat < 2; ++mat) {
#pragma unroll
                                for (int w = 0; w < 3; ++w) sw[mat][w] = nsw[mat][w];
                                d16a[mat] = nd16[mat];
                                m16a[mat] = nm16[mat];
                            }
                        } else gath();
                    } else gath();
                    }
                    if constexpr (G_BT && !G_XF) gu3_fetch2(px, pm, xh, xs3, lastb ? N.t0 : T.t0, lastb ? N.t1 : T.t1, lastb ? 0 : b + 1);
                    simd<float, GR> nz[2], dmf[2];
#pragma unroll
                    for (int mat = 0; mat < 2; ++mat) {
                        simd<uint16_t, GR> d16, m16;
                        if constexpr (G_BT) { d16 = d16a[mat]; m16 = m16a[mat]; } else {
                        d16 = gather<uint16_t, GR>(dpl[mat], rows * (uint32_t)(QB * 2) + (uint32_t)(b * 2));
                        m16 = gather<uint16_t, GR>(mpl[mat], rows * (uint32_t)(QB * 2) + (uint32_t)(b * 2));
                        }
                        simd<float, GR> dv = convert<float>(simd<half, GR>(d16.template bit_cast_view<half>())) * 16384.0f;
                        nz[mat] = 1.0f;
                        nz[mat].merge(simd<float, GR>(0.0f), dv == 0.0f);
                        simd<float, GR> scur = dv;
                        scur.merge(sprev[mat], dv == 0.0f);
                        dmf[mat] = convert<float>(simd<half, GR>(m16.template bit_cast_view<half>())) / scur;
                        simd<float, GR> ratio = sprev[mat] / scur;
                        sprev[mat] = scur;
                        if constexpr (G_BT) {
                            ratio.merge(simd<float, GR>(1.0f), simd<uint32_t, GR>((uint32_t)b) == 0u);
                            simd<float, 128> rr = ratio.template replicate<8>();
#pragma unroll
                            for (int g = 0; g < NG; ++g) acc.template select<128, 1>((g * 2 + mat) * 128) *= rr;
                        } else
                        if (b > 0) {
                            simd<float, 128> rr = ratio.template replicate<8>();
#pragma unroll
                            for (int g = 0; g < NG; ++g) acc.template select<128, 1>((g * 2 + mat) * 128) *= rr;
                        }
                    }
                    if constexpr (TS) { if (bi == 3) tsv2[0] = rdtsc(); }
                    if constexpr (G_C7) {
                        auto ld_qs = [&](int mat, int spn) SYCL_ESIMD_FUNCTION {
                            return xesimd::lsc_load_2d<uint32_t, 8, GR, 1, true, false, QLC, CH::cached>(
                                qsb[mat], (uint32_t)(Q4_ROW_QS - 1), (uint32_t)(GR - 1), (uint32_t)(Q4_ROW_QS - 1), b * 32 + spn * 8, 0);
                        };
                        auto scl = [&](int mat, int j) SYCL_ESIMD_FUNCTION {
                            simd<uint32_t, GR> scj, mnj;
                            q4k_scale_min<GR>(sw[mat][0], sw[mat][1], sw[mat][2], j, scj, mnj);
                            simd<float, GR> gj = convert<float>(scj) * nz[mat] * ((j & 1) ? 64.0f : 1024.0f);
                            return simd<half, 32>(convert<half>(gj.template replicate_vs_w_hs<GR, 1, 2, 0>(0)));
                        };
                        auto deq = [&](const simd<uint32_t, 128>& r, int j, int kh, simd<half, 32> s2) SYCL_ESIMD_FUNCTION {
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
                        raw[0] = rawn[0]; raw[1] = rawn[1];
                        if (G_BT || st_next) gu3_store<ST2>(px, pm, k, sln * (uint32_t)XB3);
                        fence<memory_kind::local>();
                        xesimd::split_barrier<xesimd::split_barrier_action::signal>();
                        simd<half, 32> s2[2];
                        simd<half, 256> Bc[2], Bn[2];
#pragma unroll
                        for (int mat = 0; mat < 2; ++mat) { s2[mat] = scl(mat, 0); Bc[mat] = deq(raw[mat], 0, 0, s2[mat]); }
#pragma unroll
                        for (int h = 0; h < 16; ++h) {
                            const int j = h >> 1, kh = h & 1, hn2 = h + 1, jn = hn2 >> 1, khn = hn2 & 1;
                            if (hn2 < 16 && (hn2 & 3) == 0) { raw[0] = rawq[0]; raw[1] = rawq[1]; }
                            auto nextdq = [&](int mat) SYCL_ESIMD_FUNCTION {
                                if (hn2 < 16) {
                                    if (khn == 0) s2[mat] = scl(mat, jn);
                                    Bn[mat] = deq(raw[mat], jn, khn, s2[mat]);
                                    if ((hn2 & 3) == 3 && (hn2 >> 2) < 3) rawq[mat] = ld_qs(mat, (hn2 >> 2) + 1);
                                }
                            };
#pragma unroll
                            for (int gh = 0; gh < (NG + 3) / 4; ++gh) {
                                constexpr int GN = NG < 4 ? NG : 4;
                                simd<uint32_t, GN * 64> axx;
                                const uint32_t ao = xbase + (uint32_t)(((j * 2 + kh) * 8 + gh * 4) * 256);
                                axx.template select<128, 1>(0) = slm_block_load<uint32_t, 128>(ao);
                                if constexpr (GN > 2) axx.template select<128, 1>(128) = slm_block_load<uint32_t, 128>(ao + 512u);
#pragma unroll
                                for (int gg = 0; gg < GN; ++gg)
#pragma unroll
                                    for (int mat = 0; mat < 2; ++mat) {
                                        const int ab = ((gh * 4 + gg) * 2 + mat) * 128;
                                        acc.template select<128, 1>(ab) = xmx::dpas<8, 8, float, float, half, half>(
                                            simd<float, 128>(acc.template select<128, 1>(ab)), Bc[mat],
                                            simd<half, 128>(axx.template select<64, 1>(gg * 64).template bit_cast_view<half>()));
                                    }
                            }
                            nextdq(0); nextdq(1);
                            if (hn2 < 16) { Bc[0] = Bn[0]; Bc[1] = Bn[1]; }
                        }
                    } else
#pragma unroll
                    for (int sp = 0; sp < 4; ++sp) {
                        if constexpr (TS) { if (bi == 3 && sp > 0) tsv2[sp] = rdtsc(); }
                        simd<uint32_t, 128> raw[2];
#pragma unroll
                        for (int mat = 0; mat < 2; ++mat)
                            raw[mat] = xesimd::lsc_load_2d<uint32_t, 8, GR, 1, true, false, CH::cached, CH::cached>(
                                qsb[mat], (uint32_t)(Q4_ROW_QS - 1), (uint32_t)(GR - 1), (uint32_t)(Q4_ROW_QS - 1),
                                b * 32 + sp * 8, 0);
                        if (sp == 0) {
                            if (G_BT || st_next) gu3_store<ST2>(px, pm, k, sln * (uint32_t)XB3);
                            fence<memory_kind::local>();
                            xesimd::split_barrier<xesimd::split_barrier_action::signal>();
                        }
#pragma unroll
                        for (int s = 0; s < 2; ++s) {
                            const int j = sp * 2 + s;
                            simd<half, 256> B[2][2];
#pragma unroll
                            for (int mat = 0; mat < 2; ++mat) {
                                simd<half, 32> s2;
                                simd<uint32_t, GR> scj, mnj;
                                q4k_scale_min<GR>(sw[mat][0], sw[mat][1], sw[mat][2], j, scj, mnj);
                                simd<float, GR> gj = convert<float>(scj) * nz[mat] * (s ? 64.0f : 1024.0f);
                                s2 = convert<half>(gj.template replicate_vs_w_hs<GR, 1, 2, 0>(0));
                                const uint32_t mk = s ? 0x00F000F0u : 0x000F000Fu;
                                simd<uint32_t, 128> p0 = raw[mat] & mk;
                                simd<uint32_t, 128> p1 = (raw[mat] >> 8) & mk;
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
                                    simd<uint32_t, GN * 64> axx;
                                    const uint32_t ao = xbase + (uint32_t)(((j * 2 + kh) * 8 + gh * 4) * 256);
                                    axx.template select<128, 1>(0) = slm_block_load<uint32_t, 128>(ao);
                                    if constexpr (GN > 2) axx.template select<128, 1>(128) = slm_block_load<uint32_t, 128>(ao + 512u);
#pragma unroll
                                    for (int gg = 0; gg < GN; ++gg)
#pragma unroll
                                        for (int mat = 0; mat < 2; ++mat) {
                                            const int ab = ((gh * 4 + gg) * 2 + mat) * 128;
                                            acc.template select<128, 1>(ab) = xmx::dpas<8, 8, float, float, half, half>(
                                                simd<float, 128>(acc.template select<128, 1>(ab)), B[mat][kh],
                                                simd<half, 128>(axx.template select<64, 1>(gg * 64).template bit_cast_view<half>()));
                                        }
                                }
                        }
                    }
                    if constexpr (TS) { if (bi == 3) tsv2[4] = rdtsc(); }
                    if constexpr (EV2) { if (lastb) xinv_gather(); }
                    simd<uint32_t, 128> bm[2];
#pragma unroll
                    for (int mat = 0; mat < 2; ++mat)
#pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            simd<uint32_t, GR> s0, m0, s1, m1;
                            q4k_scale_min<GR>(sw[mat][0], sw[mat][1], sw[mat][2], 2 * p, s0, m0);
                            q4k_scale_min<GR>(sw[mat][0], sw[mat][1], sw[mat][2], 2 * p + 1, s1, m1);
                            simd<float, GR> f0 = convert<float>(m0), f1 = convert<float>(m1);
                            simd<uint32_t, GR> pr = (f0.template bit_cast_view<uint32_t>() >> 16) |
                                                    (f1.template bit_cast_view<uint32_t>() & 0xFFFF0000u);
                            bm[mat].template select<GR, 1>(p * GR) = pr;
                            bm[mat].template select<GR, 1>((p + 4) * GR) = pr;
                        }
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
                                acc.template select<128, 1>(ab) -= mt * dmf[mat].template replicate<8>();
                            }
                    }
                    if constexpr (G_C7) {
                        if (!lastb) {
#pragma unroll
                            for (int mat = 0; mat < 2; ++mat)
                                rawn[mat] = xesimd::lsc_load_2d<uint32_t, 8, GR, 1, true, false, QLC, CH::cached>(
                                    qsb[mat], (uint32_t)(Q4_ROW_QS - 1), (uint32_t)(GR - 1), (uint32_t)(Q4_ROW_QS - 1), (b + 1) * 32, 0);
                        } else if constexpr (G_C7X) {
                            if (hn) {
                                const size_t b0 = ((size_t)N.e * FFN + (size_t)i0) * QB;
#pragma unroll
                                for (int mat = 0; mat < 2; ++mat)
                                    rawn[mat] = xesimd::lsc_load_2d<uint32_t, 8, GR, 1, true, false, QLC, CH::cached>(
                                        (const uint32_t*)((mat ? U.qs : G.qs) + b0 * 128), (uint32_t)(Q4_ROW_QS - 1),
                                        (uint32_t)(GR - 1), (uint32_t)(Q4_ROW_QS - 1), 0, 0);
                            }
                        }
                    }
                    if constexpr (G_NSF) {
                        if (lastb) {
                            nsv = hn;
                            if (hn) {
                                const size_t b0 = ((size_t)N.e * FFN + (size_t)i0) * QB;
#pragma unroll
                                for (int mat = 0; mat < 2; ++mat) {
                                    const uint32_t* sb = (const uint32_t*)((mat ? U.sc : G.sc) + b0 * 12);
#pragma unroll
                                    for (int w = 0; w < 3; ++w)
                                        nsw[mat][w] = gather<uint32_t, GR>(sb, rows * (uint32_t)(QB * 12) + (uint32_t)(w * 4));
                                    nd16[mat] = gather<uint16_t, GR>((mat ? U.d : G.d) + b0, rows * (uint32_t)(QB * 2));
                                    nm16[mat] = gather<uint16_t, GR>((mat ? U.dmin : G.dmin) + b0, rows * (uint32_t)(QB * 2));
                                }
                            }
                        }
                    }
                }
                };
                if (ng > 4) run(std::integral_constant<int, 8>{});
                else if (ng > 2) run(std::integral_constant<int, 4>{});
                else run(std::integral_constant<int, 2>{});
                if constexpr (TS) tsv[11] = rdtsc();
                // epilogue (registers + global only; the next tile's x(0) is already staged)
                constexpr bool X_EPI = (DOPT >> 19) & 1, X_NOEPI = (DOPT >> 20) & 1;   // timing-only ablations
                if constexpr (!X_NOEPI) {
                    const int st = T.st;
                    const uint32_t hgt = (uint32_t)(T.nv - 1);
                    const int cA = (i0 / 32) * 16 + ((i0 % 32) / 16) * 4;
                    constexpr int cBo = 8;
                    simd<uint32_t, 64> lane(0, 1);
                    simd<uint32_t, 64> last(hgt);
                    lane.merge(last, lane > last);
                    lane += (uint32_t)st;
                    simd<int, 64> pl;
                    pl.template select<32, 1>(0) = gather<int, 32>(list, lane.template select<32, 1>(0) * 4u);
                    pl.template select<32, 1>(32) = gather<int, 32>(list, lane.template select<32, 1>(32) * 4u);
                    simd<uint32_t, 64> tokv = simd<uint32_t, 64>(pl) >> 3;
                    if constexpr (EV1 && !EV2) xinv_gather();
                    if constexpr (!G_EPF && !G_PK2) {
#pragma unroll
                    for (int g = 0; g < 8; ++g) {
                        if (g < ng) {
                            simd<float, 8> ivt;
                            if constexpr (EV1 || EV2) ivt = ivall.template select<8, 1>(g * 8);
                            else ivt = gather<float, 8>(xinv, tokv.template select<8, 1>(g * 8) * 4u);
                            simd<float, 128> gv = acc.template select<128, 1>((g * 2 + 0) * 128) * sprev[0].template replicate<8>();
                            simd<float, 128> uv = acc.template select<128, 1>((g * 2 + 1) * 128) * sprev[1].template replicate<8>();
#pragma unroll
                            for (int t = 0; t < 8; ++t) {
                                const float iv = ivt[t];
                                gv.template select<16, 1>(t * 16) *= iv;
                                uv.template select<16, 1>(t * 16) *= iv;
                            }
                            simd<float, 128> av;
                            if constexpr (X_EPI) av = gv + uv; else av = gv / (1.0f + exp(-gv)) * uv;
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
                    } else {
                    auto epi1 = [&](auto gc) SYCL_ESIMD_FUNCTION {
                            constexpr int g = decltype(gc)::value;
                            simd<float, 8> ivt;
                            if constexpr (EV1 || EV2) ivt = ivall.template select<8, 1>(g * 8);
                            else ivt = gather<float, 8>(xinv, tokv.template select<8, 1>(g * 8) * 4u);
                            simd<float, 128> gv = acc.template select<128, 1>((g * 2 + 0) * 128) * sprev[0].template replicate<8>();
                            simd<float, 128> uv = acc.template select<128, 1>((g * 2 + 1) * 128) * sprev[1].template replicate<8>();
#pragma unroll
                            for (int t = 0; t < 8; ++t) {
                                const float iv = ivt[t];
                                gv.template select<16, 1>(t * 16) *= iv;
                                uv.template select<16, 1>(t * 16) *= iv;
                            }
                            simd<float, 128> av;
                            if constexpr (X_EPI) av = gv + uv; else av = gv / (1.0f + exp(-gv)) * uv;
                            simd<uint16_t, 128> ab = f2bf<128>(av);
                            simd<float, 128> af = bf2f<128>(ab);
                            auto am = ab.template bit_cast_view<uint16_t, 8, 16>();
                            simd<uint32_t, 32> ca, cb;
                            if constexpr (G_PK2) {   // u16 (r, 2c + h) of ca = am(r, 4c + 2h) = am(r, 2 (2c + h)); cb: + 1
                                auto ca16 = ca.template bit_cast_view<uint16_t, 8, 8>();
                                auto cb16 = cb.template bit_cast_view<uint16_t, 8, 8>();
                                ca16 = am.template select<8, 1, 8, 2>(0, 0);
                                cb16 = am.template select<8, 1, 8, 2>(0, 1);
                            } else {
                            auto cam = ca.template bit_cast_view<uint32_t, 8, 4>();
                            auto cbm = cb.template bit_cast_view<uint32_t, 8, 4>();
                            cam = convert<uint32_t>(simd<uint16_t, 32>(am.template select<8, 1, 4, 4>(0, 0))) |
                                  (convert<uint32_t>(simd<uint16_t, 32>(am.template select<8, 1, 4, 4>(0, 2))) << 16);
                            cbm = convert<uint32_t>(simd<uint16_t, 32>(am.template select<8, 1, 4, 4>(0, 1))) |
                                  (convert<uint32_t>(simd<uint16_t, 32>(am.template select<8, 1, 4, 4>(0, 3))) << 16);
                            }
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
                    };
                    if (G_EPF && ng == 8) {
                        epi1(std::integral_constant<int, 0>{});
                        epi1(std::integral_constant<int, 1>{});
                        epi1(std::integral_constant<int, 2>{});
                        epi1(std::integral_constant<int, 3>{});
                        epi1(std::integral_constant<int, 4>{});
                        epi1(std::integral_constant<int, 5>{});
                        epi1(std::integral_constant<int, 6>{});
                        epi1(std::integral_constant<int, 7>{});
                    } else {
                        if (0 < ng) epi1(std::integral_constant<int, 0>{});
                        if (1 < ng) epi1(std::integral_constant<int, 1>{});
                        if (2 < ng) epi1(std::integral_constant<int, 2>{});
                        if (3 < ng) epi1(std::integral_constant<int, 3>{});
                        if (4 < ng) epi1(std::integral_constant<int, 4>{});
                        if (5 < ng) epi1(std::integral_constant<int, 5>{});
                        if (6 < ng) epi1(std::integral_constant<int, 6>{});
                        if (7 < ng) epi1(std::integral_constant<int, 7>{});
                    }
                    }
                }
                if constexpr (TS) {
                    tsv[12] = rdtsc();
                    tsv[13] = (uint64_t)ti | ((uint64_t)ng << 32);
                    tsv[14] = (uint64_t)k;
                    tsv[15] = (tsv2[0] - tsv[4]) | ((tsv2[1] - tsv[4]) << 16) | ((tsv2[2] - tsv[4]) << 32) | ((tsv2[4] - tsv[4]) << 48);
                    if (tcount < TS_TILES)
                        block_store<uint64_t, TS_N>(tsb + ((size_t)((int)it.get_group(0) * TS_TILES + tcount) * 32 + k) * TS_N, tsv);
                    tcount++;
                }
                if constexpr ((DOPT & (1 << 16)) != 0) base = (base + 16u) % 3u; else base = base == 0 ? 2u : base - 1u;
                if (!hn) {
                    if constexpr (DYN) { if (k == 0) finish(); }
                    break;
                }
                ti = tn;
                T = N;
            }
            xesimd::split_barrier<xesimd::split_barrier_action::wait>();
        });
    });
}


// ---------------- track D: K-rotated thread classes (persistent, dynamic tickets) ----------------
// Threads of an EU phase-lock (measured with rdtsc: start offsets decay within 3-5 tiles), so the block-boundary work
// (scale gathers / decode / rescale, min term) of the 4 threads of an EU lines up and the XMX idles. Here x is staged
// per half block (128 k) and class 1 threads (k bit 3: 2 of the 4 threads of every EU) run half a block ahead in K:
// at period p (16 per tile) class 0 works on half p, class 1 on half p + 1 (half 16 = half 0 again, wrap). The block
// boundary of a class then falls in the middle of the other class's block. Class 1 rows accumulate in the rotated K
// order (block 0 second half, blocks 1..7, block 0 first half; block 0's min term after its second half), so they are
// not bitwise equal to v3 (f32 order only). Class 0 rows are bitwise equal.
// SLM: 5 half slots x 16 KB (4-ring by half index + 1 wrap slot) + 3 min slots x 2 KB.
constexpr int XH = 16384, XMB = 5 * XH, XMS = 2048;
ESIMD_INLINE void gk_fetch(simd<uint32_t, 64> (&px)[2], const uint16_t* xh, uint32_t t0, uint32_t t1, int h) {
    simd<uint32_t, 8> c(0u, 1u);
#pragma unroll
    for (int u = 0; u < 2; ++u)
        px[u] = xesimd::lsc_gather<uint32_t, 8, lsc_data_size::u32, CH::cached, CH::cached, 8, uint32_t>(
            (const uint32_t*)xh, c * 32u + ((u ? t1 : t0) * (uint32_t)(HIDDEN * 2) + (uint32_t)(h * 256)));
}
ESIMD_INLINE void gk_store(simd<uint32_t, 64> (&px)[2], int k, uint32_t base) {
    simd<uint32_t, 8> c(0u, 1u);
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int t = 2 * k + u, g = t >> 3, tl = t & 7;
        xesimd::lsc_slm_scatter<uint32_t, 8, lsc_data_size::u32, 8>(c * 2048u + (base + (uint32_t)(g * 256 + tl * 32)), px[u]);
    }
}
ESIMD_INLINE void gk_min(const uint32_t* xs3, uint32_t t0, uint32_t t1, int blk, int k, uint32_t mbase) {
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int t = 2 * k + u, g = t >> 3, tl = t & 7;
        simd<uint32_t, 8> v = block_load<uint32_t, 8>(xs3 + (size_t)(u ? t1 : t0) * (QB * 16) + blk * 16);
        slm_block_store<uint32_t, 8>(mbase + (uint32_t)(g * 256 + tl * 32), v);
    }
}

template <int DOPT = 0>
sycl::event launch_gate_up_kq_v3k(sycl::queue& q, KPlanes G, KPlanes U, const uint16_t* xh, const uint32_t* xs3,
                                  const float* xinv, const int* tiles, const int* list, const int* meta, uint16_t* act,
                                  float* asum, int maxt, int nwg) {
    sycl::ext::oneapi::experimental::properties props{sycl::ext::intel::experimental::grf_size<256>};
    static uint32_t* ctr_s = nullptr;
    if (!ctr_s) { ctr_s = sycl::malloc_device<uint32_t>(16, q); q.memset(ctr_s, 0, 64).wait(); }
    uint32_t* ctr = ctr_s;
    const size_t items = (size_t)(maxt < nwg ? maxt : nwg) * (FFN / GR);
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(items, FFN / GR), props, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            constexpr uint32_t SLOT3 = 0x24924924u;       // n % 3 for n = 0..15
            constexpr int CSH = (DOPT & 7) ? (DOPT & 7) : 3;   // class bit of k (3: 2 threads of each EU per class)
            const int nw = (int)it.get_group_range(0);
            const int ntiles = meta[0];
            const int k = (int)it.get_local_id(0);
            const int i0 = k * GR;
            const int cls = (DOPT & (1 << 4)) ? 0 : ((k >> CSH) & 1);   // bit 4: all class 0 (bitwise reference)
            constexpr uint32_t TKO = XMB + 3 * XMS;
            slm_init<XMB + 3 * XMS + 64>();
            auto ticket = [&]() SYCL_ESIMD_FUNCTION -> int {
                simd<uint32_t, 1> z0 = 0u;
                int t = (int)atomic_update<atomic_op::inc, uint32_t, 1>(ctr, z0)[0];
#pragma unroll 1
                while (t < ntiles) {
                    simd<int, 4> t0 = block_load<int, 4>(tiles + (size_t)t * 4);
                    if (!(t0[3] & 1)) break;
                    t = (int)atomic_update<atomic_op::inc, uint32_t, 1>(ctr, z0)[0];
                }
                return t;
            };
            auto finish = [&]() SYCL_ESIMD_FUNCTION {
                simd<uint32_t, 1> z1 = 4u;
                uint32_t d = atomic_update<atomic_op::inc, uint32_t, 1>(ctr, z1)[0];
                if (d == (uint32_t)nw - 1u) { simd<uint32_t, 2> zz = 0u; block_store<uint32_t, 2>(ctr, zz); }
            };
            if (k == 0) { int t = ticket(); slm_scalar_store<uint32_t>(TKO, (uint32_t)t); if (t >= ntiles) finish(); }
            barrier();
            int ti = (int)slm_scalar_load<uint32_t>(TKO);
            if (ti >= ntiles) return;                      // work-group uniform
            TileHdr T = tile_hdr64(tiles, list, ti, ntiles, k);
            simd<uint32_t, GR> rows(0u, 1u);
            simd<uint32_t, 64> px[2];
            uint32_t mb0 = 0;                              // (8 * tile count) % 3: min slot of block 0
            gk_fetch(px, xh, T.t0, T.t1, 0);
            gk_store(px, k, 0u);
            gk_min(xs3, T.t0, T.t1, 0, k, (uint32_t)XMB);
            gk_fetch(px, xh, T.t0, T.t1, 1);
            gk_store(px, k, (uint32_t)XH);
            barrier();
            xesimd::split_barrier<xesimd::split_barrier_action::signal>();
            simd<float, 2048> acc;
#pragma unroll 1
            while (true) {
                int tn = 0;
                bool hn = false;
                TileHdr N;
                N.t0 = T.t0; N.t1 = T.t1;
                const int ng = (T.nv + 7) / 8;
                const size_t blk0 = ((size_t)T.e * FFN + (size_t)i0) * QB;
                const uint32_t* scb[2] = {(const uint32_t*)(G.sc + blk0 * 12), (const uint32_t*)(U.sc + blk0 * 12)};
                const uint32_t* qsb[2] = {(const uint32_t*)(G.qs + blk0 * 128), (const uint32_t*)(U.qs + blk0 * 128)};
                const uint16_t* dpl[2] = {G.d + blk0, U.d + blk0};
                const uint16_t* mpl[2] = {G.dmin + blk0, U.dmin + blk0};
                simd<float, 64> ivall;
                acc = 0.0f;
                simd<float, GR> sprev[2];
                sprev[0] = 1.0f;
                sprev[1] = 1.0f;
                simd<uint32_t, GR> pk[2][4];
                simd<float, GR> nz[2], dmf[2];
                auto run = [&](auto ngc) SYCL_ESIMD_FUNCTION {
                constexpr int NG = decltype(ngc)::value;
#pragma unroll 1
                for (int p = 0; p < 2 * QB; ++p) {
                    const int hh = p + cls;                // half of this thread (16 = wrap to half 0)
                    const int hb = hh & 1, blk = (hh >> 1) & (QB - 1);
                    const uint32_t xbase = (hh == 2 * QB ? 4u : (uint32_t)(hh & 3)) * (uint32_t)XH;
                    const uint32_t mbase = (uint32_t)XMB + ((SLOT3 >> (2 * (mb0 + blk))) & 3u) * (uint32_t)XMS;
                    xesimd::split_barrier<xesimd::split_barrier_action::wait>();
                    if (p == 0 && k == 0) { int t = ticket(); slm_scalar_store<uint32_t>(TKO, (uint32_t)t); }
                    if (p == 1) {
                        tn = (int)slm_scalar_load<uint32_t>(TKO);
                        hn = tn < ntiles;
                        if (hn) N = tile_hdr64(tiles, list, tn, ntiles, k);
                    }
                    // staging of this period: half p + 2 (p <= 13); p 14: next tile half 0 (+ its block-0 min) and the
                    // wrap copy of this tile's half 0; p 15: next tile half 1. x is gathered here, stored after the qs loads.
                    const bool st1 = p < 2 * QB - 2 || hn;
                    const bool nxt = p >= 2 * QB - 2;
                    if (st1) gk_fetch(px, xh, nxt ? N.t0 : T.t0, nxt ? N.t1 : T.t1, nxt ? p - (2 * QB - 2) : p + 2);
                    if (hb == 0 || p == 0) {               // block start of this thread: scales of block blk, rescale
                        simd<uint32_t, GR> sw[2][3];
#pragma unroll
                        for (int mat = 0; mat < 2; ++mat)
#pragma unroll
                            for (int w = 0; w < 3; ++w)
                                sw[mat][w] = gather<uint32_t, GR>(scb[mat], rows * (uint32_t)(QB * 12) + (uint32_t)(blk * 12 + w * 4));
#pragma unroll
                        for (int mat = 0; mat < 2; ++mat) q4k_pack<GR>(sw[mat][0], sw[mat][1], sw[mat][2], pk[mat]);
#pragma unroll
                        for (int mat = 0; mat < 2; ++mat) {
                            simd<uint16_t, GR> d16 = gather<uint16_t, GR>(dpl[mat], rows * (uint32_t)(QB * 2) + (uint32_t)(blk * 2));
                            simd<uint16_t, GR> m16 = gather<uint16_t, GR>(mpl[mat], rows * (uint32_t)(QB * 2) + (uint32_t)(blk * 2));
                            simd<float, GR> dv = convert<float>(simd<half, GR>(d16.template bit_cast_view<half>())) * 16384.0f;
                            nz[mat] = 1.0f;
                            nz[mat].merge(simd<float, GR>(0.0f), dv == 0.0f);
                            simd<float, GR> scur = dv;
                            scur.merge(sprev[mat], dv == 0.0f);
                            dmf[mat] = convert<float>(simd<half, GR>(m16.template bit_cast_view<half>())) / scur;
                            simd<float, GR> ratio = sprev[mat] / scur;
                            sprev[mat] = scur;
                            if (p > 0) {
                                simd<float, 128> rr = ratio.template replicate<8>();
#pragma unroll
                                for (int g = 0; g < NG; ++g) acc.template select<128, 1>((g * 2 + mat) * 128) *= rr;
                            }
                        }
                    }
                    simd<uint32_t, GR> scw[2];             // the 4 scales of this half (one byte each)
#pragma unroll
                    for (int mat = 0; mat < 2; ++mat) scw[mat] = hb ? pk[mat][1] : pk[mat][0];
#pragma unroll
                    for (int spl = 0; spl < 2; ++spl) {
                        simd<uint32_t, 128> raw[2];
#pragma unroll
                        for (int mat = 0; mat < 2; ++mat)
                            raw[mat] = xesimd::lsc_load_2d<uint32_t, 8, GR, 1, true, false, CH::cached, CH::cached>(
                                qsb[mat], (uint32_t)(Q4_ROW_QS - 1), (uint32_t)(GR - 1), (uint32_t)(Q4_ROW_QS - 1),
                                blk * 32 + (hb * 2 + spl) * 8, 0);
                        if (spl == 0) {
                            if (st1) {
                                const int hs = nxt ? p - (2 * QB - 2) : p + 2;   // half index within its tile
                                gk_store(px, k, (uint32_t)(hs & 3) * (uint32_t)XH);
                                if (!(hs & 1)) gk_min(xs3, nxt ? N.t0 : T.t0, nxt ? N.t1 : T.t1, hs >> 1, k,
                                                      (uint32_t)XMB + ((SLOT3 >> (2 * (mb0 + (nxt ? QB : 0) + (hs >> 1)))) & 3u) * (uint32_t)XMS);
                            }
                            if (p == 2 * QB - 2) {         // wrap copy of half 0 for class 1's last period
                                gk_fetch(px, xh, T.t0, T.t1, 0);
                                gk_store(px, k, 4u * (uint32_t)XH);
                            }
                            fence<memory_kind::local>();
                            xesimd::split_barrier<xesimd::split_barrier_action::signal>();
                        }
#pragma unroll
                        for (int s = 0; s < 2; ++s) {
                            const int jj = spl * 2 + s;    // sub-block within the half
                            simd<half, 256> B[2][2];
#pragma unroll
                            for (int mat = 0; mat < 2; ++mat) {
                                simd<uint32_t, GR> scj = convert<uint32_t>(simd<uint8_t, GR>(scw[mat].template bit_cast_view<uint8_t>().template select<GR, 4>(jj)));
                                simd<float, GR> gj = convert<float>(scj) * nz[mat] * (s ? 64.0f : 1024.0f);
                                simd<half, 32> s2 = convert<half>(gj.template replicate_vs_w_hs<GR, 1, 2, 0>(0));
                                const uint32_t mk = s ? 0x00F000F0u : 0x000F000Fu;
                                simd<uint32_t, 128> p0 = raw[mat] & mk;
                                simd<uint32_t, 128> p1 = (raw[mat] >> 8) & mk;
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
                                    simd<uint32_t, GN * 64> axx;
                                    const uint32_t ao = xbase + (uint32_t)(((jj * 2 + kh) * 8 + gh * 4) * 256);
                                    axx.template select<128, 1>(0) = slm_block_load<uint32_t, 128>(ao);
                                    if constexpr (GN > 2) axx.template select<128, 1>(128) = slm_block_load<uint32_t, 128>(ao + 512u);
#pragma unroll
                                    for (int gg = 0; gg < GN; ++gg)
#pragma unroll
                                        for (int mat = 0; mat < 2; ++mat) {
                                            const int ab = ((gh * 4 + gg) * 2 + mat) * 128;
                                            acc.template select<128, 1>(ab) = xmx::dpas<8, 8, float, float, half, half>(
                                                simd<float, 128>(acc.template select<128, 1>(ab)), B[mat][kh],
                                                simd<half, 128>(axx.template select<64, 1>(gg * 64).template bit_cast_view<half>()));
                                        }
                                }
                        }
                    }
                    if (hb == 1) {                         // block end of this thread: min term of block blk
                        simd<uint32_t, 128> bm[2];
#pragma unroll
                        for (int mat = 0; mat < 2; ++mat)
#pragma unroll
                            for (int pp = 0; pp < 4; ++pp) {
                                simd<uint32_t, GR> m0 = convert<uint32_t>(simd<uint8_t, GR>(pk[mat][pp < 2 ? 2 : 3].template bit_cast_view<uint8_t>().template select<GR, 4>((2 * pp) & 3)));
                                simd<uint32_t, GR> m1 = convert<uint32_t>(simd<uint8_t, GR>(pk[mat][pp < 2 ? 2 : 3].template bit_cast_view<uint8_t>().template select<GR, 4>((2 * pp + 1) & 3)));
                                simd<float, GR> f0 = convert<float>(m0), f1 = convert<float>(m1);
                                simd<uint32_t, GR> pr = (f0.template bit_cast_view<uint32_t>() >> 16) |
                                                        (f1.template bit_cast_view<uint32_t>() & 0xFFFF0000u);
                                bm[mat].template select<GR, 1>(pp * GR) = pr;
                                bm[mat].template select<GR, 1>((pp + 4) * GR) = pr;
                            }
#pragma unroll
                        for (int g2 = 0; g2 < NG; g2 += 2) {
                            simd<uint32_t, 128> m01 = slm_block_load<uint32_t, 128>(mbase + (uint32_t)(g2 * 256));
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
                                    acc.template select<128, 1>(ab) -= mt * dmf[mat].template replicate<8>();
                                }
                        }
                    }
                }
                };
                if (ng > 4) run(std::integral_constant<int, 8>{});
                else if (ng > 2) run(std::integral_constant<int, 4>{});
                else run(std::integral_constant<int, 2>{});
                {
                    const int st = T.st;
                    const uint32_t hgt = (uint32_t)(T.nv - 1);
                    const int cA = (i0 / 32) * 16 + ((i0 % 32) / 16) * 4;
                    constexpr int cBo = 8;
                    simd<uint32_t, 64> lane(0, 1);
                    simd<uint32_t, 64> last(hgt);
                    lane.merge(last, lane > last);
                    lane += (uint32_t)st;
                    simd<int, 64> pl;
                    pl.template select<32, 1>(0) = gather<int, 32>(list, lane.template select<32, 1>(0) * 4u);
                    pl.template select<32, 1>(32) = gather<int, 32>(list, lane.template select<32, 1>(32) * 4u);
                    simd<uint32_t, 64> tv = (simd<uint32_t, 64>(pl) >> 3) * 4u;
                    ivall.template select<32, 1>(0) = gather<float, 32>(xinv, tv.template select<32, 1>(0));
                    ivall.template select<32, 1>(32) = gather<float, 32>(xinv, tv.template select<32, 1>(32));
#pragma unroll
                    for (int g = 0; g < 8; ++g) {
                        if (g < ng) {
                            simd<float, 8> ivt = ivall.template select<8, 1>(g * 8);
                            simd<float, 128> gv = acc.template select<128, 1>((g * 2 + 0) * 128) * sprev[0].template replicate<8>();
                            simd<float, 128> uv = acc.template select<128, 1>((g * 2 + 1) * 128) * sprev[1].template replicate<8>();
#pragma unroll
                            for (int t = 0; t < 8; ++t) {
                                const float iv = ivt[t];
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
                }
                mb0 = (SLOT3 >> (2 * (mb0 + QB))) & 3u;    // (mb0 + 8) % 3
                if (!hn) {
                    if (k == 0) finish();
                    break;
                }
                ti = tn;
                T = N;
            }
            xesimd::split_barrier<xesimd::split_barrier_action::wait>();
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
// the end. act / asum in the v1 down layout (q4m_loc::launch_down_q5k_v1<false>).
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
}  // namespace q4m_gb7
