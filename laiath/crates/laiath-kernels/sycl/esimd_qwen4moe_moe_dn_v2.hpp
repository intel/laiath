// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// qwen4moe MoE prefill, down + combine fused (12-09 "moedn" round). Same down mainloops as the v1 kernels of
// esimd_qwen4moe_moe_pf_v1.hpp (copied; the arithmetic per pair row is identical), but the f32 pair rows never go to
// memory: each thread (tile x 32 output columns) adds w * row of every live pair straight into out[token, cols], in a
// fixed order per token: the pairs of a token are summed in ascending expert order (= ascending sorted position), the
// first one stores, the others load + add + store. Ordering is enforced with one integer arrival counter per
// (token, 32-column chunk): the pair of rank r waits until the counter equals r, adds, fences and increments it. No
// float atomics, so the output is bitwise deterministic run to run (the sum order differs from the slot order of
// launch_combine_v1, so results differ from it in the last bits).
// Deadlock freedom: work-groups take tickets (atomic) in order; the ticket order is tile-major (ord 0) or column-slice
// major (ord 1, 4 slices of 512 columns, smaller live out set for L3); in both the predecessor of a pair (lower expert,
// so lower tile, same column chunk) holds a smaller ticket, i.e. is resident or finished.
// Needs cntr[m * 64] = 0 and *tick = 0 before the launch (caller memsets; the down region is free in this mode).
// Include after esimd_qwen4moe_moe_pf_v1.hpp (uses its helpers in q4m_pfv1::<anon>).
#pragma once
#ifndef DNV2_PF
#define DNV2_PF 0
#endif
#ifndef DNV2_TICKET
#define DNV2_TICKET 1
#endif
#ifndef DNV2_HANDOFF
#define DNV2_HANDOFF 0
#endif
#ifndef DNV2_NOFENCE
#define DNV2_NOFENCE 0
#endif
#ifndef DNV2_DEFER
#define DNV2_DEFER 0
#endif
#ifndef DNV2_DBG
#define DNV2_DBG 0
#endif
#include "esimd_qwen4moe_moe_pf_v1.hpp"

namespace q4m_pfv1 {
namespace {

ESIMD_INLINE void dn_prefetch_out(const int* list, const float* out, int st, int nv, int r0) {
#if DNV2_PF
    simd<uint32_t, 32> lane(0u, 1u);
    simd<uint32_t, 32> lc = lane;
    lc.merge(simd<uint32_t, 32>((uint32_t)(nv - 1)), lane >= (uint32_t)nv);
    simd<uint32_t, 32> pid = gather<uint32_t, 32>((const uint32_t*)list, (lc + (uint32_t)st) * 4u);
    simd<uint32_t, 32> a = ((pid >> 3) * (uint32_t)HIDDEN + (uint32_t)r0) * 4u;
    xesimd::lsc_prefetch<uint32_t, 1, lsc_data_size::default_size, CH::uncached, CH::cached, 32>((const uint32_t*)out, a);
    xesimd::lsc_prefetch<uint32_t, 1, lsc_data_size::default_size, CH::uncached, CH::cached, 32>((const uint32_t*)out, a + 64u);
#endif
}

struct DnPrep {
    simd<uint32_t, 32> tok, rank, co;
    simd<float, 32> wv;
};
ESIMD_INLINE DnPrep dn_prep(const int* list, const int* pos, const float* wgt, int st, int nv, int r0) {
    DnPrep P;

    simd<uint32_t, 32> lane(0u, 1u);
    simd<uint32_t, 32> lc = lane;
    lc.merge(simd<uint32_t, 32>((uint32_t)(nv - 1)), lane >= (uint32_t)nv);
    simd<uint32_t, 32> pc = lc + (uint32_t)st;
    simd<uint32_t, 32> pid = gather<uint32_t, 32>((const uint32_t*)list, pc * 4u);
    simd<uint32_t, 32> tok = pid >> 3;
    simd<float, 32> wv = gather<float, 32>(wgt, pid * 4u);
    simd<uint32_t, 32> rank = 0u;
#pragma unroll
    for (int j = 0; j < TOPK; ++j) {
        simd<uint32_t, 32> pj = gather<uint32_t, 32>((const uint32_t*)pos, (tok * (uint32_t)TOPK + (uint32_t)j) * 4u);
        rank.merge(rank + 1u, pj < pc);
    }
    P.tok = tok;
    P.rank = rank;
    P.wv = wv;
    P.co = (tok * (uint32_t)(HIDDEN / 32) + (uint32_t)(r0 / 32)) * 4u;
    return P;
}

#if !DNV2_HANDOFF
// Wait ordering: the pair of rank r polls its (token, chunk) counter until it equals r, then out (+)= w * row, fence,
// counter += 1. The predecessor (lower expert = lower ticket) is resident or done, so the wait terminates.
ESIMD_INLINE void flush_inc(uint32_t* cntr, simd<uint32_t, 32>& dco, simd<uint32_t, 32>& dm) {
    if ((dm != 0u).any()) {
        fence<memory_kind::global, fence_flush_op::none, fence_scope::gpu>();
        atomic_update<atomic_op::inc, uint32_t, 32>(cntr, dco, dm != 0u);
        dm = 0u;
    }
}
ESIMD_INLINE void fused_epilogue(simd<float, 1024>& acc, const DnPrep& P, float* out, uint32_t* cntr, int nv, int ng,
                                 int r0, simd<uint32_t, 32>& dco, simd<uint32_t, 32>& dm) {
    const simd<uint32_t, 32> tok = P.tok, rank = P.rank, co = P.co;
    const simd<float, 32> wv = P.wv;
    simd<uint32_t, 32> lane(0u, 1u);
    simd<uint32_t, 32> pend = 0u;
    pend.merge(simd<uint32_t, 32>(1u), lane < (uint32_t)nv);
    while ((pend != 0u).any()) {
        flush_inc(cntr, dco, dm);           // never poll while holding a deferred increment
        simd<uint32_t, 32> c = atomic_update<atomic_op::load, uint32_t, 32>(cntr, co, pend != 0u);
        simd<uint32_t, 32> rdy = 0u;
        rdy.merge(simd<uint32_t, 32>(1u), (pend != 0u) & (c == rank));
        if (!(rdy != 0u).any()) continue;
        simd<uint32_t, 32> ldm = 0u;
        ldm.merge(rdy, rank != 0u);
        simd<float, 32> o[32];
#pragma unroll
        for (int k = 0; k < 32; ++k)
            if (k < ng * 8)
                o[k] = xesimd::lsc_block_load<float, 32, lsc_data_size::default_size, CH::uncached, CH::cached>(
                    out + (size_t)tok[k] * HIDDEN + r0, simd_mask<1>(ldm[k] != 0u));
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            if (k < ng * 8) {
                const int g = k >> 3, t = k & 7;
                const float w = wv[k];
                simd<float, 32> v;
                v.template select<16, 1>(0) = acc.template select<16, 1>((g * 2) * 128 + t * 16) * w;
                v.template select<16, 1>(16) = acc.template select<16, 1>((g * 2 + 1) * 128 + t * 16) * w;
                simd<float, 32> sv = o[k] + v;
                if (ldm[k] != 0u) v = sv;
                xesimd::lsc_block_store<float, 32, lsc_data_size::default_size, CH::uncached, CH::write_back>(
                    out + (size_t)tok[k] * HIDDEN + r0, v, simd_mask<1>(rdy[k] != 0u));
            }
        }
#if DNV2_DEFER
        dco = co;                            // fence + increment deferred (persistent-grid variant, slower: 1436 us)
        dm = rdy;
#else
        fence<memory_kind::global, fence_flush_op::none, fence_scope::gpu>();
        atomic_update<atomic_op::inc, uint32_t, 32>(cntr, co, rdy != 0u);
#endif
        pend.merge(simd<uint32_t, 32>(0u), rdy != 0u);
    }
}
#else
// Hand-off ordering per (token, 32-column chunk) state word: bits 0..7 arrived[rank], 8..15 deposited[rank], 16..19 p =
// number of ranks already summed into out. Arrival of rank r: bit_or arrived; if p == r it owns the chain (adds its row
// to out from registers, then takes every later rank already deposited, in order, holding the running sum in
// registers); else it deposits w * row to buf[token * 8 + r] and sets deposited. The owner releases by CAS p -> n
// (fails if rank n arrived meanwhile: then it takes n). Only waits: owner for a deposit already in flight.
ESIMD_INLINE void fused_epilogue(simd<float, 1024>& acc, const DnPrep& P, float* out, float* buf, uint32_t* stw, int nv,
                                 int ng, int r0) {
    const simd<uint32_t, 32> tok = P.tok, rank = P.rank, co = P.co;
    const simd<float, 32> wv = P.wv;
    simd<uint32_t, 32> lane(0u, 1u);
    const simd_mask<32> vm = lane < (uint32_t)nv;
#define DN_ROW(k) acc.template select<16, 1>(((k >> 3) * 2) * 128 + (k & 7) * 16)
#define DN_ROW1(k) acc.template select<16, 1>(((k >> 3) * 2 + 1) * 128 + (k & 7) * 16)
#define DN_FORK _Pragma("unroll") for (int k = 0; k < 32; ++k) if (k < ng * 8)
    DN_FORK {
        const float w = wv[k];
        DN_ROW(k) = DN_ROW(k) * w;
        DN_ROW1(k) = DN_ROW1(k) * w;
    }
    const simd<uint32_t, 32> abit = simd<uint32_t, 32>(1u) << rank;
    simd<uint32_t, 32> old = atomic_update<atomic_op::bit_or, uint32_t, 32>(stw, co, abit, vm);
    simd<uint32_t, 32> own = 0u, dep = 0u;
    own.merge(simd<uint32_t, 32>(1u), vm & ((old >> 16) == rank));
    dep.merge(simd<uint32_t, 32>(1u), vm & (own == 0u));
    if ((dep != 0u).any()) {
        DN_FORK {
            simd<float, 32> v;
            v.template select<16, 1>(0) = DN_ROW(k);
            v.template select<16, 1>(16) = DN_ROW1(k);
            xesimd::lsc_block_store<float, 32, lsc_data_size::default_size, CH::uncached, CH::write_back>(
                buf + ((size_t)tok[k] * TOPK + rank[k]) * HIDDEN + r0, v, simd_mask<1>(dep[k] != 0u));
        }
        fence<memory_kind::global, fence_flush_op::none, fence_scope::gpu>();
        atomic_update<atomic_op::bit_or, uint32_t, 32>(stw, co, abit << 8, dep != 0u);
    }
    if (!(own != 0u).any()) return;
    // owners: running sum = out (ranks < r) + own row
    simd<uint32_t, 32> ldm = 0u;
    ldm.merge(own, rank != 0u);
    if ((ldm != 0u).any()) {
        simd<float, 32> o[32];
        DN_FORK o[k] = xesimd::lsc_block_load<float, 32, lsc_data_size::default_size, CH::uncached, CH::cached>(
            out + (size_t)tok[k] * HIDDEN + r0, simd_mask<1>(ldm[k] != 0u));
        DN_FORK if (ldm[k] != 0u) {
            DN_ROW(k) = o[k].template select<16, 1>(0) + DN_ROW(k);
            DN_ROW1(k) = o[k].template select<16, 1>(16) + DN_ROW1(k);
        }
    }
    auto store_out = [&](const simd<uint32_t, 32>& msk) {
        DN_FORK {
            simd<float, 32> v;
            v.template select<16, 1>(0) = DN_ROW(k);
            v.template select<16, 1>(16) = DN_ROW1(k);
            xesimd::lsc_block_store<float, 32, lsc_data_size::default_size, CH::uncached, CH::write_back>(
                out + (size_t)tok[k] * HIDDEN + r0, v, simd_mask<1>(msk[k] != 0u));
        }
    };
    simd<uint32_t, 32> n = rank + 1u;
    simd<uint32_t, 32> act = own, fin = 0u;
    fin.merge(own, n == (uint32_t)TOPK);
    act.merge(simd<uint32_t, 32>(0u), fin != 0u);
    if ((fin != 0u).any()) store_out(fin);
    while ((act != 0u).any()) {
        simd<uint32_t, 32> cur = atomic_update<atomic_op::load, uint32_t, 32>(stw, co, act != 0u);
        simd<uint32_t, 32> has = 0u, rel = 0u;
        has.merge(act, ((cur >> n) & 1u) != 0u);
        rel.merge(act, has == 0u);
        if ((rel != 0u).any()) {
            store_out(rel);
            fence<memory_kind::global, fence_flush_op::none, fence_scope::gpu>();
            simd<uint32_t, 32> nw = (cur & 0xFFFFu) | (n << 16);
            simd<uint32_t, 32> res = atomic_update<atomic_op::cmpxchg, uint32_t, 32>(stw, co, nw, cur, rel != 0u);
            act.merge(simd<uint32_t, 32>(0u), (rel != 0u) & (res == cur));
        }
        if ((has != 0u).any()) {
            // wait for the deposits already in flight
            simd<uint32_t, 32> need = has;
            need.merge(simd<uint32_t, 32>(0u), ((cur >> (n + 8u)) & 1u) != 0u);
            while ((need != 0u).any()) {
                simd<uint32_t, 32> c2 = atomic_update<atomic_op::load, uint32_t, 32>(stw, co, need != 0u);
                need.merge(simd<uint32_t, 32>(0u), ((c2 >> (n + 8u)) & 1u) != 0u);
            }
            simd<float, 32> o[32];
            DN_FORK o[k] = xesimd::lsc_block_load<float, 32, lsc_data_size::default_size, CH::uncached, CH::cached>(
                buf + ((size_t)tok[k] * TOPK + n[k]) * HIDDEN + r0, simd_mask<1>(has[k] != 0u));
            DN_FORK if (has[k] != 0u) {
                DN_ROW(k) = DN_ROW(k) + o[k].template select<16, 1>(0);
                DN_ROW1(k) = DN_ROW1(k) + o[k].template select<16, 1>(16);
            }
            n.merge(n + 1u, has != 0u);
            simd<uint32_t, 32> dn = 0u;
            dn.merge(has, n == (uint32_t)TOPK);
            if ((dn != 0u).any()) {
                store_out(dn);
                act.merge(simd<uint32_t, 32>(0u), dn != 0u);
            }
        }
    }
#undef DN_ROW
#undef DN_ROW1
#undef DN_FORK
}
#endif

template <bool OLDACT>
sycl::event launch_down_q5k_dnv2(sycl::queue& q, const uint16_t* dd, const uint16_t* dmn, const uint8_t* scales,
                           const uint8_t* qh, const uint8_t* qs, const uint16_t* act, const float* asum,
                           const int* tiles, const int* meta, const int* list, const int* pos, const float* wgt, float* out,
                           uint32_t* stw, int ord, int maxt, int tick_off) {
    sycl::ext::oneapi::experimental::properties props{sycl::ext::intel::experimental::grf_size<256>};
    const size_t items = (size_t)maxt * (HIDDEN / 32);
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(items, 16), props, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const int lid = (int)it.get_local_id(0);
            slm_init<64>();
            if (lid == 0) {              // in-order work-group tickets: a pair's predecessor always holds a smaller one
                simd<uint32_t, 1> tk1 = atomic_update<atomic_op::inc, uint32_t, 1>(stw + tick_off, simd<uint32_t, 1>(0u),
                                                                                simd_mask<1>(1));
                slm_block_store<uint32_t, 4>(0, simd<uint32_t, 4>(tk1[0]));
            }
            barrier();
            const int tk = (int)slm_block_load<uint32_t, 4>(0)[0];
            const int nt = meta[0];
            // ord = number of column slices (1, 2, 4), slice-major ticket order
            const int cps = 4 / ord, per = nt * cps;
            const int sl = tk / per, rem = tk - sl * per;
            const int ti = rem / cps;
            const int cg = sl * cps + (rem - ti * cps);
            if (sl >= ord) return;
            simd<uint32_t, 32> dco = 0u, dm = 0u;
            const int r0 = (cg * 16 + lid) * 32;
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
            const DnPrep P = dn_prep(list, pos, wgt, st, nv, r0);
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
            fused_epilogue(acc, P, out, stw, nv, ng, r0, dco, dm);
        });
    });
}

sycl::event launch_down_q6k_dnv2(sycl::queue& q, const uint8_t* ql, const uint8_t* qh, const int8_t* scales,
                               const uint16_t* dd, const uint16_t* act, const float* asum, const int* tiles,
                               const int* meta, const int* list, const int* pos, const float* wgt, float* out,
                           uint32_t* stw, int ord, int maxt, int tick_off) {
    sycl::ext::oneapi::experimental::properties props{sycl::ext::intel::experimental::grf_size<256>};
    const size_t items = (size_t)maxt * (HIDDEN / 32);
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(items, 16), props, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const int lid = (int)it.get_local_id(0);
            slm_init<64>();
            if (lid == 0) {              // in-order work-group tickets: a pair's predecessor always holds a smaller one
                simd<uint32_t, 1> tk1 = atomic_update<atomic_op::inc, uint32_t, 1>(stw + tick_off, simd<uint32_t, 1>(0u),
                                                                                simd_mask<1>(1));
                slm_block_store<uint32_t, 4>(0, simd<uint32_t, 4>(tk1[0]));
            }
            barrier();
            const int tk = (int)slm_block_load<uint32_t, 4>(0)[0];
            const int nt = meta[0];
            // ord = number of column slices (1, 2, 4), slice-major ticket order
            const int cps = 4 / ord, per = nt * cps;
            const int sl = tk / per, rem = tk - sl * per;
            const int ti = rem / cps;
            const int cg = sl * cps + (rem - ti * cps);
            if (sl >= ord) return;
            simd<uint32_t, 32> dco = 0u, dm = 0u;
            const int r0 = (cg * 16 + lid) * 32;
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
            const DnPrep P = dn_prep(list, pos, wgt, st, nv, r0);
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
            fused_epilogue(acc, P, out, stw, nv, ng, r0, dco, dm);
        });
    });
}

}  // namespace
}  // namespace q4m_pfv1
