// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// q4m_dec I5 (12-23): latency-hiding variants of the MoE prefill down kernels q4m_pfv1::launch_down_q5k_v1<false> and
// launch_down_q6k_v1 (same thread mapping, inputs, outputs and per-output arithmetic, so bitwise equal to v1).
// Pattern = the gate_up g_b7 study applied to down (KO moe-prefill-gguf-grouped + hw-profile-and-asm-analysis):
// v1 stalls on SBID (29% of samples, ULT m=4096) because the act tile (32 GRF), its asum and the qs chunk are loaded
// right before their use inside unroll-1 loops, and the 4 per-group DPAS pairs share one temp behind a jmpi each.
// OPT bits (LAIATH_MOE_DN_P):
//   1 BF: branch-free groups (rows >= nv of the 2D act / asum loads read 0, the 2D stores clip them) and one DPAS temp
//         per group, so the 8 DPAS of a (sub-block, 16-row half) issue back to back before the f32 scale updates
//   2 PA: act tile + asum of the next sub-block loaded one sub-block ahead (ping-pong buffers, no copies)
//   4 PQ: qs (Q5_K) / ql (Q6_K) chunk of the next step loaded one step ahead (ping-pong)
// Used only by esimd_qwen4moe_moe_pf_v1_lgrf.cpp; included after esimd_qwen4moe_moe_pf_v1.hpp.
#pragma once
#include "esimd_qwen4moe_moe_pf_v1.hpp"

namespace q4m_pfv1 {
namespace {

template <int OPT>
sycl::event launch_down_q5k_p(sycl::queue& q, const uint16_t* dd, const uint16_t* dmn, const uint8_t* scales,
                              const uint8_t* qh, const uint8_t* qs, const uint16_t* act, const float* asum,
                              const int* tiles, const int* meta, float* down, int maxt) {
    constexpr bool BF = (OPT & 1) != 0, PA = (OPT & 2) != 0, PQ = (OPT & 4) != 0;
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
            simd<uint32_t, 32> dw = block_load<uint32_t, 32>((const uint32_t*)dd + rb);
            simd<uint32_t, 32> mw = block_load<uint32_t, 32>((const uint32_t*)dmn + rb);
            const uint32_t* scp = (const uint32_t*)(scales + rb * 24);
            const uint8_t* qs_b = qs + rb * 256;
            const uint8_t* qh_b = qh + rb * 64;
            auto ldA = [&](int S) SYCL_ESIMD_FUNCTION {
                return xesimd::lsc_load_2d<uint32_t, 8, 32, 2, false, false, CH::cached, CH::cached>(
                    (const uint32_t*)actb, (uint32_t)(FFN * 2 - 1), hgt, (uint32_t)(FFN * 2 - 1), S * 16, 0);
            };
            auto ldS = [&](int S) SYCL_ESIMD_FUNCTION {
                return xesimd::lsc_load_2d<float, 2, 32, 1, false, false, CH::cached, CH::cached>(
                    asb, (uint32_t)((FFN / 16) * 4 - 1), hgt, (uint32_t)((FFN / 16) * 4 - 1), S * 2, 0);
            };
            auto ldQ = [&](int c, simd<uint32_t, 128> (&qq)[2]) SYCL_ESIMD_FUNCTION {
#pragma unroll
                for (int hr = 0; hr < 2; ++hr)
                    qq[hr] = xesimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false, CH::cached, CH::cached>(
                        (const uint32_t*)qs_b, 255u, 31u, 255u, c, hr * 16);
            };
            simd<uint32_t, 16> rw(0u, 6u);
            simd<float, 1024> acc = 0.0f;
            simd<uint32_t, 512> Ab[2];
            simd<float, 64> Sb[2];
            simd<uint32_t, 128> Qb[2][2];
            if constexpr (PA) { Ab[0] = ldA(0); Sb[0] = ldS(0); }
            if constexpr (PQ) ldQ(0, Qb[0]);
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
                        (const uint32_t*)qh_b, 63u, 31u, 63u, b * 8, hr * 16);
                }
#pragma unroll 1
                for (int sp2 = 0; sp2 < 2; ++sp2) {
#pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        const int sp = sp2 * 2 + u;
                        simd<uint32_t, 128> qsr[2];
                        if constexpr (PQ) {
                            qsr[0] = Qb[u][0];
                            qsr[1] = Qb[u][1];
                            int cn = b * 32 + sp * 8 + 8;
                            cn = cn > 56 ? 56 : cn;
                            ldQ(cn, Qb[u ^ 1]);
                        } else {
                            ldQ(b * 32 + sp * 8, qsr);
                        }
#pragma unroll
                        for (int s = 0; s < 2; ++s) {
                            const int j = sp * 2 + s;
                            const int S = b * 8 + j;           // 32-column act sub-block; S & 1 == s
                            simd<uint32_t, 512> A;
                            simd<float, 64> s2;
                            if constexpr (PA) {
                                A = Ab[s];
                                s2 = Sb[s];
                                const int Sn = S + 1 > 15 ? 15 : S + 1;
                                Ab[s ^ 1] = ldA(Sn);
                                Sb[s ^ 1] = ldS(Sn);
                            } else {
                                A = ldA(S);
                                s2 = ldS(S);
                            }
                            simd<float, 32> Ssum = s2.template select<32, 2>(0) + s2.template select<32, 2>(1);
#pragma unroll
                            for (int hr = 0; hr < 2; ++hr) {
                                simd<uint32_t, 16> scu, mnu;
                                q4k_scale_min<16>(W0[hr], W1[hr], W2[hr], j, scu, mnu);
                                simd<float, 16> ds = dbf[hr] * convert<float>(scu);
                                simd<float, 16> dm = mbf[hr] * convert<float>(mnu) + 128.0f * ds;
                                simd<uint32_t, 128> w = qsr[hr];
                                if (s) w = w >> 4;
                                simd<uint32_t, 128> hb = qhr[hr] >> j;
                                simd<uint32_t, 128> B0 = (w & 0x000F000Fu) | ((hb & 0x00010001u) << 4) | 0x43004300u;
                                simd<uint32_t, 128> B1 = ((w >> 8) & 0x000F000Fu) | (((hb >> 8) & 0x00010001u) << 4) | 0x43004300u;
                                simd<bf16, 256> b0 = B0.template bit_cast_view<bf16>();
                                simd<bf16, 256> b1 = B1.template bit_cast_view<bf16>();
                                simd<float, 128> dsr = ds.template replicate<8>();
                                if constexpr (BF) {
                                    simd<float, 128> tp[4];
#pragma unroll
                                    for (int g = 0; g < 4; ++g) {
                                        simd<bf16, 128> a0 = A.template select<64, 1>(g * 64).template bit_cast_view<bf16>();
                                        simd<bf16, 128> a1 = A.template select<64, 1>(256 + g * 64).template bit_cast_view<bf16>();
                                        tp[g] = xmx::dpas<8, 8, float, bf16, bf16>(b0, a0);
                                        tp[g] = xmx::dpas<8, 8, float, float, bf16, bf16>(tp[g], b1, a1);
                                    }
#pragma unroll
                                    for (int g = 0; g < 4; ++g) {
                                        const int ab = (g * 2 + hr) * 128;
                                        simd<float, 128> v = acc.template select<128, 1>(ab);
                                        v += tp[g] * dsr;
#pragma unroll
                                        for (int t = 0; t < 8; ++t)
                                            v.template select<16, 1>(t * 16) -= dm * (float)Ssum[g * 8 + t];
                                        acc.template select<128, 1>(ab) = v;
                                    }
                                } else {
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

}  // namespace
}  // namespace q4m_pfv1
