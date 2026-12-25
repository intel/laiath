// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// qwen4moe decode MoE block of an IQ4_XS layer (layers 0-7) in THREE launches (kernel_optimizer run
// q4m_s1p_moe_decode_r1, node 1; std GRF). Qwen4Moe only; new symbol only. Replaces, at m = 1, the
// 12-launch chain of forward/qwen4moe_moe.rs moe_iq4xs_rows (router matvec_f32_batched ->
// top_k_softmax_batched -> laiath_moe_iq4xs_gate_up_swiglu_rows_f32 -> q5_k SOA batched_perbatch down
// -> moe_weighted_sum_f32_m -> Q8_0 SOA shexp gate / up -> swiglu -> shexp down -> shexp gate_inp
// matvec -> sigmoid -> scaled_add). m > 1 and prefill keep that chain.
//   L1 (ESIMD, 769 threads): router logits (256 rows f32) | shexp gate+up Q8_0 + swiglu -> sha[512]
//                            | shexp gate_inp dot + sigmoid -> ssc
//   L2 (SIMT sg16, 512 WGs): per-WG top-8 + softmax (SG0, SLM broadcast; WG0 publishes idx/wgt),
//                            routed IQ4_XS gate/up swiglu for 8 x 512 rows (moe_iq4xs_rows.cpp math)
//   L3 (ESIMD, 2048 threads): per output row i: Q5_K down for the 8 experts (SOA planes), fixed
//                            j order weighted combine, + sigmoid(gsh.x) * Q8_0 shexp down. One writer per i.
// Top-8 = 8 argmax rounds over the logits, ties -> lowest index; softmax over the 8 selected logits.
// A round with no logit > -inf (NaN / -inf input) selects expert 0, never an out-of-range id.
// Q5_K down reads the legacy (verbatim) qh layout only: the caller refuses LAIATH_Q5K_SHUFFLE.
// Fixed-order reductions, no atomics: deterministic run to run. Weights are read in place:
// IQ4_XS raw GGUF rows (expert stride 512 * 8 * 136 B), Q5_K SOA planes (weights.rs
// convert_moe_q5k_to_soa, legacy qh), Q8_0 SOA (scales fp16 [rows * cols/32], values int8 [rows * cols]).
//
// Layouts: x f32 [2048]; router_w f32 [256, 2048]; shexp_gate_inp f32 [2048]; out f32 [2048].
// Scratch (caller-owned, device): logits f32 [256], idx i32 [8], wgt f32 [8], act f32 [8 * 512],
// sha f32 [512], ssc f32 [1]; no zeroing needed.
// Only hidden 2048, ffn 512, n_experts 256, k 8; any other shape, a null pointer or a misaligned
// pointer returns -4 without launching. -1/-2/-3 SYCL / std / foreign exception.
#pragma clang fp contract(off) reassociate(off)
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>
#include <cstdio>
#include <limits>
#include "ffi.h"

extern sycl::queue& get_queue();

#ifndef Q4M_L3_RPT
#define Q4M_L3_RPT 1
#endif

namespace q4m_moe_dec {

using namespace sycl::ext::intel::esimd;

constexpr int HIDDEN = 2048, FFN = 512, NEXP = 256, TOPK = 8;
constexpr int BLK_PER_ROW_Q5 = FFN / 256;  // 2

ESIMD_INLINE float esimd_exp1(float v) {
    simd<float, 8> t(v);
    simd<float, 8> r = exp(t);
    return r[0];
}

// dot of f32[2048] weight row with x (x in global/L1)
ESIMD_INLINE float dot_f32_2048(const float* w, const float* x) {
    constexpr int CH = 64, UNR = 8;
    simd<float, CH> acc = 0.0f;
#pragma unroll 1
    for (int o = 0; o < HIDDEN; o += CH * UNR) {
        simd<float, CH> wv[UNR], xv[UNR];
#pragma unroll
        for (int u = 0; u < UNR; ++u) {
            wv[u] = block_load<float, CH>(w + o + u * CH);
            xv[u] = block_load<float, CH>(x + o + u * CH);
        }
#pragma unroll
        for (int u = 0; u < UNR; ++u) acc += wv[u] * xv[u];
    }
    return detail::sum<float, float, CH>(acc);
}

// ============================ launch 1 ============================
sycl::event launch1(sycl::queue& q, const float* x, const float* router_w,
                    const void* sg_s, const void* sg_v, const void* su_s, const void* su_v,
                    const float* gate_inp, float* logits, float* sha, float* ssc) {
    constexpr int N_TASK = NEXP + FFN + 1;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>(N_TASK), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
            const int t = (int)id[0];
            if (t < NEXP) {
                logits[t] = dot_f32_2048(router_w + (size_t)t * HIDDEN, x);
            } else if (t < NEXP + FFN) {
                const int i = t - NEXP;
                const int8_t* gv = (const int8_t*)sg_v + (size_t)i * HIDDEN;
                const int8_t* uv = (const int8_t*)su_v + (size_t)i * HIDDEN;
                simd<float, 64> gsc = convert<float>(block_load<sycl::half, 64>((const sycl::half*)sg_s + (size_t)i * 64));
                simd<float, 64> usc = convert<float>(block_load<sycl::half, 64>((const sycl::half*)su_s + (size_t)i * 64));
                simd<float, 32> ga = 0.0f, ua = 0.0f;
#pragma unroll 1
                for (int o = 0; o < HIDDEN; o += 256) {
                    simd<int8_t, 256> gq = block_load<int8_t, 256>(gv + o, properties{alignment<16>});
                    simd<int8_t, 256> uq = block_load<int8_t, 256>(uv + o, properties{alignment<16>});
                    simd<float, 256> xv;
#pragma unroll
                    for (int u = 0; u < 4; ++u) xv.template select<64, 1>(u * 64) = block_load<float, 64>(x + o + u * 64);
#pragma unroll
                    for (int b = 0; b < 8; ++b) {
                        simd<float, 32> xb = xv.template select<32, 1>(b * 32);
                        simd<float, 32> gf = simd<float, 32>(gq.template select<32, 1>(b * 32));
                        simd<float, 32> uf = simd<float, 32>(uq.template select<32, 1>(b * 32));
                        ga += (gf * xb) * (float)gsc[o / 32 + b];
                        ua += (uf * xb) * (float)usc[o / 32 + b];
                    }
                }
                const float g = detail::sum<float, float, 32>(ga);
                const float u = detail::sum<float, float, 32>(ua);
                sha[i] = (g / (1.0f + esimd_exp1(-g))) * u;
            } else {
                const float v = dot_f32_2048(gate_inp, x);
                ssc[0] = 1.0f / (1.0f + esimd_exp1(-v));
            }
        });
    });
}

// ============================ launch 2 ============================
constexpr int Q4Q_SG = 16;
constexpr int Q4Q_SGS = 8;
constexpr int Q4Q_STEP = 256;
constexpr int Q4Q_BB = 136;
constexpr int8_t Q4Q_KVALUES[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
constexpr long long IQ4_STRIDE = (long long)FFN * (HIDDEN / 256) * 136;  // 557056 B

struct L2Kernel {
    const uint8_t* gate;
    const uint8_t* up;
    const float* x;
    const float* logits;
    float* act;
    int* idx_out;
    float* wgt_out;
    sycl::local_accessor<float, 1> kv_slm;
    sycl::local_accessor<int, 1> idx_slm;

    [[sycl::reqd_sub_group_size(Q4Q_SG)]] void operator()(sycl::nd_item<1> it) const {
        const int lid = (int)it.get_local_id(0);
        float* kv = kv_slm.template get_multi_ptr<sycl::access::decorated::no>().get();
        int* sidx = idx_slm.template get_multi_ptr<sycl::access::decorated::no>().get();
        auto sg = it.get_sub_group();
        const int lane = (int)sg.get_local_linear_id();
        const int sgid = (int)sg.get_group_linear_id();
        if (lid < 16) kv[lid] = (float)Q4Q_KVALUES[lid];
        if (sgid == 0) {
            // top-8 over 256 logits: 8 argmax rounds, ties -> lowest index
            float v[16];
#pragma unroll
            for (int k = 0; k < 16; ++k) v[k] = logits[k * 16 + lane];
            float sv[8];
            int si[8];
#pragma unroll
            for (int r = 0; r < TOPK; ++r) {
                float bv = -std::numeric_limits<float>::infinity();
                int bi = 0x7fffffff;
#pragma unroll
                for (int k = 0; k < 16; ++k) {
                    if (v[k] > bv) { bv = v[k]; bi = k * 16 + lane; }
                }
                const float m = sycl::reduce_over_group(sg, bv, sycl::maximum<float>());
                const int cand = (bv == m) ? bi : 0x7fffffff;
                const int mi_raw = sycl::reduce_over_group(sg, cand, sycl::minimum<int>());
                // Fewer than 8 logits > -inf (NaN / -inf router input): no candidate this round. Take
                // expert 0 like laiath_top_k_softmax_batched's unfilled slot (t_i = 0) instead of
                // indexing expert 0x7fffffff (out-of-bounds weight reads in L2 and L3).
                const int mi = (mi_raw < NEXP) ? mi_raw : 0;
                sv[r] = m; si[r] = mi;
#pragma unroll
                for (int k = 0; k < 16; ++k) {
                    if (k * 16 + lane == mi) v[k] = -std::numeric_limits<float>::infinity();
                }
            }
            if (lane == 0) {
#pragma unroll
                for (int j = 0; j < TOPK; ++j) sidx[j] = si[j];
                if (it.get_group(0) == 0) {
                    const float max_v = sv[0];
                    float sum = 0.0f;
                    float ex[TOPK];
#pragma unroll
                    for (int j = 0; j < TOPK; ++j) { ex[j] = sycl::exp(sv[j] - max_v); sum += ex[j]; }
                    const float inv_sum = 1.0f / sum;
#pragma unroll
                    for (int j = 0; j < TOPK; ++j) { idx_out[j] = si[j]; wgt_out[j] = ex[j] * inv_sum; }
                }
            }
        }
        sycl::group_barrier(it.get_group());

        const size_t g = (size_t)it.get_group(0) * Q4Q_SGS + (size_t)sgid;
        const size_t r_ = g / (size_t)FFN;
        const int i = (int)(g % (size_t)FFN);
        const int r = (int)r_;
        const int e = sidx[r];
        const int ib = lane >> 1;
        const int j0 = (lane & 1) * 8;
        const size_t rb = (size_t)(HIDDEN / Q4Q_STEP) * Q4Q_BB;
        constexpr int nsteps = HIDDEN / Q4Q_STEP;
        const size_t wofs = (size_t)e * (size_t)IQ4_STRIDE + (size_t)i * rb;
        const uint8_t* gw = gate + wofs;
        const uint8_t* uw = up + wofs;
        float acc_gate = 0.0f, acc_up = 0.0f;
#pragma unroll
        for (int s = 0; s < nsteps; ++s) {
            const int c0 = s * Q4Q_STEP + ib * 32 + j0;
            float xa[8], xb[8];
            const sycl::vec<float, 4>* xp0 = reinterpret_cast<const sycl::vec<float, 4>*>(x + c0);
            const sycl::vec<float, 4>* xp1 = reinterpret_cast<const sycl::vec<float, 4>*>(x + c0 + 16);
            const sycl::vec<float, 4> x00 = xp0[0], x01 = xp0[1], x10 = xp1[0], x11 = xp1[1];
            xa[0] = x00[0]; xa[1] = x00[1]; xa[2] = x00[2]; xa[3] = x00[3];
            xa[4] = x01[0]; xa[5] = x01[1]; xa[6] = x01[2]; xa[7] = x01[3];
            xb[0] = x10[0]; xb[1] = x10[1]; xb[2] = x10[2]; xb[3] = x10[3];
            xb[4] = x11[0]; xb[5] = x11[1]; xb[6] = x11[2]; xb[7] = x11[3];
            float wv[16];
#pragma unroll
            for (int wsel = 0; wsel < 2; ++wsel) {
                const uint8_t* blk = (wsel == 0 ? gw : uw) + (size_t)s * Q4Q_BB;
                const sycl::vec<uint32_t, 2> hd = *reinterpret_cast<const sycl::vec<uint32_t, 2>*>(blk);
                const sycl::vec<uint32_t, 2> qq = *reinterpret_cast<const sycl::vec<uint32_t, 2>*>(blk + 8 + ib * 16 + j0);
                const uint32_t h0 = hd[0], h1 = hd[1];
                const float d = (float)sycl::bit_cast<sycl::half>((uint16_t)(h0 & 0xffffu));
                const uint32_t sh = h0 >> 16;
                const uint32_t sl = (h1 >> (8 * (ib >> 1))) & 0xffu;
                const int ls = (int)(((sl >> (4 * (ib & 1))) & 0xfu) | (((sh >> (2 * ib)) & 3u) << 4));
                const float dl = d * (float)(ls - 32);
#pragma unroll
                for (int ii = 0; ii < 8; ++ii) {
                    const uint32_t qv = ((ii < 4 ? qq[0] : qq[1]) >> (8 * (ii & 3))) & 0xffu;
                    wv[ii]     = dl * kv[qv & 0xfu];
                    wv[8 + ii] = dl * kv[qv >> 4];
                }
                float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
                for (int ii = 0; ii < 8; ++ii) {
                    a0 = sycl::fma(wv[ii], xa[ii], a0);
                    a1 = sycl::fma(wv[8 + ii], xb[ii], a1);
                }
                if (wsel == 0) acc_gate += a0 + a1; else acc_up += a0 + a1;
            }
        }
        const float gsum = sycl::reduce_over_group(sg, acc_gate, sycl::plus<float>());
        const float usum = sycl::reduce_over_group(sg, acc_up, sycl::plus<float>());
        if (lane == 0) {
            act[(size_t)r * FFN + i] = (gsum / (1.0f + sycl::exp(-gsum))) * usum;
        }
    }
};

sycl::event launch2(sycl::queue& q, const void* gate, const void* up, const float* x, const float* logits,
                    float* act, int* idx_out, float* wgt_out) {
    constexpr size_t n_wg = (size_t)TOPK * FFN / Q4Q_SGS;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> kv_slm(sycl::range<1>(16), h);
        sycl::local_accessor<int, 1> idx_slm(sycl::range<1>(8), h);
        L2Kernel kern{static_cast<const uint8_t*>(gate), static_cast<const uint8_t*>(up), x, logits, act,
                      idx_out, wgt_out, kv_slm, idx_slm};
        h.parallel_for(sycl::nd_range<1>(n_wg * (size_t)(Q4Q_SGS * Q4Q_SG), (size_t)(Q4Q_SGS * Q4Q_SG)), kern);
    });
}

// ============================ launch 3 ============================
ESIMD_INLINE void q5k_scales(const uint8_t* scales /*24 B for 2 blocks*/, simd<float, 8>* sc, simd<float, 8>* mn) {
    simd<uint8_t, 16> s0 = block_load<uint8_t, 16>(scales, properties{alignment<8>});
    simd<uint8_t, 8> s1 = block_load<uint8_t, 8>(scales + 16, properties{alignment<8>});
    // block 0: bytes 0..11 ; block 1: bytes 12..23
    simd<int32_t, 24> s;
    s.template select<16, 1>(0) = s0;
    s.template select<8, 1>(16) = s1;
#pragma unroll
    for (int b = 0; b < 2; ++b) {
        simd<int32_t, 4> a = s.template select<4, 1>(b * 12);       // scales[0..3]
        simd<int32_t, 4> c = s.template select<4, 1>(b * 12 + 4);   // scales[4..7]
        simd<int32_t, 4> d = s.template select<4, 1>(b * 12 + 8);   // scales[8..11]
        simd<int32_t, 4> sc_lo = a & 63;
        simd<int32_t, 4> mn_lo = c & 63;
        simd<int32_t, 4> sc_hi = (d & 0x0F) | ((a >> 6) << 4);
        simd<int32_t, 4> mn_hi = (d >> 4) | ((c >> 6) << 4);
        sc[b].template select<4, 1>(0) = convert<float>(sc_lo);
        sc[b].template select<4, 1>(4) = convert<float>(sc_hi);
        mn[b].template select<4, 1>(0) = convert<float>(mn_lo);
        mn[b].template select<4, 1>(4) = convert<float>(mn_hi);
    }
}

template <int RPT>
sycl::event launch3(sycl::queue& q, const sycl::half* d_g, const sycl::half* dmin_g, const uint8_t* scales_g,
                    const uint8_t* qh_g, const uint8_t* qs_g, const void* shd_s, const void* shd_v,
                    const int* idx, const float* wgt, const float* act, const float* sha, const float* ssc,
                    float* out) {
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>(HIDDEN / RPT), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
            const int i0 = (int)id[0] * RPT;
            simd<int32_t, 8> eidx = block_load<int32_t, 8>(idx);
            simd<float, 8> wj = block_load<float, 8>(wgt);
            float comb[RPT];
#pragma unroll
            for (int r = 0; r < RPT; ++r) comb[r] = 0.0f;

#pragma unroll 1
            for (int j = 0; j < TOPK; ++j) {
                const int e = eidx[j];
                const float w = wj[j];
                const float* actj = act + j * FFN;
                simd<float, 32> acc[RPT];
                simd<float, 8> sc[RPT][2], mn[RPT][2], dsc[RPT][2], dmn[RPT][2];
                simd<uint8_t, 64> qh[RPT];
#pragma unroll
                for (int r = 0; r < RPT; ++r) {
                    acc[r] = 0.0f;
                    const size_t blk0 = ((size_t)e * HIDDEN + (size_t)(i0 + r)) * BLK_PER_ROW_Q5;
                    simd<float, 2> dd = convert<float>(block_load<sycl::half, 2>(d_g + blk0, properties{alignment<4>}));
                    simd<float, 2> dm = convert<float>(block_load<sycl::half, 2>(dmin_g + blk0, properties{alignment<4>}));
                    q5k_scales(scales_g + blk0 * 12, sc[r], mn[r]);
#pragma unroll
                    for (int b = 0; b < 2; ++b) {
                        dsc[r][b] = sc[r][b] * (float)dd[b];
                        dmn[r][b] = mn[r][b] * (float)dm[b];
                    }
                    qh[r] = block_load<uint8_t, 64>(qh_g + blk0 * 32, properties{alignment<16>});
                }
#pragma unroll
                for (int b = 0; b < 2; ++b) {
                    simd<float, 256> inb;
#pragma unroll
                    for (int u = 0; u < 4; ++u)
                        inb.template select<64, 1>(u * 64) = block_load<float, 64>(actj + b * 256 + u * 64);
#pragma unroll
                    for (int r = 0; r < RPT; ++r) {
                        const size_t blk = ((size_t)e * HIDDEN + (size_t)(i0 + r)) * BLK_PER_ROW_Q5 + b;
                        simd<uint8_t, 128> qs = block_load<uint8_t, 128>(qs_g + blk * 128, properties{alignment<16>});
                        simd<int32_t, 32> qhb = qh[r].template select<32, 1>(b * 32);
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            simd<int32_t, 32> packed = qs.template select<32, 1>(c * 32);
                            simd<int32_t, 32> lo_q = (packed & 0x0F) | (((qhb >> (c * 2)) & 1) << 4);
                            simd<int32_t, 32> hi_q = ((packed >> 4) & 0x0F) | (((qhb >> (c * 2 + 1)) & 1) << 4);
                            simd<float, 32> lo = convert<float>(lo_q) * (float)dsc[r][b][2 * c] - (float)dmn[r][b][2 * c];
                            simd<float, 32> hi = convert<float>(hi_q) * (float)dsc[r][b][2 * c + 1] - (float)dmn[r][b][2 * c + 1];
                            acc[r] += lo * inb.template select<32, 1>(c * 64);
                            acc[r] += hi * inb.template select<32, 1>(c * 64 + 32);
                        }
                    }
                }
#pragma unroll
                for (int r = 0; r < RPT; ++r) comb[r] += w * detail::sum<float, float, 32>(acc[r]);
            }

            // shared expert down (Q8_0 SOA, 512 cols = 16 blocks)
            simd<float, 32> sacc[RPT];
            {
                simd<float, 512> sx;
#pragma unroll
                for (int u = 0; u < 8; ++u) sx.template select<64, 1>(u * 64) = block_load<float, 64>(sha + u * 64);
#pragma unroll
                for (int r = 0; r < RPT; ++r) {
                    const int i = i0 + r;
                    simd<float, 16> dsc = convert<float>(block_load<sycl::half, 16>((const sycl::half*)shd_s + (size_t)i * 16, properties{alignment<32>}));
                    const int8_t* vp = (const int8_t*)shd_v + (size_t)i * FFN;
                    simd<int8_t, 256> q0 = block_load<int8_t, 256>(vp, properties{alignment<16>});
                    simd<int8_t, 256> q1 = block_load<int8_t, 256>(vp + 256, properties{alignment<16>});
                    sacc[r] = 0.0f;
#pragma unroll
                    for (int b = 0; b < 8; ++b) {
                        sacc[r] += (simd<float, 32>(q0.template select<32, 1>(b * 32)) * sx.template select<32, 1>(b * 32)) * (float)dsc[b];
                        sacc[r] += (simd<float, 32>(q1.template select<32, 1>(b * 32)) * sx.template select<32, 1>(256 + b * 32)) * (float)dsc[8 + b];
                    }
                }
            }
            const float s = ssc[0];
#pragma unroll
            for (int r = 0; r < RPT; ++r) {
                const float shd = detail::sum<float, float, 32>(sacc[r]);
                out[i0 + r] = comb[r] + s * shd;
            }
        });
    });
}

} // namespace q4m_moe_dec

extern "C" LAIATH_API
int laiath_qwen4moe_moe_iq4xs_decode(
    const float* x, const float* router_w, const uint8_t* gate_exps, const uint8_t* up_exps,
    const uint16_t* down_d, const uint16_t* down_dmin, const uint8_t* down_scales,
    const uint8_t* down_qh, const uint8_t* down_qs,
    const uint16_t* sh_gate_sc, const int8_t* sh_gate_va, const uint16_t* sh_up_sc, const int8_t* sh_up_va,
    const uint16_t* sh_down_sc, const int8_t* sh_down_va, const float* shexp_gate_inp,
    float* out, float* logits, int32_t* idx, float* wgt, float* act, float* sha, float* ssc,
    int hidden, int ffn, int n_experts, int k)
{
    using namespace q4m_moe_dec;
    if (!x || !router_w || !gate_exps || !up_exps || !down_d || !down_dmin || !down_scales || !down_qh
        || !down_qs || !sh_gate_sc || !sh_gate_va || !sh_up_sc || !sh_up_va || !sh_down_sc || !sh_down_va
        || !shexp_gate_inp || !out || !logits || !idx || !wgt || !act || !sha || !ssc) return -4;
    if (hidden != HIDDEN || ffn != FFN || n_experts != NEXP || k != TOPK) return -4;
    const uintptr_t a16 = (uintptr_t)x | (uintptr_t)router_w | (uintptr_t)shexp_gate_inp | (uintptr_t)down_qh
        | (uintptr_t)down_qs | (uintptr_t)sh_gate_va | (uintptr_t)sh_up_va | (uintptr_t)sh_down_va
        | (uintptr_t)idx | (uintptr_t)wgt | (uintptr_t)act | (uintptr_t)sha;
    const uintptr_t a8 = (uintptr_t)gate_exps | (uintptr_t)up_exps | (uintptr_t)down_scales;
    const uintptr_t a4 = (uintptr_t)down_d | (uintptr_t)down_dmin | (uintptr_t)out | (uintptr_t)logits | (uintptr_t)ssc;
    const uintptr_t a32 = (uintptr_t)sh_gate_sc | (uintptr_t)sh_up_sc | (uintptr_t)sh_down_sc;
    if ((a16 & 15) || (a8 & 7) || (a4 & 3) || (a32 & 31)) return -4;
    try {
        sycl::queue& q = get_queue();
        launch1(q, x, router_w, sh_gate_sc, sh_gate_va, sh_up_sc, sh_up_va, shexp_gate_inp, logits, sha, ssc);
        launch2(q, gate_exps, up_exps, x, logits, act, idx, wgt);
        launch3<Q4M_L3_RPT>(q, reinterpret_cast<const sycl::half*>(down_d), reinterpret_cast<const sycl::half*>(down_dmin),
                            down_scales, down_qh, down_qs, sh_down_sc, sh_down_va, idx, wgt, act, sha, ssc, out);
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] qwen4moe moe iq4xs decode error: %s\n", e.what()); return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] qwen4moe moe iq4xs decode error: %s\n", e.what()); return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] qwen4moe moe iq4xs decode unknown foreign exception\n"); return -3;
    }
}
