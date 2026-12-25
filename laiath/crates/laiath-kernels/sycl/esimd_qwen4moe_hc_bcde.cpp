// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// qwen4moe decode hyper-connection mix steps B-E fused into two launches
// (kernel_optimizer run q4m_s1p_hc_bcde_decode_r4, node 7, config P1_WG 4 /
// P1_JPT 2 / P1_XN_EARLY 1). Qwen4Moe only; new symbols only. Replaces, at
// m = 1, hc = 4, hidden = 2048, low_rank = 256:
//   laiath_bf16w_matvec_f32io_m(w_down, xn, lo, 1, 256, 8192)
//   laiath_esimd_hc_lowrank_act(lo, NULL, 256, 4)
//   laiath_bf16w_matvec_f32io_m(w_up, lo, gate, 1, 8192, 256)
//   laiath_esimd_hc_pre(xn, gate, mixed, NULL, 1, 4, 2048)
//
//   phase0: hc_down GEMV. A thread owns RPT rows x one interleaved K-chunk set: the xn chunk is
//           loaded and bf16-rounded ONCE and reused across RPT weight rows. SLM fixed-order reduce
//           over KA_G partials (reducers = threads kg < RPT), epilogue silu(x/4) then bf16-RNE ->
//           lo_act[256] (fp32 holding bf16 values). W_up L3 prefetch by the non-reducer threads.
//   phase1: hc_up GEMV, P1_JPT j columns per thread sharing one load of lo_act, fused hc_pre
//           epilogue -> mixed[2048].
// Every reduction runs in a fixed order: the output is deterministic run to run.
//
// Layouts: xn f32 [4 * 2048], w_down bf16 [256, 8192], w_up bf16 [8192, 256],
//   lo_act f32 [256] scratch, mixed f32 [2048]. Device pointers on the LAIATH queue.
// Returns 0, -4 bad args, -1/-2/-3 SYCL / std / foreign exception.

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <cstdint>
#include <cstdio>
#include <functional>
#include "ffi.h"

using namespace sycl::ext::intel::esimd;
namespace xmem = sycl::ext::intel::experimental::esimd;

extern sycl::queue& get_queue();

namespace {

constexpr int Q4M_HC_RPT = 2;          // phase0 rows per thread
constexpr int Q4M_HC_KA_G = 16;        // phase0 K-split threads per row group (== WG size)
constexpr int Q4M_HC_KA_VL = 128;      // bf16 per W_down block_load / K chunk
constexpr int Q4M_HC_P1_JPT = 2;       // phase1 j columns per thread
constexpr int Q4M_HC_P1_WG = 4;        // phase1 nd_range local size
constexpr int Q4M_HC_PF_FRAC = 6;      // eighths of W_up prefetched
constexpr int Q4M_HC_PF_MSG_BYTES = 512;

constexpr int Q4M_HC = 4;
constexpr int Q4M_HIDDEN = 2048;
constexpr int Q4M_LOW_RANK = 256;
constexpr int Q4M_WIDE = Q4M_HC * Q4M_HIDDEN;

template <int N>
ESIMD_INLINE simd<float, N> q4m_hc_bf16_rne(simd<float, N> v) {
    simd<uint32_t, N> u = v.template bit_cast_view<uint32_t>();
    simd<uint32_t, N> lsb = (u >> 16) & 1;
    u = (u + 0x7FFFu + lsb) & 0xFFFF0000u;
    return u.template bit_cast_view<float>();
}
template <int N>
ESIMD_INLINE simd<float, N> q4m_hc_bf16_up(simd<uint16_t, N> w) {
    simd<uint32_t, N> wu = convert<uint32_t>(w) << 16;
    return wu.template bit_cast_view<float>();
}

constexpr int Q4M_HC_WUP_BYTES = Q4M_WIDE * Q4M_LOW_RANK * 2;
constexpr int Q4M_HC_PF_MSGS = (Q4M_HC_WUP_BYTES / Q4M_HC_PF_MSG_BYTES) * Q4M_HC_PF_FRAC / 8;
constexpr int Q4M_HC_PF_N = Q4M_HC_PF_MSG_BYTES / 8;

template <int NPARTS>
ESIMD_INLINE void q4m_hc_wup_prefetch(const uint8_t* wup, int part) {
    constexpr int MPT = (Q4M_HC_PF_MSGS + NPARTS - 1) / NPARTS;
#pragma unroll
    for (int k = 0; k < MPT; ++k) {
        const int m = part * MPT + k;
        if (m < Q4M_HC_PF_MSGS)
            xmem::lsc_prefetch<uint64_t, Q4M_HC_PF_N, xmem::lsc_data_size::default_size,
                               xmem::cache_hint::uncached, xmem::cache_hint::cached>(
                reinterpret_cast<const uint64_t*>(wup + (size_t)m * Q4M_HC_PF_MSG_BYTES));
    }
}

void q4m_hc_phase0(sycl::queue& q, const float* xn, const uint16_t* w_down, const uint16_t* w_up, float* lo_act) {
    constexpr int G = Q4M_HC_KA_G, VL = Q4M_HC_KA_VL, RPT = Q4M_HC_RPT;
    constexpr int NCH = Q4M_WIDE / (G * VL);   // chunks per thread
    constexpr int NGRP = Q4M_LOW_RANK / RPT;
    static_assert(NCH >= 1 && NCH * G * VL == Q4M_WIDE, "chunking");
    static_assert(G >= RPT && Q4M_LOW_RANK % RPT == 0, "rpt");
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t)NGRP * G, G),
                       [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            slm_init<G * RPT * 32>();
            const int kg = (int)it.get_local_id(0);
            const int grp = (int)it.get_group(0);
            simd<uint16_t, VL> wr[RPT][NCH];
            simd<float, VL> xr[NCH];
#pragma unroll
            for (int i = 0; i < NCH; ++i) {
                const int c = kg + i * G;
                xr[i] = block_load<float, VL>(xn + (size_t)c * VL);
            }
#pragma unroll
            for (int r = 0; r < RPT; ++r) {
                const uint16_t* wp = w_down + (size_t)(grp * RPT + r) * Q4M_WIDE;
#pragma unroll
                for (int i = 0; i < NCH; ++i) {
                    const int c = kg + i * G;
                    wr[r][i] = block_load<uint16_t, VL>(wp + (size_t)c * VL);
                }
            }
            simd<float, 16> acc[RPT];
#pragma unroll
            for (int r = 0; r < RPT; ++r) acc[r] = 0.0f;
#pragma unroll
            for (int i = 0; i < NCH; ++i) {
                simd<float, VL> xb = q4m_hc_bf16_rne<VL>(xr[i]);
#pragma unroll
                for (int r = 0; r < RPT; ++r) {
                    simd<float, VL> p = q4m_hc_bf16_up<VL>(wr[r][i]) * xb;
#pragma unroll
                    for (int cc = 0; cc < VL / 16; ++cc) acc[r] += p.template select<16, 1>(cc * 16);
                }
            }
#pragma unroll
            for (int r = 0; r < RPT; ++r) {
                simd<float, 8> part = 0.0f;
                part[0] = reduce<float>(acc[r], std::plus<>());
                slm_block_store<float, 8>((uint32_t)((r * G + kg) * 32), part);
            }
            barrier();
            if (kg >= RPT) {
                q4m_hc_wup_prefetch<NGRP * (G - RPT)>(reinterpret_cast<const uint8_t*>(w_up),
                                                      grp * (G - RPT) + (kg - RPT));
            }
            if (kg < RPT) {
                const int r = kg;
                simd<float, 8> sum = slm_block_load<float, 8>((uint32_t)(r * G * 32));
#pragma unroll
                for (int g = 1; g < G; ++g) sum += slm_block_load<float, 8>((uint32_t)((r * G + g) * 32));
                simd<float, 8> x = sum * 0.25f;
                simd<float, 8> y = q4m_hc_bf16_rne<8>(x / (1.0f + exp(-x)));
                lo_act[grp * RPT + r] = y[0];
            }
        });
    });
}

template <int JPT>
ESIMD_INLINE void q4m_hc_phase1_body(int j0, const float* xn, const uint16_t* w_up, const float* lo_act, float* mixed) {
    simd<uint16_t, Q4M_LOW_RANK> w[JPT][Q4M_HC];
#pragma unroll
    for (int jj = 0; jj < JPT; ++jj)
#pragma unroll
        for (int s = 0; s < Q4M_HC; ++s)
            w[jj][s] = block_load<uint16_t, Q4M_LOW_RANK>(w_up + (size_t)(s * Q4M_HIDDEN + j0 + jj) * Q4M_LOW_RANK);
    simd<float, Q4M_LOW_RANK> lo = block_load<float, Q4M_LOW_RANK>(lo_act);
    simd<float, JPT> xe[Q4M_HC];
#pragma unroll
    for (int s = 0; s < Q4M_HC; ++s)
        xe[s] = block_load<float, JPT>(xn + s * Q4M_HIDDEN + j0, properties{alignment<4 * JPT>});
    simd<float, JPT> res;
#pragma unroll
    for (int jj = 0; jj < JPT; ++jj) {
        simd<float, Q4M_HC> gate;
#pragma unroll
        for (int s = 0; s < Q4M_HC; ++s) {
            simd<float, Q4M_LOW_RANK> p = q4m_hc_bf16_up<Q4M_LOW_RANK>(w[jj][s]) * lo;
            simd<float, 16> a = p.template select<16, 1>(0);
#pragma unroll
            for (int c = 1; c < Q4M_LOW_RANK / 16; ++c) a += p.template select<16, 1>(c * 16);
            gate[s] = reduce<float>(a, std::plus<>());
        }
        simd<float, Q4M_HC> sig = 1.0f / (1.0f + exp(-gate));
        simd<float, Q4M_HC> xv;
#pragma unroll
        for (int s = 0; s < Q4M_HC; ++s) xv[s] = xe[s][jj];
        simd<float, Q4M_HC> t = xv * sig;
        float acc = t[0];
        acc += t[1];
        acc += t[2];
        acc += t[3];
        res[jj] = acc * 0.25f;
    }
    block_store<float, JPT>(mixed + j0, res, properties{alignment<4 * JPT>});
}

void q4m_hc_phase1(sycl::queue& q, const float* xn, const uint16_t* w_up, const float* lo_act, float* mixed) {
    constexpr int JPT = Q4M_HC_P1_JPT;
    static_assert(Q4M_HIDDEN % JPT == 0, "jpt");
    constexpr int NT = Q4M_HIDDEN / JPT;
    static_assert(NT % Q4M_HC_P1_WG == 0, "wg");
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(NT, Q4M_HC_P1_WG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            q4m_hc_phase1_body<JPT>((int)it.get_global_id(0) * JPT, xn, w_up, lo_act, mixed);
        });
    });
}

#define Q4M_HC_CATCH(tag)                                                           \
    catch (const sycl::exception& e) {                                              \
        std::fprintf(stderr, "[LAIATH] " tag " error: %s\n", e.what()); return -1;  \
    } catch (const std::exception& e) {                                             \
        std::fprintf(stderr, "[LAIATH] " tag " error: %s\n", e.what()); return -2;  \
    } catch (...) {                                                                 \
        std::fprintf(stderr, "[LAIATH] " tag " unknown foreign exception\n"); return -3; \
    }

} // namespace

extern "C" LAIATH_API
int laiath_qwen4moe_hc_bcde_decode(
    const float* xn, const uint16_t* w_down, const uint16_t* w_up,
    float* lo_act, float* mixed, int hc, int hidden, int low_rank)
{
    if (!xn || !w_down || !w_up || !lo_act || !mixed) return -4;
    if (hc != Q4M_HC || hidden != Q4M_HIDDEN || low_rank != Q4M_LOW_RANK) return -4;
    if (((uintptr_t)xn & 15) || ((uintptr_t)lo_act & 15) || ((uintptr_t)mixed & 7)) return -4;
    if (((uintptr_t)w_down & 15) || ((uintptr_t)w_up & 15)) return -4;
    try {
        sycl::queue& q = get_queue();
        q4m_hc_phase0(q, xn, w_down, w_up, lo_act);
        q4m_hc_phase1(q, xn, w_up, lo_act, mixed);
        return 0;
    } Q4M_HC_CATCH("qwen4moe hc_bcde decode")
}
