// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// qwen4moe KD1: IQ4_XS routed gate/up rows (decode + prefill small-nt).
// New symbols only. Task 12-05-qwen4-35b-a3b-s1-quality, kd/KD1-design.md Part B
// (entries E1 and E2).
//
// existing-entry-considered:
//   - laiath_esimd_moe_gate_up_swiglu_iq_grouped / _iq_dpas
//     (esimd_dequant_iq2.cpp) are the Flash Next routes (no edit allowed); they
//     also use a ptr-array + chunk contract and cover the IQ2 family only.
//   - the laiath_esimd_moe_gate_up_swiglu_q4k_batched family
//     (esimd_moe_batched.cpp) is ESIMD with inlined K-quant decode; an IQ4_XS
//     codebook decode needs a per-lane table gather (see dequant_matvec_iq.cpp
//     header rationale), so a dtype parameter there is not a fit.
//   Hence a new SIMT entry here. The KD-5d IQ4_XS arithmetic of
//   dequant_matvec_iq.cpp (IqXsGemvKernel<R=2>) is copied verbatim (lane
//   mapping, fma order, reduction), so every gate/up dot is bit-identical to
//   laiath_dequant_matvec_iq4_xs on the same expert slice and x. Nothing of
//   dequant_matvec_iq.cpp is included or linked.
//
// Work mapping: one 16-lane sub-group computes one (row r, output i) pair, both
// the gate dot and the up dot (two weight rows sharing x). Work-group = 8
// sub-groups = 128 work-items; n % 8 == 0 makes all sub-groups of a work-group
// share r (same expert, same x row). No atomics; one writer per output element.
//
// Layout: gate/up = [n_experts][n rows][k_dim/256 blocks x 136 B] AOS raw GGUF
// IQ4_XS bytes; expert stride `expert_stride` bytes.
//   E1 (laiath_moe_iq4xs_gate_up_swiglu_rows_f32): token-major rows r = t*k + j,
//      act[r*n+i] = silu(G_e[i].x[t]) * (U_e[i].x[t]) (f32).
//   E2 (laiath_moe_iq4xs_gate_up_rows_bf16io): expert-sorted gathered bf16 rows,
//      gate_out / up_out = bf16_rne(dot) with f32 accumulation.

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include "ffi.h"

extern sycl::queue& get_queue();

namespace {

using bf16 = sycl::ext::oneapi::bfloat16;

constexpr int Q4Q_SG = 16;          // sub-group size (lanes per (row, output) pair)
constexpr int Q4Q_SGS = 8;          // sub-groups per work-group
constexpr int Q4Q_STEP = 256;       // weights per sub-group step (one IQ4_XS block)
constexpr int Q4Q_BB = 136;         // bytes per IQ4_XS block

constexpr int8_t Q4Q_KVALUES[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};

enum Q4QMode : int { Q4Q_SWIGLU_F32 = 0, Q4Q_GU_BF16 = 1 };

// bf16 bits (16 per u32 pair) -> two f32 (exact upcast).
inline float q4q_bf16_lo(uint32_t u) { return sycl::bit_cast<float>(u << 16); }
inline float q4q_bf16_hi(uint32_t u) { return sycl::bit_cast<float>(u & 0xffff0000u); }

template<int SGS, int MODE>
struct Iq4xsRowsKernel {
    static_assert(SGS >= 1 && SGS <= 16 && (SGS & (SGS - 1)) == 0,
                  "Iq4xsRowsKernel: SGS sub-groups per work-group must be a power of two <= 16");
    static constexpr int WG = SGS * Q4Q_SG;

    const uint8_t* gate;
    const uint8_t* up;
    long long expert_stride;
    const void* x;           // f32 [n_rows/k, k_dim] (E1) or bf16 bits [n_rows, k_dim] (E2)
    const int32_t* row_exp;
    void* out0;              // E1: act f32 [n_rows, n]; E2: gate_out bf16 bits [n_rows, n]
    void* out1;              // E2: up_out bf16 bits; E1 unused
    int n_rows, n, k_dim, k, n_experts;
    sycl::local_accessor<float, 1> kv_slm;

    [[sycl::reqd_sub_group_size(Q4Q_SG)]] void operator()(sycl::nd_item<1> it) const {
        const int lid = (int)it.get_local_id(0);
        float* kv = kv_slm.template get_multi_ptr<sycl::access::decorated::no>().get();
        if (lid < 16) kv[lid] = (float)Q4Q_KVALUES[lid];
        sycl::group_barrier(it.get_group());

        auto sg = it.get_sub_group();
        const int lane = (int)sg.get_local_linear_id();
        const size_t g = (size_t)it.get_group(0) * SGS + (size_t)sg.get_group_linear_id();
        const size_t r_ = g / (size_t)n;
        const int i = (int)(g % (size_t)n);
        if (r_ >= (size_t)n_rows) return;
        const int r = (int)r_;

        const int e = row_exp[r];
        if constexpr (MODE == Q4Q_SWIGLU_F32) {
            if (e < 0 || e >= n_experts) {
                if (lane == 0) static_cast<float*>(out0)[(size_t)r * n + i] = 0.0f;
                return;
            }
        } else {
            if (e < 0) return;
            if (e >= n_experts) {
                if (lane == 0) {
                    static_cast<uint16_t*>(out0)[(size_t)r * n + i] = 0;
                    static_cast<uint16_t*>(out1)[(size_t)r * n + i] = 0;
                }
                return;
            }
        }

        const int ib = lane >> 1;
        const int j0 = (lane & 1) * 8;
        const size_t rb = (size_t)(k_dim / Q4Q_STEP) * Q4Q_BB;
        const int nsteps = k_dim / Q4Q_STEP;
        const size_t t = (MODE == Q4Q_SWIGLU_F32) ? (size_t)(r / k) : (size_t)r;
        const size_t wofs = (size_t)e * (size_t)expert_stride + (size_t)i * rb;
        const uint8_t* gw = gate + wofs;
        const uint8_t* uw = up + wofs;
        float acc_gate = 0.0f, acc_up = 0.0f;
#pragma unroll 4
        for (int s = 0; s < nsteps; ++s) {
            const int c0 = s * Q4Q_STEP + ib * 32 + j0;  // c1 = c0 + 16
            float xa[8], xb[8];
            if constexpr (MODE == Q4Q_SWIGLU_F32) {
                const float* xr = static_cast<const float*>(x) + t * (size_t)k_dim;
                const sycl::vec<float, 4>* xp0 = reinterpret_cast<const sycl::vec<float, 4>*>(xr + c0);
                const sycl::vec<float, 4>* xp1 = reinterpret_cast<const sycl::vec<float, 4>*>(xr + c0 + 16);
                const sycl::vec<float, 4> x00 = xp0[0], x01 = xp0[1], x10 = xp1[0], x11 = xp1[1];
                xa[0] = x00[0]; xa[1] = x00[1]; xa[2] = x00[2]; xa[3] = x00[3];
                xa[4] = x01[0]; xa[5] = x01[1]; xa[6] = x01[2]; xa[7] = x01[3];
                xb[0] = x10[0]; xb[1] = x10[1]; xb[2] = x10[2]; xb[3] = x10[3];
                xb[4] = x11[0]; xb[5] = x11[1]; xb[6] = x11[2]; xb[7] = x11[3];
            } else {
                const uint16_t* xr = static_cast<const uint16_t*>(x) + t * (size_t)k_dim;
                const sycl::vec<uint32_t, 4> pa = *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(xr + c0);
                const sycl::vec<uint32_t, 4> pb = *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(xr + c0 + 16);
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    xa[2 * w]     = q4q_bf16_lo(pa[w]);
                    xa[2 * w + 1] = q4q_bf16_hi(pa[w]);
                    xb[2 * w]     = q4q_bf16_lo(pb[w]);
                    xb[2 * w + 1] = q4q_bf16_hi(pb[w]);
                }
            }
            float wv[16];
#pragma unroll
            for (int wsel = 0; wsel < 2; ++wsel) {   // gate first, then up, reusing wv
                const uint8_t* blk = (wsel == 0 ? gw : uw) + (size_t)s * Q4Q_BB;
                const sycl::vec<uint32_t, 2> hd = *reinterpret_cast<const sycl::vec<uint32_t, 2>*>(blk);
                const sycl::vec<uint32_t, 2> qq =
                    *reinterpret_cast<const sycl::vec<uint32_t, 2>*>(blk + 8 + ib * 16 + j0);
                const uint32_t h0 = hd[0], h1 = hd[1];
                const float d = (float)sycl::bit_cast<sycl::half>((uint16_t)(h0 & 0xffffu));
                const uint32_t sh = h0 >> 16;
                const uint32_t sl = (h1 >> (8 * (ib >> 1))) & 0xffu;
                const int ls = (int)(((sl >> (4 * (ib & 1))) & 0xfu) | (((sh >> (2 * ib)) & 3u) << 4));
                const float dl = d * (float)(ls - 32);
#pragma unroll
                for (int ii = 0; ii < 8; ++ii) {
                    const uint32_t q = ((ii < 4 ? qq[0] : qq[1]) >> (8 * (ii & 3))) & 0xffu;
                    wv[ii]     = dl * kv[q & 0xfu];
                    wv[8 + ii] = dl * kv[q >> 4];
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
            const size_t o = (size_t)r * n + i;
            if constexpr (MODE == Q4Q_SWIGLU_F32) {
                static_cast<float*>(out0)[o] = (gsum / (1.0f + sycl::exp(-gsum))) * usum;
            } else {
                static_cast<uint16_t*>(out0)[o] = sycl::bit_cast<uint16_t>(bf16(gsum));
                static_cast<uint16_t*>(out1)[o] = sycl::bit_cast<uint16_t>(bf16(usum));
            }
        }
    }
};

#ifdef LAIATH_MOE_IQ4XS_NEGCTRL
// Negative-control build (KD1 design B.2 field 10): compiling this TU with
// -DLAIATH_MOE_IQ4XS_NEGCTRL must fail on the SGS static_assert above.
template struct Iq4xsRowsKernel<6, Q4Q_SWIGLU_F32>;
#endif

#define Q4Q_BAD(what) do { std::fprintf(stderr, "[LAIATH] moe_iq4xs_rows: bad arg: %s\n", what); return -4; } while (0)

// Shared host-side argument validation. `x_align` is 16 for both entries.
inline int q4q_check(const void* gate, const void* up, long long expert_stride, const void* x,
                     const void* row_exp, const void* o0, const void* o1, bool need_o1,
                     int n_rows, int n, int k_dim, int n_experts) {
    if (!gate) Q4Q_BAD("gate null");
    if (!up) Q4Q_BAD("up null");
    if (!x) Q4Q_BAD("x null");
    if (!row_exp) Q4Q_BAD("row_exp null");
    if (!o0) Q4Q_BAD("output null");
    if (need_o1 && !o1) Q4Q_BAD("up_out null");
    if (n <= 0) Q4Q_BAD("n <= 0");
    if (n % 8 != 0) Q4Q_BAD("n % 8");
    if (k_dim <= 0) Q4Q_BAD("k_dim <= 0");
    if (k_dim % 256 != 0) Q4Q_BAD("k_dim % 256");
    if (n_rows < 0) Q4Q_BAD("n_rows < 0");
    if (n_experts <= 0) Q4Q_BAD("n_experts <= 0");
    const long long rb = (long long)(k_dim / 256) * Q4Q_BB;
    if (expert_stride < (long long)n * rb) Q4Q_BAD("expert_stride < n * row_bytes");
    if (((uintptr_t)gate & 7u) != 0) Q4Q_BAD("gate not 8-byte aligned");
    if (((uintptr_t)up & 7u) != 0) Q4Q_BAD("up not 8-byte aligned");
    if ((expert_stride & 7) != 0) Q4Q_BAD("expert_stride % 8");
    if (((uintptr_t)x & 15u) != 0) Q4Q_BAD("x not 16-byte aligned");
    // The launch has n_rows * n * Q4Q_SG work-items; SYCL ids are int-sized
    // (-fsycl-id-queries-fit-in-int), so bound the global range, not just n_rows * n.
    if ((unsigned long long)n_rows * (unsigned long long)n * (unsigned long long)Q4Q_SG > 0x7fffffffull)
        Q4Q_BAD("n_rows * n * 16 work-items overflow int32");
    if (expert_stride > 0x7fffffffffffffffLL / (long long)n_experts) Q4Q_BAD("n_experts * expert_stride overflows");
    return 0;
}

std::once_flag g_once_f32, g_once_bf16;

} // namespace

// ---------------------------------------------------------------------------
// E1. Decode / small-m routed gate+up+SwiGLU, token-major rows.
// ---------------------------------------------------------------------------
extern "C" LAIATH_API
int laiath_moe_iq4xs_gate_up_swiglu_rows_f32(
    const void* gate, const void* up, long long expert_stride,
    const float* x, const int32_t* row_exp, float* act,
    int n_rows, int n, int k_dim, int k, int n_experts)
{
    const int rc = q4q_check(gate, up, expert_stride, x, row_exp, act, nullptr, false,
                             n_rows, n, k_dim, n_experts);
    if (rc != 0) return rc;
    if (k <= 0) Q4Q_BAD("k <= 0");
    if (n_rows % k != 0) Q4Q_BAD("n_rows % k");
    if (n_rows == 0) return 0;
    try {
        std::call_once(g_once_f32, [&] {
            std::fprintf(stderr, "[laiath] KERNEL-TIER op=moe_iq4xs_rows tier=fast mode=swiglu_f32 n=%d k_dim=%d\n", n, k_dim);
        });
        auto& queue = get_queue();
        const size_t n_wg = (size_t)n_rows * (size_t)n / Q4Q_SGS;
        queue.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> kv_slm(sycl::range<1>(16), h);
            Iq4xsRowsKernel<Q4Q_SGS, Q4Q_SWIGLU_F32> kern{
                static_cast<const uint8_t*>(gate), static_cast<const uint8_t*>(up), expert_stride,
                x, row_exp, act, nullptr, n_rows, n, k_dim, k, n_experts, kv_slm};
            h.parallel_for(sycl::nd_range<1>(n_wg * (size_t)(Q4Q_SGS * Q4Q_SG), (size_t)(Q4Q_SGS * Q4Q_SG)), kern);
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] moe_iq4xs swiglu_rows_f32 error: %s\n", e.what()); return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] moe_iq4xs swiglu_rows_f32 error: %s\n", e.what()); return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] moe_iq4xs swiglu_rows_f32 unknown foreign exception\n"); return -3;
    }
}

// ---------------------------------------------------------------------------
// E2. Prefill small-nt routed gate+up over expert-sorted gathered bf16 rows.
// ---------------------------------------------------------------------------
extern "C" LAIATH_API
int laiath_moe_iq4xs_gate_up_rows_bf16io(
    const void* gate, const void* up, long long expert_stride,
    const uint16_t* x_bf16, const int32_t* row_exp, uint16_t* gate_out, uint16_t* up_out,
    int n_rows, int n, int k_dim, int n_experts)
{
    const int rc = q4q_check(gate, up, expert_stride, x_bf16, row_exp, gate_out, up_out, true,
                             n_rows, n, k_dim, n_experts);
    if (rc != 0) return rc;
    if (n_rows == 0) return 0;
    try {
        std::call_once(g_once_bf16, [&] {
            std::fprintf(stderr, "[laiath] KERNEL-TIER op=moe_iq4xs_rows tier=fast mode=gu_bf16 n=%d k_dim=%d\n", n, k_dim);
        });
        auto& queue = get_queue();
        const size_t n_wg = (size_t)n_rows * (size_t)n / Q4Q_SGS;
        queue.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> kv_slm(sycl::range<1>(16), h);
            Iq4xsRowsKernel<Q4Q_SGS, Q4Q_GU_BF16> kern{
                static_cast<const uint8_t*>(gate), static_cast<const uint8_t*>(up), expert_stride,
                x_bf16, row_exp, gate_out, up_out, n_rows, n, k_dim, 1, n_experts, kv_slm};
            h.parallel_for(sycl::nd_range<1>(n_wg * (size_t)(Q4Q_SGS * Q4Q_SG), (size_t)(Q4Q_SGS * Q4Q_SG)), kern);
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] moe_iq4xs gate_up_rows_bf16io error: %s\n", e.what()); return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] moe_iq4xs gate_up_rows_bf16io error: %s\n", e.what()); return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] moe_iq4xs gate_up_rows_bf16io unknown foreign exception\n"); return -3;
    }
}
