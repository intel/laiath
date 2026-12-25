// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// qwen4exp (Qwen3.8 Flash) GDN decode core of one layer over m rows (1..5) in ONE launch (task
// 12-11-qwen38-flash-iq2-mtp, perf fusion F1 + the alpha/beta half of F2).
//
// Replaces, per row, the F32 decode chain of layers/gdn.rs (gdn_forward seq_len 1 / gdn_decode_mid_f32) that
// runs after the attn_qkv / attn_gate projections and before ssm_out:
//   laiath_bf16w_matvec_f32io_m(ssm_alpha, m=1) and (ssm_beta, m=1)      (esimd_bf16w_matvec.cpp, G = 8)
//   -> laiath_conv1d_decode_silu -> laiath_qkv_split_expand (2 kernels) -> laiath_gdn_gate
//   -> laiath_esimd_sigmoid(beta, n = 48) -> laiath_esimd_gated_delta_net (f32 state in place, n_tokens 1)
//   -> laiath_esimd_rms_norm(48 rows x 128) -> laiath_sigmoid(gate) -> laiath_esimd_mul
// i.e. 11 launches per row (33 per verify row triple), with the per-row state checkpoint copies of the MTP verify.
//
// Bit identity (the contract): every row is the chain's arithmetic, operation for operation. The TUs build with
// -fno-associative-math -fno-reciprocal-math -ffp-contract=off (build.rs deterministic_fp_args), so each source
// expression below is evaluated in the order it is written, as in the chain kernels:
//   alpha / beta    the bf16w_mv<1> decode body: per K slice (kg = 0..7, 320 cols = 5 chunks of 64) a 16-lane acc
//                   += ((p0 + p1) + p2) + p3 of p = bf16(w) * rne_bf16(x), then reduce<float>(acc, plus), then
//                   ((part0 + part1) + ...) + part7 (the kg == 0 SLM sum).
//   conv + SiLU     ((w0*s0 + w1*s1) + w2*s2) + w3*x, act = a / (1 + exp(-a))     (laiath_conv1d_decode_silu)
//   split           v-head h reads q / k of qk head h % 16, v channel 4096 + h*128 + i (laiath_qkv_split_expand)
//   gate            x = alpha + dt_bias; sp = x > 20 ? x : log(1 + exp(x)); g = ssm_a * sp      (laiath_gdn_gate)
//   beta            1 / (1 + exp(-beta))                                (laiath_esimd_sigmoid tail, n = 48 < 64)
//   recurrence      laiath_esimd_gated_delta_net body (4 state rows per work-item, same sums, same order)
//   gated norm      sq = (0 + sum64(o[0:64]^2)) + sum64(o[64:128]^2); r = 1 / sqrt(sq / 128 + eps);
//                   y = (o * r) * ssm_norm; out = y * (1 / (1 + exp(-gate)))  (esimd_rms_norm, sigmoid, esimd_mul)
// The scalar sycl::exp / sycl::log of the SYCL (non-ESIMD) chain kernels are evaluated here as scalar sycl::exp /
// sycl::log inside ESIMD; esimd::exp (the native approximation) is never used. The kernel test
// gpu_qwen4exp_gdn_core_rows_test.rs proves bit equality against the chain launches on the real trunk weights.
//
// Layout: one work-group per v head (48 x 32 work-items); work-item tid owns state rows / v channels
// r0 = 4*tid .. 4*tid+3 of its head (the esimd_gated_delta_net split) and the q / k channels r0..r0+3 of qk head
// h % 16 (recomputed by the 3 v heads that share it; only v head h < 16 writes their conv state). Per row: phase A
// (alpha/beta K slices by work-items 0..15, conv + SiLU of the owned q, k, v channels; q / k to SLM), barrier,
// phase B (gates, L2 norms, recurrence; o to SLM), barrier, phase C (per-head RMS, gate, store). SLM regions are
// per row, so a row needs no third barrier. State rows stay in registers across the m rows.
// Writes: out [m][6144]; state in place (after row m-1); conv_state_new [10240][3] (after row m-1);
// slots t < m-1 (host pointer arrays, nullable): slot_state[t] f32 [48*128*128] and slot_conv[t] f32 [10240*3]
// = the state / conv tail after row t (the gc.gdn_states / gc.gdn_conv_states layouts of the verify checkpoint).
// No atomics, fixed-order reductions: deterministic run to run.
//
// Only n_qk_heads 16, n_v_heads 48, s_k = s_v 128, hidden 2560 (qwen4exp); any other shape, m outside 1..5, a null
// pointer, a misaligned pointer (16 B: every array; 4 B: ssm_a, dt_bias) or a written range that overlaps another
// written or read range returns -4 without launching. -1/-2/-3: SYCL / std / foreign exception.
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <type_traits>
#include "ffi.h"

extern sycl::queue& get_queue();

namespace q4e_gdn_rows {
using namespace sycl::ext::intel::esimd;

constexpr int NV = 48, NQK = 16, SK = 128, HID = 2560;
constexpr int QD = NQK * SK;           // 2048 q (and k) channels
constexpr int QKV = 2 * QD + NV * SK;  // 10240
constexpr int VD = NV * SK;            // 6144
constexpr int T = 32;                  // work-items per v head (esimd_gated_delta_net THREADS_PER_HEAD)
constexpr int VPT = SK / T;            // 4 state rows / channels per work-item
constexpr int MAX_M = 5;
// alpha / beta: the bf16w_mv decode body at (nrows 48, ncols 2560): bf16w_pick_g(48, 2560) = 8.
constexpr int AB_G = 8, AB_CHUNK = 64, AB_SLICE = HID / AB_G, AB_NCHUNK = AB_SLICE / AB_CHUNK;
static_assert(AB_SLICE % AB_CHUNK == 0 && AB_NCHUNK == 5, "alpha/beta slice = 5 chunks of 64");
static_assert(2 * AB_G <= T, "alpha/beta slices need 16 work-items");
static_assert(VPT == 4 && SK == 128, "4 rows per work-item, 128-wide heads");
// SLM floats per row: q[128] k[128] o[128] alpha/beta partials[16]
constexpr int S_Q = 0, S_K = SK, S_O = 2 * SK, S_AB = 3 * SK, S_ROW = 3 * SK + 2 * AB_G;
constexpr float LOG2E = 1.4426950408889634f;  // esimd_gated_delta_net LOG2E
constexpr size_t ST_F = (size_t)NV * SK * SK, CS_F = (size_t)QKV * 3;
// probe layout per row: [alpha, beta, g, b] x 48 heads, then the conv + SiLU output [10240]
constexpr size_t DBG_ROW = 4 * NV + QKV;

struct Slots {
    float* st[MAX_M - 1];
    float* cs[MAX_M - 1];
};

// esimd_bf16w_matvec.cpp bf16w_round: round-to-nearest-even f32 -> bf16 -> f32.
template <int N>
ESIMD_INLINE simd<float, N> rne_bf16(simd<float, N> v) {
    simd<uint32_t, N> u = v.template bit_cast_view<uint32_t>();
    simd<uint32_t, N> lsb = (u >> 16) & 1;
    u = (u + 0x7FFFu + lsb) & 0xFFFF0000u;
    return u.template bit_cast_view<float>();
}

// a * b rounded to f32 as its own instruction, never contracted into a following add: the product passes through
// an integer xor with `z`, a kernel argument that is always 0 (the backend cannot see its value, so the add's operand
// is no longer an fmul and no mad is formed). Bits: p ^ 0 == p.
ESIMD_INLINE simd<float, VPT> mul_rn(simd<float, VPT> a, simd<float, VPT> b, uint32_t z) {
    simd<float, VPT> p = a * b;
    simd<uint32_t, VPT> u = p.template bit_cast_view<uint32_t>();
    u ^= z;
    return u.template bit_cast_view<float>();
}

// conv taps of VPT consecutive channels c..c+VPT-1: s[0..2] = history, s[3 + t] = qkv row t; w[k] = tap k.
template <int M>
ESIMD_INLINE void load_taps(const float* conv_state, const float* conv_w, const float* qkv, int c,
                            simd<float, VPT> (&s)[M + 3], simd<float, VPT> (&w)[4]) {
    simd<float, 3 * VPT> cs = block_load<float, 3 * VPT>(conv_state + (size_t)c * 3, properties{alignment<16>});
    simd<float, 4 * VPT> cw = block_load<float, 4 * VPT>(conv_w + (size_t)c * 4, properties{alignment<16>});
    s[0] = cs.template select<VPT, 3>(0);
    s[1] = cs.template select<VPT, 3>(1);
    s[2] = cs.template select<VPT, 3>(2);
#pragma unroll
    for (int k = 0; k < 4; k++) w[k] = cw.template select<VPT, 4>(k);
#pragma unroll
    for (int t = 0; t < M; t++)
        s[3 + t] = block_load<float, VPT>(qkv + (size_t)t * QKV + c, properties{alignment<16>});
}

// laiath_conv1d_decode_silu of row t: acc = ((w0*v0 + w1*v1) + w2*v2) + w3*v3; out = acc / (1 + exp(-acc)).
template <int M>
ESIMD_INLINE simd<float, VPT> conv_silu(const simd<float, VPT> (&s)[M + 3], const simd<float, VPT> (&w)[4], int t,
                                        uint32_t z) {
    // The chain kernel is SYCL (IGC keeps -ffp-contract=off: separate mul, then add); the ESIMD backend fuses
    // `w * s + acc` into mad regardless of the flag (measured: 4182 / 10240 accumulators differ), so the products
    // go through mul_rn.
    simd<float, VPT> a = mul_rn(w[0], s[t], z) + mul_rn(w[1], s[t + 1], z);
    a += mul_rn(w[2], s[t + 2], z);
    a += mul_rn(w[3], s[t + 3], z);
    simd<float, VPT> r;
#pragma unroll
    for (int j = 0; j < VPT; j++) {
        const float acc = a[j];
        r[j] = acc / (1.0f + sycl::exp(-acc));
    }
    return r;
}

// conv tail after row t (laiath_conv1d_decode_silu new_state: shift left, append the input).
template <int M>
ESIMD_INLINE void store_tail(float* dst, int c, const simd<float, VPT> (&s)[M + 3], int t) {
    simd<float, 3 * VPT> nb;
    nb.template select<VPT, 3>(0) = s[t + 1];
    nb.template select<VPT, 3>(1) = s[t + 2];
    nb.template select<VPT, 3>(2) = s[t + 3];
    block_store<float, 3 * VPT>(dst + (size_t)c * 3, nb, properties{alignment<16>});
}

template <int M>
void submit(sycl::queue& q, const float* x, const uint16_t* w_alpha, const uint16_t* w_beta, const float* qkv,
            const float* gate, const float* conv_w, const float* ssm_a, const float* dt_bias, const float* ssm_norm,
            const float* conv_state, float* conv_state_new, float* state, float* out, Slots sl, float scale,
            float eps, float* dbg, uint32_t z) {
    static_assert(M >= 1 && M <= MAX_M, "m rows in 1..5");
    q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(NV * T), sycl::range<1>(T)),
                         [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            slm_init<M * S_ROW * 4>();
            const int h = (int)it.get_group(0);
            const int tid = (int)it.get_local_id(0);
            const int hq = h % NQK;  // laiath_qkv_split_expand: v head h <- qk head h % n_qk_heads
            const int r0 = tid * VPT;
            const int cq = hq * SK + r0, ck = QD + hq * SK + r0, cv = 2 * QD + h * SK + r0;
            const bool qk_writer = h < NQK;  // the one v head (h == hq) that writes the q / k conv state

            // ---- state rows (registers across the m rows)
            simd<float, VPT * SK> st;
#pragma unroll
            for (int vi = 0; vi < VPT; vi++)
                st.template select<SK, 1>(vi * SK) =
                    block_load<float, SK>(state + (size_t)h * SK * SK + (size_t)(r0 + vi) * SK);

            // ---- conv taps of the owned q, k, v channels, every row
            simd<float, VPT> sq[M + 3], sk[M + 3], sv[M + 3], wq[4], wk[4], wv[4];
            load_taps<M>(conv_state, conv_w, qkv, cq, sq, wq);
            load_taps<M>(conv_state, conv_w, qkv, ck, sk, wk);
            load_taps<M>(conv_state, conv_w, qkv, cv, sv, wv);
            const float sa = ssm_a[h], dtb = dt_bias[h];
            const simd<float, VPT> nw = block_load<float, VPT>(ssm_norm + r0, properties{alignment<16>});

#pragma unroll
            for (int t = 0; t < M; t++) {
                const uint32_t rb = (uint32_t)(t * S_ROW) * 4;  // SLM byte base of row t
                // ---- phase A: alpha / beta K slices (bf16w_mv<1> body), conv + SiLU
                if (tid < 2 * AB_G) {
                    const int role = tid / AB_G, kg = tid % AB_G;
                    const uint16_t* wp = (role ? w_beta : w_alpha) + (size_t)h * HID + (size_t)kg * AB_SLICE;
                    const float* xp = x + (size_t)t * HID + (size_t)kg * AB_SLICE;
                    simd<float, 16> acc = 0.0f;
#pragma unroll 1
                    for (int c = 0; c < AB_NCHUNK; ++c) {
                        const size_t off = (size_t)c * AB_CHUNK;
                        simd<uint16_t, AB_CHUNK> wr = block_load<uint16_t, AB_CHUNK>(wp + off);
                        simd<uint32_t, AB_CHUNK> wu = convert<uint32_t>(wr) << 16;
                        simd<float, AB_CHUNK> wf = wu.template bit_cast_view<float>();
                        simd<float, AB_CHUNK> xv = rne_bf16<AB_CHUNK>(block_load<float, AB_CHUNK>(xp + off));
                        simd<float, AB_CHUNK> p = wf * xv;
                        acc += p.template select<16, 1>(0) + p.template select<16, 1>(16) +
                               p.template select<16, 1>(32) + p.template select<16, 1>(48);
                    }
                    const float part = reduce<float>(acc, std::plus<>());
                    slm_scalar_store<float>(rb + (uint32_t)(S_AB + tid) * 4, part);
                }
                const simd<float, VPT> qa = conv_silu<M>(sq, wq, t, z);
                const simd<float, VPT> ka = conv_silu<M>(sk, wk, t, z);
                const simd<float, VPT> va = conv_silu<M>(sv, wv, t, z);
                slm_block_store<float, VPT>(rb + (uint32_t)(S_Q + r0) * 4, qa);
                slm_block_store<float, VPT>(rb + (uint32_t)(S_K + r0) * 4, ka);
                if (dbg) {  // probe entry only: the row's conv + SiLU outputs
                    float* dr = dbg + (size_t)t * DBG_ROW + 4 * NV;
                    if (qk_writer) {
                        block_store<float, VPT>(dr + cq, qa);
                        block_store<float, VPT>(dr + ck, ka);
                    }
                    block_store<float, VPT>(dr + cv, va);
                }
                barrier();

                // ---- phase B: gates (laiath_gdn_gate, sigmoid), L2 norms, gated delta rule
                float al = slm_scalar_load<float>(rb + (uint32_t)S_AB * 4);
                float be = slm_scalar_load<float>(rb + (uint32_t)(S_AB + AB_G) * 4);
#pragma unroll
                for (int g = 1; g < AB_G; ++g) {
                    al += slm_scalar_load<float>(rb + (uint32_t)(S_AB + g) * 4);
                    be += slm_scalar_load<float>(rb + (uint32_t)(S_AB + AB_G + g) * 4);
                }
                const float xg = al + dtb;
                const float sp = (xg > 20.0f) ? xg : sycl::log(1.0f + sycl::exp(xg));
                const float gg = sa * sp;
                const float g_val = sycl::exp2(gg * LOG2E);
                const float b_val = 1.0f / (1.0f + sycl::exp(-be));
                if (dbg && tid == 0) {  // probe entry only: alpha, beta (raw sums), g, sigmoid(beta)
                    simd<float, 4> pv;
                    pv[0] = al; pv[1] = be; pv[2] = gg; pv[3] = b_val;
                    block_store<float, 4>(dbg + (size_t)t * DBG_ROW + 4 * h, pv);
                }

                simd<float, SK> qv = slm_block_load<float, SK>(rb + (uint32_t)S_Q * 4);
                simd<float, SK> kv = slm_block_load<float, SK>(rb + (uint32_t)S_K * 4);
                const float q_sq = detail::sum<float, float, SK>(qv * qv);
                const float k_sq = detail::sum<float, float, SK>(kv * kv);
                qv = qv * (1.0f / sycl::sqrt(q_sq + 1e-12f));
                kv = kv * (1.0f / sycl::sqrt(k_sq + 1e-12f));
                qv = qv * scale;

                simd<float, VPT> kvm, ov;
#pragma unroll
                for (int vi = 0; vi < VPT; vi++) {
                    st.template select<SK, 1>(vi * SK) *= g_val;
                    kvm[vi] = detail::sum<float, float, SK>(st.template select<SK, 1>(vi * SK).read() * kv);
                }
                simd<float, VPT> delta = (va - kvm) * b_val;
#pragma unroll
                for (int vi = 0; vi < VPT; vi++) {
                    const float d = delta[vi];
                    st.template select<SK, 1>(vi * SK) += kv * d;
                    ov[vi] = detail::sum<float, float, SK>(st.template select<SK, 1>(vi * SK).read() * qv);
                }
                slm_block_store<float, VPT>(rb + (uint32_t)(S_O + r0) * 4, ov);

                // ---- checkpoint slot t (the state after row t), rows t < m-1
                if (t < M - 1 && sl.st[t]) {
                    float* ss = sl.st[t];
                    float* cs = sl.cs[t];
#pragma unroll
                    for (int vi = 0; vi < VPT; vi++)
                        block_store<float, SK>(ss + (size_t)h * SK * SK + (size_t)(r0 + vi) * SK,
                                               st.template select<SK, 1>(vi * SK).read());
                    store_tail<M>(cs, cv, sv, t);
                    if (qk_writer) {
                        store_tail<M>(cs, cq, sq, t);
                        store_tail<M>(cs, ck, sk, t);
                    }
                }
                barrier();

                // ---- phase C: RMSNorm over the head (esimd_rms_norm order), sigmoid(gate), mul
                simd<float, 64> o0 = slm_block_load<float, 64>(rb + (uint32_t)S_O * 4);
                simd<float, 64> o1 = slm_block_load<float, 64>(rb + (uint32_t)(S_O + 64) * 4);
                float sq_sum = 0.0f;
                sq_sum += detail::sum<float, float, 64>(o0 * o0);
                sq_sum += detail::sum<float, float, 64>(o1 * o1);
                const float rms_inv = 1.0f / sycl::sqrt(sq_sum / (float)SK + eps);
                const simd<float, VPT> y = ov * rms_inv * nw;
                const simd<float, VPT> gt =
                    block_load<float, VPT>(gate + (size_t)t * VD + h * SK + r0, properties{alignment<16>});
                simd<float, VPT> gs;
#pragma unroll
                for (int j = 0; j < VPT; j++) {
                    const float gj = gt[j];
                    gs[j] = 1.0f / (1.0f + sycl::exp(-gj));
                }
                block_store<float, VPT>(out + (size_t)t * VD + h * SK + r0, y * gs, properties{alignment<16>});
            }

            // ---- live state and conv tail after the last row
#pragma unroll
            for (int vi = 0; vi < VPT; vi++)
                block_store<float, SK>(state + (size_t)h * SK * SK + (size_t)(r0 + vi) * SK,
                                       st.template select<SK, 1>(vi * SK).read());
            store_tail<M>(conv_state_new, cv, sv, M - 1);
            if (qk_writer) {
                store_tail<M>(conv_state_new, cq, sq, M - 1);
                store_tail<M>(conv_state_new, ck, sk, M - 1);
            }
        });
    });
}

#ifdef LAIATH_Q4E_GDN_NEGCTRL
// Negative control: -DLAIATH_Q4E_GDN_NEGCTRL must fail on the static_asserts (m = 0 and m = 6).
template void submit<0>(sycl::queue&, const float*, const uint16_t*, const uint16_t*, const float*, const float*,
                        const float*, const float*, const float*, const float*, const float*, float*, float*, float*,
                        Slots, float, float, float*, uint32_t);
template void submit<6>(sycl::queue&, const float*, const uint16_t*, const uint16_t*, const float*, const float*,
                        const float*, const float*, const float*, const float*, const float*, float*, float*, float*,
                        Slots, float, float, float*, uint32_t);
#endif

inline bool overlap(const void* a, size_t na, const void* b, size_t nb) {
    const uintptr_t pa = (uintptr_t)a, pb = (uintptr_t)b;
    return na && nb && pa < pb + nb && pb < pa + na;
}
struct Range { const void* p; size_t n; };

}  // namespace q4e_gdn_rows

static int gdn_core_rows_impl(
    const float* x, const uint16_t* w_alpha, const uint16_t* w_beta, const float* qkv, const float* gate,
    const float* conv_w, const float* ssm_a, const float* dt_bias, const float* ssm_norm,
    const float* conv_state, float* conv_state_new, float* state, float* out,
    float* const* slot_state, float* const* slot_conv,
    int n_qk_heads, int n_v_heads, int s_k, int hidden, int m, float scale, float eps, float* dbg)
{
    using namespace q4e_gdn_rows;
    if (m < 1 || m > MAX_M) return -4;
    if (n_qk_heads != NQK || n_v_heads != NV || s_k != SK || hidden != HID) return -4;
    if (!x || !w_alpha || !w_beta || !qkv || !gate || !conv_w || !ssm_a || !dt_bias || !ssm_norm || !conv_state
        || !conv_state_new || !state || !out) return -4;
    if ((slot_state == nullptr) != (slot_conv == nullptr)) return -4;
    Slots sl{};
    const bool slots = slot_state != nullptr && m > 1;
    for (int t = 0; t < m - 1 && slots; t++) {
        sl.st[t] = slot_state[t];
        sl.cs[t] = slot_conv[t];
        if (!sl.st[t] || !sl.cs[t]) return -4;
    }
    uintptr_t a16 = (uintptr_t)x | (uintptr_t)w_alpha | (uintptr_t)w_beta | (uintptr_t)qkv | (uintptr_t)gate
        | (uintptr_t)conv_w | (uintptr_t)ssm_norm | (uintptr_t)conv_state | (uintptr_t)conv_state_new
        | (uintptr_t)state | (uintptr_t)out;
    for (int t = 0; t < m - 1 && slots; t++) a16 |= (uintptr_t)sl.st[t] | (uintptr_t)sl.cs[t];
    if ((a16 & 15) || (((uintptr_t)ssm_a | (uintptr_t)dt_bias) & 3)) return -4;
    // Written ranges must not overlap each other or any read range (work-groups read and write concurrently).
    constexpr size_t F = sizeof(float);
    const size_t M_ = (size_t)m;
    const Range rd[] = {
        {x, M_ * HID * F}, {w_alpha, (size_t)NV * HID * 2}, {w_beta, (size_t)NV * HID * 2}, {qkv, M_ * QKV * F},
        {gate, M_ * VD * F}, {conv_w, (size_t)QKV * 4 * F}, {ssm_a, (size_t)NV * F}, {dt_bias, (size_t)NV * F},
        {ssm_norm, (size_t)SK * F}, {conv_state, CS_F * F}};
    Range wr[3 + 2 * (MAX_M - 1)] = {{conv_state_new, CS_F * F}, {state, ST_F * F}, {out, M_ * VD * F}};
    size_t nw = 3;
    for (int t = 0; t < m - 1 && slots; t++) {
        wr[nw++] = {sl.st[t], ST_F * F};
        wr[nw++] = {sl.cs[t], CS_F * F};
    }
    for (size_t i = 0; i < nw; i++) {
        for (size_t j = i + 1; j < nw; j++)
            if (overlap(wr[i].p, wr[i].n, wr[j].p, wr[j].n)) return -4;
        for (const auto& r : rd)
            if (overlap(wr[i].p, wr[i].n, r.p, r.n)) return -4;
    }
    try {
        sycl::queue& q = get_queue();
        auto launch = [&](auto Mc) {
            constexpr int MM = decltype(Mc)::value;
            submit<MM>(q, x, w_alpha, w_beta, qkv, gate, conv_w, ssm_a, dt_bias, ssm_norm, conv_state,
                       conv_state_new, state, out, sl, scale, eps, dbg, 0u);
        };
        switch (m) {
            case 1: launch(std::integral_constant<int, 1>{}); break;
            case 2: launch(std::integral_constant<int, 2>{}); break;
            case 3: launch(std::integral_constant<int, 3>{}); break;
            case 4: launch(std::integral_constant<int, 4>{}); break;
            default: launch(std::integral_constant<int, 5>{}); break;
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] qwen4exp gdn core rows SYCL error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] qwen4exp gdn core rows error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] qwen4exp gdn core rows unknown error\n");
        return -3;
    }
}

extern "C" LAIATH_API
int laiath_qwen4exp_gdn_core_rows(
    const float* x, const uint16_t* w_alpha, const uint16_t* w_beta, const float* qkv, const float* gate,
    const float* conv_w, const float* ssm_a, const float* dt_bias, const float* ssm_norm,
    const float* conv_state, float* conv_state_new, float* state, float* out,
    float* const* slot_state, float* const* slot_conv,
    int n_qk_heads, int n_v_heads, int s_k, int hidden, int m, float scale, float eps)
{
    return gdn_core_rows_impl(x, w_alpha, w_beta, qkv, gate, conv_w, ssm_a, dt_bias, ssm_norm, conv_state,
                              conv_state_new, state, out, slot_state, slot_conv, n_qk_heads, n_v_heads, s_k, hidden,
                              m, scale, eps, nullptr);
}

// Test probe: the same launch, plus per row the intermediates (alpha, beta, g, sigmoid(beta) per head, then the
// conv + SiLU output of every channel) into dbg [m][4*48 + 10240] (16 B aligned, not overlapping anything).
extern "C" LAIATH_API
int laiath_qwen4exp_gdn_core_rows_probe(
    const float* x, const uint16_t* w_alpha, const uint16_t* w_beta, const float* qkv, const float* gate,
    const float* conv_w, const float* ssm_a, const float* dt_bias, const float* ssm_norm,
    const float* conv_state, float* conv_state_new, float* state, float* out,
    float* const* slot_state, float* const* slot_conv,
    int n_qk_heads, int n_v_heads, int s_k, int hidden, int m, float scale, float eps, float* dbg)
{
    if (!dbg || ((uintptr_t)dbg & 15)) return -4;
    return gdn_core_rows_impl(x, w_alpha, w_beta, qkv, gate, conv_w, ssm_a, dt_bias, ssm_norm, conv_state,
                              conv_state_new, state, out, slot_state, slot_conv, n_qk_heads, n_v_heads, s_k, hidden,
                              m, scale, eps, dbg);
}
