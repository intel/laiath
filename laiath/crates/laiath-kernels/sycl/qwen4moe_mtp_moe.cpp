// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// qwen4moe MTP block (block 40) all-Q5_K MoE in THREE launches (S2 perf r3, round 5, mtp track). Qwen4Moe only;
// new file, new symbols only. Replaces the 13-launch route of `mtp_moe_q5k` (qwen4moe_mtp.rs, batched + q5k-mrow
// arms):
//   router_gate_rows, top_k_softmax_batched, rows_bcast, q5_k_soa_batched_perbatch (gate), (up), esimd_swiglu,
//   (down), moe_weighted_sum_f32_m, q5k_mrow (shexp gate + up), esimd_swiglu (shexp), q5k_mrow (shexp down),
//   esimd_sigmoid, scaled_add_ptr_m.
//
// Row contract: every value is BIT-IDENTICAL to that route (same expressions in the same order per output):
//   L1 (SPMD, work-groups of 32 = two 16-wide sub-groups):
//      groups [0, 128 m): (token t, two router rows): the kernel_matvec_f32_batched_row body
//         (qwen4moe_mtp_rows.cpp laiath_qwen4moe_router_gate_rows); then token t's arrival ticket ctr[t]: the
//         LAST router group of t runs top_k_softmax_row_wg (element_wise_int4.cpp, verbatim) for row t and resets
//         ctr[t] to 0.
//      group 128 m: sub-group 0 the shared-expert gate logit (same body, w = gate_inp_shexp, n = 1).
//      the next 512 groups: shared-expert gate / up rows by q5k_tile<M, 1> (qwen4moe_mtp_rows.cpp, verbatim).
//   L2 (ESIMD): routed gate / up dots by the legacy body of submit_q5k_soa_batched_perbatch_body
//      (esimd_moe_batched.cpp, per-row op sequence verbatim), one ffn row per thread (gate and up interleaved),
//      then SwiGLU with the laiath_esimd_swiglu expression (per lane; on 8 lanes, lane 0 used);
//      plus the shared-expert SwiGLU of laiath_esimd_swiglu verbatim (64 elements per thread).
//   L3 (ESIMD): thread per (token, hidden row): the 8 routed down dots (same body), the weighted sum of
//      laiath_moe_weighted_sum_f32_m (acc = 0; acc += w_j * d_j in j order), the shared-expert down dot as an
//      exact ESIMD emulation of q5k_tile (16 lane accumulators, l = lane then lane + 16, then the xor butterfly
//      8, 4, 2, 1 of lane 0), the scalar sigmoid tail of laiath_esimd_sigmoid (m < 64 elements) and the
//      `dst += scale * src` of laiath_scaled_add_ptr_m.
//      Every product the SPMD kernels round on its own (weighted sum, scaled add, the q5k_tile w / accumulate
//      steps) goes through rnd() so the ESIMD backend cannot fuse it into a mad (measured: without it 733 of
//      2048 shared-expert rows differ in the last bit).
// Shapes: hidden 2048, ffn 512, n_experts 256, k 8, 1 <= m <= 80 (9..80: the R-row path, MTP batch KB2), legacy (not pre-shuffled) Q5_K qh layout;
// anything else returns -4 without launching. Scratch: logits [m, 256], idx / wgt [m, 8], sh_gate / sh_up /
// sh_act [m, 512], sh_scalar [m], act [m * 8, 512], ctr [max(m, 8)] u32 (zero at allocation, reset by every call).
// -1 / -2 / -3 SYCL / std / foreign exception. Fixed-order reductions; the only atomic is the integer ticket.
// Checked bit for bit against the 13-launch route by tests/gpu_qwen4moe_mtp_moe_test.rs; r2r_qwen4moe_mtp_moe.
#pragma clang fp contract(off) reassociate(off)
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include "ffi.h"
#include "qwen4moe_moe_union.h"

extern sycl::queue& get_queue();

namespace q4m_mtp_moe {

constexpr int HIDDEN = 2048, FFN = 512, NEXP = 256, TOPK = 8;
constexpr int M_MAX = 8;
constexpr int WS = 16;    // sub-group width of the replaced SPMD kernels
constexpr int QK = 256;   // Q5_K block
constexpr int EPT = 64;   // laiath_esimd_swiglu elements per thread
constexpr int RT = 1;     // L2 ffn rows per thread (gate + up: 2 * RT interleaved dots)
constexpr int NT = 32;    // top-k work-group (top_k_softmax_batched NT)
constexpr int G_ROUTER = NEXP / 2, G_SGATE = 1, G_GU = (2 * FFN) / 2;

struct Q5 {
    const sycl::half* d;
    const sycl::half* dmin;
    const uint8_t* sc;
    const uint8_t* qh;
    const uint8_t* qs;
};

// ---------------------------------------------------------------- L1 (SPMD) ----------------------------------------
static inline float warp_reduce_sum(float val, sycl::sub_group sg) {
#pragma unroll
    for (int offset = WS / 2; offset > 0; offset >>= 1) {
        val += sycl::permute_group_by_xor(sg, val, offset);
    }
    return val;
}

// Same as qwen4moe_mtp_rows.cpp decode_scale_min.
static inline void decode_scale_min(const uint8_t* scales, int j, float& sc, float& mn) {
    if (j < 4) {
        sc = static_cast<float>(scales[j] & 63);
        mn = static_cast<float>(scales[j + 4] & 63);
    } else {
        int j4 = j - 4;
        sc = static_cast<float>((scales[j + 4] & 0x0F) | ((scales[j4] >> 6) << 4));
        mn = static_cast<float>((scales[j + 4] >> 4) | ((scales[j] >> 6) << 4));
    }
}

// qwen4moe_mtp_rows.cpp q5k_tile<M, 1> verbatim (R = 1): weight row `row0`, all M input rows.
template <int M>
static inline void q5k_tile1(const Q5& w, float* out, int nrows, const float* __restrict__ x, int ncols, int row0,
                             const sycl::sub_group& sg) {
    const int tid = sg.get_local_id()[0];
    const int bpr = ncols / QK;
    float sum[M];
#pragma unroll
    for (int t = 0; t < M; ++t) sum[t] = 0.0f;
    for (int b = 0; b < bpr; ++b) {
        const size_t blk = (size_t)row0 * bpr + b;
        const float d = static_cast<float>(w.d[blk]);
        const float dmin = static_cast<float>(w.dmin[blk]);
        const uint8_t* scales = w.sc + blk * 12;
        const uint8_t* qh = w.qh + blk * 32;
        const uint8_t* qs = w.qs + blk * 128;
        const int col_base = b * QK;
        int is = 0;
        int ql_off = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int chunk = 0; chunk < 4; ++chunk) {
            float sc0, mn0, sc1, mn1;
            decode_scale_min(scales, is, sc0, mn0);
            decode_scale_min(scales, is + 1, sc1, mn1);
            const float d1 = d * sc0;
            const float m1 = dmin * mn0;
            const float d2 = d * sc1;
            const float m2 = dmin * mn1;
            for (int l = tid; l < 32; l += WS) {
                float ya[M], yb[M];
#pragma unroll
                for (int t = 0; t < M; ++t) {
                    ya[t] = x[(size_t)t * ncols + col_base + is * 32 + l];
                    yb[t] = x[(size_t)t * ncols + col_base + (is + 1) * 32 + l];
                }
                float lo_even = static_cast<float>(qs[ql_off + l] & 0x0F);
                float hi_even = (qh[l] & u1) ? 16.0f : 0.0f;
                float w0 = d1 * (lo_even + hi_even) - m1;

                float lo_odd = static_cast<float>(qs[ql_off + l] >> 4);
                float hi_odd = (qh[l] & u2) ? 16.0f : 0.0f;
                float w1 = d2 * (lo_odd + hi_odd) - m2;
#pragma unroll
                for (int t = 0; t < M; ++t) {
                    sum[t] += w0 * ya[t];
                    sum[t] += w1 * yb[t];
                }
            }
            ql_off += 32;
            u1 <<= 2;
            u2 <<= 2;
            is += 2;
        }
    }
#pragma unroll
    for (int t = 0; t < M; ++t) {
        const float s = warp_reduce_sum(sum[t], sg);
        if (tid == 0) out[(size_t)t * nrows + row0] = s;
    }
}

// kernel_matvec_f32_batched_row body for weight row `row` and tokens 0..M-1 (one accumulator per token, j order).
template <int M>
static inline void f32_rows(const float* weight, float* output, int nrows, int row, const float* x, int ncols,
                            const sycl::sub_group& sg) {
    const int tid = sg.get_local_id()[0];
    const float* row_ptr = weight + (size_t)row * ncols;
    float sum[M];
#pragma unroll
    for (int t = 0; t < M; ++t) sum[t] = 0.0f;
    for (int j = tid; j < ncols; j += WS) {
        const float wv = row_ptr[j];
#pragma unroll
        for (int t = 0; t < M; ++t) sum[t] += wv * x[(size_t)t * ncols + j];
    }
#pragma unroll
    for (int t = 0; t < M; ++t) {
        float s = sum[t];
        for (int offset = WS / 2; offset > 0; offset >>= 1) {
            s += sycl::permute_group_by_xor(sg, s, offset);
        }
        if (tid == 0) output[(size_t)t * nrows + row] = s;
    }
}

// element_wise_int4.cpp merge_topk / top_k_softmax_row_wg, verbatim.
template <int K>
static inline void merge_topk(const float a_v[K], const int a_i[K], const float b_v[K], const int b_i[K], float out_v[K],
                              int out_i[K]) {
    int ai = 0, bi = 0;
    for (int out = 0; out < K; out++) {
        bool take_a = (a_v[ai] >= b_v[bi]);
        if (take_a) {
            out_v[out] = a_v[ai];
            out_i[out] = a_i[ai];
            ai++;
            if (ai == K) {
                for (int r = out + 1; r < K; r++, bi++) {
                    out_v[r] = b_v[bi];
                    out_i[r] = b_i[bi];
                }
                return;
            }
        } else {
            out_v[out] = b_v[bi];
            out_i[out] = b_i[bi];
            bi++;
            if (bi == K) {
                for (int r = out + 1; r < K; r++, ai++) {
                    out_v[r] = a_v[ai];
                    out_i[r] = a_i[ai];
                }
                return;
            }
        }
    }
}

template <int K, int NTT, class SlmV, class SlmI>
static inline void top_k_softmax_row_wg(const float* logits_t, int* indices_t, float* weights_t, int n, int ELEM_PER_T,
                                        int tid, const sycl::nd_item<1>& item, const SlmV& slm_v, const SlmI& slm_i) {
    float t_v[K];
    int t_i[K];
    for (int j = 0; j < K; j++) {
        t_v[j] = -std::numeric_limits<float>::infinity();
        t_i[j] = 0;
    }
    for (int e = 0; e < ELEM_PER_T; e++) {
        int idx = tid + e * NTT;
        int sidx = (idx < n) ? idx : 0;
        float v = logits_t[sidx];
        if (idx < n && v > t_v[K - 1]) {
            t_v[K - 1] = v;
            t_i[K - 1] = idx;
            for (int j = K - 2; j >= 0; j--) {
                if (t_v[j + 1] > t_v[j]) {
                    float tv = t_v[j]; t_v[j] = t_v[j + 1]; t_v[j + 1] = tv;
                    int ti = t_i[j]; t_i[j] = t_i[j + 1]; t_i[j + 1] = ti;
                } else break;
            }
        }
    }
#pragma unroll
    for (int j = 0; j < K; j++) {
        slm_v[tid * K + j] = t_v[j];
        slm_i[tid * K + j] = t_i[j];
    }
    item.barrier(sycl::access::fence_space::local_space);
#pragma unroll
    for (int stride = 16; stride >= 1; stride >>= 1) {
        if (tid < stride) {
            float o_v[K];
            int o_i[K];
            float b_v[K];
            int b_i[K];
#pragma unroll
            for (int j = 0; j < K; j++) {
                b_v[j] = slm_v[(tid + stride) * K + j];
                b_i[j] = slm_i[(tid + stride) * K + j];
            }
            merge_topk<K>(t_v, t_i, b_v, b_i, o_v, o_i);
#pragma unroll
            for (int j = 0; j < K; j++) {
                t_v[j] = o_v[j];
                t_i[j] = o_i[j];
            }
        }
        item.barrier(sycl::access::fence_space::local_space);
        if (tid < stride) {
#pragma unroll
            for (int j = 0; j < K; j++) {
                slm_v[tid * K + j] = t_v[j];
                slm_i[tid * K + j] = t_i[j];
            }
        }
        item.barrier(sycl::access::fence_space::local_space);
    }
    if (tid == 0) {
        float max_v = t_v[0];
        float sum = 0.0f;
        float ex[K];
#pragma unroll
        for (int j = 0; j < K; j++) {
            ex[j] = sycl::exp(t_v[j] - max_v);
            sum += ex[j];
        }
        float inv_sum = 1.0f / sum;
#pragma unroll
        for (int j = 0; j < K; j++) {
            indices_t[j] = t_i[j];
            weights_t[j] = ex[j] * inv_sum;
        }
    }
}

struct L1Args {
    const float* x;
    const float* router;
    const float* gate_inp_shexp;
    Q5 sg, su;
    float* logits;
    int* idx;
    float* wgt;
    float* sh_gate;
    float* sh_up;
    float* sh_scalar;
    uint32_t* ctr;
};

template <int M>
static void launch1(sycl::queue& q, const L1Args a) {
    constexpr int GR = G_ROUTER * M;  // router groups: (token, row pair)
    constexpr int NG = GR + G_SGATE + G_GU;
    LAIATH_COUNT_SUBMIT();
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> slm_v(NT * TOPK, h);
        sycl::local_accessor<int32_t, 1> slm_i(NT * TOPK, h);
        h.parallel_for(sycl::nd_range<1>((size_t)NG * NT, NT), [=](sycl::nd_item<1> item) [[intel::reqd_sub_group_size(16)]] {
            const int g = (int)item.get_group(0);
            const auto sg = item.get_sub_group();
            const int sgi = (int)sg.get_group_id()[0];
            if (g < GR) {
                const int t = g / G_ROUTER;
                f32_rows<1>(a.router, a.logits + (size_t)t * NEXP, NEXP, 2 * (g % G_ROUTER) + sgi, a.x + (size_t)t * HIDDEN,
                            HIDDEN, sg);
                // Arrival ticket of token t: its last router group runs the token's top-k.
                sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
                sycl::group_barrier(item.get_group());
                uint32_t old = 0;
                if (item.get_local_id(0) == 0) {
                    sycl::atomic_ref<uint32_t, sycl::memory_order::acq_rel, sycl::memory_scope::device,
                                     sycl::access::address_space::global_space> tk(a.ctr[t]);
                    old = tk.fetch_add(1u);
                }
                old = sycl::group_broadcast(item.get_group(), old, 0);
                if (old != (uint32_t)(G_ROUTER - 1)) return;
                sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);
                const int tid = (int)item.get_local_id(0);
                top_k_softmax_row_wg<TOPK, NT>(a.logits + (size_t)t * NEXP, a.idx + (size_t)t * TOPK,
                                               a.wgt + (size_t)t * TOPK, NEXP, (NEXP + NT - 1) / NT, tid, item, slm_v,
                                               slm_i);
                if (tid == 0) {
                    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                     sycl::access::address_space::global_space> tk(a.ctr[t]);
                    tk.store(0u);
                }
            } else if (g < GR + G_SGATE) {
                if (sgi == 0) f32_rows<M>(a.gate_inp_shexp, a.sh_scalar, 1, 0, a.x, HIDDEN, sg);
            } else {
                const int r = (g - GR - G_SGATE) * 2 + sgi;
                if (r < FFN) q5k_tile1<M>(a.sg, a.sh_gate, FFN, a.x, HIDDEN, r, sg);
                else q5k_tile1<M>(a.su, a.sh_up, FFN, a.x, HIDDEN, r - FFN, sg);
            }
        });
    });
}

// ---------------------------------------------------------------- L2 / L3 (ESIMD) ---------------------------------
namespace ex = sycl::ext::intel::esimd;

// esimd_moe_batched.cpp decode_q4k_scales, verbatim.
static inline void decode_q4k_scales(const uint8_t* scales, float sc[8], float mn[8]) {
    for (int j = 0; j < 4; j++) {
        sc[j] = (float)(scales[j] & 63);
        mn[j] = (float)(scales[j + 4] & 63);
    }
    for (int j = 4; j < 8; j++) {
        int j4 = j - 4;
        sc[j] = (float)((scales[j + 4] & 0x0F) | ((scales[j4] >> 6) << 4));
        mn[j] = (float)((scales[j + 4] >> 4) | ((scales[j] >> 6) << 4));
    }
}

// NR output rows of submit_q5k_soa_batched_perbatch_body<false, RPT> (legacy qh layout): each row's accumulator
// sees exactly that kernel's per-row op sequence (blocks in order, chunks 0..3, `acc += lo * in_lo; acc += hi *
// in_hi`, one detail::sum at the end); the NR rows are only interleaved per chunk so their loads overlap.
template <int NR>
ESIMD_INLINE void q5k_rows_dot(const Q5* w, const int* row_blk_base, const float* const* input, int blocks_per_row,
                               float* res) {
    using namespace ex;
    simd<float, 32> acc[NR];
#pragma unroll
    for (int r = 0; r < NR; ++r) acc[r] = 0.0f;
#pragma unroll 1
    for (int b = 0; b < blocks_per_row; b++) {
        int col_base = b * QK;
        float d[NR], dmin[NR];
        float sc[NR][8], mn[NR][8];
        simd<uint8_t, 32> qh_bytes[NR];
        const uint8_t* qs_p[NR];
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            int blk = row_blk_base[r] + b;
            d[r] = (float)(w[r].d[blk]);
            dmin[r] = (float)(w[r].dmin[blk]);
            decode_q4k_scales(w[r].sc + blk * 12, sc[r], mn[r]);
            qh_bytes[r] = block_load<uint8_t, 32>(w[r].qh + blk * 32, properties{alignment<1>});
            qs_p[r] = w[r].qs + blk * 128;
        }
#pragma unroll
        for (int chunk = 0; chunk < 4; chunk++) {
            int is_lo = 2 * chunk;
            int is_hi = 2 * chunk + 1;
#pragma unroll
            for (int r = 0; r < NR; ++r) {
                float d_sc_lo = d[r] * sc[r][is_lo], d_mn_lo = dmin[r] * mn[r][is_lo];
                float d_sc_hi = d[r] * sc[r][is_hi], d_mn_hi = dmin[r] * mn[r][is_hi];
                simd<uint8_t, 32> packed = block_load<uint8_t, 32>(qs_p[r] + chunk * 32, properties{alignment<1>});
                simd<int32_t, 32> qh_lo_bit = (qh_bytes[r] >> (chunk * 2)) & 0x01;
                simd<int32_t, 32> qh_hi_bit = (qh_bytes[r] >> (chunk * 2 + 1)) & 0x01;
                simd<float, 32> lo_f = convert<float>(simd<int32_t, 32>(packed & 0x0F));
                simd<float, 32> hi_f = convert<float>(simd<int32_t, 32>((packed >> 4) & 0x0F));
                simd<float, 32> qh_lo_f = convert<float>(qh_lo_bit) * 16.0f;
                simd<float, 32> qh_hi_f = convert<float>(qh_hi_bit) * 16.0f;
                simd<float, 32> lo = (lo_f + qh_lo_f) * d_sc_lo - d_mn_lo;
                simd<float, 32> hi = (hi_f + qh_hi_f) * d_sc_hi - d_mn_hi;
                simd<float, 32> in_lo = block_load<float, 32>(input[r] + col_base + is_lo * 32);
                simd<float, 32> in_hi = block_load<float, 32>(input[r] + col_base + is_hi * 32);
                acc[r] += lo * in_lo;
                acc[r] += hi * in_hi;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < NR; ++r) res[r] = detail::sum<float, float, 32>(acc[r]);
}

// The ESIMD backend forms mad from a multiply feeding an add even under fp contract(off); the SPMD kernels this
// file reproduces round the product first. `z` is a kernel argument that is always 0: XOR-ing the product's bits
// with it is an identity the compiler cannot see through, so the product is rounded on its own (a mul, then an add).
template <int N>
ESIMD_INLINE ex::simd<float, N> rnd(ex::simd<float, N> p, uint32_t z) {
    ex::simd<uint32_t, N> u = p.template bit_cast_view<uint32_t>();
    u ^= z;
    return u.template bit_cast_view<float>();
}
ESIMD_INLINE float rnd1(float p, uint32_t z) { return sycl::bit_cast<float>(sycl::bit_cast<uint32_t>(p) ^ z); }

// q5k_tile<1, 1> (one weight row, one input row) emulated lane for lane: lane L of the 16-wide sub-group holds
// sum_L, updated for l = L then l = L + 16 of every chunk with `sum += w0 * ya; sum += w1 * yb`, then the xor
// butterfly (8, 4, 2, 1); the returned value is lane 0's.
ESIMD_INLINE float q5k_sg_dot(const Q5& w, int row, int ncols, const float* x, uint32_t z) {
    using namespace ex;
    const int bpr = ncols / QK;
    simd<float, 16> sum = 0.0f;
    for (int b = 0; b < bpr; ++b) {
        const size_t blk = (size_t)row * bpr + b;
        const float d = static_cast<float>(w.d[blk]);
        const float dmin = static_cast<float>(w.dmin[blk]);
        const uint8_t* scales = w.sc + blk * 12;
        simd<uint8_t, 32> qhv = block_load<uint8_t, 32>(w.qh + blk * 32, properties{alignment<1>});
        const uint8_t* qs = w.qs + blk * 128;
        const int col_base = b * QK;
        int is = 0;
        int ql_off = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int chunk = 0; chunk < 4; ++chunk) {
            float sc0, mn0, sc1, mn1;
            decode_scale_min(scales, is, sc0, mn0);
            decode_scale_min(scales, is + 1, sc1, mn1);
            const float d1 = d * sc0;
            const float m1 = dmin * mn0;
            const float d2 = d * sc1;
            const float m2 = dmin * mn1;
            simd<uint8_t, 32> qsv = block_load<uint8_t, 32>(qs + ql_off, properties{alignment<1>});
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                simd<uint8_t, 16> q = qsv.template select<16, 1>(half * 16);
                simd<uint8_t, 16> hb = qhv.template select<16, 1>(half * 16);
                simd<float, 16> lo_even = convert<float>(simd<int32_t, 16>(q & 0x0F));
                simd<float, 16> hi_even = 0.0f;
                hi_even.merge(simd<float, 16>(16.0f), (hb & u1) != 0);
                simd<float, 16> w0 = rnd<16>(d1 * (lo_even + hi_even), z) - m1;
                simd<float, 16> lo_odd = convert<float>(simd<int32_t, 16>(q >> 4));
                simd<float, 16> hi_odd = 0.0f;
                hi_odd.merge(simd<float, 16>(16.0f), (hb & u2) != 0);
                simd<float, 16> w1 = rnd<16>(d2 * (lo_odd + hi_odd), z) - m2;
                simd<float, 16> ya = block_load<float, 16>(x + col_base + is * 32 + half * 16);
                simd<float, 16> yb = block_load<float, 16>(x + col_base + (is + 1) * 32 + half * 16);
                sum += rnd<16>(w0 * ya, z);
                sum += rnd<16>(w1 * yb, z);
            }
            ql_off += 32;
            u1 <<= 2;
            u2 <<= 2;
            is += 2;
        }
    }
    simd<float, 8> s8 = sum.template select<8, 1>(0) + sum.template select<8, 1>(8);
    simd<float, 4> s4 = s8.template select<4, 1>(0) + s8.template select<4, 1>(4);
    simd<float, 2> s2 = s4.template select<2, 1>(0) + s4.template select<2, 1>(2);
    return s2[0] + s2[1];
}

// laiath_esimd_swiglu full-chunk expression (per lane; the routed rows use 8 lanes, the shared expert EPT = 64).
template <int N>
ESIMD_INLINE ex::simd<float, N> swiglu(ex::simd<float, N> g, ex::simd<float, N> u) {
    using namespace ex;
    simd<float, N> silu_g = g / (1.0f + exp(-g));
    return silu_g * u;
}

struct L23Args {
    const float* x;
    Q5 rg, ru, rd, sd;
    const int* idx;
    const float* wgt;
    const float* sh_gate;
    const float* sh_up;
    const float* sh_scalar;
    float* act;
    float* sh_act;
    float* out;
    int m;
    uint32_t z;  // always 0 (see rnd)
};

static void launch2(sycl::queue& q, const L23Args a) {
    const int n_routed = a.m * TOPK * (FFN / RT);
    const int n_sh = a.m * FFN / EPT;
    LAIATH_COUNT_SUBMIT();
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>((size_t)(n_routed + n_sh)), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
            using namespace ex;
            const int tid = (int)id[0];
            if (tid < n_routed) {
                const int r = tid / (FFN / RT);            // (token, slot) row t * k + j
                const int i0 = (tid % (FFN / RT)) * RT;    // first ffn row
                const int t = r / TOPK;
                const int e = a.idx[r];
                const float* input = a.x + (size_t)t * HIDDEN;
                constexpr int BPR = HIDDEN / QK;
                Q5 w[2 * RT];
                int base[2 * RT];
                const float* in[2 * RT];
#pragma unroll
                for (int ii = 0; ii < RT; ++ii) {
                    w[ii] = a.rg;
                    w[RT + ii] = a.ru;
                    base[ii] = base[RT + ii] = (e * FFN + i0 + ii) * BPR;
                    in[ii] = in[RT + ii] = input;
                }
                float res[2 * RT];
                q5k_rows_dot<2 * RT>(w, base, in, BPR, res);
                simd<float, 8> g = 0.0f, u = 0.0f;
#pragma unroll
                for (int ii = 0; ii < RT; ++ii) {
                    g[ii] = res[ii];
                    u[ii] = res[RT + ii];
                }
                simd<float, 8> o = swiglu<8>(g, u);
#pragma unroll
                for (int ii = 0; ii < RT; ++ii) a.act[(size_t)r * FFN + i0 + ii] = o[ii];
            } else {
                const int base = (tid - n_routed) * EPT;
                simd<float, EPT> g = block_load<float, EPT>(a.sh_gate + base);
                simd<float, EPT> u = block_load<float, EPT>(a.sh_up + base);
                block_store<float, EPT>(a.sh_act + base, swiglu<EPT>(g, u));
            }
        });
    });
}

static void launch3(sycl::queue& q, const L23Args a) {
    const int n = a.m * HIDDEN;
    LAIATH_COUNT_SUBMIT();
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>((size_t)n), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
            const int gid = (int)id[0];
            const int t = gid / HIDDEN;
            const int hr = gid % HIDDEN;
            constexpr int BPR = FFN / QK;
            const float* wt = a.wgt + (size_t)t * TOPK;
            Q5 w[TOPK];
            int base[TOPK];
            const float* in[TOPK];
#pragma unroll
            for (int j = 0; j < TOPK; ++j) {
                const int r = t * TOPK + j;
                w[j] = a.rd;
                base[j] = (a.idx[r] * HIDDEN + hr) * BPR;
                in[j] = a.act + (size_t)r * FFN;
            }
            float dv[TOPK];
            q5k_rows_dot<TOPK>(w, base, in, BPR, dv);
            float acc = 0.0f;
            for (int j = 0; j < TOPK; ++j) {
                float scale = wt[j];
                acc += rnd1(scale * dv[j], a.z);
            }
            const float shd = q5k_sg_dot(a.sd, hr, FFN, a.sh_act + (size_t)t * FFN, a.z);
            const float s = 1.0f / (1.0f + sycl::exp(-a.sh_scalar[t]));
            float o = acc;
            o += rnd1(s * shd, a.z);
            a.out[gid] = o;
        });
    });
}

// ---------------------------------------------------------------- R-row path (9 <= m <= 80, MTP batch KB2) ---------
// launch 1 (SPMD): router groups (token, row pair) and per-token tickets as launch1<M>; the group that finishes a
//   token's top-k also takes the call's rows-done ticket (qwen4moe_moe_union.h) and the last taker's 32 work-items
//   build the expert union; the shared-expert gate logit and gate / up rows walk the tokens in tiles of <= M_MAX
//   (f32_rows<n> / q5k_tile1<n>, n = tile size; per-token sums are independent of n, the weight row of a tile after
//   the first comes from the cache).
// launch 2 (ESIMD): thread per (union entry u, ffn row i) runs the routed gate/up body of launch2 for every
//   (token, slot) that picked e (one dot per token, written to every slot of that token holding e): e's rows are read
//   from memory once per call; plus the shared-expert SwiGLU of launch2.
// launch 3: launch3 as is (runtime m).
// Rationale for a second path next to launch1<M> (m <= 8): an 80-token template would unroll 80 accumulators per
// lane; the m <= 8 code stays as it is (bit-equal, same speed).
namespace U = q4m_moe_union;
constexpr int R_MAX = U::ROWS_MAX;

// The token tile [t0, t0 + n) of the shared-expert gate logit (which = 0) or gate / up row r (which = 1).
static inline void sh_tile(const L1Args& a, int which, int r, int t0, int n, const sycl::sub_group& sg) {
    const float* xt = a.x + (size_t)t0 * HIDDEN;
    switch (n) {
#define Q4M_SH_TILE(NN)                                                                                         \
    case NN:                                                                                                    \
        if (which == 0) f32_rows<NN>(a.gate_inp_shexp, a.sh_scalar + t0, 1, 0, xt, HIDDEN, sg);                 \
        else if (r < FFN) q5k_tile1<NN>(a.sg, a.sh_gate + (size_t)t0 * FFN, FFN, xt, HIDDEN, r, sg);            \
        else q5k_tile1<NN>(a.su, a.sh_up + (size_t)t0 * FFN, FFN, xt, HIDDEN, r - FFN, sg);                     \
        break;
        Q4M_SH_TILE(1)
        Q4M_SH_TILE(2)
        Q4M_SH_TILE(3)
        Q4M_SH_TILE(4)
        Q4M_SH_TILE(5)
        Q4M_SH_TILE(6)
        Q4M_SH_TILE(7)
        Q4M_SH_TILE(8)
#undef Q4M_SH_TILE
        default: break;
    }
}

static void launch1_rt(sycl::queue& q, const L1Args a, int R, uint32_t* ub) {
    const int GR = G_ROUTER * R;
    const int NG = GR + G_SGATE + G_GU;
    LAIATH_COUNT_SUBMIT();
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> slm_v(NT * TOPK, h);
        sycl::local_accessor<int32_t, 1> slm_i(NT * TOPK, h);
        h.parallel_for(sycl::nd_range<1>((size_t)NG * NT, NT), [=](sycl::nd_item<1> item) [[intel::reqd_sub_group_size(16)]] {
            const int g = (int)item.get_group(0);
            const auto sg = item.get_sub_group();
            const int sgi = (int)sg.get_group_id()[0];
            if (g < GR) {
                const int t = g / G_ROUTER;
                f32_rows<1>(a.router, a.logits + (size_t)t * NEXP, NEXP, 2 * (g % G_ROUTER) + sgi, a.x + (size_t)t * HIDDEN,
                            HIDDEN, sg);
                sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
                sycl::group_barrier(item.get_group());
                uint32_t old = 0;
                if (item.get_local_id(0) == 0) {
                    sycl::atomic_ref<uint32_t, sycl::memory_order::acq_rel, sycl::memory_scope::device,
                                     sycl::access::address_space::global_space> tk(a.ctr[t]);
                    old = tk.fetch_add(1u);
                }
                old = sycl::group_broadcast(item.get_group(), old, 0);
                if (old != (uint32_t)(G_ROUTER - 1)) return;
                sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);
                const int tid = (int)item.get_local_id(0);
                top_k_softmax_row_wg<TOPK, NT>(a.logits + (size_t)t * NEXP, a.idx + (size_t)t * TOPK,
                                               a.wgt + (size_t)t * TOPK, NEXP, (NEXP + NT - 1) / NT, tid, item, slm_v,
                                               slm_i);
                uint32_t done = 0;
                if (tid == 0) {
                    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                     sycl::access::address_space::global_space> tk(a.ctr[t]);
                    tk.store(0u);
                    // Rows-done ticket (acq_rel: publishes this token's idx, sees the earlier tokens' idx).
                    sycl::atomic_ref<uint32_t, sycl::memory_order::acq_rel, sycl::memory_scope::device,
                                     sycl::access::address_space::global_space> dn(ub[U::OFF_DONE]);
                    done = dn.fetch_add(1u);
                }
                done = sycl::group_broadcast(item.get_group(), done, 0);
                if (done != (uint32_t)(R - 1)) return;
                sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);
                // Expert union, 32 work-items: work-item w owns experts w + 32 q (q < 8); lists in token order.
                const int w = tid;
                uint32_t cnt[8];
#pragma unroll
                for (int qq = 0; qq < 8; ++qq) cnt[qq] = 0;
                for (int c = 0; c < R; ++c) {
                    int ids[TOPK];
#pragma unroll
                    for (int j = 0; j < TOPK; ++j) ids[j] = a.idx[(size_t)c * TOPK + j];
#pragma unroll
                    for (int qq = 0; qq < 8; ++qq) {
                        const int e = w + NT * qq;
                        uint32_t m = 0;
#pragma unroll
                        for (int j = 0; j < TOPK; ++j) m |= (ids[j] == e ? 1u : 0u) << j;
                        if (m) {
                            ub[U::OFF_LIST + e * R_MAX + (int)cnt[qq]] = ((uint32_t)c << 8) | m;
                            ++cnt[qq];
                        }
                    }
                }
                uint32_t nz = 0;
#pragma unroll
                for (int qq = 0; qq < 8; ++qq) {
                    ub[U::OFF_CNT + w + NT * qq] = cnt[qq];
                    nz += cnt[qq] ? 1u : 0u;
                }
                // Compaction (ascending work-item, then q): offsets from the per-work-item counts in SLM.
                sycl::group_barrier(item.get_group());
                slm_i[w] = (int32_t)nz;
                sycl::group_barrier(item.get_group());
                uint32_t off = 0;
                for (int k = 0; k < w; ++k) off += (uint32_t)slm_i[k];
#pragma unroll
                for (int qq = 0; qq < 8; ++qq)
                    if (cnt[qq]) ub[U::OFF_UEXP + (int)off++] = (uint32_t)(w + NT * qq);
                if (w == NT - 1) {
                    ub[U::OFF_NU] = off;
                    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                     sycl::access::address_space::global_space> dn(ub[U::OFF_DONE]);
                    dn.store(0u);
                }
            } else if (g < GR + G_SGATE) {
                if (sgi == 0)
                    for (int t0 = 0; t0 < R; t0 += M_MAX) sh_tile(a, 0, 0, t0, (R - t0 < M_MAX ? R - t0 : M_MAX), sg);
            } else {
                const int r = (g - GR - G_SGATE) * 2 + sgi;
                for (int t0 = 0; t0 < R; t0 += M_MAX) sh_tile(a, 1, r, t0, (R - t0 < M_MAX ? R - t0 : M_MAX), sg);
            }
        });
    });
}

static void launch2_rt(sycl::queue& q, const L23Args a, const uint32_t* ub) {
    const int n_routed = U::union_bound(a.m) * FFN;
    const int n_sh = a.m * FFN / EPT;
    LAIATH_COUNT_SUBMIT();
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>((size_t)(n_routed + n_sh)), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
            using namespace ex;
            const int tid = (int)id[0];
            if (tid < n_routed) {
                const int u = tid / FFN;                  // union entry
                const int i0 = tid % FFN;                 // ffn row
                if (u >= (int)ub[U::OFF_NU]) return;      // no barrier in this kernel
                const int e = (int)ub[U::OFF_UEXP + u];
                const int cnt = (int)ub[U::OFF_CNT + e];
                const uint32_t* lst = ub + U::OFF_LIST + e * R_MAX;
                constexpr int BPR = HIDDEN / QK;
#pragma unroll 1
                for (int n = 0; n < cnt; ++n) {
                    const uint32_t ent = lst[n];
                    const int t = (int)(ent >> 8);
                    const float* input = a.x + (size_t)t * HIDDEN;
                    Q5 w[2 * RT];
                    int base[2 * RT];
                    const float* in[2 * RT];
#pragma unroll
                    for (int ii = 0; ii < RT; ++ii) {
                        w[ii] = a.rg;
                        w[RT + ii] = a.ru;
                        base[ii] = base[RT + ii] = (e * FFN + i0 + ii) * BPR;
                        in[ii] = in[RT + ii] = input;
                    }
                    float res[2 * RT];
                    q5k_rows_dot<2 * RT>(w, base, in, BPR, res);
                    simd<float, 8> g = 0.0f, uu = 0.0f;
#pragma unroll
                    for (int ii = 0; ii < RT; ++ii) {
                        g[ii] = res[ii];
                        uu[ii] = res[RT + ii];
                    }
                    simd<float, 8> o = swiglu<8>(g, uu);
#pragma unroll 1
                    for (int j = 0; j < TOPK; ++j) {
                        if (!((ent >> j) & 1u)) continue;
#pragma unroll
                        for (int ii = 0; ii < RT; ++ii) a.act[((size_t)t * TOPK + j) * FFN + i0 + ii] = o[ii];
                    }
                }
            } else {
                const int base = (tid - n_routed) * EPT;
                simd<float, EPT> g = block_load<float, EPT>(a.sh_gate + base);
                simd<float, EPT> u = block_load<float, EPT>(a.sh_up + base);
                block_store<float, EPT>(a.sh_act + base, swiglu<EPT>(g, u));
            }
        });
    });
}

static bool shuffle_enabled() {
    // esimd_moe_batched.cpp laiath_q5k_shuffle_enabled: the pre-shuffled qh layout is not supported here.
    const char* s = std::getenv("LAIATH_Q5K_SHUFFLE");
    return s && (*s == '1' || *s == 'y' || *s == 'Y' || *s == 't' || *s == 'T');
}

template <class F>
static int guarded(const char* name, F&& f) {
    try {
        return f();
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] %s error: %s\n", name, e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] %s error: %s\n", name, e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] %s unknown foreign exception\n", name);
        return -3;
    }
}

static Q5 q5_of(const void* const* p) {
    return Q5{(const sycl::half*)p[0], (const sycl::half*)p[1], (const uint8_t*)p[2], (const uint8_t*)p[3],
              (const uint8_t*)p[4]};
}

} // namespace q4m_mtp_moe

// routed[15] = gate (d, dmin, scales, qh, qs), up (5), down (5): expert-major Q5_K SOA views;
// shared[15] = shared-expert gate, up, down (5 each): Q5_K SOA views. See the file comment for the rest.
extern "C" LAIATH_API int laiath_qwen4moe_mtp_moe_q5k(
    const void* const* routed, const void* const* shared, const float* router_w, const float* gate_inp_shexp,
    const float* x, float* out, int m, float* logits, int* idx, float* wgt, float* sh_gate, float* sh_up, float* sh_act,
    float* sh_scalar, float* act, uint32_t* ctr, int hidden, int ffn, int n_experts, int k) {
    using namespace q4m_mtp_moe;
    if (!routed || !shared || !router_w || !gate_inp_shexp || !x || !out || !logits || !idx || !wgt || !sh_gate ||
        !sh_up || !sh_act || !sh_scalar || !act || !ctr)
        return -4;
    if (hidden != HIDDEN || ffn != FFN || n_experts != NEXP || k != TOPK || m < 1 || m > R_MAX) return -4;
    for (int i = 0; i < 15; ++i)
        if (!routed[i] || !shared[i]) return -4;
    if (shuffle_enabled()) return -4;
    return guarded("qwen4moe_mtp_moe_q5k", [&]() -> int {
        auto& q = get_queue();
        if (m > M_MAX) {
            uint32_t* ub = U::buffer(q);
            if (!ub) return -1;
            L1Args a1{x, router_w, gate_inp_shexp, q5_of(shared), q5_of(shared + 5), logits, idx, wgt, sh_gate, sh_up,
                      sh_scalar, ctr};
            launch1_rt(q, a1, m, ub);
            L23Args a{x, q5_of(routed), q5_of(routed + 5), q5_of(routed + 10), q5_of(shared + 10), idx, wgt, sh_gate,
                      sh_up, sh_scalar, act, sh_act, out, m, 0u};
            launch2_rt(q, a, ub);
            launch3(q, a);
            return 0;
        }
        L1Args a1{x, router_w, gate_inp_shexp, q5_of(shared), q5_of(shared + 5), logits, idx, wgt, sh_gate, sh_up,
                  sh_scalar, ctr};
        switch (m) {
#define Q4M_MOE_CASE(MM) \
    case MM: launch1<MM>(q, a1); break;
            Q4M_MOE_CASE(1)
            Q4M_MOE_CASE(2)
            Q4M_MOE_CASE(3)
            Q4M_MOE_CASE(4)
            Q4M_MOE_CASE(5)
            Q4M_MOE_CASE(6)
            Q4M_MOE_CASE(7)
            Q4M_MOE_CASE(8)
#undef Q4M_MOE_CASE
        default: return -4;
        }
        L23Args a{x, q5_of(routed), q5_of(routed + 5), q5_of(routed + 10), q5_of(shared + 10), idx, wgt, sh_gate, sh_up,
                  sh_scalar, act, sh_act, out, m, 0u};
        launch2(q, a);
        launch3(q, a);
        return 0;
    });
}
