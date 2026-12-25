// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// moe_common_gguf.h — shared kernels and buffers for GGUF-quant MoE ULT
// ─────────────────────────────────────────────────────────────────────────────
// Supported formats (weights assumed pre-shuffled to SOA per the
// gemv-gguf-quant skill):
//   Q4_K: ql[E, R, K/2] u8 (nibble interleaved), scale[E, R, K/GS] fp16, min[E, R, K/GS] fp16
//   Q5_K: ql[E, R, K/2] u8,  qh[E, R, K/8] u8 pre-shuffled (1-bit planes stride-1 after shuffle),
//         scale[…] fp16, min[…] fp16
//   Q6_K: ql[E, R, K/2] u8,  qh[E, R, K/4] u8 pre-shuffled (2-bit fields stride-1),
//         scale[…] fp16    (NO min — Q6_K is symmetric in GGML)
//   Q8_0: qs[E, R, K] u8,    scale[E, R, K/GS] fp16  (no mins — symmetric about 0)
//
// dequant formulas (per element, matching GGML reference):
//   Q4_K:  w = scale[g] * nib      - min[g]                nib ∈ [0,15]
//   Q5_K:  w = scale[g] * (nib + (qh_bit << 4)) - min[g]   val ∈ [0,31]
//   Q6_K:  w = scale[g] * ((nib | (qh_2bit << 4)) - 32)    signed,  q ∈ [-32, 31]
//   Q8_0:  w = scale[g] * (int8_val)                       signed,  q ∈ [-128, 127]
//
// Q6_K correctness: the GGML reference (see ggml-quants.c dequantize_row_q6_K)
// stores the 6-bit value as UNSIGNED then subtracts 32 before multiplying by
// the per-group scale. There is no min term. Previous versions of this skill
// incorrectly treated Q6_K like Q4_K/Q5_K — fixed.
//
// oneDNN support matrix:
//   Q4_K / Q5_K  → have "min": oneDNN can't model. Convert kernel dequants to fp16,
//                  oneDNN runs fp16×fp16 GEMM.  (EXACT — correctness matches CPU ref.)
//   Q6_K         → ql(4b) | qh(2b) gives unsigned [0,63]; subtract 32 to get
//                  signed int8 [-32, 31]; oneDNN runs fp16 × s8 with K-grouped
//                  scale. (EXACT — no approximation, no dropped terms.)
//   Q8_0         → native s8 + K-grouped scale; no conversion. (EXACT.)
//   int4_gs128   → native u4 + K-grouped scale with zero_point=8 (GPTQ symmetric).
//   q40_gs32     → repack to interleaved u4, same oneDNN config as int4. The
//                  repack is a pure permutation (no arithmetic loss).

#pragma once
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace esimd_ns = sycl::ext::intel::esimd;
namespace xesimd   = sycl::ext::intel::experimental::esimd;
using fp16 = sycl::half;

// ── Dims ────────────────────────────────────────────────────────────────────
static constexpr int NUM_EXPERTS  = 256;
static constexpr int TOPK         = 8;
static constexpr int HIDDEN       = 2048;
static constexpr int INTERMEDIATE = 512;
static constexpr int GROUP_SIZE   = 32;
static constexpr int FUSED_IM     = 2 * INTERMEDIATE;
static constexpr int K_BLOCKS     = HIDDEN / GROUP_SIZE;        // 64
static constexpr int N_BLOCKS     = INTERMEDIATE / GROUP_SIZE;  // 16

enum class QFmt { Q4K, Q5K, Q6K, Q8_0 };

static inline const char* qfmt_name(QFmt f) {
    switch (f) { case QFmt::Q4K: return "Q4_K";
                 case QFmt::Q5K: return "Q5_K";
                 case QFmt::Q6K: return "Q6_K";
                 case QFmt::Q8_0: return "Q8_0"; }
    return "?";
}

// ── Utilities ───────────────────────────────────────────────────────────────
static inline double now_us() {
    using namespace std::chrono;
    return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count() * 1e-3;
}
template <typename T>
static inline T* usm_dev(sycl::queue& q, size_t n) {
    T* p = sycl::malloc_device<T>(n, q);
    if (!p) { fprintf(stderr, "malloc_device failed (n=%zu)\n", n); std::exit(1); }
    return p;
}

// ── Per-weight-tensor buffers ───────────────────────────────────────────────
struct QWeight {
    // Native GGUF-style storage (always present)
    uint8_t* ql    = nullptr;    // [E, R, K/2]  (Q4_K/Q5_K/Q6_K)
    uint8_t* qh    = nullptr;    // [E, R, K/8] for Q5_K, [E, R, K/4] for Q6_K
    uint8_t* qs    = nullptr;    // [E, R, K]   (Q8_0 only)
    fp16*    scale = nullptr;    // [E, R, K/GS]
    fp16*    scale_t = nullptr;  // [E, K/GS, R]  transposed for oneDNN
    fp16*    min_   = nullptr;   // [E, R, K/GS]  (Q4_K/Q5_K/Q6_K only — not used by oneDNN path)
    // Scratch for oneDNN path:
    //   Q4_K/Q5_K: fp16 dequantized weight buffer [E, R, K]
    //   Q6_K     : u8 "ql|qh<<4" buffer [E, R, K]  with 32-group scale (oneDNN)
    //   Q8_0     : unused (use qs directly)
    fp16*    scratch_fp16 = nullptr;
    uint8_t* scratch_u8   = nullptr;
    // Scratch scale for oneDNN:
    //   For fp16 path we don't need scratch scale (baked in).
    //   For Q6_K we can reuse scale_t.
    //   For Q8_0 we reuse scale_t.
    int R = 0, K = 0;
};

static void alloc_qweight(sycl::queue& q, QWeight& w, QFmt f, int R, int K) {
    w.R = R; w.K = K;
    const size_t n_scale = (size_t)NUM_EXPERTS * R * (K / GROUP_SIZE);
    const size_t n_scale_t = (size_t)NUM_EXPERTS * (K / GROUP_SIZE) * R;
    w.scale   = usm_dev<fp16>(q, n_scale);
    w.scale_t = usm_dev<fp16>(q, n_scale_t);
    switch (f) {
      case QFmt::Q4K:
        w.ql       = usm_dev<uint8_t>(q, (size_t)NUM_EXPERTS * R * (K/2));
        w.min_     = usm_dev<fp16>   (q, n_scale);
        w.scratch_fp16 = usm_dev<fp16>(q, (size_t)NUM_EXPERTS * R * K);
        break;
      case QFmt::Q5K:
        w.ql       = usm_dev<uint8_t>(q, (size_t)NUM_EXPERTS * R * (K/2));
        w.qh       = usm_dev<uint8_t>(q, (size_t)NUM_EXPERTS * R * (K/8));
        w.min_     = usm_dev<fp16>   (q, n_scale);
        w.scratch_fp16 = usm_dev<fp16>(q, (size_t)NUM_EXPERTS * R * K);
        break;
      case QFmt::Q6K:
        // Q6_K is symmetric in GGML — has scale but no min.
        // Scratch is s8 (int8, range [-32, 31]) after subtracting 32 from (ql|qh<<4).
        w.ql       = usm_dev<uint8_t>(q, (size_t)NUM_EXPERTS * R * (K/2));
        w.qh       = usm_dev<uint8_t>(q, (size_t)NUM_EXPERTS * R * (K/4));
        w.scratch_u8 = usm_dev<uint8_t>(q, (size_t)NUM_EXPERTS * R * K);  // re-used as s8 storage
        break;
      case QFmt::Q8_0:
        w.qs       = usm_dev<uint8_t>(q, (size_t)NUM_EXPERTS * R * K);
        break;
    }
}

static void free_qweight(sycl::queue& q, QWeight& w) {
    if (w.ql) sycl::free(w.ql, q);
    if (w.qh) sycl::free(w.qh, q);
    if (w.qs) sycl::free(w.qs, q);
    if (w.scale)   sycl::free(w.scale, q);
    if (w.scale_t) sycl::free(w.scale_t, q);
    if (w.min_)    sycl::free(w.min_, q);
    if (w.scratch_fp16) sycl::free(w.scratch_fp16, q);
    if (w.scratch_u8)   sycl::free(w.scratch_u8, q);
    w = {};
}

// ── MoE overall buffers ─────────────────────────────────────────────────────
struct MoeData {
    fp16*    input;
    fp16*    logits;
    QWeight  w13;    // R = FUSED_IM, K = HIDDEN
    QWeight  w2;     // R = HIDDEN,   K = INTERMEDIATE
    fp16*    output;
    float*   topk_weights;
    int*     topk_ids;
    int*     expert_offsets;
    int*     expert_tokens;
    int*     seq_to_token;
    fp16*    expert_states;
    fp16*    gate_buf;
    fp16*    intermediate;
    fp16*    down_out;
    int M;
};

static void alloc_all(sycl::queue& q, MoeData& d, int M_max, QFmt f) {
    d.M = M_max;
    d.input         = usm_dev<fp16>(q, (size_t)M_max * HIDDEN);
    d.logits        = usm_dev<fp16>(q, (size_t)M_max * NUM_EXPERTS);
    alloc_qweight(q, d.w13, f, FUSED_IM, HIDDEN);
    alloc_qweight(q, d.w2 , f, HIDDEN,   INTERMEDIATE);
    d.output        = usm_dev<fp16>(q, (size_t)M_max * HIDDEN);
    d.topk_weights  = usm_dev<float>(q, (size_t)M_max * TOPK);
    d.topk_ids      = usm_dev<int>  (q, (size_t)M_max * TOPK);
    d.expert_offsets= usm_dev<int>  (q, NUM_EXPERTS + 1);
    d.expert_tokens = usm_dev<int>  (q, (size_t)M_max * TOPK);
    d.seq_to_token  = usm_dev<int>  (q, (size_t)M_max * TOPK);
    d.expert_states = usm_dev<fp16> (q, (size_t)M_max * TOPK * HIDDEN);
    d.gate_buf      = usm_dev<fp16> (q, (size_t)M_max * TOPK * FUSED_IM);
    d.intermediate  = usm_dev<fp16> (q, (size_t)M_max * TOPK * INTERMEDIATE);
    d.down_out      = usm_dev<fp16> (q, (size_t)M_max * TOPK * HIDDEN);
}
static void free_all(sycl::queue& q, MoeData& d) {
    sycl::free(d.input, q); sycl::free(d.logits, q);
    free_qweight(q, d.w13); free_qweight(q, d.w2);
    sycl::free(d.output, q);
    sycl::free(d.topk_weights, q); sycl::free(d.topk_ids, q);
    sycl::free(d.expert_offsets, q);
    sycl::free(d.expert_tokens, q); sycl::free(d.seq_to_token, q);
    sycl::free(d.expert_states, q); sycl::free(d.gate_buf, q);
    sycl::free(d.intermediate, q);  sycl::free(d.down_out, q);
}

// ── Random init ─────────────────────────────────────────────────────────────
// Q5_K and Q6_K qh are "pre-shuffled" — the layout on disk has bit-plane/field
// contiguity. For synthetic data we just fill randomly; correctness of dequant
// depends on GPU kernel extracting with the matching stride.
static void init_random(sycl::queue& q, MoeData& d, QFmt f, int M, uint32_t seed = 42) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> act(-0.05f, 0.05f);
    std::uniform_real_distribution<float> logit_d(-2.0f, 2.0f);
    std::uniform_real_distribution<float> scl(1.0f/1000.0f, 1.0f/100.0f);
    std::uniform_real_distribution<float> mind(-1.0f/1000.0f, 1.0f/1000.0f);

    std::vector<fp16> h_in((size_t)M * HIDDEN);
    for (auto& v : h_in) v = fp16(act(rng));
    q.memcpy(d.input, h_in.data(), h_in.size() * sizeof(fp16)).wait();

    std::vector<fp16> h_lg((size_t)M * NUM_EXPERTS);
    for (auto& v : h_lg) v = fp16(logit_d(rng));
    q.memcpy(d.logits, h_lg.data(), h_lg.size() * sizeof(fp16)).wait();

    auto fill_u8 = [&](uint8_t* dev, size_t n) {
        std::vector<uint8_t> h(n);
        for (auto& v : h) v = (uint8_t)(rng() & 0xFF);
        q.memcpy(dev, h.data(), n).wait();
    };
    auto fill_scale = [&](fp16* dev, size_t n) {
        std::vector<fp16> h(n);
        for (auto& v : h) v = fp16(scl(rng));
        q.memcpy(dev, h.data(), n * sizeof(fp16)).wait();
    };
    auto fill_min = [&](fp16* dev, size_t n) {
        std::vector<fp16> h(n);
        for (auto& v : h) v = fp16(mind(rng));
        q.memcpy(dev, h.data(), n * sizeof(fp16)).wait();
    };

    auto fill_weight = [&](QWeight& w) {
        const size_t n_scale = (size_t)NUM_EXPERTS * w.R * (w.K / GROUP_SIZE);
        // Non-transposed scale
        std::vector<fp16> h_s(n_scale);
        for (auto& v : h_s) v = fp16(scl(rng));
        q.memcpy(w.scale, h_s.data(), h_s.size() * sizeof(fp16)).wait();
        // Transposed scale: [E, K/GS, R]
        std::vector<fp16> h_st(n_scale);
        const int nblk = w.K / GROUP_SIZE;
        for (int e = 0; e < NUM_EXPERTS; e++)
            for (int r = 0; r < w.R; r++)
                for (int g = 0; g < nblk; g++) {
                    h_st[(size_t)e * nblk * w.R + (size_t)g * w.R + r] =
                        h_s [(size_t)e * w.R * nblk + (size_t)r * nblk + g];
                }
        q.memcpy(w.scale_t, h_st.data(), h_st.size() * sizeof(fp16)).wait();
        if (w.min_) fill_min(w.min_, n_scale);
        if (w.ql) fill_u8(w.ql, (size_t)NUM_EXPERTS * w.R * (w.K/2));
        if (w.qh) {
            size_t nqh = (f == QFmt::Q5K)
                ? (size_t)NUM_EXPERTS * w.R * (w.K/8)
                : (size_t)NUM_EXPERTS * w.R * (w.K/4);
            fill_u8(w.qh, nqh);
        }
        if (w.qs) fill_u8(w.qs, (size_t)NUM_EXPERTS * w.R * w.K);
    };
    fill_weight(d.w13);
    fill_weight(d.w2);
    (void)fill_scale;
}

// ── Routing / silu / scatter / gather (same as before) ──────────────────────
static inline sycl::event run_topk(sycl::queue& q, MoeData& d, int M) {
    constexpr int SG = 32;
    constexpr int PER = NUM_EXPERTS / SG;
    sycl::range<2> local(1, SG), global((size_t)M, SG);
    return q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::nd_range<2>(global, local),
            [=, lg=d.logits, tw=d.topk_weights, ti=d.topk_ids]
            (sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(SG)]] {
            const int tok = (int)it.get_group(0);
            const int lid = (int)it.get_local_id(1);
            sycl::sub_group sg = it.get_sub_group();
            float vals[PER]; int ids[PER];
            for (int p = 0; p < PER; p++) {
                ids[p]  = lid * PER + p;
                vals[p] = (float)lg[(size_t)tok * NUM_EXPERTS + ids[p]];
            }
            for (int k = 0; k < TOPK; k++) {
                float mv = -INFINITY; int mi = -1, mp = -1;
                for (int p = 0; p < PER; p++)
                    if (vals[p] > mv) { mv = vals[p]; mi = ids[p]; mp = p; }
                for (int off = SG / 2; off > 0; off >>= 1) {
                    float ov = sycl::permute_group_by_xor(sg, mv, off);
                    int   oi = sycl::permute_group_by_xor(sg, mi, off);
                    if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
                }
                if (mp >= 0 && ids[mp] == mi) vals[mp] = -INFINITY;
                if (lid == 0) {
                    tw[(size_t)tok * TOPK + k] = mv;
                    ti[(size_t)tok * TOPK + k] = mi;
                }
            }
            if (lid == 0) {
                float s = 0.f;
                for (int k = 0; k < TOPK; k++) {
                    float v = sycl::exp(tw[(size_t)tok * TOPK + k]);
                    tw[(size_t)tok * TOPK + k] = v;
                    s += v;
                }
                float inv = (s > 0.f) ? (1.f / s) : 0.f;
                for (int k = 0; k < TOPK; k++) tw[(size_t)tok * TOPK + k] *= inv;
            }
        });
    });
}
static void build_routing_host(sycl::queue& q, MoeData& d, int M) {
    std::vector<int> h_ids((size_t)M * TOPK);
    q.memcpy(h_ids.data(), d.topk_ids, h_ids.size() * sizeof(int)).wait();
    std::vector<int> cnt(NUM_EXPERTS, 0);
    for (int v : h_ids) if (v >= 0 && v < NUM_EXPERTS) cnt[v]++;
    std::vector<int> off(NUM_EXPERTS + 1, 0);
    for (int e = 0; e < NUM_EXPERTS; e++) off[e+1] = off[e] + cnt[e];
    int total_seq = off[NUM_EXPERTS];
    std::vector<int> cursor(NUM_EXPERTS, 0);
    std::vector<int> etok(total_seq, 0);
    std::vector<int> s2t((size_t)M * TOPK, 0);
    for (int m = 0; m < M; m++)
        for (int k = 0; k < TOPK; k++) {
            int e = h_ids[(size_t)m * TOPK + k];
            int pos = off[e] + cursor[e]++;
            etok[pos] = m;
            s2t[(size_t)m * TOPK + k] = pos;
        }
    q.memcpy(d.expert_offsets, off.data(), off.size() * sizeof(int)).wait();
    q.memcpy(d.expert_tokens,  etok.data(), etok.size() * sizeof(int)).wait();
    q.memcpy(d.seq_to_token,   s2t.data(),  s2t.size() * sizeof(int)).wait();
}
static inline sycl::event run_scatter(sycl::queue& q, MoeData& d, int M) {
    const int total_seq = M * TOPK;
    const int h_words = HIDDEN * (int)sizeof(fp16) / (int)sizeof(int32_t);
    return q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::range<1>(total_seq),
            [=, in=d.input, et=d.expert_tokens, es=d.expert_states]
            (sycl::id<1> id) SYCL_ESIMD_KERNEL {
            const int idx = (int)id[0];
            int tok = et[idx];
            const auto* src = reinterpret_cast<const int32_t*>(in + (size_t)tok * HIDDEN);
            auto* dst = reinterpret_cast<int32_t*>(es + (size_t)idx * HIDDEN);
            for (int h = 0; h < h_words; h += 32) {
                esimd_ns::simd<int32_t, 32> v = esimd_ns::block_load<int32_t, 32>(src + h);
                esimd_ns::block_store<int32_t, 32>(dst + h, v);
            }
        });
    });
}
static inline sycl::event run_silu_mul(sycl::queue& q, MoeData& d, int M) {
    const int total_seq = M * TOPK;
    return q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::range<2>(total_seq, INTERMEDIATE / 32),
            [=, gb=d.gate_buf, out=d.intermediate](sycl::id<2> id) SYCL_ESIMD_KERNEL {
            const int row = (int)id[0];
            const int col = (int)id[1] * 32;
            esimd_ns::simd<fp16, 32> g = esimd_ns::block_load<fp16, 32>(
                gb + (size_t)row * FUSED_IM + col);
            esimd_ns::simd<fp16, 32> u = esimd_ns::block_load<fp16, 32>(
                gb + (size_t)row * FUSED_IM + INTERMEDIATE + col);
            esimd_ns::simd<float, 32> gf = esimd_ns::convert<float>(g);
            esimd_ns::simd<float, 32> uf = esimd_ns::convert<float>(u);
            esimd_ns::simd<float, 32> silu = gf / (1.f + esimd_ns::exp(-gf));
            esimd_ns::block_store<fp16, 32>(out + (size_t)row * INTERMEDIATE + col,
                esimd_ns::convert<fp16>(silu * uf));
        });
    });
}
static inline sycl::event run_gather(sycl::queue& q, MoeData& d, int M) {
    constexpr int SW = 32;
    return q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::range<1>(M),
            [=, out=d.output, dout=d.down_out, tw=d.topk_weights, s2t=d.seq_to_token]
            (sycl::id<1> id) SYCL_ESIMD_KERNEL {
            const int tok = (int)id[0];
            for (int h = 0; h < HIDDEN; h += SW) {
                esimd_ns::simd<float, SW> acc(0.f);
                #pragma unroll
                for (int s = 0; s < TOPK; s++) {
                    float w = tw[(size_t)tok * TOPK + s];
                    int pi  = s2t[(size_t)tok * TOPK + s];
                    acc += w * esimd_ns::convert<float>(
                        esimd_ns::block_load<fp16, SW>(dout + (size_t)pi * HIDDEN + h));
                }
                esimd_ns::block_store<fp16, SW>(out + (size_t)tok * HIDDEN + h,
                    esimd_ns::convert<fp16>(acc));
            }
        });
    });
}

// ─── Dequant convert kernels ───────────────────────────────────────────────
// Produce fp16 [E_sub_rows × K] scratch for Q4_K / Q5_K (needed because oneDNN
// can't model min).
// Per user spec: fused, SIMD, one kernel per tensor. Kernel receives ql/qh/qs,
// scale, min pointers and writes dequant into dst.

// Q4_K: process per row in 512-elem chunks (= 16 groups per thread).
// Fat tile minimises launch overhead (one thread = 256 B load + 1024 B store)
// and matches the Q5_K/Q6_K converter thread granularity.
static sycl::event convert_q4k_to_fp16(
    sycl::queue& q,
    const uint8_t* ql, const fp16* scale, const fp16* min_,
    fp16* dst, size_t total_rows, int K_dim)
{
    constexpr int VL = 512;
    const int chunks_per_row = K_dim / VL;
    const int nblk = K_dim / GROUP_SIZE;
    const size_t N_th = total_rows * (size_t)chunks_per_row;
    return q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::range<1>(N_th),
            [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
            using namespace esimd_ns;
            size_t tid = (size_t)id[0];
            size_t row = tid / chunks_per_row;
            size_t c0  = (tid % chunks_per_row) * VL;

            const uint8_t* qlp = ql + row * (K_dim/2) + c0/2;
            const fp16*    sp  = scale + row * nblk + c0/GROUP_SIZE;
            const fp16*    mp  = min_  + row * nblk + c0/GROUP_SIZE;
            fp16*          dp  = dst   + row * K_dim + c0;

            // Load 256 B of ql (= 512 nibbles = 512 output elems)
            simd<uint8_t, VL/2> ql_data = block_load<uint8_t, VL/2>(qlp);
            simd<fp16, VL> w;
            #pragma unroll
            for (int c = 0; c < VL/2/64; c++) {
                auto p = ql_data.template select<64, 1>(c * 64);
                w.template select<64, 2>(c*128 + 0) = p & (uint8_t)0x0F;
                w.template select<64, 2>(c*128 + 1) = (p >> 4) & (uint8_t)0x0F;
            }
            simd<fp16, VL/GROUP_SIZE> sc = block_load<fp16, VL/GROUP_SIZE>(sp);
            simd<fp16, VL/GROUP_SIZE> mn = block_load<fp16, VL/GROUP_SIZE>(mp);
            #pragma unroll
            for (int g = 0; g < VL/GROUP_SIZE; g++) {
                fp16 scg = sc[g], mng = mn[g];
                w.template select<GROUP_SIZE, 1>(g*GROUP_SIZE) =
                    w.template select<GROUP_SIZE, 1>(g*GROUP_SIZE) * scg - mng;
            }
            block_store<fp16, VL>(dp, w);
        });
    });
}

// Q5_K: uses pre-shuffled qh — `qh[row*(K/8) + chunk*64 + 8g + p].bit[b] = orig[8b+g].bit[p]`
// i.e. after shuffle, the b-th bit-plane of 64 elements is a contiguous byte
// (we read it as 8 bytes and it tells us bit[b] for 64 elements stride-1).
// For simplicity we process in 512-elem chunks (matching the skill's VL=512)
// so that the shuffle granularity matches. Dequant to fp16.
static sycl::event convert_q5k_to_fp16(
    sycl::queue& q,
    const uint8_t* ql, const uint8_t* qh,
    const fp16* scale, const fp16* min_,
    fp16* dst, size_t total_rows, int K_dim)
{
    constexpr int VL = 512;
    const int chunks_per_row = K_dim / VL;
    const int nblk = K_dim / GROUP_SIZE;
    const size_t N_th = total_rows * (size_t)chunks_per_row;
    return q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::range<1>(N_th),
            [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
            using namespace esimd_ns;
            size_t tid = (size_t)id[0];
            size_t row = tid / chunks_per_row;
            size_t c0  = (tid % chunks_per_row) * VL;

            const uint8_t* qlp = ql + row * (K_dim/2) + c0/2;
            const uint8_t* qhp = qh + row * (K_dim/8) + c0/8;
            const fp16*    sp  = scale + row * nblk + c0/GROUP_SIZE;
            const fp16*    mp  = min_  + row * nblk + c0/GROUP_SIZE;
            fp16*          dp  = dst   + row * K_dim + c0;

            // ql: 256 B → 512 nibbles
            simd<uint8_t, VL/2> ql_data = block_load<uint8_t, VL/2>(qlp);
            simd<fp16, VL> w;
            #pragma unroll
            for (int c = 0; c < VL/2/64; c++) {
                auto p = ql_data.template select<64, 1>(c * 64);
                w.template select<64, 2>(c*128 + 0) = p & (uint8_t)0x0F;
                w.template select<64, 2>(c*128 + 1) = (p >> 4) & (uint8_t)0x0F;
            }
            // qh: 64 B → 8 bit planes × 64 contiguous elements
            simd<uint8_t, 64> qh_data = block_load<uint8_t, 64>(qhp);
            #pragma unroll
            for (int bit = 0; bit < 8; bit++) {
                simd<uint8_t, 64> bitext = (qh_data >> bit) & (uint8_t)1;
                simd<fp16, 64> bf = bitext;
                w.template select<64, 1>(bit * 64) += bf * (fp16)16.0f;
            }
            // dequant per 32-elem group
            simd<fp16, VL/GROUP_SIZE> sc = block_load<fp16, VL/GROUP_SIZE>(sp);
            simd<fp16, VL/GROUP_SIZE> mn = block_load<fp16, VL/GROUP_SIZE>(mp);
            #pragma unroll
            for (int g = 0; g < VL/GROUP_SIZE; g++) {
                fp16 scg = sc[g], mng = mn[g];
                w.template select<GROUP_SIZE, 1>(g*GROUP_SIZE) =
                    w.template select<GROUP_SIZE, 1>(g*GROUP_SIZE) * scg - mng;
            }
            block_store<fp16, VL>(dp, w);
        });
    });
}

// Q6_K → fp16 dequant (EXACT, matches GGML).  No min term.
//   reconstructed unsigned uval = ql_nib | (qh_2bit << 4)  ∈ [0, 63]
//   signed          q          = uval - 32                 ∈ [-32, 31]
//   w                           = scale[g] * q              (group-wise)
//
// `min_` pointer is IGNORED (kept in signature for back-compat; caller should
// pass nullptr and stop allocating a min buffer for Q6_K).
static sycl::event convert_q6k_to_fp16(
    sycl::queue& q,
    const uint8_t* ql, const uint8_t* qh,
    const fp16* scale, const fp16* /*min_unused*/,
    fp16* dst, size_t total_rows, int K_dim)
{
    constexpr int VL = 512;
    const int chunks_per_row = K_dim / VL;
    const int nblk = K_dim / GROUP_SIZE;
    const size_t N_th = total_rows * (size_t)chunks_per_row;
    return q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::range<1>(N_th),
            [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
            using namespace esimd_ns;
            size_t tid = (size_t)id[0];
            size_t row = tid / chunks_per_row;
            size_t c0  = (tid % chunks_per_row) * VL;

            const uint8_t* qlp = ql + row * (K_dim/2) + c0/2;
            const uint8_t* qhp = qh + row * (K_dim/4) + c0/4;
            const fp16*    sp  = scale + row * nblk + c0/GROUP_SIZE;
            fp16*          dp  = dst   + row * K_dim + c0;

            // Assemble unsigned 0..63 first (same bit pattern as u8), then
            // reinterpret and subtract 32 at the s8 stage.
            simd<uint8_t, VL/2> ql_data = block_load<uint8_t, VL/2>(qlp);
            simd<uint8_t, VL> uw;
            #pragma unroll
            for (int c = 0; c < VL/2/64; c++) {
                auto p = ql_data.template select<64, 1>(c * 64);
                uw.template select<64, 2>(c*128 + 0) = p & (uint8_t)0x0F;
                uw.template select<64, 2>(c*128 + 1) = (p >> 4) & (uint8_t)0x0F;
            }
            simd<uint8_t, 128> qh_data = block_load<uint8_t, 128>(qhp);
            #pragma unroll
            for (int p2 = 0; p2 < 4; p2++) {
                simd<uint8_t, 128> ext = (qh_data >> (2*p2)) & (uint8_t)3;
                uw.template select<128, 1>(p2 * 128) += ext << (uint8_t)4;
            }
            // Signed q = uw - 32 ∈ [-32, 31].  Reinterpret u8→s8 through a
            // named lvalue (ESIMD bit_cast_view needs lvalue).
            auto uw_as_s8 = uw.template bit_cast_view<int8_t>();
            simd<int8_t, VL> sq = uw_as_s8 - (int8_t)32;
            simd<fp16, VL> w = sq;   // int8 → fp16
            simd<fp16, VL/GROUP_SIZE> sc = block_load<fp16, VL/GROUP_SIZE>(sp);
            #pragma unroll
            for (int g = 0; g < VL/GROUP_SIZE; g++) {
                fp16 scg = sc[g];
                w.template select<GROUP_SIZE, 1>(g*GROUP_SIZE) =
                    w.template select<GROUP_SIZE, 1>(g*GROUP_SIZE) * scg;
            }
            block_store<fp16, VL>(dp, w);
        });
    });
}

// Q6_K → s8: combine ql+qh into unsigned [0,63], subtract 32 → int8 [-32, 31].
// oneDNN consumes this as s8 + K-grouped fp16 scale. This is the EXACT GGML
// Q6_K formula — no approximation, no dropped terms. (The old name was
// convert_q6k_to_u8 when we incorrectly treated Q6_K like Q4_K/Q5_K; renamed
// and fixed.)
static sycl::event convert_q6k_to_s8(
    sycl::queue& q,
    const uint8_t* ql, const uint8_t* qh,
    int8_t* dst, size_t total_rows, int K_dim)
{
    constexpr int VL = 512;
    const int chunks_per_row = K_dim / VL;
    const size_t N_th = total_rows * (size_t)chunks_per_row;
    return q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::range<1>(N_th),
            [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
            using namespace esimd_ns;
            size_t tid = (size_t)id[0];
            size_t row = tid / chunks_per_row;
            size_t c0  = (tid % chunks_per_row) * VL;
            const uint8_t* qlp = ql + row * (K_dim/2) + c0/2;
            const uint8_t* qhp = qh + row * (K_dim/4) + c0/4;
            int8_t*        dp  = dst + row * K_dim + c0;

            simd<uint8_t, VL/2> ql_data = block_load<uint8_t, VL/2>(qlp);
            simd<uint8_t, VL> w;  // unsigned 0..63 before subtract
            #pragma unroll
            for (int c = 0; c < VL/2/64; c++) {
                auto p = ql_data.template select<64, 1>(c * 64);
                w.template select<64, 2>(c*128 + 0) = p & (uint8_t)0x0F;
                w.template select<64, 2>(c*128 + 1) = (p >> 4) & (uint8_t)0x0F;
            }
            simd<uint8_t, 128> qh_data = block_load<uint8_t, 128>(qhp);
            #pragma unroll
            for (int p2 = 0; p2 < 4; p2++) {
                simd<uint8_t, 128> ext = (qh_data >> (2*p2)) & (uint8_t)3;
                w.template select<128, 1>(p2 * 128) += ext << (uint8_t)4;
            }
            // Subtract 32 to make it signed int8 [-32, 31].
            auto w_as_s8 = w.template bit_cast_view<int8_t>();
            simd<int8_t, VL> s = w_as_s8 - (int8_t)32;
            block_store<int8_t, VL>(dp, s);
        });
    });
}

// Backwards-compat wrapper (old name mapped to new semantics).
static inline sycl::event convert_q6k_to_u8(sycl::queue& q,
    const uint8_t* ql, const uint8_t* qh,
    uint8_t* dst, size_t total_rows, int K_dim)
{
    return convert_q6k_to_s8(q, ql, qh, reinterpret_cast<int8_t*>(dst),
                              total_rows, K_dim);
}

// ── Host snapshot + CPU reference (all 4 formats) ───────────────────────────
struct HostSnap {
    std::vector<fp16>    input;
    std::vector<fp16>    logits;
    // Per-weight-tensor raw data
    std::vector<uint8_t> w13_ql, w13_qh, w13_qs;
    std::vector<fp16>    w13_scale, w13_min;
    std::vector<uint8_t> w2_ql,  w2_qh,  w2_qs;
    std::vector<fp16>    w2_scale,  w2_min;
};

static void snapshot(sycl::queue& q, const MoeData& d, QFmt f, int M, HostSnap& h) {
    h.input.resize ((size_t)M * HIDDEN);
    h.logits.resize((size_t)M * NUM_EXPERTS);
    q.memcpy(h.input.data(),  d.input,  h.input.size()  * sizeof(fp16));
    q.memcpy(h.logits.data(), d.logits, h.logits.size() * sizeof(fp16));

    auto dump = [&](const QWeight& w, std::vector<uint8_t>& ql, std::vector<uint8_t>& qh,
                    std::vector<uint8_t>& qs, std::vector<fp16>& sc, std::vector<fp16>& mn) {
        const size_t n_scale = (size_t)NUM_EXPERTS * w.R * (w.K / GROUP_SIZE);
        sc.resize(n_scale); q.memcpy(sc.data(), w.scale, n_scale * sizeof(fp16));
        if (w.min_) { mn.resize(n_scale); q.memcpy(mn.data(), w.min_, n_scale * sizeof(fp16)); }
        if (w.ql) { ql.resize((size_t)NUM_EXPERTS * w.R * (w.K/2));
                    q.memcpy(ql.data(), w.ql, ql.size()); }
        if (w.qh) {
            size_t sz = (f == QFmt::Q5K)
                ? (size_t)NUM_EXPERTS * w.R * (w.K/8)
                : (size_t)NUM_EXPERTS * w.R * (w.K/4);
            qh.resize(sz); q.memcpy(qh.data(), w.qh, sz);
        }
        if (w.qs) { qs.resize((size_t)NUM_EXPERTS * w.R * w.K);
                    q.memcpy(qs.data(), w.qs, qs.size()); }
    };
    dump(d.w13, h.w13_ql, h.w13_qh, h.w13_qs, h.w13_scale, h.w13_min);
    dump(d.w2,  h.w2_ql,  h.w2_qh,  h.w2_qs,  h.w2_scale,  h.w2_min);
    q.wait();
}

// Dequant a single weight element using the format's native layout (SOA
// pre-packed per gemv-gguf-quant skill). Used by CPU reference — must match
// what the GPU kernel reconstructs.
static inline float deq_weight(QFmt f,
    const uint8_t* ql, const uint8_t* qh, const uint8_t* qs,
    const fp16* scale, const fp16* min_,
    int row, int k, int R, int K)
{
    int g = k / GROUP_SIZE;
    float sc = scale ? (float)scale[row * (K/GROUP_SIZE) + g] : 1.0f;
    float mn = min_  ? (float)min_ [row * (K/GROUP_SIZE) + g] : 0.0f;
    float uval = 0;
    int byte_idx;
    switch (f) {
      case QFmt::Q4K: {
        byte_idx = k / 2;
        uint8_t b = ql[row * (K/2) + byte_idx];
        uval = (k & 1) ? ((b >> 4) & 0xF) : (b & 0xF);
        return sc * uval - mn;
      }
      case QFmt::Q5K: {
        // Reconstruct pre-shuffled qh: within each 512-element super-chunk,
        //   bit-plane b covers elements [64b .. 64b+63] stride-1
        //   i.e. element idx inside chunk = c = 0..511 → bit b= c/64, pos p = c%64
        //   qh_data is per chunk a 64-byte buffer; after shuffle, byte j (j=0..63)
        //   holds bit[b] for element (64b + j) (within chunk).
        //   So bit[b] for element c: byte = qh_chunk[c%64], bit b = (byte>>b)&1
        // With chunk size = 512, chunk_id = k/512, c = k%512, b = c/64, pos = c%64
        byte_idx = k / 2;
        uint8_t bql = ql[row * (K/2) + byte_idx];
        uint8_t nib = (k & 1) ? ((bql >> 4) & 0xF) : (bql & 0xF);
        int chunk = k / 512;
        int c = k - chunk * 512;
        int b = c / 64, p = c % 64;
        uint8_t qh_byte = qh[row * (K/8) + chunk * 64 + p];
        int bit = (qh_byte >> b) & 1;
        uval = nib | (bit << 4);
        return sc * uval - mn;
      }
      case QFmt::Q6K: {
        // GGML Q6_K: value is SIGNED, no min.  q = (ql|qh<<4) - 32, range [-32, 31]
        // w = d * sc[sub] * q      (see ggml-quants.c dequantize_row_q6_K)
        byte_idx = k / 2;
        uint8_t bql = ql[row * (K/2) + byte_idx];
        uint8_t nib = (k & 1) ? ((bql >> 4) & 0xF) : (bql & 0xF);
        int chunk = k / 512;
        int c = k - chunk * 512;
        int p2 = c / 128, j = c % 128;
        uint8_t qh_byte = qh[row * (K/4) + chunk * 128 + j];
        int two_bit = (qh_byte >> (2*p2)) & 3;
        int signed_q = (int)(nib | (two_bit << 4)) - 32;    // [-32, 31]
        return sc * (float)signed_q;
      }
      case QFmt::Q8_0: {
        int8_t sv = (int8_t)qs[row * K + k];
        return sc * (float)sv;
      }
    }
    return 0;
}

static void cpu_moe_reference(const HostSnap& h, QFmt f, int tok_idx,
                              std::vector<float>& out)
{
    std::vector<std::pair<float, int>> scored(NUM_EXPERTS);
    for (int e = 0; e < NUM_EXPERTS; e++)
        scored[e] = { (float)h.logits[(size_t)tok_idx * NUM_EXPERTS + e], e };
    std::partial_sort(scored.begin(), scored.begin() + TOPK, scored.end(),
        [](auto& a, auto& b) {
            return a.first > b.first || (a.first == b.first && a.second < b.second);
        });
    float w[TOPK]; int eids[TOPK]; float sum = 0.f;
    for (int k = 0; k < TOPK; k++) {
        w[k]    = std::exp(scored[k].first);
        eids[k] = scored[k].second;
        sum    += w[k];
    }
    for (int k = 0; k < TOPK; k++) w[k] /= sum;

    out.assign(HIDDEN, 0.f);
    std::vector<float> gu(FUSED_IM), inter(INTERMEDIATE), down(HIDDEN);
    for (int k = 0; k < TOPK; k++) {
        int e = eids[k];
        auto deq13 = [&](int r, int kk) {
            const uint8_t* ql = h.w13_ql.empty()? nullptr :
                h.w13_ql.data() + (size_t)e * FUSED_IM * (HIDDEN/2);
            const uint8_t* qh = (f==QFmt::Q5K)
                ? (h.w13_qh.data() + (size_t)e * FUSED_IM * (HIDDEN/8))
                : (f==QFmt::Q6K ? (h.w13_qh.data() + (size_t)e * FUSED_IM * (HIDDEN/4)) : nullptr);
            const uint8_t* qs = h.w13_qs.empty() ? nullptr :
                h.w13_qs.data() + (size_t)e * FUSED_IM * HIDDEN;
            const fp16* sc = h.w13_scale.data() + (size_t)e * FUSED_IM * K_BLOCKS;
            const fp16* mn = h.w13_min.empty()  ? nullptr :
                h.w13_min.data() + (size_t)e * FUSED_IM * K_BLOCKS;
            return deq_weight(f, ql, qh, qs, sc, mn, r, kk, FUSED_IM, HIDDEN);
        };
        auto deq2 = [&](int r, int nn) {
            const uint8_t* ql = h.w2_ql.empty() ? nullptr :
                h.w2_ql.data() + (size_t)e * HIDDEN * (INTERMEDIATE/2);
            const uint8_t* qh = (f==QFmt::Q5K)
                ? (h.w2_qh.data() + (size_t)e * HIDDEN * (INTERMEDIATE/8))
                : (f==QFmt::Q6K ? (h.w2_qh.data() + (size_t)e * HIDDEN * (INTERMEDIATE/4)) : nullptr);
            const uint8_t* qs = h.w2_qs.empty() ? nullptr :
                h.w2_qs.data() + (size_t)e * HIDDEN * INTERMEDIATE;
            const fp16* sc = h.w2_scale.data() + (size_t)e * HIDDEN * N_BLOCKS;
            const fp16* mn = h.w2_min.empty()  ? nullptr :
                h.w2_min.data() + (size_t)e * HIDDEN * N_BLOCKS;
            return deq_weight(f, ql, qh, qs, sc, mn, r, nn, HIDDEN, INTERMEDIATE);
        };
        for (int r = 0; r < FUSED_IM; r++) {
            float acc = 0.f;
            for (int kk = 0; kk < HIDDEN; kk++)
                acc += deq13(r, kk) * (float)h.input[(size_t)tok_idx * HIDDEN + kk];
            gu[r] = acc;
        }
        for (int n = 0; n < INTERMEDIATE; n++) {
            float gv = gu[n], uv = gu[INTERMEDIATE + n];
            inter[n] = (gv / (1.f + std::exp(-gv))) * uv;
        }
        for (int r = 0; r < HIDDEN; r++) {
            float acc = 0.f;
            for (int nn = 0; nn < INTERMEDIATE; nn++)
                acc += deq2(r, nn) * inter[nn];
            down[r] = acc;
        }
        for (int hh = 0; hh < HIDDEN; hh++) out[hh] += w[k] * down[hh];
    }
}

// ── Perf row ─────────────────────────────────────────────────────────────────
struct StageTiming {
    double topk_us=0, scat_us=0, conv_us=0, gu_us=0, silu_us=0, dn_us=0, gath_us=0, total_us=0;
    int M, total_seq;
};
static void print_row(const char* label, const StageTiming& t) {
    double f_tot = 2.0 * t.total_seq * HIDDEN * FUSED_IM
                 + 2.0 * t.total_seq * INTERMEDIATE * HIDDEN;
    double tflops = (t.total_us > 0) ? (f_tot / t.total_us / 1e6) : 0;
    double tot_ms = t.total_us / 1000.0;
    printf("  %-14s M=%-5d | %8.3f ms | %6.2f TFLOPS | topk %.1f scat %.1f conv %.1f gu %.1f silu %.1f dn %.1f gath %.1f us\n",
           label, t.M, tot_ms, tflops,
           t.topk_us, t.scat_us, t.conv_us, t.gu_us, t.silu_us, t.dn_us, t.gath_us);
}
