// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// moe_common.h — shared MoE kernels/utilities for W4A16 (GS=128, fp16 scale+activation)
// Used by both moe_onednn_ggemv_ult.cpp and moe_xetla_ult.cpp so that routing,
// scatter, silu, gather, and CPU reference are identical — only the GEMM path differs.
//
// Model shape (fixed for this ULT):
//   E = 256  experts
//   topk = 8
//   K = 2048  (hidden)
//   N = 512   (intermediate)
//   GS = 128  (quant group along K or N)
//
// Weight layout (symmetric INT4, no zero point — matches vLLM GPTQ convention):
//   w13 (up+gate): [E, 2*N, K/2]   uint8   (2 u4 values per byte, lo-nibble first)
//   w13_scale   :  [E, 2*N, K/GS]  fp16
//   w2  (down)  :  [E, K, N/2]     uint8
//   w2_scale    :  [E, K, N/GS]    fp16
// INT4 dequant: v = ((u4 & 0x0F) - 8) * scale_group
//
// oneDNN variant expects "transposed" scale:
//   w13_scale_t : [E, K/GS, 2*N]   fp16
//   w2_scale_t  : [E, N/GS, K]     fp16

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
#include <numeric>
#include <random>
#include <vector>

namespace esimd_ns = sycl::ext::intel::esimd;
namespace xesimd   = sycl::ext::intel::experimental::esimd;
using fp16 = sycl::half;

// ─── Fixed dims ─────────────────────────────────────────────────────────────
static constexpr int NUM_EXPERTS   = 256;
static constexpr int TOPK          = 8;
static constexpr int HIDDEN        = 2048;   // K
static constexpr int INTERMEDIATE  = 512;    // N
static constexpr int GROUP_SIZE    = 128;    // quant group
static constexpr int FUSED_IM      = 2 * INTERMEDIATE;   // 1024 (up+gate)
static constexpr int K_BLOCKS      = HIDDEN / GROUP_SIZE;       // 16
static constexpr int N_BLOCKS      = INTERMEDIATE / GROUP_SIZE; // 4

// ─── tiny helpers ───────────────────────────────────────────────────────────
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

// ─── Random init ────────────────────────────────────────────────────────────
struct MoeTestData {
    // Device pointers (all USM device-side unless marked _h)
    fp16*    input;          // [M, K]          activation
    fp16*    logits;         // [M, E]          router logits (fp16)
    uint8_t* w13;            // [E, 2*N, K/2]   up+gate packed int4
    fp16*    w13_scale;      // [E, 2*N, K/GS]  non-transposed
    fp16*    w13_scale_t;    // [E, K/GS, 2*N]  transposed (oneDNN)
    uint8_t* w2;             // [E, K, N/2]     down packed int4
    fp16*    w2_scale;       // [E, K, N/GS]    non-transposed
    fp16*    w2_scale_t;     // [E, N/GS, K]    transposed (oneDNN)
    fp16*    output;         // [M, K]          final output

    // Routing scratch (device)
    float*   topk_weights;   // [M, topk]  (float for accumulation stability)
    int*     topk_ids;       // [M, topk]
    int*     expert_offsets; // [E+1]  prefix sums (device)
    int*     expert_tokens;  // [M*topk]  token id for each seq slot
    int*     seq_to_token;   // [M*topk]  position in sorted order
    fp16*    expert_states;  // [M*topk, K]  scattered activation
    fp16*    gate_buf;       // [M*topk, 2*N] up+gate output
    fp16*    intermediate;   // [M*topk, N]   silu*mul output
    fp16*    down_out;       // [M*topk, K]   per-slot output (before gather)

    int M;   // current token count
};

static void alloc_all(sycl::queue& q, MoeTestData& d, int M_max) {
    d.M = M_max;
    d.input         = usm_dev<fp16>   (q, (size_t)M_max * HIDDEN);
    d.logits        = usm_dev<fp16>   (q, (size_t)M_max * NUM_EXPERTS);
    d.w13           = usm_dev<uint8_t>(q, (size_t)NUM_EXPERTS * FUSED_IM * (HIDDEN / 2));
    d.w13_scale     = usm_dev<fp16>   (q, (size_t)NUM_EXPERTS * FUSED_IM * K_BLOCKS);
    d.w13_scale_t   = usm_dev<fp16>   (q, (size_t)NUM_EXPERTS * K_BLOCKS * FUSED_IM);
    d.w2            = usm_dev<uint8_t>(q, (size_t)NUM_EXPERTS * HIDDEN * (INTERMEDIATE / 2));
    d.w2_scale      = usm_dev<fp16>   (q, (size_t)NUM_EXPERTS * HIDDEN * N_BLOCKS);
    d.w2_scale_t    = usm_dev<fp16>   (q, (size_t)NUM_EXPERTS * N_BLOCKS * HIDDEN);
    d.output        = usm_dev<fp16>   (q, (size_t)M_max * HIDDEN);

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

static void free_all(sycl::queue& q, MoeTestData& d) {
    sycl::free(d.input, q);         sycl::free(d.logits, q);
    sycl::free(d.w13, q);           sycl::free(d.w13_scale, q);
    sycl::free(d.w13_scale_t, q);
    sycl::free(d.w2, q);            sycl::free(d.w2_scale, q);
    sycl::free(d.w2_scale_t, q);
    sycl::free(d.output, q);
    sycl::free(d.topk_weights, q);  sycl::free(d.topk_ids, q);
    sycl::free(d.expert_offsets, q);sycl::free(d.expert_tokens, q);
    sycl::free(d.seq_to_token, q);
    sycl::free(d.expert_states, q); sycl::free(d.gate_buf, q);
    sycl::free(d.intermediate, q);  sycl::free(d.down_out, q);
}

static void init_random(sycl::queue& q, MoeTestData& d, int M, uint32_t seed = 42) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> act(-0.05f, 0.05f);
    std::uniform_real_distribution<float> logit_d(-2.0f, 2.0f);
    std::uniform_real_distribution<float> scl(1.0f / 1000.0f, 1.0f / 100.0f);

    // Activations
    std::vector<fp16> h_in((size_t)M * HIDDEN);
    for (auto& v : h_in) v = fp16(act(rng));
    q.memcpy(d.input, h_in.data(), h_in.size() * sizeof(fp16)).wait();

    // Logits
    std::vector<fp16> h_lg((size_t)M * NUM_EXPERTS);
    for (auto& v : h_lg) v = fp16(logit_d(rng));
    q.memcpy(d.logits, h_lg.data(), h_lg.size() * sizeof(fp16)).wait();

    // INT4 weights (small magnitudes near 0..15)
    auto fill_w = [&](uint8_t* dev, size_t n) {
        std::vector<uint8_t> h(n);
        std::uniform_int_distribution<int> nib(0, 15);
        for (auto& v : h) v = (uint8_t)(nib(rng) | (nib(rng) << 4));
        q.memcpy(dev, h.data(), n).wait();
    };
    fill_w(d.w13, (size_t)NUM_EXPERTS * FUSED_IM * (HIDDEN / 2));
    fill_w(d.w2,  (size_t)NUM_EXPERTS * HIDDEN * (INTERMEDIATE / 2));

    // Scales: non-transposed and transposed
    std::vector<fp16> h_s13((size_t)NUM_EXPERTS * FUSED_IM * K_BLOCKS);
    std::vector<fp16> h_s13t((size_t)NUM_EXPERTS * K_BLOCKS * FUSED_IM);
    for (int e = 0; e < NUM_EXPERTS; e++)
        for (int r = 0; r < FUSED_IM; r++)
            for (int g = 0; g < K_BLOCKS; g++) {
                fp16 v = fp16(scl(rng));
                h_s13 [(size_t)e * FUSED_IM * K_BLOCKS + r * K_BLOCKS + g] = v;
                h_s13t[(size_t)e * K_BLOCKS * FUSED_IM + g * FUSED_IM + r] = v;
            }
    q.memcpy(d.w13_scale,   h_s13 .data(), h_s13 .size() * sizeof(fp16)).wait();
    q.memcpy(d.w13_scale_t, h_s13t.data(), h_s13t.size() * sizeof(fp16)).wait();

    std::vector<fp16> h_s2 ((size_t)NUM_EXPERTS * HIDDEN * N_BLOCKS);
    std::vector<fp16> h_s2t((size_t)NUM_EXPERTS * N_BLOCKS * HIDDEN);
    for (int e = 0; e < NUM_EXPERTS; e++)
        for (int r = 0; r < HIDDEN; r++)
            for (int g = 0; g < N_BLOCKS; g++) {
                fp16 v = fp16(scl(rng));
                h_s2 [(size_t)e * HIDDEN * N_BLOCKS + r * N_BLOCKS + g] = v;
                h_s2t[(size_t)e * N_BLOCKS * HIDDEN + g * HIDDEN + r]   = v;
            }
    q.memcpy(d.w2_scale,   h_s2 .data(), h_s2 .size() * sizeof(fp16)).wait();
    q.memcpy(d.w2_scale_t, h_s2t.data(), h_s2t.size() * sizeof(fp16)).wait();
}

// ─── 1. TopK routing (plain, no sigmoid) ────────────────────────────────────
// One sub-group per token. E=256 → 32 lanes × 8 scores each. Iterative max+mask.
static inline sycl::event run_topk(sycl::queue& q, MoeTestData& d, int M) {
    constexpr int SG = 32;
    constexpr int PER = NUM_EXPERTS / SG;   // 8
    sycl::range<2> local(1, SG), global((size_t)M, SG);
    return q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::nd_range<2>(global, local),
            [=, logits=d.logits, topk_w=d.topk_weights, topk_i=d.topk_ids]
            (sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(SG)]] {
            const int tok = (int)it.get_group(0);
            const int lid = (int)it.get_local_id(1);
            sycl::sub_group sg = it.get_sub_group();

            float  vals[PER];
            int    ids[PER];
            for (int p = 0; p < PER; p++) {
                ids[p]  = lid * PER + p;
                vals[p] = (float)logits[(size_t)tok * NUM_EXPERTS + ids[p]];
            }
            for (int k = 0; k < TOPK; k++) {
                float mv = -INFINITY; int mi = -1, mp = -1;
                for (int p = 0; p < PER; p++)
                    if (vals[p] > mv) { mv = vals[p]; mi = ids[p]; mp = p; }
                // Sub-group max (value, id) with id-tiebreak (smaller id wins)
                for (int off = SG / 2; off > 0; off >>= 1) {
                    float ov = sycl::permute_group_by_xor(sg, mv, off);
                    int   oi = sycl::permute_group_by_xor(sg, mi, off);
                    if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
                }
                // Mask the chosen expert only on the lane that owns it
                if (mp >= 0 && ids[mp] == mi) vals[mp] = -INFINITY;
                if (lid == 0) {
                    topk_w[(size_t)tok * TOPK + k] = mv;
                    topk_i[(size_t)tok * TOPK + k] = mi;
                }
            }
            // Renormalize weights (softmax-over-topk).  Only lane 0 writes so
            // renormalization is done with a second pass on lane 0 using a
            // simple read/write sequence.
            if (lid == 0) {
                float s = 0.f;
                for (int k = 0; k < TOPK; k++) {
                    float v = sycl::exp(topk_w[(size_t)tok * TOPK + k]);
                    topk_w[(size_t)tok * TOPK + k] = v;
                    s += v;
                }
                float inv = (s > 0.f) ? (1.f / s) : 0.f;
                for (int k = 0; k < TOPK; k++)
                    topk_w[(size_t)tok * TOPK + k] *= inv;
            }
        });
    });
}

// ─── 2. Expert-offset build (host path for simplicity) ───────────────────────
// We compute expert_offsets, expert_tokens, seq_to_token on CPU. For a ULT this
// is simpler and not on the hot path; production should fuse on GPU.
static void build_routing_host(sycl::queue& q, MoeTestData& d, int M) {
    std::vector<int> h_ids((size_t)M * TOPK);
    q.memcpy(h_ids.data(), d.topk_ids, h_ids.size() * sizeof(int)).wait();

    std::vector<int> cnt(NUM_EXPERTS, 0);
    for (int v : h_ids) if (v >= 0 && v < NUM_EXPERTS) cnt[v]++;

    std::vector<int> off(NUM_EXPERTS + 1, 0);
    for (int e = 0; e < NUM_EXPERTS; e++) off[e + 1] = off[e] + cnt[e];
    const int total_seq = off[NUM_EXPERTS];  // should be M*TOPK

    std::vector<int> cursor(NUM_EXPERTS, 0);
    std::vector<int> etok(total_seq, 0);
    std::vector<int> s2t((size_t)M * TOPK, 0);
    for (int m = 0; m < M; m++) {
        for (int k = 0; k < TOPK; k++) {
            int e = h_ids[(size_t)m * TOPK + k];
            int pos = off[e] + cursor[e]++;
            etok[pos] = m;
            s2t[(size_t)m * TOPK + k] = pos;
        }
    }
    q.memcpy(d.expert_offsets, off.data(), off.size()  * sizeof(int)).wait();
    q.memcpy(d.expert_tokens,  etok.data(), etok.size()* sizeof(int)).wait();
    q.memcpy(d.seq_to_token,   s2t.data(),  s2t.size() * sizeof(int)).wait();
}

// ─── 3. Scatter: expert_states[idx, k] = input[expert_tokens[idx], k] ─────────
static inline sycl::event run_scatter(sycl::queue& q, MoeTestData& d, int M) {
    const int total_seq = M * TOPK;
    const int h_words = HIDDEN * (int)sizeof(fp16) / (int)sizeof(int32_t); // 1024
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

// ─── 4. Fused SiLU+Mul: gate_buf[M*TOPK, 2*N] → intermediate[M*TOPK, N] ──────
static inline sycl::event run_silu_mul(sycl::queue& q, MoeTestData& d, int M) {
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
            esimd_ns::block_store<fp16, 32>(
                out + (size_t)row * INTERMEDIATE + col,
                esimd_ns::convert<fp16>(silu * uf));
        });
    });
}

// ─── 5. Gather: output[tok, h] = Σ topk_w[tok,s] * down_out[seq_to_token[tok,s], h] ─
static inline sycl::event run_gather(sycl::queue& q, MoeTestData& d, int M) {
    constexpr int SW = 32;  // 64B/lane block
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
                        esimd_ns::block_load<fp16, SW>(
                            dout + (size_t)pi * HIDDEN + h));
                }
                esimd_ns::block_store<fp16, SW>(
                    out + (size_t)tok * HIDDEN + h,
                    esimd_ns::convert<fp16>(acc));
            }
        });
    });
}

// ─── CPU reference (single-token, for correctness spot-check) ───────────────
// Only invoked by a correctness pass; NOT on the hot path.
static inline float deq_int4(uint8_t packed, int pos_in_byte, float scale) {
    int nib = (pos_in_byte == 0) ? (packed & 0x0F) : ((packed >> 4) & 0x0F);
    return (nib - 8) * scale;
}

// (full CPU ref lives below — see cpu_moe_reference)

// ─── Snapshot device buffers to host (for CPU-ref correctness check) ────────
struct HostSnapshot {
    std::vector<fp16>    input;
    std::vector<fp16>    logits;
    std::vector<uint8_t> w13;
    std::vector<fp16>    w13_scale;
    std::vector<uint8_t> w2;
    std::vector<fp16>    w2_scale;
};

static void snapshot_host(sycl::queue& q, const MoeTestData& d, int M, HostSnapshot& h) {
    h.input    .resize((size_t)M * HIDDEN);
    h.logits   .resize((size_t)M * NUM_EXPERTS);
    h.w13      .resize((size_t)NUM_EXPERTS * FUSED_IM * (HIDDEN / 2));
    h.w13_scale.resize((size_t)NUM_EXPERTS * FUSED_IM * K_BLOCKS);
    h.w2       .resize((size_t)NUM_EXPERTS * HIDDEN * (INTERMEDIATE / 2));
    h.w2_scale .resize((size_t)NUM_EXPERTS * HIDDEN * N_BLOCKS);
    q.memcpy(h.input.data(),     d.input,     h.input.size()     * sizeof(fp16));
    q.memcpy(h.logits.data(),    d.logits,    h.logits.size()    * sizeof(fp16));
    q.memcpy(h.w13.data(),       d.w13,       h.w13.size());
    q.memcpy(h.w13_scale.data(), d.w13_scale, h.w13_scale.size() * sizeof(fp16));
    q.memcpy(h.w2.data(),        d.w2,        h.w2.size());
    q.memcpy(h.w2_scale.data(),  d.w2_scale,  h.w2_scale.size()  * sizeof(fp16));
    q.wait();
}

// Real CPU reference (returns float[HIDDEN] for a single token)
static void cpu_moe_reference(const HostSnapshot& h, int tok_idx,
                              std::vector<float>& out)
{
    // TopK (plain, same tiebreak as GPU: higher value, smaller id)
    std::vector<std::pair<float, int>> scored(NUM_EXPERTS);
    for (int e = 0; e < NUM_EXPERTS; e++)
        scored[e] = { (float)h.logits[(size_t)tok_idx * NUM_EXPERTS + e], e };
    std::partial_sort(scored.begin(), scored.begin() + TOPK, scored.end(),
        [](auto& a, auto& b) {
            return a.first > b.first || (a.first == b.first && a.second < b.second);
        });
    float w[TOPK]; int eids[TOPK];
    float sum = 0.f;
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
        for (int r = 0; r < FUSED_IM; r++) {
            float acc = 0.f;
            for (int kk = 0; kk < HIDDEN; kk++) {
                int g = kk / GROUP_SIZE;
                float sc = (float)h.w13_scale[(size_t)e * FUSED_IM * K_BLOCKS
                                               + r * K_BLOCKS + g];
                uint8_t packed = h.w13[(size_t)e * FUSED_IM * (HIDDEN / 2)
                                        + r * (HIDDEN / 2) + kk / 2];
                float w4 = deq_int4(packed, kk & 1, sc);
                acc += w4 * (float)h.input[(size_t)tok_idx * HIDDEN + kk];
            }
            gu[r] = acc;
        }
        for (int n = 0; n < INTERMEDIATE; n++) {
            float g = gu[n];
            float u = gu[INTERMEDIATE + n];
            inter[n] = (g / (1.f + std::exp(-g))) * u;
        }
        for (int r = 0; r < HIDDEN; r++) {
            float acc = 0.f;
            for (int nn = 0; nn < INTERMEDIATE; nn++) {
                int g = nn / GROUP_SIZE;
                float sc = (float)h.w2_scale[(size_t)e * HIDDEN * N_BLOCKS
                                              + r * N_BLOCKS + g];
                uint8_t packed = h.w2[(size_t)e * HIDDEN * (INTERMEDIATE / 2)
                                       + r * (INTERMEDIATE / 2) + nn / 2];
                float w4 = deq_int4(packed, nn & 1, sc);
                acc += w4 * inter[nn];
            }
            down[r] = acc;
        }
        for (int hh = 0; hh < HIDDEN; hh++) out[hh] += w[k] * down[hh];
    }
}

// ─── Perf bookkeeping ────────────────────────────────────────────────────────
struct StageTiming {
    double topk_us = 0, scatter_us = 0, gu_us = 0, silu_us = 0;
    double dn_us   = 0, gather_us = 0, total_us = 0;
    int M;
    int total_seq;  // M * TOPK
};

static void print_result_row(const char* label, const StageTiming& t) {
    const double total_m = (double)t.total_seq;
    // FLOPs per token-expert pair:
    //   up_gate: 2 * HIDDEN * FUSED_IM
    //   down   : 2 * INTERMEDIATE * HIDDEN
    double f_gu = 2.0 * total_m * HIDDEN * FUSED_IM;
    double f_dn = 2.0 * total_m * INTERMEDIATE * HIDDEN;
    double f_tot = f_gu + f_dn;

    // BW: for GGEMV-ish path we load weights once per (expert,tile); upper bound is
    // the full weight volume for experts that were active. Use a conservative total
    // = weight bytes + activation bytes + output bytes.
    double wb_gu = (double)NUM_EXPERTS * FUSED_IM      * (HIDDEN / 2);   // int4
    double wb_dn = (double)NUM_EXPERTS * HIDDEN        * (INTERMEDIATE / 2);
    double ab_gu = (double)total_m * HIDDEN * sizeof(fp16) + (double)total_m * FUSED_IM * sizeof(fp16);
    double ab_dn = (double)total_m * INTERMEDIATE * sizeof(fp16) + (double)total_m * HIDDEN * sizeof(fp16);
    double bytes_tot = wb_gu + wb_dn + ab_gu + ab_dn
                     + (double)t.M * HIDDEN * sizeof(fp16) * 2   // scatter+gather activations
                     + (double)t.M * NUM_EXPERTS * sizeof(fp16); // logits

    double tot_ms  = t.total_us / 1000.0;
    double tflops  = (t.total_us > 0) ? (f_tot / t.total_us / 1e6) : 0;
    double gbps    = (t.total_us > 0) ? (bytes_tot / t.total_us / 1e3) : 0;

    printf("  %-10s M=%-5d | total %7.3f ms | %5.2f TFLOPS | %6.1f GB/s | "
           "topk %.1f  scat %.1f  gu %.1f  silu %.1f  dn %.1f  gath %.1f us\n",
           label, t.M, tot_ms, tflops, gbps,
           t.topk_us, t.scatter_us, t.gu_us, t.silu_us, t.dn_us, t.gather_us);
}
