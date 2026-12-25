// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// moe_common_q40.h — shared kernels for Q4_0-style INT4 (group=32, fp16 scale)
//
// Q4_0 nibble layout (per 32-element group along K):
//   16 bytes per group. Byte k (k=0..15) holds:
//     low  nibble = w[group*32 + k]       (element k)
//     high nibble = w[group*32 + k + 16]  (element k+16)
//   Equivalently: "first half of the group = low-nibbles of the 16 bytes;
//                  second half of the group = high-nibbles of the 16 bytes".
//   dequant: val = (nibble - 8) * fp16_scale_of_group
//
// Interleaved nibble layout (what current / previous kernel + oneDNN u4 expect):
//   2 elements per byte, byte j has low=w[2j], high=w[2j+1]. Any group size.
//
// Shape:
//   E=256 experts, topk=8, K(hidden)=2048, N(intermediate)=512
//   GROUP_SIZE=32 → K_BLOCKS=64, N_BLOCKS=16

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

// ── Dims ────────────────────────────────────────────────────────────────────
static constexpr int NUM_EXPERTS   = 256;
static constexpr int TOPK          = 8;
static constexpr int HIDDEN        = 2048;
static constexpr int INTERMEDIATE  = 512;
static constexpr int GROUP_SIZE    = 32;           // <= Q4_0 group size
static constexpr int FUSED_IM      = 2 * INTERMEDIATE;   // 1024
static constexpr int K_BLOCKS      = HIDDEN / GROUP_SIZE;       // 64
static constexpr int N_BLOCKS      = INTERMEDIATE / GROUP_SIZE; // 16

// ── Helpers ─────────────────────────────────────────────────────────────────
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

struct MoeData {
    fp16*    input;
    fp16*    logits;
    // Q4_0 weights (original layout, used by GGEMV and XeTLA variant)
    uint8_t* w13_q40;        // [E, 2*N, K/2]  Q4_0 grouped low+high
    fp16*    w13_scale;      // [E, 2*N, K/GS]
    fp16*    w13_scale_t;    // [E, K/GS, 2*N]  (for oneDNN)
    uint8_t* w2_q40;         // [E, K, N/2]
    fp16*    w2_scale;       // [E, K, N/GS]
    fp16*    w2_scale_t;     // [E, N/GS, K]
    // Scratch: converted interleaved nibble layout for oneDNN (variant A only)
    uint8_t* w13_il;         // [E, 2*N, K/2]  interleaved
    uint8_t* w2_il;          // [E, K, N/2]    interleaved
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

static void alloc_all(sycl::queue& q, MoeData& d, int M_max, bool want_il) {
    d.M = M_max;
    d.input         = usm_dev<fp16>   (q, (size_t)M_max * HIDDEN);
    d.logits        = usm_dev<fp16>   (q, (size_t)M_max * NUM_EXPERTS);
    d.w13_q40       = usm_dev<uint8_t>(q, (size_t)NUM_EXPERTS * FUSED_IM * (HIDDEN / 2));
    d.w13_scale     = usm_dev<fp16>   (q, (size_t)NUM_EXPERTS * FUSED_IM * K_BLOCKS);
    d.w13_scale_t   = usm_dev<fp16>   (q, (size_t)NUM_EXPERTS * K_BLOCKS * FUSED_IM);
    d.w2_q40        = usm_dev<uint8_t>(q, (size_t)NUM_EXPERTS * HIDDEN * (INTERMEDIATE / 2));
    d.w2_scale      = usm_dev<fp16>   (q, (size_t)NUM_EXPERTS * HIDDEN * N_BLOCKS);
    d.w2_scale_t    = usm_dev<fp16>   (q, (size_t)NUM_EXPERTS * N_BLOCKS * HIDDEN);
    if (want_il) {
        d.w13_il = usm_dev<uint8_t>(q, (size_t)NUM_EXPERTS * FUSED_IM * (HIDDEN / 2));
        d.w2_il  = usm_dev<uint8_t>(q, (size_t)NUM_EXPERTS * HIDDEN * (INTERMEDIATE / 2));
    } else { d.w13_il = d.w2_il = nullptr; }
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
    sycl::free(d.w13_q40, q); sycl::free(d.w13_scale, q); sycl::free(d.w13_scale_t, q);
    sycl::free(d.w2_q40, q);  sycl::free(d.w2_scale, q);  sycl::free(d.w2_scale_t, q);
    if (d.w13_il) sycl::free(d.w13_il, q);
    if (d.w2_il)  sycl::free(d.w2_il, q);
    sycl::free(d.output, q);
    sycl::free(d.topk_weights, q); sycl::free(d.topk_ids, q);
    sycl::free(d.expert_offsets, q); sycl::free(d.expert_tokens, q); sycl::free(d.seq_to_token, q);
    sycl::free(d.expert_states, q); sycl::free(d.gate_buf, q);
    sycl::free(d.intermediate, q);  sycl::free(d.down_out, q);
}

// Q4_0 init: fill each 16-byte group with uniformly-random bytes (each byte
// encodes two 4-bit values by our definition). Scales small.
static void init_random(sycl::queue& q, MoeData& d, int M, uint32_t seed = 42) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> act(-0.05f, 0.05f);
    std::uniform_real_distribution<float> logit_d(-2.0f, 2.0f);
    std::uniform_real_distribution<float> scl(1.0f / 1000.0f, 1.0f / 100.0f);

    std::vector<fp16> h_in((size_t)M * HIDDEN);
    for (auto& v : h_in) v = fp16(act(rng));
    q.memcpy(d.input, h_in.data(), h_in.size() * sizeof(fp16)).wait();

    std::vector<fp16> h_lg((size_t)M * NUM_EXPERTS);
    for (auto& v : h_lg) v = fp16(logit_d(rng));
    q.memcpy(d.logits, h_lg.data(), h_lg.size() * sizeof(fp16)).wait();

    auto fill_q40 = [&](uint8_t* dev, size_t n) {
        std::vector<uint8_t> h(n);
        std::uniform_int_distribution<int> nib(0, 15);
        for (auto& v : h) v = (uint8_t)(nib(rng) | (nib(rng) << 4));
        q.memcpy(dev, h.data(), n).wait();
    };
    fill_q40(d.w13_q40, (size_t)NUM_EXPERTS * FUSED_IM * (HIDDEN / 2));
    fill_q40(d.w2_q40,  (size_t)NUM_EXPERTS * HIDDEN * (INTERMEDIATE / 2));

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

// ── Common kernels (topk, scatter, silu_mul, gather) ─────────────────────────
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
    for (int e = 0; e < NUM_EXPERTS; e++) off[e + 1] = off[e] + cnt[e];
    const int total_seq = off[NUM_EXPERTS];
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
    q.memcpy(d.expert_offsets, off.data(), off.size()  * sizeof(int)).wait();
    q.memcpy(d.expert_tokens,  etok.data(), etok.size()* sizeof(int)).wait();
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
            esimd_ns::block_store<fp16, 32>(
                out + (size_t)row * INTERMEDIATE + col,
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

// ── Q4_0 → interleaved converter (fused, SIMD, one kernel) ──────────────────
// For each expert row, walk along K in 32-element groups. Each group is 16
// bytes. In-group mapping:
//   q40[k].lo = elem[k]      (k=0..15)
//   q40[k].hi = elem[k+16]
// Interleaved out:
//   il[j].lo = elem[2j]      (j=0..15)
//   il[j].hi = elem[2j+1]
//
// SIMD plan per thread: process GROUPS_PER_TH consecutive groups (each 16B in,
// 16B out). We launch (total_rows × K_GROUPS / GROUPS_PER_TH) threads where
// total_rows = E * Rows (Rows = 2*N for gateup or K for down).
//
// For N-byte blocked load/store we use GROUPS_PER_TH=4 so each thread handles
// 64 bytes in/out — a full cache line.
// Fused SIMD converter — each thread processes GROUPS_PER_TH groups (= 16B/group
// * GROUPS_PER_TH bytes in, same bytes out). All SIMD lanes are in-parallel; no
// per-group scalar reduction — the remap is a pure permutation expressed as
// strided selects over the full 16 GROUPS_PER_TH-byte tile.
//
// Remap (per group g of 16 bytes):
//   out[g, 0..7 ] = lo[g, 2j] | (lo[g, 2j+1] << 4)   for j=0..7
//   out[g, 8..15] = hi[g, 2j] | (hi[g, 2j+1] << 4)   for j=0..7
// Across groups, the access pattern is stride=16 inside a BPT=16*GROUPS_PER_TH
// register — a single select<GROUPS_PER_TH,16>(base) gathers one "slot" across
// all groups, letting the remap execute as 32 SIMD-wide ops (no loops).
static sycl::event convert_q40_to_interleaved(
    sycl::queue& q, const uint8_t* src, uint8_t* dst,
    size_t total_rows, int K_dim)
{
    constexpr int BPG = GROUP_SIZE / 2;          // 16 bytes per Q4_0 group
    const int groups_per_row = K_dim / GROUP_SIZE;

    // Select GPTH based on how many groups fit in a row:
    //   HIDDEN=2048/32 = 64 groups → GPTH=32 (2 threads/row, 512 B/thread)
    //   INTERMEDIATE=512/32 = 16 groups → GPTH=16 (1 thread/row, 256 B/thread)
    auto launch = [&](auto gpth_c) {
        constexpr int GPTH = decltype(gpth_c)::value;
        constexpr int BPT = GPTH * BPG;
        const size_t tpr  = groups_per_row / GPTH;
        const size_t N_th = total_rows * tpr;
        return q.submit([&](sycl::handler& cgh) {
            cgh.parallel_for(sycl::range<1>(N_th),
                [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
                using namespace esimd_ns;
                const size_t tid = (size_t)id[0];
                const size_t row = tid / tpr;
                const size_t g0  = (tid % tpr) * GPTH;
                const size_t byte_off = row * (size_t)(K_dim / 2) + g0 * BPG;

                simd<uint8_t, BPT> in = block_load<uint8_t, BPT>(src + byte_off);
                simd<uint8_t, BPT> lo = in & (uint8_t)0x0F;
                simd<uint8_t, BPT> hi = (in >> 4) & (uint8_t)0x0F;
                simd<uint8_t, BPT> out;
                #pragma unroll
                for (int g = 0; g < GPTH; g++) {
                    auto g_lo = lo.template select<BPG, 1>(g * BPG);
                    auto g_hi = hi.template select<BPG, 1>(g * BPG);
                    simd<uint8_t, 8> lo_e = g_lo.template select<8, 2>(0);
                    simd<uint8_t, 8> lo_o = g_lo.template select<8, 2>(1);
                    simd<uint8_t, 8> hi_e = g_hi.template select<8, 2>(0);
                    simd<uint8_t, 8> hi_o = g_hi.template select<8, 2>(1);
                    out.template select<8, 1>(g * BPG + 0) =
                        lo_e | simd<uint8_t, 8>(lo_o << 4);
                    out.template select<8, 1>(g * BPG + 8) =
                        hi_e | simd<uint8_t, 8>(hi_o << 4);
                }
                block_store<uint8_t, BPT>(dst + byte_off, out);
            });
        });
    };
    // 32 groups/thread (512 B/thread) works best empirically on BMG.
    if (groups_per_row >= 32) return launch(std::integral_constant<int, 32>{});
    if (groups_per_row >= 16) return launch(std::integral_constant<int, 16>{});
    return launch(std::integral_constant<int, 8>{});
}

// ── CPU reference (Q4_0 layout → dequant) for correctness spot-check ────────
struct HostSnap {
    std::vector<fp16>    input;
    std::vector<fp16>    logits;
    std::vector<uint8_t> w13;      // Q4_0
    std::vector<fp16>    w13_scale;
    std::vector<uint8_t> w2;       // Q4_0
    std::vector<fp16>    w2_scale;
};

static void snapshot(sycl::queue& q, const MoeData& d, int M, HostSnap& h) {
    h.input.resize((size_t)M * HIDDEN);
    h.logits.resize((size_t)M * NUM_EXPERTS);
    h.w13.resize((size_t)NUM_EXPERTS * FUSED_IM * (HIDDEN/2));
    h.w13_scale.resize((size_t)NUM_EXPERTS * FUSED_IM * K_BLOCKS);
    h.w2 .resize((size_t)NUM_EXPERTS * HIDDEN * (INTERMEDIATE/2));
    h.w2_scale.resize((size_t)NUM_EXPERTS * HIDDEN * N_BLOCKS);
    q.memcpy(h.input.data(),     d.input,     h.input.size()    * sizeof(fp16));
    q.memcpy(h.logits.data(),    d.logits,    h.logits.size()   * sizeof(fp16));
    q.memcpy(h.w13.data(),       d.w13_q40,   h.w13.size());
    q.memcpy(h.w13_scale.data(), d.w13_scale, h.w13_scale.size()* sizeof(fp16));
    q.memcpy(h.w2.data(),        d.w2_q40,    h.w2.size());
    q.memcpy(h.w2_scale.data(),  d.w2_scale,  h.w2_scale.size() * sizeof(fp16));
    q.wait();
}

// Q4_0 dequant: element k of group g (0..31), row r, in weight of size [Rows, K]
//   byte[r * (K/2) + g*16 + (k%16)]  .lo if k<16  .hi if k>=16
static inline float deq_q40(const uint8_t* w, int row, int k, int K, float sc) {
    int g  = k / GROUP_SIZE;
    int kk = k % GROUP_SIZE;     // 0..31
    int byte_idx = g * (GROUP_SIZE/2) + (kk % 16);   // 16B per group
    uint8_t b = w[row * (K/2) + byte_idx];
    int nib = (kk < 16) ? (b & 0xF) : ((b >> 4) & 0xF);
    return (nib - 8) * sc;
}

static void cpu_moe_reference(const HostSnap& h, int tok_idx,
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
        const uint8_t* w13e = h.w13.data()       + (size_t)e * FUSED_IM * (HIDDEN/2);
        const fp16*    s13e = h.w13_scale.data() + (size_t)e * FUSED_IM * K_BLOCKS;
        for (int r = 0; r < FUSED_IM; r++) {
            float acc = 0.f;
            for (int kk = 0; kk < HIDDEN; kk++) {
                float sc = (float)s13e[r * K_BLOCKS + kk / GROUP_SIZE];
                acc += deq_q40(w13e, r, kk, HIDDEN, sc)
                     * (float)h.input[(size_t)tok_idx * HIDDEN + kk];
            }
            gu[r] = acc;
        }
        for (int n = 0; n < INTERMEDIATE; n++) {
            float gv = gu[n], uv = gu[INTERMEDIATE + n];
            inter[n] = (gv / (1.f + std::exp(-gv))) * uv;
        }
        const uint8_t* w2e = h.w2.data()       + (size_t)e * HIDDEN * (INTERMEDIATE/2);
        const fp16*    s2e = h.w2_scale.data() + (size_t)e * HIDDEN * N_BLOCKS;
        for (int r = 0; r < HIDDEN; r++) {
            float acc = 0.f;
            for (int nn = 0; nn < INTERMEDIATE; nn++) {
                float sc = (float)s2e[r * N_BLOCKS + nn / GROUP_SIZE];
                acc += deq_q40(w2e, r, nn, INTERMEDIATE, sc) * inter[nn];
            }
            down[r] = acc;
        }
        for (int hh = 0; hh < HIDDEN; hh++) out[hh] += w[k] * down[hh];
    }
}

// ── Perf row formatter ──────────────────────────────────────────────────────
struct StageTiming {
    double topk_us=0, scat_us=0, conv_us=0, gu_us=0, silu_us=0, dn_us=0, gath_us=0, total_us=0;
    int M, total_seq;
};

static void print_row(const char* label, const StageTiming& t) {
    double f_tot = 2.0 * t.total_seq * HIDDEN * FUSED_IM
                 + 2.0 * t.total_seq * INTERMEDIATE * HIDDEN;
    double wb = (double)NUM_EXPERTS * FUSED_IM * (HIDDEN/2)
              + (double)NUM_EXPERTS * HIDDEN * (INTERMEDIATE/2);
    double ab = (double)t.total_seq * HIDDEN * 2 * 2
              + (double)t.total_seq * FUSED_IM * 2
              + (double)t.total_seq * INTERMEDIATE * 2;
    double tot_ms = t.total_us / 1000.0;
    double tflops = (t.total_us > 0) ? (f_tot / t.total_us / 1e6) : 0;
    double gbps   = (t.total_us > 0) ? ((wb + ab) / t.total_us / 1e3) : 0;
    printf("  %-12s M=%-5d | %7.3f ms | %5.2f TFLOPS | %6.1f GB/s | "
           "topk %.1f  scat %.1f  conv %.1f  gu %.1f  silu %.1f  dn %.1f  gath %.1f us\n",
           label, t.M, tot_ms, tflops, gbps,
           t.topk_us, t.scat_us, t.conv_us, t.gu_us, t.silu_us, t.dn_us, t.gath_us);
}
