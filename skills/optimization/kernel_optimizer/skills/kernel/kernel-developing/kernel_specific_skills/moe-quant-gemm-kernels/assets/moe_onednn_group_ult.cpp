// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// moe_onednn_group_ult.cpp — Variant C: oneDNN grouped-GEMM (experimental).
// ─────────────────────────────────────────────────────────────────────────────
// Uses the oneDNN 3.12 experimental grouped-memory format + grouped matmul.
// One primitive invocation handles all experts — no per-expert iteration.
//
// Covers every weight layout used by variants A/B:
//   - int4_gs128  : W4A16 symmetric INT4, GS=128  (via --fmt int4_gs128)
//   - q40_gs32    : GGML Q4_0 after nibble repack, GS=32
//   - q4k         : GGML Q4_K, dequant-to-fp16 on the fly
//   - q5k         : GGML Q5_K, dequant-to-fp16 on the fly
//   - q6k         : GGML Q6_K, ql+qh merged to u8
//   - q8_0        : GGML Q8_0, native s8 + 32-group fp16 scale
//
// Weight handoff to oneDNN grouped matmul:
//   src_md  = memory::desc::grouped({total_tokens, K}, fp16, 0, E)
//   wei_md  = memory::desc({E, K, N}, wdt, format_tag::acb)   // physical = [E][N][K]
//   dst_md  = memory::desc::grouped({total_tokens, N}, fp16, 0, E)
// with per-expert K-grouped weight scale:
//   scale_md = memory::desc({E, K/GS, N}, fp16, format_tag::abc)
//   attr.set_scales(DNNL_ARG_WEIGHTS, mask=(1<<0)|(1<<1)|(1<<2), {1, GS, 1}, f16)
//
// Notes on weight packing in memory (physical, for a single expert):
//   - u4  (int4_gs128 / q40_gs32): packed byte stores elem[2j] | (elem[2j+1]<<4)
//     and the oneDNN "acb" layout makes dim N the outermost-but-one;
//     effectively each expert is [N][K/2] contiguous bytes. Exactly the same
//     as the GPTQ [E, N, K/2] layout already in the test data.
//   - u8/s8 (q6k / q8_0): each expert is [N][K] contiguous bytes.
//
// For Q4_K/Q5_K we convert to fp16 once per iter into an [E, N, K] scratch
// (same one used by variant A).
//
// Correctness and M sweep mirror variants A and B so results stack into the
// same side-by-side table.
// ─────────────────────────────────────────────────────────────────────────────

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <oneapi/dnnl/dnnl.hpp>
#include <oneapi/dnnl/dnnl_sycl.hpp>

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
#include <string>
#include <vector>

namespace esimd_ns = sycl::ext::intel::esimd;
namespace xesimd   = sycl::ext::intel::experimental::esimd;
using fp16 = sycl::half;

// ─── Dims ───────────────────────────────────────────────────────────────────
static constexpr int NUM_EXPERTS   = 256;
static constexpr int TOPK          = 8;
static constexpr int HIDDEN        = 2048;
static constexpr int INTERMEDIATE  = 512;
static constexpr int FUSED_IM      = 2 * INTERMEDIATE;

enum class Fmt { INT4_GS128, Q40_GS32, Q4K, Q5K, Q6K, Q8_0 };

static const char* fmt_name(Fmt f) {
    switch (f) {
      case Fmt::INT4_GS128: return "int4_gs128";
      case Fmt::Q40_GS32:   return "q40_gs32";
      case Fmt::Q4K:        return "Q4_K";
      case Fmt::Q5K:        return "Q5_K";
      case Fmt::Q6K:        return "Q6_K";
      case Fmt::Q8_0:       return "Q8_0";
    }
    return "?";
}

static int group_size_of(Fmt f) {
    return (f == Fmt::INT4_GS128) ? 128 : 32;
}

// ─── Helpers ────────────────────────────────────────────────────────────────
static inline double now_us() {
    using namespace std::chrono;
    return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count() * 1e-3;
}
template <typename T>
static inline T* usm_dev(sycl::queue& q, size_t n) {
    T* p = sycl::malloc_device<T>(n, q);
    if (!p) { fprintf(stderr, "malloc_device failed (%zu)\n", n); std::exit(1); }
    return p;
}

// ─── Per-format weight tensor ───────────────────────────────────────────────
// Shape conventions (per expert):
//   u4  (INT4_GS128, Q40_GS32) : ql[N][K/2]  + scale[K/GS][N] (transposed for oneDNN)
//   Q4_K / Q5_K                 : ql[N][K/2] (Q5 also has qh[N][K/8]) + scale[N][K/GS] + min[N][K/GS]
//                                 + scratch_fp16[N][K]
//   Q6_K                        : ql[N][K/2] + qh[N][K/4]  +  scratch_u8[N][K]  + scale_t[K/GS][N]
//   Q8_0                        : qs[N][K]   + scale_t[K/GS][N]
struct QW {
    uint8_t* ql = nullptr;   // int4 / Q4_K / Q5_K / Q6_K  (N, K/2)
    uint8_t* qh = nullptr;   //  Q5_K (K/8) or Q6_K (K/4)
    uint8_t* qs = nullptr;   // Q8_0 native (N, K) signed int8 interpretation
    fp16*    scale   = nullptr;   // [N, K/GS]  non-transposed
    fp16*    scale_t = nullptr;   // [K/GS, N]  transposed, what oneDNN group GEMM wants
    fp16*    min_    = nullptr;   // [N, K/GS]  for Q4_K/Q5_K only
    fp16*    scratch_fp16 = nullptr;   // [N, K]  — populated by convert kernel
    uint8_t* scratch_u8   = nullptr;   // [N, K]  — populated by convert kernel (Q6_K)
    int R = 0, K = 0;
};

struct MoeData {
    fp16*    input;          // [M, K_in=HIDDEN]
    fp16*    logits;         // [M, E]
    QW       w13;            // R=FUSED_IM, K=HIDDEN
    QW       w2;             // R=HIDDEN,   K=INTERMEDIATE
    fp16*    output;         // [M, K_in]
    float*   topk_weights;   // [M, TOPK]
    int*     topk_ids;       // [M, TOPK]
    int*     expert_tokens;  // [M*TOPK]
    int*     seq_to_token;   // [M*TOPK]
    int32_t* expert_ends;    // [E] — cumulative end per expert (what oneDNN wants)
    fp16*    expert_states;  // [M*TOPK, K]
    fp16*    gate_buf;       // [M*TOPK, 2*N]
    fp16*    intermediate;   // [M*TOPK, N]
    fp16*    down_out;       // [M*TOPK, K]
    int M;
};

static void alloc_qw(sycl::queue& q, QW& w, Fmt f, int R, int K) {
    w.R = R; w.K = K;
    const int GS = group_size_of(f);
    const size_t n_scale = (size_t)NUM_EXPERTS * R * (K / GS);
    w.scale   = usm_dev<fp16>(q, n_scale);
    w.scale_t = usm_dev<fp16>(q, n_scale);
    switch (f) {
      case Fmt::INT4_GS128: case Fmt::Q40_GS32:
        w.ql = usm_dev<uint8_t>(q, (size_t)NUM_EXPERTS * R * (K/2));
        break;
      case Fmt::Q4K:
        w.ql   = usm_dev<uint8_t>(q, (size_t)NUM_EXPERTS * R * (K/2));
        w.min_ = usm_dev<fp16>   (q, n_scale);
        w.scratch_fp16 = usm_dev<fp16>(q, (size_t)NUM_EXPERTS * R * K);
        break;
      case Fmt::Q5K:
        w.ql   = usm_dev<uint8_t>(q, (size_t)NUM_EXPERTS * R * (K/2));
        w.qh   = usm_dev<uint8_t>(q, (size_t)NUM_EXPERTS * R * (K/8));
        w.min_ = usm_dev<fp16>   (q, n_scale);
        w.scratch_fp16 = usm_dev<fp16>(q, (size_t)NUM_EXPERTS * R * K);
        break;
      case Fmt::Q6K:
        w.ql   = usm_dev<uint8_t>(q, (size_t)NUM_EXPERTS * R * (K/2));
        w.qh   = usm_dev<uint8_t>(q, (size_t)NUM_EXPERTS * R * (K/4));
        w.min_ = usm_dev<fp16>   (q, n_scale);
        w.scratch_u8 = usm_dev<uint8_t>(q, (size_t)NUM_EXPERTS * R * K);
        break;
      case Fmt::Q8_0:
        w.qs = usm_dev<uint8_t>(q, (size_t)NUM_EXPERTS * R * K);
        break;
    }
}
static void free_qw(sycl::queue& q, QW& w) {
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

static void alloc_all(sycl::queue& q, MoeData& d, int M_max, Fmt f) {
    d.M = M_max;
    d.input         = usm_dev<fp16>(q, (size_t)M_max * HIDDEN);
    d.logits        = usm_dev<fp16>(q, (size_t)M_max * NUM_EXPERTS);
    alloc_qw(q, d.w13, f, FUSED_IM, HIDDEN);
    alloc_qw(q, d.w2 , f, HIDDEN,   INTERMEDIATE);
    d.output        = usm_dev<fp16>(q, (size_t)M_max * HIDDEN);
    d.topk_weights  = usm_dev<float>(q, (size_t)M_max * TOPK);
    d.topk_ids      = usm_dev<int>  (q, (size_t)M_max * TOPK);
    d.expert_tokens = usm_dev<int>  (q, (size_t)M_max * TOPK);
    d.seq_to_token  = usm_dev<int>  (q, (size_t)M_max * TOPK);
    d.expert_ends   = sycl::malloc_shared<int32_t>(NUM_EXPERTS, q);
    d.expert_states = usm_dev<fp16> (q, (size_t)M_max * TOPK * HIDDEN);
    d.gate_buf      = usm_dev<fp16> (q, (size_t)M_max * TOPK * FUSED_IM);
    d.intermediate  = usm_dev<fp16> (q, (size_t)M_max * TOPK * INTERMEDIATE);
    d.down_out      = usm_dev<fp16> (q, (size_t)M_max * TOPK * HIDDEN);
}
static void free_all(sycl::queue& q, MoeData& d) {
    sycl::free(d.input, q); sycl::free(d.logits, q);
    free_qw(q, d.w13); free_qw(q, d.w2);
    sycl::free(d.output, q);
    sycl::free(d.topk_weights, q); sycl::free(d.topk_ids, q);
    sycl::free(d.expert_tokens, q); sycl::free(d.seq_to_token, q);
    sycl::free(d.expert_ends, q);
    sycl::free(d.expert_states, q); sycl::free(d.gate_buf, q);
    sycl::free(d.intermediate, q); sycl::free(d.down_out, q);
}

// ─── Init random weights ────────────────────────────────────────────────────
static void init_random(sycl::queue& q, MoeData& d, Fmt f, int M, uint32_t seed=42) {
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
    auto fill_nib = [&](uint8_t* dev, size_t n) {
        std::vector<uint8_t> h(n);
        std::uniform_int_distribution<int> nd(0, 15);
        for (auto& v : h) v = (uint8_t)(nd(rng) | (nd(rng) << 4));
        q.memcpy(dev, h.data(), n).wait();
    };
    auto fill_scale = [&](QW& w) {
        const int GS = group_size_of(f);
        const int nblk = w.K / GS;
        std::vector<fp16> h_s((size_t)NUM_EXPERTS * w.R * nblk);
        for (auto& v : h_s) v = fp16(scl(rng));
        q.memcpy(w.scale, h_s.data(), h_s.size() * sizeof(fp16)).wait();
        // Transpose to [E, K/GS, N]
        std::vector<fp16> h_st((size_t)NUM_EXPERTS * nblk * w.R);
        for (int e = 0; e < NUM_EXPERTS; e++)
            for (int r = 0; r < w.R; r++)
                for (int g = 0; g < nblk; g++)
                    h_st[(size_t)e * nblk * w.R + (size_t)g * w.R + r] =
                        h_s [(size_t)e * w.R * nblk + (size_t)r * nblk + g];
        q.memcpy(w.scale_t, h_st.data(), h_st.size() * sizeof(fp16)).wait();
        if (w.min_) {
            std::vector<fp16> h_m((size_t)NUM_EXPERTS * w.R * nblk);
            for (auto& v : h_m) v = fp16(mind(rng));
            q.memcpy(w.min_, h_m.data(), h_m.size() * sizeof(fp16)).wait();
        }
    };
    auto fill_w = [&](QW& w) {
        fill_scale(w);
        if (w.ql) {
            if (f == Fmt::INT4_GS128 || f == Fmt::Q40_GS32
                || f == Fmt::Q4K || f == Fmt::Q5K || f == Fmt::Q6K)
                fill_nib(w.ql, (size_t)NUM_EXPERTS * w.R * (w.K/2));
        }
        if (w.qh) {
            size_t sz = (f == Fmt::Q5K)
                ? (size_t)NUM_EXPERTS * w.R * (w.K/8)
                : (size_t)NUM_EXPERTS * w.R * (w.K/4);
            fill_u8(w.qh, sz);
        }
        if (w.qs) fill_u8(w.qs, (size_t)NUM_EXPERTS * w.R * w.K);
    };
    fill_w(d.w13); fill_w(d.w2);
}

// ─── Standard topK / scatter / silu / gather kernels ────────────────────────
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
                for (int off = SG/2; off > 0; off >>= 1) {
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
                float s = 0;
                for (int k = 0; k < TOPK; k++) {
                    float v = sycl::exp(tw[(size_t)tok * TOPK + k]);
                    tw[(size_t)tok * TOPK + k] = v; s += v;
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
    std::vector<int> start(NUM_EXPERTS + 1, 0);
    for (int e = 0; e < NUM_EXPERTS; e++) start[e+1] = start[e] + cnt[e];
    std::vector<int> cursor(NUM_EXPERTS, 0);
    int total_seq = start[NUM_EXPERTS];
    std::vector<int> etok(total_seq, 0);
    std::vector<int> s2t((size_t)M * TOPK, 0);
    for (int m = 0; m < M; m++)
        for (int k = 0; k < TOPK; k++) {
            int e = h_ids[(size_t)m * TOPK + k];
            int pos = start[e] + cursor[e]++;
            etok[pos] = m;
            s2t[(size_t)m * TOPK + k] = pos;
        }
    q.memcpy(d.expert_tokens, etok.data(), etok.size() * sizeof(int)).wait();
    q.memcpy(d.seq_to_token,  s2t.data(),  s2t.size()  * sizeof(int)).wait();
    // Expert end offsets (cumulative) — exactly what oneDNN grouped wants.
    for (int e = 0; e < NUM_EXPERTS; e++) d.expert_ends[e] = start[e+1];
}

static inline sycl::event run_scatter(sycl::queue& q, MoeData& d, int M) {
    const int total_seq = M * TOPK;
    const int h_words = HIDDEN * (int)sizeof(fp16) / (int)sizeof(int32_t);
    return q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::range<1>(total_seq),
            [=, in=d.input, et=d.expert_tokens, es=d.expert_states]
            (sycl::id<1> id) SYCL_ESIMD_KERNEL {
            int idx = (int)id[0];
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
            int row = (int)id[0], col = (int)id[1] * 32;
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
            int tok = (int)id[0];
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

// ─── Weight converter kernels (single launch, SIMD, per user spec) ──────────
// Q4_0 nibble repack: byte k.lo=elem[k] byte k.hi=elem[k+16] (per group of 32)
// → interleaved u4 that oneDNN u4 can consume.
static sycl::event convert_q40_repack(sycl::queue& q, const uint8_t* src,
                                       uint8_t* dst, size_t total_rows, int K_dim)
{
    constexpr int GS = 32;
    constexpr int BPG = GS / 2;  // 16 bytes per Q4_0 group
    auto launch = [&](auto gpth_c) {
        constexpr int GPTH = decltype(gpth_c)::value;
        constexpr int BPT = GPTH * BPG;
        const int gpr = K_dim / GS;
        const size_t tpr = gpr / GPTH;
        const size_t N_th = total_rows * tpr;
        return q.submit([&](sycl::handler& cgh) {
            cgh.parallel_for(sycl::range<1>(N_th),
                [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
                using namespace esimd_ns;
                size_t tid = (size_t)id[0];
                size_t row = tid / tpr;
                size_t g0  = (tid % tpr) * GPTH;
                size_t off = row * (size_t)(K_dim/2) + g0 * BPG;
                simd<uint8_t, BPT> in = block_load<uint8_t, BPT>(src + off);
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
                block_store<uint8_t, BPT>(dst + off, out);
            });
        });
    };
    const int gpr = K_dim / GS;
    if (gpr >= 32) return launch(std::integral_constant<int, 32>{});
    if (gpr >= 16) return launch(std::integral_constant<int, 16>{});
    return launch(std::integral_constant<int, 8>{});
}

// Q4_K full dequant: weight = scale * nib - min  →  fp16 output
static sycl::event convert_q4k_to_fp16(sycl::queue& q,
    const uint8_t* ql, const fp16* scale, const fp16* min_,
    fp16* dst, size_t total_rows, int K_dim)
{
    constexpr int VL = 512;
    constexpr int GS = 32;
    const int chunks_per_row = K_dim / VL;
    const int nblk = K_dim / GS;
    const size_t N_th = total_rows * (size_t)chunks_per_row;
    return q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::range<1>(N_th),
            [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
            using namespace esimd_ns;
            size_t tid = (size_t)id[0];
            size_t row = tid / chunks_per_row;
            size_t c0  = (tid % chunks_per_row) * VL;
            const uint8_t* qlp = ql + row * (K_dim/2) + c0/2;
            const fp16*    sp  = scale + row * nblk + c0/GS;
            const fp16*    mp  = min_  + row * nblk + c0/GS;
            fp16*          dp  = dst   + row * K_dim + c0;
            simd<uint8_t, VL/2> ql_data = block_load<uint8_t, VL/2>(qlp);
            simd<fp16, VL> w;
            #pragma unroll
            for (int c = 0; c < VL/2/64; c++) {
                auto p = ql_data.template select<64, 1>(c * 64);
                w.template select<64, 2>(c*128 + 0) = p & (uint8_t)0x0F;
                w.template select<64, 2>(c*128 + 1) = (p >> 4) & (uint8_t)0x0F;
            }
            simd<fp16, VL/GS> sc = block_load<fp16, VL/GS>(sp);
            simd<fp16, VL/GS> mn = block_load<fp16, VL/GS>(mp);
            #pragma unroll
            for (int g = 0; g < VL/GS; g++) {
                fp16 scg = sc[g], mng = mn[g];
                w.template select<GS, 1>(g*GS) =
                    w.template select<GS, 1>(g*GS) * scg - mng;
            }
            block_store<fp16, VL>(dp, w);
        });
    });
}

// Q5_K dequant: same as Q4_K but adds qh 1-bit extension (pre-shuffled 64-byte
// bit planes per 512-element super-chunk). Exactly matches the pattern from
// the gguf variant we already validated.
static sycl::event convert_q5k_to_fp16(sycl::queue& q,
    const uint8_t* ql, const uint8_t* qh,
    const fp16* scale, const fp16* min_,
    fp16* dst, size_t total_rows, int K_dim)
{
    constexpr int VL = 512;
    constexpr int GS = 32;
    const int chunks_per_row = K_dim / VL;
    const int nblk = K_dim / GS;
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
            const fp16*    sp  = scale + row * nblk + c0/GS;
            const fp16*    mp  = min_  + row * nblk + c0/GS;
            fp16*          dp  = dst   + row * K_dim + c0;
            simd<uint8_t, VL/2> ql_data = block_load<uint8_t, VL/2>(qlp);
            simd<fp16, VL> w;
            #pragma unroll
            for (int c = 0; c < VL/2/64; c++) {
                auto p = ql_data.template select<64, 1>(c * 64);
                w.template select<64, 2>(c*128 + 0) = p & (uint8_t)0x0F;
                w.template select<64, 2>(c*128 + 1) = (p >> 4) & (uint8_t)0x0F;
            }
            simd<uint8_t, 64> qh_data = block_load<uint8_t, 64>(qhp);
            #pragma unroll
            for (int bit = 0; bit < 8; bit++) {
                simd<uint8_t, 64> bitext = (qh_data >> bit) & (uint8_t)1;
                simd<fp16, 64> bf = bitext;
                w.template select<64, 1>(bit * 64) += bf * (fp16)16.0f;
            }
            simd<fp16, VL/GS> sc = block_load<fp16, VL/GS>(sp);
            simd<fp16, VL/GS> mn = block_load<fp16, VL/GS>(mp);
            #pragma unroll
            for (int g = 0; g < VL/GS; g++) {
                fp16 scg = sc[g], mng = mn[g];
                w.template select<GS, 1>(g*GS) =
                    w.template select<GS, 1>(g*GS) * scg - mng;
            }
            block_store<fp16, VL>(dp, w);
        });
    });
}

// Q6_K ql+qh → signed int8. GGML Q6_K is symmetric (no min):
//   uval = (ql_nib | qh2bit<<4) ∈ [0, 63]
//   q    = uval − 32              ∈ [-32, 31]
//   w    = scale · q
// We merge into uint8 (bit-identical to uval), then subtract 32 via a bit_cast
// view to int8 and store as signed s8 for oneDNN fp16×s8.
static sycl::event convert_q6k_to_u8(sycl::queue& q,
    const uint8_t* ql, const uint8_t* qh,
    uint8_t* dst, size_t total_rows, int K_dim)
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
            int8_t*        dp  = reinterpret_cast<int8_t*>(dst) + row * K_dim + c0;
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
            // Reinterpret as int8 and subtract 32 → signed range [-32, 31].
            auto w_as_s8 = w.template bit_cast_view<int8_t>();
            simd<int8_t, VL> s = w_as_s8 - (int8_t)32;
            block_store<int8_t, VL>(dp, s);
        });
    });
}

// ─── oneDNN grouped matmul wrapper ──────────────────────────────────────────
// Caches one primitive per (total_tokens) value so repeated benchmark iters at
// the same M reuse the JIT'd primitive (avoids device-memory accumulation).
struct CachedPrim {
    std::unique_ptr<dnnl::matmul::primitive_desc> pd;
    std::unique_ptr<dnnl::matmul>                 prim;
    dnnl::memory::desc src_md, wei_md, dst_md, sc_md;
};
struct GroupedMM {
    int K, N, GS;
    Fmt f;
    std::unordered_map<int64_t, std::unique_ptr<CachedPrim>> cache;

    void init(dnnl::engine&, Fmt f_, int K_, int N_, int GS_) {
        f = f_; K = K_; N = N_; GS = GS_;
    }
    void clear() { cache.clear(); }

    CachedPrim* get(dnnl::engine& eng, int64_t total_tokens, bool need_scale) {
        auto it = cache.find(total_tokens);
        if (it != cache.end()) return it->second.get();
        using namespace dnnl;
        auto f16 = memory::data_type::f16;
        memory::data_type wdt;
        switch (f) {
          case Fmt::INT4_GS128: case Fmt::Q40_GS32: wdt = memory::data_type::u4; break;
          case Fmt::Q4K: case Fmt::Q5K:             wdt = f16; break;
          case Fmt::Q6K:                            wdt = memory::data_type::s8; break;  // signed: q = (ql|qh<<4)-32
          case Fmt::Q8_0:                           wdt = memory::data_type::s8; break;
        }
        auto entry = std::make_unique<CachedPrim>();
        entry->src_md = memory::desc::grouped({total_tokens, K}, f16, 0, NUM_EXPERTS);
        entry->dst_md = memory::desc::grouped({total_tokens, N}, f16, 0, NUM_EXPERTS);
        entry->wei_md = memory::desc({NUM_EXPERTS, K, N}, wdt, memory::format_tag::acb);
        primitive_attr attr;
        if (need_scale) {
            entry->sc_md = memory::desc({NUM_EXPERTS, K / GS, N}, f16,
                                         memory::format_tag::abc);
            attr.set_scales(DNNL_ARG_WEIGHTS,
                            (1 << 0) | (1 << 1) | (1 << 2),
                            {1, GS, 1}, f16);
        }
        attr.set_fpmath_mode(dnnl::fpmath_mode::any, true);
        entry->pd = std::make_unique<matmul::primitive_desc>(
                        eng, entry->src_md, entry->wei_md, entry->dst_md, attr);
        entry->prim = std::make_unique<matmul>(*entry->pd);
        auto* p = entry.get();
        cache[total_tokens] = std::move(entry);
        return p;
    }
};

// ─── Runner ─────────────────────────────────────────────────────────────────
struct Runner {
    Fmt fmt;
    sycl::queue q;
    dnnl::engine eng;
    MoeData d{};
    GroupedMM gu, dn;
    bool gu_need_scale, dn_need_scale;

    explicit Runner(Fmt f, int M_max) : fmt(f) {
        q = sycl::queue(sycl::gpu_selector_v,
                        sycl::property_list{sycl::property::queue::in_order{}});
        printf("Device : %s\n",
               q.get_device().get_info<sycl::info::device::name>().c_str());
        alloc_all(q, d, M_max, fmt);
        eng = dnnl::sycl_interop::make_engine(q.get_device(), q.get_context());
        gu_need_scale = (fmt != Fmt::Q4K && fmt != Fmt::Q5K);
        dn_need_scale = gu_need_scale;
        gu.init(eng, fmt, HIDDEN, FUSED_IM, group_size_of(fmt));
        dn.init(eng, fmt, INTERMEDIATE, HIDDEN, group_size_of(fmt));
    }
    ~Runner() { free_all(q, d); }

    // Convert weights that oneDNN can't ingest natively. Runs once per iter.
    void convert_weights_all() {
        switch (fmt) {
          case Fmt::INT4_GS128: /* u4 interleaved — native */ break;
          case Fmt::Q40_GS32:
            // Q4_0 byte layout differs from oneDNN's interleaved u4. Repack
            // into scratch_u8 (reusing the u8 scratch slot for the u4 stream).
            if (!d.w13.scratch_u8) d.w13.scratch_u8 = usm_dev<uint8_t>(q,
                (size_t)NUM_EXPERTS * FUSED_IM * (HIDDEN/2));
            if (!d.w2.scratch_u8)  d.w2.scratch_u8  = usm_dev<uint8_t>(q,
                (size_t)NUM_EXPERTS * HIDDEN * (INTERMEDIATE/2));
            convert_q40_repack(q, d.w13.ql, d.w13.scratch_u8,
                               (size_t)NUM_EXPERTS * FUSED_IM, HIDDEN);
            convert_q40_repack(q, d.w2.ql,  d.w2.scratch_u8,
                               (size_t)NUM_EXPERTS * HIDDEN, INTERMEDIATE);
            break;
          case Fmt::Q4K:
            convert_q4k_to_fp16(q, d.w13.ql, d.w13.scale, d.w13.min_,
                d.w13.scratch_fp16, (size_t)NUM_EXPERTS * FUSED_IM, HIDDEN);
            convert_q4k_to_fp16(q, d.w2.ql,  d.w2.scale,  d.w2.min_,
                d.w2.scratch_fp16, (size_t)NUM_EXPERTS * HIDDEN, INTERMEDIATE);
            break;
          case Fmt::Q5K:
            convert_q5k_to_fp16(q, d.w13.ql, d.w13.qh, d.w13.scale, d.w13.min_,
                d.w13.scratch_fp16, (size_t)NUM_EXPERTS * FUSED_IM, HIDDEN);
            convert_q5k_to_fp16(q, d.w2.ql,  d.w2.qh,  d.w2.scale,  d.w2.min_,
                d.w2.scratch_fp16, (size_t)NUM_EXPERTS * HIDDEN, INTERMEDIATE);
            break;
          case Fmt::Q6K:
            convert_q6k_to_u8(q, d.w13.ql, d.w13.qh,
                d.w13.scratch_u8, (size_t)NUM_EXPERTS * FUSED_IM, HIDDEN);
            convert_q6k_to_u8(q, d.w2.ql,  d.w2.qh,
                d.w2.scratch_u8, (size_t)NUM_EXPERTS * HIDDEN, INTERMEDIATE);
            break;
          case Fmt::Q8_0: /* native s8 */ break;
        }
    }

    // Returns pointer to weight data suitable for oneDNN wei memory, and to
    // scale (or nullptr).
    void wptr_for(bool is_gu, void*& wp, void*& sp, bool& has_scale) {
        has_scale = is_gu ? gu_need_scale : dn_need_scale;
        QW& w = is_gu ? d.w13 : d.w2;
        switch (fmt) {
          case Fmt::INT4_GS128:
            wp = w.ql; sp = w.scale_t; break;
          case Fmt::Q40_GS32:
            wp = w.scratch_u8; sp = w.scale_t; break;
          case Fmt::Q4K: case Fmt::Q5K:
            wp = w.scratch_fp16; sp = nullptr; break;
          case Fmt::Q6K:
            wp = w.scratch_u8; sp = w.scale_t; break;
          case Fmt::Q8_0:
            wp = w.qs; sp = w.scale_t; break;
        }
    }

    bool use_max_group_hint = false;   // settable via CLI

    void run_grouped(bool is_gu, dnnl::stream& s, int total_tokens,
                     int32_t max_group_size_hint = 0) {
        using namespace dnnl;
        GroupedMM& gmm = is_gu ? gu : dn;
        bool need_scale = is_gu ? gu_need_scale : dn_need_scale;
        CachedPrim* p = gmm.get(eng, total_tokens, need_scale);

        void* sp_data = is_gu ? (void*)d.expert_states : (void*)d.intermediate;
        void* sp_dst  = is_gu ? (void*)d.gate_buf      : (void*)d.down_out;
        void* wp; void* sc_ptr; bool has_scale;
        wptr_for(is_gu, wp, sc_ptr, has_scale);

        auto src_mem = memory(p->src_md, eng);
        auto dst_mem = memory(p->dst_md, eng);
        src_mem.set_data_handle(sp_data, 0);
        src_mem.set_data_handle(d.expert_ends, 1);
        dst_mem.set_data_handle(sp_dst, 0);
        dst_mem.set_data_handle(d.expert_ends, 1);

        auto wei_mem = memory(p->wei_md, eng, wp);

        std::unordered_map<int, memory> args = {
            {DNNL_ARG_SRC, src_mem},
            {DNNL_ARG_WEIGHTS, wei_mem},
            {DNNL_ARG_DST, dst_mem},
        };
        if (has_scale) {
            auto sc_mem = memory(p->sc_md, eng, sc_ptr);
            args[DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS] = sc_mem;
        }
        // Optional max-group hint (oneDNN 3.12 experimental grouped matmul).
        // Host-scalar s32 memory: use the value-constructor `memory(desc, T)`.
        memory hint_mem;
        if (use_max_group_hint && max_group_size_hint > 0) {
            auto hint_md = memory::desc::host_scalar(memory::data_type::s32);
            hint_mem = memory(hint_md, max_group_size_hint);
            args[DNNL_ARG_HINT_MAX_GROUP_SIZE] = hint_mem;
        }
        p->prim->execute(s, args);
    }

    // Compute max tokens-per-expert from expert_ends (for the HINT arg).
    int32_t compute_max_group_size() const {
        int32_t mx = 0, prev = 0;
        for (int e = 0; e < NUM_EXPERTS; e++) {
            int32_t cnt = d.expert_ends[e] - prev;
            prev = d.expert_ends[e];
            if (cnt > mx) mx = cnt;
        }
        return mx;
    }

    double run_pipe(int M) {
        d.M = M;
        init_random(q, d, fmt, M, 12345);
        run_topk(q, d, M).wait();
        build_routing_host(q, d, M);
        int total = M * TOPK;
        int32_t mxg = compute_max_group_size();
        dnnl::stream s = dnnl::sycl_interop::make_stream(eng, q);

        double t0 = now_us();
        run_scatter(q, d, M);
        convert_weights_all();
        run_grouped(true, s, total, mxg);
        run_silu_mul(q, d, M);
        run_grouped(false, s, total, mxg);
        run_gather(q, d, M);
        q.wait();
        return now_us() - t0;
    }

    struct Timing {
        double topk_us=0, scat_us=0, conv_us=0, gu_us=0, silu_us=0, dn_us=0, gath_us=0, total_us=0;
        int M, total_seq;
    };

    Timing bench(int M, int iters) {
        gu.clear(); dn.clear();
        run_pipe(M);
        Timing st; st.M = M; st.total_seq = M * TOPK;
        init_random(q, d, fmt, M, 12345);
        run_topk(q, d, M).wait();
        build_routing_host(q, d, M);
        int total = M * TOPK;
        int32_t mxg = compute_max_group_size();
        dnnl::stream s = dnnl::sycl_interop::make_stream(eng, q);
        auto timer = [&](auto fn, int n) {
            double sum = 0;
            for (int i = 0; i < n; i++) {
                double t = now_us(); fn(); q.wait(); sum += now_us() - t;
            }
            return sum / n;
        };
        st.topk_us = timer([&]{ run_topk(q, d, M); }, iters);
        st.scat_us = timer([&]{ run_scatter(q, d, M); }, iters);
        st.conv_us = timer([&]{ convert_weights_all(); }, iters);
        st.gu_us   = timer([&]{ run_grouped(true, s, total, mxg); }, iters);
        st.silu_us = timer([&]{ run_silu_mul(q, d, M); }, iters);
        st.dn_us   = timer([&]{ run_grouped(false, s, total, mxg); }, iters);
        st.gath_us = timer([&]{ run_gather(q, d, M); }, iters);

        double t0 = now_us();
        for (int i = 0; i < iters; i++) {
            run_scatter(q, d, M);
            convert_weights_all();
            run_grouped(true, s, total, mxg);
            run_silu_mul(q, d, M);
            run_grouped(false, s, total, mxg);
            run_gather(q, d, M);
        }
        q.wait();
        st.total_us = (now_us() - t0) / iters;
        return st;
    }
};

// ─── Reporting ──────────────────────────────────────────────────────────────
static double compute_bytes(Fmt f, int M, int total_seq) {
    const int GS = group_size_of(f);
    auto wb_w13 = [&]() -> double {
        switch (f) {
          case Fmt::INT4_GS128: case Fmt::Q40_GS32:
            return (double)NUM_EXPERTS * FUSED_IM * (HIDDEN/2) + 2.0 * NUM_EXPERTS * FUSED_IM * (HIDDEN/GS);
          case Fmt::Q4K:
            return (double)NUM_EXPERTS * FUSED_IM * (HIDDEN/2) + 4.0 * NUM_EXPERTS * FUSED_IM * (HIDDEN/GS);
          case Fmt::Q5K:
            return (double)NUM_EXPERTS * FUSED_IM * ((HIDDEN/2) + (HIDDEN/8)) + 4.0 * NUM_EXPERTS * FUSED_IM * (HIDDEN/GS);
          case Fmt::Q6K:
            return (double)NUM_EXPERTS * FUSED_IM * ((HIDDEN/2) + (HIDDEN/4)) + 4.0 * NUM_EXPERTS * FUSED_IM * (HIDDEN/GS);
          case Fmt::Q8_0:
            return (double)NUM_EXPERTS * FUSED_IM * HIDDEN + 2.0 * NUM_EXPERTS * FUSED_IM * (HIDDEN/GS);
        }
        return 0;
    };
    auto wb_w2 = [&]() -> double {
        switch (f) {
          case Fmt::INT4_GS128: case Fmt::Q40_GS32:
            return (double)NUM_EXPERTS * HIDDEN * (INTERMEDIATE/2) + 2.0 * NUM_EXPERTS * HIDDEN * (INTERMEDIATE/GS);
          case Fmt::Q4K:
            return (double)NUM_EXPERTS * HIDDEN * (INTERMEDIATE/2) + 4.0 * NUM_EXPERTS * HIDDEN * (INTERMEDIATE/GS);
          case Fmt::Q5K:
            return (double)NUM_EXPERTS * HIDDEN * ((INTERMEDIATE/2) + (INTERMEDIATE/8)) + 4.0 * NUM_EXPERTS * HIDDEN * (INTERMEDIATE/GS);
          case Fmt::Q6K:
            return (double)NUM_EXPERTS * HIDDEN * ((INTERMEDIATE/2) + (INTERMEDIATE/4)) + 4.0 * NUM_EXPERTS * HIDDEN * (INTERMEDIATE/GS);
          case Fmt::Q8_0:
            return (double)NUM_EXPERTS * HIDDEN * INTERMEDIATE + 2.0 * NUM_EXPERTS * HIDDEN * (INTERMEDIATE/GS);
        }
        return 0;
    };
    double ab = (double)total_seq * HIDDEN * 2 * 2
              + (double)total_seq * FUSED_IM * 2
              + (double)total_seq * INTERMEDIATE * 2;
    return wb_w13() + wb_w2() + ab;
}

// Accept --fmt <name> so each format runs in its own process — avoids cross-
// format device-memory accumulation (especially for Q8_0 whose weights are 2x
// the int4 size and push us close to BMG's 12 GB limit).
static Fmt parse_fmt(const char* s) {
    if (!strcmp(s, "int4_gs128")) return Fmt::INT4_GS128;
    if (!strcmp(s, "q40_gs32"))   return Fmt::Q40_GS32;
    if (!strcmp(s, "Q4_K") || !strcmp(s, "q4k")) return Fmt::Q4K;
    if (!strcmp(s, "Q5_K") || !strcmp(s, "q5k")) return Fmt::Q5K;
    if (!strcmp(s, "Q6_K") || !strcmp(s, "q6k")) return Fmt::Q6K;
    if (!strcmp(s, "Q8_0") || !strcmp(s, "q80")) return Fmt::Q8_0;
    fprintf(stderr, "unknown fmt '%s'\n", s); std::exit(2);
}

int main(int argc, char** argv) {
    int iters = (argc > 1) ? std::atoi(argv[1]) : 100;
    std::vector<int> Ms = {200, 500, 1024, 2048, 4096, 8192, 16384, 32768, 65536};

    std::vector<Fmt> fmts;
    int only_m = 0;
    bool use_hint = false;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--fmt") && i+1 < argc) {
            fmts.push_back(parse_fmt(argv[++i]));
        } else if (!strcmp(argv[i], "--only-m") && i+1 < argc) {
            only_m = std::atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--hint")) {
            use_hint = true;
        }
    }
    if (fmts.empty()) {
        fmts = { Fmt::INT4_GS128, Fmt::Q40_GS32,
                  Fmt::Q4K, Fmt::Q5K, Fmt::Q6K, Fmt::Q8_0 };
    }
    if (only_m > 0) Ms = { only_m };
    int M_max = *std::max_element(Ms.begin(), Ms.end());

    for (Fmt f : fmts) {
        printf("\n==============================================================\n");
        printf("  MoE ULT — variant C (oneDNN grouped-GEMM): %s%s\n",
               fmt_name(f), use_hint ? "   [HINT_MAX_GROUP_SIZE enabled]" : "");
        printf("==============================================================\n");
        Runner r(f, M_max);
        r.use_max_group_hint = use_hint;
        for (int M : Ms) {
            try {
                auto st = r.bench(M, iters);
                double f_tot = 2.0 * st.total_seq * HIDDEN * FUSED_IM
                             + 2.0 * st.total_seq * INTERMEDIATE * HIDDEN;
                double bytes = compute_bytes(f, M, st.total_seq);
                double tf = f_tot / st.total_us / 1e6;
                double gbps = bytes / st.total_us / 1e3;
                printf("  C %-10s M=%-5d | %8.3f ms | %6.2f TFLOPS | %6.1f GB/s | "
                       "topk %.1f scat %.1f conv %.1f gu %.1f silu %.1f dn %.1f gath %.1f us\n",
                       fmt_name(f), M, st.total_us/1000.0, tf, gbps,
                       st.topk_us, st.scat_us, st.conv_us, st.gu_us, st.silu_us,
                       st.dn_us, st.gath_us);
                printf("CSV,C_%s,%d,%.4f,%.3f,%.1f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f\n",
                       fmt_name(f), M, st.total_us/1000.0, tf, gbps,
                       st.topk_us, st.scat_us, st.conv_us, st.gu_us, st.silu_us,
                       st.dn_us, st.gath_us);
            } catch (const std::exception& e) {
                printf("  C %-10s M=%-5d | ERROR: %s\n", fmt_name(f), M, e.what());
            }
        }
    }
    return 0;
}
