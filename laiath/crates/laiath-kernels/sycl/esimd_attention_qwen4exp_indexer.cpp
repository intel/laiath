// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// qwen4exp k-pool lightning indexer + sparse paged GQA attention (decode and prefill).
//
// Task 11-10-qwen38-flash-next-iq2xs-s1-quality, plan.md section 7 item K6
// (design doc: .trellis/tasks/11-10-qwen38-flash-next-iq2xs-s1-quality/kernels/K6-indexer-sparse-fa.md).
//
// Reference semantics (llama.cpp src/models/qwen4exp.cpp:806-1005, pinned 45c8ea83):
//   - each token caches its raw 128-wide index key (no norm, no rope);
//   - a group of KPOOL=4 consecutive positions (4g..4g+3) gets one pooled key
//     when it completes: mean of the 4 raw keys -> RMSNorm * index_k_norm ->
//     NEOX rope at the group's first position 4g (text M-RoPE: all sections
//     carry the same position);
//   - query: index_q_proj x -> per head (4 x 128) RMSNorm * index_q_norm -> rope(pos);
//   - score[g] = sum_h max(q_h . pooled_g, 0) / sqrt(128) over the
//     floor((p+1)/4) complete groups visible to the token at position p;
//   - selection: top min(n_vis, top_g) groups (top_g = top_k / 4 = 512) plus
//     the (p+1)%4 tail cells; attention over those cells only.
//
// Cache layout (C-KV, design doc section 8): the paged index pool has the same
// block table / row addressing as the paged bf16 KV pool
//   row(pos) = ((fa_rank * n_blocks + bt[pos / page_size]) * page_size + pos % page_size)
// with a 256-element bf16 row per token: [0,128) raw key, [128,256) pooled key
// (written only in the row of the group's last member 4g+3).
//
// Existing entry points considered (plan.md section 7 reuse rule):
//   - fa_decode_sdp_with_paging / esimd_attention_oscar_decode_paged_lgrf.cpp:
//     dense causal paged decode over [0, seq_k); no cell list input.  The
//     sparse kernels here walk an explicit selected-cell list (gathered pages).
//   - dropkv_kernels.cpp: per-head eviction scoring, not a pooled-key indexer.
//   - infllmv2 sparse skill (S-203): block-sparse over 64-token blocks with
//     LGRF/DPAS; qwen4exp selects 4-token groups (2051 scattered cells), so the
//     gather granularity differs; new TU, new symbols only.
//
// Determinism: no float atomics; SLM histogram counts (integer atomics, order
// independent), fixed-order scans/reductions, fixed split-K combine order.
// Prefill and decode share every kernel; a token's output does not depend on m.

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <atomic>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cstdio>
#include <cstdint>
#include <functional>
#include <limits>
#include "ffi.h"

namespace esimd = sycl::ext::intel::esimd;
using namespace sycl::ext::intel::esimd;

extern sycl::queue& get_queue();

namespace {

constexpr int Q4X_IDX_D = 128;      // index key / query head width
constexpr int Q4X_IDX_H = 4;        // indexer query heads
constexpr int Q4X_KPOOL = 4;        // cells per pooled group
constexpr int Q4X_IDX_ROW = 256;    // bf16 elements per index-pool row (raw | pooled)
constexpr int Q4X_HD = 256;         // attention head dim
constexpr int Q4X_GQA = 12;         // q heads per kv head (24 / 2)
constexpr int Q4X_QH = 2;           // q heads per sparse-FA work-item
constexpr int Q4X_CHUNK = 64;       // selected cells per split-K partial
constexpr int Q4X_TILE = 16;        // cells per online-softmax tile
constexpr int Q4X_SCORE_G = 8;      // groups per score work-item
constexpr int Q4X_SEL_WG = 256;     // selection work-group size
constexpr float Q4X_NEG_INF = -std::numeric_limits<float>::infinity();

inline size_t q4x_row(const int32_t* bt, int fa_rank, int n_blocks, int page_size, int pos) {
    const int page = pos / page_size;
    const int slot = pos - page * page_size;
    return ((size_t)fa_rank * (size_t)n_blocks + (size_t)bt[page]) * (size_t)page_size + (size_t)slot;
}

inline uint16_t q4x_bf16_rne(float v) {
    uint32_t u = sycl::bit_cast<uint32_t>(v);
    u = u + 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
inline float q4x_bf16_val(uint16_t b) { return sycl::bit_cast<float>((uint32_t)b << 16); }

// N bf16 (u16) -> f32, loaded in 128-element (256 B) pieces.
template <int N>
ESIMD_INLINE simd<float, N> q4x_load_bf16(const uint16_t* p) {
    static_assert(N % 128 == 0, "q4x_load_bf16: N must be a multiple of 128");
    simd<float, N> out;
#pragma unroll
    for (int i = 0; i < N; i += 128) {
        simd<uint16_t, 128> raw = block_load<uint16_t, 128>(p + i);
        simd<uint32_t, 128> u = convert<uint32_t>(raw);
        u = u << 16;
        out.template select<128, 1>(i) = u.template bit_cast_view<float>();
    }
    return out;
}

// N f32, loaded in 64-element (256 B) pieces.
template <int N>
ESIMD_INLINE simd<float, N> q4x_load_f32(const float* p) {
    static_assert(N % 64 == 0, "q4x_load_f32: N must be a multiple of 64");
    simd<float, N> out;
#pragma unroll
    for (int i = 0; i < N; i += 64) out.template select<64, 1>(i) = block_load<float, 64>(p + i);
    return out;
}

template <int N>
ESIMD_INLINE void q4x_store_f32(float* p, simd<float, N> v) {
    static_assert(N % 64 == 0, "q4x_store_f32: N must be a multiple of 64");
#pragma unroll
    for (int i = 0; i < N; i += 64) block_store<float, 64>(p + i, v.template select<64, 1>(i));
}

// Selected cells for the token at position p (top_g groups cap).
inline int q4x_n_sel(int p, int top_g) {
    const int n_vis = (p + 1) / Q4X_KPOOL;
    return Q4X_KPOOL * (n_vis < top_g ? n_vis : top_g) + (p + 1) % Q4X_KPOOL;
}

// Sparse FA split-K partial for QH q heads of one token over cells
// [j0, j1) of its selected list.  acc is unnormalised; (m, l) per head.
template <int QH>
ESIMD_INLINE void q4x_sparse_fa_chunk(
    const float* q_tok, int h0, const uint16_t* k_pool, const uint16_t* v_pool,
    const int32_t* bt, int fa_rank, int n_blocks, int page_size, int kv_stride, int kvh,
    const int32_t* sel_tok, int j0, int j1, float scale,
    float* part_acc, float* part_ml, size_t part_idx0, size_t part_stride_h)
{
    // Negative control target: QH must divide the qwen4exp GQA group (12).
    static_assert(QH > 0 && QH <= 4 && (Q4X_GQA % QH) == 0, "q4x_sparse_fa_chunk: QH must divide the GQA group (12)");

    simd<float, QH * Q4X_HD> Q;
#pragma unroll
    for (int qh = 0; qh < QH; ++qh)
        Q.template select<Q4X_HD, 1>(qh * Q4X_HD) = q4x_load_f32<Q4X_HD>(q_tok + (size_t)(h0 + qh) * Q4X_HD);

    simd<float, QH * Q4X_HD> acc = 0.0f;
    simd<float, QH> mrun = Q4X_NEG_INF;
    simd<float, QH> lrun = 0.0f;
    const size_t kv_off = (size_t)kvh * Q4X_HD;

#pragma unroll 1
    for (int jt = j0; jt < j1; jt += Q4X_TILE) {
        const int nv = (j1 - jt) < Q4X_TILE ? (j1 - jt) : Q4X_TILE;
        simd<uint32_t, Q4X_TILE> rows;
        simd<float, QH * Q4X_TILE> s;
#pragma unroll
        for (int jj = 0; jj < Q4X_TILE; ++jj) {
            const int j = jt + (jj < nv ? jj : nv - 1);   // clamp: never read past the list
            const int cell = sel_tok[j];
            const uint32_t r = (uint32_t)q4x_row(bt, fa_rank, n_blocks, page_size, cell);
            rows[jj] = r;
            simd<float, Q4X_HD> kr = q4x_load_bf16<Q4X_HD>(k_pool + (size_t)r * kv_stride + kv_off);
#pragma unroll
            for (int qh = 0; qh < QH; ++qh) {
                simd<float, Q4X_HD> pr = Q.template select<Q4X_HD, 1>(qh * Q4X_HD) * kr;
                const float d = reduce<float>(pr, std::plus<>());
                s[qh * Q4X_TILE + jj] = jj < nv ? d * scale : Q4X_NEG_INF;
            }
        }
        simd<float, QH * Q4X_TILE> p;
#pragma unroll
        for (int qh = 0; qh < QH; ++qh) {
            simd<float, Q4X_TILE> sh = s.template select<Q4X_TILE, 1>(qh * Q4X_TILE);
            const float mt = hmax<float>(sh);
            const float mo = mrun[qh];
            const float mn = mo > mt ? mo : mt;
            const float alpha = esimd::exp(simd<float, 1>(mo - mn))[0];
            simd<float, Q4X_TILE> ph = esimd::exp(sh - mn);
            lrun[qh] = lrun[qh] * alpha + reduce<float>(ph, std::plus<>());
            mrun[qh] = mn;
            acc.template select<Q4X_HD, 1>(qh * Q4X_HD) *= alpha;
            p.template select<Q4X_TILE, 1>(qh * Q4X_TILE) = ph;
        }
#pragma unroll
        for (int jj = 0; jj < Q4X_TILE; ++jj) {
            if (jj < nv) {
                simd<float, Q4X_HD> vr = q4x_load_bf16<Q4X_HD>(v_pool + (size_t)rows[jj] * kv_stride + kv_off);
#pragma unroll
                for (int qh = 0; qh < QH; ++qh) {
                    const float pj = p[qh * Q4X_TILE + jj];
                    acc.template select<Q4X_HD, 1>(qh * Q4X_HD) += pj * vr;
                }
            }
        }
    }
#pragma unroll
    for (int qh = 0; qh < QH; ++qh) {
        const size_t pi = part_idx0 + (size_t)qh * part_stride_h;
        q4x_store_f32<Q4X_HD>(part_acc + pi * Q4X_HD, acc.template select<Q4X_HD, 1>(qh * Q4X_HD));
        part_ml[pi * 2 + 0] = mrun[qh];
        part_ml[pi * 2 + 1] = lrun[qh];
    }
}

#ifdef LAIATH_QWEN4EXP_IDX_NEGCTRL
// Negative-control build (design doc section 10): compiling this TU with
// -DLAIATH_QWEN4EXP_IDX_NEGCTRL must fail on the QH static_assert above.
template void q4x_sparse_fa_chunk<5>(const float*, int, const uint16_t*, const uint16_t*,
    const int32_t*, int, int, int, int, int, const int32_t*, int, int, float,
    float*, float*, size_t, size_t);
#endif

// NEOX rope of lane i (dims [0, n_rot) rotated in pairs (j, j + n_rot/2)), the
// normed row in SLM `xs`, `y` = xs[i]. Same angle formula as element_wise.cpp rope.
template <typename Acc>
inline float q4x_rope_lane(const Acc& xs, int i, float y, int n_rot, float pos, float freq_base) {
    if (i >= n_rot) return y;
    const int half = n_rot / 2;
    const int j = i < half ? i : i - half;
    const float th = pos * sycl::pow(freq_base, -2.0f * (float)j / (float)n_rot);
    const float c = sycl::cos(th), s = sycl::sin(th);
    return i < half ? y * c - xs[i + half] * s : xs[j] * s + y * c;
}

bool q4x_pool_ok(int n_blocks, int page_size, int pos_start, int m) {
    if (n_blocks <= 0 || page_size <= 0 || (page_size % Q4X_KPOOL) != 0) return false;
    if (pos_start < 0 || m < 0) return false;
    if (m > 0 && (pos_start + m - 1) / page_size >= n_blocks) return false;
    return true;
}

#define Q4X_CATCH(tag)                                                              \
    catch (const sycl::exception& e) {                                              \
        std::fprintf(stderr, "[LAIATH] " tag " error: %s\n", e.what()); return -1;  \
    } catch (const std::exception& e) {                                             \
        std::fprintf(stderr, "[LAIATH] " tag " error: %s\n", e.what()); return -2;  \
    } catch (...) {                                                                 \
        std::fprintf(stderr, "[LAIATH] " tag " unknown foreign exception\n"); return -3; \
    }

} // namespace

// ---------------------------------------------------------------------------
// 1. Index-key write + group pooling, positions [pos_start, pos_start + m).
//    Writes the raw key (bf16 RNE) of each token, then for every group whose
//    last member 4g+3 lies in the range: mean of the 4 cached raw keys (bf16
//    values, summed in member order, x 0.25) -> RMSNorm(eps) * k_norm -> NEOX
//    rope over the first n_rot dims at position 4g -> bf16 into the pooled half
//    of row(4g+3).  Earlier group members must already be in the cache (in-order
//    queue).  Decode = m 1.
// ---------------------------------------------------------------------------
extern "C" LAIATH_API
int laiath_qwen4exp_idx_kwrite_pool_m(
    uint16_t* idx_pool, const int32_t* block_table, int fa_rank, int n_blocks, int page_size,
    int pos_start, int m, const float* k_raw, const float* k_norm,
    int n_rot, float freq_base, float eps)
{
    if (!q4x_pool_ok(n_blocks, page_size, pos_start, m)) return -4;
    if (n_rot <= 0 || n_rot > Q4X_IDX_D || (n_rot % 2) != 0) return -4;
    if (m == 0) return 0;
    try {
        auto& queue = get_queue();
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>(m), [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                const int t = (int)idx[0];
                const size_t r = q4x_row(block_table, fa_rank, n_blocks, page_size, pos_start + t);
                simd<float, Q4X_IDX_D> v = q4x_load_f32<Q4X_IDX_D>(k_raw + (size_t)t * Q4X_IDX_D);
                simd<uint32_t, Q4X_IDX_D> u = v.template bit_cast_view<uint32_t>();
                u = u + 0x7FFFu + ((u >> 16) & 1u);
                simd<uint16_t, Q4X_IDX_D> b = convert<uint16_t>(u >> 16);
                block_store<uint16_t, Q4X_IDX_D>(idx_pool + r * Q4X_IDX_ROW, b);
            });
        });
        const int last = pos_start + m - 1;
        const int p0 = pos_start + ((3 - pos_start % Q4X_KPOOL) + Q4X_KPOOL) % Q4X_KPOOL;
        if (p0 <= last) {
            const int n_new = (last - p0) / Q4X_KPOOL + 1;
            const int g0 = p0 / Q4X_KPOOL;
            // One work-group of 128 per group, one lane per dim (no private arrays:
            // a per-item float[128] spilled on the AOT build).
            queue.submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> xs(sycl::range<1>(Q4X_IDX_D), h);
                h.parallel_for(sycl::nd_range<1>((size_t)n_new * Q4X_IDX_D, Q4X_IDX_D), [=](sycl::nd_item<1> it) {
                    const int g = g0 + (int)it.get_group(0);
                    const int i = (int)it.get_local_id(0);
                    float x = 0.0f;
                    for (int mbr = 0; mbr < Q4X_KPOOL; ++mbr) {
                        const uint16_t* src = idx_pool
                            + q4x_row(block_table, fa_rank, n_blocks, page_size, g * Q4X_KPOOL + mbr) * Q4X_IDX_ROW;
                        x += q4x_bf16_val(src[i]);
                    }
                    x *= (1.0f / Q4X_KPOOL);
                    const float ss = sycl::reduce_over_group(it.get_group(), x * x, sycl::plus<float>());
                    const float rinv = 1.0f / sycl::sqrt(ss / (float)Q4X_IDX_D + eps);
                    const float y = x * rinv * k_norm[i];
                    xs[i] = y;
                    sycl::group_barrier(it.get_group());
                    const float o = q4x_rope_lane(xs, i, y, n_rot, (float)(g * Q4X_KPOOL), freq_base);
                    uint16_t* dst = idx_pool
                        + q4x_row(block_table, fa_rank, n_blocks, page_size, g * Q4X_KPOOL + 3) * Q4X_IDX_ROW + Q4X_IDX_D;
                    dst[i] = q4x_bf16_rne(o);
                });
            });
        }
        return 0;
    } Q4X_CATCH("qwen4exp idx kwrite_pool")
}

// ---------------------------------------------------------------------------
// 1b. Group pooling only: the second launch of laiath_qwen4exp_idx_kwrite_pool_m,
//     verbatim, for positions [pos_start, pos_start + m) whose raw keys are
//     already in the pool (qwen4moe decode: written by
//     laiath_qwen4moe_fa_decode_glue).  Launches nothing when no group's last
//     member 4g+3 lies in the range.  Same argument checks and return codes.
// ---------------------------------------------------------------------------
extern "C" LAIATH_API
int laiath_qwen4exp_idx_pool_m(
    uint16_t* idx_pool, const int32_t* block_table, int fa_rank, int n_blocks, int page_size,
    int pos_start, int m, const float* k_norm,
    int n_rot, float freq_base, float eps)
{
    if (!q4x_pool_ok(n_blocks, page_size, pos_start, m)) return -4;
    if (n_rot <= 0 || n_rot > Q4X_IDX_D || (n_rot % 2) != 0) return -4;
    if (m == 0) return 0;
    try {
        auto& queue = get_queue();
        const int last = pos_start + m - 1;
        const int p0 = pos_start + ((3 - pos_start % Q4X_KPOOL) + Q4X_KPOOL) % Q4X_KPOOL;
        if (p0 <= last) {
            const int n_new = (last - p0) / Q4X_KPOOL + 1;
            const int g0 = p0 / Q4X_KPOOL;
            queue.submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> xs(sycl::range<1>(Q4X_IDX_D), h);
                h.parallel_for(sycl::nd_range<1>((size_t)n_new * Q4X_IDX_D, Q4X_IDX_D), [=](sycl::nd_item<1> it) {
                    const int g = g0 + (int)it.get_group(0);
                    const int i = (int)it.get_local_id(0);
                    float x = 0.0f;
                    for (int mbr = 0; mbr < Q4X_KPOOL; ++mbr) {
                        const uint16_t* src = idx_pool
                            + q4x_row(block_table, fa_rank, n_blocks, page_size, g * Q4X_KPOOL + mbr) * Q4X_IDX_ROW;
                        x += q4x_bf16_val(src[i]);
                    }
                    x *= (1.0f / Q4X_KPOOL);
                    const float ss = sycl::reduce_over_group(it.get_group(), x * x, sycl::plus<float>());
                    const float rinv = 1.0f / sycl::sqrt(ss / (float)Q4X_IDX_D + eps);
                    const float y = x * rinv * k_norm[i];
                    xs[i] = y;
                    sycl::group_barrier(it.get_group());
                    const float o = q4x_rope_lane(xs, i, y, n_rot, (float)(g * Q4X_KPOOL), freq_base);
                    uint16_t* dst = idx_pool
                        + q4x_row(block_table, fa_rank, n_blocks, page_size, g * Q4X_KPOOL + 3) * Q4X_IDX_ROW + Q4X_IDX_D;
                    dst[i] = q4x_bf16_rne(o);
                });
            });
        }
        return 0;
    } Q4X_CATCH("qwen4exp idx pool")
}

// ---------------------------------------------------------------------------
// 2. Indexer query prep, in place: q[m, 4, 128] f32 -> per head RMSNorm(eps) *
//    q_norm -> NEOX rope over the first n_rot dims at position pos_start + t.
// ---------------------------------------------------------------------------
extern "C" LAIATH_API
int laiath_qwen4exp_idx_q_prep_m(
    float* q, const float* q_norm, int pos_start, int m, int n_rot, float freq_base, float eps)
{
    if (pos_start < 0 || m < 0 || n_rot <= 0 || n_rot > Q4X_IDX_D || (n_rot % 2) != 0) return -4;
    if (m == 0) return 0;
    try {
        auto& queue = get_queue();
        // One work-group of 128 per (token, head), one lane per dim.
        queue.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> xs(sycl::range<1>(Q4X_IDX_D), h);
            h.parallel_for(sycl::nd_range<1>((size_t)m * Q4X_IDX_H * Q4X_IDX_D, Q4X_IDX_D), [=](sycl::nd_item<1> it) {
                const size_t th_idx = it.get_group(0);
                const int t = (int)(th_idx / Q4X_IDX_H);
                const int i = (int)it.get_local_id(0);
                float* x = q + th_idx * Q4X_IDX_D;
                const float xi = x[i];
                const float ss = sycl::reduce_over_group(it.get_group(), xi * xi, sycl::plus<float>());
                const float rinv = 1.0f / sycl::sqrt(ss / (float)Q4X_IDX_D + eps);
                const float y = xi * rinv * q_norm[i];
                xs[i] = y;
                sycl::group_barrier(it.get_group());
                x[i] = q4x_rope_lane(xs, i, y, n_rot, (float)(pos_start + t), freq_base);
            });
        });
        return 0;
    } Q4X_CATCH("qwen4exp idx q_prep")
}

// ---------------------------------------------------------------------------
// 3. Indexer scores: scores[t, g] = sum_h max(q[t,h] . pooled_g, 0) / sqrt(128)
//    for g < n_vis(t) = (pos_start + t + 1) / 4; entries at g >= n_vis(t) are
//    not written.  q is the prepped query (entry 2).  ld_s >= n_vis(m-1).
//    One work-item per 8 groups for ALL m rows: the 8 pooled keys are loaded
//    once (ahead of the first dot product) and scored for every row t that sees
//    them (g < n_vis(t)); the per-(t, g, h) arithmetic is the m = 1 body
//    unchanged (bf16 -> f32 widen, Q_h * k, reduce, relu sum in h order, x sc).
// ---------------------------------------------------------------------------
extern "C" LAIATH_API
int laiath_qwen4exp_idx_score_m(
    const float* q, const uint16_t* idx_pool, const int32_t* block_table,
    int fa_rank, int n_blocks, int page_size, int pos_start, int m,
    float* scores, int ld_s)
{
    if (!q4x_pool_ok(n_blocks, page_size, pos_start, m)) return -4;
    if (m == 0) return 0;
    const int n_vis_max = (pos_start + m) / Q4X_KPOOL;
    if (ld_s < n_vis_max || ld_s <= 0) return -4;
    if (n_vis_max == 0) return 0;
    try {
        auto& queue = get_queue();
        const int n_gt = (n_vis_max + Q4X_SCORE_G - 1) / Q4X_SCORE_G;
        const float sc = 1.0f / sycl::sqrt((float)Q4X_IDX_D);
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>((size_t)n_gt), [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                const int g0 = (int)idx[0] * Q4X_SCORE_G;   // < n_vis_max (n_gt = ceil(n_vis_max / G))
                const int ngm = (n_vis_max - g0) < Q4X_SCORE_G ? (n_vis_max - g0) : Q4X_SCORE_G;
                // Pooled keys of groups g0 .. g0 + ngm - 1 (slots past ngm re-load the last valid group: in range).
                simd<uint16_t, Q4X_SCORE_G * Q4X_IDX_D> K;
#pragma unroll
                for (int i = 0; i < Q4X_SCORE_G; ++i) {
                    const int g = g0 + (i < ngm ? i : ngm - 1);
                    const size_t r = q4x_row(block_table, fa_rank, n_blocks, page_size, g * Q4X_KPOOL + 3);
                    K.template select<Q4X_IDX_D, 1>(i * Q4X_IDX_D) =
                        block_load<uint16_t, Q4X_IDX_D>(idx_pool + r * Q4X_IDX_ROW + Q4X_IDX_D);
                }
#pragma unroll 1
                for (int t = 0; t < m; ++t) {
                    const int n_vis = (pos_start + t + 1) / Q4X_KPOOL;   // non-decreasing in t
                    if (g0 >= n_vis) continue;
                    simd<float, Q4X_IDX_H * Q4X_IDX_D> Q =
                        q4x_load_f32<Q4X_IDX_H * Q4X_IDX_D>(q + (size_t)t * Q4X_IDX_H * Q4X_IDX_D);
                    const int ng = (n_vis - g0) < Q4X_SCORE_G ? (n_vis - g0) : Q4X_SCORE_G;
                    float* dst = scores + (size_t)t * ld_s + g0;
#pragma unroll
                    for (int gi = 0; gi < Q4X_SCORE_G; ++gi) {
                        if (gi < ng) {
                            simd<uint32_t, Q4X_IDX_D> u =
                                convert<uint32_t>(simd<uint16_t, Q4X_IDX_D>(K.template select<Q4X_IDX_D, 1>(gi * Q4X_IDX_D)));
                            u = u << 16;
                            simd<float, Q4X_IDX_D> k = u.template bit_cast_view<float>();
                            float s = 0.0f;
#pragma unroll
                            for (int hh = 0; hh < Q4X_IDX_H; ++hh) {
                                simd<float, Q4X_IDX_D> pr = Q.template select<Q4X_IDX_D, 1>(hh * Q4X_IDX_D) * k;
                                const float d = reduce<float>(pr, std::plus<>());
                                s += d > 0.0f ? d : 0.0f;
                            }
                            dst[gi] = s * sc;
                        }
                    }
                }
            });
        });
        return 0;
    } Q4X_CATCH("qwen4exp idx score")
}

// ---------------------------------------------------------------------------
// 4. Top-group selection -> selected cell list, ascending cell order.
//    Token t (p = pos_start + t): n_vis = (p+1)/4 groups, k = min(n_vis, top_g).
//    k groups with the largest scores (ties: lower group index first) expand to
//    cells 4g..4g+3 at sel[t, 0 .. 4k), then the (p+1)%4 tail cells 4*n_vis + i
//    follow.  n_sel(t) = 4k + (p+1)%4 is a function of p (host computes it);
//    entries past n_sel(t) are not written.  ld_sel >= 4*top_g + 3.
//    One work-group per token: 4-pass 8-bit radix select on the order-mapped
//    score bits, then an ordered compaction.
//    SLM path (n_vis_max = (pos_start + m) / 4 <= Q4X_SELS_CAP and the keys +
//    histograms fit the device's local memory): work-group of Q4X_SELS_WG; the
//    row's keys are read from global memory ONCE into SLM; each pass counts into
//    one of Q4X_SELS_NH 256-bin histograms (one per 32-lane slice, integer SLM
//    atomics; a lane accumulates runs of equal digits privately and flushes the
//    run count); the bin search is a group scan; the compaction gives each lane
//    a contiguous group range (local > T / == T counts, two exclusive scans,
//    ordered write).  Otherwise the global-memory form below (unchanged).  Both
//    give the same list: T = the top_g-th largest key, every key > T plus the
//    lowest-index `want` keys == T, ascending g, tail cells after.
// ---------------------------------------------------------------------------
namespace {
constexpr int Q4X_SELS_WG = 512;                 // SLM select work-group size
constexpr int Q4X_SELS_NH = Q4X_SELS_WG / 32;    // histogram copies (one per 32-lane slice)
constexpr int Q4X_SELS_CAP = 16384;              // max n_vis held in SLM (64 KB of keys = context 65536)
static_assert(Q4X_SELS_WG >= 256 && Q4X_SELS_WG % 32 == 0, "SLM select: one lane per bin in the bin search");
inline uint32_t q4x_okey(float v) {              // order-mapped score bits (the global path's keyf)
    const uint32_t u = sycl::bit_cast<uint32_t>(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
} // namespace

extern "C" LAIATH_API
int laiath_qwen4exp_idx_select_m(
    const float* scores, int ld_s, int pos_start, int m, int top_g,
    int32_t* sel, int ld_sel)
{
    if (pos_start < 0 || m < 0 || top_g <= 0) return -4;
    if (ld_sel < Q4X_KPOOL * top_g + Q4X_KPOOL - 1) return -4;
    if (m == 0) return 0;
    if (ld_s < (pos_start + m) / Q4X_KPOOL) return -4;
    try {
        auto& queue = get_queue();
        const int n_vis_max = (pos_start + m) / Q4X_KPOOL;
        static const size_t lms = queue.get_device().get_info<sycl::info::device::local_mem_size>();
        const int n_keys = n_vis_max > top_g ? n_vis_max : 1;   // no row selects when n_vis_max <= top_g
        const size_t slm_bytes = (size_t)n_keys * 4 + (size_t)Q4X_SELS_NH * 256 * 4 + 16;
        const bool use_slm = n_vis_max <= Q4X_SELS_CAP && slm_bytes + 4096 <= lms;   // 4 KB: group-algorithm scratch
        {
            static std::atomic<bool> logged[2];
            if (!logged[use_slm ? 1 : 0].exchange(true, std::memory_order_relaxed))
                std::fprintf(stderr, "[laiath] KERNEL-TIER op=qwen4exp_idx_select tier=%s n_vis_max=%d cap=%d lms=%zu\n",
                             use_slm ? "fast kernel=slm_radix" : "base kernel=global_radix reason=n_vis_gt_cap",
                             n_vis_max, Q4X_SELS_CAP, lms);
        }
        if (use_slm) {
            queue.submit([&](sycl::handler& h) {
                sycl::local_accessor<uint32_t, 1> keys(sycl::range<1>(n_keys), h);
                sycl::local_accessor<uint32_t, 1> hist(sycl::range<1>(Q4X_SELS_NH * 256), h);
                sycl::local_accessor<uint32_t, 1> st(sycl::range<1>(4), h);   // prefix, want
                h.parallel_for(sycl::nd_range<1>((size_t)m * Q4X_SELS_WG, Q4X_SELS_WG), [=](sycl::nd_item<1> it) {
                    constexpr int WG = Q4X_SELS_WG;
                    const int t = (int)it.get_group(0);
                    const int lid = (int)it.get_local_id(0);
                    auto grp = it.get_group();
                    const int p = pos_start + t;
                    const int n_vis = (p + 1) / Q4X_KPOOL;
                    const int n_tail = (p + 1) % Q4X_KPOOL;
                    int32_t* out = sel + (size_t)t * ld_sel;
                    const float* sc = scores + (size_t)t * ld_s;
                    const int k = n_vis < top_g ? n_vis : top_g;
                    if (lid < n_tail) out[Q4X_KPOOL * k + lid] = Q4X_KPOOL * n_vis + lid;
                    if (n_vis <= top_g) {   // work-group uniform, before any barrier
                        for (int c = lid; c < Q4X_KPOOL * n_vis; c += WG) out[c] = c;
                        return;
                    }
                    // n_vis <= n_vis_max = n_keys here.
                    for (int g = lid; g < n_vis; g += WG) keys[g] = q4x_okey(sc[g]);
                    const int hb = (lid >> 5) * 256;   // this lane's histogram copy
                    uint32_t prefix = 0, pmask = 0, want = (uint32_t)top_g;
                    for (int shift = 24; shift >= 0; shift -= 8) {
                        for (int i = lid; i < Q4X_SELS_NH * 256; i += WG) hist[i] = 0u;
                        sycl::group_barrier(grp);   // hist zeroed; keys visible (first pass)
                        uint32_t run_d = 0u, run_c = 0u;
                        for (int g = lid; g < n_vis; g += WG) {
                            const uint32_t key = keys[g];
                            if ((key & pmask) == prefix) {
                                const uint32_t d = (key >> shift) & 255u;
                                if (run_c != 0u && d != run_d) {
                                    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                                     sycl::access::address_space::local_space> a(hist[hb + (int)run_d]);
                                    a.fetch_add(run_c);
                                    run_c = 0u;
                                }
                                run_d = d;
                                ++run_c;
                            }
                        }
                        if (run_c != 0u) {
                            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                             sycl::access::address_space::local_space> a(hist[hb + (int)run_d]);
                            a.fetch_add(run_c);
                        }
                        sycl::group_barrier(grp);   // all counts in
                        {
                            // Lane l < 256 owns bin 255 - l: incl = count of bins 255 .. 255 - l.  The chosen bin is
                            // the largest b with (sum of bins above b) + hist[b] >= want, i.e. the first lane with
                            // incl >= want (bin 0 always qualifies: the candidates number >= want).
                            const int bb = 255 - lid;
                            uint32_t cnt = 0u;
                            if (lid < 256) {
#pragma unroll
                                for (int r = 0; r < Q4X_SELS_NH; ++r) cnt += hist[r * 256 + bb];
                            }
                            const uint32_t incl = sycl::inclusive_scan_over_group(grp, cnt, sycl::plus<uint32_t>());
                            const int hit = (lid < 256 && incl >= want) ? lid : WG;
                            const int l = sycl::reduce_over_group(grp, hit, sycl::minimum<int>());
                            const int wl = l < 256 ? l : 255;
                            if (lid == wl) {
                                st[0] = prefix | ((uint32_t)(255 - wl) << shift);
                                st[1] = want - (incl - cnt);
                            }
                        }
                        sycl::group_barrier(grp);   // st written; hist reads done before the next zeroing
                        prefix = st[0];
                        want = st[1];
                        pmask |= 255u << shift;
                    }
                    // prefix = T, the top_g-th largest key; take every key > T and the `want` lowest-index keys == T.
                    // Lane ranges [b0, b1) are contiguous and in lane order (odd span: conflict-free SLM banks).
                    const int span = ((n_vis + WG - 1) / WG) | 1;
                    const int b0 = lid * span < n_vis ? lid * span : n_vis;
                    const int b1 = b0 + span < n_vis ? b0 + span : n_vis;
                    int n_gt = 0, n_tie = 0;
                    for (int g = b0; g < b1; ++g) {
                        const uint32_t key = keys[g];
                        n_gt += key > prefix ? 1 : 0;
                        n_tie += key == prefix ? 1 : 0;
                    }
                    const int tie_base = sycl::exclusive_scan_over_group(grp, n_tie, sycl::plus<int>());
                    const int wnt = (int)want;
                    const int n_take_tie = tie_base >= wnt ? 0 : (wnt - tie_base < n_tie ? wnt - tie_base : n_tie);
                    int pos = sycl::exclusive_scan_over_group(grp, n_gt + n_take_tie, sycl::plus<int>());
                    int tr = tie_base;
                    for (int g = b0; g < b1; ++g) {
                        const uint32_t key = keys[g];
                        bool take = key > prefix;
                        if (key == prefix) { take = tr < wnt; ++tr; }
                        if (take) {
#pragma unroll
                            for (int i = 0; i < Q4X_KPOOL; ++i) out[Q4X_KPOOL * pos + i] = Q4X_KPOOL * g + i;
                            ++pos;
                        }
                    }
                });
            });
            return 0;
        }
        queue.submit([&](sycl::handler& h) {
            sycl::local_accessor<uint32_t, 1> hist(sycl::range<1>(256), h);
            sycl::local_accessor<uint32_t, 1> st(sycl::range<1>(4), h);   // prefix, want
            h.parallel_for(sycl::nd_range<1>((size_t)m * Q4X_SEL_WG, Q4X_SEL_WG), [=](sycl::nd_item<1> it) {
                const int t = (int)it.get_group(0);
                const int lid = (int)it.get_local_id(0);
                auto grp = it.get_group();
                const int p = pos_start + t;
                const int n_vis = (p + 1) / Q4X_KPOOL;
                const int n_tail = (p + 1) % Q4X_KPOOL;
                int32_t* out = sel + (size_t)t * ld_sel;
                const float* sc = scores + (size_t)t * ld_s;
                const int k = n_vis < top_g ? n_vis : top_g;
                if (lid < n_tail) out[Q4X_KPOOL * k + lid] = Q4X_KPOOL * n_vis + lid;
                if (n_vis <= top_g) {
                    for (int c = lid; c < Q4X_KPOOL * n_vis; c += Q4X_SEL_WG) out[c] = c;
                    return;
                }
                auto keyf = [](float v) -> uint32_t {
                    const uint32_t u = sycl::bit_cast<uint32_t>(v);
                    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
                };
                uint32_t prefix = 0, pmask = 0, want = (uint32_t)top_g;
                for (int shift = 24; shift >= 0; shift -= 8) {
                    hist[lid] = 0;   // Q4X_SEL_WG == 256 bins
                    sycl::group_barrier(grp);
                    for (int g = lid; g < n_vis; g += Q4X_SEL_WG) {
                        const uint32_t key = keyf(sc[g]);
                        if ((key & pmask) == prefix) {
                            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                             sycl::access::address_space::local_space> a(hist[(key >> shift) & 255u]);
                            a.fetch_add(1u);
                        }
                    }
                    sycl::group_barrier(grp);
                    if (lid == 0) {
                        uint32_t above = 0;
                        int b = 255;
                        for (; b > 0; --b) {
                            if (above + hist[b] >= want) break;
                            above += hist[b];
                        }
                        st[0] = prefix | ((uint32_t)b << shift);
                        st[1] = want - above;
                    }
                    sycl::group_barrier(grp);
                    prefix = st[0];
                    want = st[1];
                    pmask |= 255u << shift;
                    sycl::group_barrier(grp);
                }
                // prefix = key of the top_g-th largest score; take `want` ties at it, lowest index first.
                int tie_base = 0, sel_base = 0;
                for (int base = 0; base < n_vis; base += Q4X_SEL_WG) {
                    const int g = base + lid;
                    const bool valid = g < n_vis;
                    const uint32_t key = valid ? keyf(sc[g]) : 0u;
                    const int is_gt = (valid && key > prefix) ? 1 : 0;
                    const int is_tie = (valid && key == prefix) ? 1 : 0;
                    const int tie_rank = tie_base + sycl::exclusive_scan_over_group(grp, is_tie, sycl::plus<int>());
                    const int flag = (is_gt || (is_tie && tie_rank < (int)want)) ? 1 : 0;
                    const int pos = sel_base + sycl::exclusive_scan_over_group(grp, flag, sycl::plus<int>());
                    if (flag) {
#pragma unroll
                        for (int i = 0; i < Q4X_KPOOL; ++i) out[Q4X_KPOOL * pos + i] = Q4X_KPOOL * g + i;
                    }
                    tie_base += sycl::reduce_over_group(grp, is_tie, sycl::plus<int>());
                    sel_base += sycl::reduce_over_group(grp, flag, sycl::plus<int>());
                }
            });
        });
        return 0;
    } Q4X_CATCH("qwen4exp idx select")
}

// ---------------------------------------------------------------------------
// 5. Sparse paged GQA attention over the selected cells (decode m = 1, prefill m > 1).
//    q [m, n_heads, 256] f32 (normed + roped), K/V paged bf16 pools (row stride
//    kv_stride elements, kv head h at h*256, same block table as entry 1),
//    sel [m, ld_sel] from entry 4.  out [m, n_heads, 256] f32 = softmax(scale q.K) V.
//    Scratch: part_acc [m, n_heads, max_chunks, 256] f32 and part_ml
//    [m, n_heads, max_chunks, 2] f32, max_chunks = ceil((4*top_g+3)/64).
//    n_heads = 12 * n_kv (qwen4exp GQA group).
// ---------------------------------------------------------------------------
extern "C" LAIATH_API
int laiath_qwen4exp_sparse_fa_m(
    const float* q, const uint16_t* k_pool, const uint16_t* v_pool, const int32_t* block_table,
    int fa_rank, int n_blocks, int page_size, int kv_stride,
    const int32_t* sel, int ld_sel, int pos_start, int m, int top_g,
    int n_heads, int n_kv, float scale, float* out, float* part_acc, float* part_ml)
{
    if (!q4x_pool_ok(n_blocks, page_size, pos_start, m)) return -4;
    if (top_g <= 0 || ld_sel < Q4X_KPOOL * top_g + Q4X_KPOOL - 1) return -4;
    if (n_kv <= 0 || n_heads != Q4X_GQA * n_kv || kv_stride < n_kv * Q4X_HD) return -4;
    if (m == 0) return 0;
    try {
        auto& queue = get_queue();
        const int max_chunks = (Q4X_KPOOL * top_g + Q4X_KPOOL - 1 + Q4X_CHUNK - 1) / Q4X_CHUNK;
        const int n_hp = n_heads / Q4X_QH;
        const size_t n_items = (size_t)m * n_hp * max_chunks;
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>(n_items), [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                const int c = (int)(idx[0] % max_chunks);
                const size_t rest = idx[0] / max_chunks;
                const int hp = (int)(rest % n_hp);
                const int t = (int)(rest / n_hp);
                const int ns = q4x_n_sel(pos_start + t, top_g);
                const int j0 = c * Q4X_CHUNK;
                if (j0 >= ns) return;
                const int j1 = (j0 + Q4X_CHUNK) < ns ? (j0 + Q4X_CHUNK) : ns;
                const int h0 = hp * Q4X_QH;
                const int kvh = h0 / Q4X_GQA;
                const size_t pidx0 = ((size_t)t * n_heads + h0) * max_chunks + c;
                q4x_sparse_fa_chunk<Q4X_QH>(
                    q + (size_t)t * n_heads * Q4X_HD, h0, k_pool, v_pool,
                    block_table, fa_rank, n_blocks, page_size, kv_stride, kvh,
                    sel + (size_t)t * ld_sel, j0, j1, scale,
                    part_acc, part_ml, pidx0, (size_t)max_chunks);
            });
        });
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>((size_t)m * n_heads), [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                const int t = (int)(idx[0] / n_heads);
                const int ns = q4x_n_sel(pos_start + t, top_g);
                const int nc = (ns + Q4X_CHUNK - 1) / Q4X_CHUNK;
                const size_t pb = idx[0] * max_chunks;
                float mx = Q4X_NEG_INF;
#pragma unroll 1
                for (int c = 0; c < nc; ++c) { const float mc = part_ml[(pb + c) * 2]; mx = mx > mc ? mx : mc; }
                simd<float, Q4X_HD> o = 0.0f;
                float l = 0.0f;
#pragma unroll 1
                for (int c = 0; c < nc; ++c) {
                    const float w = esimd::exp(simd<float, 1>(part_ml[(pb + c) * 2] - mx))[0];
                    l += part_ml[(pb + c) * 2 + 1] * w;
                    o += q4x_load_f32<Q4X_HD>(part_acc + (pb + c) * Q4X_HD) * w;
                }
                // ns >= 1 for every token (p + 1 >= 1 cells are visible), so nc >= 1 and the
                // max chunk contributes w = 1: l > 0 on every valid input. Explicit guard for
                // the empty-sum case.
                o = o * (l > 0.0f ? 1.0f / l : 0.0f);
                q4x_store_f32<Q4X_HD>(out + idx[0] * Q4X_HD, o);
            });
        });
        return 0;
    } Q4X_CATCH("qwen4exp sparse fa")
}

// ---------------------------------------------------------------------------
// 3b. v2 idx score (fa_indexer_prefill, LAIATH_Q4M_IDX_V2): same per-(t, g, h) arithmetic as laiath_qwen4exp_idx_score_m; the block-table rows of the
// work-item's groups come from one gather and every K row load is issued before the first dot product.
extern "C" LAIATH_API
int laiath_qwen4exp_idx_score2_m(
    const float* q, const uint16_t* idx_pool, const int32_t* block_table,
    int fa_rank, int n_blocks, int page_size, int pos_start, int m,
    float* scores, int ld_s)
{
    if (!q4x_pool_ok(n_blocks, page_size, pos_start, m)) return -4;
    if (m == 0) return 0;
    const int n_vis_max = (pos_start + m) / Q4X_KPOOL;
    if (ld_s < n_vis_max || ld_s <= 0) return -4;
    if (n_vis_max == 0) return 0;
    try {
        auto& queue = get_queue();
        constexpr int G = 16;
        const int n_gt = (n_vis_max + G - 1) / G;
        const float sc = 1.0f / sycl::sqrt((float)Q4X_IDX_D);
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>((size_t)m * n_gt), [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                const int t = (int)(idx[0] / n_gt);
                const int gt = (int)(idx[0] % n_gt);
                const int n_vis = (pos_start + t + 1) / Q4X_KPOOL;
                const int g0 = gt * G;
                if (g0 >= n_vis) return;
                const int ng = (n_vis - g0) < G ? (n_vis - g0) : G;
                // rows of cells 4g+3, g = g0 + i (clamped to the last valid group: loads stay in range)
                simd<int32_t, G> gi(0, 1);
                simd<int32_t, G> g = g0 + gi;
                g.merge(simd<int32_t, G>(g0 + ng - 1), gi >= ng);
                simd<int32_t, G> pos = g * Q4X_KPOOL + 3;
                simd<int32_t, G> page = pos / page_size;
                simd<int32_t, G> slot = pos - page * page_size;
                simd<int32_t, G> bt = gather<int32_t, G>(block_table, simd<uint32_t, G>(page) * (uint32_t)sizeof(int32_t));
                simd<uint32_t, G> row = simd<uint32_t, G>((uint32_t)fa_rank * (uint32_t)n_blocks + simd<uint32_t, G>(bt)) * (uint32_t)page_size + simd<uint32_t, G>(slot);
                simd<uint16_t, G * Q4X_IDX_D> K;
#pragma unroll
                for (int i = 0; i < G; ++i)
                    K.template select<Q4X_IDX_D, 1>(i * Q4X_IDX_D) =
                        block_load<uint16_t, Q4X_IDX_D>(idx_pool + (size_t)row[i] * Q4X_IDX_ROW + Q4X_IDX_D);
                simd<float, Q4X_IDX_H * Q4X_IDX_D> Q =
                    q4x_load_f32<Q4X_IDX_H * Q4X_IDX_D>(q + (size_t)t * Q4X_IDX_H * Q4X_IDX_D);
                simd<float, G> out;
#pragma unroll 1
                for (int i = 0; i < G; ++i) {
                    simd<uint32_t, Q4X_IDX_D> u = convert<uint32_t>(simd<uint16_t, Q4X_IDX_D>(K.template select<Q4X_IDX_D, 1>(i * Q4X_IDX_D)));
                    u = u << 16;
                    simd<float, Q4X_IDX_D> k = u.template bit_cast_view<float>();
                    float s = 0.0f;
#pragma unroll
                    for (int hh = 0; hh < Q4X_IDX_H; ++hh) {
                        simd<float, Q4X_IDX_D> pr = Q.template select<Q4X_IDX_D, 1>(hh * Q4X_IDX_D) * k;
                        const float d = reduce<float>(pr, std::plus<>());
                        s += d > 0.0f ? d : 0.0f;
                    }
                    out[i] = s * sc;
                }
                float* dst = scores + (size_t)t * ld_s + g0;
                if (ng == G) {
#pragma unroll
                    for (int i = 0; i < G; ++i) dst[i] = out[i];
                } else {
                    for (int i = 0; i < ng; ++i) dst[i] = out[i];
                }
            });
        });
        return 0;
    } Q4X_CATCH("qwen4exp idx score2")
}

// ---------------------------------------------------------------------------
// 3c. v3 idx score (q4m_dec I3, LAIATH_Q4M_IDX_V3=1): bitwise equal to laiath_qwen4exp_idx_score2_m. Same products and
// the same halving-tree order as reduce<float, 128> (64, 32, 16 | 8, 4, 2, 1), but the last four levels run on the
// [16 groups][16 partials] matrix with 2D regions (8 + 4 + 2 + 1 full-width SIMD16 adds for all 16 groups instead
// of 4 narrow horizontal adds per group), and relu / head sum / scale are vectorized over the 16 groups.
extern "C" LAIATH_API
int laiath_qwen4exp_idx_score3_m(
    const float* q, const uint16_t* idx_pool, const int32_t* block_table,
    int fa_rank, int n_blocks, int page_size, int pos_start, int m,
    float* scores, int ld_s)
{
    if (!q4x_pool_ok(n_blocks, page_size, pos_start, m)) return -4;
    if (m == 0) return 0;
    const int n_vis_max = (pos_start + m) / Q4X_KPOOL;
    if (ld_s < n_vis_max || ld_s <= 0) return -4;
    if (n_vis_max == 0) return 0;
    try {
        auto& queue = get_queue();
        constexpr int G = 16;
        const int n_gt = (n_vis_max + G - 1) / G;
        const float sc = 1.0f / sycl::sqrt((float)Q4X_IDX_D);
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>((size_t)m * n_gt), [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                const int t = (int)(idx[0] / n_gt);
                const int gt = (int)(idx[0] % n_gt);
                const int n_vis = (pos_start + t + 1) / Q4X_KPOOL;
                const int g0 = gt * G;
                if (g0 >= n_vis) return;
                const int ng = (n_vis - g0) < G ? (n_vis - g0) : G;
                simd<int32_t, G> gi(0, 1);
                simd<int32_t, G> g = g0 + gi;
                g.merge(simd<int32_t, G>(g0 + ng - 1), gi >= ng);
                simd<int32_t, G> pos = g * Q4X_KPOOL + 3;
                simd<int32_t, G> page = pos / page_size;
                simd<int32_t, G> slot = pos - page * page_size;
                simd<int32_t, G> bt = gather<int32_t, G>(block_table, simd<uint32_t, G>(page) * (uint32_t)sizeof(int32_t));
                simd<uint32_t, G> row = simd<uint32_t, G>((uint32_t)fa_rank * (uint32_t)n_blocks + simd<uint32_t, G>(bt)) * (uint32_t)page_size + simd<uint32_t, G>(slot);
                simd<uint16_t, G * Q4X_IDX_D> K;
#pragma unroll
                for (int i = 0; i < G; ++i)
                    K.template select<Q4X_IDX_D, 1>(i * Q4X_IDX_D) =
                        block_load<uint16_t, Q4X_IDX_D>(idx_pool + (size_t)row[i] * Q4X_IDX_ROW + Q4X_IDX_D);
                simd<float, Q4X_IDX_H * Q4X_IDX_D> Q =
                    q4x_load_f32<Q4X_IDX_H * Q4X_IDX_D>(q + (size_t)t * Q4X_IDX_H * Q4X_IDX_D);
                simd<float, G> s = 0.0f;
#pragma unroll
                for (int hh = 0; hh < Q4X_IDX_H; ++hh) {
                    simd<float, G * 16> P;   // [group][16 partials]
#pragma unroll 4
                    for (int i = 0; i < G; ++i) {
                        simd<uint32_t, Q4X_IDX_D> u = convert<uint32_t>(simd<uint16_t, Q4X_IDX_D>(K.template select<Q4X_IDX_D, 1>(i * Q4X_IDX_D)));
                        u = u << 16;
                        simd<float, Q4X_IDX_D> k = u.template bit_cast_view<float>();
                        simd<float, Q4X_IDX_D> pr = Q.template select<Q4X_IDX_D, 1>(hh * Q4X_IDX_D) * k;
                        simd<float, 64> a64 = pr.template select<64, 1>(0) + pr.template select<64, 1>(64);
                        simd<float, 32> a32 = a64.template select<32, 1>(0) + a64.template select<32, 1>(32);
                        P.template select<16, 1>(i * 16) = a32.template select<16, 1>(0) + a32.template select<16, 1>(16);
                    }
                    auto Pm = P.template bit_cast_view<float, G, 16>();
                    simd<float, G * 8> a8 = Pm.template select<G, 1, 8, 1>(0, 0) + Pm.template select<G, 1, 8, 1>(0, 8);
                    auto a8m = a8.template bit_cast_view<float, G, 8>();
                    simd<float, G * 4> a4 = a8m.template select<G, 1, 4, 1>(0, 0) + a8m.template select<G, 1, 4, 1>(0, 4);
                    auto a4m = a4.template bit_cast_view<float, G, 4>();
                    simd<float, G * 2> a2 = a4m.template select<G, 1, 2, 1>(0, 0) + a4m.template select<G, 1, 2, 1>(0, 2);
                    simd<float, G> d = a2.template select<G, 2>(0) + a2.template select<G, 2>(1);
                    simd<float, G> r = 0.0f;
                    r.merge(d, d > 0.0f);
                    s += r;
                }
                simd<float, G> out = s * sc;
                float* dst = scores + (size_t)t * ld_s + g0;
                if (ng == G && (((uintptr_t)dst) & 15) == 0) {
                    block_store<float, G>(dst, out);
                } else {
                    for (int i = 0; i < ng; ++i) dst[i] = out[i];
                }
            });
        });
        return 0;
    } Q4X_CATCH("qwen4exp idx score3")
}

// ---------------------------------------------------------------------------
// 3d. DPAS idx score (q4m_dec I4, LAIATH_Q4M_IDX_DPAS=<variant>): the fp32 query is split into TERMS bf16 terms
// (q = hi + lo [+ lo2] + r, each term the RNE bf16 of the remaining residual, |r| <= 2^-17 |q| for 2 terms,
// 2^-25 |q| for 3), the bf16 keys are exact, every term x key product is exact in fp32 and DPAS accumulates in fp32
// (smallest term first). Precision-preserving (no downcast of an operand), but NOT bitwise vs score2 (different
// accumulation order) -> selection may differ only where scores are near-equal. Work item = TPI tokens x up to
// NBW 16-group blocks: A = q terms [TPI tokens x 4 heads rows][16 d] (built once per work item), B = 16 key rows as
// VNNI from one u32 x 8 gather per 16 d (lane = group row: SOA = VNNI, dpas-operand-patterns pattern 3),
// acc [(token, head)][16 groups] -> relu + head sum (same order as score2) -> scale.
namespace {
using q4x_bf16 = sycl::ext::oneapi::bfloat16;
namespace q4x_xe = sycl::ext::intel::experimental::esimd;
template <int N>
ESIMD_INLINE simd<uint16_t, N> q4x_rne_bf16(simd<float, N> v) {
    simd<uint32_t, N> u = v.template bit_cast_view<uint32_t>();
    simd<uint32_t, N> r = (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
    return convert<uint16_t>(r);
}
template <int N>
ESIMD_INLINE simd<float, N> q4x_bf16_f32(simd<uint16_t, N> h) {
    simd<uint32_t, N> u = convert<uint32_t>(h);
    u = u << 16;
    return u.template bit_cast_view<float>();
}
template <int TERMS, int TPI, int CB>
int q4x_idx_score_dpas(const float* q, const uint16_t* idx_pool, const int32_t* block_table, int fa_rank,
                       int n_blocks, int page_size, int pos_start, int m, float* scores, int ld_s, int n_vis_max) {
    constexpr int G = 16, NBW = 8, WG = 16, RC = 4 * TPI, NC = Q4X_IDX_D / 16;
    const int n_ti = (m + TPI - 1) / TPI;
    const int n_ti_pad = (n_ti + WG - 1) / WG * WG;
    const int n_blk = (n_vis_max + G - 1) / G;
    const int n_br = (n_blk + NBW - 1) / NBW;
    const float sc = 1.0f / sycl::sqrt((float)Q4X_IDX_D);
    get_queue().submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t)n_br * n_ti_pad, WG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const int gid = (int)it.get_global_id(0);
            const int ti = gid % n_ti_pad, br = gid / n_ti_pad;
            if (ti >= n_ti) return;
            const int t0 = ti * TPI;
            int nv[TPI];
            int nvmax = 0;
#pragma unroll
            for (int j = 0; j < TPI; ++j) {
                nv[j] = (t0 + j < m) ? (pos_start + t0 + j + 1) / Q4X_KPOOL : 0;
                nvmax = nv[j] > nvmax ? nv[j] : nvmax;
            }
            const int b_beg = br * NBW;
            if (b_beg * G >= nvmax) return;
            const int b_end_all = (nvmax + G - 1) / G;
            const int b_end = b_end_all < b_beg + NBW ? b_end_all : b_beg + NBW;
            // A operand: [term][chunk][row = j * 4 + head][16 d] bf16 bits
            simd<uint16_t, TERMS * NC * RC * 16> A;
#pragma unroll
            for (int j = 0; j < TPI; ++j) {
                const int tj = (t0 + j < m) ? t0 + j : m - 1;
#pragma unroll
                for (int hh = 0; hh < Q4X_IDX_H; ++hh) {   // per head (128 fp32): small live set while A fills up
                    simd<float, Q4X_IDX_D> x = q4x_load_f32<Q4X_IDX_D>(q + ((size_t)tj * Q4X_IDX_H + hh) * Q4X_IDX_D);
#pragma unroll
                    for (int tm = 0; tm < TERMS; ++tm) {
                        simd<uint16_t, Q4X_IDX_D> hb = q4x_rne_bf16<Q4X_IDX_D>(x);
                        if (tm + 1 < TERMS) x = x - q4x_bf16_f32<Q4X_IDX_D>(hb);   // exact residual
#pragma unroll
                        for (int c = 0; c < NC; ++c)
                            A.template select<16, 1>(((tm * NC + c) * RC + j * 4 + hh) * 16) = hb.template select<16, 1>(c * 16);
                    }
                }
            }
            const uint32_t* pool32 = (const uint32_t*)idx_pool;
#pragma unroll 1
            for (int b = b_beg; b < b_end; ++b) {
                const int g0 = b * G;
                const int ngv = (nvmax - g0) < G ? (nvmax - g0) : G;
                simd<int32_t, G> gi(0, 1);
                simd<int32_t, G> g = g0 + gi;
                g.merge(simd<int32_t, G>(g0 + ngv - 1), gi >= ngv);
                simd<int32_t, G> pos = g * Q4X_KPOOL + 3;
                simd<int32_t, G> page = pos / page_size;
                simd<int32_t, G> slot = pos - page * page_size;
                simd<int32_t, G> bt = gather<int32_t, G>(block_table, simd<uint32_t, G>(page) * (uint32_t)sizeof(int32_t));
                simd<uint32_t, G> row = simd<uint32_t, G>((uint32_t)fa_rank * (uint32_t)n_blocks + simd<uint32_t, G>(bt)) * (uint32_t)page_size + simd<uint32_t, G>(slot);
                simd<uint32_t, G> off = row * (uint32_t)(Q4X_IDX_ROW * 2) + (uint32_t)(Q4X_IDX_D * 2);
                simd<float, RC * 16> acc = 0.0f;
                // keys in CB-chunk batches (CB gathers in flight, then their dpas): bounds the B registers (no spill)
#pragma unroll
                for (int c0 = 0; c0 < NC; c0 += CB) {
                    simd<uint32_t, 128 * CB> bk;
#pragma unroll
                    for (int c = 0; c < CB; ++c)
                        bk.template select<128, 1>(c * 128) = q4x_xe::lsc_gather<uint32_t, 8, q4x_xe::lsc_data_size::u32,
                            q4x_xe::cache_hint::cached, q4x_xe::cache_hint::cached, 16, uint32_t>(pool32, off + (uint32_t)((c0 + c) * 32));
#pragma unroll
                    for (int c = 0; c < CB; ++c) {
                        simd<uint32_t, 128> bc = bk.template select<128, 1>(c * 128);
                        simd<q4x_bf16, 256> bb = bc.template bit_cast_view<q4x_bf16>();
#pragma unroll
                        for (int tm = TERMS - 1; tm >= 0; --tm) {
                            simd<uint16_t, RC * 16> a = A.template select<RC * 16, 1>((tm * NC + c0 + c) * RC * 16);
                            simd<q4x_bf16, RC * 16> aa = a.template bit_cast_view<q4x_bf16>();
                            acc = xmx::dpas<8, RC, float, float, q4x_bf16, q4x_bf16>(acc, bb, aa);
                        }
                    }
                }
#pragma unroll
                for (int j = 0; j < TPI; ++j) {
                    if (g0 >= nv[j]) continue;
                    simd<float, G> s = 0.0f;
#pragma unroll
                    for (int hh = 0; hh < Q4X_IDX_H; ++hh) {
                        simd<float, G> d = acc.template select<G, 1>((j * 4 + hh) * 16);
                        simd<float, G> r = 0.0f;
                        r.merge(d, d > 0.0f);
                        s += r;
                    }
                    simd<float, G> out = s * sc;
                    const int n = (nv[j] - g0) < G ? (nv[j] - g0) : G;
                    float* dst = scores + (size_t)(t0 + j) * ld_s + g0;
                    if (n == G && (((uintptr_t)dst) & 15) == 0) {
                        block_store<float, G>(dst, out);
                    } else {
                        for (int i = 0; i < n; ++i) dst[i] = out[i];
                    }
                }
            }
        });
    });
    return 0;
}
} // namespace

// variant = 10 * TERMS + TPI: 22 (default), 21, 31, 32.
extern "C" LAIATH_API
int laiath_qwen4exp_idx_score4_m(
    const float* q, const uint16_t* idx_pool, const int32_t* block_table,
    int fa_rank, int n_blocks, int page_size, int pos_start, int m,
    float* scores, int ld_s, int variant)
{
    if (!q4x_pool_ok(n_blocks, page_size, pos_start, m)) return -4;
    if (m == 0) return 0;
    const int n_vis_max = (pos_start + m) / Q4X_KPOOL;
    if (ld_s < n_vis_max || ld_s <= 0) return -4;
    if (n_vis_max == 0) return 0;
    try {
        switch (variant) {
        case 22: return q4x_idx_score_dpas<2, 2, 4>(q, idx_pool, block_table, fa_rank, n_blocks, page_size, pos_start, m, scores, ld_s, n_vis_max);
        case 21: return q4x_idx_score_dpas<2, 1, 8>(q, idx_pool, block_table, fa_rank, n_blocks, page_size, pos_start, m, scores, ld_s, n_vis_max);
        case 32: return q4x_idx_score_dpas<3, 2, 1>(q, idx_pool, block_table, fa_rank, n_blocks, page_size, pos_start, m, scores, ld_s, n_vis_max);
        case 31: return q4x_idx_score_dpas<3, 1, 4>(q, idx_pool, block_table, fa_rank, n_blocks, page_size, pos_start, m, scores, ld_s, n_vis_max);
        default: return -4;
        }
    } Q4X_CATCH("qwen4exp idx score4")
}

// ---------------------------------------------------------------------------
// 4b. v2 top-group selection: entry 4 with the lane-0 serial bin scan replaced by a group scan (same result).
// ---------------------------------------------------------------------------
extern "C" LAIATH_API
int laiath_qwen4exp_idx_select2_m(
    const float* scores, int ld_s, int pos_start, int m, int top_g,
    int32_t* sel, int ld_sel)
{
    if (pos_start < 0 || m < 0 || top_g <= 0) return -4;
    if (ld_sel < Q4X_KPOOL * top_g + Q4X_KPOOL - 1) return -4;
    if (m == 0) return 0;
    if (ld_s < (pos_start + m) / Q4X_KPOOL) return -4;
    try {
        auto& queue = get_queue();
        queue.submit([&](sycl::handler& h) {
            sycl::local_accessor<uint32_t, 1> hist(sycl::range<1>(256), h);
            sycl::local_accessor<uint32_t, 1> st(sycl::range<1>(4), h);   // prefix, want
            h.parallel_for(sycl::nd_range<1>((size_t)m * Q4X_SEL_WG, Q4X_SEL_WG), [=](sycl::nd_item<1> it) {
                const int t = (int)it.get_group(0);
                const int lid = (int)it.get_local_id(0);
                auto grp = it.get_group();
                const int p = pos_start + t;
                const int n_vis = (p + 1) / Q4X_KPOOL;
                const int n_tail = (p + 1) % Q4X_KPOOL;
                int32_t* out = sel + (size_t)t * ld_sel;
                const float* sc = scores + (size_t)t * ld_s;
                const int k = n_vis < top_g ? n_vis : top_g;
                if (lid < n_tail) out[Q4X_KPOOL * k + lid] = Q4X_KPOOL * n_vis + lid;
                if (n_vis <= top_g) {
                    for (int c = lid; c < Q4X_KPOOL * n_vis; c += Q4X_SEL_WG) out[c] = c;
                    return;
                }
                auto keyf = [](float v) -> uint32_t {
                    const uint32_t u = sycl::bit_cast<uint32_t>(v);
                    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
                };
                uint32_t prefix = 0, pmask = 0, want = (uint32_t)top_g;
                for (int shift = 24; shift >= 0; shift -= 8) {
                    hist[lid] = 0;   // Q4X_SEL_WG == 256 bins
                    sycl::group_barrier(grp);
                    for (int g = lid; g < n_vis; g += Q4X_SEL_WG) {
                        const uint32_t key = keyf(sc[g]);
                        if ((key & pmask) == prefix) {
                            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                             sycl::access::address_space::local_space> a(hist[(key >> shift) & 255u]);
                            a.fetch_add(1u);
                        }
                    }
                    sycl::group_barrier(grp);
                    {
                        // = the lane-0 scan from bin 255 down: b = the largest bin >= 1 with above(b) + hist[b] >=
                        // want (above(b) = sum of the bins over b), else b = 0 with above = sum of bins 255..1.
                        const int bb = 255 - lid;
                        const uint32_t cnt = hist[bb];
                        const uint32_t incl = sycl::inclusive_scan_over_group(grp, cnt, sycl::plus<uint32_t>());
                        const int hit = (bb >= 1 && incl >= want) ? lid : Q4X_SEL_WG;
                        const int l = sycl::reduce_over_group(grp, hit, sycl::minimum<int>());
                        if (lid == (l < Q4X_SEL_WG ? l : Q4X_SEL_WG - 1)) {
                            // Hit lane l or, without a hit, lane 255 (= bin 0): above = bins over this lane's bin.
                            const uint32_t above = incl - cnt;
                            st[0] = prefix | ((uint32_t)(l < Q4X_SEL_WG ? bb : 0) << shift);
                            st[1] = want - above;
                        }
                    }
                    sycl::group_barrier(grp);
                    prefix = st[0];
                    want = st[1];
                    pmask |= 255u << shift;
                    sycl::group_barrier(grp);
                }
                // prefix = key of the top_g-th largest score; take `want` ties at it, lowest index first.
                int tie_base = 0, sel_base = 0;
                for (int base = 0; base < n_vis; base += Q4X_SEL_WG) {
                    const int g = base + lid;
                    const bool valid = g < n_vis;
                    const uint32_t key = valid ? keyf(sc[g]) : 0u;
                    const int is_gt = (valid && key > prefix) ? 1 : 0;
                    const int is_tie = (valid && key == prefix) ? 1 : 0;
                    const int tie_rank = tie_base + sycl::exclusive_scan_over_group(grp, is_tie, sycl::plus<int>());
                    const int flag = (is_gt || (is_tie && tie_rank < (int)want)) ? 1 : 0;
                    const int pos = sel_base + sycl::exclusive_scan_over_group(grp, flag, sycl::plus<int>());
                    if (flag) {
#pragma unroll
                        for (int i = 0; i < Q4X_KPOOL; ++i) out[Q4X_KPOOL * pos + i] = Q4X_KPOOL * g + i;
                    }
                    tie_base += sycl::reduce_over_group(grp, is_tie, sycl::plus<int>());
                    sel_base += sycl::reduce_over_group(grp, flag, sycl::plus<int>());
                }
            });
        });
        return 0;
    } Q4X_CATCH("qwen4exp idx select2")
}
