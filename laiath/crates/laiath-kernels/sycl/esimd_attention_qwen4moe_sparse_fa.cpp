// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// qwen4moe sparse paged GQA attention with a runtime GQA group
// (task 12-05-qwen4-35b-a3b-s1-quality, kd/KD1-design.md Part C, entry E3).
//
// Reuse rationale: `laiath_qwen4exp_sparse_fa_m`
// (esimd_attention_qwen4exp_indexer.cpp) hard-codes Q4X_GQA = 12 (24 q heads /
// 2 kv heads) and returns -4 for Qwen4-35B-A3B (16 q heads / 2 kv heads, GQA 8).
// That entry is dispatched by Flash Next and may not be edited (plan section 9,
// separation rule), so this file is a mechanical copy with new symbols
// (q4m_ prefix, anonymous namespace). The ONLY changes are:
//   - the GQA group is a runtime value gqa = n_heads / n_kv ("n_heads = gqa * n_kv,
//     gqa even"), validated at the entry; kvh = h0 / gqa;
//   - the QH static_assert no longer references a fixed GQA (QH power of two <= 4).
// Everything else (split-K chunk 64, tile 16, QH 2, combine order, determinism)
// is unchanged, so for n_heads = 24, n_kv = 2 this entry is byte-identical to the
// Flash Next entry (that is its test oracle).
//
// Layout / scratch / return codes are those of laiath_qwen4exp_sparse_fa_m:
//   q [m, n_heads, 256] f32, K/V paged bf16 pools (row stride kv_stride elements,
//   kv head h at h*256), sel [m, ld_sel], out [m, n_heads, 256] f32.
//   Scratch: part_acc [m, n_heads, max_chunks, 256] f32, part_ml [m, n_heads,
//   max_chunks, 2] f32, max_chunks = ceil((4*top_g+3)/64).

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdio>
#include <cstdint>
#include <functional>
#include <limits>
#include "ffi.h"

namespace esimd = sycl::ext::intel::esimd;
using namespace sycl::ext::intel::esimd;

extern sycl::queue& get_queue();

namespace {

constexpr int Q4M_KPOOL = 4;        // cells per pooled group
constexpr int Q4M_HD = 256;         // attention head dim
constexpr int Q4M_QH = 2;           // q heads per sparse-FA work-item
constexpr int Q4M_CHUNK = 64;       // selected cells per split-K partial
constexpr int Q4M_TILE = 16;        // cells per online-softmax tile
constexpr float Q4M_NEG_INF = -std::numeric_limits<float>::infinity();

inline size_t q4m_row(const int32_t* bt, int fa_rank, int n_blocks, int page_size, int pos) {
    const int page = pos / page_size;
    const int slot = pos - page * page_size;
    return ((size_t)fa_rank * (size_t)n_blocks + (size_t)bt[page]) * (size_t)page_size + (size_t)slot;
}

// N bf16 (u16) -> f32, loaded in 128-element (256 B) pieces.
template <int N>
ESIMD_INLINE simd<float, N> q4m_load_bf16(const uint16_t* p) {
    static_assert(N % 128 == 0, "q4m_load_bf16: N must be a multiple of 128");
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
ESIMD_INLINE simd<float, N> q4m_load_f32(const float* p) {
    static_assert(N % 64 == 0, "q4m_load_f32: N must be a multiple of 64");
    simd<float, N> out;
#pragma unroll
    for (int i = 0; i < N; i += 64) out.template select<64, 1>(i) = block_load<float, 64>(p + i);
    return out;
}

template <int N>
ESIMD_INLINE void q4m_store_f32(float* p, simd<float, N> v) {
    static_assert(N % 64 == 0, "q4m_store_f32: N must be a multiple of 64");
#pragma unroll
    for (int i = 0; i < N; i += 64) block_store<float, 64>(p + i, v.template select<64, 1>(i));
}

// Selected cells for the token at position p (top_g groups cap).
inline int q4m_n_sel(int p, int top_g) {
    const int n_vis = (p + 1) / Q4M_KPOOL;
    return Q4M_KPOOL * (n_vis < top_g ? n_vis : top_g) + (p + 1) % Q4M_KPOOL;
}

// Sparse FA split-K partial for QH q heads of one token over cells
// [j0, j1) of its selected list.  acc is unnormalised; (m, l) per head.
template <int QH>
ESIMD_INLINE void q4m_sparse_fa_chunk(
    const float* q_tok, int h0, const uint16_t* k_pool, const uint16_t* v_pool,
    const int32_t* bt, int fa_rank, int n_blocks, int page_size, int kv_stride, int kvh,
    const int32_t* sel_tok, int j0, int j1, float scale,
    float* part_acc, float* part_ml, size_t part_idx0, size_t part_stride_h)
{
    // Negative control target: QH must be a power of two in (0, 4]; the entry
    // additionally requires QH | gqa at run time.
    static_assert(QH > 0 && QH <= 4 && (QH & (QH - 1)) == 0,
                  "q4m_sparse_fa_chunk: QH must be a power of two <= 4");

    simd<float, QH * Q4M_HD> Q;
#pragma unroll
    for (int qh = 0; qh < QH; ++qh)
        Q.template select<Q4M_HD, 1>(qh * Q4M_HD) = q4m_load_f32<Q4M_HD>(q_tok + (size_t)(h0 + qh) * Q4M_HD);

    simd<float, QH * Q4M_HD> acc = 0.0f;
    simd<float, QH> mrun = Q4M_NEG_INF;
    simd<float, QH> lrun = 0.0f;
    const size_t kv_off = (size_t)kvh * Q4M_HD;

#pragma unroll 1
    for (int jt = j0; jt < j1; jt += Q4M_TILE) {
        const int nv = (j1 - jt) < Q4M_TILE ? (j1 - jt) : Q4M_TILE;
        simd<uint32_t, Q4M_TILE> rows;
        simd<float, QH * Q4M_TILE> s;
#pragma unroll
        for (int jj = 0; jj < Q4M_TILE; ++jj) {
            const int j = jt + (jj < nv ? jj : nv - 1);   // clamp: never read past the list
            const int cell = sel_tok[j];
            const uint32_t r = (uint32_t)q4m_row(bt, fa_rank, n_blocks, page_size, cell);
            rows[jj] = r;
            simd<float, Q4M_HD> kr = q4m_load_bf16<Q4M_HD>(k_pool + (size_t)r * kv_stride + kv_off);
#pragma unroll
            for (int qh = 0; qh < QH; ++qh) {
                simd<float, Q4M_HD> pr = Q.template select<Q4M_HD, 1>(qh * Q4M_HD) * kr;
                const float d = reduce<float>(pr, std::plus<>());
                s[qh * Q4M_TILE + jj] = jj < nv ? d * scale : Q4M_NEG_INF;
            }
        }
        simd<float, QH * Q4M_TILE> p;
#pragma unroll
        for (int qh = 0; qh < QH; ++qh) {
            simd<float, Q4M_TILE> sh = s.template select<Q4M_TILE, 1>(qh * Q4M_TILE);
            const float mt = hmax<float>(sh);
            const float mo = mrun[qh];
            const float mn = mo > mt ? mo : mt;
            const float alpha = esimd::exp(simd<float, 1>(mo - mn))[0];
            simd<float, Q4M_TILE> ph = esimd::exp(sh - mn);
            lrun[qh] = lrun[qh] * alpha + reduce<float>(ph, std::plus<>());
            mrun[qh] = mn;
            acc.template select<Q4M_HD, 1>(qh * Q4M_HD) *= alpha;
            p.template select<Q4M_TILE, 1>(qh * Q4M_TILE) = ph;
        }
#pragma unroll
        for (int jj = 0; jj < Q4M_TILE; ++jj) {
            if (jj < nv) {
                simd<float, Q4M_HD> vr = q4m_load_bf16<Q4M_HD>(v_pool + (size_t)rows[jj] * kv_stride + kv_off);
#pragma unroll
                for (int qh = 0; qh < QH; ++qh) {
                    const float pj = p[qh * Q4M_TILE + jj];
                    acc.template select<Q4M_HD, 1>(qh * Q4M_HD) += pj * vr;
                }
            }
        }
    }
#pragma unroll
    for (int qh = 0; qh < QH; ++qh) {
        const size_t pi = part_idx0 + (size_t)qh * part_stride_h;
        q4m_store_f32<Q4M_HD>(part_acc + pi * Q4M_HD, acc.template select<Q4M_HD, 1>(qh * Q4M_HD));
        part_ml[pi * 2 + 0] = mrun[qh];
        part_ml[pi * 2 + 1] = lrun[qh];
    }
}

#ifdef LAIATH_QWEN4MOE_FA_NEGCTRL
// Negative-control build (KD1 design Part C): compiling this TU with
// -DLAIATH_QWEN4MOE_FA_NEGCTRL must fail on the QH static_assert above.
template void q4m_sparse_fa_chunk<3>(const float*, int, const uint16_t*, const uint16_t*,
    const int32_t*, int, int, int, int, int, const int32_t*, int, int, float,
    float*, float*, size_t, size_t);
#endif

bool q4m_pool_ok(int n_blocks, int page_size, int pos_start, int m) {
    if (n_blocks <= 0 || page_size <= 0 || (page_size % Q4M_KPOOL) != 0) return false;
    if (pos_start < 0 || m < 0) return false;
    if (m > 0 && (pos_start + m - 1) / page_size >= n_blocks) return false;
    return true;
}

#define Q4M_CATCH(tag)                                                              \
    catch (const sycl::exception& e) {                                              \
        std::fprintf(stderr, "[LAIATH] " tag " error: %s\n", e.what()); return -1;  \
    } catch (const std::exception& e) {                                             \
        std::fprintf(stderr, "[LAIATH] " tag " error: %s\n", e.what()); return -2;  \
    } catch (...) {                                                                 \
        std::fprintf(stderr, "[LAIATH] " tag " unknown foreign exception\n"); return -3; \
    }

} // namespace

extern "C" LAIATH_API
int laiath_qwen4moe_sparse_fa_m(
    const float* q, const uint16_t* k_pool, const uint16_t* v_pool, const int32_t* block_table,
    int fa_rank, int n_blocks, int page_size, int kv_stride,
    const int32_t* sel, int ld_sel, int pos_start, int m, int top_g,
    int n_heads, int n_kv, float scale, float* out, float* part_acc, float* part_ml)
{
    if (!q4m_pool_ok(n_blocks, page_size, pos_start, m)) return -4;
    if (top_g <= 0 || ld_sel < Q4M_KPOOL * top_g + Q4M_KPOOL - 1) return -4;
    if (n_kv <= 0 || n_heads % n_kv != 0 || ((n_heads / n_kv) % Q4M_QH) != 0 ||
        kv_stride < n_kv * Q4M_HD) return -4;
    if (m == 0) return 0;
    try {
        auto& queue = get_queue();
        const int gqa = n_heads / n_kv;
        const int max_chunks = (Q4M_KPOOL * top_g + Q4M_KPOOL - 1 + Q4M_CHUNK - 1) / Q4M_CHUNK;
        const int n_hp = n_heads / Q4M_QH;
        const size_t n_items = (size_t)m * n_hp * max_chunks;
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>(n_items), [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                const int c = (int)(idx[0] % max_chunks);
                const size_t rest = idx[0] / max_chunks;
                const int hp = (int)(rest % n_hp);
                const int t = (int)(rest / n_hp);
                const int ns = q4m_n_sel(pos_start + t, top_g);
                const int j0 = c * Q4M_CHUNK;
                if (j0 >= ns) return;
                const int j1 = (j0 + Q4M_CHUNK) < ns ? (j0 + Q4M_CHUNK) : ns;
                const int h0 = hp * Q4M_QH;
                const int kvh = h0 / gqa;
                const size_t pidx0 = ((size_t)t * n_heads + h0) * max_chunks + c;
                q4m_sparse_fa_chunk<Q4M_QH>(
                    q + (size_t)t * n_heads * Q4M_HD, h0, k_pool, v_pool,
                    block_table, fa_rank, n_blocks, page_size, kv_stride, kvh,
                    sel + (size_t)t * ld_sel, j0, j1, scale,
                    part_acc, part_ml, pidx0, (size_t)max_chunks);
            });
        });
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>((size_t)m * n_heads), [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                const int t = (int)(idx[0] / n_heads);
                const int ns = q4m_n_sel(pos_start + t, top_g);
                const int nc = (ns + Q4M_CHUNK - 1) / Q4M_CHUNK;
                const size_t pb = idx[0] * max_chunks;
                float mx = Q4M_NEG_INF;
#pragma unroll 1
                for (int c = 0; c < nc; ++c) { const float mc = part_ml[(pb + c) * 2]; mx = mx > mc ? mx : mc; }
                simd<float, Q4M_HD> o = 0.0f;
                float l = 0.0f;
#pragma unroll 1
                for (int c = 0; c < nc; ++c) {
                    const float w = esimd::exp(simd<float, 1>(part_ml[(pb + c) * 2] - mx))[0];
                    l += part_ml[(pb + c) * 2 + 1] * w;
                    o += q4m_load_f32<Q4M_HD>(part_acc + (pb + c) * Q4M_HD) * w;
                }
                // ns >= 1 for every token (p + 1 >= 1 cells are visible), so nc >= 1 and the
                // max chunk contributes w = 1: l > 0 on every valid input. Explicit guard for
                // the empty-sum case.
                o = o * (l > 0.0f ? 1.0f / l : 0.0f);
                q4m_store_f32<Q4M_HD>(out + idx[0] * Q4M_HD, o);
            });
        });
        return 0;
    } Q4M_CATCH("qwen4moe sparse fa")
}
