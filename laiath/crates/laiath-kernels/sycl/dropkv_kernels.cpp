// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// ============================================================================
// dropkv_kernels.cpp -- DropKV (issue 1639, task 10-20-dropkv-ar-27b) kernels.
//
// KD1 laiath_dropkv_score_paged_bf16  (plan.md C-3 rev., DA-3)
//   Per FA-layer call, WRITES scores[n_kv][kv_len] (no accumulation):
//     scores[g][j] = sum_{h in G*g .. G*g+G-1} sum_{t : j < kv_len-(w-1-t)}
//                    r(t,h,j)^2 * ||a(t,h) - v_j(g)||^2
//     p(t,h,j) = softmax_j( scale * q(t,h) . k_j(g) ) over the keys visible to
//                query t, i.e. j in [0, kv_len - (w-1-t))
//     r        = p / max(1 - p, 1e-6)
//   q_win / a_win are f32 [w, n_heads, 256] (token-major, the SDP input and the
//   pre-gate SDP output); K/V are the bf16 paged pool of THIS FA layer
//   (Option X: the caller pre-offsets k_pool / v_pool to the layer slice, as
//   every paged reader does). Pool row of key j:
//     block_table[j / page_size] * page_size + j % page_size,
//   row stride n_kv * 256 u16, head g at column g * 256.
//   Limits: head_dim == 256, n_heads % n_kv == 0, (n_heads/n_kv) * w <= 64,
//   kv_len >= w. `scratch` is laiath_dropkv_score_scratch_bytes(kv_len, n_kv)
//   device bytes (a buffer sized for the largest kv_len serves every call).
//   All pointers are device (USM) pointers.
//
//   Numerics. 1 - p is formed WITHOUT the 1 - e/l cancellation: per row the
//   softmax state is (m, so) with so = sum over visible keys of exp(x - m)
//   EXCLUDING exactly one key that attains m, so l = 1 + so and
//     1 - p_j = (l - e_j) / l = (so + (1 - e_j)) / l,   e_j = exp(x_j - m) <= 1
//   where both terms are >= 0 and 1 - e_j uses a Taylor form near 0. This holds
//   for every j (for a non-max j, so already contains e_j). ||a - v||^2 is the
//   direct sum of squared differences (no ||a||^2 - 2a.v + ||v||^2 expansion,
//   which cancels exactly where p -> 1 and r is large).
//
//   Launches (in-order get_queue(), no host sync, no atomics, no SLM):
//     S1 stats  : thread per (g, KPT1-key chunk): online (m, so) for all
//                 R = G*w rows -> scratch partials
//     S2 merge  : work-item per (g, row): sequential merge over chunks (fixed
//                 order) -> scratch final stats
//     S3 score  : thread per (g, KPT2-key chunk): recompute logits, p, r, the
//                 squared distance, fixed-order lane reduce -> scores
//   Every output element is written by exactly one thread with a fixed
//   reduction order, so the result is run-to-run bit-exact.
//
//   Dispatch tier: this ESIMD path is the only implementation (no scalar /
//   SYCL-JIT fallback, no shape tiers); out-of-contract shapes return < 0.
//   f32 vector FMA, not DPAS: bf16/fp16 DPAS inputs for Q cost ~1e-3 relative
//   on p, which the 1e-3 score contract cannot absorb. LNL (Arc 140V) per FA
//   layer call, w=8: 1.0 ms @ kv 1000, ~3 ms @ 8200, ~9 ms @ 32000.
//
// KD2 laiath_kv_move_tokens_paged_bf16  (plan.md C-4 rev., DA-4)
//   For each move i: (kv_head, src, dst) = moves[3i..3i+3]; copies the 256-elt
//   (head_dim) K and V segments of slot src to slot dst, inside one FA layer's
//   pre-offset pool slice. Host contract: per kv_head every src >= L' > every
//   dst and all distinct, so no move reads a segment another move writes:
//   order-free, bit-exact. Invalid entries (head/slot/block out of range) are
//   skipped, never written.
// ============================================================================

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdio>
#include <cstdint>
#include <cstddef>
#include <limits>
#include "ffi.h"

namespace esimd = sycl::ext::intel::esimd;
using esimd::simd;
using esimd::simd_mask;

extern sycl::queue& get_queue();

namespace dropkv {

constexpr int HD   = 256;  // head_dim (only shape supported)
constexpr int RMAX = 64;   // max rows (G * w) per KV head
// Chunk sizes: LNL (Arc 140V) sweep, kv_len 1000/8200/32000/37888 x w 3/8:
// KPT1 64 / KPT2 16 was the best or within 3% of the best at every point.
constexpr int KPT1 = 64;   // keys per S1 thread
constexpr int KB1  = 4;    // keys held in GRF per S1 step (4 x 256 f32 = 64 GRF)
constexpr int KPT2 = 16;   // keys per S3 thread
constexpr int KB2  = 2;    // keys (K and V) held in GRF per S3 step (64 GRF)
static_assert(KPT1 % KB1 == 0, "KPT1 must be a multiple of KB1");
static_assert(KPT2 % KB2 == 0, "KPT2 must be a multiple of KB2");
static_assert(HD % 64 == 0, "HD must be a multiple of the 64-element load");
static_assert(RMAX % 16 == 0 && RMAX <= 64, "RMAX lanes");

inline int n_chunks1(int kv_len) { return (kv_len + KPT1 - 1) / KPT1; }

// Scratch floats: S1 partials [n_kv][n_chunks1][2][RMAX] + final [n_kv][2][RMAX].
inline size_t scratch_floats(int kv_len, int n_kv) {
    return ((size_t)n_kv * (size_t)n_chunks1(kv_len) + (size_t)n_kv)
           * (size_t)(2 * RMAX);
}

// Pool element offset of (key j, head g) in the layer slice; block id clamped
// into [0, n_pool) so a bad table entry can never read outside the pool.
inline size_t kv_off(const int32_t* bt, int page, int n_pool, int n_kv,
                     int j, int g) SYCL_ESIMD_FUNCTION {
    const int pg = j / page;
    simd<int32_t, 1> b = esimd::block_load<int32_t, 1>(bt + pg);
    int blk = b[0];
    blk = blk < 0 ? 0 : (blk >= n_pool ? n_pool - 1 : blk);
    const size_t row = (size_t)blk * (size_t)page + (size_t)(j - pg * page);
    return row * (size_t)(n_kv * HD) + (size_t)g * HD;
}

inline simd<float, HD> load_bf16_row(const uint16_t* p) SYCL_ESIMD_FUNCTION {
    simd<float, HD> out;
#pragma unroll
    for (int c = 0; c < HD / 64; c++) {
        simd<uint16_t, 64> raw = esimd::block_load<uint16_t, 64>(p + c * 64);
        simd<uint32_t, 64> u = raw;
        u = u << 16;
        out.template select<64, 1>(c * 64) = u.template bit_cast_view<float>();
    }
    return out;
}

// Row r of the R = G*w rows of KV head g: r = hl * w + t, head h = g*G + hl.
inline size_t row_off(int r, int w, int G, int g, int n_heads) SYCL_ESIMD_FUNCTION {
    const int hl = r / w;
    const int t  = r - hl * w;
    return ((size_t)t * (size_t)n_heads + (size_t)(g * G + hl)) * HD;
}

// vis[r] = number of keys row r sees; 0 for padding rows (r >= R).
inline simd<int, RMAX> row_vis(int R, int w, int kv_len) SYCL_ESIMD_FUNCTION {
    simd<int, RMAX> lane(0, 1);
    simd<int, RMAX> hl = lane / w;
    simd<int, RMAX> t  = lane - hl * w;
    simd<int, RMAX> vis = kv_len - (w - 1) + t;
    vis.merge(simd<int, RMAX>(0), lane >= R);
    return vis;
}

}  // namespace dropkv

extern "C" LAIATH_API
size_t laiath_dropkv_score_scratch_bytes(int kv_len, int n_kv) {
    if (kv_len <= 0 || n_kv <= 0) return 0;
    return dropkv::scratch_floats(kv_len, n_kv) * sizeof(float);
}

extern "C" LAIATH_API
int laiath_dropkv_score_paged_bf16(
    const float*    q_win,
    const float*    a_win,
    const uint16_t* k_pool,
    const uint16_t* v_pool,
    const int32_t*  block_table,
    int             page_size,
    int             total_pool_blocks,
    int             kv_len,
    int             w,
    int             n_heads,
    int             n_kv,
    int             head_dim,
    float           scale,
    float*          scores,
    float*          scratch)
{
    using namespace dropkv;
    if (!q_win || !a_win || !k_pool || !v_pool || !block_table || !scores || !scratch)
        return -1;
    if (head_dim != HD) return -2;
    if (n_kv <= 0 || n_heads <= 0 || n_heads % n_kv != 0) return -3;
    if (w <= 0 || kv_len < w) return -4;
    const int G = n_heads / n_kv;
    const int R = G * w;
    if (R > RMAX) return -5;
    if (page_size <= 0 || total_pool_blocks <= 0) return -6;

    const int nch1 = n_chunks1(kv_len);
    const int nch2 = (kv_len + KPT2 - 1) / KPT2;
    float* part  = scratch;
    float* stats = scratch + (size_t)n_kv * (size_t)nch1 * (2 * RMAX);

    try {
        auto& q = get_queue();

        // ---- S1: per-chunk online softmax state (m, so) for every row ----
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>((size_t)n_kv * nch1),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                const int tid = (int)idx[0];
                const int g = tid / nch1;
                const int c = tid - g * nch1;
                const int j_begin = c * KPT1;
                const int j_end = (j_begin + KPT1 < kv_len) ? j_begin + KPT1 : kv_len;
                const simd<int, RMAX> vis = row_vis(R, w, kv_len);

                simd<float, RMAX> m  = -std::numeric_limits<float>::infinity();
                simd<float, RMAX> so = -1.0f;   // empty: (1 + so) == 0

                for (int j0 = j_begin; j0 < j_end; j0 += KB1) {
                    simd<float, HD> kf[KB1];
#pragma unroll
                    for (int kb = 0; kb < KB1; kb++) {
                        int jj = j0 + kb;
                        jj = jj < kv_len ? jj : kv_len - 1;   // clamp the tail load
                        kf[kb] = load_bf16_row(
                            k_pool + kv_off(block_table, page_size, total_pool_blocks, n_kv, jj, g));
                    }
                    simd<float, RMAX> xs[KB1];
#pragma unroll
                    for (int kb = 0; kb < KB1; kb++) xs[kb] = 0.0f;

                    for (int r = 0; r < R; r++) {
                        const float* qr = q_win + row_off(r, w, G, g, n_heads);
                        simd<float, 16> acc[KB1];
#pragma unroll
                        for (int kb = 0; kb < KB1; kb++) acc[kb] = 0.0f;
#pragma unroll
                        for (int cc = 0; cc < HD / 64; cc++) {
                            simd<float, 64> q64 = esimd::block_load<float, 64>(qr + cc * 64);
#pragma unroll
                            for (int s = 0; s < 4; s++) {
#pragma unroll
                                for (int kb = 0; kb < KB1; kb++) {
                                    acc[kb] += q64.template select<16, 1>(s * 16)
                                             * kf[kb].template select<16, 1>(cc * 64 + s * 16);
                                }
                            }
                        }
#pragma unroll
                        for (int kb = 0; kb < KB1; kb++)
                            xs[kb][r] = scale * esimd::reduce<float>(acc[kb], std::plus<>());
                    }

#pragma unroll
                    for (int kb = 0; kb < KB1; kb++) {
                        const int key = j0 + kb;
                        simd_mask<RMAX> on = vis > key;    // vis <= kv_len, so key < kv_len too
                        simd<float, RMAX> x = xs[kb];
                        simd_mask<RMAX> up = x > m;
                        simd<float, RMAX> so_up = (so + 1.0f) * esimd::exp(m - x);
                        simd<float, RMAX> so_in = so + esimd::exp(x - m);
                        simd<float, RMAX> so_n = so_in;
                        so_n.merge(so_up, up);
                        simd<float, RMAX> m_n = esimd::max(m, x);
                        so.merge(so_n, on);
                        m.merge(m_n, on);
                    }
                }
                float* dst = part + (size_t)tid * (2 * RMAX);
                esimd::block_store<float, RMAX>(dst, m);
                esimd::block_store<float, RMAX>(dst + RMAX, so);
            });
        });

        // ---- S2: merge the chunk partials of each (g, row) in chunk order ----
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>((size_t)n_kv * RMAX), [=](sycl::id<1> idx) {
                const int g = (int)idx[0] / RMAX;
                const int r = (int)idx[0] - g * RMAX;
                const float NINF = -std::numeric_limits<float>::infinity();
                float m = NINF, so = -1.0f;
                for (int c = 0; c < nch1; c++) {
                    const float* p = part + ((size_t)g * nch1 + c) * (2 * RMAX);
                    const float mb = p[r], sb = p[RMAX + r];
                    if (mb == NINF) continue;
                    if (m == NINF) { m = mb; so = sb; continue; }
                    if (m >= mb) {
                        so = so + (sb + 1.0f) * sycl::exp(mb - m);
                    } else {
                        so = sb + (so + 1.0f) * sycl::exp(m - mb);
                        m = mb;
                    }
                }
                float* st = stats + (size_t)g * (2 * RMAX);
                st[r] = m;
                st[RMAX + r] = so;
            });
        });

        // ---- S3: per-key score ----
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>((size_t)n_kv * nch2),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                const int tid = (int)idx[0];
                const int g = tid / nch2;
                const int c = tid - g * nch2;
                const int j_begin = c * KPT2;
                const simd<int, RMAX> vis = row_vis(R, w, kv_len);
                const float* st = stats + (size_t)g * (2 * RMAX);
                const simd<float, RMAX> m  = esimd::block_load<float, RMAX>(st);
                const simd<float, RMAX> so = esimd::block_load<float, RMAX>(st + RMAX);
                // Rows with no visible key (padding) have so == -1 -> l == 0;
                // they are masked by vis, keep the division finite anyway.
                simd<float, RMAX> l = so + 1.0f;
                l.merge(simd<float, RMAX>(1.0f), l <= 0.0f);
                const simd<float, RMAX> inv_l = 1.0f / l;

                simd<float, KPT2> sc = 0.0f;
                for (int jb = 0; jb < KPT2; jb += KB2) {
                    simd<float, HD> kf[KB2], vf[KB2];
#pragma unroll
                    for (int kb = 0; kb < KB2; kb++) {
                        int jj = j_begin + jb + kb;
                        jj = jj < kv_len ? jj : kv_len - 1;
                        const size_t off = kv_off(block_table, page_size, total_pool_blocks, n_kv, jj, g);
                        kf[kb] = load_bf16_row(k_pool + off);
                        vf[kb] = load_bf16_row(v_pool + off);
                    }
                    simd<float, RMAX> xs[KB2], ds[KB2];
#pragma unroll
                    for (int kb = 0; kb < KB2; kb++) { xs[kb] = 0.0f; ds[kb] = 0.0f; }

                    for (int r = 0; r < R; r++) {
                        const size_t ro = row_off(r, w, G, g, n_heads);
                        const float* qr = q_win + ro;
                        const float* ar = a_win + ro;
                        simd<float, 16> ax[KB2], ad[KB2];
#pragma unroll
                        for (int kb = 0; kb < KB2; kb++) { ax[kb] = 0.0f; ad[kb] = 0.0f; }
#pragma unroll
                        for (int cc = 0; cc < HD / 64; cc++) {
                            simd<float, 64> q64 = esimd::block_load<float, 64>(qr + cc * 64);
                            simd<float, 64> a64 = esimd::block_load<float, 64>(ar + cc * 64);
#pragma unroll
                            for (int s = 0; s < 4; s++) {
#pragma unroll
                                for (int kb = 0; kb < KB2; kb++) {
                                    ax[kb] += q64.template select<16, 1>(s * 16)
                                            * kf[kb].template select<16, 1>(cc * 64 + s * 16);
                                    simd<float, 16> dd = a64.template select<16, 1>(s * 16)
                                            - vf[kb].template select<16, 1>(cc * 64 + s * 16);
                                    ad[kb] += dd * dd;
                                }
                            }
                        }
#pragma unroll
                        for (int kb = 0; kb < KB2; kb++) {
                            xs[kb][r] = scale * esimd::reduce<float>(ax[kb], std::plus<>());
                            ds[kb][r] = esimd::reduce<float>(ad[kb], std::plus<>());
                        }
                    }

#pragma unroll
                    for (int kb = 0; kb < KB2; kb++) {
                        const int key = j_begin + jb + kb;
                        simd_mask<RMAX> on = vis > key;
                        simd<float, RMAX> d = xs[kb] - m;
                        d.merge(simd<float, RMAX>(0.0f), d > 0.0f);
                        d.merge(simd<float, RMAX>(0.0f), !on);   // keep masked lanes finite
                        simd<float, RMAX> e = esimd::exp(d);
                        // 1 - e: Taylor near 0 (|d| < 1/32 -> error < 1e-9 rel), else direct.
                        simd<float, RMAX> ome_t =
                            -d * (1.0f + d * (0.5f + d * (1.0f / 6.0f + d * (1.0f / 24.0f))));
                        simd<float, RMAX> ome = 1.0f - e;
                        ome.merge(ome_t, d > -0.03125f);
                        simd<float, RMAX> omp = (so + ome) * inv_l;
                        simd<float, RMAX> p = e * inv_l;
                        simd<float, RMAX> rr = p / esimd::max(omp, simd<float, RMAX>(1e-6f));
                        // rr * (rr * D): keeps small scores out of the f32
                        // denormal range one step longer than (rr * rr) * D.
                        simd<float, RMAX> contrib = rr * (rr * ds[kb]);
                        contrib.merge(simd<float, RMAX>(0.0f), !on);
                        sc[jb + kb] = esimd::reduce<float>(contrib, std::plus<>());
                    }
                }
                simd<uint32_t, KPT2> offs(0, (uint32_t)sizeof(float));
                simd_mask<KPT2> keep = (simd<int, KPT2>(j_begin, 1)) < kv_len;
                esimd::scatter<float, KPT2>(scores + (size_t)g * kv_len + j_begin, offs, sc, keep);
            });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] dropkv_score_paged_bf16 error: %s\n", e.what());
        return -10;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] dropkv_score_paged_bf16 error: %s\n", e.what());
        return -11;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] dropkv_score_paged_bf16 unknown foreign exception\n");
        return -12;
    }
}

extern "C" LAIATH_API
int laiath_kv_move_tokens_paged_bf16(
    uint16_t*       k_pool,
    uint16_t*       v_pool,
    const int32_t*  block_table,
    int             page_size,
    int             total_pool_blocks,
    const int32_t*  moves,
    int             n_moves,
    int             n_kv,
    int             head_dim)
{
    if (n_moves == 0) return 0;
    if (n_moves < 0) return -4;
    if (!k_pool || !v_pool || !block_table || !moves) return -1;
    if (n_kv <= 0 || head_dim <= 0 || (head_dim & 1)) return -2;
    if (page_size <= 0 || total_pool_blocks <= 0) return -3;
    const int half = head_dim / 2;   // copy u32 pairs (segment base is 4-byte aligned)
    try {
        auto& q = get_queue();
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<2>((size_t)n_moves, (size_t)half), [=](sycl::id<2> id) {
                const int i = (int)id[0];
                const int e = (int)id[1];
                const int kvh = moves[3 * i + 0];
                const int src = moves[3 * i + 1];
                const int dst = moves[3 * i + 2];
                if (kvh < 0 || kvh >= n_kv || src < 0 || dst < 0) return;
                const int bs = block_table[src / page_size];
                const int bd = block_table[dst / page_size];
                if (bs < 0 || bs >= total_pool_blocks || bd < 0 || bd >= total_pool_blocks) return;
                const size_t stride = (size_t)n_kv * (size_t)head_dim;
                const size_t os = ((size_t)bs * page_size + (size_t)(src % page_size)) * stride
                                + (size_t)kvh * head_dim;
                const size_t od = ((size_t)bd * page_size + (size_t)(dst % page_size)) * stride
                                + (size_t)kvh * head_dim;
                const uint32_t* ks = reinterpret_cast<const uint32_t*>(k_pool + os);
                const uint32_t* vs = reinterpret_cast<const uint32_t*>(v_pool + os);
                uint32_t* kd = reinterpret_cast<uint32_t*>(k_pool + od);
                uint32_t* vd = reinterpret_cast<uint32_t*>(v_pool + od);
                kd[e] = ks[e];
                vd[e] = vs[e];
            });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] kv_move_tokens_paged_bf16 error: %s\n", e.what());
        return -10;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] kv_move_tokens_paged_bf16 error: %s\n", e.what());
        return -11;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] kv_move_tokens_paged_bf16 unknown foreign exception\n");
        return -12;
    }
}
