// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// LAIATH ESIMD DPAS Prefill Attention for Intel Xe2 iGPU.
//
// Uses XMX (DPAS 8×8) for QK^T and Score×V matrix multiplications.
// FP16 inputs → FP32 accumulation → FP32 output.
//
// Online softmax tiling (FlashAttention-style): processes K/V in N_TILE
// chunks with running max + rescale, removing the fixed MAX_SEQ limit.
// Register usage is O(M_TILE × head_dim) regardless of seq_k.
//
// IMPORTANT — Scope and Limitations:
//
//   This kernel (`laiath_gqa_attention_prefill_dpas`) is **prefill-only**.
//   It is designed for batched queries where seq_q >= M_TILE (typically 64+
//   tokens) and is invoked from the prefill/prefill_continuation paths
//   (forward.rs:1511).
//
//   The **decode path** (seq_q == 1, single new token) uses the scalar
//   attention kernel in `attention.cpp`, which has a hard
//   `#define MAX_SEQ_LEN 4096` limit (attention.cpp:26) on the key sequence
//   length due to local memory allocation for softmax weights.
//
//   Extending LAIATH beyond 4K context for decode requires writing a **new
//   ESIMD decode attention kernel** (seq_q=1, arbitrary seq_k) that avoids
//   the fixed local memory allocation. This kernel would:
//     - Use online softmax tiling (like this prefill kernel) to remove the
//       seq_k limit
//     - Be optimised for the seq_q=1 case (no M_TILE batching needed)
//     - Target Arc 140V / Battlemage (subgroup size 16)
//
//   Until such a kernel exists, the scalar path constrains decode to
//   seq_k <= 4096, and any KV cache compression scheme must operate within
//   this limit.

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdio>
#include <cmath>
#include <cfloat>
#include "ffi.h"

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using esimd::simd;
using esimd::block_load;

extern sycl::queue& get_queue();

static constexpr int M_TILE = 8;
static constexpr int N_TILE = 16;
static constexpr int K_TILE = 16;
static constexpr int MAX_HEAD_DIM = 256;

extern "C" LAIATH_API
int laiath_gqa_attention_prefill_dpas(
    const float* q, const float* k, const float* v, float* dst,
    int seq_q, int seq_k, int n_q_heads, int n_kv_heads, int head_dim,
    float scale, int q_start_pos)
{
    if (head_dim > 256) {
        std::fprintf(stderr, "[LAIATH] dpas attention: head_dim=%d > 256 unsupported\n", head_dim);
        return -1;
    }
    try {
        auto& queue = get_queue();

        const int m_tiles = (seq_q + M_TILE - 1) / M_TILE;
        const int n_groups = n_q_heads * m_tiles;
        const int heads_per_kv = n_q_heads / n_kv_heads;

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::range<1>(n_groups),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {

                const int gid = idx[0];
                const int qh = gid / m_tiles;
                const int mi = gid % m_tiles;
                const int kv_h = qh / heads_per_kv;
                const int m_base = mi * M_TILE;

                const int q_row_stride = n_q_heads * head_dim;
                const int k_row_stride = n_kv_heads * head_dim;
                const float* q_head = q + qh * head_dim;
                const float* k_head = k + kv_h * head_dim;
                const float* v_head = v + kv_h * head_dim;

                const int n_k_tiles = (seq_k + N_TILE - 1) / N_TILE;
                const int k_dim_tiles = head_dim / K_TILE;
                const int d_tiles = head_dim / N_TILE;

                // Online softmax state per query row:
                //   m_i[m] = running max of scores
                //   l_i[m] = running sum of exp(scores - m_i)
                float m_i[M_TILE];
                float l_i[M_TILE];
                for (int m = 0; m < M_TILE; m++) {
                    m_i[m] = -INFINITY;
                    l_i[m] = 0.0f;
                }

                // Output accumulator: [M_TILE, head_dim] in register tiles
                // Split into d_tiles groups of [M_TILE, N_TILE=16]
                // head_dim=256 → 16 tiles of 16 floats each = 256 per row
                // Total: M_TILE * head_dim = 8 * 256 = 2048 floats = 8KB
                float O_acc[M_TILE * MAX_HEAD_DIM];
                for (int i = 0; i < M_TILE * head_dim; i++) O_acc[i] = 0.0f;

                // ============================================================
                // Fused online softmax: iterate over K/V tiles
                // ============================================================
                for (int ni = 0; ni < n_k_tiles; ni++) {
                    int n_base = ni * N_TILE;

                    // --- Phase 1: QK^T for this K tile via DPAS ---
                    simd<float, M_TILE * N_TILE> qk_acc = 0.0f;

                    for (int ki = 0; ki < k_dim_tiles; ki++) {
                        int k_base = ki * K_TILE;

                        simd<sycl::half, M_TILE * K_TILE> a_tile = 0;
                        for (int m = 0; m < M_TILE && (m_base + m) < seq_q; m++) {
                            simd<float, 16> qf = block_load<float, 16>(
                                q_head + (m_base + m) * q_row_stride + k_base);
                            #pragma unroll
                            for (int kk = 0; kk < 16; kk++) {
                                a_tile[m * 16 + kk] = (sycl::half)qf[kk];
                            }
                        }

                        simd<uint32_t, 128> b_vnni = 0;
                        for (int n = 0; n < N_TILE && (n_base + n) < seq_k; n++) {
                            simd<float, 16> kf = block_load<float, 16>(
                                k_head + (n_base + n) * k_row_stride + k_base);
                            simd<sycl::half, 16> kh;
                            #pragma unroll
                            for (int kk = 0; kk < 16; kk++) kh[kk] = (sycl::half)kf[kk];
                            auto kp = kh.template bit_cast_view<uint32_t>();
                            #pragma unroll
                            for (int p = 0; p < 8; p++) {
                                b_vnni[p * 16 + n] = kp[p];
                            }
                        }

                        auto b_half = b_vnni.template bit_cast_view<sycl::half>();
                        simd<sycl::half, 256> b_tile = b_half.read();
                        qk_acc = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(
                            qk_acc, b_tile, a_tile);
                    }

                    // --- Phase 2: Online softmax update ---
                    // Extract scores [M_TILE, N_TILE], apply scale + causal mask,
                    // update running max and sum, compute P tile.
                    float S[M_TILE * N_TILE];
                    float P[M_TILE * N_TILE];

                    for (int m = 0; m < M_TILE; m++) {
                        int local_q = m_base + m;
                        int abs_q = q_start_pos + local_q;

                        if (local_q >= seq_q) {
                            for (int n = 0; n < N_TILE; n++) P[m * N_TILE + n] = 0.0f;
                            continue;
                        }

                        float row_max = -INFINITY;

                        // Scale + causal mask
                        for (int n = 0; n < N_TILE; n++) {
                            int abs_k = n_base + n;
                            float s;
                            if (abs_k >= seq_k || abs_k > abs_q) {
                                s = -INFINITY;
                            } else {
                                s = qk_acc[m * N_TILE + n] * scale;
                            }
                            S[m * N_TILE + n] = s;
                            if (s > row_max) row_max = s;
                        }

                        // Online softmax recurrence
                        float m_prev = m_i[m];
                        float m_new = (row_max > m_prev) ? row_max : m_prev;
                        float rescale = sycl::exp(m_prev - m_new);

                        float tile_sum = 0.0f;
                        for (int n = 0; n < N_TILE; n++) {
                            float p = sycl::exp(S[m * N_TILE + n] - m_new);
                            P[m * N_TILE + n] = p;
                            tile_sum += p;
                        }

                        // Rescale existing output accumulator
                        for (int d = 0; d < head_dim; d++) {
                            O_acc[m * head_dim + d] *= rescale;
                        }

                        m_i[m] = m_new;
                        l_i[m] = rescale * l_i[m] + tile_sum;
                    }

                    // --- Phase 3: P × V tile via DPAS, accumulate into O ---
                    for (int di = 0; di < d_tiles; di++) {
                        int d_base = di * N_TILE;
                        simd<float, M_TILE * N_TILE> pv_acc = 0.0f;

                        // P tile is [M_TILE, N_TILE], V tile is [N_TILE, N_TILE=16]
                        // But DPAS expects K_TILE=16 inner dim. N_TILE=16 = K_TILE, so
                        // we can do one DPAS: a=[M,16](P), b=[16,16](V_slice) → [M,16]

                        // a_tile from P: [M_TILE, K_TILE=16]
                        simd<sycl::half, M_TILE * K_TILE> a_tile = 0;
                        for (int m = 0; m < M_TILE; m++) {
                            #pragma unroll
                            for (int n = 0; n < N_TILE; n++) {
                                a_tile[m * K_TILE + n] = (sycl::half)P[m * N_TILE + n];
                            }
                        }

                        // b_tile from V: VNNI packed [N_TILE/2, N_TILE] pairs
                        simd<uint32_t, 128> b_vnni = 0;
                        for (int p = 0; p < 8; p++) {
                            int s0 = n_base + p * 2;
                            int s1 = n_base + p * 2 + 1;
                            if (s0 >= seq_k) break;

                            simd<float, 16> v0f = block_load<float, 16>(
                                v_head + s0 * k_row_stride + d_base);
                            simd<float, 16> v1f = (s1 < seq_k) ?
                                block_load<float, 16>(v_head + s1 * k_row_stride + d_base) :
                                simd<float, 16>(0.0f);

                            simd<sycl::half, 16> v0h, v1h;
                            #pragma unroll
                            for (int nn = 0; nn < 16; nn++) {
                                v0h[nn] = (sycl::half)v0f[nn];
                                v1h[nn] = (sycl::half)v1f[nn];
                            }

                            auto u0_16 = v0h.template bit_cast_view<uint16_t>();
                            auto u1_16 = v1h.template bit_cast_view<uint16_t>();
                            #pragma unroll
                            for (int nn = 0; nn < 16; nn++) {
                                b_vnni[p * 16 + nn] = ((uint32_t)u1_16[nn] << 16) | (uint32_t)u0_16[nn];
                            }
                        }

                        auto b_half = b_vnni.template bit_cast_view<sycl::half>();
                        simd<sycl::half, 256> b_tile = b_half.read();
                        pv_acc = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(
                            pv_acc, b_tile, a_tile);

                        // Accumulate into O
                        for (int m = 0; m < M_TILE; m++) {
                            #pragma unroll
                            for (int n = 0; n < N_TILE; n++) {
                                O_acc[m * head_dim + d_base + n] += pv_acc[m * N_TILE + n];
                            }
                        }
                    }
                } // end K/V tile loop

                // ============================================================
                // Finalize: O = O_acc / l_i
                // ============================================================
                float* dst_head = dst + qh * head_dim;
                for (int m = 0; m < M_TILE && (m_base + m) < seq_q; m++) {
                    float inv_l = 1.0f / l_i[m];
                    #pragma unroll
                    for (int d = 0; d < head_dim; d++) {
                        dst_head[(m_base + m) * q_row_stride + d] = O_acc[m * head_dim + d] * inv_l;
                    }
                }
            });
        }); // async — in-order queue
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] dpas attention error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] dpas attention error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] dpas attention unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// P2.2-g (2026-05-08):
// bf16-KV DPAS prefill.
//
// Same FlashAttention-style online-softmax tiling as
// `laiath_gqa_attention_prefill_dpas` above, but K/V are bf16 `uint16_t`
// storage. `IS_PAGED=true` reads via `block_table[(n_base+n)/page_size] *
// page_size + slot`; `IS_PAGED=false` is bit-identical to the pre-paging
// bf16 flat-shape.
//
// Q is f32 (matches the existing f32 prefill DPAS convention — the caller
// never quantizes Q). K/V bf16 bits are widened to f32 via `x << 16` before
// the fp16 DPAS convert, mirroring the bf16-KV decode kernel pattern
// (esimd_attention_int4.cpp:178-182).
//
// Separate TU-local body + FFI entries — the existing f32 kernel above is
// byte-unchanged (Option A additive).
//
// Used by the Phase 2.3 prefill-from-pos radix-hit suffix path once engine
// init picks the Paged variant.
// ============================================================================
namespace {

// Load 16 contiguous K/V elements at `base_ptr`. Under KV_IS_BF16=true the
// pointer is `const uint16_t*` reinterpreted; we load u16 and widen via
// `u32 << 16` (bf16 bit pattern is the top 16 bits of the corresponding
// f32, so this is lossless). Under KV_IS_BF16=false the pointer is f32
// and we direct block_load it.
template <bool KV_IS_BF16>
static inline simd<float, 16> load16_kv_prefill(const void* base_ptr) {
    if constexpr (KV_IS_BF16) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(base_ptr);
        simd<uint16_t, 16> raw = block_load<uint16_t, 16>(p);
        simd<uint32_t, 16> bits = raw;
        bits = bits << 16;
        return bits.template bit_cast_view<float>();
    } else {
        const float* p = reinterpret_cast<const float*>(base_ptr);
        return block_load<float, 16>(p);
    }
}

// Templated body — IS_PAGED: paged vs flat; KV_IS_BF16: bf16 vs f32 K/V
// storage. We instantiate (IS_PAGED=false, KV=bf16)
// and (IS_PAGED=true, KV=bf16) only; the f32 variants are unused (f32
// flat remains the original `laiath_gqa_attention_prefill_dpas` body
// above, untouched).
template <bool IS_PAGED>
int dpas_prefill_body_bf16(
    sycl::queue& queue,
    const float*    q,
    const uint16_t* k,
    const uint16_t* v,
    const uint16_t* kv_pool_k,
    const uint16_t* kv_pool_v,
    const int32_t*  block_table,
    int             page_size,
    float* dst,
    int seq_q, int seq_k, int n_q_heads, int n_kv_heads, int head_dim,
    float scale, int q_start_pos)
{
    const int m_tiles      = (seq_q + M_TILE - 1) / M_TILE;
    const int n_groups     = n_q_heads * m_tiles;
    const int heads_per_kv = n_q_heads / n_kv_heads;

    try {
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::range<1>(n_groups),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {

                const int gid = idx[0];
                const int qh = gid / m_tiles;
                const int mi = gid % m_tiles;
                const int kv_h = qh / heads_per_kv;
                const int m_base = mi * M_TILE;

                const int q_row_stride = n_q_heads * head_dim;
                const int k_row_stride = n_kv_heads * head_dim;
                const float* q_head = q + qh * head_dim;
                // Typed bf16 base pointers. Flat-mode uses `k`/`v`; paged-mode
                // uses `kv_pool_k`/`kv_pool_v`. Compiler DCEs the unused path
                // under monomorphisation.
                const uint16_t* k_head = IS_PAGED
                    ? kv_pool_k + kv_h * head_dim
                    : k + kv_h * head_dim;
                const uint16_t* v_head = IS_PAGED
                    ? kv_pool_v + kv_h * head_dim
                    : v + kv_h * head_dim;

                const int n_k_tiles = (seq_k + N_TILE - 1) / N_TILE;
                const int k_dim_tiles = head_dim / K_TILE;
                const int d_tiles = head_dim / N_TILE;

                float m_i[M_TILE];
                float l_i[M_TILE];
                for (int m = 0; m < M_TILE; m++) {
                    m_i[m] = -INFINITY;
                    l_i[m] = 0.0f;
                }

                float O_acc[M_TILE * MAX_HEAD_DIM];
                for (int i = 0; i < M_TILE * head_dim; i++) O_acc[i] = 0.0f;

                // ============================================================
                // Fused online softmax: iterate over K/V tiles
                // ============================================================
                for (int ni = 0; ni < n_k_tiles; ni++) {
                    int n_base = ni * N_TILE;

                    // --- Phase 1: QK^T for this K tile via DPAS ---
                    simd<float, M_TILE * N_TILE> qk_acc = 0.0f;

                    for (int ki = 0; ki < k_dim_tiles; ki++) {
                        int k_base = ki * K_TILE;

                        simd<sycl::half, M_TILE * K_TILE> a_tile = 0;
                        for (int m = 0; m < M_TILE && (m_base + m) < seq_q; m++) {
                            simd<float, 16> qf = block_load<float, 16>(
                                q_head + (m_base + m) * q_row_stride + k_base);
                            #pragma unroll
                            for (int kk = 0; kk < 16; kk++) {
                                a_tile[m * 16 + kk] = (sycl::half)qf[kk];
                            }
                        }

                        simd<uint32_t, 128> b_vnni = 0;
                        // Per-slot K-load. Under IS_PAGED=true the row index
                        // is `block_table[(n_base+n)/page_size] * page_size +
                        // (n_base+n)%page_size`. `page_size >= N_TILE` is
                        // enforced at FFI entry, so an N_TILE straddles at
                        // most one page boundary — cache `blk_id` and reload
                        // only on page crossing.
                        int cached_blk_idx_k = -1;
                        int cached_blk_id_k = 0;
                        for (int n = 0; n < N_TILE && (n_base + n) < seq_k; n++) {
                            size_t row;
                            if constexpr (IS_PAGED) {
                                const int abs_n = n_base + n;
                                const int blk_idx = abs_n / page_size;
                                const int slot    = abs_n - blk_idx * page_size;
                                if (blk_idx != cached_blk_idx_k) {
                                    simd<int32_t, 1> bt = block_load<int32_t, 1>(
                                        block_table + blk_idx);
                                    cached_blk_id_k = bt[0];
                                    cached_blk_idx_k = blk_idx;
                                }
                                row = (size_t)cached_blk_id_k * (size_t)page_size
                                    + (size_t)slot;
                            } else {
                                row = (size_t)(n_base + n);
                            }
                            simd<float, 16> kf = load16_kv_prefill<true>(
                                k_head + row * k_row_stride + k_base);
                            simd<sycl::half, 16> kh;
                            #pragma unroll
                            for (int kk = 0; kk < 16; kk++) kh[kk] = (sycl::half)kf[kk];
                            auto kp = kh.template bit_cast_view<uint32_t>();
                            #pragma unroll
                            for (int p = 0; p < 8; p++) {
                                b_vnni[p * 16 + n] = kp[p];
                            }
                        }

                        auto b_half = b_vnni.template bit_cast_view<sycl::half>();
                        simd<sycl::half, 256> b_tile = b_half.read();
                        qk_acc = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(
                            qk_acc, b_tile, a_tile);
                    }

                    // --- Phase 2: Online softmax update ---
                    float S[M_TILE * N_TILE];
                    float P[M_TILE * N_TILE];

                    for (int m = 0; m < M_TILE; m++) {
                        int local_q = m_base + m;
                        int abs_q = q_start_pos + local_q;

                        if (local_q >= seq_q) {
                            for (int n = 0; n < N_TILE; n++) P[m * N_TILE + n] = 0.0f;
                            continue;
                        }

                        float row_max = -INFINITY;
                        for (int n = 0; n < N_TILE; n++) {
                            int abs_k = n_base + n;
                            float s;
                            if (abs_k >= seq_k || abs_k > abs_q) {
                                s = -INFINITY;
                            } else {
                                s = qk_acc[m * N_TILE + n] * scale;
                            }
                            S[m * N_TILE + n] = s;
                            if (s > row_max) row_max = s;
                        }

                        float m_prev = m_i[m];
                        float m_new = (row_max > m_prev) ? row_max : m_prev;
                        float rescale = sycl::exp(m_prev - m_new);

                        float tile_sum = 0.0f;
                        for (int n = 0; n < N_TILE; n++) {
                            float p = sycl::exp(S[m * N_TILE + n] - m_new);
                            P[m * N_TILE + n] = p;
                            tile_sum += p;
                        }

                        for (int d = 0; d < head_dim; d++) {
                            O_acc[m * head_dim + d] *= rescale;
                        }

                        m_i[m] = m_new;
                        l_i[m] = rescale * l_i[m] + tile_sum;
                    }

                    // --- Phase 3: P × V tile via DPAS, accumulate into O ---
                    for (int di = 0; di < d_tiles; di++) {
                        int d_base = di * N_TILE;
                        simd<float, M_TILE * N_TILE> pv_acc = 0.0f;

                        simd<sycl::half, M_TILE * K_TILE> a_tile = 0;
                        for (int m = 0; m < M_TILE; m++) {
                            #pragma unroll
                            for (int n = 0; n < N_TILE; n++) {
                                a_tile[m * K_TILE + n] = (sycl::half)P[m * N_TILE + n];
                            }
                        }

                        // Per-slot V-load with the same page-crossing cache
                        // policy as the K phase. Pairs (s0, s1) are VNNI-
                        // packed — when they land in different pages the
                        // cache reload happens on s1 and is amortized across
                        // the subsequent 7 pairs in the same tile.
                        simd<uint32_t, 128> b_vnni = 0;
                        int cached_blk_idx_v = -1;
                        int cached_blk_id_v = 0;
                        for (int p = 0; p < 8; p++) {
                            int s0 = n_base + p * 2;
                            int s1 = n_base + p * 2 + 1;
                            if (s0 >= seq_k) break;

                            size_t row0;
                            if constexpr (IS_PAGED) {
                                const int blk_idx0 = s0 / page_size;
                                const int slot0    = s0 - blk_idx0 * page_size;
                                if (blk_idx0 != cached_blk_idx_v) {
                                    simd<int32_t, 1> bt = block_load<int32_t, 1>(
                                        block_table + blk_idx0);
                                    cached_blk_id_v = bt[0];
                                    cached_blk_idx_v = blk_idx0;
                                }
                                row0 = (size_t)cached_blk_id_v * (size_t)page_size
                                     + (size_t)slot0;
                            } else {
                                row0 = (size_t)s0;
                            }
                            simd<float, 16> v0f = load16_kv_prefill<true>(
                                v_head + row0 * k_row_stride + d_base);
                            simd<float, 16> v1f;
                            if (s1 < seq_k) {
                                size_t row1;
                                if constexpr (IS_PAGED) {
                                    const int blk_idx1 = s1 / page_size;
                                    const int slot1    = s1 - blk_idx1 * page_size;
                                    if (blk_idx1 != cached_blk_idx_v) {
                                        simd<int32_t, 1> bt = block_load<int32_t, 1>(
                                            block_table + blk_idx1);
                                        cached_blk_id_v = bt[0];
                                        cached_blk_idx_v = blk_idx1;
                                    }
                                    row1 = (size_t)cached_blk_id_v * (size_t)page_size
                                         + (size_t)slot1;
                                } else {
                                    row1 = (size_t)s1;
                                }
                                v1f = load16_kv_prefill<true>(
                                    v_head + row1 * k_row_stride + d_base);
                            } else {
                                v1f = simd<float, 16>(0.0f);
                            }

                            simd<sycl::half, 16> v0h, v1h;
                            #pragma unroll
                            for (int nn = 0; nn < 16; nn++) {
                                v0h[nn] = (sycl::half)v0f[nn];
                                v1h[nn] = (sycl::half)v1f[nn];
                            }

                            auto u0_16 = v0h.template bit_cast_view<uint16_t>();
                            auto u1_16 = v1h.template bit_cast_view<uint16_t>();
                            #pragma unroll
                            for (int nn = 0; nn < 16; nn++) {
                                b_vnni[p * 16 + nn] = ((uint32_t)u1_16[nn] << 16) | (uint32_t)u0_16[nn];
                            }
                        }

                        auto b_half = b_vnni.template bit_cast_view<sycl::half>();
                        simd<sycl::half, 256> b_tile = b_half.read();
                        pv_acc = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(
                            pv_acc, b_tile, a_tile);

                        for (int m = 0; m < M_TILE; m++) {
                            #pragma unroll
                            for (int n = 0; n < N_TILE; n++) {
                                O_acc[m * head_dim + d_base + n] += pv_acc[m * N_TILE + n];
                            }
                        }
                    }
                } // end K/V tile loop

                // Finalize: O = O_acc / l_i
                float* dst_head = dst + qh * head_dim;
                for (int m = 0; m < M_TILE && (m_base + m) < seq_q; m++) {
                    float inv_l = 1.0f / l_i[m];
                    #pragma unroll
                    for (int d = 0; d < head_dim; d++) {
                        dst_head[(m_base + m) * q_row_stride + d] = O_acc[m * head_dim + d] * inv_l;
                    }
                }
            });
        }); // async — in-order queue
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] dpas bf16 attention error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] dpas bf16 attention error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] dpas bf16 attention unknown foreign exception\n");
        return -3;
    }
}

} // namespace

// Paged bf16 DPAS prefill — NEW symbol (P2.2-g, A2 deliverable). This is the
// prefill variant used when `LAIATH_RADIX_CACHE=1` && a radix hit has rebinded
// the FA block_table to the shared pool for the suffix positions. Caller
// pre-offsets `kv_pool_k`/`kv_pool_v` to this FA layer's slice (Option X).
extern "C" LAIATH_API
int laiath_gqa_attention_prefill_dpas_bf16_paged(
    const float*    q,
    float*          dst,
    int seq_q, int seq_k, int n_q_heads, int n_kv_heads, int head_dim,
    float scale, int q_start_pos,
    const uint16_t* kv_pool_k,
    const uint16_t* kv_pool_v,
    const int32_t*  block_table,
    int             page_size,
    int             fa_layer_rank)
{
    if (head_dim > 256) {
        std::fprintf(stderr, "[LAIATH] dpas_bf16_paged: head_dim=%d > 256 unsupported\n", head_dim);
        return -1;
    }
    if (kv_pool_k == nullptr || kv_pool_v == nullptr) return -1;
    if (block_table == nullptr || page_size <= 0) return -1;
    // An N_TILE=16 slot tile must fit inside one page so the per-slot cache
    // hoist holds across at most one page boundary straddle.
    if (page_size < N_TILE) return -1;
    (void)fa_layer_rank;  // Option X reader: caller pre-offsets pools

    auto& queue = get_queue();
    return dpas_prefill_body_bf16<true>(
        queue, q, /*k=*/nullptr, /*v=*/nullptr,
        kv_pool_k, kv_pool_v, block_table, page_size,
        dst, seq_q, seq_k, n_q_heads, n_kv_heads, head_dim,
        scale, q_start_pos);
}

// ---------------------------------------------------------------------------
// BF16 HD=256 GQA Flash Attention (prefill), causal / non-causal.
//
// Real kernel lives in the doubleGRF satellite DLL
// (`sdp_hd256_bf16_causal_lgrf.cpp`) which exports
// `laiath_esimd_sdp_hd256_bf16_causal_lgrf` directly. Rust callers go there
// through the attention::laiath_esimd_sdp_hd256_bf16_causal wrapper which
// links the LGRF symbol. Keeping this forwarder in the main DLL would create
// a symbol cycle (main→LGRF for SDP, LGRF→main for queue_ptr) and double
// linker work, so we skip it.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// GPU reference: fused scale + causal mask + softmax for DPAS prefill ULT.
//
// scores_f32 [n_q_heads * seq_q, kv_len] — f32 IN/OUT (scale applied in-place)
// attn_bf16 [n_q_heads * seq_q, kv_len]  — u16 bf16 OUT (attention weights)
//
// For each row r = qh * seq_q + qi:
//   1. Multiply all positions by `scale`
//   2. Causal mask: positions > q_start_pos + qi → -INF (exp → 0)
//   3. Row-wise softmax
//   4. Write result as bf16 to `attn_bf16`
// ---------------------------------------------------------------------------
extern "C" LAIATH_API
int laiath_esimd_ref_causal_softmax(
    float*      scores_f32,
    uint16_t*   attn_bf16,
    int         seq_q,
    int         n_q_heads,
    int         kv_len,
    float       scale,
    int         q_start_pos)
{
    if (scores_f32 == nullptr || attn_bf16 == nullptr) return -1;
    try {
        auto& queue = get_queue();
        int total_rows = n_q_heads * seq_q;
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>(total_rows), [=](sycl::id<1> idx) {
                int row = idx[0];
                int qi = row % seq_q;
                int attend_len = q_start_pos + qi + 1;
                if (attend_len > kv_len) attend_len = kv_len;
                if (attend_len < 0) attend_len = 0;  // negative q_start_pos: no valid key
                float* row_scores = scores_f32 + (size_t)row * kv_len;
                uint16_t* row_attn = attn_bf16 + (size_t)row * kv_len;

                // Step 1: scale, find max over valid positions
                float max_val = -FLT_MAX;
                for (int kj = 0; kj < attend_len; kj++) {
                    float s = row_scores[kj] * scale;
                    row_scores[kj] = s;
                    if (s > max_val) max_val = s;
                }

                // Step 2: exp sum
                float sum_exp = 0.0f;
                for (int kj = 0; kj < attend_len; kj++) {
                    float e = sycl::exp(row_scores[kj] - max_val);
                    row_scores[kj] = e;  // reuse as exp val
                    sum_exp += e;
                }

                // Step 3: normalize, convert to bf16
                // attend_len >= 1 implies sum_exp >= 1 (the max term is exp(0));
                // with no valid key the normalize loop below does not run.
                float inv_sum = attend_len > 0 ? 1.0f / sum_exp : 0.0f;
                for (int kj = 0; kj < attend_len; kj++) {
                    float w = row_scores[kj] * inv_sum;
                    uint32_t bits = sycl::bit_cast<uint32_t>(w);
                    uint32_t rounding = 0x7fff + ((bits >> 16) & 1);
                    row_attn[kj] = (uint16_t)((bits + rounding) >> 16);
                }
                // Masked positions get 0 attention weight
                for (int kj = attend_len; kj < kv_len; kj++) {
                    row_attn[kj] = 0;
                }
            });
        }).wait();
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] ref_causal_softmax error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] ref_causal_softmax error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] ref_causal_softmax unknown foreign exception\n");
        return -3;
    }
}
