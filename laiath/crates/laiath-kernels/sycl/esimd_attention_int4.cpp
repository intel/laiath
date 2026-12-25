// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Internal static helper names are suffixed with _int4 where
// they could potentially collide with future additions to the mergeback
// baseline.

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cstdio>
#include <cstdint>
#include <cmath>
#include "ffi.h"

namespace esimd = sycl::ext::intel::esimd;
using esimd::simd;
using esimd::block_load;
using esimd::block_store;

extern sycl::queue& get_queue();

namespace {

constexpr int ESIMD_DEC_HEAD_DIM_INT4   = 256;
// Historical GQA ratio. NO LONGER an enforced invariant anywhere in this
// file — all four decode FFI entries now take the ratio as a runtime value
// (#1359 Part 2 + its follow-up). Kept only because the surrounding comments
// cite it as the ratio the layouts were originally constant-folded for.
[[maybe_unused]] constexpr int ESIMD_DEC_GQA_SIZE_INT4 = 8;
constexpr int ESIMD_DEC_MAX_ATTEND_INT4 = 512;
constexpr int ESIMD_DEC_CHUNK_SIZE_INT4    = 128;
constexpr int ESIMD_DEC_MAX_CHUNK_NUM_INT4 = 64;

} // namespace

// ============================================================================
// ESIMD GQA decode attention (bf16 KV). One ESIMD thread per (q_head).
//
// Signatures grown additively: `block_table == nullptr && page_size == 0`
// restores the flat-K/V path bit-identically. Under paged mode, K/V come
// from pre-offset-to-this-layer pool pointers (`kv_pool_k`, `kv_pool_v`)
// via `block_table[ki / page_size] * page_size + (ki % page_size)`.
//
// `fa_layer_rank` is kept in the signature for forward compatibility with
// multi-layer pools but the kernel does NOT use it — callers pre-offset
// `kv_pool_k` / `kv_pool_v` to the current layer's block slice (Option X).
//
// Shape unification (source v2): outer loop iterates over blocks, inner
// loop iterates slots within a block. IS_PAGED=false collapses to a
// single-iteration outer loop (page_size_eff = attend_len) so the
// compiler produces an inner-loop shape identical to the pre-paging flat
// kernel after DCE. This keeps paged-vs-flat perf within noise band.
// Mirrors `decode_sdp_sparse.h:79-80` — `block_table[blk]` loaded via
// `block_load<int32_t, 1>` once per outer block.
// ============================================================================
namespace {

template <bool IS_PAGED>
int esimd_gqa_decode_body_int4(
    sycl::queue& queue,
    const float* q,
    const uint16_t* k,
    const uint16_t* v,
    const uint16_t* kv_pool_k,
    const uint16_t* kv_pool_v,
    const int32_t*  block_table,
    int             page_size,
    float*          dst,
    int             attend_len,
    int             n_q_heads,
    int             n_kv_heads,
    float           scale,
    int             window_len)
{
    using namespace sycl::ext::intel::esimd;

    const int page_size_eff = IS_PAGED ? page_size : attend_len;
    const int n_blocks      = IS_PAGED
        ? (attend_len + page_size - 1) / page_size
        : 1;
    // Sliding-window lower bound. window_len <= 0 → no windowing
    // (kv_lo = 0 lets every position pass). window_len > 0 → mask
    // K/V slots with absolute position < kv_lo.
    // Decode path: seq_q=1, q_pos = attend_len - 1, so the band
    // [q_pos - window_len + 1 .. q_pos] becomes [attend_len -
    // window_len .. attend_len - 1].
    const int kv_lo = (window_len > 0) ? (attend_len - window_len) : 0;
    // #1359 Part 2: GQA ratio is a RUNTIME value, not the hard-coded
    // ESIMD_DEC_GQA_SIZE_INT4=8. See the note at the FFI entry for why this
    // body generalizes with no layout change. Hoisted out of the kernel so the
    // (runtime-divisor) division happens once on the host, not per thread.
    const int heads_per_kv = n_q_heads / n_kv_heads;

    try {
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::range<1>(n_q_heads),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    constexpr int HEAD_DIM = ESIMD_DEC_HEAD_DIM_INT4;
                    constexpr int MAX_A    = ESIMD_DEC_MAX_ATTEND_INT4;

                    const int qh   = (int)idx[0];
                    const int kv_h = qh / heads_per_kv;

                    simd<float, HEAD_DIM> q_vec;
                    {
                        const float* qp = q + (size_t)qh * HEAD_DIM;
                        #pragma unroll
                        for (int c = 0; c < HEAD_DIM / 64; c++) {
                            q_vec.template select<64, 1>(c * 64) =
                                block_load<float, 64>(qp + c * 64);
                        }
                    }

                    float scores[MAX_A];

                    for (int blk = 0; blk < n_blocks; blk++) {
                        size_t blk_base_row;
                        if constexpr (IS_PAGED) {
                            simd<int32_t, 1> bt = block_load<int32_t, 1>(
                                block_table + blk);
                            blk_base_row = (size_t)bt[0] * (size_t)page_size_eff;
                        } else {
                            blk_base_row = 0;
                        }

                        const int slot_begin = blk * page_size_eff;
                        int       slot_end   = slot_begin + page_size_eff;
                        if (slot_end > attend_len) slot_end = attend_len;

                        const uint16_t* k_buf = IS_PAGED ? kv_pool_k : k;

                        for (int s = slot_begin; s < slot_end; s++) {
                            // SWA band-mask: positions older than the window
                            // contribute -INF score (= 0 weight after softmax).
                            // Skip the dot product entirely for those slots.
                            if (s < kv_lo) {
                                scores[s] = -3.4e+38f;
                                continue;
                            }
                            const int slot = s - slot_begin;
                            const size_t k_off =
                                ((blk_base_row + (size_t)slot) * n_kv_heads + kv_h)
                                * HEAD_DIM;
                            const uint16_t* kp = k_buf + k_off;

                            simd<float, HEAD_DIM> k_vec;
                            #pragma unroll
                            for (int c = 0; c < HEAD_DIM / 64; c++) {
                                simd<uint16_t, 64> raw = block_load<uint16_t, 64>(kp + c * 64);
                                simd<uint32_t, 64> bits = raw;
                                bits = bits << 16;
                                k_vec.template select<64, 1>(c * 64) =
                                    bits.template bit_cast_view<float>();
                            }

                            float dot = reduce<float>(q_vec * k_vec, std::plus<>());
                            scores[s] = dot * scale;
                        }
                    }

                    // Softmax over [kv_lo, attend_len). Pre-band slots have
                    // score = -INF so they contribute 0 to max and 0 to sum.
                    float max_s = scores[0];
                    for (int ki = 1; ki < attend_len; ki++) {
                        if (scores[ki] > max_s) max_s = scores[ki];
                    }
                    float sum = 0.0f;
                    float weights[MAX_A];
                    for (int ki = 0; ki < attend_len; ki++) {
                        float e = sycl::exp(scores[ki] - max_s);
                        weights[ki] = e;
                        sum += e;
                    }
                    // sum >= exp(0) = 1 for every valid launch (the entry
                    // rejects attend_len <= 0); the guard makes that local.
                    float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
                    for (int ki = 0; ki < attend_len; ki++) {
                        weights[ki] *= inv;
                    }

                    simd<float, HEAD_DIM> out_vec = 0.0f;
                    for (int blk = 0; blk < n_blocks; blk++) {
                        size_t blk_base_row;
                        if constexpr (IS_PAGED) {
                            simd<int32_t, 1> bt = block_load<int32_t, 1>(
                                block_table + blk);
                            blk_base_row = (size_t)bt[0] * (size_t)page_size_eff;
                        } else {
                            blk_base_row = 0;
                        }

                        const int slot_begin = blk * page_size_eff;
                        int       slot_end   = slot_begin + page_size_eff;
                        if (slot_end > attend_len) slot_end = attend_len;

                        const uint16_t* v_buf = IS_PAGED ? kv_pool_v : v;

                        for (int s = slot_begin; s < slot_end; s++) {
                            // Skip V loads for masked slots (weight = 0 after
                            // softmax over -INF score).
                            if (s < kv_lo) continue;
                            const int slot = s - slot_begin;
                            const size_t v_off =
                                ((blk_base_row + (size_t)slot) * n_kv_heads + kv_h)
                                * HEAD_DIM;
                            const uint16_t* vp = v_buf + v_off;

                            simd<float, HEAD_DIM> v_vec;
                            #pragma unroll
                            for (int c = 0; c < HEAD_DIM / 64; c++) {
                                simd<uint16_t, 64> raw = block_load<uint16_t, 64>(vp + c * 64);
                                simd<uint32_t, 64> bits = raw;
                                bits = bits << 16;
                                v_vec.template select<64, 1>(c * 64) =
                                    bits.template bit_cast_view<float>();
                            }
                            out_vec += v_vec * weights[s];
                        }
                    }

                    {
                        float* dp = dst + (size_t)qh * HEAD_DIM;
                        #pragma unroll
                        for (int c = 0; c < HEAD_DIM / 64; c++) {
                            block_store<float, 64>(dp + c * 64,
                                out_vec.template select<64, 1>(c * 64));
                        }
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr,
            "[LAIATH] esimd_gqa_attention_bf16_kv_decode error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr,
            "[LAIATH] esimd_gqa_attention_bf16_kv_decode error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_gqa_attention_bf16_kv_decode unknown foreign exception\n");
        return -3;
    }
}

} // namespace

// Paged FFI entry (P2.2-c). Uses the `IS_PAGED=true` template body.
//
// `window_len`: 0 = causal-only (existing behavior, used by Qwen).
// > 0 = SWA: K/V positions older than `q_pos - window_len + 1` masked
// to -INF. Gemma 4 SWA layers pass `Gemma4Config.sliding_window`.
extern "C" LAIATH_API
int laiath_esimd_gqa_attention_bf16_kv_decode_paged(
    const float* q,
    float* dst,
    int seq_q, int seq_k,
    int n_q_heads, int n_kv_heads, int head_dim,
    float scale, int q_start_pos,
    const uint16_t* kv_pool_k,
    const uint16_t* kv_pool_v,
    const int32_t*  block_table,
    int             page_size,
    int             fa_layer_rank,
    int             window_len)
{
    if (seq_q != 1) return 1;
    if (head_dim != ESIMD_DEC_HEAD_DIM_INT4) return 1;
    if (n_kv_heads <= 0 || n_q_heads % n_kv_heads != 0) return 1;
    const int heads_per_kv = n_q_heads / n_kv_heads;
    // #1359 Part 2: accept ANY GQA ratio, not just ESIMD_DEC_GQA_SIZE_INT4=8.
    //
    // The ratio-8 restriction was never a layout constraint — it was a
    // constant-folding convenience. This kernel is one ESIMD thread per
    // q_head; the ratio appears in exactly one expression, `kv_h = qh /
    // heads_per_kv` (body, cpp:97), and nothing else in the register or SLM
    // layout is a function of it: q_vec/out_vec are simd<float, HEAD_DIM>,
    // the scores[] array is sized by MAX_A, and the K/V addressing already
    // used the RUNTIME `n_kv_heads` (cpp:137, :197). So GQA-6 needs no tuned
    // variant and no rewrite — only the divisor becomes runtime. GQA-8
    // callers are unaffected down to the bit (8/8 division is the same
    // mapping); the only change for them is one host-side integer divide.
    //
    // Why this matters: without it, Qwen3.8-27B's GQA-6 FA shape (24 Q / 4 KV)
    // had NO length-unbounded fallback at any length, so once the v2_lgrf
    // ladder was exhausted the call fell all the way to
    // `laiath_gqa_attention_bf16_kv_paged`, whose INT4_MAX_SEQ_LEN=16384 cap
    // is far below any length that gets here → hard "FA decode SDP bf16
    // failed". GQA-8 shapes have had this net all along.
    if (heads_per_kv <= 0) return 1;
    const int attend_len = q_start_pos + 1;
    if (attend_len > ESIMD_DEC_MAX_ATTEND_INT4) return 1;
    if (attend_len <= 0 || attend_len > seq_k) return 1;
    if (kv_pool_k == nullptr || kv_pool_v == nullptr) return 1;
    if (block_table == nullptr || page_size <= 0) return 1;
    (void)fa_layer_rank;
    auto& queue = get_queue();
    return esimd_gqa_decode_body_int4<true>(
        queue, q, /*k=*/nullptr, /*v=*/nullptr,
        kv_pool_k, kv_pool_v, block_table, page_size,
        dst, attend_len, n_q_heads, n_kv_heads, scale, window_len);
}

// ============================================================================
// Two-phase chunked decode for long kv_len.
// ============================================================================
// ----------------------------------------------------------------------------
// Two-phase chunked decode for long kv_len. Phase1 reads K/V across its chunk;
// phase2 reduces per-chunk partials and touches no K/V so stays flat.
//
// Page-vs-chunk interaction: page and chunk boundaries are INDEPENDENT. For
// each chunk (one thread), the set of pages touched is:
//   first_blk = ki_start / page_size
//   last_blk  = (ki_end - 1) / page_size  (inclusive)
// And per-block slot range clamps to the chunk's [ki_start, ki_end).
// ----------------------------------------------------------------------------
namespace {

template <bool IS_PAGED>
int esimd_gqa_decode_chunked_phase1_body_int4(
    sycl::queue& queue,
    const float*    q,
    const uint16_t* k,
    const uint16_t* v,
    const uint16_t* kv_pool_k,
    const uint16_t* kv_pool_v,
    const int32_t*  block_table,
    int             page_size,
    float*          part_out,
    float*          part_max,
    float*          part_lse,
    int n_q_heads, int n_kv_heads,
    int attend_len,
    int chunk_size, int chunk_num,
    float scale,
    int  window_len)
{
    using namespace sycl::ext::intel::esimd;
    const int total_threads = n_q_heads * chunk_num;
    // Per phase1 pass: kv_lo bounds the (causal+windowed) band lower edge.
    // window_len <= 0 → kv_lo = 0 (no windowing, existing behavior).
    const int kv_lo = (window_len > 0) ? (attend_len - window_len) : 0;
    // #1359 Part 2: runtime GQA ratio (was hard-coded 8). Hoisted to the host.
    const int heads_per_kv = n_q_heads / n_kv_heads;

    try {
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::range<1>(total_threads),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    constexpr int HEAD_DIM = ESIMD_DEC_HEAD_DIM_INT4;

                    const int tid       = (int)idx[0];
                    const int qh        = tid / chunk_num;
                    const int chunk_idx = tid % chunk_num;
                    const int kv_h      = qh / heads_per_kv;

                    const int ki_start = chunk_idx * chunk_size;
                    int ki_end   = ki_start + chunk_size;
                    if (ki_end > attend_len) ki_end = attend_len;
                    const int valid_t = ki_end - ki_start;

                    if (valid_t <= 0) {
                        const int part_idx = chunk_idx * n_q_heads + qh;
                        part_max[part_idx] = -3.4e+38f;
                        part_lse[part_idx] = 0.0f;
                        simd<float, HEAD_DIM> zero = 0.0f;
                        float* po = part_out + part_idx * HEAD_DIM;
                        #pragma unroll
                        for (int c = 0; c < HEAD_DIM / 64; c++) {
                            block_store<float, 64>(po + c * 64,
                                zero.template select<64, 1>(c * 64));
                        }
                        return;
                    }

                    simd<float, HEAD_DIM> q_vec;
                    {
                        const float* qp = q + (size_t)qh * HEAD_DIM;
                        #pragma unroll
                        for (int c = 0; c < HEAD_DIM / 64; c++) {
                            q_vec.template select<64, 1>(c * 64) =
                                block_load<float, 64>(qp + c * 64);
                        }
                    }

                    float                 max_s = -3.4e+38f;
                    float                 sum_e = 0.0f;
                    simd<float, HEAD_DIM> out_vec = 0.0f;

                    // Linear ki loop + per-page cached block_table lookup.
                    // keeps the inner
                    // shape byte-identical to flat after DCE when
                    // IS_PAGED=false, and amortizes `block_load<int32_t,1>`
                    // to one per page crossing (not per slot) when paged.
                    const uint16_t* const kbuf = IS_PAGED ? kv_pool_k : k;
                    const uint16_t* const vbuf = IS_PAGED ? kv_pool_v : v;
                    int cached_blk_idx = -1;
                    int cached_blk_id  = 0;

                    for (int ki = ki_start; ki < ki_end; ki++) {
                        // SWA band-mask: skip K/V loads + softmax update for
                        // positions older than the window. Equivalent to
                        // contributing -INF score (zero weight after softmax).
                        if (ki < kv_lo) continue;
                        size_t kv_off;
                        if constexpr (IS_PAGED) {
                            const int blk_idx = ki / page_size;
                            const int slot    = ki - blk_idx * page_size;
                            if (blk_idx != cached_blk_idx) {
                                simd<int32_t, 1> bt = block_load<int32_t, 1>(
                                    block_table + blk_idx);
                                cached_blk_id  = bt[0];
                                cached_blk_idx = blk_idx;
                            }
                            kv_off = (((size_t)cached_blk_id * (size_t)page_size
                                        + (size_t)slot)
                                       * n_kv_heads + kv_h) * HEAD_DIM;
                        } else {
                            kv_off = ((size_t)ki * n_kv_heads + kv_h) * HEAD_DIM;
                        }
                        const uint16_t* kp = kbuf + kv_off;
                        const uint16_t* vp = vbuf + kv_off;

                        simd<float, HEAD_DIM> kv_vec;
                        #pragma unroll
                        for (int c = 0; c < HEAD_DIM / 64; c++) {
                            simd<uint16_t, 64> raw =
                                block_load<uint16_t, 64>(kp + c * 64);
                            simd<uint32_t, 64> bits = raw;
                            bits = bits << 16;
                            kv_vec.template select<64, 1>(c * 64) =
                                bits.template bit_cast_view<float>();
                        }

                        float dot = reduce<float>(q_vec * kv_vec, std::plus<>());
                        float score = dot * scale;

                        float new_max;
                        float correction;
                        if (score > max_s) {
                            new_max    = score;
                            correction = sycl::exp(max_s - new_max);
                        } else {
                            new_max    = max_s;
                            correction = 1.0f;
                        }
                        float w = sycl::exp(score - new_max);

                        #pragma unroll
                        for (int c = 0; c < HEAD_DIM / 64; c++) {
                            simd<uint16_t, 64> raw =
                                block_load<uint16_t, 64>(vp + c * 64);
                            simd<uint32_t, 64> bits = raw;
                            bits = bits << 16;
                            kv_vec.template select<64, 1>(c * 64) =
                                bits.template bit_cast_view<float>();
                        }

                        out_vec = out_vec * correction + kv_vec * w;
                        sum_e   = sum_e  * correction + w;
                        max_s   = new_max;
                    }

                    const int part_idx = chunk_idx * n_q_heads + qh;
                    part_max[part_idx] = max_s;
                    part_lse[part_idx] = sum_e;
                    float* po = part_out + part_idx * HEAD_DIM;
                    #pragma unroll
                    for (int c = 0; c < HEAD_DIM / 64; c++) {
                        block_store<float, 64>(po + c * 64,
                            out_vec.template select<64, 1>(c * 64));
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr,
            "[LAIATH] esimd_gqa_decode_chunked_phase1 error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr,
            "[LAIATH] esimd_gqa_decode_chunked_phase1 error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_gqa_decode_chunked_phase1 unknown foreign exception\n");
        return -3;
    }
}

} // namespace

// Paged phase1 (P2.2-c). Internal helper used by
// `laiath_esimd_gqa_attention_bf16_kv_decode_chunked_paged`.
extern "C" LAIATH_API
int laiath_esimd_gqa_attention_bf16_kv_decode_chunked_phase1_paged(
    const float*    q,
    float*          part_out,
    float*          part_max,
    float*          part_lse,
    int seq_q, int seq_k,
    int n_q_heads, int n_kv_heads, int head_dim,
    float scale, int q_start_pos,
    int chunk_size, int chunk_num,
    const uint16_t* kv_pool_k,
    const uint16_t* kv_pool_v,
    const int32_t*  block_table,
    int             page_size,
    int             fa_layer_rank,
    int             window_len)
{
    if (seq_q != 1) return 1;
    if (head_dim != ESIMD_DEC_HEAD_DIM_INT4) return 1;
    if (n_kv_heads <= 0 || n_q_heads % n_kv_heads != 0) return 1;
    const int heads_per_kv = n_q_heads / n_kv_heads;
    // #1359 Part 2: any GQA ratio (was hard-coded 8). Same reasoning as the
    // `laiath_esimd_gqa_attention_bf16_kv_decode_paged` entry above — the
    // chunked phase1 body is also one thread per (q_head, chunk) with an
    // ONLINE softmax (no attend_len-sized array), so its per-thread footprint
    // is independent of both the GQA ratio and attend_len. This is the entry
    // that actually makes the fallback LENGTH-UNBOUNDED: the caller scales
    // chunk_size with attend_len (attention_qwen.rs, `cs = max(128,
    // ((attend_len + 63) / 64 + 15) & !15)`), which holds chunk_num at ~64 for
    // any length, so `chunk_num > ESIMD_DEC_MAX_CHUNK_NUM_INT4` below never
    // trips no matter how long the context is.
    if (heads_per_kv <= 0) return 1;
    const int attend_len = q_start_pos + 1;
    if (attend_len <= 0 || attend_len > seq_k) return 1;
    if (chunk_size <= 0 || chunk_num <= 0) return 1;
    if (chunk_num * chunk_size < attend_len) return 1;
    if (chunk_num > ESIMD_DEC_MAX_CHUNK_NUM_INT4) return 1;
    if (kv_pool_k == nullptr || kv_pool_v == nullptr) return 1;
    if (block_table == nullptr || page_size <= 0) return 1;
    (void)fa_layer_rank;
    auto& queue = get_queue();
    return esimd_gqa_decode_chunked_phase1_body_int4<true>(
        queue, q, /*k=*/nullptr, /*v=*/nullptr,
        kv_pool_k, kv_pool_v, block_table, page_size,
        part_out, part_max, part_lse,
        n_q_heads, n_kv_heads, attend_len,
        chunk_size, chunk_num, scale, window_len);
}

extern "C" LAIATH_API
int laiath_esimd_gqa_attention_bf16_kv_decode_chunked_phase2(
    const float* part_out,
    const float* part_max,
    const float* part_lse,
    float*       dst,
    int n_q_heads, int head_dim,
    int chunk_num)
{
    using namespace sycl::ext::intel::esimd;

    if (head_dim != ESIMD_DEC_HEAD_DIM_INT4) return 1;
    if (chunk_num <= 0 || chunk_num > ESIMD_DEC_MAX_CHUNK_NUM_INT4) return 1;

    try {
        auto& queue = get_queue();

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::range<1>(n_q_heads),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    constexpr int HEAD_DIM = ESIMD_DEC_HEAD_DIM_INT4;

                    const int qh = (int)idx[0];

                    float global_max = -3.4e+38f;
                    for (int c = 0; c < chunk_num; c++) {
                        float m = part_max[c * n_q_heads + qh];
                        if (m > global_max) global_max = m;
                    }

                    simd<float, HEAD_DIM> out_acc = 0.0f;
                    float sum_acc = 0.0f;
                    for (int c = 0; c < chunk_num; c++) {
                        float cm = part_max[c * n_q_heads + qh];
                        float cs = part_lse[c * n_q_heads + qh];
                        float w  = sycl::exp(cm - global_max);
                        sum_acc += cs * w;

                        const float* po = part_out + (c * n_q_heads + qh) * HEAD_DIM;
                        simd<float, HEAD_DIM> pv;
                        #pragma unroll
                        for (int cc = 0; cc < HEAD_DIM / 64; cc++) {
                            pv.template select<64, 1>(cc * 64) =
                                block_load<float, 64>(po + cc * 64);
                        }
                        out_acc = out_acc + pv * w;
                    }

                    float inv = (sum_acc > 0.0f) ? (1.0f / sum_acc) : 0.0f;
                    out_acc = out_acc * inv;
                    float* dp = dst + (size_t)qh * HEAD_DIM;
                    #pragma unroll
                    for (int c = 0; c < HEAD_DIM / 64; c++) {
                        block_store<float, 64>(dp + c * 64,
                            out_acc.template select<64, 1>(c * 64));
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr,
            "[LAIATH] esimd_gqa_decode_chunked_phase2 error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr,
            "[LAIATH] esimd_gqa_decode_chunked_phase2 error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_gqa_decode_chunked_phase2 unknown foreign exception\n");
        return -3;
    }
}

// Paged chunked wrapper (P2.2-c). Phase2 is KV-free so stays
// flat (it only reduces per-chunk partials). `window_len` threaded
// into phase1 only (mask is applied per-slot inside the score loop).
extern "C" LAIATH_API
int laiath_esimd_gqa_attention_bf16_kv_decode_chunked_paged(
    const float*    q,
    float*          dst,
    float*          part_out,
    float*          part_max,
    float*          part_lse,
    int seq_q, int seq_k,
    int n_q_heads, int n_kv_heads, int head_dim,
    float scale, int q_start_pos,
    int chunk_size,
    const uint16_t* kv_pool_k,
    const uint16_t* kv_pool_v,
    const int32_t*  block_table,
    int             page_size,
    int             fa_layer_rank,
    int             window_len)
{
    if (chunk_size <= 0) chunk_size = ESIMD_DEC_CHUNK_SIZE_INT4;
    const int attend_len = q_start_pos + 1;
    const int chunk_num  = (attend_len + chunk_size - 1) / chunk_size;
    if (chunk_num > ESIMD_DEC_MAX_CHUNK_NUM_INT4) return 1;

    int rc = laiath_esimd_gqa_attention_bf16_kv_decode_chunked_phase1_paged(
        q, part_out, part_max, part_lse,
        seq_q, seq_k, n_q_heads, n_kv_heads, head_dim,
        scale, q_start_pos, chunk_size, chunk_num,
        kv_pool_k, kv_pool_v, block_table, page_size, fa_layer_rank,
        window_len);
    if (rc != 0) return rc;

    return laiath_esimd_gqa_attention_bf16_kv_decode_chunked_phase2(
        part_out, part_max, part_lse, dst,
        n_q_heads, head_dim, chunk_num);
}

// ============================================================================
// R2R batch-invariance fix: N-session decode-order form of
// `laiath_esimd_gqa_attention_bf16_kv_decode_chunked_paged` (seq_q=1, causal,
// window_len=0). Session s's dst row is bit-equal to the 1-session call on
// session s alone with chunk_size = -cs_arr[s]: the phase-1 body is the solo
// `esimd_gqa_decode_chunked_phase1_body_int4<true>` body token for token (one
// work-item per (q_head, chunk), linear ki loop, same online-softmax update
// order) and phase 2 is the solo `_chunked_phase2` body, with a session axis
// outermost. Lives in this TU so it is built with the solo kernel's flags.
//
// Session selection (shared device arrays with the v2_lgrf nsess entry):
//   cs_arr[s] <  0 -> this kernel serves session s with cs = -cs_arr[s];
//   cs_arr[s] >= 0 -> not ours (Tier-0 v2_lgrf session); every work-item of s
//                     returns before any memory access.
// Work-items with chunk_idx >= the session's own chunk count return before any
// access. No SLM, no barrier. part_* region of session s starts at
// s * part_session_stride (chunk, head) slots; phase 2 reads only chunks below
// the session's own chunk count, all of them written by phase 1 (in-order
// queue). Host guarantees max_chunk_num * n_q_heads <= part_session_stride.
// ============================================================================
extern "C" LAIATH_API
int laiath_esimd_gqa_attention_bf16_kv_decode_chunked_paged_nsess(
    const float*    q,
    float*          dst,
    float*          part_out,
    float*          part_max,
    float*          part_lse,
    int             part_session_stride,
    int n_sessions, int n_q_heads, int n_kv_heads, int head_dim,
    float scale,
    int max_chunk_num,
    const uint16_t* const* kv_pool_k_arr,
    const uint16_t* const* kv_pool_v_arr,
    const int32_t*  const* block_table_arr,
    const int32_t*  attend_arr,
    const int32_t*  cs_arr,
    int             page_size)
{
    using namespace sycl::ext::intel::esimd;
    if (n_sessions <= 0) return 1;
    if (max_chunk_num <= 0 || max_chunk_num > ESIMD_DEC_MAX_CHUNK_NUM_INT4) return 1;
    if (head_dim != ESIMD_DEC_HEAD_DIM_INT4) return 1;
    if (n_kv_heads <= 0 || n_q_heads <= 0 || n_q_heads % n_kv_heads != 0) return 1;
    if (page_size <= 0) return 1;
    if ((long long)max_chunk_num * n_q_heads > (long long)part_session_stride) return 1;
    if (!kv_pool_k_arr || !kv_pool_v_arr || !block_table_arr || !attend_arr || !cs_arr) return 1;
    const int heads_per_kv = n_q_heads / n_kv_heads;
    const size_t per_sess  = (size_t)n_q_heads * (size_t)max_chunk_num;

    try {
        auto& queue = get_queue();

        // Phase 1: one work-item per (session, q_head, chunk).
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::range<1>((size_t)n_sessions * per_sess),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    constexpr int HEAD_DIM = ESIMD_DEC_HEAD_DIM_INT4;

                    const size_t gtid = (size_t)idx[0];
                    const int sess      = (int)(gtid / per_sess);
                    const int tid       = (int)(gtid % per_sess);
                    const int cs_raw    = cs_arr[sess];
                    if (cs_raw >= 0) return;
                    const int chunk_size = -cs_raw;
                    const int attend_len = attend_arr[sess];
                    const int chunk_num  = (attend_len + chunk_size - 1) / chunk_size;
                    const int qh        = tid / max_chunk_num;
                    const int chunk_idx = tid % max_chunk_num;
                    if (chunk_idx >= chunk_num) return;
                    const int kv_h      = qh / heads_per_kv;

                    const float*    qs          = q + (size_t)sess * n_q_heads * HEAD_DIM;
                    const uint16_t* kv_pool_k   = kv_pool_k_arr[sess];
                    const uint16_t* kv_pool_v   = kv_pool_v_arr[sess];
                    const int32_t*  block_table = block_table_arr[sess];
                    float* p_out = part_out + (size_t)sess * part_session_stride * HEAD_DIM;
                    float* p_max = part_max + (size_t)sess * part_session_stride;
                    float* p_lse = part_lse + (size_t)sess * part_session_stride;

                    const int ki_start = chunk_idx * chunk_size;
                    int ki_end   = ki_start + chunk_size;
                    if (ki_end > attend_len) ki_end = attend_len;

                    simd<float, HEAD_DIM> q_vec;
                    {
                        const float* qp = qs + (size_t)qh * HEAD_DIM;
                        #pragma unroll
                        for (int c = 0; c < HEAD_DIM / 64; c++) {
                            q_vec.template select<64, 1>(c * 64) =
                                block_load<float, 64>(qp + c * 64);
                        }
                    }

                    float                 max_s = -3.4e+38f;
                    float                 sum_e = 0.0f;
                    simd<float, HEAD_DIM> out_vec = 0.0f;

                    int cached_blk_idx = -1;
                    int cached_blk_id  = 0;

                    for (int ki = ki_start; ki < ki_end; ki++) {
                        size_t kv_off;
                        {
                            const int blk_idx = ki / page_size;
                            const int slot    = ki - blk_idx * page_size;
                            if (blk_idx != cached_blk_idx) {
                                simd<int32_t, 1> bt = block_load<int32_t, 1>(
                                    block_table + blk_idx);
                                cached_blk_id  = bt[0];
                                cached_blk_idx = blk_idx;
                            }
                            kv_off = (((size_t)cached_blk_id * (size_t)page_size
                                        + (size_t)slot)
                                       * n_kv_heads + kv_h) * HEAD_DIM;
                        }
                        const uint16_t* kp = kv_pool_k + kv_off;
                        const uint16_t* vp = kv_pool_v + kv_off;

                        simd<float, HEAD_DIM> kv_vec;
                        #pragma unroll
                        for (int c = 0; c < HEAD_DIM / 64; c++) {
                            simd<uint16_t, 64> raw =
                                block_load<uint16_t, 64>(kp + c * 64);
                            simd<uint32_t, 64> bits = raw;
                            bits = bits << 16;
                            kv_vec.template select<64, 1>(c * 64) =
                                bits.template bit_cast_view<float>();
                        }

                        float dot = reduce<float>(q_vec * kv_vec, std::plus<>());
                        float score = dot * scale;

                        float new_max;
                        float correction;
                        if (score > max_s) {
                            new_max    = score;
                            correction = sycl::exp(max_s - new_max);
                        } else {
                            new_max    = max_s;
                            correction = 1.0f;
                        }
                        float w = sycl::exp(score - new_max);

                        #pragma unroll
                        for (int c = 0; c < HEAD_DIM / 64; c++) {
                            simd<uint16_t, 64> raw =
                                block_load<uint16_t, 64>(vp + c * 64);
                            simd<uint32_t, 64> bits = raw;
                            bits = bits << 16;
                            kv_vec.template select<64, 1>(c * 64) =
                                bits.template bit_cast_view<float>();
                        }

                        out_vec = out_vec * correction + kv_vec * w;
                        sum_e   = sum_e  * correction + w;
                        max_s   = new_max;
                    }

                    const int part_idx = chunk_idx * n_q_heads + qh;
                    p_max[part_idx] = max_s;
                    p_lse[part_idx] = sum_e;
                    float* po = p_out + (size_t)part_idx * HEAD_DIM;
                    #pragma unroll
                    for (int c = 0; c < HEAD_DIM / 64; c++) {
                        block_store<float, 64>(po + c * 64,
                            out_vec.template select<64, 1>(c * 64));
                    }
                });
        });

        // Phase 2: one work-item per (session, q_head); solo phase-2 body.
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::range<1>((size_t)n_sessions * n_q_heads),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    constexpr int HEAD_DIM = ESIMD_DEC_HEAD_DIM_INT4;

                    const int gtid = (int)idx[0];
                    const int sess = gtid / n_q_heads;
                    const int qh   = gtid % n_q_heads;
                    const int cs_raw = cs_arr[sess];
                    if (cs_raw >= 0) return;
                    const int chunk_size = -cs_raw;
                    const int attend_len = attend_arr[sess];
                    const int chunk_num  = (attend_len + chunk_size - 1) / chunk_size;
                    const float* p_out = part_out + (size_t)sess * part_session_stride * HEAD_DIM;
                    const float* p_max = part_max + (size_t)sess * part_session_stride;
                    const float* p_lse = part_lse + (size_t)sess * part_session_stride;

                    float global_max = -3.4e+38f;
                    for (int c = 0; c < chunk_num; c++) {
                        float m = p_max[c * n_q_heads + qh];
                        if (m > global_max) global_max = m;
                    }

                    simd<float, HEAD_DIM> out_acc = 0.0f;
                    float sum_acc = 0.0f;
                    for (int c = 0; c < chunk_num; c++) {
                        float cm = p_max[c * n_q_heads + qh];
                        float cl = p_lse[c * n_q_heads + qh];
                        float w  = sycl::exp(cm - global_max);
                        sum_acc += cl * w;

                        const float* po = p_out + (size_t)(c * n_q_heads + qh) * HEAD_DIM;
                        simd<float, HEAD_DIM> pv;
                        #pragma unroll
                        for (int cc = 0; cc < HEAD_DIM / 64; cc++) {
                            pv.template select<64, 1>(cc * 64) =
                                block_load<float, 64>(po + cc * 64);
                        }
                        out_acc = out_acc + pv * w;
                    }

                    float inv = (sum_acc > 0.0f) ? (1.0f / sum_acc) : 0.0f;
                    out_acc = out_acc * inv;
                    float* dp = dst + ((size_t)sess * n_q_heads + qh) * HEAD_DIM;
                    #pragma unroll
                    for (int c = 0; c < HEAD_DIM / 64; c++) {
                        block_store<float, 64>(dp + c * 64,
                            out_acc.template select<64, 1>(c * 64));
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr,
            "[LAIATH] chunked_paged_nsess error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr,
            "[LAIATH] chunked_paged_nsess error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] chunked_paged_nsess unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// Multi-Q chunked decode. Processes seq_q = QLEN queries in a single pass.
// ============================================================================
namespace {

// keep the linear ki-loop and
// cache `block_table[blk_idx]` across slots inside the same page. Under
// `IS_PAGED=false` all the paged branches DCE to nothing — identical shape to
// pre-paging. Page lookup cost is amortized: one `block_load<int32_t, 1>` per
// page boundary crossing, NOT per slot, and shared across all QLEN query rows
// for a given ki.
template<int QLEN, bool IS_PAGED>
void submit_multiq_phase1_int4(
    sycl::queue& queue,
    const float* q, const uint16_t* k, const uint16_t* v,
    const uint16_t* kv_pool_k, const uint16_t* kv_pool_v,
    const int32_t* block_table, int page_size,
    float* part_out, float* part_max, float* part_lse,
    int n_q_heads, int n_kv_heads, int attend_len,
    int chunk_size, int chunk_num, float scale,
    int window_len)
{
    using namespace sycl::ext::intel::esimd;
    const int total = n_q_heads * chunk_num;
    // #1359 follow-up: GQA ratio is a RUNTIME value here too, mirroring the
    // seq_q=1 entries relaxed in Part 2. Hoisted host-side so the
    // runtime-divisor division happens once, not per thread.
    const int heads_per_kv = n_q_heads / n_kv_heads;

    queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::range<1>(total),
            [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                constexpr int HD = ESIMD_DEC_HEAD_DIM_INT4;

                const int tid       = (int)idx[0];
                const int qh        = tid / chunk_num;
                const int chunk_idx = tid % chunk_num;
                const int kv_h      = qh / heads_per_kv;
                const int history   = attend_len - QLEN;

                const int ki_start = chunk_idx * chunk_size;
                int ki_end = ki_start + chunk_size;
                if (ki_end > attend_len) ki_end = attend_len;
                const int valid_t = ki_end - ki_start;

                if (valid_t <= 0) {
                    #pragma unroll
                    for (int qi = 0; qi < QLEN; qi++) {
                        const int pi = (chunk_idx * QLEN + qi) * n_q_heads + qh;
                        part_max[pi] = -3.4e+38f;
                        part_lse[pi] = 0.0f;
                        simd<float, HD> z = 0.0f;
                        float* po = part_out + pi * HD;
                        #pragma unroll
                        for (int c = 0; c < HD / 64; c++)
                            block_store<float, 64>(po + c * 64,
                                z.template select<64, 1>(c * 64));
                    }
                    return;
                }

                simd<float, QLEN * HD> q_pack;
                #pragma unroll
                for (int qi = 0; qi < QLEN; qi++) {
                    const float* qp = q + ((size_t)qi * n_q_heads + qh) * HD;
                    #pragma unroll
                    for (int c = 0; c < HD / 64; c++)
                        q_pack.template select<64, 1>(qi * HD + c * 64) =
                            block_load<float, 64>(qp + c * 64);
                }

                simd<float, QLEN> max_s = -3.4e+38f;
                simd<float, QLEN> sum_e = 0.0f;
                simd<float, QLEN * HD> out_pack = 0.0f;

                // Per-iteration block_table cache (paged path only). The
                // paged row index depends only on `ki`, so one lookup per ki
                // feeds all QLEN inner query rows for that slot.
                const uint16_t* const kbuf = IS_PAGED ? kv_pool_k : k;
                const uint16_t* const vbuf = IS_PAGED ? kv_pool_v : v;
                int cached_blk_idx = -1;
                int cached_blk_id  = 0;

                for (int ki = ki_start; ki < ki_end; ki++) {
                    size_t kv_off;
                    if constexpr (IS_PAGED) {
                        const int blk_idx = ki / page_size;
                        const int slot    = ki - blk_idx * page_size;
                        if (blk_idx != cached_blk_idx) {
                            simd<int32_t, 1> bt = block_load<int32_t, 1>(
                                block_table + blk_idx);
                            cached_blk_id  = bt[0];
                            cached_blk_idx = blk_idx;
                        }
                        kv_off = (((size_t)cached_blk_id * (size_t)page_size
                                    + (size_t)slot)
                                   * n_kv_heads + kv_h) * HD;
                    } else {
                        kv_off = ((size_t)ki * n_kv_heads + kv_h) * HD;
                    }
                    const uint16_t* kp = kbuf + kv_off;
                    const uint16_t* vp = vbuf + kv_off;

                    simd<float, HD> kv_vec;
                    #pragma unroll
                    for (int c = 0; c < HD / 64; c++) {
                        simd<uint16_t, 64> raw = block_load<uint16_t, 64>(kp + c * 64);
                        simd<uint32_t, 64> bits = raw;
                        bits = bits << 16;
                        kv_vec.template select<64, 1>(c * 64) = bits.template bit_cast_view<float>();
                    }

                    simd<float, QLEN> scores;
                    #pragma unroll
                    for (int qi = 0; qi < QLEN; qi++) {
                        auto q_sub = q_pack.template select<HD, 1>(qi * HD);
                        float dot = reduce<float>(q_sub * kv_vec, std::plus<>());
                        scores[qi] = dot * scale;
                    }
                    if (ki > history) {
                        #pragma unroll
                        for (int qi = 0; qi < QLEN; qi++) {
                            if (ki > history + qi) scores[qi] = -3.4e+38f;
                        }
                    }
                    if (window_len > 0) {
                        // SWA lower-bound: per-qi window is
                        // [q_pos - window_len + 1 .. q_pos] where
                        // q_pos = history + qi.
                        #pragma unroll
                        for (int qi = 0; qi < QLEN; qi++) {
                            if (ki < history + qi - window_len + 1) {
                                scores[qi] = -3.4e+38f;
                            }
                        }
                    }

                    simd<float, QLEN> new_max = esimd::max<float, QLEN>(scores, max_s);
                    simd<float, QLEN> corr    = esimd::exp(max_s - new_max);
                    simd<float, QLEN> w       = esimd::exp(scores - new_max);

                    #pragma unroll
                    for (int c = 0; c < HD / 64; c++) {
                        simd<uint16_t, 64> raw = block_load<uint16_t, 64>(vp + c * 64);
                        simd<uint32_t, 64> bits = raw;
                        bits = bits << 16;
                        kv_vec.template select<64, 1>(c * 64) = bits.template bit_cast_view<float>();
                    }

                    #pragma unroll
                    for (int qi = 0; qi < QLEN; qi++) {
                        float corr_s = corr[qi];
                        float w_s    = w[qi];
                        auto o_sub = out_pack.template select<HD, 1>(qi * HD);
                        simd<float, HD> o_tmp = o_sub;
                        o_tmp = o_tmp * corr_s + kv_vec * w_s;
                        out_pack.template select<HD, 1>(qi * HD) = o_tmp;
                    }
                    sum_e = sum_e * corr + w;
                    max_s = new_max;
                }

                #pragma unroll
                for (int qi = 0; qi < QLEN; qi++) {
                    const int pi = (chunk_idx * QLEN + qi) * n_q_heads + qh;
                    part_max[pi] = max_s[qi];
                    part_lse[pi] = sum_e[qi];
                    auto o_sub = out_pack.template select<HD, 1>(qi * HD);
                    float* po = part_out + pi * HD;
                    #pragma unroll
                    for (int c = 0; c < HD / 64; c++)
                        block_store<float, 64>(po + c * 64,
                            o_sub.template select<64, 1>(c * 64));
                }
            });
    });
}

template<int QLEN>
void submit_multiq_phase2_int4(
    sycl::queue& queue,
    const float* part_out, const float* part_max, const float* part_lse,
    float* dst, int n_q_heads, int chunk_num)
{
    using namespace sycl::ext::intel::esimd;

    queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::range<1>(n_q_heads * QLEN),
            [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                constexpr int HD = ESIMD_DEC_HEAD_DIM_INT4;

                const int tid = (int)idx[0];
                const int qi  = tid / n_q_heads;
                const int qh  = tid % n_q_heads;

                float gmax = -3.4e+38f;
                for (int c = 0; c < chunk_num; c++) {
                    float m = part_max[(c * QLEN + qi) * n_q_heads + qh];
                    if (m > gmax) gmax = m;
                }
                simd<float, HD> out_acc = 0.0f;
                float sum_acc = 0.0f;
                for (int c = 0; c < chunk_num; c++) {
                    const int pi = (c * QLEN + qi) * n_q_heads + qh;
                    float cm = part_max[pi];
                    float cl = part_lse[pi];
                    float w  = sycl::exp(cm - gmax);
                    sum_acc += cl * w;
                    const float* po = part_out + pi * HD;
                    simd<float, HD> pv;
                    #pragma unroll
                    for (int cc = 0; cc < HD / 64; cc++)
                        pv.template select<64, 1>(cc * 64) = block_load<float, 64>(po + cc * 64);
                    out_acc = out_acc + pv * w;
                }
                float inv = (sum_acc > 0.0f) ? (1.0f / sum_acc) : 0.0f;
                out_acc = out_acc * inv;
                float* dp = dst + ((size_t)qi * n_q_heads + qh) * HD;
                #pragma unroll
                for (int c = 0; c < HD / 64; c++)
                    block_store<float, 64>(dp + c * 64, out_acc.template select<64, 1>(c * 64));
            });
    });
}

} // namespace

// Paged multiq_chunked (P2.2-c). Used by MTP verify radix-hit
// path once forward.rs/mtp.rs route through `fa_decode_sdp_with_paging`.
// `window_len`: 0 = causal-only; > 0 = SWA band-mask (per-qi window).
extern "C" LAIATH_API
int laiath_esimd_gqa_attention_bf16_kv_decode_multiq_chunked_paged(
    const float*    q,
    float*          dst,
    float*          part_out,
    float*          part_max,
    float*          part_lse,
    int seq_q, int seq_k,
    int n_q_heads, int n_kv_heads, int head_dim,
    float scale, int pos_start,
    int chunk_size,
    const uint16_t* kv_pool_k,
    const uint16_t* kv_pool_v,
    const int32_t*  block_table,
    int             page_size,
    int             fa_layer_rank,
    int             window_len)
{
    if (head_dim != ESIMD_DEC_HEAD_DIM_INT4) return 1;
    if (n_kv_heads <= 0 || n_q_heads % n_kv_heads != 0) return 1;
    const int heads_per_kv = n_q_heads / n_kv_heads;
    // #1359 follow-up (Part 2's deferred 4th site): accept ANY GQA ratio.
    //
    // Body check — `submit_multiq_phase1_int4` (cpp:670) is one ESIMD thread
    // per (q_head, chunk); the ratio appeared in exactly one expression,
    // `kv_h = qh / heads_per_kv` (now runtime, cpp:696). Nothing else in the
    // register or SLM layout is a function of it: q_pack/out_pack are sized
    // by QLEN*HD, scores/max_s/sum_e by QLEN, the part_* indexing uses the
    // runtime `n_q_heads`, and the paged K/V offset already used the runtime
    // `n_kv_heads` (cpp:755, :757). Phase 2 (cpp:838) never sees the ratio.
    // GQA-8 callers are bit-unaffected (8/8 is the same mapping); the only
    // change for them is one host-side integer divide.
    //
    // Why the deferral no longer applies. Part 2 held this entry back because
    // relaxing it inserts Tier 1 (attention_qwen.rs:1749) ahead of the
    // per-token/scalar tiers for seq_q 2..4 on a then-unvalidated path. For
    // the shape that motivated #1359 (24 Q / 4 KV / HD=256) Tier 0 v2_lgrf
    // now serves EVERY seq_q 2..4 call up to its 64*4096 = 262144 ceiling and
    // returns rc=0 there, so Tier 1 is unreachable below the ceiling — the
    // dispatch order change is confined to the region above it, which before
    // this commit had no multi-Q net at all and fell to the per-token loop
    // (6x the K/V traffic at GQA-6). Scratch sizing already covers it: this
    // tier's cs formula (attention_qwen.rs:1751) keeps chunk_num <= 64 at any
    // length, and part_* is allocated for 64 chunks x QLEN 8 (mtp_qwen.rs
    // :1179), which Tier 0 seq_q=4 already exercises.
    //
    // Caveat for the caller, not for this kernel: above 262144 an MTP verify
    // served by Tier 1 is NOT bit-identical to the Tier 0 seq_q=1 draft of
    // the same row (different chunk decomposition / accumulation order), so
    // the lossless spec-decode contract degrades to an accept-rate effect
    // there. That is still strictly better than today's landing, which is a
    // per-token path that is equally non-identical and far slower.
    if (heads_per_kv <= 0) return 1;
    if (seq_q < 2 || seq_q > 4) return 1;
    const int attend_len = pos_start + seq_q;
    if (attend_len <= 0 || attend_len > seq_k) return 1;
    if (chunk_size <= 0) {
        chunk_size = (attend_len <= 512) ? 64 : 128;
    }
    const int chunk_num = (attend_len + chunk_size - 1) / chunk_size;
    if (chunk_num > ESIMD_DEC_MAX_CHUNK_NUM_INT4) return 1;
    if (kv_pool_k == nullptr || kv_pool_v == nullptr) return 1;
    if (block_table == nullptr || page_size <= 0) return 1;
    (void)fa_layer_rank;

    try {
        auto& queue = get_queue();
        switch (seq_q) {
            case 2:
                submit_multiq_phase1_int4<2, true>(queue, q,
                    /*k=*/nullptr, /*v=*/nullptr,
                    kv_pool_k, kv_pool_v, block_table, page_size,
                    part_out, part_max, part_lse,
                    n_q_heads, n_kv_heads, attend_len,
                    chunk_size, chunk_num, scale, window_len);
                submit_multiq_phase2_int4<2>(queue,
                    part_out, part_max, part_lse, dst, n_q_heads, chunk_num);
                break;
            case 3:
                submit_multiq_phase1_int4<3, true>(queue, q,
                    /*k=*/nullptr, /*v=*/nullptr,
                    kv_pool_k, kv_pool_v, block_table, page_size,
                    part_out, part_max, part_lse,
                    n_q_heads, n_kv_heads, attend_len,
                    chunk_size, chunk_num, scale, window_len);
                submit_multiq_phase2_int4<3>(queue,
                    part_out, part_max, part_lse, dst, n_q_heads, chunk_num);
                break;
            case 4:
                submit_multiq_phase1_int4<4, true>(queue, q,
                    /*k=*/nullptr, /*v=*/nullptr,
                    kv_pool_k, kv_pool_v, block_table, page_size,
                    part_out, part_max, part_lse,
                    n_q_heads, n_kv_heads, attend_len,
                    chunk_size, chunk_num, scale, window_len);
                submit_multiq_phase2_int4<4>(queue,
                    part_out, part_max, part_lse, dst, n_q_heads, chunk_num);
                break;
            default: return 1;
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr,
            "[LAIATH] esimd_gqa_decode_multiq_chunked_paged error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr,
            "[LAIATH] esimd_gqa_decode_multiq_chunked_paged error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_gqa_decode_multiq_chunked_paged unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// Scalar bf16-KV GQA attention (full seq_q support).
// Static helpers are suffixed with _int4 to avoid collisions
// with mergeback's attention.cpp TU.
// ============================================================================
namespace {

constexpr int INT4_WARP_SIZE    = 16;
// Max attend_len the scalar bf16-KV decode kernel can process. Sets the
// SLM allocation for `attn_weights[ki]` (one float per K position).
// Was 4096 (Qwen3.6 default); bumped to 16384 to cover Gemma 4 SWA decode
// at long context — kernel writes attn_weights[0..attend_len) and would
// silently corrupt SLM past 4096, producing garbage logits at seq>4096
// (manifesting as token degeneration in cached e2e at L=8k).
// 16384*4 = 64 KB SLM, the per-WG ceiling on Arc 140V. Contexts beyond
// 16k require a chunked / streaming decode strategy that doesn't keep
// full attention weights in SLM — the entry point below REJECTS them
// (rc=1) rather than letting the kernel write past this allocation.
constexpr int INT4_MAX_SEQ_LEN  = 16384;

// P2.2-c: page-aware scalar bf16-KV GQA. `IS_PAGED=false` DCE's back to the
// pre-paging body — the outer block loop runs once with `page_size_eff =
// attend_len` so the inner-loop shape is unchanged.
template <bool IS_PAGED>
void kernel_gqa_attention_bf16_kv_int4(
    const float* __restrict__ q,
    const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    const uint16_t* __restrict__ kv_pool_k,
    const uint16_t* __restrict__ kv_pool_v,
    const int32_t*  __restrict__ block_table,
    int             page_size,
    float* __restrict__ dst,
    int seq_q,
    int /*seq_k*/,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    float scale,
    int q_start_pos,
    int window_len,
    const sycl::nd_item<1>& item,
    float* __restrict__ attn_weights)
{
    using sycl::ext::oneapi::bfloat16;
    const auto sg = item.get_sub_group();
    const int tid = sg.get_local_id()[0];
    const int gid = item.get_group(0);

    const int qi = gid / n_q_heads;
    const int qh = gid % n_q_heads;
    const int heads_per_kv = n_q_heads / n_kv_heads;
    const int kv_h = qh / heads_per_kv;

    const int abs_qi = q_start_pos + qi;
    const int attend_len = abs_qi + 1;
    // SWA lower bound. abs_qi is the q-token's absolute position.
    const int kv_lo = (window_len > 0) ? (abs_qi - window_len + 1) : 0;

    const int q_off = (qi * n_q_heads + qh) * head_dim;

    const int dims_per_thread_qk = head_dim / INT4_WARP_SIZE;
    const int d_start_qk = tid * dims_per_thread_qk;

    // Resolve K row pointer for absolute position `ki`.
    auto k_row = [&](int ki) -> const uint16_t* {
        if constexpr (IS_PAGED) {
            const int page = ki / page_size;
            const int slot = ki - page * page_size;
            const int32_t blk_id = block_table[page];
            const size_t row = (size_t)blk_id * (size_t)page_size + (size_t)slot;
            return kv_pool_k + (row * n_kv_heads + kv_h) * head_dim;
        } else {
            return k + ((size_t)ki * n_kv_heads + kv_h) * head_dim;
        }
    };
    auto v_row = [&](int ki) -> const uint16_t* {
        if constexpr (IS_PAGED) {
            const int page = ki / page_size;
            const int slot = ki - page * page_size;
            const int32_t blk_id = block_table[page];
            const size_t row = (size_t)blk_id * (size_t)page_size + (size_t)slot;
            return kv_pool_v + (row * n_kv_heads + kv_h) * head_dim;
        } else {
            return v + ((size_t)ki * n_kv_heads + kv_h) * head_dim;
        }
    };

    for (int ki = 0; ki < attend_len; ki++) {
        if (ki < kv_lo) {
            // SWA-masked slot: skip K dot product entirely; score = -INF.
            if (tid == 0) attn_weights[ki] = -3.4e+38f;
            continue;
        }
        const uint16_t* kp = k_row(ki);
        float partial = 0.0f;
        #pragma unroll
        for (int d = d_start_qk; d < d_start_qk + dims_per_thread_qk; d++) {
            float k_val = static_cast<float>(sycl::bit_cast<bfloat16>(kp[d]));
            partial += q[q_off + d] * k_val;
        }
        #pragma unroll
        for (int offset = INT4_WARP_SIZE / 2; offset > 0; offset >>= 1) {
            partial += sycl::permute_group_by_xor(sg, partial, offset);
        }
        if (tid == 0) {
            attn_weights[ki] = partial * scale;
        }
    }
    sycl::group_barrier(item.get_group());

    float max_score = -INFINITY;
    for (int ki = tid; ki < attend_len; ki += INT4_WARP_SIZE) {
        float s = attn_weights[ki];
        if (s > max_score) max_score = s;
    }
    #pragma unroll
    for (int offset = INT4_WARP_SIZE / 2; offset > 0; offset >>= 1) {
        float other = sycl::permute_group_by_xor(sg, max_score, offset);
        if (other > max_score) max_score = other;
    }

    float local_sum = 0.0f;
    for (int ki = tid; ki < attend_len; ki += INT4_WARP_SIZE) {
        float e = sycl::exp(attn_weights[ki] - max_score);
        attn_weights[ki] = e;
        local_sum += e;
    }
    #pragma unroll
    for (int offset = INT4_WARP_SIZE / 2; offset > 0; offset >>= 1) {
        local_sum += sycl::permute_group_by_xor(sg, local_sum, offset);
    }
    float inv_sum = (local_sum > 0.0f) ? (1.0f / local_sum) : 0.0f;

    for (int ki = tid; ki < attend_len; ki += INT4_WARP_SIZE) {
        attn_weights[ki] *= inv_sum;
    }
    sycl::group_barrier(item.get_group());

    const int dst_off = (qi * n_q_heads + qh) * head_dim;
    const int dims_per_thread = head_dim / INT4_WARP_SIZE;
    const int d_start = tid * dims_per_thread;

    // acc[] sized for head_dim up to 512 (32 = 512/16 with WARP_SIZE=16).
    // Gemma 4 FA layers have head_dim=512 → dims_per_thread=32. The original
    // acc[16] was sized for head_dim ≤ 256 (Qwen3.6 max) and silently
    // overflowed on Gemma 4 FA decode — corrupting stack and mangling the
    // output projection downstream. Same fix as scalar prefill SDP
    // (attention.cpp `kernel_gqa_attention`).
    float acc[32];
    for (int i = 0; i < dims_per_thread; i++) acc[i] = 0.0f;

    for (int ki = 0; ki < attend_len; ki++) {
        // SWA-masked slot: weight is 0 after softmax(-INF); skip V load.
        if (ki < kv_lo) continue;
        const float w = attn_weights[ki];
        const uint16_t* vp = v_row(ki);
        for (int i = 0; i < dims_per_thread; i++) {
            float v_val = static_cast<float>(sycl::bit_cast<bfloat16>(vp[d_start + i]));
            acc[i] += w * v_val;
        }
    }

    for (int i = 0; i < dims_per_thread; i++) {
        dst[dst_off + d_start + i] = acc[i];
    }
}

} // namespace

// Paged scalar bf16-KV (P2.2-c). Scalar fallback tier for when
// the ESIMD decode / multiq paths return rc!=0 on the paged path.
// `window_len`: 0 = causal-only; > 0 = SWA band-mask.
extern "C" LAIATH_API
int laiath_gqa_attention_bf16_kv_paged(
    const float* q, float* dst,
    int seq_q, int seq_k, int n_q_heads, int n_kv_heads, int head_dim,
    float scale, int q_start_pos,
    const uint16_t* kv_pool_k,
    const uint16_t* kv_pool_v,
    const int32_t*  block_table,
    int             page_size,
    int             fa_layer_rank,
    int             window_len)
{
    if (kv_pool_k == nullptr || kv_pool_v == nullptr) return 1;
    if (block_table == nullptr || page_size <= 0) return 1;
    // The kernel divides by n_q_heads and n_kv_heads (and by their ratio).
    if (n_q_heads <= 0 || n_kv_heads <= 0 || n_q_heads < n_kv_heads) return 1;
    // SLM bound. The kernel keeps the ENTIRE attention-weight row in the
    // `local_weights` SLM array and writes `attn_weights[ki]` for
    // ki in [0, attend_len) with no in-kernel clamp (see the score /
    // softmax / normalize loops above). The longest row this launch can
    // produce is the LAST query row: attend_len = q_start_pos + seq_q.
    // Past INT4_MAX_SEQ_LEN that write runs off the 64 KB local_accessor
    // and silently corrupts SLM (or faults). Reject the shape instead —
    // rc != 0 is this file's established "kernel cannot handle this
    // shape, caller should try another path" convention (same as the
    // head_dim / heads_per_kv / chunk_num guards on the ESIMD tiers), and
    // the only caller (`fa_decode_sdp_with_paging`, attention_qwen.rs)
    // already turns a nonzero rc from this Tier-3 fallback into a loud
    // error rather than proceeding with garbage.
    if (seq_q <= 0) return 1;
    if (q_start_pos < 0) return 1;
    if (q_start_pos + seq_q > INT4_MAX_SEQ_LEN) return 1;
    (void)fa_layer_rank;
    try {
        auto& queue = get_queue();
        const int n_groups = seq_q * n_q_heads;
        queue.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> local_weights(INT4_MAX_SEQ_LEN, h);
            h.parallel_for(
                sycl::nd_range<1>(n_groups * INT4_WARP_SIZE, INT4_WARP_SIZE),
                [=](sycl::nd_item<1> item) [[intel::reqd_sub_group_size(16)]] {
                    kernel_gqa_attention_bf16_kv_int4<true>(
                        q, /*k=*/nullptr, /*v=*/nullptr,
                        kv_pool_k, kv_pool_v, block_table, page_size,
                        dst, seq_q, seq_k, n_q_heads, n_kv_heads, head_dim,
                        scale, q_start_pos, window_len, item, local_weights.get_pointer());
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] gqa_attention_bf16_kv_paged error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] gqa_attention_bf16_kv_paged error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] gqa_attention_bf16_kv_paged unknown foreign exception\n");
        return -3;
    }
}
