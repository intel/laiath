// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Fused-dequant TurboQuant-K3V4 paged SDP — doubleGRF (LGRF) variant.
//
// Eliminates the standalone TQ-decompress → bf16-scratch → SDP-bf16 pipeline
// by consuming TQ-packed K/V *directly* inside the V2 LGRF chunked phase1
// kernel. Reduces per-round DRAM traffic ~3× on the verify hot path:
//   pre-fuse: read 96+128=224 B packed (decompress kernel) + write 1024 B bf16
//             scratch + read 1024 B bf16 (SDP kernel) = 2272 B / token
//   post-fuse: read 96+128=224 B packed (SDP kernel only) = 224 B / token
//
// Math equivalence (exploits orthogonal FWHT):
//   <q, IFWHT(c) * (1/sqrt(256))> = <FWHT(q) * (1/sqrt(256)), c>
// FWHT is symmetric so FWHT == IFWHT as a butterfly operation. We apply
// FWHT to Q ONCE per kernel launch (per loaded q-head) at start, fold
// scale * FWHT_NORM into that one Q transform, then per-token compute
// `kq = dot(q_fwht_scaled, c_K_centroid_lookup)` directly — no per-token
// FWHT, no per-token bf16 materialization.
//
// V has no FWHT (compress only quantizes). Per-token: read 128 packed bytes,
// unpack 256 4-bit indices (2 idx/byte), apply (val = idx * v_scale + v_zero)
// uniform-affine per-vector, accumulate weighted (output += w * V).
//
// Phase 2 reduction is unchanged — kernel emits the same part_out / part_max
// / part_lse layout as the bf16 v2_lgrf kernel, so callers reuse the existing
// `submit_multiq_phase2_lgrf` reducer.
//
// Same dispatch table as the bf16 paged variant:
//   QLEN ∈ {1,2,3,4}, QHPT ∈ {1,2,3,4,6,8,12,16}, SPB == CS ∈ {128,256,512,1024}
// (skip-self SLM reduce CS/SPB > 1 not implemented in v1 — fall back to bf16
// path on those shapes.)

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/common.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <atomic>
#include <cstdio>
#include <cstdint>

#if defined(_WIN32)
  #define LAIATH_LGRF_API __declspec(dllexport)
#else
  #define LAIATH_LGRF_API __attribute__((visibility("default")))
#endif

namespace esimd = sycl::ext::intel::esimd;
namespace xmem  = sycl::ext::intel::experimental::esimd;
using esimd::simd;
using esimd::block_load;
using esimd::block_store;

// ---- ULT adapter: this file is linked directly by the experiment harness,
// not as part of laiath_kernels_lgrf.dll. The production DLL imports
// laiath_get_active_queue_ptr from its main DLL; provide it here (the
// dllimport declaration is REPLACED — icpx rejects a dllimport declaration
// plus a local definition), backed by the queue the harness passes in.
// The rest of the production body is untouched.
sycl::queue* g_ult_queue = nullptr;
extern "C" void* laiath_get_active_queue_ptr(void) { return g_ult_queue; }

static sycl::queue& get_queue_lgrf_tq() {
    void* ptr = laiath_get_active_queue_ptr();
    if (!ptr) {
        std::fprintf(stderr, "[LGRF-TQ] FATAL: main DLL active queue is null\n");
        std::abort();
    }
    return *reinterpret_cast<sycl::queue*>(ptr);
}

namespace tq_ult_detail {

static constexpr int KEY_PACKED_BYTES   = 96;   // 256 * 3 bits / 8
static constexpr int VALUE_PACKED_BYTES = 128;  // 256 * 4 bits / 8 (k3v4 uniform)
static constexpr int NUM_K_CENTROIDS    = 8;
// 1 / sqrt(256) — same constant the decompress kernel used to multiply through.
static constexpr float FWHT_NORM = 1.0f / 16.0f;

// In-register FWHT on a simd<float, 256>. 8 butterfly stages.
// At each stride s, partition the 256 elements into groups of 2s; in each
// group the lower-s and upper-s halves transform as
//     new_lower = lower + upper
//     new_upper = lower - upper
// This is identical to the cooperative SLM butterfly in turboquant_paged.cpp
// (lines 80-92 forward / 297-310 inverse — they are the same op because the
// Hadamard butterfly is its own inverse up to a global 1/N normalization).
template<int N>
static inline void fwht_inplace_simd(simd<float, N>& x) {
    static_assert(N == 256, "FWHT specialized for 256");
    // 8 explicit stages so the unroller emits straight-line code — friendlier
    // to the IGC register allocator than templated recursion. At each stride
    // s the partition is groups of 2s consecutive elements; lower-s and
    // upper-s halves transform as (lo+hi, lo-hi).
    #define FWHT_STAGE(STRIDE)                                                \
        do {                                                                  \
            constexpr int S = (STRIDE);                                       \
            _Pragma("unroll")                                                 \
            for (int g = 0; g < 256; g += 2 * S) {                            \
                auto lo_v = x.template select<S, 1>(g);                       \
                auto hi_v = x.template select<S, 1>(g + S);                   \
                simd<float, S> lo = lo_v;                                     \
                simd<float, S> hi = hi_v;                                     \
                x.template select<S, 1>(g)     = lo + hi;                     \
                x.template select<S, 1>(g + S) = lo - hi;                     \
            }                                                                 \
        } while (0)
    FWHT_STAGE(1);
    FWHT_STAGE(2);
    FWHT_STAGE(4);
    FWHT_STAGE(8);
    FWHT_STAGE(16);
    FWHT_STAGE(32);
    FWHT_STAGE(64);
    FWHT_STAGE(128);
    #undef FWHT_STAGE
}

// Phase1: chunked TQ-paged multi-Q decode. Same structure as
// submit_multiq_v2_lgrf_phase1<IS_PAGED=true> but K/V reads go through
// TQ-packed pools and get dequantized inline.
//   CHUNK_SIZE_T : tokens per chunk (= product output block in part_*)
//   SP_BLK_SIZE  : tokens per thread. CHUNK_SIZE_T % SP_BLK_SIZE == 0;
//                  sp_blk_num_per_t = CHUNK_SIZE_T / SP_BLK_SIZE threads per
//                  WG cooperatively cover the chunk and fuse partials via
//                  SLM (skip-self layout — see bf16 ref:371-482) before
//                  emitting ONE partial per (chunk, axis_slot) into the
//                  global part_* buffers. Same layout as v1 multiq phase2.
//   Q_HEAD_PER_T : axis slots per thread
//   axis_groups_per_g = (QLEN * headQ/headKv) / Q_HEAD_PER_T
// SKIP_DEQUANT (debug/probe template parameter): when true, bypasses the
// triplet→merge dequant pipeline entirely and synthesizes K/V from a
// single byte of the packed stream broadcast to HD floats. Memory load
// pattern is preserved (same block_load shapes) so the LSC traffic is
// identical to the real kernel. The synthesized K/V still feed the
// QK dot + V·w accumulator, so the compiler cannot dead-store-eliminate
// the unpacked path. Used by the `tq_no_dequant_probe` ULT to isolate
// dequant compute cost from the surrounding SDP shell. Cossim is NOT
// preserved when SKIP_DEQUANT=true — output is meaningless.
template<int HD_T, int HEADQ_T, int HEADKV_T, int QLEN_T,
         int Q_HEAD_PER_T, int SP_BLK_SIZE, int CHUNK_SIZE_T,
         bool SKIP_DEQUANT = false>
int submit_tq_paged_v2_lgrf_phase1(
    sycl::queue& queue,
    const float*    q,
    const uint8_t*  kv_pool_k_packed,   // [phys_row, head, 96B]
    const uint8_t*  kv_pool_v_packed,   // [phys_row, head, 64B]
    const uint16_t* kv_pool_k_scale,    // [phys_row, head] fp16 (issue #481)
    const uint16_t* kv_pool_v_scale,    // [phys_row, head] fp16 (issue #481)
    const float*    key_centroids,      // [8] f32
    const float*    val_centroids,      // [4] f32
    const int32_t*  block_table,        // [n_pages]
    int             page_size,
    float*          part_out,
    float*          part_max,
    float*          part_lse,
    int attend_len,
    int chunk_num,
    float scale)
{
    using namespace sycl::ext::intel::esimd;
    static_assert(HEADQ_T % HEADKV_T == 0, "headQ must be multiple of headKv");
    constexpr int q_head_num_per_kv_head = HEADQ_T / HEADKV_T;
    constexpr int Q_AXIS = QLEN_T * q_head_num_per_kv_head;
    static_assert(Q_AXIS % Q_HEAD_PER_T == 0, "Q_HEAD_PER_T must divide Q_AXIS");
    constexpr int axis_groups_per_g = Q_AXIS / Q_HEAD_PER_T;
    static_assert(CHUNK_SIZE_T % SP_BLK_SIZE == 0,
                  "chunk_size must be multiple of sp_blk_size");
    constexpr int sp_blk_num_per_t = CHUNK_SIZE_T / SP_BLK_SIZE;

    const int history = attend_len - QLEN_T;

    sycl::range<3> GlobalRange(1,
        (size_t)(chunk_num * sp_blk_num_per_t),
        (size_t)(HEADKV_T * axis_groups_per_g));
    sycl::range<3> LocalRange(1, (size_t)sp_blk_num_per_t, (size_t)axis_groups_per_g);

    queue.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::nd_range<3>(GlobalRange, LocalRange),
            [=](sycl::nd_item<3> ndi) SYCL_ESIMD_KERNEL {
                constexpr int HD = HD_T;
                constexpr int HEADQ = HEADQ_T;
                constexpr int HEADKV = HEADKV_T;
                constexpr int QLEN = QLEN_T;

                // SLM only needed when sp_blk_num_per_t > 1. Skip-self layout
                // (mirrors bf16 ref kernel sdp_decode_multiq_v2_lgrf.cpp:106-126):
                // sp_blk=0 keeps its partial in registers; only sp_blk∈[1,sp_blks)
                // stage to SLM. Layout (reduce_slots = sp_blk_num_per_t - 1
                // per axis_group):
                //   [out  : axis_groups × reduce_slots × Q_HEAD_PER_T × HD × fp32]
                //   [max  : axis_groups × reduce_slots × Q_HEAD_PER_T × fp32     ]
                //   [lse  : axis_groups × reduce_slots × Q_HEAD_PER_T × fp32     ]
                constexpr int reduce_slots = sp_blk_num_per_t - 1;
                constexpr int slm_out_bytes =
                    (reduce_slots > 0)
                        ? axis_groups_per_g * reduce_slots * Q_HEAD_PER_T * HD * (int)sizeof(float)
                        : 0;
                constexpr int slm_meta_bytes =
                    (reduce_slots > 0)
                        ? axis_groups_per_g * reduce_slots * Q_HEAD_PER_T * (int)sizeof(float)
                        : 0;
                constexpr int slm_softmax_total =
                    (sp_blk_num_per_t > 1) ? (slm_out_bytes + 2 * slm_meta_bytes) : 16;
                // OPT step 1 (slm_gather K centroid table):
                // Allocate 32B for K table (8 f32) at the END of SLM after the
                // softmax-reduce buffer. Avoids colliding with the skip-self
                // softmax reduce layout. WG-startup initializes the table once
                // via axis=0 sp_blk=0 thread; all threads then use slm_gather
                // to pull K centroid floats by index inside the per-token loop,
                // replacing the 7-deep K-merge chain.
                //
                // V no longer needs an SLM centroid table (k3v4 uniform
                // dequant is computed inline as `idx * v_scale + v_zero`
                // from per-vector affine pair stored alongside the packed V).
                constexpr int slm_kCent_bytes = NUM_K_CENTROIDS * (int)sizeof(float);
                constexpr uint32_t slm_kCent_off = (uint32_t)slm_softmax_total;
                // OPT step 2 (cooperative per-token K/V dequant — sp_blk_num_per_t == 1 only):
                // 4 axis_group threads share the same kv_head and previously
                // each did a FULL K+V dequant per token (4× redundant). Now
                // each thread does HD/axis_groups_per_g = 64-element slice,
                // writes to a shared SLM slot, then a barrier + slm_block_load
                // gives all 4 threads the full 256-float K and V. Trades
                // 1 barrier/token for 3× dequant work elimination.
                //
                // Only enabled for the no-SLM-reduce path (sp_blk_num_per_t==1)
                // which is the WL-05 hot dispatch ((3,6,512,512), (1,2,512,512),
                // (3,6,1024,1024), (1,2,1024,1024)). For sp_blk_num_per_t > 1,
                // each sp_blk thread works on different tokens — co-op dequant
                // would need per-sp_blk SLM slots; kept on step-1 path for now.
                constexpr bool COOP_DEQUANT_ENABLED = (sp_blk_num_per_t == 1);
                constexpr int slm_kSlot_bytes =
                    COOP_DEQUANT_ENABLED ? (HD_T * (int)sizeof(float)) : 0;
                constexpr int slm_vSlot_bytes =
                    COOP_DEQUANT_ENABLED ? (HD_T * (int)sizeof(float)) : 0;
                constexpr uint32_t slm_kSlot_off =
                    (uint32_t)(slm_softmax_total + slm_kCent_bytes);
                constexpr uint32_t slm_vSlot_off =
                    (uint32_t)(slm_softmax_total + slm_kCent_bytes
                               + slm_kSlot_bytes);
                constexpr int slm_total =
                    slm_softmax_total + slm_kCent_bytes
                    + slm_kSlot_bytes + slm_vSlot_bytes;
                slm_init(slm_total);

                // get_group(1) returns 0..chunk_num-1 directly (GroupCount[1] =
                // GlobalRange[1] / LocalRange[1] = chunk_num × sp_blk_num_per_t /
                // sp_blk_num_per_t = chunk_num). NOTE: the bf16 v2 LGRF
                // reference (sdp_decode_multiq_v2_lgrf.cpp:128) does
                // `chunk_idx = ndi.get_group(1) / sp_blk_num_per_t` which is a
                // latent bug — that file's CS/SPB > 1 dispatches were never
                // exercised by the engine (always passes sp_blk_size = cs).
                // Verified by ULT cossim 0.704 with the bf16 ref formula at
                // CS/SPB=2; correct formula `= get_group(1)` covers all chunks.
                int chunk_idx      = (int)ndi.get_group(1);
                int sp_blk_idx     = (int)ndi.get_local_id(1);
                int kv_head_idx    = (int)ndi.get_group(2);
                int axis_group_idx = (int)ndi.get_local_id(2);
                int axis_base      = axis_group_idx * Q_HEAD_PER_T;

                uint32_t kvLogicalOffset =
                    (uint32_t)(chunk_idx * CHUNK_SIZE_T + sp_blk_idx * SP_BLK_SIZE);

                // -------- Load K centroid table into per-thread registers
                // (8 f32, free; only 8 GRF slots out of 256).
                // Done once per kernel; kept live across the per-token loop.
                // V (k3v4 uniform) does NOT use a centroid table — dequant is
                // computed inline as `idx * v_scale + v_zero`.
                // ULT adapter: the pilot stores a per-KV-head centroid table
                // [head][8]; production passes a single [8] table. Index by
                // kv_head_idx (grid z) to keep the per-head tables.
                simd<float, NUM_K_CENTROIDS> kCent;
                #pragma unroll
                for (int j = 0; j < NUM_K_CENTROIDS; j++) {
                    kCent[j] = key_centroids[kv_head_idx * NUM_K_CENTROIDS + j];
                }
                (void)val_centroids;  // ABI-kept; V dequant is uniform-affine.
                // OPT step 1 — publish K centroid table to SLM once per WG.
                // Only the (sp_blk=0, axis_group=0) thread writes; barrier syncs
                // the whole WG before any thread does its first slm_gather.
                if (sp_blk_idx == 0 && axis_group_idx == 0) {
                    slm_block_store<float, NUM_K_CENTROIDS>(slm_kCent_off, kCent);
                }
                barrier();

                // -------- Load Q for this thread's Q_HEAD_PER_T axis slots.
                // Apply FWHT in registers per q-head. Do NOT pre-scale the Q
                // vector — the reference bf16 v2_lgrf kernel applies scale
                // POST-multiplied (`kq_out = dot(q, k) * scale`) and the fp32
                // accumulation order matters for verify-vs-draft logit parity
                // (see sdp_decode_multiq_v2_lgrf.cpp:276 + comments at :143-150
                // explaining that v1/v2 kept the scale out of the inner dot
                // specifically to avoid a ~1 ULP shift that was killing MTP
                // accept rate from ~88% to ~70%). We mirror that order here:
                // the per-token scale fold happens AFTER `reduce_sum(q_fwht *
                // c)` returns the unscaled dot, then `* (scale * FWHT_NORM)`.
                simd<float, Q_HEAD_PER_T * HD> qIn;
                #pragma unroll
                for (int hh = 0; hh < Q_HEAD_PER_T; hh++) {
                    int axis = axis_base + hh;
                    int qi   = axis / q_head_num_per_kv_head;
                    int qh_local = axis % q_head_num_per_kv_head;
                    int q_head_idx = kv_head_idx * q_head_num_per_kv_head + qh_local;
                    const float* qp = q + ((size_t)qi * HEADQ + q_head_idx) * HD;
                    #pragma unroll
                    for (int c = 0; c < HD / 64; c++) {
                        qIn.template select<64, 1>(hh * HD + c * 64) =
                            block_load<float, 64>(qp + c * 64);
                    }
                }

                // FWHT each q-head individually (in place). NO pre-scale.
                #pragma unroll
                for (int hh = 0; hh < Q_HEAD_PER_T; hh++) {
                    simd<float, HD> qh = qIn.template select<HD, 1>(hh * HD);
                    fwht_inplace_simd<HD>(qh);
                    qIn.template select<HD, 1>(hh * HD) = qh;
                }
                // Post-multiply scale folded with FWHT_NORM=1/sqrt(256). The
                // per-token reduce returns dot(q_fwht, c_K) and is then
                // multiplied by this constant — bit-identical reduction order
                // to the reference path's `dot(q, k_bf16) * scale`.
                const float kq_post_scale = scale * FWHT_NORM;

                simd<float, Q_HEAD_PER_T>      maxKq          = -3.4e+38f;
                simd<float, Q_HEAD_PER_T>      old_maxKq      = -3.4e+38f;
                simd<float, Q_HEAD_PER_T * HD> output         = 0;
                simd<float, Q_HEAD_PER_T>      lse            = 0;

                int valid_t = SP_BLK_SIZE;
                {
                    int tok_end = attend_len - (int)kvLogicalOffset;
                    if (tok_end < valid_t) valid_t = tok_end > 0 ? tok_end : 0;
                }

                // === Paged block_table rolling-window hoist (mirrors bf16 kernel) ===
                int32_t cur_blk_id  = 0;
                int32_t next_blk_id = 0;
                int page_local_slot = 0;
                int next_page_abs   = 0;
                {
                    int ki0 = (int)kvLogicalOffset;
                    int page0 = ki0 / page_size;
                    page_local_slot = ki0 - page0 * page_size;
                    cur_blk_id = block_table[page0];
                    next_page_abs = page0 + 1;
                    if (page_local_slot + valid_t > page_size) {
                        next_blk_id = block_table[next_page_abs];
                    }
                }

                // === Page-tiled per-token loop (Round-3 restructure) ===
                // Outer while = per-page; inner for = per-slot WITHIN a page.
                // Inner-loop body is byte-identical to the prior flat per-token
                // body except:
                //   - `t_global = t_outer + t_inner` for `ki` computation,
                //   - `cur_blk_id` is constant in the inner loop (no rollover
                //     branch inside),
                //   - `page_local_slot` only increments inside; never wraps.
                // The page-rollover branch lives OUTSIDE the inner loop and
                // fires at most ceil(valid_t / page_size) times per chunk
                // instead of valid_t times. Edge cases:
                //   - valid_t == 0: outer while body never executes.
                //   - single page covers chunk: outer iterates once, the
                //     post-inner page-boundary block does not execute (because
                //     t == valid_t after inner).
                int t = 0;
                while (t < valid_t) {
                    // Slots remaining in current page bounded by chunk tail.
                    int slots_remaining_in_page  = page_size - page_local_slot;
                    int slots_remaining_in_chunk = valid_t - t;
                    int inner_trip = (slots_remaining_in_page < slots_remaining_in_chunk)
                                     ? slots_remaining_in_page : slots_remaining_in_chunk;
                    int t_outer = t;

                    // EXPERIMENT: unroll 2 so the compiler can software-pipeline
                    // the K/V loads against the dot/softmax compute (latency-bound).
                    #pragma unroll 2
                    for (int t_inner = 0; t_inner < inner_trip; t_inner++) {
                        int t_global = t_outer + t_inner;
                        int ki = (int)kvLogicalOffset + t_global;

                        // Resolve packed K/V row pointers (independent buffers).
                        size_t row = (size_t)cur_blk_id * (size_t)page_size + (size_t)page_local_slot;
                        const uint8_t* kp =
                            kv_pool_k_packed + (row * HEADKV + kv_head_idx) * KEY_PACKED_BYTES;
                        const uint8_t* vp =
                            kv_pool_v_packed + (row * HEADKV + kv_head_idx) * VALUE_PACKED_BYTES;

                        // Prefetch K/V for the next inner iter (t_inner+1) into L2.
                        // Page-internal: never crosses page boundary, so the prior
                        // `next_slot >= page_size ? next_blk_id : cur_blk_id` branch
                        // is subsumed (Item A is automatic — blk_id1 == cur_blk_id,
                        // next_slot == page_local_slot + 1, both unconditional).
                        // NOTE: when t_inner == inner_trip - 1 AND there are more
                        // pages, ideally prefetch the FIRST slot of the next page;
                        // skipped for now — last-iter cold-start of next page
                        // amortizes over its 128 slots.
                        // Prefetch next slot's K (96B) and V (128B) into L2.
                        if (t_inner + 1 < inner_trip) {
                            size_t row1 = (size_t)cur_blk_id * (size_t)page_size
                                        + (size_t)(page_local_slot + 1);
                            const uint8_t* kp1 =
                                kv_pool_k_packed + (row1 * HEADKV + kv_head_idx) * KEY_PACKED_BYTES;
                            const uint8_t* vp1 =
                                kv_pool_v_packed + (row1 * HEADKV + kv_head_idx) * VALUE_PACKED_BYTES;
                            // 96B K: prefetch 128B (covers K + 32B of the next
                            // buffer region; harmless over-fetch).
                            xmem::lsc_prefetch<uint8_t, 128,
                                         xmem::lsc_data_size::default_size,
                                         xmem::cache_hint::cached,
                                         xmem::cache_hint::cached>(kp1);
                            xmem::lsc_prefetch<uint8_t, 128,
                                         xmem::lsc_data_size::default_size,
                                         xmem::cache_hint::cached,
                                         xmem::cache_hint::cached>(vp1);
                        }

                        // -------- Load packed K (96 bytes) and unpack 256 3-bit indices.
                        // Vectorized strategy:
                        //   1. block_load 96 B as 64+32. Treat as 32 byte-triplets (3 B each).
                        //   2. SIMD-strided gather of byte0/byte1/byte2 across 32 triplets
                        //      → 3 × simd<uint32_t, 32>. Combine to 32 triplet uint32s.
                        //   3. For each j in 0..8 (the 8 indices per triplet), shift by 3*j
                        //      and mask 0x7 → simd<uint8_t, 32> indices for that j-slot.
                        //   4. Use chained merge over 8 K centroids to convert idx→float.
                        //   5. Strided write: kDequant[g*8 + j] = vec_for_j[g].
                        // Always do the same block_loads — memory traffic
                        // is the variable we want to hold constant between
                        // the dequant and SKIP_DEQUANT modes.
                        // EXPERIMENT: single 96B K load (1 LSC message; was 64+32).
                        simd<uint8_t, 96> packK96 = block_load<uint8_t, 96>(kp);
                        simd<uint8_t, 128> packV = block_load<uint8_t, 128>(vp);

                        simd<float, HD> kDequant;
                        simd<float, HD> vDequant;

                        if constexpr (SKIP_DEQUANT) {
                            // PROBE MODE: derive a single fake float per token
                            // from the loaded bytes (preserves data-dependency
                            // chain — IGC cannot DCE the load) and broadcast.
                            // Output is meaningless; this exists only to time
                            // the SDP shell without dequant compute cost.
                            float fakeK = (float)(uint32_t)packK96[0] * (1.0f / 255.0f);
                            float fakeV = (float)(uint32_t)packV [0] * (1.0f / 255.0f);
                            kDequant = simd<float, HD>(fakeK);
                            vDequant = simd<float, HD>(fakeV);
                            // Touch the rest of the loaded bytes so they
                            // can't be optimized into a single-byte read.
                            kDequant[1] += (float)(uint32_t)packK96[64] * 1e-9f;
                        } else if constexpr (COOP_DEQUANT_ENABLED && axis_groups_per_g > 1) {
                            // OPT step 2 — cooperative slice dequant.
                            // 4 axis_group threads (axis_groups_per_g) share
                            // the same kv_head; each handles 1/4 of K and V
                            // (HD/axis_groups_per_g = 64 elements). Threads
                            // write slices into SLM; one barrier; then all
                            // threads load the full 256-float K/V back from
                            // SLM. Eliminates the 4× redundant dequant.
                            //
                            // Per-thread slice mapping:
                            //   axis_group_idx (0..3) → K positions
                            //     [axis_group_idx*64 .. axis_group_idx*64+64)
                            //   Same range for V.
                            // Original K layout: kIdx[g*8+j] for g in 0..32,
                            // j in 0..8. Slicing on g (8 triplets each) covers
                            // contiguous output positions.
                            constexpr int slice_size      = HD / axis_groups_per_g;     // 64
                            constexpr int triplets_per_g  = 32 / axis_groups_per_g;     // 8
                            // k3v4: V uses 4 bits per element, 2 idx/byte.
                            // v_bytes_per_g covers slice_size elements = slice_size/2 bytes = 32.
                            constexpr int v_bytes_per_g   = 128 / axis_groups_per_g;    // 32

                            const int slice_byte_off_k = axis_group_idx * slice_size * 4;
                            const int slice_byte_off_v = axis_group_idx * slice_size * 4;
                            const int triplet_byte_off = axis_group_idx * triplets_per_g * 3;

                            simd<uint8_t, 96> packK;
                            packK = packK96;

                            // Build only THIS thread's 8 triplets.
                            simd<uint32_t, triplets_per_g> b0_s =
                                packK.template select<triplets_per_g, 3>(triplet_byte_off + 0);
                            simd<uint32_t, triplets_per_g> b1_s =
                                packK.template select<triplets_per_g, 3>(triplet_byte_off + 1);
                            simd<uint32_t, triplets_per_g> b2_s =
                                packK.template select<triplets_per_g, 3>(triplet_byte_off + 2);
                            simd<uint32_t, triplets_per_g> triplet_s =
                                b0_s | (b1_s << 8) | (b2_s << 16);

                            simd<uint32_t, slice_size> kIdx_s;
                            #pragma unroll
                            for (int j = 0; j < 8; j++) {
                                simd<uint32_t, triplets_per_g> idx_j =
                                    (triplet_s >> (uint32_t)(3 * j)) & (uint32_t)0x7;
                                kIdx_s.template select<triplets_per_g, 8>(j) = idx_j;
                            }
                            simd<uint32_t, slice_size> kOff_s =
                                (kIdx_s << 2) + slm_kCent_off;
                            simd<float, slice_size> kSlice =
                                slm_gather<float, slice_size>(kOff_s);

                            // V: k3v4 uniform 4-bit. This thread's slice_size/2 packV bytes
                            // (= v_bytes_per_g = 32 bytes) cover slice_size = 64 elements,
                            // 2 idx/byte. vSlice contains the 4-bit idx as float; the
                            // (scale, zero) per-vector affine is applied AFTER the SLM
                            // round-trip in the unified post-dequant block below.
                            //
                            // 2026-05-29 perf fix: prior version had a scalar
                            // `for (e=0..slice_size) vSlice[e] = (float)vIdx_s[e];`
                            // loop which IGC lowered to per-element scalar
                            // convert+scatter — about 0.2 ms/call extra at 32K
                            // and a major contributor to the K3V4 perf
                            // regression. The vectorized form below uses
                            // strided `select<N, 2>` writes + implicit SIMD
                            // u8→f32 widening, completing the unpack in 2-3
                            // ESIMD instructions.
                            simd<uint8_t, v_bytes_per_g> packV_s =
                                packV.template select<v_bytes_per_g, 1>(
                                    axis_group_idx * v_bytes_per_g);
                            simd<uint8_t, v_bytes_per_g> idx_lo_u8 =
                                packV_s & (uint8_t)0x0F;
                            simd<uint8_t, v_bytes_per_g> idx_hi_u8 =
                                (packV_s >> 4) & (uint8_t)0x0F;
                            // Widen u8 → f32 in SIMD (no scalar loop).
                            simd<float, v_bytes_per_g> f_lo = idx_lo_u8;
                            simd<float, v_bytes_per_g> f_hi = idx_hi_u8;
                            // Strided write into the slice: even = low nibble,
                            // odd = high nibble. select<N, 2>(0) writes
                            // positions 0,2,4,...; (1) writes 1,3,5,...
                            simd<float, slice_size> vSlice;
                            vSlice.template select<v_bytes_per_g, 2>(0) = f_lo;
                            vSlice.template select<v_bytes_per_g, 2>(1) = f_hi;

                            // Publish slice; barrier; reload full HD.
                            slm_block_store<float, slice_size>(
                                slm_kSlot_off + slice_byte_off_k, kSlice);
                            slm_block_store<float, slice_size>(
                                slm_vSlot_off + slice_byte_off_v, vSlice);
                            barrier();
                            kDequant = slm_block_load<float, HD>(slm_kSlot_off);
                            vDequant = slm_block_load<float, HD>(slm_vSlot_off);
                        } else {
                            // OPT step 1 — slm_gather without cooperative slicing
                            // (used for COOP_DEQUANT_ENABLED=false paths, e.g.
                            // sp_blk_num_per_t > 1 SLM-on dispatches, or trivial
                            // axis_groups_per_g==1 cases).
                            simd<uint8_t, 96> packK;
                            packK = packK96;

                            simd<uint32_t, 32> b0 = packK.template select<32, 3>(0);
                            simd<uint32_t, 32> b1 = packK.template select<32, 3>(1);
                            simd<uint32_t, 32> b2 = packK.template select<32, 3>(2);
                            simd<uint32_t, 32> triplet = b0 | (b1 << 8) | (b2 << 16);

                            simd<uint32_t, HD> kIdx;
                            #pragma unroll
                            for (int j = 0; j < 8; j++) {
                                simd<uint32_t, 32> idx_j =
                                    (triplet >> (uint32_t)(3 * j)) & (uint32_t)0x7;
                                kIdx.template select<32, 8>(j) = idx_j;
                            }
                            simd<uint32_t, HD> kOff = (kIdx << 2) + slm_kCent_off;
                            kDequant = slm_gather<float, HD>(kOff);

                            // V: k3v4 uniform 4-bit (2 idx per byte across 128 bytes).
                            // Unpack: byte b → (low 4-bit, high 4-bit) at positions (2b, 2b+1).
                            //
                            // 2026-05-29 perf fix: prior code had a 128-iter
                            // scalar `for (b=0..128) vDequant[2*b]=...` loop —
                            // IGC lowered it to per-element scatter instead of
                            // recognizing the strided pattern. The vectorized
                            // form below uses simd u8 ops + select<N, 2>
                            // strided write to issue the unpack as ~3 ESIMD
                            // instructions covering all 256 elements.
                            simd<uint8_t, 128> idx_lo_u8 = packV & (uint8_t)0x0F;
                            simd<uint8_t, 128> idx_hi_u8 = (packV >> 4) & (uint8_t)0x0F;
                            simd<float, 128> f_lo = idx_lo_u8;
                            simd<float, 128> f_hi = idx_hi_u8;
                            vDequant.template select<128, 2>(0) = f_lo;
                            vDequant.template select<128, 2>(1) = f_hi;
                        }

                        // === Issue #481: per-vector scale + norm correction ===
                        // K dequant after the centroid-lookup above gives a
                        // unit-σ vector at the Lloyd-Max design point. We:
                        //   1. Apply norm correction: divide kDequant by ‖C‖₂
                        //      so the centroid-vector direction is restored to
                        //      unit norm (mirrors vLLM `_nc` preset).
                        //   2. Multiply by per-vector fp16 scale (rms / (1/16))
                        //      so the reconstructed K has the original ‖x‖₂.
                        // Without (1), Lloyd-Max picked centroids' L2 length
                        // depends on which 256 idx happened to be picked → the
                        // reconstructed K's norm drifts each layer. Without (2),
                        // the centroid grid is at sigma=1/16 but actual input
                        // is sigma~1.5 → 92% saturation.
                        if constexpr (!SKIP_DEQUANT) {
                            // EXPERIMENT: scales from a SEPARATE buffer (kernel
                            // reads kv_pool_k_scale as [row*HEADKV+head][4] uint16:
                            // [0]=k_scale, [1]=v_scale, [2]=v_zero, [3]=pad).
                            const size_t sc_off = (row * HEADKV + kv_head_idx) * 2;  // uint32 index
                            simd<uint32_t, 2> sc =
                                block_load<uint32_t, 2>(
                                    reinterpret_cast<const uint32_t*>(kv_pool_k_scale) + sc_off);
                            uint16_t k_scale_u16 = (uint16_t)(sc[0] & 0xFFFFu);
                            uint16_t v_scale_u16 = (uint16_t)(sc[0] >> 16);
                            uint16_t v_zero_u16  = (uint16_t)(sc[1] & 0xFFFFu);
                            float k_scale_vec = sycl::bit_cast<sycl::half>(k_scale_u16);
                            float v_scale_vec = sycl::bit_cast<sycl::half>(v_scale_u16);
                            float v_zero_vec  = sycl::bit_cast<sycl::half>(v_zero_u16);
                            kDequant = kDequant * k_scale_vec;
                            vDequant = vDequant * v_scale_vec + v_zero_vec;
                        }

                        // -------- QK dot product: q_fwht · kDequant, then post-multiply
                        // (scale * FWHT_NORM). Mirrors the reference kernel's
                        // `kq = dot(q, k_bf16) * scale` ordering exactly — same
                        // fp32 accumulation order, same ULP-level result modulo
                        // bf16/fwht reconstruction differences.
                        simd<float, Q_HEAD_PER_T> kq_out;
                        #pragma unroll
                        for (int hh = 0; hh < Q_HEAD_PER_T; hh++) {
                            float dot = reduce<float>(
                                qIn.template select<HD, 1>(hh * HD) * kDequant, std::plus<>());
                            kq_out[hh] = dot * kq_post_scale;
                        }

                        // DEBUG: dump kernel-internal values into part_max's
                        // unused slot 127 (chunk 127 never launched; single writer)
                        if (chunk_idx == 0 && sp_blk_idx == 0
                            && axis_group_idx == 0 && kv_head_idx == 0 && t_global == 0) {
                            float* dbg = part_max + (127 * QLEN_T) * HEADQ_T;
                            dbg[0] = kq_post_scale;
                            dbg[1] = kq_out[0];
                            dbg[2] = kDequant[0];
                            dbg[3] = kDequant[1];
                            dbg[4] = qIn[0];
                            dbg[5] = qIn[1];
                            dbg[6] = qIn[256];
                        }

                        // Causal mask: vectorize the 6 scalar branches into one SIMD compare + merge.
                        // All variables are per-token short-lived (declared at this scope) — DO NOT
                        // hoist `qi_local`, `ki_vec`, or `hist_plus_qi` above the for-loop. Last round
                        // did exactly that and tripped a doubleGRF spill at qhpt=6 (+91% slowdown).
                        // `axis_base` is thread-invariant and `q_head_num_per_kv_head` is constexpr,
                        // so IGC should fold qi_local[] into immediate constants at zero register cost.
                        simd<int, Q_HEAD_PER_T> qi_local;
                        #pragma unroll
                        for (int hh = 0; hh < Q_HEAD_PER_T; hh++) {
                            qi_local[hh] = (axis_base + hh) / q_head_num_per_kv_head;
                        }
                        auto causal_mask = (simd<int, Q_HEAD_PER_T>(ki) >
                                            simd<int, Q_HEAD_PER_T>(history) + qi_local);
                        kq_out.merge(simd<float, Q_HEAD_PER_T>(-3.4e+38f), causal_mask);

                        // Online softmax update (matches v2_lgrf bf16 kernel).
                        old_maxKq = maxKq;
                        maxKq = esimd::max<float, Q_HEAD_PER_T>(kq_out, old_maxKq);
                        simd<float, Q_HEAD_PER_T> corr = esimd::exp(old_maxKq - maxKq);
                        simd<float, Q_HEAD_PER_T> w    = esimd::exp(kq_out - maxKq);
                        // Same predicate (ki > history + qi) — rebuild locally rather than reusing
                        // `causal_mask` from the kq_out block. Reuse would force `causal_mask` to
                        // live across the entire softmax block, defeating the "no long-lived
                        // hoisted state" rule.
                        simd<int, Q_HEAD_PER_T> qi_local_w;
                        #pragma unroll
                        for (int hh = 0; hh < Q_HEAD_PER_T; hh++) {
                            qi_local_w[hh] = (axis_base + hh) / q_head_num_per_kv_head;
                        }
                        auto mask_w = (simd<int, Q_HEAD_PER_T>(ki) >
                                       simd<int, Q_HEAD_PER_T>(history) + qi_local_w);
                        w.merge(simd<float, Q_HEAD_PER_T>(0.0f), mask_w);
                        #pragma unroll
                        for (int hh = 0; hh < Q_HEAD_PER_T; hh++) {
                            float corr_s = corr[hh];
                            output.template select<HD, 1>(hh * HD) =
                                output.template select<HD, 1>(hh * HD) * corr_s;
                        }
                        lse = lse * corr + w;

                        #pragma unroll
                        for (int hh = 0; hh < Q_HEAD_PER_T; hh++) {
                            float w_s = w[hh];
                            simd<float, HD> vw = vDequant * w_s;
                            output.template select<HD, 1>(hh * HD) =
                                output.template select<HD, 1>(hh * HD) + vw;
                        }

                        // Inner-loop page-local advance — NEVER wraps inside this loop.
                        page_local_slot++;
                    }

                    t = t_outer + inner_trip;

                    // Page boundary handling — at most once per page transition,
                    // OUTSIDE the inner loop. The first boundary uses the eagerly
                    // pre-loaded `next_blk_id` (set in the rolling-window hoist
                    // above when `page_local_slot + valid_t > page_size`); a
                    // subsequent boundary loads the page-after-next from
                    // block_table only when there are still tokens left to
                    // process beyond it.
                    if (t < valid_t) {
                        page_local_slot = 0;
                        cur_blk_id = next_blk_id;
                        next_page_abs++;
                        // Load next-next ONLY if a future boundary will need it
                        // (i.e. tokens remaining exceed one full page).
                        if (page_size < (valid_t - t)) {
                            next_blk_id = block_table[next_page_abs];
                        }
                    }
                }

                if constexpr (sp_blk_num_per_t == 1) {
                    // No-SLM path: each thread writes directly to global.
                    #pragma unroll
                    for (int hh = 0; hh < Q_HEAD_PER_T; hh++) {
                        int axis = axis_base + hh;
                        int qi   = axis / q_head_num_per_kv_head;
                        int qh_local = axis % q_head_num_per_kv_head;
                        int q_head_idx = kv_head_idx * q_head_num_per_kv_head + qh_local;
                        const int pi = (chunk_idx * QLEN + qi) * HEADQ + q_head_idx;
                        part_max[pi] = maxKq[hh];
                        part_lse[pi] = lse[hh];
                        float* po = part_out + (size_t)pi * HD;
                        #pragma unroll
                        for (int c = 0; c < HD / 64; c++) {
                            block_store<float, 64>(po + c * 64,
                                output.template select<64, 1>(hh * HD + c * 64));
                        }
                    }
                } else {
                    // Skip-self SLM reduce. Mirrors bf16 ref
                    // sdp_decode_multiq_v2_lgrf.cpp:371-482 verbatim — same
                    // fp32 reduce ordering, same max-update / correction
                    // sequence (lse = lse * correction; lse = lse + cur_lse *
                    // correction; output *= corr; output += cur_o * corr).
                    // Only sp_blk_idx ∈ [1, sp_blks) stage to SLM; sp_blk_idx=0
                    // keeps its partial in registers and folds the reduce_slots
                    // sp_blks back into its live state, then writes to global.
                    if (sp_blk_idx > 0) {
                        int reduce_slot = sp_blk_idx - 1;
                        int slot_base =
                            axis_group_idx * reduce_slots + reduce_slot;
                        int slm_out_off = slot_base * Q_HEAD_PER_T * HD * (int)sizeof(float);
                        int slm_max_off = slm_out_bytes
                            + slot_base * Q_HEAD_PER_T * (int)sizeof(float);
                        int slm_lse_off = slm_out_bytes + slm_meta_bytes
                            + slot_base * Q_HEAD_PER_T * (int)sizeof(float);
                        slm_block_store<float, Q_HEAD_PER_T>(slm_max_off, maxKq);
                        slm_block_store<float, Q_HEAD_PER_T>(slm_lse_off, lse);
                        slm_block_store<float, Q_HEAD_PER_T * HD>(slm_out_off, output);
                    }

                    barrier();

                    if (sp_blk_idx == 0) {
                        int base_slot = axis_group_idx * reduce_slots;
                        int base_out_slm = base_slot * Q_HEAD_PER_T * HD * (int)sizeof(float);
                        int base_max_slm = slm_out_bytes
                            + base_slot * Q_HEAD_PER_T * (int)sizeof(float);
                        int base_lse_slm = slm_out_bytes + slm_meta_bytes
                            + base_slot * Q_HEAD_PER_T * (int)sizeof(float);

                        // Start with sp_blk=0's own partial already in maxKq/lse/output.
                        // Apply corrections IN PLACE on output / lse / maxKq to avoid
                        // an extra live Q_HEAD_PER_T * HD fp32 register that would
                        // otherwise spill at larger qhpt.
                        simd<float, Q_HEAD_PER_T> max_final = maxKq;

                        // Pass 1: find cross-sp_blk max (over the reduce_slots only)
                        for (int c = 0; c < reduce_slots; c++) {
                            simd<float, Q_HEAD_PER_T> cur_max =
                                slm_block_load<float, Q_HEAD_PER_T>(
                                    base_max_slm + c * Q_HEAD_PER_T * (int)sizeof(float));
                            #pragma unroll
                            for (int hh = 0; hh < Q_HEAD_PER_T; hh++) {
                                float a = cur_max[hh];
                                float b = max_final[hh];
                                max_final[hh] = (a > b) ? a : b;
                            }
                        }

                        // Pass 2a: correct our own partial (maxKq/lse/output) to the new max.
                        {
                            simd<float, Q_HEAD_PER_T> shifted = maxKq - max_final;
                            simd<float, Q_HEAD_PER_T> correction;
                            #pragma unroll
                            for (int hh = 0; hh < Q_HEAD_PER_T; hh++) {
                                float s = shifted[hh];
                                correction[hh] = sycl::exp(s);
                            }
                            lse = lse * correction;
                            #pragma unroll
                            for (int hh = 0; hh < Q_HEAD_PER_T; hh++) {
                                float cs = correction[hh];
                                output.template select<HD, 1>(hh * HD) =
                                    output.template select<HD, 1>(hh * HD) * cs;
                            }
                        }

                        // Pass 2b: fold in each reduce slot into output / lse.
                        for (int c = 0; c < reduce_slots; c++) {
                            simd<float, Q_HEAD_PER_T> cur_max =
                                slm_block_load<float, Q_HEAD_PER_T>(
                                    base_max_slm + c * Q_HEAD_PER_T * (int)sizeof(float));
                            simd<float, Q_HEAD_PER_T> cur_lse =
                                slm_block_load<float, Q_HEAD_PER_T>(
                                    base_lse_slm + c * Q_HEAD_PER_T * (int)sizeof(float));
                            simd<float, Q_HEAD_PER_T> shifted = cur_max - max_final;
                            simd<float, Q_HEAD_PER_T> correction;
                            #pragma unroll
                            for (int hh = 0; hh < Q_HEAD_PER_T; hh++) {
                                float s = shifted[hh];
                                correction[hh] = sycl::exp(s);
                            }
                            lse = lse + cur_lse * correction;

                            #pragma unroll
                            for (int hh = 0; hh < Q_HEAD_PER_T; hh++) {
                                simd<float, HD> cur_o =
                                    slm_block_load<float, HD>(
                                        base_out_slm + (c * Q_HEAD_PER_T + hh) * HD * (int)sizeof(float));
                                float corr_s = correction[hh];
                                output.template select<HD, 1>(hh * HD) =
                                    output.template select<HD, 1>(hh * HD)
                                    + cur_o * corr_s;
                            }
                        }

                        #pragma unroll
                        for (int hh = 0; hh < Q_HEAD_PER_T; hh++) {
                            int axis = axis_base + hh;
                            int qi   = axis / q_head_num_per_kv_head;
                            int qh_local = axis % q_head_num_per_kv_head;
                            int q_head_idx = kv_head_idx * q_head_num_per_kv_head + qh_local;
                            const int pi = (chunk_idx * QLEN + qi) * HEADQ + q_head_idx;
                            part_max[pi] = max_final[hh];
                            part_lse[pi] = lse[hh];
                            float* po = part_out + (size_t)pi * HD;
                            #pragma unroll
                            for (int c = 0; c < HD / 64; c++) {
                                block_store<float, 64>(po + c * 64,
                                    output.template select<64, 1>(hh * HD + c * 64));
                            }
                        }
                    }
                }
            });
    });
    return 0;
}

// Phase 2 reduction — same algorithm as the bf16 kernel's, copied verbatim
// so the output matches.
template<int QLEN_T>
void submit_tq_phase2_lgrf(
    sycl::queue& queue,
    const float* part_out, const float* part_max, const float* part_lse,
    float* dst, int n_q_heads, int chunk_num)
{
    using namespace sycl::ext::intel::esimd;
    queue.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(
            sycl::range<1>(n_q_heads * QLEN_T),
            [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                constexpr int HD = 256;
                constexpr int QLEN = QLEN_T;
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
                    const float* po = part_out + (size_t)pi * HD;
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

// =============================================================================
// FFI entry point — TQ paged fused-dequant SDP (v2 LGRF).
//
// Same return contract as laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged:
//   0 = success, 1 = shape not in dispatch table, -1 = SYCL exception.
// Caller falls back to the decompress + bf16 SDP path when rc != 0.
// =============================================================================
extern "C" LAIATH_LGRF_API
int laiath_esimd_gqa_attention_turboquant_paged_v2_lgrf(
    const float*    q,
    float*          dst,
    float*          part_out,
    float*          part_max,
    float*          part_lse,
    int seq_q, int seq_k,
    int n_q_heads, int n_kv_heads, int head_dim,
    float scale, int pos_start,
    int q_head_per_t, int sp_blk_size, int chunk_size,
    const uint8_t* kv_pool_k_packed,
    const uint8_t* kv_pool_v_packed,
    const uint16_t* kv_pool_k_scale,    // [phys_row, head] fp16 (issue #481)
    const uint16_t* kv_pool_v_scale,    // [phys_row, head] fp16 (issue #481)
    const float*   key_centroids,
    const float*   val_centroids,
    const int32_t* block_table,
    int            page_size,
    int            fa_layer_rank)
{
    if (head_dim != 256) return 1;
    if (n_q_heads != 16 || n_kv_heads != 2) return 1;
    if (seq_q < 1 || seq_q > 4) return 1;
    const int attend_len = pos_start + seq_q;
    if (attend_len <= 0 || attend_len > seq_k) return 1;
    if (chunk_size <= 0 || sp_blk_size <= 0) return 1;
    // v2: SP_BLK_SIZE may be ≤ CHUNK_SIZE; CHUNK_SIZE % SP_BLK_SIZE must be 0.
    // The cooperative SLM intra-chunk reduce (skip-self layout) doubles thread-WG count
    // per chunk at CS/SPB=2 → 2× occupancy on the chunk dimension.
    if (chunk_size % sp_blk_size != 0) return 1;
    if (kv_pool_k_packed == nullptr || kv_pool_v_packed == nullptr) return 1;
    if (kv_pool_k_scale == nullptr || kv_pool_v_scale == nullptr) return 1;
    // V centroid pointer is allowed null (k3v4 V is uniform-affine, no centroid lookup).
    if (key_centroids == nullptr) return 1;
    (void)val_centroids;
    if (block_table == nullptr || page_size <= 0) return 1;
    (void)fa_layer_rank;  // Caller pre-offsets kv_pool_*_packed to this layer.

    const int chunk_num = (attend_len + chunk_size - 1) / chunk_size;
    if (chunk_num > 64) return 1;

    try {
        auto& queue = get_queue_lgrf_tq();

        int rc = 1;
        #define DISPATCH_TQ_LGRF_PAGED(QLEN, QHPT, SPB, CS)                                    \
            if (rc == 1 && seq_q == (QLEN) && q_head_per_t == (QHPT)                           \
                && sp_blk_size == (SPB) && chunk_size == (CS)) {                               \
                rc = tq_ult_detail::submit_tq_paged_v2_lgrf_phase1<256, 16, 2, (QLEN), (QHPT), (SPB), (CS)>(  \
                    queue, q,                                                                  \
                    kv_pool_k_packed, kv_pool_v_packed,                                        \
                    kv_pool_k_scale,  kv_pool_v_scale,                                         \
                    key_centroids, val_centroids,                                              \
                    block_table, page_size,                                                    \
                    part_out, part_max, part_lse,                                              \
                    attend_len, chunk_num, scale);                                             \
            }

        // The verify dispatcher (`fa_decode_sdp_with_paging` in
        // engine-base/src/model/layers/attention.rs) pins qhpt by seq_q
        // exactly: seq_q=1 → qhpt=2 (AR/draft), seq_q=2 → qhpt=4,
        // seq_q=3 → qhpt=6 (MTP M=3), seq_q=4 → qhpt=4. We instantiate
        // ONLY those qhpt values here for production. Adding QHPT=12/16
        // hits IGC's VISA backend with a register-allocation cliff (the
        // fused-dequant body has fully-unrolled 256-element 3-bit unpack
        // inside the per-token loop, plus a fully-unrolled FWHT once at
        // start, plus qhpt × HD output registers — heavier per-thread
        // footprint than the bf16 kernel. Out-of-table shapes return rc=1
        // so the caller falls back to decompress + bf16 SDP automatically.
        //
        // SLM-reduce variants (CS/SPB=2): doubles chunk-dimension occupancy
        // on the 32K verify hot path (chunk_num × HEADKV × axis_groups ×
        // sp_blk_num_per_t = 32 × 2 × axis_groups × 2 thread-WGs vs 256
        // pre-SLM). SLM budget per WG (skip-self, reduce_slots = SPB-1 = 1):
        //   slm_out_bytes = axis_groups × 1 × QHPT × HD × 4
        //   slm_meta      = axis_groups × 1 × QHPT × 4 × 2
        //   total ≈ Q_AXIS × HD × 4 + Q_AXIS × 8
        // QLEN=1 Q_AXIS=8  →  8 KB output + 64 B meta  ≈ 8 KB
        // QLEN=2 Q_AXIS=16 → 16 KB output + 128 B meta ≈ 16 KB
        // QLEN=3 Q_AXIS=24 → 24 KB output + 192 B meta ≈ 24 KB
        // QLEN=4 Q_AXIS=32 → 32 KB output + 256 B meta ≈ 32 KB
        // All comfortably under PTL/B390 64 KB SLM cap. Deeper splits
        // (CS/SPB=4) would put QLEN=3 over budget at 72 KB so we stop at 2.

        // === QLEN=1, qhpt=2 (AR / draft) ===
        // No-SLM (SPB == CS):
        DISPATCH_TQ_LGRF_PAGED(1, 2,  128,  128)
        DISPATCH_TQ_LGRF_PAGED(1, 2,  256,  256)
        DISPATCH_TQ_LGRF_PAGED(1, 2,  512,  512)
        DISPATCH_TQ_LGRF_PAGED(1, 2,  1024, 1024)
        DISPATCH_TQ_LGRF_PAGED(1, 2,  2048, 2048)  // long-context (≥48K) sweep
        // SLM reduce CS/SPB=2:
        DISPATCH_TQ_LGRF_PAGED(1, 2,  64,   128)
        DISPATCH_TQ_LGRF_PAGED(1, 2,  128,  256)
        DISPATCH_TQ_LGRF_PAGED(1, 2,  256,  512)
        DISPATCH_TQ_LGRF_PAGED(1, 2,  512,  1024)

        // === QLEN=2, qhpt=4 (verify M=2) ===
        // No-SLM:
        DISPATCH_TQ_LGRF_PAGED(2, 4,  128,  128)
        DISPATCH_TQ_LGRF_PAGED(2, 4,  256,  256)
        DISPATCH_TQ_LGRF_PAGED(2, 4,  512,  512)
        DISPATCH_TQ_LGRF_PAGED(2, 4,  1024, 1024)
        DISPATCH_TQ_LGRF_PAGED(2, 4,  2048, 2048)  // long-context (≥48K) sweep
        // SLM reduce CS/SPB=2:
        DISPATCH_TQ_LGRF_PAGED(2, 4,  64,   128)
        DISPATCH_TQ_LGRF_PAGED(2, 4,  128,  256)
        DISPATCH_TQ_LGRF_PAGED(2, 4,  256,  512)
        DISPATCH_TQ_LGRF_PAGED(2, 4,  512,  1024)

        // === QLEN=3, qhpt=6 (verify M=3) ===
        // No-SLM:
        DISPATCH_TQ_LGRF_PAGED(3, 6,  128,  128)
        DISPATCH_TQ_LGRF_PAGED(3, 6,  256,  256)
        DISPATCH_TQ_LGRF_PAGED(3, 6,  512,  512)
        DISPATCH_TQ_LGRF_PAGED(3, 6,  1024, 1024)
        DISPATCH_TQ_LGRF_PAGED(3, 6,  2048, 2048)  // long-context (≥48K) sweep
        // SLM reduce CS/SPB=2:
        DISPATCH_TQ_LGRF_PAGED(3, 6,  64,   128)
        DISPATCH_TQ_LGRF_PAGED(3, 6,  128,  256)
        DISPATCH_TQ_LGRF_PAGED(3, 6,  256,  512)
        DISPATCH_TQ_LGRF_PAGED(3, 6,  512,  1024)

        // === QLEN=3 — extra qhpt dispatches for ULT sweep diagnostics ===
        // These are NOT used by the production engine (which pins qhpt=6 for
        // QLEN=3 via `fa_decode_sdp_with_paging`). They exist purely so the
        // ULT in `tests/gpu_turboquant_paged_sdp_ult.rs` can sweep qhpt and
        // characterize the per-thread-work / per-launch-occupancy trade-off.
        //
        // Empirical 2026-05-26 sweep at 32K cs=1024 (B390 doubleGRF):
        //   qhpt=2  → 5.30 ms (12 threads/WG; redundant L2 K/V loads dominate)
        //   qhpt=3  → 3.92 ms (8 threads/WG)
        //   qhpt=4  → 3.71 ms (6 threads/WG)
        //   qhpt=6  → 2.07 ms (4 threads/WG — production sweet spot)
        //   qhpt=8  → 11.71 ms (3 threads/WG; spills ~20 KB to scratch)
        //   qhpt=12 → 16.18 ms (2 threads/WG; heavier spill)
        // Conclusion: qhpt=6 is the optimum; engine dispatch is correct.
        DISPATCH_TQ_LGRF_PAGED(3, 2,  1024, 1024)
        DISPATCH_TQ_LGRF_PAGED(3, 3,  1024, 1024)
        DISPATCH_TQ_LGRF_PAGED(3, 4,  1024, 1024)
        DISPATCH_TQ_LGRF_PAGED(3, 8,  1024, 1024)
        DISPATCH_TQ_LGRF_PAGED(3, 12, 1024, 1024)

        // === QLEN=4, qhpt=4 (verify M=4) ===
        // No-SLM:
        DISPATCH_TQ_LGRF_PAGED(4, 4,  128,  128)
        DISPATCH_TQ_LGRF_PAGED(4, 4,  256,  256)
        DISPATCH_TQ_LGRF_PAGED(4, 4,  512,  512)
        DISPATCH_TQ_LGRF_PAGED(4, 4,  1024, 1024)
        DISPATCH_TQ_LGRF_PAGED(4, 4,  2048, 2048)  // long-context (≥48K) sweep
        // SLM reduce CS/SPB=2:
        DISPATCH_TQ_LGRF_PAGED(4, 4,  64,   128)
        DISPATCH_TQ_LGRF_PAGED(4, 4,  128,  256)
        DISPATCH_TQ_LGRF_PAGED(4, 4,  256,  512)
        DISPATCH_TQ_LGRF_PAGED(4, 4,  512,  1024)

        #undef DISPATCH_TQ_LGRF_PAGED

        if (rc != 0) return rc;

        if (seq_q == 1) tq_ult_detail::submit_tq_phase2_lgrf<1>(queue, part_out, part_max, part_lse, dst, n_q_heads, chunk_num);
        else if (seq_q == 2) tq_ult_detail::submit_tq_phase2_lgrf<2>(queue, part_out, part_max, part_lse, dst, n_q_heads, chunk_num);
        else if (seq_q == 3) tq_ult_detail::submit_tq_phase2_lgrf<3>(queue, part_out, part_max, part_lse, dst, n_q_heads, chunk_num);
        else if (seq_q == 4) tq_ult_detail::submit_tq_phase2_lgrf<4>(queue, part_out, part_max, part_lse, dst, n_q_heads, chunk_num);
        else return 1;
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr,
            "[LAIATH-LGRF] tq_paged_v2_lgrf error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr,
            "[LAIATH-LGRF] tq_paged_v2_lgrf error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH-LGRF] tq_paged_v2_lgrf unknown foreign exception\n");
        return -3;
    }
}

// =============================================================================
// FFI entry point — TQ paged fused-dequant SDP (v2 LGRF) — NO_DEQUANT PROBE.
//
// Same parameters and contract as laiath_esimd_gqa_attention_turboquant_paged_v2_lgrf
// but instantiates the SKIP_DEQUANT=true template variant. Output is
// numerically meaningless; this kernel exists ONLY for the
// `tq_no_dequant_probe` ULT to attribute device wall between the SDP shell
// (block_loads + QK·V dot + causal mask + softmax + part_out write) and the
// dequant compute (FWHT-folded K-centroid lookup + V uniform-affine unpack).
//
// Memory traffic is identical: same block_load shapes for packK0/packK1/packV.
// Compiler cannot DCE the load: the byte feeds into kDequant[0/1] which feeds
// into the QK dot which feeds into kq_out → softmax → part_out write.
//
// Dispatch table is intentionally narrow — only the production WL-05 hot
// shapes:
//   QLEN=3 qhpt=6  cs=512 sp_blk=512 (verify M=3 32K, no SLM)
//   QLEN=3 qhpt=6  cs=1024 sp_blk=1024
//   QLEN=1 qhpt=2  cs=512 sp_blk=512 (AR/draft 32K, no SLM)
//   QLEN=1 qhpt=2  cs=1024 sp_blk=1024
// =============================================================================
extern "C" LAIATH_LGRF_API
int laiath_esimd_gqa_attention_turboquant_paged_v2_lgrf_no_dequant(
    const float*    q,
    float*          dst,
    float*          part_out,
    float*          part_max,
    float*          part_lse,
    int seq_q, int seq_k,
    int n_q_heads, int n_kv_heads, int head_dim,
    float scale, int pos_start,
    int q_head_per_t, int sp_blk_size, int chunk_size,
    const uint8_t* kv_pool_k_packed,
    const uint8_t* kv_pool_v_packed,
    const float*   key_centroids,
    const float*   val_centroids,
    const int32_t* block_table,
    int            page_size,
    int            fa_layer_rank)
{
    if (head_dim != 256) return 1;
    if (n_q_heads != 16 || n_kv_heads != 2) return 1;
    if (seq_q < 1 || seq_q > 4) return 1;
    const int attend_len = pos_start + seq_q;
    if (attend_len <= 0 || attend_len > seq_k) return 1;
    if (chunk_size <= 0 || sp_blk_size <= 0) return 1;
    if (chunk_size % sp_blk_size != 0) return 1;
    if (kv_pool_k_packed == nullptr || kv_pool_v_packed == nullptr) return 1;
    // V centroid pointer is allowed null (k3v4 V is uniform-affine, no centroid lookup).
    if (key_centroids == nullptr) return 1;
    (void)val_centroids;
    if (block_table == nullptr || page_size <= 0) return 1;
    (void)fa_layer_rank;

    const int chunk_num = (attend_len + chunk_size - 1) / chunk_size;
    if (chunk_num > 64) return 1;

    try {
        auto& queue = get_queue_lgrf_tq();

        int rc = 1;
        #define DISPATCH_TQ_LGRF_PAGED_ND(QLEN, QHPT, SPB, CS)                                  \
            if (rc == 1 && seq_q == (QLEN) && q_head_per_t == (QHPT)                            \
                && sp_blk_size == (SPB) && chunk_size == (CS)) {                                \
                rc = tq_ult_detail::submit_tq_paged_v2_lgrf_phase1<256, 16, 2, (QLEN), (QHPT), (SPB), (CS),    \
                                                    /*SKIP_DEQUANT=*/true>(                     \
                    queue, q,                                                                   \
                    kv_pool_k_packed, kv_pool_v_packed,                                         \
                    /*kv_pool_k_scale=*/nullptr, /*kv_pool_v_scale=*/nullptr,                   \
                    key_centroids, val_centroids,                                               \
                    block_table, page_size,                                                     \
                    part_out, part_max, part_lse,                                               \
                    attend_len, chunk_num, scale);                                              \
            }

        // M=3 verify hot shapes
        DISPATCH_TQ_LGRF_PAGED_ND(3, 6,  256,  256)
        DISPATCH_TQ_LGRF_PAGED_ND(3, 6,  512,  512)
        DISPATCH_TQ_LGRF_PAGED_ND(3, 6,  1024, 1024)
        DISPATCH_TQ_LGRF_PAGED_ND(3, 6,  2048, 2048)
        // M=1 AR/draft hot shapes
        DISPATCH_TQ_LGRF_PAGED_ND(1, 2,  256,  256)
        DISPATCH_TQ_LGRF_PAGED_ND(1, 2,  512,  512)
        DISPATCH_TQ_LGRF_PAGED_ND(1, 2,  1024, 1024)
        DISPATCH_TQ_LGRF_PAGED_ND(1, 2,  2048, 2048)

        #undef DISPATCH_TQ_LGRF_PAGED_ND

        if (rc != 0) return rc;

        if (seq_q == 1) tq_ult_detail::submit_tq_phase2_lgrf<1>(queue, part_out, part_max, part_lse, dst, n_q_heads, chunk_num);
        else if (seq_q == 3) tq_ult_detail::submit_tq_phase2_lgrf<3>(queue, part_out, part_max, part_lse, dst, n_q_heads, chunk_num);
        else return 1;
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr,
            "[LAIATH-LGRF] tq_paged_v2_lgrf_no_dequant error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr,
            "[LAIATH-LGRF] tq_paged_v2_lgrf_no_dequant error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH-LGRF] tq_paged_v2_lgrf_no_dequant unknown foreign exception\n");
        return -3;
    }
}

// ---- explicit instantiations for the experiment (pilot shape) --------------
// seq_q=3, GQA 16:2, HD=256, page=256, cs=spb=1024 (production qhpt=6 pin).
// Kept out of the anonymous namespace so the harness TU can link them without
// #including this whole file (fast iteration: kernel TU rebuilds only when the
// kernel itself changes).
template int tq_ult_detail::submit_tq_paged_v2_lgrf_phase1<
    256, 16, 2, 3, 6, 1024, 1024>(
    sycl::queue& queue,
    const float* q,
    const uint8_t* kv_pool_k_packed,
    const uint8_t* kv_pool_v_packed,
    const uint16_t* kv_pool_k_scale,
    const uint16_t* kv_pool_v_scale,
    const float* key_centroids,
    const float* val_centroids,
    const int32_t* block_table,
    int page_size,
    float* part_out,
    float* part_max,
    float* part_lse,
    int attend_len,
    int chunk_num,
    float scale);
template void tq_ult_detail::submit_tq_phase2_lgrf<3>(
    sycl::queue& queue,
    const float* part_out, const float* part_max, const float* part_lse,
    float* dst, int n_q_heads, int chunk_num);
// occupancy experiment: qhpt=3 (8 axis groups -> 1024 threads, 2x qhpt=6)
template int tq_ult_detail::submit_tq_paged_v2_lgrf_phase1<
    256, 16, 2, 3, 3, 1024, 1024>(
    sycl::queue& queue, const float* q,
    const uint8_t* kv_pool_k_packed, const uint8_t* kv_pool_v_packed,
    const uint16_t* kv_pool_k_scale, const uint16_t* kv_pool_v_scale,
    const float* key_centroids, const float* val_centroids,
    const int32_t* block_table, int page_size,
    float* part_out, float* part_max, float* part_lse,
    int attend_len, int chunk_num, float scale);

// occupancy experiments: qhpt=2 (grid z=24, 1536 threads) and qhpt=4 (12, 768)
template int tq_ult_detail::submit_tq_paged_v2_lgrf_phase1<
    256, 16, 2, 3, 2, 1024, 1024>(
    sycl::queue& queue, const float* q,
    const uint8_t* kv_pool_k_packed, const uint8_t* kv_pool_v_packed,
    const uint16_t* kv_pool_k_scale, const uint16_t* kv_pool_v_scale,
    const float* key_centroids, const float* val_centroids,
    const int32_t* block_table, int page_size,
    float* part_out, float* part_max, float* part_lse,
    int attend_len, int chunk_num, float scale);
template int tq_ult_detail::submit_tq_paged_v2_lgrf_phase1<
    256, 16, 2, 3, 4, 1024, 1024>(
    sycl::queue& queue, const float* q,
    const uint8_t* kv_pool_k_packed, const uint8_t* kv_pool_v_packed,
    const uint16_t* kv_pool_k_scale, const uint16_t* kv_pool_v_scale,
    const float* key_centroids, const float* val_centroids,
    const int32_t* block_table, int page_size,
    float* part_out, float* part_max, float* part_lse,
    int attend_len, int chunk_num, float scale);

// SPB=512 / CS=1024 instance (skip-self SLM reduce: 2 threads per chunk,
// occupancy x2 on the chunk dimension — production dispatch table omits it)
template int tq_ult_detail::submit_tq_paged_v2_lgrf_phase1<
    256, 16, 2, 3, 6, 512, 1024>(
    sycl::queue& queue,
    const float* q,
    const uint8_t* kv_pool_k_packed,
    const uint8_t* kv_pool_v_packed,
    const uint16_t* kv_pool_k_scale,
    const uint16_t* kv_pool_v_scale,
    const float* key_centroids,
    const float* val_centroids,
    const int32_t* block_table,
    int page_size,
    float* part_out,
    float* part_max,
    float* part_lse,
    int attend_len,
    int chunk_num,
    float scale);

// SKIP_DEQUANT=true probe instance (skill 1.7 attribution: SDP shell only)
template int tq_ult_detail::submit_tq_paged_v2_lgrf_phase1<
    256, 16, 2, 3, 6, 1024, 1024, true>(
    sycl::queue& queue,
    const float* q,
    const uint8_t* kv_pool_k_packed,
    const uint8_t* kv_pool_v_packed,
    const uint16_t* kv_pool_k_scale,
    const uint16_t* kv_pool_v_scale,
    const float* key_centroids,
    const float* val_centroids,
    const int32_t* block_table,
    int page_size,
    float* part_out,
    float* part_max,
    float* part_lse,
    int attend_len,
    int chunk_num,
    float scale);
