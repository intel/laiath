// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// ESIMD multi-Q chunked decode SDP — doubleGRF (LGRF) variant.
//
// Compiled into laiath_kernels_lgrf.dll with -doubleGRF. Supports
//   - large Q_HEAD_PER_T (up to 16) for aggressive KV amortization
//   - sp_blk_size ≤ chunk_size with intra-WG SLM reduction across sp_blks
//
// Architecture: flatten (qi, qh) into Q_AXIS = QLEN * (headQ/headKv). Each
// thread handles Q_HEAD_PER_T axis slots over SP_BLK_SIZE tokens. When
// SP_BLK_SIZE < CHUNK_SIZE, sp_blk_num_per_t = CHUNK_SIZE/SP_BLK_SIZE threads
// per WG cooperatively cover the chunk and fuse partials via SLM before
// emitting ONE partial result per (chunk, axis_slot) into the global
// part_out/part_max/part_lse buffers (same layout as v1 multiq phase2 expects).

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/common.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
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

extern "C" __declspec(dllimport) void* laiath_get_active_queue_ptr(void);

static sycl::queue& get_queue_lgrf() {
    // Always re-resolve the queue from the main DLL to be robust to
    // any future queue switching. Same pointer as main DLL's get_queue().
    void* ptr = laiath_get_active_queue_ptr();
    if (!ptr) {
        std::fprintf(stderr, "[LGRF] FATAL: main DLL active queue is null\n");
        std::abort();
    }
    return *reinterpret_cast<sycl::queue*>(ptr);
}

#ifndef MQ_NSPLIT
#define MQ_NSPLIT 2
#endif
#ifndef MQ_TB
#define MQ_TB 4
#endif
#ifndef MQ_PIPE
#define MQ_PIPE 0
#endif
namespace {

// Phase1: chunked multi-Q decode with optional intra-WG SLM reduction.
//   CHUNK_SIZE_T : tokens per chunk (= product output block in part_*)
//   SP_BLK_SIZE  : tokens per thread (<= CHUNK_SIZE_T, and divides it)
//   sp_blk_num_per_t = CHUNK_SIZE_T / SP_BLK_SIZE threads per WG sharing the chunk
//   Q_HEAD_PER_T : axis slots per thread
//   axis_groups_per_g = (QLEN * headQ/headKv) / Q_HEAD_PER_T
//
// WG grid: (sp_blk_num_per_t, axis_groups_per_g). Threads in the same WG share
// the same (chunk, kv_head) but handle disjoint (token_sub_block × axis_group)
// tiles. After their local online-softmax over SP_BLK_SIZE tokens, sp_blk=0
// fuses all sp_blks via a single-pass correction reduce and writes to global.
template<int HD_T, int HEADQ_T, int HEADKV_T, int QLEN_T,
         int Q_HEAD_PER_T, int SP_BLK_SIZE, int CHUNK_SIZE_T,
         bool IS_PAGED = false>
int submit_multiq_v2_lgrf_phase1(
    sycl::queue& queue,
    const float*    q,
    const uint16_t* k,           // non-paged: flat K/V pointers (ignored if IS_PAGED)
    const uint16_t* v,
    const uint16_t* kv_pool_k,   // paged: pool base for the current FA layer slice
    const uint16_t* kv_pool_v,
    const int32_t*  block_table, // paged: logical page → pool block_id
    int             page_size,
    float*          part_out,
    float*          part_max,
    float*          part_lse,
    int attend_len,
    int chunk_num,        // number of chunks to LAUNCH (windowed: < full chunk_num)
    float scale,
    int window_len,
    int chunk_base)       // first logical chunk index to launch (SWA window skip)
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

                // SLM only needed when sp_blk_num_per_t > 1. Skip-self layout:
                // sp_blk=0 keeps its partial in register; only sp_blk∈[1,sp_blks)
                // stage to SLM. This halves the SLM output footprint at CS/SPB=2
                // and cuts 1/sp_blks off larger splits — opening qlen=4 CS/SPB=2
                // and qlen=2 CS/SPB=4 that the full-stage layout couldn't fit.
                //
                // Layout (reduce_slots = sp_blk_num_per_t - 1 per axis_group):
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
                constexpr int slm_total =
                    (sp_blk_num_per_t > 1) ? (slm_out_bytes + 2 * slm_meta_bytes) : 16;
                slm_init(slm_total);

                int chunk_idx      = (int)ndi.get_group(1) / sp_blk_num_per_t;
                int sp_blk_idx     = (int)ndi.get_local_id(1);
                // BUG FIX: get_group(2) already returns the group index
                // (= kv_head_idx directly since GroupCount[2] = HEADKV).
                // Previous code divided by axis_groups_per_g which is
                // wrong — it maps {0,1} → {0,0} when axis_groups > 1,
                // sending BOTH kv_heads to kv_head_idx=0 and leaving
                // kv_head=1's part_* slots unwritten. This was the
                // root cause of the MTP accept-rate regression.
                int kv_head_idx    = (int)ndi.get_group(2);
                int axis_group_idx = (int)ndi.get_local_id(2);
                int axis_base      = axis_group_idx * Q_HEAD_PER_T;

                // `chunk_idx` is RELATIVE to the launched range [0, chunk_num);
                // the absolute logical chunk is `chunk_base + chunk_idx`. For FA
                // (window_len<=0) chunk_base=0 so this is identity. For SWA the
                // host/entry skips chunks entirely below the window lower bound
                // (see the chunk_base computation in the extern-C entry), so the
                // grid launches only the in-window chunks. part_* is written at
                // the RELATIVE chunk_idx (compact [0, chunk_num)); phase2 reduces
                // the same relative range — bit-identical to launching all chunks
                // because the skipped low chunks contribute exp(-FLT_MAX)=0.
                int abs_chunk_idx = chunk_base + chunk_idx;
                uint32_t kvLogicalOffset =
                    (uint32_t)(abs_chunk_idx * CHUNK_SIZE_T + sp_blk_idx * SP_BLK_SIZE);
                uint32_t kvRealOffset = kvLogicalOffset * HEADKV * HD + kv_head_idx * HD;

                // Load Q for Q_HEAD_PER_T axis slots. Keep Q unscaled and
                // apply `scale` to the QK dot product per-token — matches
                // v1 multiq's numerical order exactly (important for MTP
                // spec-decode accept rate: if v2 produces slightly different
                // logits than v1, the draft/verify pair diverges and accept
                // rate drops from ~88% to ~70%).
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

                simd<float, Q_HEAD_PER_T>      maxKq          = -3.4e+38f;
                simd<float, Q_HEAD_PER_T>      old_maxKq      = -3.4e+38f;
                simd<float, Q_HEAD_PER_T>      max_correction = -3.4e+38f;
                simd<float, Q_HEAD_PER_T>      lse            = 0;
                simd<float, Q_HEAD_PER_T * HD> output         = 0;

                int valid_t = SP_BLK_SIZE;
                {
                    int tok_end = attend_len - (int)kvLogicalOffset;
                    if (tok_end < valid_t) valid_t = tok_end > 0 ? tok_end : 0;
                }

                // ---- SWA WINDOW LOWER-BOUND CLIP (physical KV-page skip) ----
                // For window_len > 0, the per-(axis,token) band-mask at
                // cpp:297-324 sets w=0 for any token below the per-q lower
                // bound `history + qi - window_len + 1`. The MIN per-q lower
                // bound across all qi in this kernel is at qi=0:
                //   wg_kv_lo_min = history - window_len + 1
                //                = attend_len - QLEN_T - window_len + 1
                // A whole sp_blk WG whose tokens are ALL strictly below
                // wg_kv_lo_min contributes 0 to softmax/output (lse=0,
                // output=0, maxKq=-FLT_MAX) — phase2 (line 524 onward) sees
                // those neutral values and weights them by exp(-FLT_MAX -
                // gmax) = 0, which is bit-identical to the prior path that
                // iterated all tokens with the per-axis band-mask zeroing
                // them. By forcing valid_t=0 here we skip the for-loop AND
                // the block_table[] dereferences below — radix-offload's
                // "evict pages out of window" contract.
                //
                // This is BIT-IDENTICAL to the unclipped path:
                //   * skipped WGs hit the `valid_t == 0` no-op fall-through
                //     that already writes part_max=-FLT_MAX, part_lse=0,
                //     part_out=0 (the same values online softmax would
                //     produce after masking every token).
                //   * non-skipped WGs run exactly the same code as before;
                //     the partial-leading WG (whose last token straddles
                //     wg_kv_lo_min) is handled by the existing per-axis
                //     band-mask at cpp:297-324.
                //
                // window_len <= 0 disables the clip (kv_lo_min ≤ 0 forces
                // the if-condition to never fire). The kernel template is
                // shared with non-SWA decode; clipping is a no-op there.
                if (window_len > 0) {
                    int wg_kv_lo_min = attend_len - QLEN_T - window_len + 1;
                    if (wg_kv_lo_min > 0
                        && (int)kvLogicalOffset + valid_t <= wg_kv_lo_min) {
                        valid_t = 0;
                    }
                }

                // === Paged block_table rolling-window hoist ===
                // Per-token `ki / page_size` + dependent `block_table[page]`
                // load creates a long dependency chain that stalls the K/V
                // load. Replace it with a rolling 2-entry window: keep the
                // current page's block_id in a register, and eagerly load the
                // next page's block_id on boundary-crossing. Advance a
                // `page_local_slot` counter per iteration; when it wraps to
                // `page_size`, rotate next → curr and kick off the next load.
                //
                // Register footprint: 2 int32 + 1 slot counter, constant
                // regardless of SP_BLK_SIZE / page_size ratio. That's critical
                // — a MAX_PAGES_PER_BLK array would spill at SP_BLK=1024.
                int32_t cur_blk_id  = 0;
                int32_t next_blk_id = 0;
                int page_local_slot = 0;
                int next_page_abs   = 0;
                // Guard the block_table[] dereferences on `valid_t > 0`: when
                // the SWA clip above (or the past-end clip) sets valid_t = 0,
                // we MUST NOT read block_table[page0] — the upper layer's
                // radix-offload may have evicted that page (the block_id
                // entry can be a sentinel/garbage). The for-loop below also
                // doesn't execute, so cur_blk_id/next_blk_id stay unread.
                if constexpr (IS_PAGED) {
                    if (valid_t > 0) {
                        int ki0 = (int)kvLogicalOffset;
                        int page0 = ki0 / page_size;
                        page_local_slot = ki0 - page0 * page_size;
                        cur_blk_id = block_table[page0];
                        // Preload next block_id only if this thread actually
                        // crosses into it (i.e. valid_t + slot > page_size).
                        next_page_abs = page0 + 1;
                        if (page_local_slot + valid_t > page_size) {
                            next_blk_id = block_table[next_page_abs];
                        }
                    }
                }

                for (int t = 0; t < valid_t; t++) {
                    int ki = (int)kvLogicalOffset + t;
                    simd<float, HD> kIn;
                    simd<float, HD> vIn;
                    // Resolve K/V row pointer for this token.
                    //   Paged: use register-hoisted cur_blk_id + page_local_slot.
                    //   Flat:  contiguous offset from the thread's base.
                    const uint16_t* kp;
                    const uint16_t* vp;
                    if constexpr (IS_PAGED) {
                        size_t row = (size_t)cur_blk_id * (size_t)page_size + (size_t)page_local_slot;
                        kp = kv_pool_k + (row * HEADKV + kv_head_idx) * HD;
                        vp = kv_pool_v + (row * HEADKV + kv_head_idx) * HD;
                    } else {
                        kp = k + kvRealOffset + t * HEADKV * HD;
                        vp = v + kvRealOffset + t * HEADKV * HD;
                    }
                    // Prefetch K/V for the next token (t+1) into L2 so the
                    // subsequent iteration's block_loads hit warm cache lines
                    // instead of going to DRAM. Costs a couple of LSC sends
                    // but overlaps with this iter's QK reduce + softmax.
                    // NElts must be power-of-two ≤ 64 — split HD=256 into 4×64.
                    // DIST=1 chosen after sweeping {1,2}: DIST=1 wins at 16K/32K
                    // because L2 footprint for DIST=2 causes eviction; at 8K
                    // DIST=2 is ~5-10% better but the DIST=1 win is universal.
                    if (t + 1 < valid_t) {
                        const uint16_t* kp1;
                        const uint16_t* vp1;
                        if constexpr (IS_PAGED) {
                            int next_slot = page_local_slot + 1;
                            int32_t blk_id1 = (next_slot >= page_size) ? next_blk_id : cur_blk_id;
                            if (next_slot >= page_size) next_slot = 0;
                            size_t row1 = (size_t)blk_id1 * (size_t)page_size + (size_t)next_slot;
                            kp1 = kv_pool_k + (row1 * HEADKV + kv_head_idx) * HD;
                            vp1 = kv_pool_v + (row1 * HEADKV + kv_head_idx) * HD;
                        } else {
                            kp1 = k + kvRealOffset + (t + 1) * HEADKV * HD;
                            vp1 = v + kvRealOffset + (t + 1) * HEADKV * HD;
                        }
                        #pragma unroll
                        for (int c = 0; c < HD / 64; c++) {
                            xmem::lsc_prefetch<uint16_t, 64,
                                         xmem::lsc_data_size::default_size,
                                         xmem::cache_hint::cached,
                                         xmem::cache_hint::cached>(kp1 + c * 64);
                            xmem::lsc_prefetch<uint16_t, 64,
                                         xmem::lsc_data_size::default_size,
                                         xmem::cache_hint::cached,
                                         xmem::cache_hint::cached>(vp1 + c * 64);
                        }
                    }
                    #pragma unroll
                    for (int c = 0; c < HD / 64; c++) {
                        simd<uint16_t, 64> rawk = block_load<uint16_t, 64>(kp + c * 64);
                        simd<uint32_t, 64> bk = rawk;
                        bk = bk << 16;
                        kIn.template select<64, 1>(c * 64) = bk.template bit_cast_view<float>();

                        simd<uint16_t, 64> rawv = block_load<uint16_t, 64>(vp + c * 64);
                        simd<uint32_t, 64> bv = rawv;
                        bv = bv << 16;
                        vIn.template select<64, 1>(c * 64) = bv.template bit_cast_view<float>();
                    }

                    simd<float, Q_HEAD_PER_T> kq_out;
                    #pragma unroll
                    for (int hh = 0; hh < Q_HEAD_PER_T; hh++) {
                        float dot = reduce<float>(
                            qIn.template select<HD, 1>(hh * HD) * kIn, std::plus<>());
                        kq_out[hh] = dot * scale;
                    }

                    // MATCH v1 multiq EXACTLY. No optimizations, no
                    // `any_valid` skip. Softmax runs for every ki in range.
                    // Per-axis causal mask → -FLT_MAX. The max-update +
                    // exp math then yields w=exp(-FLT_MAX - new_max)
                    // → 0 for masked axes, PROVIDED new_max is finite
                    // (which requires at least one axis to have seen a
                    // valid kq by this iteration).
                    //
                    // For the FIRST iteration where any axis has a valid
                    // token: all axes see new_max = max(kq, -FLT_MAX).
                    // For valid axes new_max = kq (finite). For masked
                    // axes new_max = max(-FLT_MAX, -FLT_MAX) = -FLT_MAX.
                    // Then w[masked] = exp(-FLT_MAX - (-FLT_MAX)) = exp(0)
                    // = 1 — WRONG. We force w=0 after exp.
                    // Per-axis causal AND SWA-band mask. Both bounds are
                    // [history + qi - window_len + 1, history + qi].
                    // window_len <= 0 disables the lower bound (causal-only).
                    #pragma unroll
                    for (int hh = 0; hh < Q_HEAD_PER_T; hh++) {
                        int axis = axis_base + hh;
                        int qi = axis / q_head_num_per_kv_head;
                        bool out_of_band = (ki > history + qi)
                            || (window_len > 0 && ki < history + qi - window_len + 1);
                        if (out_of_band) {
                            kq_out[hh] = -3.4e+38f;
                        }
                    }

                    old_maxKq = maxKq;
                    maxKq = esimd::max<float, Q_HEAD_PER_T>(kq_out, old_maxKq);
                    simd<float, Q_HEAD_PER_T> corr = esimd::exp(old_maxKq - maxKq);
                    simd<float, Q_HEAD_PER_T> w = esimd::exp(kq_out - maxKq);

                    // Force w=0 for axes masked in this iteration so they
                    // don't contaminate lse / output.
                    #pragma unroll
                    for (int hh = 0; hh < Q_HEAD_PER_T; hh++) {
                        int axis = axis_base + hh;
                        int qi = axis / q_head_num_per_kv_head;
                        bool out_of_band = (ki > history + qi)
                            || (window_len > 0 && ki < history + qi - window_len + 1);
                        if (out_of_band) {
                            w[hh] = 0.0f;
                        }
                    }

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
                        simd<float, HD> vw = vIn * w_s;
                        output.template select<HD, 1>(hh * HD) =
                            output.template select<HD, 1>(hh * HD) + vw;
                    }

                    // Advance page-local cursor (paged path only). On page
                    // boundary, rotate next_blk_id → cur_blk_id and issue the
                    // next block_table load. The next load is speculative but
                    // its latency is fully overlapped by the next iteration's
                    // QK reduce + softmax (it's only consumed when the iter
                    // *after next* crosses another boundary).
                    if constexpr (IS_PAGED) {
                        page_local_slot++;
                        if (page_local_slot >= page_size) {
                            page_local_slot = 0;
                            cur_blk_id = next_blk_id;
                            next_page_abs++;
                            // Load next-next ONLY if a later iteration will
                            // actually consume it. After this rotate the
                            // cursor restarts at slot 0 with
                            // `valid_t - (t + 1)` tokens left, so the page
                            // being latched is reached only when that
                            // remainder overruns a full page — the same
                            // "does this walk cross into it" test as the
                            // pre-loop preload at cpp:259, with slot 0
                            // substituted for page_local_slot.
                            //
                            // REQUIRED, not an optimization: on the final
                            // iteration of a thread whose last token sits on
                            // a page boundary, the unguarded load read one
                            // int32 past `fa_block_tables_dev`, which is
                            // sized exactly `max_context.div_ceil(64)`
                            // entries per session (session_cache.rs ~:1214).
                            // Skipped values are provably dead: next_blk_id
                            // is consumed only by the t+page_size prefetch
                            // (cpp:295, itself gated on t + 1 < valid_t) and
                            // by the rotate feeding iteration
                            // t+page_size+1 — both need
                            // valid_t - (t + 1) > page_size.
                            if (valid_t - (t + 1) > page_size) {
                                next_blk_id = block_table[next_page_abs];
                            }
                        }
                    }
                }

                if constexpr (sp_blk_num_per_t == 1) {
                    // No intra-WG reduce: each thread writes directly to global.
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
                    // Skip-self SLM reduce. Only sp_blk_idx ∈ [1, sp_blks) stage
                    // to SLM; sp_blk_idx=0 keeps its partial in registers and
                    // fuses the reduce_slots sp_blks back into its live state.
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

template<int QLEN_T, int HD_T = 256>
void submit_multiq_phase2_lgrf(
    sycl::queue& queue,
    const float* part_out, const float* part_max, const float* part_lse,
    float* dst, int n_q_heads, int chunk_num)
{
    using namespace sycl::ext::intel::esimd;
    queue.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(
            sycl::range<1>(n_q_heads * QLEN_T),
            [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                constexpr int HD = HD_T;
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

// Chunk-parallel phase-2 reducer (perf round 7, task
// 11-24-minicpm5-15b-a25b-enable-s1-perf), used for HD=128 (MiniCPM5 FA).
// submit_multiq_phase2_lgrf above runs one thread per (qi, head) row walking
// all chunks serially: at 32 heads x 32 chunks that is 32 threads, latency-
// bound (23.7 us per call traced). Here one NT-thread work-group owns a row:
//   1. thread t takes the max of part_max over chunks t, t+NT, ...; the NT
//      local maxima go through SLM and every thread forms the row max in t
//      order (max is exact: same gmax as the serial reducer);
//   2. thread t accumulates w = exp(cm - gmax) weighted part_out / part_lse
//      over its chunks in increasing c (same per-term w as the serial one);
//   3. the NT partial vectors and sums go to SLM; thread t sums columns
//      [t*HD/NT, (t+1)*HD/NT) and all NT sums, both in t order, and stores
//      its column slice of dst.
// Every reduction order is fixed by the code (no atomics): run-to-run
// bit-identical. Results differ from the serial reducer by f32 summation
// order only. The per-row computation does not depend on QLEN, and a chunk
// with lse 0 / out 0 / max -3.4e38 (fully masked) adds exact zeros, so the
// seq_q=M row i vs seq_q=1 bit-parity of the MiniCPM5 fast path holds as
// it did with the serial reducer (all seq_q of HD=128 use this kernel).
//
// GATED (WP-DK2KB K6, MiniCPM5 attention output gate): after o = o * inv the
// thread multiplies its slice by s = 1/(1+exp(-gate)) with gate indexed like
// dst, the per-element expressions of laiath_esimd_sigmoid_mul
// (esimd_elementwise.cpp), so dst equals the ungated call followed by
// sigmoid_mul(gate, dst, dst). Each thread reads only its own gate slice.
template<int QLEN_T, int HD_T, int NT, bool GATED = false>
void submit_multiq_phase2_split_lgrf(
    sycl::queue& queue,
    const float* part_out, const float* part_max, const float* part_lse,
    float* dst, int n_q_heads, int chunk_num, const float* gate = nullptr)
{
    using namespace sycl::ext::intel::esimd;
    static_assert(NT == 2 || NT == 4 || NT == 8 || NT == 16,
                  "phase2 split: NT must be 2, 4, 8 or 16 (slm_block_load width)");
    static_assert(HD_T % 64 == 0 && HD_T % NT == 0 && (HD_T / NT) % 4 == 0,
                  "phase2 split: NT must divide HD into slices of >= 4 floats");
    const size_t nrow = (size_t)n_q_heads * QLEN_T;
    queue.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::nd_range<1>(nrow * NT, NT), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            constexpr int HD = HD_T;
            constexpr int W = HD / NT;                    // columns combined per thread
            constexpr uint32_t MAX_OFF = 0;               // NT floats
            constexpr uint32_t SUM_OFF = 64;              // NT floats
            constexpr uint32_t ACC_OFF = 128;             // NT x HD floats
            slm_init(ACC_OFF + NT * HD * sizeof(float));
            const int t = (int)it.get_local_id(0);
            const size_t row = it.get_group(0);           // = qi * n_q_heads + qh
            const size_t rstride = (size_t)QLEN_T * n_q_heads;   // pi = c * rstride + row

            float lmax = -3.4e+38f;
            for (int c = t; c < chunk_num; c += NT) {
                const float m = part_max[(size_t)c * rstride + row];
                lmax = (m > lmax) ? m : lmax;
            }
            slm_block_store<float, 1>(MAX_OFF + t * sizeof(float), simd<float, 1>(lmax));
            barrier();
            simd<float, NT> mv = slm_block_load<float, NT>(MAX_OFF);
            float gmax = -3.4e+38f;
            #pragma unroll
            for (int i = 0; i < NT; ++i) gmax = ((float)mv[i] > gmax) ? (float)mv[i] : gmax;

            simd<float, HD> acc = 0.0f;
            float sum = 0.0f;
            for (int c = t; c < chunk_num; c += NT) {
                const size_t pi = (size_t)c * rstride + row;
                const float w = sycl::exp(part_max[pi] - gmax);
                sum += part_lse[pi] * w;
                const float* po = part_out + pi * HD;
                simd<float, HD> pv;
                #pragma unroll
                for (int cc = 0; cc < HD / 64; cc++)
                    pv.template select<64, 1>(cc * 64) = block_load<float, 64>(po + cc * 64);
                acc = acc + pv * w;
            }
            slm_block_store<float, 1>(SUM_OFF + t * sizeof(float), simd<float, 1>(sum));
            #pragma unroll
            for (int cc = 0; cc < HD / 64; cc++)
                slm_block_store<float, 64>(ACC_OFF + (t * HD + cc * 64) * sizeof(float),
                                           acc.template select<64, 1>(cc * 64));
            barrier();

            simd<float, NT> sv = slm_block_load<float, NT>(SUM_OFF);
            float tot = sv[0];
            #pragma unroll
            for (int i = 1; i < NT; ++i) tot += sv[i];
            simd<float, W> o = slm_block_load<float, W>(ACC_OFF + t * W * sizeof(float));
            #pragma unroll
            for (int i = 1; i < NT; ++i)
                o += slm_block_load<float, W>(ACC_OFF + (i * HD + t * W) * sizeof(float));
            const float inv = (tot > 0.0f) ? (1.0f / tot) : 0.0f;
            o = o * inv;
            if constexpr (GATED) {
                simd<float, W> g = block_load<float, W>(gate + row * HD + t * W);
                simd<float, W> s = 1.0f / (1.0f + esimd::exp(-g));
                block_store<float, W>(dst + row * HD + t * W, s * o);
            } else {
                block_store<float, W>(dst + row * HD + t * W, o);
            }
        });
    });
}

// Fast decode phase1 (paged, causal, window_len <= 0): token-blocked online softmax.
//   Grid/part_* layout identical to submit_multiq_v2_lgrf_phase1 (same WG geometry
//   (1, NSPLIT, AG), same pi indexing, same skip-self SLM reduce).
//   Each thread walks SPB = CS/NSPLIT tokens in blocks of TB tokens: TB K rows and TB
//   V rows are issued together (memory-level parallelism), the next block is prefetched,
//   and the softmax max/correction is applied once per block. PF=true also prefetches
//   the next block (measured neutral-to-slower on B390, production uses PF=false).
//   Invalid tokens (past attend_len) are clamped to the last valid row (finite data) and
//   masked exactly like causal-masked tokens (score -3.4e38, w = 0), so seq_q=M row i is
//   bit-identical to the seq_q=1 call at attend_len = pos_start + i + 1.
template<int HD_T, int HEADQ_T, int HEADKV_T, int QLEN_T,
         int QHPT, int NSPLIT, int CHUNK_SIZE_T, int TB, bool PF, int PIPE>
int submit_mq_fast_phase1(
    sycl::queue& queue,
    const float* q,
    const uint16_t* kv_pool_k,
    const uint16_t* kv_pool_v,
    const int32_t* block_table,
    int page_size,
    float* part_out, float* part_max, float* part_lse,
    int attend_len, int chunk_num, float scale)
{
    using namespace sycl::ext::intel::esimd;
    constexpr int GQA = HEADQ_T / HEADKV_T;
    constexpr int Q_AXIS = QLEN_T * GQA;
    static_assert(Q_AXIS % QHPT == 0, "QHPT must divide Q_AXIS");
    constexpr int AG = Q_AXIS / QHPT;
    static_assert(CHUNK_SIZE_T % NSPLIT == 0, "NSPLIT must divide CHUNK_SIZE");
    constexpr int SPB = CHUNK_SIZE_T / NSPLIT;
    static_assert(SPB % TB == 0, "TB must divide SPB");
    static_assert(HD_T % 16 == 0, "HD multiple of 16");
    const int history = attend_len - QLEN_T;

    sycl::range<3> G(1, (size_t)(chunk_num * NSPLIT), (size_t)(HEADKV_T * AG));
    sycl::range<3> L(1, (size_t)NSPLIT, (size_t)AG);
    queue.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::nd_range<3>(G, L), [=](sycl::nd_item<3> ndi) SYCL_ESIMD_KERNEL {
            constexpr int HD = HD_T;
            constexpr int HEADQ = HEADQ_T;
            constexpr int HEADKV = HEADKV_T;
            constexpr int QLEN = QLEN_T;
            constexpr int NC = HD / 16;
            constexpr int reduce_slots = NSPLIT - 1;
            constexpr int slm_out_bytes = reduce_slots > 0 ? AG * reduce_slots * QHPT * HD * 4 : 0;
            constexpr int slm_meta_bytes = reduce_slots > 0 ? AG * reduce_slots * QHPT * 4 : 0;
            constexpr int slm_total = NSPLIT > 1 ? (slm_out_bytes + 2 * slm_meta_bytes) : 16;
            slm_init(slm_total);

            const int chunk_idx = (int)ndi.get_group(1);
            const int sp_idx = (int)ndi.get_local_id(1);
            const int kvh = (int)ndi.get_group(2);
            const int ag = (int)ndi.get_local_id(2);
            const int axis_base = ag * QHPT;
            const int kv_off = chunk_idx * CHUNK_SIZE_T + sp_idx * SPB;

            simd<float, QHPT * HD> qIn;
#pragma unroll
            for (int hh = 0; hh < QHPT; hh++) {
                const int axis = axis_base + hh;
                const int qi = axis / GQA;
                const int qh = kvh * GQA + axis % GQA;
                const float* qp = q + ((size_t)qi * HEADQ + qh) * HD;
#pragma unroll
                for (int c = 0; c < HD / 64; c++)
                    qIn.template select<64, 1>(hh * HD + c * 64) = block_load<float, 64>(qp + c * 64);
            }
            // Per-axis last attendable logical token (causal bound).
            simd<int, QHPT> lim;
#pragma unroll
            for (int hh = 0; hh < QHPT; hh++) lim[hh] = history + (axis_base + hh) / GQA;

            simd<float, QHPT> maxKq = -3.4e+38f;
            simd<float, QHPT> lse = 0.0f;
            simd<float, QHPT * HD> output = 0.0f;

            int valid_t = SPB;
            {
                const int tok_end = attend_len - kv_off;
                if (tok_end < valid_t) valid_t = tok_end > 0 ? tok_end : 0;
            }
            // Clamp the causal bound to the last valid token of this thread so that
            // past-end (clamped) rows are masked exactly like causal-masked rows.
            {
                const int last_valid = kv_off + valid_t - 1;
                lim = esimd::min<int, QHPT>(lim, simd<int, QHPT>(last_valid));
            }

            int32_t cur_blk = 0, nxt_blk = 0;
            int slot = 0, page = 0;
            if (valid_t > 0) {
                page = kv_off / page_size;
                slot = kv_off - page * page_size;
                cur_blk = block_table[page];
                if (slot + valid_t > page_size) nxt_blk = block_table[page + 1];
            }
            constexpr int ROWE = HEADKV * HD;  // elements between consecutive token rows
            const simd<int, TB> jv(0, 1);

            simd<uint16_t, TB * HD> rk, rv;
            if constexpr (PIPE != 0) {
                // Prologue: block 0 (only when this thread has tokens).
                if (valid_t > 0) {
                    const size_t row0 = (size_t)cur_blk * (size_t)page_size + (size_t)slot;
                    const uint16_t* kb = kv_pool_k + (row0 * HEADKV + kvh) * HD;
                    const uint16_t* vb = kv_pool_v + (row0 * HEADKV + kvh) * HD;
                    const int nvalid = valid_t;
#pragma unroll
                    for (int j = 0; j < TB; j++) {
                        const int jj = j < nvalid ? j : nvalid - 1;
                        rk.template select<HD, 1>(j * HD) = block_load<uint16_t, HD>(kb + jj * ROWE);
                    }
#pragma unroll
                    for (int j = 0; j < TB; j++) {
                        const int jj = j < nvalid ? j : nvalid - 1;
                        rv.template select<HD, 1>(j * HD) = block_load<uint16_t, HD>(vb + jj * ROWE);
                    }
                }
            }

            for (int tb = 0; tb < valid_t; tb += TB) {
                const int nvalid = valid_t - tb;  // >= 1
                // Next block location (same page unless the slot wraps).
                int nslot = slot + TB;
                int32_t nblk = cur_blk;
                const bool wrap = nslot >= page_size;
                if (wrap) { nslot = 0; nblk = nxt_blk; }
                if constexpr (PIPE == 0) {
                    const size_t row0 = (size_t)cur_blk * (size_t)page_size + (size_t)slot;
                    const uint16_t* kb = kv_pool_k + (row0 * HEADKV + kvh) * HD;
                    const uint16_t* vb = kv_pool_v + (row0 * HEADKV + kvh) * HD;
                    if constexpr (PF) {
                        if (tb + TB < valid_t) {
                            const int nv2 = valid_t - tb - TB;
                            const size_t nrow0 = (size_t)nblk * (size_t)page_size + (size_t)nslot;
                            const uint16_t* nkb = kv_pool_k + (nrow0 * HEADKV + kvh) * HD;
                            const uint16_t* nvb = kv_pool_v + (nrow0 * HEADKV + kvh) * HD;
#pragma unroll
                            for (int j = 0; j < TB; j++) {
                                const int jj = j < nv2 ? j : nv2 - 1;
#pragma unroll
                                for (int c = 0; c < HD / 64; c++) {
                                    xmem::lsc_prefetch<uint16_t, 64, xmem::lsc_data_size::default_size,
                                        xmem::cache_hint::cached, xmem::cache_hint::cached>(nkb + jj * ROWE + c * 64);
                                    xmem::lsc_prefetch<uint16_t, 64, xmem::lsc_data_size::default_size,
                                        xmem::cache_hint::cached, xmem::cache_hint::cached>(nvb + jj * ROWE + c * 64);
                                }
                            }
                        }
                    }
#pragma unroll
                    for (int j = 0; j < TB; j++) {
                        const int jj = j < nvalid ? j : nvalid - 1;
                        rk.template select<HD, 1>(j * HD) = block_load<uint16_t, HD>(kb + jj * ROWE);
                    }
#pragma unroll
                    for (int j = 0; j < TB; j++) {
                        const int jj = j < nvalid ? j : nvalid - 1;
                        rv.template select<HD, 1>(j * HD) = block_load<uint16_t, HD>(vb + jj * ROWE);
                    }
                }
                // PIPE=1: issue the next block's loads (into a second register buffer) now,
                // consume the current block below. With no next block the "next" loads
                // re-read the current block's first row (in-page, L1-hot, never used).
                simd<uint16_t, TB * HD> rk2, rv2;
                if constexpr (PIPE != 0) {
                    const bool has_next = (tb + TB) < valid_t;
                    const int nv2 = has_next ? (valid_t - tb - TB) : 1;
                    const int32_t lblk = has_next ? nblk : cur_blk;
                    const int lslot = has_next ? nslot : slot;
                    const size_t nrow0 = (size_t)lblk * (size_t)page_size + (size_t)lslot;
                    const uint16_t* nkb = kv_pool_k + (nrow0 * HEADKV + kvh) * HD;
                    const uint16_t* nvb = kv_pool_v + (nrow0 * HEADKV + kvh) * HD;
#pragma unroll
                    for (int j = 0; j < TB; j++) {
                        const int jj = j < nv2 ? j : nv2 - 1;
                        rk2.template select<HD, 1>(j * HD) = block_load<uint16_t, HD>(nkb + jj * ROWE);
                    }
#pragma unroll
                    for (int j = 0; j < TB; j++) {
                        const int jj = j < nv2 ? j : nv2 - 1;
                        rv2.template select<HD, 1>(j * HD) = block_load<uint16_t, HD>(nvb + jj * ROWE);
                    }
                }
                // QK: lane-partial FMA then a 16 -> 1 tree per (head, token).
                simd<float, QHPT * TB> s;
#pragma unroll
                for (int j = 0; j < TB; j++) {
                    simd<uint32_t, HD> ku = rk.template select<HD, 1>(j * HD);
                    ku = ku << 16;
                    simd<float, HD> kf = ku.template bit_cast_view<float>();
                    simd<float, QHPT * 16> acc;
#pragma unroll
                    for (int hh = 0; hh < QHPT; hh++) {
                        simd<float, 16> a = qIn.template select<16, 1>(hh * HD) * kf.template select<16, 1>(0);
#pragma unroll
                        for (int c = 1; c < NC; c++)
                            a += qIn.template select<16, 1>(hh * HD + c * 16) * kf.template select<16, 1>(c * 16);
                        acc.template select<16, 1>(hh * 16) = a;
                    }
                    auto a2 = acc.template bit_cast_view<float, QHPT, 16>();
                    simd<float, QHPT * 8> r8;
                    r8.template bit_cast_view<float, QHPT, 8>() =
                        a2.template select<QHPT, 1, 8, 1>(0, 0) + a2.template select<QHPT, 1, 8, 1>(0, 8);
                    auto b2 = r8.template bit_cast_view<float, QHPT, 8>();
                    simd<float, QHPT * 4> r4;
                    r4.template bit_cast_view<float, QHPT, 4>() =
                        b2.template select<QHPT, 1, 4, 1>(0, 0) + b2.template select<QHPT, 1, 4, 1>(0, 4);
                    auto c2 = r4.template bit_cast_view<float, QHPT, 4>();
                    simd<float, QHPT * 2> r2;
                    r2.template bit_cast_view<float, QHPT, 2>() =
                        c2.template select<QHPT, 1, 2, 1>(0, 0) + c2.template select<QHPT, 1, 2, 1>(0, 2);
                    simd<float, QHPT> dot = r2.template select<QHPT, 2>(0) + r2.template select<QHPT, 2>(1);
                    s.template select<QHPT, TB>(j) = dot * scale;
                }
                // Mask: token (kv_off + tb + j) attendable by axis hh iff <= lim[hh].
                simd<float, QHPT> bmax = maxKq;
#pragma unroll
                for (int hh = 0; hh < QHPT; hh++) {
                    simd<int, TB> kidx = jv + (kv_off + tb);
                    simd_mask<TB> ok = kidx <= (int)lim[hh];
                    simd<float, TB> sh = s.template select<TB, 1>(hh * TB);
                    sh.merge(simd<float, TB>(-3.4e+38f), !ok);
                    s.template select<TB, 1>(hh * TB) = sh;
                    bmax[hh] = hmax<float>(sh);
                }
                simd<float, QHPT> newmax = esimd::max<float, QHPT>(bmax, maxKq);
                simd<float, QHPT> corr = esimd::exp(maxKq - newmax);
                maxKq = newmax;
                simd<float, QHPT * TB> w;
#pragma unroll
                for (int hh = 0; hh < QHPT; hh++) {
                    simd<int, TB> kidx = jv + (kv_off + tb);
                    simd_mask<TB> ok = kidx <= (int)lim[hh];
                    simd<float, TB> wh = esimd::exp(s.template select<TB, 1>(hh * TB) - (float)newmax[hh]);
                    wh.merge(simd<float, TB>(0.0f), !ok);
                    w.template select<TB, 1>(hh * TB) = wh;
                }
                // lse = lse*corr + sum_j w (fixed left-to-right order).
                simd<float, QHPT> wsum = w.template select<QHPT, TB>(0);
#pragma unroll
                for (int j = 1; j < TB; j++) wsum += w.template select<QHPT, TB>(j);
                lse = lse * corr + wsum;
#pragma unroll
                for (int hh = 0; hh < QHPT; hh++)
                    output.template select<HD, 1>(hh * HD) = output.template select<HD, 1>(hh * HD) * (float)corr[hh];
#pragma unroll
                for (int j = 0; j < TB; j++) {
                    simd<uint32_t, HD> vu = rv.template select<HD, 1>(j * HD);
                    vu = vu << 16;
                    simd<float, HD> vf = vu.template bit_cast_view<float>();
#pragma unroll
                    for (int hh = 0; hh < QHPT; hh++)
                        output.template select<HD, 1>(hh * HD) += vf * (float)w[hh * TB + j];
                }
                if constexpr (PIPE != 0) { rk = rk2; rv = rv2; }
                // Advance the paged cursor.
                slot = nslot;
                if (wrap) {
                    cur_blk = nxt_blk;
                    page++;
                    if (valid_t - (tb + TB) > page_size) nxt_blk = block_table[page + 1];
                }
            }

            if constexpr (NSPLIT == 1) {
#pragma unroll
                for (int hh = 0; hh < QHPT; hh++) {
                    const int axis = axis_base + hh;
                    const int qi = axis / GQA;
                    const int qh = kvh * GQA + axis % GQA;
                    const int pi = (chunk_idx * QLEN + qi) * HEADQ + qh;
                    part_max[pi] = maxKq[hh];
                    part_lse[pi] = lse[hh];
                    float* po = part_out + (size_t)pi * HD;
#pragma unroll
                    for (int c = 0; c < HD / 64; c++)
                        block_store<float, 64>(po + c * 64, output.template select<64, 1>(hh * HD + c * 64));
                }
            } else {
                if (sp_idx > 0) {
                    const int sb = ag * reduce_slots + (sp_idx - 1);
                    slm_block_store<float, QHPT>(slm_out_bytes + sb * QHPT * 4, maxKq);
                    slm_block_store<float, QHPT>(slm_out_bytes + slm_meta_bytes + sb * QHPT * 4, lse);
                    slm_block_store<float, QHPT * HD>(sb * QHPT * HD * 4, output);
                }
                barrier();
                if (sp_idx == 0) {
                    const int bs = ag * reduce_slots;
                    simd<float, QHPT> mf = maxKq;
                    for (int c = 0; c < reduce_slots; c++) {
                        simd<float, QHPT> cm = slm_block_load<float, QHPT>(slm_out_bytes + (bs + c) * QHPT * 4);
                        mf = esimd::max<float, QHPT>(cm, mf);
                    }
                    {
                        simd<float, QHPT> cr = esimd::exp(maxKq - mf);
                        lse = lse * cr;
#pragma unroll
                        for (int hh = 0; hh < QHPT; hh++)
                            output.template select<HD, 1>(hh * HD) = output.template select<HD, 1>(hh * HD) * (float)cr[hh];
                    }
                    for (int c = 0; c < reduce_slots; c++) {
                        simd<float, QHPT> cm = slm_block_load<float, QHPT>(slm_out_bytes + (bs + c) * QHPT * 4);
                        simd<float, QHPT> cl = slm_block_load<float, QHPT>(slm_out_bytes + slm_meta_bytes + (bs + c) * QHPT * 4);
                        simd<float, QHPT> cr = esimd::exp(cm - mf);
                        lse = lse + cl * cr;
#pragma unroll
                        for (int hh = 0; hh < QHPT; hh++) {
                            simd<float, HD> co = slm_block_load<float, HD>(((bs + c) * QHPT + hh) * HD * 4);
                            output.template select<HD, 1>(hh * HD) += co * (float)cr[hh];
                        }
                    }
#pragma unroll
                    for (int hh = 0; hh < QHPT; hh++) {
                        const int axis = axis_base + hh;
                        const int qi = axis / GQA;
                        const int qh = kvh * GQA + axis % GQA;
                        const int pi = (chunk_idx * QLEN + qi) * HEADQ + qh;
                        part_max[pi] = mf[hh];
                        part_lse[pi] = lse[hh];
                        float* po = part_out + (size_t)pi * HD;
#pragma unroll
                        for (int c = 0; c < HD / 64; c++)
                            block_store<float, 64>(po + c * 64, output.template select<64, 1>(hh * HD + c * 64));
                    }
                }
            }
        });
    });
    return 0;
}

} // namespace

// Flat v2 LGRF entry removed — use the paged variant exclusively.
// The `IS_PAGED=false` template instantiations below are retained only for
// the paged kernel's fallback when block_table is NULL (if needed in future).
// Currently no callers dispatch through this symbol.

extern "C" LAIATH_LGRF_API
int laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf(
    const float*    q,
    const uint16_t* k,
    const uint16_t* v,
    float*          dst,
    float*          part_out,
    float*          part_max,
    float*          part_lse,
    int seq_q, int seq_k,
    int n_q_heads, int n_kv_heads, int head_dim,
    float scale, int pos_start,
    int q_head_per_t, int sp_blk_size, int chunk_size)
{
    // Flat path removed — always return "not dispatched" so any stale linker
    // references fail gracefully rather than silently computing with the wrong
    // backend. The paged variant is the only production path.
    (void)q; (void)k; (void)v; (void)dst;
    (void)part_out; (void)part_max; (void)part_lse;
    (void)seq_q; (void)seq_k; (void)n_q_heads; (void)n_kv_heads; (void)head_dim;
    (void)scale; (void)pos_start;
    (void)q_head_per_t; (void)sp_blk_size; (void)chunk_size;
    return 1;
}

// Dead dispatch table removed (flat path eliminated).
// The `IS_PAGED=false` template instantiation is no longer needed since the
// paged entry below uses `IS_PAGED=true` exclusively.

#if 0 // --- BEGIN DEAD CODE (flat dispatch table) ---
        DISPATCH_LGRF(1, 1,  256, 256)
        DISPATCH_LGRF(1, 1,  512, 512)
        DISPATCH_LGRF(1, 1,  1024, 1024)
        DISPATCH_LGRF(1, 2,  128, 128)
        DISPATCH_LGRF(1, 2,  256, 256)
        DISPATCH_LGRF(1, 2,  512, 512)
        DISPATCH_LGRF(1, 2,  1024, 1024)
        DISPATCH_LGRF(1, 4,  128, 128)
        DISPATCH_LGRF(1, 4,  256, 256)
        DISPATCH_LGRF(1, 4,  512, 512)
        DISPATCH_LGRF(1, 4,  1024, 1024)
        DISPATCH_LGRF(1, 8,  128, 128)
        DISPATCH_LGRF(1, 8,  256, 256)
        DISPATCH_LGRF(1, 8,  512, 512)
        DISPATCH_LGRF(1, 8,  1024, 1024)
        // SLM reduce: CS/SPB=2 for qlen=1 (Q_AXIS=8 × 2 = 16 KB OK)
        DISPATCH_LGRF(1, 1,  64,  128)
        DISPATCH_LGRF(1, 1,  128, 256)
        DISPATCH_LGRF(1, 1,  256, 512)
        DISPATCH_LGRF(1, 1,  512, 1024)
        DISPATCH_LGRF(1, 2,  64,  128)
        DISPATCH_LGRF(1, 2,  128, 256)
        DISPATCH_LGRF(1, 2,  256, 512)
        DISPATCH_LGRF(1, 2,  512, 1024)
        DISPATCH_LGRF(1, 4,  64,  128)
        DISPATCH_LGRF(1, 4,  128, 256)
        DISPATCH_LGRF(1, 4,  256, 512)
        DISPATCH_LGRF(1, 4,  512, 1024)
        DISPATCH_LGRF(1, 8,  64,  128)
        DISPATCH_LGRF(1, 8,  128, 256)
        DISPATCH_LGRF(1, 8,  256, 512)
        DISPATCH_LGRF(1, 8,  512, 1024)

        // === QLEN=2, Q_AXIS=16 ===
        // No-SLM (SPB == CS). All qhpt × all cs combos.
        DISPATCH_LGRF(2, 1,  128, 128)
        DISPATCH_LGRF(2, 1,  256, 256)
        DISPATCH_LGRF(2, 1,  512, 512)
        DISPATCH_LGRF(2, 1,  1024, 1024)
        DISPATCH_LGRF(2, 2,  128, 128)
        DISPATCH_LGRF(2, 2,  256, 256)
        DISPATCH_LGRF(2, 2,  512, 512)
        DISPATCH_LGRF(2, 2,  1024, 1024)
        DISPATCH_LGRF(2, 4,  128, 128)
        DISPATCH_LGRF(2, 4,  256, 256)
        DISPATCH_LGRF(2, 4,  512, 512)
        DISPATCH_LGRF(2, 4,  1024, 1024)
        DISPATCH_LGRF(2, 8,  128, 128)
        DISPATCH_LGRF(2, 8,  256, 256)
        DISPATCH_LGRF(2, 8,  512, 512)
        DISPATCH_LGRF(2, 8,  1024, 1024)
        DISPATCH_LGRF(2, 16, 128, 128)
        DISPATCH_LGRF(2, 16, 256, 256)
        DISPATCH_LGRF(2, 16, 512, 512)
        DISPATCH_LGRF(2, 16, 1024, 1024)
        // SLM reduce: CS/SPB = 2 only (Q_AXIS=16 × 2 = 32 SLM slots OK at 32 KB)
        DISPATCH_LGRF(2, 2,  64,  128)
        DISPATCH_LGRF(2, 2,  128, 256)
        DISPATCH_LGRF(2, 2,  256, 512)
        DISPATCH_LGRF(2, 2,  512, 1024)
        DISPATCH_LGRF(2, 4,  64,  128)
        DISPATCH_LGRF(2, 4,  128, 256)
        DISPATCH_LGRF(2, 4,  256, 512)
        DISPATCH_LGRF(2, 4,  512, 1024)
        DISPATCH_LGRF(2, 8,  64,  128)
        DISPATCH_LGRF(2, 8,  128, 256)
        DISPATCH_LGRF(2, 8,  256, 512)
        DISPATCH_LGRF(2, 8,  512, 1024)
        DISPATCH_LGRF(2, 16, 64,  128)
        DISPATCH_LGRF(2, 16, 128, 256)
        DISPATCH_LGRF(2, 16, 256, 512)
        DISPATCH_LGRF(2, 16, 512, 1024)

        // === QLEN=3, Q_AXIS=24 ===
        // No-SLM only (CS/SPB=2 gives 48 KB SLM = close to limit but works
        // for qhpt with small axis_groups). Prune deep splits to avoid
        // "SLM size exceeds target" errors.
        DISPATCH_LGRF(3, 1,  128, 128)
        DISPATCH_LGRF(3, 1,  256, 256)
        DISPATCH_LGRF(3, 1,  512, 512)
        DISPATCH_LGRF(3, 1,  1024, 1024)
        DISPATCH_LGRF(3, 2,  128, 128)
        DISPATCH_LGRF(3, 2,  256, 256)
        DISPATCH_LGRF(3, 2,  512, 512)
        DISPATCH_LGRF(3, 2,  1024, 1024)
        DISPATCH_LGRF(3, 3,  128, 128)
        DISPATCH_LGRF(3, 3,  256, 256)
        DISPATCH_LGRF(3, 3,  512, 512)
        DISPATCH_LGRF(3, 3,  1024, 1024)
        DISPATCH_LGRF(3, 4,  128, 128)
        DISPATCH_LGRF(3, 4,  256, 256)
        DISPATCH_LGRF(3, 4,  512, 512)
        DISPATCH_LGRF(3, 4,  1024, 1024)
        DISPATCH_LGRF(3, 6,  128, 128)
        DISPATCH_LGRF(3, 6,  256, 256)
        DISPATCH_LGRF(3, 6,  512, 512)
        DISPATCH_LGRF(3, 6,  1024, 1024)
        DISPATCH_LGRF(3, 8,  128, 128)
        DISPATCH_LGRF(3, 8,  256, 256)
        DISPATCH_LGRF(3, 8,  512, 512)
        DISPATCH_LGRF(3, 8,  1024, 1024)
        DISPATCH_LGRF(3, 12, 128, 128)
        DISPATCH_LGRF(3, 12, 256, 256)
        DISPATCH_LGRF(3, 12, 512, 512)
        DISPATCH_LGRF(3, 12, 1024, 1024)
        // SLM reduce CS/SPB=2 at 48 KB. Q_AXIS=24 × 2 × qhpt × HD × 4 ≤ 48 KB
        // ↔ qhpt × axis_groups × 2 × HD × 4 ≤ 48 KB where qhpt × axis_groups = 24
        // ↔ 24 × 2 × 1024 = 48 KB exactly. Covers qhpt ∈ {2,3,4,6,8,12}.
        // WG size = axis_groups × 2 ≤ 32 is also satisfied (max axis_groups=12
        // at qhpt=2 → 24 threads).
        DISPATCH_LGRF(3, 2,  64,  128)
        DISPATCH_LGRF(3, 2,  128, 256)
        DISPATCH_LGRF(3, 2,  256, 512)
        DISPATCH_LGRF(3, 2,  512, 1024)
        DISPATCH_LGRF(3, 3,  64,  128)
        DISPATCH_LGRF(3, 3,  128, 256)
        DISPATCH_LGRF(3, 3,  256, 512)
        DISPATCH_LGRF(3, 3,  512, 1024)
        DISPATCH_LGRF(3, 4,  64,  128)
        DISPATCH_LGRF(3, 4,  128, 256)
        DISPATCH_LGRF(3, 4,  256, 512)
        DISPATCH_LGRF(3, 4,  512, 1024)
        DISPATCH_LGRF(3, 6,  64,  128)
        DISPATCH_LGRF(3, 6,  128, 256)
        DISPATCH_LGRF(3, 6,  256, 512)
        DISPATCH_LGRF(3, 6,  512, 1024)
        DISPATCH_LGRF(3, 8,  64,  128)
        DISPATCH_LGRF(3, 8,  128, 256)
        DISPATCH_LGRF(3, 8,  256, 512)
        DISPATCH_LGRF(3, 8,  512, 1024)
        DISPATCH_LGRF(3, 12, 64,  128)
        DISPATCH_LGRF(3, 12, 128, 256)
        DISPATCH_LGRF(3, 12, 256, 512)
        DISPATCH_LGRF(3, 12, 512, 1024)

        // === QLEN=4, Q_AXIS=32 ===
        // No-SLM (SPB == CS)
        DISPATCH_LGRF(4, 1,  128, 128)
        DISPATCH_LGRF(4, 1,  256, 256)
        DISPATCH_LGRF(4, 1,  512, 512)
        DISPATCH_LGRF(4, 1,  1024, 1024)
        DISPATCH_LGRF(4, 2,  128, 128)
        DISPATCH_LGRF(4, 2,  256, 256)
        DISPATCH_LGRF(4, 2,  512, 512)
        DISPATCH_LGRF(4, 2,  1024, 1024)
        DISPATCH_LGRF(4, 4,  128, 128)
        DISPATCH_LGRF(4, 4,  256, 256)
        DISPATCH_LGRF(4, 4,  512, 512)
        DISPATCH_LGRF(4, 4,  1024, 1024)
        DISPATCH_LGRF(4, 8,  128, 128)
        DISPATCH_LGRF(4, 8,  256, 256)
        DISPATCH_LGRF(4, 8,  512, 512)
        DISPATCH_LGRF(4, 8,  1024, 1024)
        DISPATCH_LGRF(4, 16, 128, 128)
        DISPATCH_LGRF(4, 16, 256, 256)
        DISPATCH_LGRF(4, 16, 512, 512)
        DISPATCH_LGRF(4, 16, 1024, 1024)
        // SLM reduce CS/SPB=2 (skip-self → 32 KB output + 512 B meta = ~32 KB).
        // WG size = axis_groups × 2 ≤ 32 ↔ qhpt ≥ 2.
        DISPATCH_LGRF(4, 2,  64,  128)
        DISPATCH_LGRF(4, 2,  128, 256)
        DISPATCH_LGRF(4, 2,  256, 512)
        DISPATCH_LGRF(4, 2,  512, 1024)
        DISPATCH_LGRF(4, 4,  64,  128)
        DISPATCH_LGRF(4, 4,  128, 256)
        DISPATCH_LGRF(4, 4,  256, 512)
        DISPATCH_LGRF(4, 4,  512, 1024)
        DISPATCH_LGRF(4, 8,  64,  128)
        DISPATCH_LGRF(4, 8,  128, 256)
        DISPATCH_LGRF(4, 8,  256, 512)
        DISPATCH_LGRF(4, 8,  512, 1024)
        DISPATCH_LGRF(4, 16, 64,  128)
        DISPATCH_LGRF(4, 16, 128, 256)
        DISPATCH_LGRF(4, 16, 256, 512)
        DISPATCH_LGRF(4, 16, 512, 1024)

        #undef DISPATCH_LGRF

        if (rc != 0) return rc;

        if (seq_q == 1) submit_multiq_phase2_lgrf<1>(queue, part_out, part_max, part_lse, dst, n_q_heads, chunk_num);
        else if (seq_q == 2) submit_multiq_phase2_lgrf<2>(queue, part_out, part_max, part_lse, dst, n_q_heads, chunk_num);
        else if (seq_q == 3) submit_multiq_phase2_lgrf<3>(queue, part_out, part_max, part_lse, dst, n_q_heads, chunk_num);
        else if (seq_q == 4) submit_multiq_phase2_lgrf<4>(queue, part_out, part_max, part_lse, dst, n_q_heads, chunk_num);
        else return 1;
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr,
            "[LAIATH-LGRF] multiq_v2_lgrf error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr,
            "[LAIATH-LGRF] multiq_v2_lgrf error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH-LGRF] multiq_v2_lgrf unknown foreign exception\n");
        return -3;
    }
}
#endif // --- END DEAD CODE (flat dispatch table) ---

// =============================================================================
// Paged v2 LGRF — the sole production path. K/V reads go through a
// block_table. Caller pre-offsets kv_pool_k/v to this FA layer's slice
// (Option X reader convention, matches esimd_gqa_attention_bf16_kv_decode_paged).
// Used by radix-attention decode + MTP verify when block_table is present.
//
// Contract: page_size ≥ 64 recommended. The kernel translates every token
// through the page table (2 extra loads/token) so alignment between
// (sp_blk_size, page_size) is not required for correctness, but pages
// straddling SP_BLK boundaries cost extra L1 lookups.
// =============================================================================
// Body shared by the ungated entry (gate == nullptr) and the WP-DK2KB K6
// gated entry (gate != nullptr; admitted only at head_dim 128, checked by the
// gated entry before any launch). gate only changes the head_dim 128 phase2.
static int multiq_v2_lgrf_paged_impl(
    const float*    q,
    float*          dst,
    float*          part_out,
    float*          part_max,
    float*          part_lse,
    int seq_q, int seq_k,
    int n_q_heads, int n_kv_heads, int head_dim,
    float scale, int pos_start,
    int q_head_per_t, int sp_blk_size, int chunk_size,
    const uint16_t* kv_pool_k,
    const uint16_t* kv_pool_v,
    const int32_t*  block_table,
    int             page_size,
    int             fa_layer_rank,
    int             window_len,
    const float*    gate)
{
    // HD=256 (Qwen 3.6 FA) and HD=512 (Gemma 4 FA) both share the
    // (n_h=16, n_kv=2) shape. The kernel template is HD-symbolic, so HD=512
    // works once the dispatch ladder + Phase2 are instantiated for it.
    //
    // #668 (Gemma 4 MTP seq_q-parity): the QLEN=1 and QLEN=2..4 instances of
    // this kernel share the EXACT same per-row online-softmax (same scale-per-
    // token at line 277, same online max/correction at 308-340, same per-axis
    // causal+SWA mask at 297-324). Routing the seq_q=M verify through the SAME
    // kernel as the seq_q=1 decode makes row j of the M-token forward bit-
    // identical to the seq_q=1 decode of that row — the lossless spec-decode
    // contract (S-024 K-F3/I2). So HD=512 (Gemma 4 FA) and NKV=8 (Gemma 4 SWA)
    // are now admitted at QLEN=2..4, not just QLEN=1.
    //
    // HD=512 live state ≈ 2 × qhpt × HD × 4 bytes; doubleGRF gives ~16 KB
    // usable, so HD=512 stays at qhpt ≤ 4 (the dispatch ladder below caps it).
    //
    // HD=128 at n_h=16 (MiniCPM5-2B llama FA, n_kv=2, GQA ratio 8; task
    // 11-25-minicpm5-2b-enable-s1-quality K2): the same HD-symbolic body,
    // admitted for single-session AR decode only (seq_q == 1, qhpt == 2,
    // SPB == CS). No new kernel: every HD use in the body is HD/64 x 64-lane
    // block loads (HD=128 -> 2 lanes of 64) and the live state is smaller
    // than at HD=256. Other seq_q at 16/2/128 have no dispatch row, so they
    // are declined here before any launch. HD=128 at n_h=32 (MiniCPM5 MoE,
    // 32/2/128) is a separate ladder admitted at QLEN=1..4.
    if (head_dim != 128 && head_dim != 256 && head_dim != 512) return 1;
    if (n_q_heads != 16 && n_q_heads != 24 && n_q_heads != 32) return 1;
    if (n_q_heads == 16) {
        if (n_kv_heads != 2 && n_kv_heads != 8) return 1;
        if (n_kv_heads == 8 && head_dim != 256) return 1;
        if (head_dim == 128 && seq_q != 1) return 1;
    } else if (n_q_heads == 24) {  // Qwen3.8-27B FA, GQA ratio 6
        if (n_kv_heads != 4) return 1;
        if (head_dim != 256) return 1;
    } else {  // n_q_heads == 32 — MiniCPM5 FA (32/2/128), GQA ratio 16
        if (n_kv_heads != 2) return 1;
        if (head_dim != 128) return 1;
    }
    const int attend_len = pos_start + seq_q;
    if (attend_len <= 0 || attend_len > seq_k) return 1;
    if (chunk_size <= 0 || sp_blk_size <= 0) return 1;
    if (chunk_size % sp_blk_size != 0) return 1;
    if (kv_pool_k == nullptr || kv_pool_v == nullptr) return 1;
    if (block_table == nullptr || page_size <= 0) return 1;
    (void)fa_layer_rank;  // Caller pre-offsets kv_pool_{k,v} to this layer.

    const int chunk_num_full = (attend_len + chunk_size - 1) / chunk_size;

    // SWA windowed launch range (perf: skip out-of-window chunks entirely).
    // For window_len > 0 the band lower bound is `attend_len - seq_q -
    // window_len + 1` (the MIN per-q bound, qi=0; matches the in-kernel
    // `wg_kv_lo_min` at the SWA clip). Any chunk whose tokens are ALL strictly
    // below that bound contributes exp(-FLT_MAX)=0 to the softmax — the kernel
    // already early-outs them via valid_t=0, but they were still LAUNCHED as
    // work-groups AND folded into the O(chunk_num) phase-2 reduction. At long
    // context the SWA layer (window=1024) launches ~chunk_num WGs where only
    // ~ceil(window/cs)+1 are in-window → the launched-empty-WG + phase2 cost
    // grew ~linearly with context (measured 2.8× per-call 8K→24K on a windowed
    // kernel that should be context-INDEPENDENT). Launch only the in-window
    // chunks: [chunk_base, chunk_num_full). Bit-identical because the skipped
    // low chunks contribute exactly zero. FA (window_len<=0) → chunk_base=0,
    // full range, unchanged.
    int chunk_base = 0;
    if (window_len > 0) {
        int wg_kv_lo_min = attend_len - seq_q - window_len + 1;
        if (wg_kv_lo_min > 0) {
            chunk_base = wg_kv_lo_min / chunk_size;  // floor: keep the straddling chunk
        }
    }
    const int chunk_num = chunk_num_full - chunk_base;  // # of chunks to LAUNCH
    // Guard the LAUNCHED count (phase2 + grid use chunk_num). For SWA this is
    // window-bounded and ≪ 64 even at 32K+; for FA chunk_base=0 so this equals
    // the old check.
    //
    // #1359: this 64 is a PART-BUFFER CAPACITY bound, not a register/SLM or
    // occupancy bound — which is why extending the reach to 262144 was done by
    // adding a cs=4096 dispatch tier (see the GQA-6 cs=4096 rows below) rather
    // than by relaxing this number. The kernel writes part_* at
    //   pi = (chunk_idx * QLEN + qi) * HEADQ + q_head_idx      (cpp:426, :536)
    // so it needs chunk_num × seq_q × n_q_heads slots, and callers hand it
    // several DIFFERENT pools with different capacities:
    //   * scratch.rs:1622 — MAX_CHUNK_TOTAL(=256, utils.rs:1484) ×
    //     CASCADE_VERIFY_M(=4) × n_heads × head_dim per region. Room for 256.
    //   * mtp_qwen.rs:1179 — gpu.alloc(64 * 8 * n_heads * head_dim), i.e. only
    //     64 × 8 = 512 (chunk × q-row) slots. THIS is the binding constraint:
    //     at the seq_q=4 verify width this pool tops out at exactly 128 chunks,
    //     and it is sized by a bare literal 64 that no compile-time check ties
    //     back to this guard.
    // So raising this guard is a cross-cutting change requiring an audit of
    // EVERY part_* pool that can reach this entry (and of the Qwen3.6 16/2,
    // Gemma4 HD=512 and NKV=8 shapes that share it), whereas adding a cs tier
    // is inert for every caller that does not select it. If a future task does
    // want the guard raised — chunk_num=128 at cs=2048 would reach the same
    // 262144 with 2× the WGs and hence ~2× the parallelism at 256K, which is
    // the better long-context lever — do that audit first.
    if (chunk_num > 64) return 1;

    try {
        auto& queue = get_queue_lgrf();

        int rc = 1;
        // (HD, NKV)-parameterized dispatch macro. Production shapes today:
        //   (HD=256, NKV=2): Qwen 3.6 FA (n_h=16, n_kv=2, GQA ratio 8).
        //   (HD=512, NKV=2): Gemma 4 FA  (n_h=16, n_kv=2, GQA ratio 8).
        //   (HD=256, NKV=8): Gemma 4 SWA (n_h=16, n_kv=8, GQA ratio 2,
        //                    window_len > 0 → SWA-band mask via cpp:297-324).
        #define DISPATCH_LGRF_PAGED_HQ_HD_NKV(HQ_VAL, HD_VAL, NKV, QLEN, QHPT, SPB, CS) \
            if (rc == 1 && n_q_heads == (HQ_VAL) && head_dim == (HD_VAL)                \
                && n_kv_heads == (NKV) && seq_q == (QLEN)                               \
                && q_head_per_t == (QHPT) && sp_blk_size == (SPB)                       \
                && chunk_size == (CS)) {                                                \
                rc = submit_multiq_v2_lgrf_phase1<(HD_VAL), (HQ_VAL), (NKV), (QLEN),    \
                         (QHPT), (SPB), (CS), /*IS_PAGED=*/true>(                       \
                    queue, q, nullptr, nullptr,                                         \
                    kv_pool_k, kv_pool_v, block_table, page_size,                       \
                    part_out, part_max, part_lse,                                       \
                    attend_len, chunk_num, scale, window_len, chunk_base);              \
            }
        #define DISPATCH_LGRF_PAGED_HD_NKV(HD_VAL, NKV, QLEN, QHPT, SPB, CS) \
            DISPATCH_LGRF_PAGED_HQ_HD_NKV(16, HD_VAL, NKV, QLEN, QHPT, SPB, CS)
        // HD-only alias — preserves the existing NKV=2 dispatch table verbatim.
        #define DISPATCH_LGRF_PAGED_HD(HD_VAL, QLEN, QHPT, SPB, CS) \
            DISPATCH_LGRF_PAGED_HD_NKV(HD_VAL, 2, QLEN, QHPT, SPB, CS)
        // Backward-compat alias used by the existing Qwen 3.6 ladder below.
        #define DISPATCH_LGRF_PAGED(QLEN, QHPT, SPB, CS) \
            DISPATCH_LGRF_PAGED_HD(256, QLEN, QHPT, SPB, CS)

        // === QLEN=1, Q_AXIS=8 === No-SLM + CS/SPB=2
        DISPATCH_LGRF_PAGED(1, 1,  128, 128)
        DISPATCH_LGRF_PAGED(1, 1,  256, 256)
        DISPATCH_LGRF_PAGED(1, 1,  512, 512)
        DISPATCH_LGRF_PAGED(1, 1,  1024, 1024)
        DISPATCH_LGRF_PAGED(1, 2,  128, 128)
        DISPATCH_LGRF_PAGED(1, 2,  256, 256)
        DISPATCH_LGRF_PAGED(1, 2,  512, 512)
        DISPATCH_LGRF_PAGED(1, 2,  1024, 1024)
        DISPATCH_LGRF_PAGED(1, 4,  128, 128)
        DISPATCH_LGRF_PAGED(1, 4,  256, 256)
        DISPATCH_LGRF_PAGED(1, 4,  512, 512)
        DISPATCH_LGRF_PAGED(1, 4,  1024, 1024)
        DISPATCH_LGRF_PAGED(1, 8,  128, 128)
        DISPATCH_LGRF_PAGED(1, 8,  256, 256)
        DISPATCH_LGRF_PAGED(1, 8,  512, 512)
        DISPATCH_LGRF_PAGED(1, 8,  1024, 1024)
        DISPATCH_LGRF_PAGED(1, 1,  64,  128)
        DISPATCH_LGRF_PAGED(1, 1,  128, 256)
        DISPATCH_LGRF_PAGED(1, 1,  256, 512)
        DISPATCH_LGRF_PAGED(1, 1,  512, 1024)
        DISPATCH_LGRF_PAGED(1, 2,  64,  128)
        DISPATCH_LGRF_PAGED(1, 2,  128, 256)
        DISPATCH_LGRF_PAGED(1, 2,  256, 512)
        DISPATCH_LGRF_PAGED(1, 2,  512, 1024)
        DISPATCH_LGRF_PAGED(1, 4,  64,  128)
        DISPATCH_LGRF_PAGED(1, 4,  128, 256)
        DISPATCH_LGRF_PAGED(1, 4,  256, 512)
        DISPATCH_LGRF_PAGED(1, 4,  512, 1024)
        DISPATCH_LGRF_PAGED(1, 8,  64,  128)
        DISPATCH_LGRF_PAGED(1, 8,  128, 256)
        DISPATCH_LGRF_PAGED(1, 8,  256, 512)
        DISPATCH_LGRF_PAGED(1, 8,  512, 1024)

        // === QLEN=2, Q_AXIS=16 === No-SLM + CS/SPB=2
        DISPATCH_LGRF_PAGED(2, 1,  128, 128)
        DISPATCH_LGRF_PAGED(2, 1,  256, 256)
        DISPATCH_LGRF_PAGED(2, 1,  512, 512)
        DISPATCH_LGRF_PAGED(2, 1,  1024, 1024)
        DISPATCH_LGRF_PAGED(2, 2,  128, 128)
        DISPATCH_LGRF_PAGED(2, 2,  256, 256)
        DISPATCH_LGRF_PAGED(2, 2,  512, 512)
        DISPATCH_LGRF_PAGED(2, 2,  1024, 1024)
        DISPATCH_LGRF_PAGED(2, 4,  128, 128)
        DISPATCH_LGRF_PAGED(2, 4,  256, 256)
        DISPATCH_LGRF_PAGED(2, 4,  512, 512)
        DISPATCH_LGRF_PAGED(2, 4,  1024, 1024)
        DISPATCH_LGRF_PAGED(2, 8,  128, 128)
        DISPATCH_LGRF_PAGED(2, 8,  256, 256)
        DISPATCH_LGRF_PAGED(2, 8,  512, 512)
        DISPATCH_LGRF_PAGED(2, 8,  1024, 1024)
        DISPATCH_LGRF_PAGED(2, 16, 128, 128)
        DISPATCH_LGRF_PAGED(2, 16, 256, 256)
        DISPATCH_LGRF_PAGED(2, 16, 512, 512)
        DISPATCH_LGRF_PAGED(2, 16, 1024, 1024)
        DISPATCH_LGRF_PAGED(2, 2,  64,  128)
        DISPATCH_LGRF_PAGED(2, 2,  128, 256)
        DISPATCH_LGRF_PAGED(2, 2,  256, 512)
        DISPATCH_LGRF_PAGED(2, 2,  512, 1024)
        DISPATCH_LGRF_PAGED(2, 4,  64,  128)
        DISPATCH_LGRF_PAGED(2, 4,  128, 256)
        DISPATCH_LGRF_PAGED(2, 4,  256, 512)
        DISPATCH_LGRF_PAGED(2, 4,  512, 1024)
        DISPATCH_LGRF_PAGED(2, 8,  64,  128)
        DISPATCH_LGRF_PAGED(2, 8,  128, 256)
        DISPATCH_LGRF_PAGED(2, 8,  256, 512)
        DISPATCH_LGRF_PAGED(2, 8,  512, 1024)
        DISPATCH_LGRF_PAGED(2, 16, 64,  128)
        DISPATCH_LGRF_PAGED(2, 16, 128, 256)
        DISPATCH_LGRF_PAGED(2, 16, 256, 512)
        DISPATCH_LGRF_PAGED(2, 16, 512, 1024)

        // === QLEN=3, Q_AXIS=24 === No-SLM
        DISPATCH_LGRF_PAGED(3, 1,  128, 128)
        DISPATCH_LGRF_PAGED(3, 1,  256, 256)
        DISPATCH_LGRF_PAGED(3, 1,  512, 512)
        DISPATCH_LGRF_PAGED(3, 1,  1024, 1024)
        DISPATCH_LGRF_PAGED(3, 2,  128, 128)
        DISPATCH_LGRF_PAGED(3, 2,  256, 256)
        DISPATCH_LGRF_PAGED(3, 2,  512, 512)
        DISPATCH_LGRF_PAGED(3, 2,  1024, 1024)
        DISPATCH_LGRF_PAGED(3, 3,  128, 128)
        DISPATCH_LGRF_PAGED(3, 3,  256, 256)
        DISPATCH_LGRF_PAGED(3, 3,  512, 512)
        DISPATCH_LGRF_PAGED(3, 3,  1024, 1024)
        DISPATCH_LGRF_PAGED(3, 4,  128, 128)
        DISPATCH_LGRF_PAGED(3, 4,  256, 256)
        DISPATCH_LGRF_PAGED(3, 4,  512, 512)
        DISPATCH_LGRF_PAGED(3, 4,  1024, 1024)
        DISPATCH_LGRF_PAGED(3, 6,  128, 128)
        DISPATCH_LGRF_PAGED(3, 6,  256, 256)
        DISPATCH_LGRF_PAGED(3, 6,  512, 512)
        DISPATCH_LGRF_PAGED(3, 6,  1024, 1024)
        DISPATCH_LGRF_PAGED(3, 8,  128, 128)
        DISPATCH_LGRF_PAGED(3, 8,  256, 256)
        DISPATCH_LGRF_PAGED(3, 8,  512, 512)
        DISPATCH_LGRF_PAGED(3, 8,  1024, 1024)
        DISPATCH_LGRF_PAGED(3, 12, 128, 128)
        DISPATCH_LGRF_PAGED(3, 12, 256, 256)
        DISPATCH_LGRF_PAGED(3, 12, 512, 512)
        DISPATCH_LGRF_PAGED(3, 12, 1024, 1024)

        // === QLEN=4, Q_AXIS=32 === No-SLM
        DISPATCH_LGRF_PAGED(4, 1,  128, 128)
        DISPATCH_LGRF_PAGED(4, 1,  256, 256)
        DISPATCH_LGRF_PAGED(4, 1,  512, 512)
        DISPATCH_LGRF_PAGED(4, 1,  1024, 1024)
        DISPATCH_LGRF_PAGED(4, 2,  128, 128)
        DISPATCH_LGRF_PAGED(4, 2,  256, 256)
        DISPATCH_LGRF_PAGED(4, 2,  512, 512)
        DISPATCH_LGRF_PAGED(4, 2,  1024, 1024)
        DISPATCH_LGRF_PAGED(4, 4,  128, 128)
        DISPATCH_LGRF_PAGED(4, 4,  256, 256)
        DISPATCH_LGRF_PAGED(4, 4,  512, 512)
        DISPATCH_LGRF_PAGED(4, 4,  1024, 1024)
        DISPATCH_LGRF_PAGED(4, 8,  128, 128)
        DISPATCH_LGRF_PAGED(4, 8,  256, 256)
        DISPATCH_LGRF_PAGED(4, 8,  512, 512)
        DISPATCH_LGRF_PAGED(4, 8,  1024, 1024)
        DISPATCH_LGRF_PAGED(4, 16, 128, 128)
        DISPATCH_LGRF_PAGED(4, 16, 256, 256)
        DISPATCH_LGRF_PAGED(4, 16, 512, 512)
        DISPATCH_LGRF_PAGED(4, 16, 1024, 1024)

        // === cs=2048 — long-context (≥64K) production hot shapes ===
        // qhpt mapping: seq_q=1→qhpt=2 (AR), seq_q=2→qhpt=4, seq_q=3→qhpt=6,
        // seq_q=4→qhpt=4. Only sp_blk == cs (no SLM-reduce); cs/2 SLM-on
        // variants intentionally skipped per the new dispatcher policy
        // (TQ-fused step 2 cooperative dequant runs on no-SLM only, so the
        // bf16 baseline must mirror to keep apples-to-apples).
        DISPATCH_LGRF_PAGED(1, 2,  2048, 2048)
        DISPATCH_LGRF_PAGED(2, 4,  2048, 2048)
        DISPATCH_LGRF_PAGED(3, 6,  2048, 2048)
        DISPATCH_LGRF_PAGED(4, 4,  2048, 2048)

        // ------------------------------------------------------------------
        // === HD=512 ladder (Gemma 4 FA layers) — QLEN=1 (plain AR) only ===
        //
        // Per-thread live state at HD=512:
        //   simd<float, qhpt*HD>  qIn        = qhpt * 2 KB
        //   simd<float, qhpt*HD>  out_acc    = qhpt * 2 KB
        // Plus accumulators (max/sum/correction) ≈ qhpt * 256 B.
        // Total ≈ qhpt * 4.5 KB.
        // doubleGRF (256 GRF × 64 B = 16 KB usable) → safe ceiling
        // qhpt = 4 (~18 KB live, slight spill OK), qhpt = 8 = 36 KB →
        // guaranteed dead. Restrict to qhpt ∈ {1, 2, 4}.
        //
        // SLM-reduce (SPB != CS) variants pruned at HD=512: slm_out =
        // axis_groups × QLEN × qhpt × HD × 4. At qhpt=4/HD=512/axis_groups=2
        // = 16 KB per layout — workable, but the no-SLM (SPB == CS) path
        // is simpler to validate first. Add SLM-reduce variants later if
        // measurement shows benefit.
        //
        // CS ladder mirrors Qwen's HD=256 production hot shapes per the
        // attention.rs:1179-1183 dispatch table:
        //   attend_len ≤ 4096  → cs=128
        //   attend_len ≤ 8192  → cs=256
        //   attend_len ≤ 24000 → cs=512
        //   attend_len ≤ 48000 → cs=1024
        //   else               → cs=2048
        // qhpt = 2 mirrors Qwen AR qhpt mapping (seq_q=1 → qhpt=2). ------
        DISPATCH_LGRF_PAGED_HD(512, 1, 1,  128, 128)
        DISPATCH_LGRF_PAGED_HD(512, 1, 1,  256, 256)
        DISPATCH_LGRF_PAGED_HD(512, 1, 1,  512, 512)
        DISPATCH_LGRF_PAGED_HD(512, 1, 1,  1024, 1024)
        DISPATCH_LGRF_PAGED_HD(512, 1, 1,  2048, 2048)
        DISPATCH_LGRF_PAGED_HD(512, 1, 2,  128, 128)
        DISPATCH_LGRF_PAGED_HD(512, 1, 2,  256, 256)
        DISPATCH_LGRF_PAGED_HD(512, 1, 2,  512, 512)
        DISPATCH_LGRF_PAGED_HD(512, 1, 2,  1024, 1024)
        DISPATCH_LGRF_PAGED_HD(512, 1, 2,  2048, 2048)
        DISPATCH_LGRF_PAGED_HD(512, 1, 4,  128, 128)
        DISPATCH_LGRF_PAGED_HD(512, 1, 4,  256, 256)
        DISPATCH_LGRF_PAGED_HD(512, 1, 4,  512, 512)
        DISPATCH_LGRF_PAGED_HD(512, 1, 4,  1024, 1024)
        DISPATCH_LGRF_PAGED_HD(512, 1, 4,  2048, 2048)

        // === HD=512 ladder — QLEN=2..4 (Gemma 4 FA MTP verify, #668) ===
        // Q_AXIS = QLEN * (16/2) = QLEN*8 (16/24/32). qhpt must divide Q_AXIS
        // (line 85 static_assert) AND stay ≤ 4 to fit doubleGRF at HD=512
        // (live ≈ 2 × qhpt × 512 × 4 = qhpt × 4 KB). qhpt=2 (the Qwen AR
        // analogue) divides all of {16,24,32}; qhpt=4 divides {16,32} (QLEN
        // 2 and 4). The Rust caller (fa_decode_sdp_with_paging) picks qhpt=2
        // for QLEN=3 (24 not divisible by 4) and qhpt=4 otherwise — but list
        // qhpt={1,2,4} so the dispatch table can serve any caller choice.
        // No-SLM only (SPB == CS); same CS ladder as the QLEN=1 block.
        DISPATCH_LGRF_PAGED_HD(512, 2, 2,  128, 128)
        DISPATCH_LGRF_PAGED_HD(512, 2, 2,  256, 256)
        DISPATCH_LGRF_PAGED_HD(512, 2, 2,  512, 512)
        DISPATCH_LGRF_PAGED_HD(512, 2, 2,  1024, 1024)
        DISPATCH_LGRF_PAGED_HD(512, 2, 2,  2048, 2048)
        DISPATCH_LGRF_PAGED_HD(512, 2, 4,  128, 128)
        DISPATCH_LGRF_PAGED_HD(512, 2, 4,  256, 256)
        DISPATCH_LGRF_PAGED_HD(512, 2, 4,  512, 512)
        DISPATCH_LGRF_PAGED_HD(512, 2, 4,  1024, 1024)
        DISPATCH_LGRF_PAGED_HD(512, 2, 4,  2048, 2048)
        DISPATCH_LGRF_PAGED_HD(512, 3, 2,  128, 128)
        DISPATCH_LGRF_PAGED_HD(512, 3, 2,  256, 256)
        DISPATCH_LGRF_PAGED_HD(512, 3, 2,  512, 512)
        DISPATCH_LGRF_PAGED_HD(512, 3, 2,  1024, 1024)
        DISPATCH_LGRF_PAGED_HD(512, 3, 2,  2048, 2048)
        DISPATCH_LGRF_PAGED_HD(512, 3, 3,  128, 128)
        DISPATCH_LGRF_PAGED_HD(512, 3, 3,  256, 256)
        DISPATCH_LGRF_PAGED_HD(512, 3, 3,  512, 512)
        DISPATCH_LGRF_PAGED_HD(512, 3, 3,  1024, 1024)
        DISPATCH_LGRF_PAGED_HD(512, 3, 3,  2048, 2048)
        DISPATCH_LGRF_PAGED_HD(512, 4, 2,  128, 128)
        DISPATCH_LGRF_PAGED_HD(512, 4, 2,  256, 256)
        DISPATCH_LGRF_PAGED_HD(512, 4, 2,  512, 512)
        DISPATCH_LGRF_PAGED_HD(512, 4, 2,  1024, 1024)
        DISPATCH_LGRF_PAGED_HD(512, 4, 2,  2048, 2048)
        DISPATCH_LGRF_PAGED_HD(512, 4, 4,  128, 128)
        DISPATCH_LGRF_PAGED_HD(512, 4, 4,  256, 256)
        DISPATCH_LGRF_PAGED_HD(512, 4, 4,  512, 512)
        DISPATCH_LGRF_PAGED_HD(512, 4, 4,  1024, 1024)
        DISPATCH_LGRF_PAGED_HD(512, 4, 4,  2048, 2048)

        // ------------------------------------------------------------------
        // === HD=128 NKV=2 ladder (MiniCPM5 FA, 16 Q / 2 KV) — QLEN=1 only ===
        // Q_AXIS = 1 * (16/2) = 8; qhpt=2 divides it (static_assert above) and
        // mirrors the HD=256 AR mapping (4 axis groups per kv head).
        // Per-thread live state: qIn + output = 2 * 2 * 128 * 4 B = 2 KB,
        // kIn + vIn = 1 KB: a quarter of the HD=256 qhpt=2 row, far under
        // the doubleGRF ceiling. No-SLM only (SPB == CS): reduce_slots == 0,
        // slm_total == 16 B, the barrier branch is compile-time dead, so these
        // rows add no cross-thread SLM race surface. CS ladder = the Rust
        // `v2_lgrf_decode_cs` buckets; 64 * 2048 = 131072 = the model's
        // context_length, so cs=4096 is not needed.
        // ------------------------------------------------------------------
        // --- ko round 3 (S1 perf, kernel_optimizer cpm5_2b_p03_sdp_decode_r3):
        // 16/2/128 QLEN=1 cs=2048 (attend_len 24001..131072, ctx-128K decode)
        // takes the token-blocked submit_mq_fast_phase1 with ONE thread owning
        // all 8 q heads of a kv head (QHPT=8) and an NSPLIT=4 intra-chunk KV
        // split (skip-self fixed-order SLM reduce, deterministic, no atomics),
        // TB=8, PF=false, PIPE=0. Same part_* layout, so the split phase2 below
        // is untouched. 0.887 -> 0.269 ms on the B65 ULT (3.29x, max_rel_err
        // 3.6e-6). Gate: FA only (window_len <= 0 / chunk_base == 0), page_size
        // % 8 == 0 (TB=8 block never straddles a page). Other chunk sizes keep
        // the qhpt=2 rows below, byte-unchanged.
        if (rc == 1 && n_q_heads == 16 && n_kv_heads == 2 && head_dim == 128
            && seq_q == 1 && q_head_per_t == 2 && chunk_size == 2048 && sp_blk_size == 2048
            && window_len <= 0 && chunk_base == 0 && (page_size % 8) == 0) {
            rc = submit_mq_fast_phase1<128, 16, 2, 1, 8, 4, 2048, 8, false, 0>(
                queue, q, kv_pool_k, kv_pool_v, block_table, page_size,
                part_out, part_max, part_lse, attend_len, chunk_num, scale);
        }
        // --- WP-R5-S1 (S1 perf r5): 16/2/128 QLEN=1 cs=128 (attend_len <= 4096,
        // the whole decode range of MiniCPM5-2B at ctx 1024) extends the
        // existing fast phase-1 template (a new instantiation, NOT a new
        // kernel) instead of the thread-starved submit_multiq_v2_lgrf_phase1
        // (QHPT=2, WG of 4 threads, 42.0 us at attend 1140 on B65). QHPT=4
        // (AG=2 axis groups, 4 q heads per thread), NSPLIT=8 intra-chunk token
        // splits (WG = 8 x 2 = 16 threads, skip-self fixed-order SLM reduce,
        // deterministic, no atomics), TB=4, PF=false, PIPE=0: E1 us_cold
        // 7.57 / 7.51 / 12.66 us at attend 1024 / 1140 / 4096
        // (experiments/r5-E-e1_sdp.log), the best single no-Rust-change
        // variant over the whole cs=128 range. Alternatives measured there:
        // q2_s4_tb8 9.3 / 9.3 / 16.1, q2_s8_tb8 6.9 / 6.9 / 17.6, the plan's
        // q8_s4_tb8 65.9 us. REORDER numerics (not bit-equal to the old
        // kernel, maxabs 1.6e-9..2.8e-9; gated by a CPU f32 oracle ULT).
        // Same part_* layout and phase 2 as the row above. Gate identical to
        // the cs=2048 row: FA only, page_size % 8 == 0 (a TB=4 block never
        // straddles a page). Other cs (>= 256) keep the rows below, byte-
        // unchanged; seq_q > 1 at 16/2/128 is declined at the entry.
        if (rc == 1 && n_q_heads == 16 && n_kv_heads == 2 && head_dim == 128
            && seq_q == 1 && q_head_per_t == 2 && chunk_size == 128 && sp_blk_size == 128
            && window_len <= 0 && chunk_base == 0 && (page_size % 8) == 0) {
            static const int fast_dispatch_logged = (std::fprintf(stderr,
                "FAST_DISPATCH sdp_decode_16_2_128 cfg=q4_s8_tb4_cs128\n"), 1);
            (void)fast_dispatch_logged;
            rc = submit_mq_fast_phase1<128, 16, 2, 1, 4, 8, 128, 4, false, 0>(
                queue, q, kv_pool_k, kv_pool_v, block_table, page_size,
                part_out, part_max, part_lse, attend_len, chunk_num, scale);
        }
        // --- ko round r7 (S1 perf, kernel_optimizer cpm5_2b_sdp_decode_cs256_r7):
        // 16/2/128 QLEN=1 cs=256 (attend_len 4097..8192, MiniCPM5-2B decode_8k)
        // takes the same fast phase-1 template (a new instantiation, NOT a new
        // kernel) instead of the thread-starved submit_multiq_v2_lgrf_phase1
        // qhpt=2 row (82 us/call at attend ~8000 on B65). QHPT=4 (AG=2 axis
        // groups), NSPLIT=4 intra-chunk token splits (WG = 4 x 2 = 8 threads,
        // skip-self fixed-order SLM reduce, deterministic, no atomics), TB=8,
        // PF=false, PIPE=0, doubleGRF (this LGRF DLL; 0 spill). ko ULT on B65:
        // 0.105 -> 0.0255 ms at attend 7995 (4.12x, max_rel_err 3.6e-6 vs a
        // CPU f64 oracle); a4097 0.0994 -> 0.0186 ms, a8192 0.1079 -> 0.0260 ms.
        // Same part_* layout and phase 2 as the rows above. Gate identical to
        // the cs=128 / cs=2048 rows: FA only, page_size % 8 == 0 (a TB=8 block
        // never straddles a page). Other cs keep the rows below, byte-unchanged.
        if (rc == 1 && n_q_heads == 16 && n_kv_heads == 2 && head_dim == 128
            && seq_q == 1 && q_head_per_t == 2 && chunk_size == 256 && sp_blk_size == 256
            && window_len <= 0 && chunk_base == 0 && (page_size % 8) == 0) {
            static const int fast_dispatch_logged_cs256 = (std::fprintf(stderr,
                "FAST_DISPATCH sdp_decode_16_2_128 cfg=q4_s4_tb8_cs256\n"), 1);
            (void)fast_dispatch_logged_cs256;
            rc = submit_mq_fast_phase1<128, 16, 2, 1, 4, 4, 256, 8, false, 0>(
                queue, q, kv_pool_k, kv_pool_v, block_table, page_size,
                part_out, part_max, part_lse, attend_len, chunk_num, scale);
        }
        DISPATCH_LGRF_PAGED_HD(128, 1, 2,  128, 128)
        DISPATCH_LGRF_PAGED_HD(128, 1, 2,  256, 256)
        DISPATCH_LGRF_PAGED_HD(128, 1, 2,  512, 512)
        DISPATCH_LGRF_PAGED_HD(128, 1, 2,  1024, 1024)
        DISPATCH_LGRF_PAGED_HD(128, 1, 2,  2048, 2048)

        // ------------------------------------------------------------------
        // === HD=256 NKV=8 ladder (Gemma 4 SWA layers) — QLEN=1 only ===
        //
        // Q_AXIS = QLEN_T * (HEADQ_T / HEADKV_T) = 1 * (16/8) = 2.
        // Valid qhpt (must divide Q_AXIS, line 85 static_assert): {1, 2}.
        //
        // Per-thread live state at HD=256 (well below the doubleGRF ~16 KB
        // ceiling for either qhpt):
        //   qhpt=1: ~3 KB live   (qIn + output + kIn/vIn + accumulators)
        //   qhpt=2: ~5 KB live
        //
        // qhpt=2 is the analogue of Qwen's hot-path AR pattern (single
        // axis_group per kv_head — 1 thread covers both Q axes for a kv
        // head). qhpt=1 splits to 2 axis_groups × 8 kv_heads = 16 WGs along
        // axis (axis_groups_per_g=2), useful when the work-group per kv-head
        // is bandwidth-bound and benefits from more parallel threads. Keep
        // both for the dispatch table to choose from at runtime.
        //
        // CS ladder mirrors the HD=256 NKV=2 hot shapes:
        //   attend_len ≤ 4096  → cs=128
        //   attend_len ≤ 8192  → cs=256
        //   attend_len ≤ 24000 → cs=512
        //   attend_len ≤ 48000 → cs=1024
        //   else               → cs=2048
        // No-SLM only (SPB == CS); SLM-reduce variants pruned (Q_AXIS=2 makes
        // the SLM path's axis_groups × reduce_slots × qhpt × HD footprint
        // tiny but the no-SLM path is faster at this Q_AXIS).
        // SWA window mask is the same per-axis logic at cpp:297-324; window
        // _len > 0 enables the band lower bound `history + qi - window_len + 1`.
        // ------------------------------------------------------------------
        DISPATCH_LGRF_PAGED_HD_NKV(256, 8, 1, 1,  128, 128)
        DISPATCH_LGRF_PAGED_HD_NKV(256, 8, 1, 1,  256, 256)
        DISPATCH_LGRF_PAGED_HD_NKV(256, 8, 1, 1,  512, 512)
        DISPATCH_LGRF_PAGED_HD_NKV(256, 8, 1, 1,  1024, 1024)
        DISPATCH_LGRF_PAGED_HD_NKV(256, 8, 1, 1,  2048, 2048)
        DISPATCH_LGRF_PAGED_HD_NKV(256, 8, 1, 2,  128, 128)
        DISPATCH_LGRF_PAGED_HD_NKV(256, 8, 1, 2,  256, 256)
        DISPATCH_LGRF_PAGED_HD_NKV(256, 8, 1, 2,  512, 512)
        DISPATCH_LGRF_PAGED_HD_NKV(256, 8, 1, 2,  1024, 1024)
        DISPATCH_LGRF_PAGED_HD_NKV(256, 8, 1, 2,  2048, 2048)

        // === HD=256 NKV=8 ladder — QLEN=2..4 (Gemma 4 SWA MTP verify, #668) ===
        // Q_AXIS = QLEN * (16/8) = QLEN*2 (4/6/8). qhpt must divide Q_AXIS
        // (line 85 static_assert). Live state is tiny at HD=256 (≈ qhpt × 1.5
        // KB), well under the doubleGRF ceiling for any of these qhpt. The SWA
        // band mask is the SAME per-axis logic at cpp:297-324 (window_len > 0
        // enables the band lower bound). The Rust caller picks qhpt=2 (the
        // Qwen AR analogue, 1 thread per Q axis); qhpt=Q_AXIS is also listed
        // (whole-axis-per-thread). No-SLM only (SPB == CS).
        DISPATCH_LGRF_PAGED_HD_NKV(256, 8, 2, 2,  128, 128)
        DISPATCH_LGRF_PAGED_HD_NKV(256, 8, 2, 2,  256, 256)
        DISPATCH_LGRF_PAGED_HD_NKV(256, 8, 2, 2,  512, 512)
        DISPATCH_LGRF_PAGED_HD_NKV(256, 8, 2, 2,  1024, 1024)
        DISPATCH_LGRF_PAGED_HD_NKV(256, 8, 2, 2,  2048, 2048)
        DISPATCH_LGRF_PAGED_HD_NKV(256, 8, 2, 4,  128, 128)
        DISPATCH_LGRF_PAGED_HD_NKV(256, 8, 2, 4,  256, 256)
        DISPATCH_LGRF_PAGED_HD_NKV(256, 8, 2, 4,  512, 512)
        DISPATCH_LGRF_PAGED_HD_NKV(256, 8, 2, 4,  1024, 1024)
        DISPATCH_LGRF_PAGED_HD_NKV(256, 8, 2, 4,  2048, 2048)
        DISPATCH_LGRF_PAGED_HD_NKV(256, 8, 3, 2,  128, 128)
        DISPATCH_LGRF_PAGED_HD_NKV(256, 8, 3, 2,  256, 256)
        DISPATCH_LGRF_PAGED_HD_NKV(256, 8, 3, 2,  512, 512)
        DISPATCH_LGRF_PAGED_HD_NKV(256, 8, 3, 2,  1024, 1024)
        DISPATCH_LGRF_PAGED_HD_NKV(256, 8, 3, 2,  2048, 2048)
        DISPATCH_LGRF_PAGED_HD_NKV(256, 8, 3, 6,  128, 128)
        DISPATCH_LGRF_PAGED_HD_NKV(256, 8, 3, 6,  256, 256)
        DISPATCH_LGRF_PAGED_HD_NKV(256, 8, 3, 6,  512, 512)
        DISPATCH_LGRF_PAGED_HD_NKV(256, 8, 3, 6,  1024, 1024)
        DISPATCH_LGRF_PAGED_HD_NKV(256, 8, 3, 6,  2048, 2048)
        DISPATCH_LGRF_PAGED_HD_NKV(256, 8, 4, 2,  128, 128)
        DISPATCH_LGRF_PAGED_HD_NKV(256, 8, 4, 2,  256, 256)
        DISPATCH_LGRF_PAGED_HD_NKV(256, 8, 4, 2,  512, 512)
        DISPATCH_LGRF_PAGED_HD_NKV(256, 8, 4, 2,  1024, 1024)
        DISPATCH_LGRF_PAGED_HD_NKV(256, 8, 4, 2,  2048, 2048)
        DISPATCH_LGRF_PAGED_HD_NKV(256, 8, 4, 8,  128, 128)
        DISPATCH_LGRF_PAGED_HD_NKV(256, 8, 4, 8,  256, 256)
        DISPATCH_LGRF_PAGED_HD_NKV(256, 8, 4, 8,  512, 512)
        DISPATCH_LGRF_PAGED_HD_NKV(256, 8, 4, 8,  1024, 1024)
        DISPATCH_LGRF_PAGED_HD_NKV(256, 8, 4, 8,  2048, 2048)

        // ------------------------------------------------------------------
        // === HD=256 NKV=4 HEADQ=24 ladder (Qwen3.8-27B FA) — QLEN=1..4 ===
        // GQA ratio = 24/4 = 6. Q_AXIS = QLEN * 6 → 6/12/18/24.
        // qhpt mirrors the incumbent HD=256 mapping {1->2, 2->4, 3->6, 4->4};
        // each divides its Q_AXIS (2|6, 4|12, 6|18, 4|24), satisfying the
        // static_assert at cpp:86. Live state <= qhpt*2KB + 2KB <= 14 KB, under
        // the doubleGRF 16 KB ceiling (every qhpt here already ships at HD=256).
        // No-SLM only (SPB == CS) — matches the HD=512 and NKV=8 ladders and
        // keeps the SLM-reduce path compile-time dead (zero race surface).
        // window_len is always 0 for this model (causal-only, no SWA layers).
        // ------------------------------------------------------------------
        DISPATCH_LGRF_PAGED_HQ_HD_NKV(24, 256, 4, 1, 2,  128,  128)
        DISPATCH_LGRF_PAGED_HQ_HD_NKV(24, 256, 4, 1, 2,  256,  256)
        DISPATCH_LGRF_PAGED_HQ_HD_NKV(24, 256, 4, 1, 2,  512,  512)
        DISPATCH_LGRF_PAGED_HQ_HD_NKV(24, 256, 4, 1, 2,  1024, 1024)
        DISPATCH_LGRF_PAGED_HQ_HD_NKV(24, 256, 4, 1, 2,  2048, 2048)
        DISPATCH_LGRF_PAGED_HQ_HD_NKV(24, 256, 4, 2, 4,  128,  128)
        DISPATCH_LGRF_PAGED_HQ_HD_NKV(24, 256, 4, 2, 4,  256,  256)
        DISPATCH_LGRF_PAGED_HQ_HD_NKV(24, 256, 4, 2, 4,  512,  512)
        DISPATCH_LGRF_PAGED_HQ_HD_NKV(24, 256, 4, 2, 4,  1024, 1024)
        DISPATCH_LGRF_PAGED_HQ_HD_NKV(24, 256, 4, 2, 4,  2048, 2048)
        DISPATCH_LGRF_PAGED_HQ_HD_NKV(24, 256, 4, 3, 6,  128,  128)
        DISPATCH_LGRF_PAGED_HQ_HD_NKV(24, 256, 4, 3, 6,  256,  256)
        DISPATCH_LGRF_PAGED_HQ_HD_NKV(24, 256, 4, 3, 6,  512,  512)
        DISPATCH_LGRF_PAGED_HQ_HD_NKV(24, 256, 4, 3, 6,  1024, 1024)
        DISPATCH_LGRF_PAGED_HQ_HD_NKV(24, 256, 4, 3, 6,  2048, 2048)
        DISPATCH_LGRF_PAGED_HQ_HD_NKV(24, 256, 4, 4, 4,  128,  128)
        DISPATCH_LGRF_PAGED_HQ_HD_NKV(24, 256, 4, 4, 4,  256,  256)
        DISPATCH_LGRF_PAGED_HQ_HD_NKV(24, 256, 4, 4, 4,  512,  512)
        DISPATCH_LGRF_PAGED_HQ_HD_NKV(24, 256, 4, 4, 4,  1024, 1024)
        DISPATCH_LGRF_PAGED_HQ_HD_NKV(24, 256, 4, 4, 4,  2048, 2048)

        // === HD=256 NKV=4 HEADQ=24, cs=4096 — 131072 < attend_len <= 262144 ===
        // #1359. The ladder's old top tier (cs=2048) × the `chunk_num <= 64`
        // launch guard below capped attend_len at 64*2048 = 131072; past that
        // Tier 0/2 declined and (for GQA-6) nothing else could serve the call.
        // Doubling the top chunk size to 4096 doubles the reachable ceiling to
        // 64*4096 = 262144 WITHOUT touching the chunk_num guard — see the guard
        // comment at the top of this function for why the guard, not the chunk
        // size, is the buffer-capacity-bound quantity.
        //
        // Why cs=4096 costs nothing extra in registers or SLM (re-validated
        // rather than assumed — the guard threshold is only still correct at a
        // doubled chunk size if the per-thread cost is chunk-size-INVARIANT):
        //   * Registers: per-thread live state is qIn + output
        //     (2 × QHPT × HD × 4 B) plus kIn/vIn (2 × HD × 4 B) plus O(QHPT)
        //     scalars — see the declarations at cpp:163-182 and cpp:267-268.
        //     Not one of those is a function of SP_BLK_SIZE/CHUNK_SIZE_T: the
        //     token sweep at cpp:265 is a SCALAR `for (t < valid_t)` loop that
        //     re-uses the same kIn/vIn registers every iteration. At the worst
        //     qhpt here (6) that is 6×1KB×2 + 2KB ≈ 14 KB, identical to the
        //     cs=2048 row directly above and under the doubleGRF 16 KB ceiling.
        //   * The paged block_table walk is a rolling 2-entry register window
        //     (cpp:240-243), explicitly designed to stay constant "regardless
        //     of SP_BLK_SIZE / page_size ratio" (cpp:238-239) — the reason a
        //     larger SP_BLK does not reintroduce the spill that a
        //     MAX_PAGES_PER_BLK array would.
        //   * SLM: these are SPB == CS rows, so sp_blk_num_per_t == 1 →
        //     reduce_slots == 0 → slm_total == 16 B (cpp:117-127). The
        //     SLM-reduce path is compile-time dead, so cs=4096 adds ZERO new
        //     cross-thread SLM race surface.
        //   * Occupancy: threads = chunk_num × HEADKV × axis_groups, which
        //     depends on chunk_num, NOT on cs. At the top of each tier
        //     chunk_num is 64 either way, so the 262144-at-cs-4096 launch has
        //     exactly the same thread count as today's 131072-at-cs-2048
        //     launch (64 × 4 × 3 = 768 threads at QLEN=1/qhpt=2); each thread
        //     just sweeps 2× the tokens. Total work is unchanged — this tier
        //     trades per-WG latency for reach, it is not an occupancy cliff
        //     relative to the tier it extends.
        // qhpt mapping and Q_AXIS divisibility are unchanged from the cs=2048
        // rows above ({1->2, 2->4, 3->6, 4->4} divide {6,12,18,24}).
        DISPATCH_LGRF_PAGED_HQ_HD_NKV(24, 256, 4, 1, 2,  4096, 4096)
        DISPATCH_LGRF_PAGED_HQ_HD_NKV(24, 256, 4, 2, 4,  4096, 4096)
        DISPATCH_LGRF_PAGED_HQ_HD_NKV(24, 256, 4, 3, 6,  4096, 4096)
        DISPATCH_LGRF_PAGED_HQ_HD_NKV(24, 256, 4, 4, 4,  4096, 4096)

        // === MiniCPM5 FA fast path (32/2/128, causal, paged) — QLEN=1..4 ===
        // submit_mq_fast_phase1: token-blocked phase1, QHPT=8, with the skip-self
        // SLM reduce across the NSPLIT token splits of a chunk. Tiling by chunk
        // size: cs=128 (attend_len <= 4096) keeps NSPLIT=4 / TB=8 (NSPLIT=2/TB=4
        // there measured +29% slower: too few WGs at short context); cs>=256
        // uses MQ_NSPLIT / MQ_TB (2 / 4, kernel_optimizer node 1, 1.145x at
        // L=8192 cs=256). Same part_* layout, so phase2 is unchanged. The
        // per-thread work split depends only on CS (it ignores the host's
        // q_head_per_t / sp_blk_size) and never on seq_q, so the seq_q=M row i
        // stays bit-identical to the seq_q=1 call (parity gate 2). Gate: FA only
        // (window_len <= 0, so chunk_base == 0), page_size % 8 == 0 (a TB<=8
        // token block never straddles a page). Anything else falls through to
        // the ladder below.
        const bool minicpm5_fast = n_q_heads == 32 && n_kv_heads == 2 && head_dim == 128
            && window_len <= 0 && chunk_base == 0 && (page_size % 8) == 0;
        #define DISPATCH_MINICPM5_FAST(QLEN, CS)                                        \
            if (rc == 1 && minicpm5_fast && seq_q == (QLEN) && chunk_size == (CS)) {   \
                rc = submit_mq_fast_phase1<128, 32, 2, (QLEN), 8,                      \
                    ((CS) == 128 ? 4 : MQ_NSPLIT), (CS),                                \
                    ((CS) == 128 ? 8 : MQ_TB), false, MQ_PIPE>(                         \
                    queue, q, kv_pool_k, kv_pool_v, block_table, page_size,             \
                    part_out, part_max, part_lse, attend_len, chunk_num, scale);        \
            }
        #define DISPATCH_MINICPM5_FAST_CS(QLEN)                                         \
            DISPATCH_MINICPM5_FAST(QLEN, 128)  DISPATCH_MINICPM5_FAST(QLEN, 256)       \
            DISPATCH_MINICPM5_FAST(QLEN, 512)  DISPATCH_MINICPM5_FAST(QLEN, 1024)      \
            DISPATCH_MINICPM5_FAST(QLEN, 2048) DISPATCH_MINICPM5_FAST(QLEN, 4096)
        DISPATCH_MINICPM5_FAST_CS(1)
        DISPATCH_MINICPM5_FAST_CS(2)
        DISPATCH_MINICPM5_FAST_CS(3)
        DISPATCH_MINICPM5_FAST_CS(4)
        #undef DISPATCH_MINICPM5_FAST_CS
        #undef DISPATCH_MINICPM5_FAST

        // === HD=128 NKV=2 HEADQ=32 ladder (MiniCPM5 FA) — QLEN=1..4 ===
        // Fallback for shapes the fast path above does not take (SWA, odd page).
        // GQA ratio = 32/2 = 16. Q_AXIS = QLEN * 16 → 16/32/48/64.
        // qhpt mirrors the incumbent mapping {1->2, 2->4, 3->6, 4->4}; each
        // divides its Q_AXIS (static_assert at cpp:86) → axis_groups 8/8/8/16.
        // Live state = 2 × qhpt × 128 × 4 B + 1 KB ≤ 7 KB (half of HD=256).
        // No-SLM only (SPB == CS): SLM-reduce path compile-time dead, zero
        // cross-thread race surface. cs ladder tops at 4096 (64 × 4096 =
        // 262144, the minicpm5 V07 long-context target) exactly like the GQA-6
        // rows above; part_* capacity per chunk = 32 × 128 = 16 × 256 floats,
        // identical to the Qwen 3.6 shape, so the chunk_num<=64 guard holds.
        DISPATCH_LGRF_PAGED_HQ_HD_NKV(32, 128, 2, 1, 2,  128,  128)
        DISPATCH_LGRF_PAGED_HQ_HD_NKV(32, 128, 2, 1, 2,  256,  256)
        DISPATCH_LGRF_PAGED_HQ_HD_NKV(32, 128, 2, 1, 2,  512,  512)
        DISPATCH_LGRF_PAGED_HQ_HD_NKV(32, 128, 2, 1, 2,  1024, 1024)
        DISPATCH_LGRF_PAGED_HQ_HD_NKV(32, 128, 2, 1, 2,  2048, 2048)
        DISPATCH_LGRF_PAGED_HQ_HD_NKV(32, 128, 2, 1, 2,  4096, 4096)
        DISPATCH_LGRF_PAGED_HQ_HD_NKV(32, 128, 2, 2, 4,  128,  128)
        DISPATCH_LGRF_PAGED_HQ_HD_NKV(32, 128, 2, 2, 4,  256,  256)
        DISPATCH_LGRF_PAGED_HQ_HD_NKV(32, 128, 2, 2, 4,  512,  512)
        DISPATCH_LGRF_PAGED_HQ_HD_NKV(32, 128, 2, 2, 4,  1024, 1024)
        DISPATCH_LGRF_PAGED_HQ_HD_NKV(32, 128, 2, 2, 4,  2048, 2048)
        DISPATCH_LGRF_PAGED_HQ_HD_NKV(32, 128, 2, 2, 4,  4096, 4096)
        DISPATCH_LGRF_PAGED_HQ_HD_NKV(32, 128, 2, 3, 6,  128,  128)
        DISPATCH_LGRF_PAGED_HQ_HD_NKV(32, 128, 2, 3, 6,  256,  256)
        DISPATCH_LGRF_PAGED_HQ_HD_NKV(32, 128, 2, 3, 6,  512,  512)
        DISPATCH_LGRF_PAGED_HQ_HD_NKV(32, 128, 2, 3, 6,  1024, 1024)
        DISPATCH_LGRF_PAGED_HQ_HD_NKV(32, 128, 2, 3, 6,  2048, 2048)
        DISPATCH_LGRF_PAGED_HQ_HD_NKV(32, 128, 2, 3, 6,  4096, 4096)
        DISPATCH_LGRF_PAGED_HQ_HD_NKV(32, 128, 2, 4, 4,  128,  128)
        DISPATCH_LGRF_PAGED_HQ_HD_NKV(32, 128, 2, 4, 4,  256,  256)
        DISPATCH_LGRF_PAGED_HQ_HD_NKV(32, 128, 2, 4, 4,  512,  512)
        DISPATCH_LGRF_PAGED_HQ_HD_NKV(32, 128, 2, 4, 4,  1024, 1024)
        DISPATCH_LGRF_PAGED_HQ_HD_NKV(32, 128, 2, 4, 4,  2048, 2048)
        DISPATCH_LGRF_PAGED_HQ_HD_NKV(32, 128, 2, 4, 4,  4096, 4096)

        #undef DISPATCH_LGRF_PAGED
        #undef DISPATCH_LGRF_PAGED_HD
        #undef DISPATCH_LGRF_PAGED_HD_NKV
        #undef DISPATCH_LGRF_PAGED_HQ_HD_NKV

        if (rc != 0) return rc;

        // Phase2 reduces partial outputs across chunks. The reduction is HD-
        // symbolic so we dispatch on (QLEN, HD). #668: HD=512 now also fires
        // for QLEN=2..4 (Gemma 4 FA MTP verify), so dispatch on (HD, QLEN)
        // rather than assuming HD=512 ⇒ QLEN=1. Phase2 is NKV-independent
        // (part_* layout is keyed by n_q_heads), so the NKV=8 SWA verify
        // reuses the HD=256 QLEN=2..4 instances directly.
        if (head_dim == 512) {
            switch (seq_q) {
                case 1: submit_multiq_phase2_lgrf<1, 512>(queue, part_out, part_max, part_lse, dst, n_q_heads, chunk_num); break;
                case 2: submit_multiq_phase2_lgrf<2, 512>(queue, part_out, part_max, part_lse, dst, n_q_heads, chunk_num); break;
                case 3: submit_multiq_phase2_lgrf<3, 512>(queue, part_out, part_max, part_lse, dst, n_q_heads, chunk_num); break;
                case 4: submit_multiq_phase2_lgrf<4, 512>(queue, part_out, part_max, part_lse, dst, n_q_heads, chunk_num); break;
                default: return 1;
            }
        } else if (head_dim == 128) {  // MiniCPM5 FA (32/2/128)
            // 16/2/128 is served at QLEN=1 only (entry gate declines 16/HD128 at
            // seq_q != 1; a shape without a phase1 row returns before phase2).
            // Chunk-parallel reducer, NT=8 from the round-7 sweep (B390, full
            // entry phase1+phase2, L=8192 cs=256): serial 95.1 us, NT=4 88.3,
            // NT=8 86.6, NT=16 87.4 per call.
            if (gate != nullptr) {
                switch (seq_q) {
                    case 1: submit_multiq_phase2_split_lgrf<1, 128, 8, true>(queue, part_out, part_max, part_lse, dst, n_q_heads, chunk_num, gate); break;
                    case 2: submit_multiq_phase2_split_lgrf<2, 128, 8, true>(queue, part_out, part_max, part_lse, dst, n_q_heads, chunk_num, gate); break;
                    case 3: submit_multiq_phase2_split_lgrf<3, 128, 8, true>(queue, part_out, part_max, part_lse, dst, n_q_heads, chunk_num, gate); break;
                    case 4: submit_multiq_phase2_split_lgrf<4, 128, 8, true>(queue, part_out, part_max, part_lse, dst, n_q_heads, chunk_num, gate); break;
                    default: return 1;
                }
            } else {
            switch (seq_q) {
                case 1: submit_multiq_phase2_split_lgrf<1, 128, 8>(queue, part_out, part_max, part_lse, dst, n_q_heads, chunk_num); break;
                case 2: submit_multiq_phase2_split_lgrf<2, 128, 8>(queue, part_out, part_max, part_lse, dst, n_q_heads, chunk_num); break;
                case 3: submit_multiq_phase2_split_lgrf<3, 128, 8>(queue, part_out, part_max, part_lse, dst, n_q_heads, chunk_num); break;
                case 4: submit_multiq_phase2_split_lgrf<4, 128, 8>(queue, part_out, part_max, part_lse, dst, n_q_heads, chunk_num); break;
                default: return 1;
            }
            }
        } else if (seq_q == 1) {
            submit_multiq_phase2_lgrf<1, 256>(queue, part_out, part_max, part_lse, dst, n_q_heads, chunk_num);
        } else if (seq_q == 2) {
            submit_multiq_phase2_lgrf<2, 256>(queue, part_out, part_max, part_lse, dst, n_q_heads, chunk_num);
        } else if (seq_q == 3) {
            submit_multiq_phase2_lgrf<3, 256>(queue, part_out, part_max, part_lse, dst, n_q_heads, chunk_num);
        } else if (seq_q == 4) {
            submit_multiq_phase2_lgrf<4, 256>(queue, part_out, part_max, part_lse, dst, n_q_heads, chunk_num);
        } else {
            return 1;
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr,
            "[LAIATH-LGRF] multiq_v2_lgrf_paged error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr,
            "[LAIATH-LGRF] multiq_v2_lgrf_paged error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH-LGRF] multiq_v2_lgrf_paged unknown foreign exception\n");
        return -3;
    }
}

extern "C" LAIATH_LGRF_API
int laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged(
    const float*    q,
    float*          dst,
    float*          part_out,
    float*          part_max,
    float*          part_lse,
    int seq_q, int seq_k,
    int n_q_heads, int n_kv_heads, int head_dim,
    float scale, int pos_start,
    int q_head_per_t, int sp_blk_size, int chunk_size,
    const uint16_t* kv_pool_k,
    const uint16_t* kv_pool_v,
    const int32_t*  block_table,
    int             page_size,
    int             fa_layer_rank,
    int             window_len)
{
    return multiq_v2_lgrf_paged_impl(q, dst, part_out, part_max, part_lse,
        seq_q, seq_k, n_q_heads, n_kv_heads, head_dim, scale, pos_start,
        q_head_per_t, sp_blk_size, chunk_size, kv_pool_k, kv_pool_v,
        block_table, page_size, fa_layer_rank, window_len, nullptr);
}

// WP-DK2KB K6: the paged decode above with the MiniCPM5 attention output gate
// folded into the phase2 store: dst[i] = s * o[i], s = 1/(1+exp(-gate[i])),
// gate laid out like dst ([seq_q][n_q_heads][head_dim] f32). Bit-identical to
// the ungated entry followed by laiath_esimd_sigmoid_mul(gate, dst, dst).
// head_dim 128 only (the split phase2); anything else returns 1 before any
// launch, so the caller falls back to the two-call sequence.
extern "C" LAIATH_LGRF_API
int laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged_gated(
    const float*    q,
    float*          dst,
    float*          part_out,
    float*          part_max,
    float*          part_lse,
    int seq_q, int seq_k,
    int n_q_heads, int n_kv_heads, int head_dim,
    float scale, int pos_start,
    int q_head_per_t, int sp_blk_size, int chunk_size,
    const uint16_t* kv_pool_k,
    const uint16_t* kv_pool_v,
    const int32_t*  block_table,
    int             page_size,
    int             fa_layer_rank,
    int             window_len,
    const float*    gate)
{
    if (head_dim != 128 || gate == nullptr) return 1;
    return multiq_v2_lgrf_paged_impl(q, dst, part_out, part_max, part_lse,
        seq_q, seq_k, n_q_heads, n_kv_heads, head_dim, scale, pos_start,
        q_head_per_t, sp_blk_size, chunk_size, kv_pool_k, kv_pool_v,
        block_table, page_size, fa_layer_rank, window_len, gate);
}

// =============================================================================
// R2R batch-invariance fix: N-session decode-order form of the
// paged v2 LGRF decode SDP, for the batched N-session AR decode.
//
// Contract: ONE phase-1 launch + ONE phase-2 launch for N sessions (seq_q=1
// each); session s's dst row is bit-equal to
// `laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged` called for
// session s alone with seq_q=1, q_head_per_t=QHPT and sp_blk_size=chunk_size=
// cs_arr[s] (the seq=1 decode producer, `fa_decode_sdp_with_paging` Tier 0):
//   * phase 1 is `submit_multiq_v2_lgrf_phase1<HD, HQ, HKV, 1, QHPT, CS, CS,
//     IS_PAGED=true>`'s body token for token on the sp_blk_num_per_t == 1 path
//     (one thread owns one chunk x QHPT axis slots; the token sweep, prefetch,
//     online softmax and part_* store are unchanged; window_len = 0). The
//     chunk size is a per-session runtime value: it only sets the chunk's first
//     token (kvLogicalOffset) and the trip-count clip (valid_t), both integers.
//   * phase 2 is `submit_multiq_phase2_lgrf<1, HD>`'s body with a session axis.
// Added: a session grid axis (group dim 0), per-session q / dst / pool / block
// table / attend_len / cs, and session-partitioned part_* regions
// (part_session_stride slots of (chunk, head) entries, the partition the
// N-session cascade tail uses). Work-groups past a session's own chunk count
// return before any memory access (no barrier on this path). No cross-session
// split (no shared-prefix cascade): every session reads its own block table,
// as the seq=1 decode does.
// =============================================================================
namespace {

template<int HD_T, int HEADQ_T, int HEADKV_T, int Q_HEAD_PER_T>
void submit_v2_lgrf_decode_nsess_phase1(
    sycl::queue& queue,
    const float*    q,                 // [N, HEADQ * HD]
    const uint16_t* const* kv_pool_k_arr,
    const uint16_t* const* kv_pool_v_arr,
    const int32_t*  const* block_table_arr,
    const int32_t*  attend_arr,        // [N]
    const int32_t*  cs_arr,            // [N]
    int             page_size,
    float*          part_out,
    float*          part_max,
    float*          part_lse,
    int             part_session_stride,
    int             n_sessions,
    int             max_chunk_num,
    float           scale)
{
    using namespace sycl::ext::intel::esimd;
    constexpr int QLEN_T = 1;
    static_assert(HEADQ_T % HEADKV_T == 0, "headQ must be multiple of headKv");
    constexpr int q_head_num_per_kv_head = HEADQ_T / HEADKV_T;
    constexpr int Q_AXIS = QLEN_T * q_head_num_per_kv_head;
    static_assert(Q_AXIS % Q_HEAD_PER_T == 0, "Q_HEAD_PER_T must divide Q_AXIS");
    constexpr int axis_groups_per_g = Q_AXIS / Q_HEAD_PER_T;

    sycl::range<3> GlobalRange((size_t)n_sessions,
        (size_t)max_chunk_num,
        (size_t)(HEADKV_T * axis_groups_per_g));
    sycl::range<3> LocalRange(1, 1, (size_t)axis_groups_per_g);

    queue.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::nd_range<3>(GlobalRange, LocalRange),
            [=](sycl::nd_item<3> ndi) SYCL_ESIMD_KERNEL {
                constexpr int HD = HD_T;
                constexpr int HEADQ = HEADQ_T;
                constexpr int HEADKV = HEADKV_T;
                constexpr int QLEN = QLEN_T;
                slm_init(16);

                const int sess       = (int)ndi.get_group(0);
                const int attend_len = attend_arr[sess];
                const int cs         = cs_arr[sess];
                // cs <= 0: a Tier-3 session served by the chunked_paged nsess
                // kernel (FIX1); WG-uniform return before any access.
                if (cs <= 0) return;
                const int chunk_num  = (attend_len + cs - 1) / cs;
                int chunk_idx        = (int)ndi.get_group(1);
                if (chunk_idx >= chunk_num) return;
                const int history    = attend_len - QLEN_T;

                const float*    qs          = q + (size_t)sess * HEADQ * HD;
                const uint16_t* kv_pool_k   = kv_pool_k_arr[sess];
                const uint16_t* kv_pool_v   = kv_pool_v_arr[sess];
                const int32_t*  block_table = block_table_arr[sess];
                float* p_out = part_out + (size_t)sess * part_session_stride * HD;
                float* p_max = part_max + (size_t)sess * part_session_stride;
                float* p_lse = part_lse + (size_t)sess * part_session_stride;

                int kv_head_idx    = (int)ndi.get_group(2);
                int axis_group_idx = (int)ndi.get_local_id(2);
                int axis_base      = axis_group_idx * Q_HEAD_PER_T;

                int abs_chunk_idx = chunk_idx;   // chunk_base = 0 (FA, no SWA)
                uint32_t kvLogicalOffset = (uint32_t)(abs_chunk_idx * cs);

                simd<float, Q_HEAD_PER_T * HD> qIn;
                #pragma unroll
                for (int hh = 0; hh < Q_HEAD_PER_T; hh++) {
                    int axis = axis_base + hh;
                    int qi   = axis / q_head_num_per_kv_head;
                    int qh_local = axis % q_head_num_per_kv_head;
                    int q_head_idx = kv_head_idx * q_head_num_per_kv_head + qh_local;
                    const float* qp = qs + ((size_t)qi * HEADQ + q_head_idx) * HD;
                    #pragma unroll
                    for (int c = 0; c < HD / 64; c++) {
                        qIn.template select<64, 1>(hh * HD + c * 64) =
                            block_load<float, 64>(qp + c * 64);
                    }
                }

                simd<float, Q_HEAD_PER_T>      maxKq          = -3.4e+38f;
                simd<float, Q_HEAD_PER_T>      old_maxKq      = -3.4e+38f;
                simd<float, Q_HEAD_PER_T>      lse            = 0;
                simd<float, Q_HEAD_PER_T * HD> output         = 0;

                int valid_t = cs;
                {
                    int tok_end = attend_len - (int)kvLogicalOffset;
                    if (tok_end < valid_t) valid_t = tok_end > 0 ? tok_end : 0;
                }

                int32_t cur_blk_id  = 0;
                int32_t next_blk_id = 0;
                int page_local_slot = 0;
                int next_page_abs   = 0;
                if (valid_t > 0) {
                    int ki0 = (int)kvLogicalOffset;
                    int page0 = ki0 / page_size;
                    page_local_slot = ki0 - page0 * page_size;
                    cur_blk_id = block_table[page0];
                    next_page_abs = page0 + 1;
                    if (page_local_slot + valid_t > page_size) {
                        next_blk_id = block_table[next_page_abs];
                    }
                }

                for (int t = 0; t < valid_t; t++) {
                    int ki = (int)kvLogicalOffset + t;
                    simd<float, HD> kIn;
                    simd<float, HD> vIn;
                    size_t row = (size_t)cur_blk_id * (size_t)page_size + (size_t)page_local_slot;
                    const uint16_t* kp = kv_pool_k + (row * HEADKV + kv_head_idx) * HD;
                    const uint16_t* vp = kv_pool_v + (row * HEADKV + kv_head_idx) * HD;
                    if (t + 1 < valid_t) {
                        int next_slot = page_local_slot + 1;
                        int32_t blk_id1 = (next_slot >= page_size) ? next_blk_id : cur_blk_id;
                        if (next_slot >= page_size) next_slot = 0;
                        size_t row1 = (size_t)blk_id1 * (size_t)page_size + (size_t)next_slot;
                        const uint16_t* kp1 = kv_pool_k + (row1 * HEADKV + kv_head_idx) * HD;
                        const uint16_t* vp1 = kv_pool_v + (row1 * HEADKV + kv_head_idx) * HD;
                        #pragma unroll
                        for (int c = 0; c < HD / 64; c++) {
                            xmem::lsc_prefetch<uint16_t, 64,
                                         xmem::lsc_data_size::default_size,
                                         xmem::cache_hint::cached,
                                         xmem::cache_hint::cached>(kp1 + c * 64);
                            xmem::lsc_prefetch<uint16_t, 64,
                                         xmem::lsc_data_size::default_size,
                                         xmem::cache_hint::cached,
                                         xmem::cache_hint::cached>(vp1 + c * 64);
                        }
                    }
                    #pragma unroll
                    for (int c = 0; c < HD / 64; c++) {
                        simd<uint16_t, 64> rawk = block_load<uint16_t, 64>(kp + c * 64);
                        simd<uint32_t, 64> bk = rawk;
                        bk = bk << 16;
                        kIn.template select<64, 1>(c * 64) = bk.template bit_cast_view<float>();

                        simd<uint16_t, 64> rawv = block_load<uint16_t, 64>(vp + c * 64);
                        simd<uint32_t, 64> bv = rawv;
                        bv = bv << 16;
                        vIn.template select<64, 1>(c * 64) = bv.template bit_cast_view<float>();
                    }

                    simd<float, Q_HEAD_PER_T> kq_out;
                    #pragma unroll
                    for (int hh = 0; hh < Q_HEAD_PER_T; hh++) {
                        float dot = reduce<float>(
                            qIn.template select<HD, 1>(hh * HD) * kIn, std::plus<>());
                        kq_out[hh] = dot * scale;
                    }

                    #pragma unroll
                    for (int hh = 0; hh < Q_HEAD_PER_T; hh++) {
                        int axis = axis_base + hh;
                        int qi = axis / q_head_num_per_kv_head;
                        bool out_of_band = (ki > history + qi);
                        if (out_of_band) {
                            kq_out[hh] = -3.4e+38f;
                        }
                    }

                    old_maxKq = maxKq;
                    maxKq = esimd::max<float, Q_HEAD_PER_T>(kq_out, old_maxKq);
                    simd<float, Q_HEAD_PER_T> corr = esimd::exp(old_maxKq - maxKq);
                    simd<float, Q_HEAD_PER_T> w = esimd::exp(kq_out - maxKq);

                    #pragma unroll
                    for (int hh = 0; hh < Q_HEAD_PER_T; hh++) {
                        int axis = axis_base + hh;
                        int qi = axis / q_head_num_per_kv_head;
                        bool out_of_band = (ki > history + qi);
                        if (out_of_band) {
                            w[hh] = 0.0f;
                        }
                    }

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
                        simd<float, HD> vw = vIn * w_s;
                        output.template select<HD, 1>(hh * HD) =
                            output.template select<HD, 1>(hh * HD) + vw;
                    }

                    page_local_slot++;
                    if (page_local_slot >= page_size) {
                        page_local_slot = 0;
                        cur_blk_id = next_blk_id;
                        next_page_abs++;
                        if (valid_t - (t + 1) > page_size) {
                            next_blk_id = block_table[next_page_abs];
                        }
                    }
                }

                #pragma unroll
                for (int hh = 0; hh < Q_HEAD_PER_T; hh++) {
                    int axis = axis_base + hh;
                    int qi   = axis / q_head_num_per_kv_head;
                    int qh_local = axis % q_head_num_per_kv_head;
                    int q_head_idx = kv_head_idx * q_head_num_per_kv_head + qh_local;
                    const int pi = (chunk_idx * QLEN + qi) * HEADQ + q_head_idx;
                    p_max[pi] = maxKq[hh];
                    p_lse[pi] = lse[hh];
                    float* po = p_out + (size_t)pi * HD;
                    #pragma unroll
                    for (int c = 0; c < HD / 64; c++) {
                        block_store<float, 64>(po + c * 64,
                            output.template select<64, 1>(hh * HD + c * 64));
                    }
                }
            });
    });
}

template<int HD_T>
void submit_v2_lgrf_decode_nsess_phase2(
    sycl::queue& queue,
    const float* part_out, const float* part_max, const float* part_lse,
    int part_session_stride,
    const int32_t* attend_arr, const int32_t* cs_arr,
    float* dst, int n_q_heads, int n_sessions)
{
    using namespace sycl::ext::intel::esimd;
    queue.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(
            sycl::range<1>((size_t)n_sessions * n_q_heads),
            [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                constexpr int HD = HD_T;
                constexpr int QLEN = 1;
                const int gtid = (int)idx[0];
                const int sess = gtid / n_q_heads;
                const int tid  = gtid % n_q_heads;
                const int qi  = tid / n_q_heads;
                const int qh  = tid % n_q_heads;
                const int attend_len = attend_arr[sess];
                const int cs         = cs_arr[sess];
                if (cs <= 0) return;   // Tier-3 session (FIX1), not ours
                const int chunk_num  = (attend_len + cs - 1) / cs;
                const float* p_out = part_out + (size_t)sess * part_session_stride * HD;
                const float* p_max = part_max + (size_t)sess * part_session_stride;
                const float* p_lse = part_lse + (size_t)sess * part_session_stride;
                float gmax = -3.4e+38f;
                for (int c = 0; c < chunk_num; c++) {
                    float m = p_max[(c * QLEN + qi) * n_q_heads + qh];
                    if (m > gmax) gmax = m;
                }
                simd<float, HD> out_acc = 0.0f;
                float sum_acc = 0.0f;
                for (int c = 0; c < chunk_num; c++) {
                    const int pi = (c * QLEN + qi) * n_q_heads + qh;
                    float cm = p_max[pi];
                    float cl = p_lse[pi];
                    float w  = sycl::exp(cm - gmax);
                    sum_acc += cl * w;
                    const float* po = p_out + (size_t)pi * HD;
                    simd<float, HD> pv;
                    #pragma unroll
                    for (int cc = 0; cc < HD / 64; cc++)
                        pv.template select<64, 1>(cc * 64) = block_load<float, 64>(po + cc * 64);
                    out_acc = out_acc + pv * w;
                }
                float inv = (sum_acc > 0.0f) ? (1.0f / sum_acc) : 0.0f;
                out_acc = out_acc * inv;
                float* dp = dst + (size_t)sess * n_q_heads * HD + ((size_t)qi * n_q_heads + qh) * HD;
                #pragma unroll
                for (int c = 0; c < HD / 64; c++)
                    block_store<float, 64>(dp + c * 64, out_acc.template select<64, 1>(c * 64));
            });
    });
}

// -----------------------------------------------------------------------------
// t253: R-row grouped phase 1 of the N-session decode-order SDP.
//
// The fused verify SDP runs n*m pseudo-sessions (p = i*m + j, attend pos_i+j+1)
// that share session i's pool, block table and (for m <= 4) one Tier-0 cs, so
// the per-pseudo-session phase 1 above streams session i's KV m times. Here one
// thread owns R consecutive pseudo-sessions (a group sharing k/v/bt pointers and
// cs; the caller guarantees it) for one (chunk, kv head, axis group): each K/V
// token row is loaded ONCE and applied to the R rows. Per row the arithmetic is
// the phase-1 body above statement for statement (same reduce, mask, max, exp,
// rescale and accumulate on the same per-head lanes; q_head_per_t only sets how
// many heads one thread carries, the per-head math is lane-independent), and a
// row's update is skipped for t >= its own valid_t, which reproduces that row's
// own trip count exactly. Rows whose chunk count is below chunk_idx+1 store
// nothing, as the per-row kernel returns for them. Phase 2 is unchanged.
// -----------------------------------------------------------------------------
template<int HD_T, int HEADQ_T, int HEADKV_T, int Q_HEAD_PER_T, int R>
void submit_v2_lgrf_decode_nsess_rows_phase1(
    sycl::queue& queue,
    const float*    q,                 // [n_groups * R, HEADQ * HD]
    const uint16_t* const* kv_pool_k_arr,
    const uint16_t* const* kv_pool_v_arr,
    const int32_t*  const* block_table_arr,
    const int32_t*  attend_arr,        // [n_groups * R]
    const int32_t*  cs_arr,            // [n_groups * R]
    int             page_size,
    float*          part_out,
    float*          part_max,
    float*          part_lse,
    int             part_session_stride,
    int             n_groups,
    int             max_chunk_num,
    float           scale)
{
    using namespace sycl::ext::intel::esimd;
    static_assert(HEADQ_T % HEADKV_T == 0, "headQ must be multiple of headKv");
    constexpr int q_head_num_per_kv_head = HEADQ_T / HEADKV_T;
    static_assert(q_head_num_per_kv_head % Q_HEAD_PER_T == 0, "Q_HEAD_PER_T must divide the GQA group");
    static_assert(R >= 2 && R <= 4, "rows per group in 2..4");
    static_assert(R * Q_HEAD_PER_T * HD_T <= 1536, "q + output register budget (doubleGRF)");
    constexpr int axis_groups_per_g = q_head_num_per_kv_head / Q_HEAD_PER_T;

    sycl::range<3> GlobalRange((size_t)n_groups,
        (size_t)max_chunk_num,
        (size_t)(HEADKV_T * axis_groups_per_g));
    sycl::range<3> LocalRange(1, 1, (size_t)axis_groups_per_g);

    queue.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::nd_range<3>(GlobalRange, LocalRange),
            [=](sycl::nd_item<3> ndi) SYCL_ESIMD_KERNEL {
                constexpr int HD = HD_T;
                constexpr int HEADQ = HEADQ_T;
                constexpr int HEADKV = HEADKV_T;
                constexpr int QH = Q_HEAD_PER_T;
                slm_init(16);

                const int lead = (int)ndi.get_group(0) * R;
                const int cs   = cs_arr[lead];
                // Tier-3 group (cs <= 0) is served by the chunked_paged nsess
                // kernel; WG-uniform return before any access.
                if (cs <= 0) return;
                const int chunk_idx = (int)ndi.get_group(1);
                const uint32_t kvLogicalOffset = (uint32_t)(chunk_idx * cs);

                int att[R];
                int vt[R];
                int tmax = 0;
                #pragma unroll
                for (int r = 0; r < R; r++) {
                    att[r] = attend_arr[lead + r];
                    int e = att[r] - (int)kvLogicalOffset;
                    vt[r] = e < cs ? (e > 0 ? e : 0) : cs;
                    tmax = vt[r] > tmax ? vt[r] : tmax;
                }
                // No row of the group owns this chunk (chunk_idx >= every
                // row's chunk count): WG-uniform return, no store.
                if (tmax == 0) return;

                const uint16_t* kv_pool_k   = kv_pool_k_arr[lead];
                const uint16_t* kv_pool_v   = kv_pool_v_arr[lead];
                const int32_t*  block_table = block_table_arr[lead];

                const int kv_head_idx    = (int)ndi.get_group(2);
                const int axis_base      = (int)ndi.get_local_id(2) * QH;

                simd<float, R * QH * HD> qIn;
                #pragma unroll
                for (int r = 0; r < R; r++) {
                    const float* qs = q + (size_t)(lead + r) * HEADQ * HD;
                    #pragma unroll
                    for (int hh = 0; hh < QH; hh++) {
                        int q_head_idx = kv_head_idx * q_head_num_per_kv_head + axis_base + hh;
                        const float* qp = qs + (size_t)q_head_idx * HD;
                        #pragma unroll
                        for (int c = 0; c < HD / 64; c++) {
                            qIn.template select<64, 1>((r * QH + hh) * HD + c * 64) =
                                block_load<float, 64>(qp + c * 64);
                        }
                    }
                }

                simd<float, R * QH>      maxKq  = -3.4e+38f;
                simd<float, R * QH>      lse    = 0;
                simd<float, R * QH * HD> output = 0;

                // Token walk. (pg, sl) is token t's page / slot; cblk =
                // block_table[pg], nblk = block_table[pg + 1] read only when page
                // pg + 1 holds a token < tmax (no table read past the attended
                // range). Token t + 1 is prefetched (it lies in page pg or pg + 1).
                // Each row applies tokens in order: the per-session sequence.
                const int tok_end = (int)kvLogicalOffset + tmax;   // exclusive
                int pg = (int)kvLogicalOffset / page_size;
                int sl = (int)kvLogicalOffset - pg * page_size;
                int32_t cblk = block_table[pg];
                int32_t nblk = ((pg + 1) * page_size < tok_end) ? block_table[pg + 1] : 0;

                auto tok_ptr = [&](int d, const uint16_t* base) SYCL_ESIMD_FUNCTION {
                    int s2 = sl + d;
                    int32_t b = (s2 >= page_size) ? nblk : cblk;
                    if (s2 >= page_size) s2 -= page_size;
                    size_t rw = (size_t)b * (size_t)page_size + (size_t)s2;
                    return base + (rw * HEADKV + kv_head_idx) * HD;
                };
                auto load_tok = [&](int d, simd<float, HD>& kI, simd<float, HD>& vI) SYCL_ESIMD_FUNCTION {
                    const uint16_t* kp = tok_ptr(d, kv_pool_k);
                    const uint16_t* vp = tok_ptr(d, kv_pool_v);
                    #pragma unroll
                    for (int c = 0; c < HD / 64; c++) {
                        simd<uint16_t, 64> rawk = block_load<uint16_t, 64>(kp + c * 64);
                        simd<uint32_t, 64> bk = rawk;
                        bk = bk << 16;
                        kI.template select<64, 1>(c * 64) = bk.template bit_cast_view<float>();

                        simd<uint16_t, 64> rawv = block_load<uint16_t, 64>(vp + c * 64);
                        simd<uint32_t, 64> bv = rawv;
                        bv = bv << 16;
                        vI.template select<64, 1>(c * 64) = bv.template bit_cast_view<float>();
                    }
                };
                auto pf_tok = [&](int d) SYCL_ESIMD_FUNCTION {
                    const uint16_t* kp1 = tok_ptr(d, kv_pool_k);
                    const uint16_t* vp1 = tok_ptr(d, kv_pool_v);
                    #pragma unroll
                    for (int c = 0; c < HD / 64; c++) {
                        xmem::lsc_prefetch<uint16_t, 64,
                                     xmem::lsc_data_size::default_size,
                                     xmem::cache_hint::cached,
                                     xmem::cache_hint::cached>(kp1 + c * 64);
                        xmem::lsc_prefetch<uint16_t, 64,
                                     xmem::lsc_data_size::default_size,
                                     xmem::cache_hint::cached,
                                     xmem::cache_hint::cached>(vp1 + c * 64);
                    }
                };
                auto apply = [&](int t, const simd<float, HD>& kIn, const simd<float, HD>& vIn) SYCL_ESIMD_FUNCTION {
                    const int ki = (int)kvLogicalOffset + t;
                    #pragma unroll
                    for (int r = 0; r < R; r++) {
                        if (t < vt[r]) {
                            const int history = att[r] - 1;   // QLEN 1: qi = 0
                            simd<float, QH> kq_out;
                            #pragma unroll
                            for (int hh = 0; hh < QH; hh++) {
                                float dot = reduce<float>(
                                    qIn.template select<HD, 1>((r * QH + hh) * HD) * kIn, std::plus<>());
                                kq_out[hh] = dot * scale;
                            }
                            bool out_of_band = (ki > history);
                            if (out_of_band) kq_out = -3.4e+38f;

                            simd<float, QH> old_maxKq = maxKq.template select<QH, 1>(r * QH);
                            simd<float, QH> newmax = esimd::max<float, QH>(kq_out, old_maxKq);
                            simd<float, QH> corr = esimd::exp(old_maxKq - newmax);
                            simd<float, QH> w = esimd::exp(kq_out - newmax);
                            if (out_of_band) w = 0.0f;
                            maxKq.template select<QH, 1>(r * QH) = newmax;

                            #pragma unroll
                            for (int hh = 0; hh < QH; hh++) {
                                float corr_s = corr[hh];
                                output.template select<HD, 1>((r * QH + hh) * HD) =
                                    output.template select<HD, 1>((r * QH + hh) * HD) * corr_s;
                            }
                            simd<float, QH> l = lse.template select<QH, 1>(r * QH);
                            lse.template select<QH, 1>(r * QH) = l * corr + w;

                            #pragma unroll
                            for (int hh = 0; hh < QH; hh++) {
                                float w_s = w[hh];
                                simd<float, HD> vw = vIn * w_s;
                                output.template select<HD, 1>((r * QH + hh) * HD) =
                                    output.template select<HD, 1>((r * QH + hh) * HD) + vw;
                            }
                        }
                    }
                };

                for (int t = 0; t < tmax; t++) {
                    if (t + 1 < tmax) pf_tok(1);
                    simd<float, HD> kIn0, vIn0;
                    load_tok(0, kIn0, vIn0);
                    apply(t, kIn0, vIn0);
                    sl++;
                    if (sl >= page_size) {
                        sl -= page_size;
                        pg++;
                        cblk = nblk;
                        nblk = ((pg + 1) * page_size < tok_end) ? block_table[pg + 1] : 0;
                    }
                }

                #pragma unroll
                for (int r = 0; r < R; r++) {
                    if (vt[r] <= 0) continue;   // chunk past this row's chunk count
                    float* p_out = part_out + (size_t)(lead + r) * part_session_stride * HD;
                    float* p_max = part_max + (size_t)(lead + r) * part_session_stride;
                    float* p_lse = part_lse + (size_t)(lead + r) * part_session_stride;
                    #pragma unroll
                    for (int hh = 0; hh < QH; hh++) {
                        int q_head_idx = kv_head_idx * q_head_num_per_kv_head + axis_base + hh;
                        const int pi = chunk_idx * HEADQ + q_head_idx;
                        p_max[pi] = maxKq[r * QH + hh];
                        p_lse[pi] = lse[r * QH + hh];
                        float* po = p_out + (size_t)pi * HD;
                        #pragma unroll
                        for (int c = 0; c < HD / 64; c++) {
                            block_store<float, 64>(po + c * 64,
                                output.template select<64, 1>((r * QH + hh) * HD + c * 64));
                        }
                    }
                }
            });
    });
}

// Q heads per thread: 2 while R * 2 * 256 q + output floats fit the 1536-float
// budget (R = 2, 3; measured 0 spills, R = 3 at QH 2 is 15% faster than QH 1),
// else 1 (R = 4).
template<int R>
constexpr int nsess_rows_qh() { return R * 2 * 256 <= 1536 ? 2 : 1; }

template<int HQ, int HKV, int R>
void nsess_rows_dispatch(sycl::queue& queue, const float* q,
    const uint16_t* const* k_arr, const uint16_t* const* v_arr, const int32_t* const* bt_arr,
    const int32_t* attend_arr, const int32_t* cs_arr, int page_size,
    float* part_out, float* part_max, float* part_lse, int part_session_stride,
    int n_groups, int max_chunk_num, float scale)
{
    submit_v2_lgrf_decode_nsess_rows_phase1<256, HQ, HKV, nsess_rows_qh<R>(), R>(
        queue, q, k_arr, v_arr, bt_arr, attend_arr, cs_arr, page_size,
        part_out, part_max, part_lse, part_session_stride, n_groups, max_chunk_num, scale);
}

} // namespace

// Public FFI. Device arrays (caller uploads, length n_sessions): pool bases
// (pre-offset to the FA layer), block tables, attend_len (= pos + 1) and cs
// (the seq=1 Tier-0 chunk size the session's own attend_len selects).
// `max_chunk_num` = max_s ceil(attend_s / cs_s) (host-computed, <= 64: the
// seq=1 entry's own launch bound). part_* hold n_sessions regions of
// part_session_stride (chunk, head) slots each. Returns 1 for an unsupported
// shape (no launch), 0 on success, < 0 on a SYCL error.
extern "C" LAIATH_LGRF_API
int laiath_esimd_gqa_attention_bf16_kv_decode_v2_lgrf_paged_nsess(
    const float*    q,
    float*          dst,
    float*          part_out,
    float*          part_max,
    float*          part_lse,
    int             part_session_stride,
    int n_sessions, int n_q_heads, int n_kv_heads, int head_dim,
    float scale,
    int q_head_per_t,
    int max_chunk_num,
    const uint16_t* const* kv_pool_k_arr,
    const uint16_t* const* kv_pool_v_arr,
    const int32_t*  const* block_table_arr,
    const int32_t*  attend_arr,
    const int32_t*  cs_arr,
    int             page_size)
{
    if (n_sessions <= 0 || max_chunk_num <= 0 || max_chunk_num > 64) return 1;
    if (head_dim != 256 || q_head_per_t != 2) return 1;
    if (page_size <= 0) return 1;
    if ((long long)max_chunk_num * n_q_heads > (long long)part_session_stride) return 1;
    if (!kv_pool_k_arr || !kv_pool_v_arr || !block_table_arr || !attend_arr || !cs_arr) return 1;
    try {
        auto& queue = get_queue_lgrf();
        if (n_q_heads == 16 && n_kv_heads == 2) {
            submit_v2_lgrf_decode_nsess_phase1<256, 16, 2, 2>(
                queue, q, kv_pool_k_arr, kv_pool_v_arr, block_table_arr,
                attend_arr, cs_arr, page_size, part_out, part_max, part_lse,
                part_session_stride, n_sessions, max_chunk_num, scale);
        } else if (n_q_heads == 24 && n_kv_heads == 4) {
            submit_v2_lgrf_decode_nsess_phase1<256, 24, 4, 2>(
                queue, q, kv_pool_k_arr, kv_pool_v_arr, block_table_arr,
                attend_arr, cs_arr, page_size, part_out, part_max, part_lse,
                part_session_stride, n_sessions, max_chunk_num, scale);
        } else {
            return 1;
        }
        submit_v2_lgrf_decode_nsess_phase2<256>(
            queue, part_out, part_max, part_lse, part_session_stride,
            attend_arr, cs_arr, dst, n_q_heads, n_sessions);
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH-LGRF] v2_lgrf_paged_nsess error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH-LGRF] v2_lgrf_paged_nsess error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH-LGRF] v2_lgrf_paged_nsess unknown foreign exception\n");
        return -3;
    }
}

// t253: grouped-rows variant of the FFI above (same arguments and output, no
// q_head_per_t, plus rows_per_group R in 1..4). Pseudo-sessions [g*R, g*R+R)
// form group g: the caller guarantees they share kv_pool_k/v and block_table
// pointers and cs (the fused verify rows of one session, m <= 4); each group's
// K/V chunk is streamed once for its R rows instead of R times. n_sessions must
// be a multiple of R. R = 1 runs the per-session kernel above. Output is
// bitwise equal to the per-session FFI. Returns as above.
extern "C" LAIATH_LGRF_API
int laiath_esimd_gqa_attention_bf16_kv_decode_v2_lgrf_paged_nsess_rows(
    const float*    q,
    float*          dst,
    float*          part_out,
    float*          part_max,
    float*          part_lse,
    int             part_session_stride,
    int n_sessions, int n_q_heads, int n_kv_heads, int head_dim,
    float scale,
    int rows_per_group,
    int max_chunk_num,
    const uint16_t* const* kv_pool_k_arr,
    const uint16_t* const* kv_pool_v_arr,
    const int32_t*  const* block_table_arr,
    const int32_t*  attend_arr,
    const int32_t*  cs_arr,
    int             page_size)
{
    const int R = rows_per_group;
    if (R < 1 || R > 4) return 1;
    if (R == 1) {
        return laiath_esimd_gqa_attention_bf16_kv_decode_v2_lgrf_paged_nsess(
            q, dst, part_out, part_max, part_lse, part_session_stride,
            n_sessions, n_q_heads, n_kv_heads, head_dim, scale, 2, max_chunk_num,
            kv_pool_k_arr, kv_pool_v_arr, block_table_arr, attend_arr, cs_arr, page_size);
    }
    if (n_sessions <= 0 || n_sessions % R != 0) return 1;
    if (max_chunk_num <= 0 || max_chunk_num > 64) return 1;
    if (head_dim != 256 || page_size <= 0) return 1;
    if ((long long)max_chunk_num * n_q_heads > (long long)part_session_stride) return 1;
    if (!kv_pool_k_arr || !kv_pool_v_arr || !block_table_arr || !attend_arr || !cs_arr) return 1;
    const int n_groups = n_sessions / R;
    try {
        auto& queue = get_queue_lgrf();
#define NSESS_ROWS_CASE(HQ_, HKV_)                                                         \
        switch (R) {                                                                       \
        case 2: nsess_rows_dispatch<HQ_, HKV_, 2>(queue, q, kv_pool_k_arr, kv_pool_v_arr,  \
                    block_table_arr, attend_arr, cs_arr, page_size, part_out, part_max,    \
                    part_lse, part_session_stride, n_groups, max_chunk_num, scale); break; \
        case 3: nsess_rows_dispatch<HQ_, HKV_, 3>(queue, q, kv_pool_k_arr, kv_pool_v_arr,  \
                    block_table_arr, attend_arr, cs_arr, page_size, part_out, part_max,    \
                    part_lse, part_session_stride, n_groups, max_chunk_num, scale); break; \
        default: nsess_rows_dispatch<HQ_, HKV_, 4>(queue, q, kv_pool_k_arr, kv_pool_v_arr, \
                    block_table_arr, attend_arr, cs_arr, page_size, part_out, part_max,    \
                    part_lse, part_session_stride, n_groups, max_chunk_num, scale); break; \
        }
        if (n_q_heads == 16 && n_kv_heads == 2) {
            NSESS_ROWS_CASE(16, 2)
        } else if (n_q_heads == 24 && n_kv_heads == 4) {
            NSESS_ROWS_CASE(24, 4)
        } else {
            return 1;
        }
#undef NSESS_ROWS_CASE
        submit_v2_lgrf_decode_nsess_phase2<256>(
            queue, part_out, part_max, part_lse, part_session_stride,
            attend_arr, cs_arr, dst, n_q_heads, n_sessions);
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH-LGRF] v2_lgrf_paged_nsess_rows error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH-LGRF] v2_lgrf_paged_nsess_rows error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH-LGRF] v2_lgrf_paged_nsess_rows unknown foreign exception\n");
        return -3;
    }
}
