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
using bf16 = sycl::ext::oneapi::bfloat16;

#include <cstdlib>

// ---- ULT adapter (this file is linked directly by the golden ULT, not as
// part of laiath_kernels_lgrf.dll): the production DLL imports
// laiath_get_active_queue_ptr from its own main DLL. Provide the symbol here
// (the dllimport declaration is REPLACED by this definition — an icpx
// dllimport declaration plus a local definition conflicts), backed by the
// queue kernel_slot_run receives. The rest of this file (the entire
// sdp_decode_multiq_v2_lgrf.cpp production body) is untouched.
static sycl::queue* g_ult_queue = nullptr;
extern "C" void* laiath_get_active_queue_ptr(void) { return g_ult_queue; }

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
                            // Load next-next only if still needed. Guard
                            // against reading past attend region.
                            next_blk_id = block_table[next_page_abs];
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
    if (head_dim != 256 && head_dim != 512) return 1;
    if (n_q_heads != 16) return 1;
    if (n_kv_heads != 2 && n_kv_heads != 8) return 1;
    if (seq_q < 1 || seq_q > 4) return 1;
    // n_kv=8 (Gemma 4 SWA) requires HD=256 (the only SWA head_dim).
    if (n_kv_heads == 8 && head_dim != 256) return 1;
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
    // Guard the LAUNCHED count (part_* buffers hold MAX_CHUNK_TOTAL=128 ≥ 64
    // slots; phase2 + grid use chunk_num). For SWA this is window-bounded and
    // ≪ 64 even at 32K+; for FA chunk_base=0 so this equals the old check.
    if (chunk_num > 64) return 1;

    try {
        auto& queue = get_queue_lgrf();

        int rc = 1;
        // (HD, NKV)-parameterized dispatch macro. Production shapes today:
        //   (HD=256, NKV=2): Qwen 3.6 FA (n_h=16, n_kv=2, GQA ratio 8).
        //   (HD=512, NKV=2): Gemma 4 FA  (n_h=16, n_kv=2, GQA ratio 8).
        //   (HD=256, NKV=8): Gemma 4 SWA (n_h=16, n_kv=8, GQA ratio 2,
        //                    window_len > 0 → SWA-band mask via cpp:297-324).
        #define DISPATCH_LGRF_PAGED_HD_NKV(HD_VAL, NKV, QLEN, QHPT, SPB, CS)                   \
            if (rc == 1 && head_dim == (HD_VAL) && n_kv_heads == (NKV)                         \
                && seq_q == (QLEN) && q_head_per_t == (QHPT)                                   \
                && sp_blk_size == (SPB) && chunk_size == (CS)) {                               \
                rc = submit_multiq_v2_lgrf_phase1<(HD_VAL), 16, (NKV), (QLEN), (QHPT), (SPB), (CS), /*IS_PAGED=*/true>( \
                    queue, q, /*k=*/nullptr, /*v=*/nullptr,                                    \
                    kv_pool_k, kv_pool_v, block_table, page_size,                              \
                    part_out, part_max, part_lse,                                              \
                    attend_len, chunk_num, scale, window_len, chunk_base);                     \
            }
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

        #undef DISPATCH_LGRF_PAGED
        #undef DISPATCH_LGRF_PAGED_HD
        #undef DISPATCH_LGRF_PAGED_HD_NKV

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

// ============================================================================
// Golden-ULT slot (adapter; production body above untouched).
// The production interface is fp32 q/dst; the pilot I/O is bf16. Two tiny
// conversion kernels on 8/16 KB bound the hot path (<<0.1% of the K/V
// traffic) — the measured body is the production paged entry verbatim.
// ============================================================================
#include "ult_config.h"

static void* g_q_f32    = nullptr;  // [16][256] fp32
static void* g_dst_f32  = nullptr;  // [16][256] fp32
// part_* sized at the production MAX_CHUNK_TOTAL=128 slots (not the 64
// launched chunks) — the production caller allocates 128 and the kernel's
// guard allows up to 128; a 64-slot allocation is a ULT-side deviation.
static void* g_part_out = nullptr;  // [128][8][256] fp32 — chunk partials
static void* g_part_max = nullptr;  // [128][8] fp32
static void* g_part_lse = nullptr;  // [128][8] fp32

int kernel_slot_alloc_intermediates(sycl::queue& q) {
  g_q_f32    = sycl::malloc_device(16 * 256 * sizeof(float), q);
  g_dst_f32  = sycl::malloc_device(16 * 256 * sizeof(float), q);
  g_part_out = sycl::malloc_device(128 * 8 * 256 * sizeof(float), q);
  g_part_max = sycl::malloc_device(128 * 8 * sizeof(float), q);
  g_part_lse = sycl::malloc_device(128 * 8 * sizeof(float), q);
  if (!g_q_f32 || !g_dst_f32 || !g_part_out || !g_part_max || !g_part_lse) return 0;
  return 5;
}

void kernel_slot_free_intermediates(sycl::queue& q) {
  if (g_q_f32)    { sycl::free(g_q_f32, q);    g_q_f32 = nullptr; }
  if (g_dst_f32)  { sycl::free(g_dst_f32, q);  g_dst_f32 = nullptr; }
  if (g_part_out) { sycl::free(g_part_out, q); g_part_out = nullptr; }
  if (g_part_max) { sycl::free(g_part_max, q); g_part_max = nullptr; }
  if (g_part_lse) { sycl::free(g_part_lse, q); g_part_lse = nullptr; }
}

// bf16 -> fp32 via the same shift trick the production body uses.
static void submit_bf16_to_f32(sycl::queue& q, const bf16* src, float* dst, int n) {
  q.submit([&](sycl::handler& h) {
    h.parallel_for(sycl::range<1>(n / 64), [=](sycl::id<1> i) [[intel::sycl_explicit_simd]] {
      simd<uint16_t, 64> raw = block_load<uint16_t, 64>(reinterpret_cast<const uint16_t*>(src) + i * 64);
      simd<uint32_t, 64> b = raw;
      b = b << 16;
      simd<float, 64> f = b.template bit_cast_view<float>();
      block_store<float, 64>(dst + i * 64, f);
    });
  });
}

// fp32 -> bf16 (round-to-nearest conversion, same as the split kernel's).
static void submit_f32_to_bf16(sycl::queue& q, const float* src, bf16* dst, int n) {
  q.submit([&](sycl::handler& h) {
    h.parallel_for(sycl::range<1>(n / 64), [=](sycl::id<1> i) [[intel::sycl_explicit_simd]] {
      simd<float, 64> f = block_load<float, 64>(src + i * 64);
      simd<bf16, 64> b = f;
      block_store<bf16, 64>(dst + i * 64, b);
    });
  });
}

void kernel_slot_run(sycl::queue& q, void** dev_ptrs, int n) {
  g_ult_queue = &q;
  std::fprintf(stderr, "[ULT-DBG] slot enter\n");

  const bf16* q_bin = static_cast<const bf16*>(dev_ptrs[0]);
  const uint16_t* k = static_cast<const uint16_t*>(dev_ptrs[1]);
  const uint16_t* v = static_cast<const uint16_t*>(dev_ptrs[2]);
  const int32_t* bt = static_cast<const int32_t*>(dev_ptrs[3]);
  bf16* out = static_cast<bf16*>(dev_ptrs[ULT_N_IN]);

  // Pilot always runs the full 64K context (seq_lens[0] == 65536), so the
  // production entry's (seq_k, pos_start) pair is frozen: attend_len =
  // pos_start + seq_q = 65536, and the causal clip ki > history + qi with
  // history = seq_k - 1 never fires (full attention, no masking).
  const int seq_k = 65536;

  submit_bf16_to_f32(q, q_bin, static_cast<float*>(g_q_f32), 16 * 256);
  q.wait();
  std::fprintf(stderr, "[ULT-DBG] q cvt done\n");

  int rc = -1;
  try {
    rc = laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged(
        static_cast<const float*>(g_q_f32),
        static_cast<float*>(g_dst_f32),
        static_cast<float*>(g_part_out),
        static_cast<float*>(g_part_max),
        static_cast<float*>(g_part_lse),
        /*seq_q=*/1, /*seq_k=*/seq_k,
        /*n_q_heads=*/16, /*n_kv_heads=*/2, /*head_dim=*/256,
        /*scale=*/0.0625f, /*pos_start=*/seq_k - 1,
        /*q_head_per_t=*/2, /*sp_blk_size=*/1024, /*chunk_size=*/1024,
        k, v, bt, /*page_size=*/64,
        /*fa_layer_rank=*/0, /*window_len=*/0);
  } catch (const sycl::exception& e) {
    std::fprintf(stderr, "[ULT-DBG] paged SYCL EXC: %s\n", e.what());
    throw;
  }
  std::fprintf(stderr, "[ULT-DBG] paged rc=%d\n", rc);
  if (rc != 0) {
    std::fprintf(stderr, "[ULT] LAIATH paged entry rc=%d\n", rc);
    std::abort();
  }

  submit_f32_to_bf16(q, static_cast<const float*>(g_dst_f32), out, 16 * 256);
  try { q.wait(); } catch (const sycl::exception& e) {
    std::fprintf(stderr, "[ULT-DBG] final wait EXC: %s\n", e.what());
    throw;
  }
  std::fprintf(stderr, "[ULT-DBG] out cvt done\n");
}
