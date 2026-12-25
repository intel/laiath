// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// BF16 HD=256 GQA Flash Attention with causal masking.
//
// Derived from rev256_onednn_v2_88tflops_s_scatter.h (fp16 baseline, 88 TFLOPS).
// Changes:
//   - Q/K/V/O storage: bf16 (uint16_t-sized, SYCL bfloat16 type for DPAS operands).
//   - LSC loads/stores go through uint16_t/uint32_t; bit_cast_view<bf16> for compute.
//   - Causal mask applied after QK DPAS, before softmax: kv_pos > q_pos -> FP32_MIN.
//     Template parameter IS_CAUSAL elides the mask when false.
//
// Shapes:
//   Q:  [q_len, headQ, 256]  bf16  row-major per token (token-major layout)
//   K:  [kv_len, headKv, 256]  bf16
//   V:  [kv_len, headKv, 256]  bf16
//   O:  [q_len, headQ, 256]  bf16
//   normAlpha: [headQ, 256] f32 (all-ones to match plain SDP; kept for compatibility
//     with the baseline kernel signature — callers that don't want per-head scaling
//     pass an all-ones buffer).
//
// Grid: nd_range<2>({32 * headQ, groupV = (q_len + 127) / 128}, {32, 1}).
// WG   = 32 threads (8 sg_i × 4 sg_j), doubleGRF.
// One WG produces 128 Q rows × 1 head of output. groupV iterates over Q-blocks.

#pragma once

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>

using bf16 = sycl::ext::oneapi::bfloat16;

#ifndef __ESIMD_NS
#define __ESIMD_NS sycl::ext::intel::esimd
#endif
#ifndef __ESIMD_ENS
#define __ESIMD_ENS sycl::ext::intel::experimental::esimd
#endif
#ifndef ESIMD_INLINE
#define ESIMD_INLINE inline __attribute__((always_inline))
#endif
#ifndef FP32_MIN
#define FP32_MIN -3.402823466e+38f
#endif

using namespace sycl::ext::intel::esimd;
using namespace sycl::ext::intel::esimd::xmx;
using namespace sycl::ext::intel::experimental::esimd;

// P2.2-g A3 paged variant: templated on IS_PAGED. Flat (IS_PAGED=false) is
// byte-unchanged DCE. Paged reads K/V from the shared FA pool via
// `block_table[abs_kv/page_size] * page_size + abs_kv%page_size`.
// Numerical parity to flat uses absolute-value tolerance (NOT bit equality)
// because the two template specializations get independent register
// allocation & DPAS scheduling → ≤1 ULP softmax drift.
//
// SWA prefill (Gemma 4 sliding-window): pass `window_len > 0` to mask
// K/V positions below `q_pos - window_len + 1` (in addition to the
// existing IS_CAUSAL upper bound). For `window_len <= 0` the SWA
// branch is DCE'd and the kernel matches the pre-SWA behavior bit-for-bit.
//
// QK_SCALE_INV_SQRT_HD selects the pre-softmax score scale:
//   true  (default) → multiply Q·K^T by `1/sqrt(HD) * log2e`. Standard
//                     SDP scaling used by Qwen3.5/3.6.
//   false           → multiply by `log2e` only. Used by Gemma 4 where
//                     `scaling=1.0` (Q/K-norm learnable weights fold the
//                     1/sqrt(HD) into the projections, so the kernel must
//                     NOT redo it). Without this gate, Gemma 4 SWA
//                     prefill divides scores by 16 — softmax flattens,
//                     attention degenerates into uniform mixing, and
//                     decoding produces token loops at seq_len > 256.
template<bool IS_CAUSAL, bool IS_PAGED = false, bool QK_SCALE_INV_SQRT_HD = true>
ESIMD_INLINE void sdpHd256Bf16Causal(
    uint8_t* qState,        // [q_len, headQ, HD]  bf16
    uint8_t* kState,        // [kv_len, headKv, HD] bf16 (flat) / pool base (paged)
    uint8_t* vState,        // [kv_len, headKv, HD] bf16 (flat) / pool base (paged)
    uint8_t* normAlpha,     // [headQ, HD] f32 (pass all-ones for plain SDP)
    uint8_t* out,           // [q_len, headQ, HD]  bf16
    uint32_t activationLength,   // q_len
    uint32_t kvSeqLen,
    uint32_t headQ,
    uint32_t headKv,
    sycl::nd_item<2>& ndi,
    const int32_t* block_table = nullptr,
    uint32_t page_size = 0,
    uint32_t total_pool_rows = 0,
    int32_t  window_len = 0) {

  constexpr float INV_SQRT_HD = 0.0625f;       // 1/sqrt(256)
  constexpr float LOG2E = sycl::ext::intel::esimd::detail::log2e;
  // Gemma 4 (QK_SCALE_INV_SQRT_HD=false) feeds Q/K already pre-scaled
  // via Q-norm/K-norm learnable weights, so the kernel only converts to
  // log2 for `exp2`. Standard SDP (default) folds 1/sqrt(HD) in here.
  constexpr float attnScoreMul = QK_SCALE_INV_SQRT_HD ? (INV_SQRT_HD * LOG2E) : LOG2E;
  constexpr uint32_t HD = 256;
  constexpr uint32_t HD_BLKS = 16;   // HD / 16
  constexpr uint32_t Q_ROWS = 8;
  constexpr uint32_t WG_Q_ROWS = 128;
  constexpr uint32_t KV_CHUNK = 128;
  constexpr uint32_t KV_PER_SG = 16;
  constexpr uint32_t KV_BLKS = 8;
  constexpr uint32_t Q_PAIRS = 2;
  constexpr uint32_t Q_TILES = 8;
  constexpr uint32_t Q_GRPS = 4;
  constexpr uint32_t D_BLKS_PER_SG = 2;

  constexpr uint32_t Q_SLM_BASE   = 0x00000;
  constexpr uint32_t S_SLM_BASE   = 0x10000;
  constexpr uint32_t MAX_SLM_BASE = 0x18000;
  constexpr uint32_t SUM_SLM_BASE = 0x19000;
  constexpr uint32_t TOTAL_SLM    = 0x1A000;

  __ESIMD_NS::slm_init(TOTAL_SLM);
  __esimd_nbarrier_init(1);

  int32_t tid = ndi.get_local_id(0);
  int32_t sg_i = tid & 7;
  int32_t sg_j = tid >> 3;
  int32_t headIdx = ndi.get_group(0);
  int32_t qBlock = ndi.get_group(1);

  int32_t groupSize = headQ / headKv;
  int32_t kvHeadIdx = headIdx / groupSize;

  // Widths/heights in bytes. bf16 is 2 bytes like fp16.
  uint32_t widthInByteQ  = headQ  * HD * sizeof(uint16_t) - 1;
  uint32_t widthInByteKV = headKv * HD * sizeof(uint16_t) - 1;
  uint32_t heightQ  = activationLength - 1;
  // Paged: surface height spans the physical pool, not the logical kv length.
  uint32_t heightKv = IS_PAGED ? (total_pool_rows - 1) : (kvSeqLen - 1);

  // Paged row translator: abs_kv → pool row. Macro (not lambda) so IS_PAGED
  // = false literally emits no block_load in the flat kernel ISA.
  //
  // ---- Speculative-prefetch OOB hardening ----
  // Several call sites in this kernel pass `abs_kv` values that EXCEED
  // `kvSeqLen - 1` (the last valid in-window position):
  //
  //   * `kpf_row = kv_row + 2*KV_CHUNK` (lines 619, 683 below) — speculative
  //     K prefetch for the iter-after-next; in the last outer iter this
  //     overshoots by ~2*KV_CHUNK = 256 rows, i.e. up to 4 page indices
  //     past `n_logical_blocks = ceil(kvSeqLen / page_size)`.
  //   * V load at `kv_blk ∈ [4, KV_BLKS)` in the last iter (line 674) —
  //     similar overshoot but only by ≤ 1 page index.
  //   * K next-iter load at `outerIter == kvOuterLoops - 1 - 1` (line 464,
  //     i.e. when next iter would still execute but its `next_kv_row`
  //     touches abs_kv ≥ kvSeqLen).
  //
  // The previous bound `_pi < n_paged_blocks` only caught _pi past the
  // PHYSICAL pool extent; for _pi in `[n_logical_blocks, n_paged_blocks)`
  // the macro would issue `block_load<i32,1>(block_table + _pi)`. In
  // production `block_table` is sized to `n_paged_blocks` (=
  // ceil(session.max_context / page_size), see
  // engine-base/src/model/session_cache.rs:849), so this is a defined host
  // load — but the bt entries past `n_logical_blocks` carry SENTINEL
  // (-1) at session start, then later carry STALE BlockIds from
  // previously-evicted-and-realloced pool blocks (see comment block at
  // engine-base/.../attention_gemma4_decode.rs:464-471 documenting the
  // "multi-request state-leak" symptom this OOB-ish read causes).
  //
  // The `lsc_prefetch_2d` issued from a stale BlockId pulls another
  // session's K/V data into L1; even though that data never reaches a
  // register through a real load (legit loads use different rows), the
  // resulting cache state perturbs subsequent legitimate loads enough
  // to break byte-stability on this kernel (zz_fa_byte_stability_prefill
  // confirms the symptom on `_causal_paged_lgrf` with no SWA at all).
  // For step (3) of the SWA spill design — releasing window-outside KV
  // blocks — a stale BlockId could point at a now-FREED pool block,
  // turning the speculative prefetch into a use-after-free that may
  // page-fault the GPU.
  //
  // Fix: clamp `_pi` to `n_logical_blocks - 1` (the last in-window page
  // index) BEFORE the `block_load<i32,1>`. This:
  //   1. eliminates speculative reads of stale/sentinel bt entries —
  //      every bt[_pi] access lands on a populated, in-window entry;
  //   2. the resulting `pool_row = block_table[n_logical_blocks-1] *
  //      page_size + _slot` is also in-window, so the prefetch warms
  //      cache with valid bf16 K/V data only;
  //   3. is a NO-OP for the FA path (window_len=0) and for any prefetch
  //      whose `_pi_raw < n_logical_blocks` — `_pi` already equals
  //      `_pi_raw` in those cases, so the bit-pattern of `block_table
  //      [_pi]` is identical to before.
  //
  // The defensive `_pi < n_paged_blocks` arm is kept as belt-and-braces
  // (handles a misconfigured caller that passes n_logical_blocks >
  // n_paged_blocks; the kernel would then read bt[0] which is at least
  // safe from UB even if numerically off).
  const uint32_t n_paged_blocks = IS_PAGED ? (total_pool_rows / page_size) : 0u;
  const uint32_t n_logical_blocks = IS_PAGED
      ? ((kvSeqLen + page_size - 1) / page_size) : 0u;
  // Largest valid `_pi` for any in-window abs_kv. Saturated at
  // `n_paged_blocks-1` so misconfig (n_logical_blocks > n_paged_blocks)
  // can't push it OOB.
  const uint32_t pi_max_inwindow = IS_PAGED
      ? ((n_logical_blocks > 0)
            ? ((n_logical_blocks <= n_paged_blocks
                  ? n_logical_blocks : n_paged_blocks) - 1)
            : 0u)
      : 0u;
  #define TRANSLATE_KV_ROW(abs_kv) \
      (IS_PAGED \
        ? ({ \
            const uint32_t _pi_raw = (abs_kv) / page_size; \
            /* Clamp to last in-window page so speculative prefetches \
               with _pi_raw >= n_logical_blocks read a populated bt \
               entry instead of a stale/sentinel one. */ \
            const uint32_t _pi = (_pi_raw < n_logical_blocks) \
                                 ? _pi_raw : pi_max_inwindow; \
            const uint32_t _slot = (abs_kv) - _pi_raw * page_size; \
            (uint32_t)(__ESIMD_NS::block_load<int32_t, 1>(block_table + _pi)[0]) \
                * page_size + _slot; \
          }) \
        : (abs_kv))

  uint32_t qGlobalY = qBlock * WG_Q_ROWS;
  uint32_t qGlobalX = headIdx * HD;
  uint32_t kvGlobalX = kvHeadIdx * HD;

  // ============================================================
  // COOPERATIVE Q LOAD TO SLM (load as u32 chunks, SLM layout unchanged)
  // Each thread loads 4 tiles of [16 q × 8 u32=16 bf16].
  // ============================================================
  {
    __ESIMD_ENS::config_2d_mem_access<uint32_t, 8, 16, 1> payloadQ(
      (uint32_t*)qState, widthInByteQ, heightQ, widthInByteQ, 0, 0);

    #pragma unroll
    for (int t = 0; t < 4; t++) {
      int tile_id = tid * 4 + t;
      int d_blk = tile_id >> 3;
      int q_tile = tile_id & 7;

      payloadQ.set_x((qGlobalX >> 1) + d_blk * 8);
      payloadQ.set_y(qGlobalY + q_tile * 16);

      simd<uint32_t, 128> qTile = __ESIMD_ENS::lsc_load_2d<uint32_t, 8, 16, 1, true, false,
        __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadQ);

      uint32_t slm_off = Q_SLM_BASE + tile_id * 512;
      slm_block_store<uint32_t, 64>(slm_off, qTile.select<64, 1>(0));
      slm_block_store<uint32_t, 64>(slm_off + 256, qTile.select<64, 1>(64));
    }
  }

  barrier();

  simd<float, 1024> A_tile = 0;
  simd<float, 512> ST_tile;
  simd<float, 512> ST_next;
  simd<float, 32> fp32_max = FP32_MIN;
  simd<float, 32> fp32_sum = 0;
  simd<float, 32> delta;

  int32_t kvOuterLoops = (kvSeqLen + KV_CHUNK - 1) / KV_CHUNK;

  // Causal offset: when q_len < kv_len (chunked prefill), Q[0] corresponds
  // to absolute sequence position (kv_len - q_len). The causal mask must
  // compare absolute positions so Q row i attends to KV[0 .. offset+i].
  const int32_t causal_offset = (int32_t)(kvSeqLen - activationLength);

  // Early-exit cap under causal: a WG covering Q rows [qBlock*WG_Q_ROWS .. +128)
  // only needs KV tokens up to that window's last Q absolute position.
  if constexpr (IS_CAUSAL) {
    uint32_t last_q_in_wg = qGlobalY + WG_Q_ROWS - 1;
    if (last_q_in_wg >= activationLength) last_q_in_wg = activationLength - 1;
    int32_t needed = (int32_t)((last_q_in_wg + causal_offset + 1 + KV_CHUNK - 1) / KV_CHUNK);
    if (needed < kvOuterLoops) kvOuterLoops = needed;
  }

  // ---- SWA WINDOW LOWER-BOUND CLIP (physical KV-block skip) ----
  // For window_len > 0, the per-Q band-mask sets scores below
  //   kv_lo(q_pos) = q_pos - window_len + 1
  // to -INF. A WG covers 128 Q rows whose absolute positions span
  //   [qGlobalY + causal_offset, qGlobalY + causal_offset + WG_Q_ROWS - 1].
  // The MIN per-Q band lower edge in this WG is at the smallest q_pos:
  //   wg_kv_lo = (qGlobalY + causal_offset) - window_len + 1.
  // Any KV chunk whose tokens are ALL strictly less than wg_kv_lo is
  // masked to -INF for every Q row in this WG → contributes 0 to softmax
  // and 0 to the output (1*A_tile + 0*V). Skipping those chunks
  // entirely is mathematically a no-op:
  //   * delta = exp2(fp32_max - global_max). With local_max = -INF and
  //     fp32_max stale, global_max = max(fp32_max, -INF) = fp32_max
  //     ⇒ delta = exp2(0) = 1 (exact in fp32).
  //   * local_sum = Σ exp2(-INF - global_max) = 0 (exact).
  //   * S_bf16 = exp2(-INF - global_max) = 0 ⇒ V dpas adds 0.
  // So clipping the loop start is BIT-IDENTICAL to the prior
  // "iterate-from-0 + band-mask" path, while never dereferencing
  // block_table[] for the skipped pages. This is the keystone for the
  // host's "evict window-outside KV blocks" radix-offload design.
  //
  // The clip rounds DOWN to KV_CHUNK so the partial-leading-chunk that
  // straddles wg_kv_lo is still iterated and the existing band-mask
  // (lines 362-384 below) handles the per-token boundary.
  //
  // For window_len <= 0 the clip is a no-op (kv_outer_start = 0). The
  // template-level QK_SCALE_INV_SQRT_HD specializations are unchanged.
  int32_t kv_outer_start = 0;
  if (window_len > 0) {
    int32_t wg_kv_lo = (int32_t)qGlobalY + causal_offset - window_len + 1;
    if (wg_kv_lo > 0) {
      // Round DOWN to KV_CHUNK boundary (skip whole chunks only).
      kv_outer_start = wg_kv_lo / (int32_t)KV_CHUNK;
    }
    // Defensive cap: never skip past the loop end (degenerate when
    // window_len > kvSeqLen + 128, kept for safety).
    if (kv_outer_start > kvOuterLoops) kv_outer_start = kvOuterLoops;
  }
  const uint32_t kv_chunk_origin = (uint32_t)kv_outer_start * KV_CHUNK;

  // K/V payloads use uint16 because bf16 type has the same 2-byte layout.
  __ESIMD_ENS::config_2d_mem_access<uint16_t, 16, 16, 1> payloadK(
    (uint16_t*)kState, widthInByteKV, heightKv, widthInByteKV, kvGlobalX, 0);
  __ESIMD_ENS::config_2d_mem_access<uint16_t, 16, 16, 1> payloadKpf(
    (uint16_t*)kState, widthInByteKV, heightKv, widthInByteKV, kvGlobalX, 0);
  __ESIMD_ENS::config_2d_mem_access<uint16_t, 16, 16, 1> payloadV(
    (uint16_t*)vState, widthInByteKV, heightKv, widthInByteKV, kvGlobalX, 0);
  __ESIMD_ENS::config_2d_mem_access<uint32_t, 8, 16, 1> payloadVpf(
    (uint32_t*)vState, widthInByteKV, heightKv, widthInByteKV, 0, 0);

  // Hoisted out of the prologue block: ST_tile must be zero in BOTH branches
  // of the gate below. When SWA clip degenerates so that kv_outer_start ==
  // kvOuterLoops (window_len > kvSeqLen + 128), the prologue is skipped and
  // every Q row attends to nothing in-window — softmax over an all-MIN ST_tile
  // produces zero weights, V·w = 0, output is the mathematically correct zero.
  ST_tile = 0;

  // Gate prefetches + prologue on having at least one chunk to iterate.
  // Prevents prologue DPAS pollution when the SWA clip degenerates to elide
  // every chunk (kv_outer_start == kvOuterLoops): the prologue would
  // otherwise unconditionally load K, run 4 DPAS calls and write a non-zero
  // ST_tile that would be consumed by the post-loop softmax/VW path.
  if (kv_outer_start < kvOuterLoops) {
  // Prefetch K[kv_outer_start] + K[kv_outer_start + 1]. Under SWA clipping
  // (kv_chunk_origin > 0) this skips block_table[] reads for any page
  // strictly below the window; window-outside pages can therefore hold
  // sentinel/garbage block-ids (radix-offload's "evict pages out of window"
  // contract).
  {
    uint32_t init_kv_row = kv_chunk_origin + sg_i * KV_PER_SG;
    payloadKpf.set_y(TRANSLATE_KV_ROW(init_kv_row));
    #pragma unroll
    for (int d = 0; d < HD_BLKS; d++) {
      payloadKpf.set_x(kvGlobalX + d * 16);
      __ESIMD_ENS::lsc_prefetch_2d<uint16_t, 16, 16, 1, false, false,
        __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadKpf);
    }
    if (kvOuterLoops > kv_outer_start + 1) {
      uint32_t next_kv_row = kv_chunk_origin + KV_CHUNK + sg_i * KV_PER_SG;
      payloadKpf.set_y(TRANSLATE_KV_ROW(next_kv_row));
      #pragma unroll
      for (int d = 0; d < HD_BLKS; d++) {
        payloadKpf.set_x(kvGlobalX + d * 16);
        __ESIMD_ENS::lsc_prefetch_2d<uint16_t, 16, 16, 1, false, false,
          __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadKpf);
      }
    }
  }

  // ============================================================
  // PROLOGUE: QK[kv_outer_start] -> ST_tile
  // (kv_outer_start > 0 only when SWA clip elides leading chunks)
  // ============================================================
  {
    payloadK.set_y(TRANSLATE_KV_ROW(kv_chunk_origin + sg_i * KV_PER_SG));
    payloadK.set_x(kvGlobalX);
    simd<uint16_t, 256> K_both_u16 = __ESIMD_ENS::lsc_load_2d<uint16_t, 16, 16, 1, false, false,
      __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadK);

    #pragma unroll
    for (int d = 0; d < HD_BLKS; d++) {
      if constexpr (!IS_PAGED) {
        // Vpf prefetch walks contiguous V rows — skip under IS_PAGED since
        // the paged V pool requires block_table indirection. Minor cache
        // miss on real V load, amortized across KV_CHUNK.
        payloadVpf.set_y((d >> 1) * 16);
        payloadVpf.set_x(kvGlobalX / 2 + sg_i * 16 + (d & 1) * 8);
        __ESIMD_ENS::lsc_prefetch_2d<uint32_t, 8, 16, 1, false, false,
          __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadVpf);
      }

      auto K_both = K_both_u16.bit_cast_view<bf16>();
      simd<bf16, 128> K_sb0(K_both.select<128, 1>(0).data());
      simd<bf16, 128> K_sb1(K_both.select<128, 1>(128).data());

      uint32_t q_slm_off0 = Q_SLM_BASE + (d * Q_TILES + sg_j * Q_PAIRS + 0) * 512;
      uint32_t q_slm_off1 = Q_SLM_BASE + (d * Q_TILES + sg_j * Q_PAIRS + 1) * 512;

      simd<bf16, 256> Q_vnni0, Q_vnni1;
      Q_vnni0.template bit_cast_view<uint32_t>().select<64, 1>(0) =
        slm_block_load<uint32_t, 64>(q_slm_off0);
      Q_vnni0.template bit_cast_view<uint32_t>().select<64, 1>(64) =
        slm_block_load<uint32_t, 64>(q_slm_off0 + 256);
      Q_vnni1.template bit_cast_view<uint32_t>().select<64, 1>(0) =
        slm_block_load<uint32_t, 64>(q_slm_off1);
      Q_vnni1.template bit_cast_view<uint32_t>().select<64, 1>(64) =
        slm_block_load<uint32_t, 64>(q_slm_off1 + 256);

      { auto acc = ST_tile.select<128, 1>(0);
        acc = dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(acc.data()), simd<bf16, 256>(Q_vnni0.data()), K_sb0); }
      { auto acc = ST_tile.select<128, 1>(128);
        acc = dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(acc.data()), simd<bf16, 256>(Q_vnni0.data()), K_sb1); }
      { auto acc = ST_tile.select<128, 1>(256);
        acc = dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(acc.data()), simd<bf16, 256>(Q_vnni1.data()), K_sb0); }
      { auto acc = ST_tile.select<128, 1>(384);
        acc = dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(acc.data()), simd<bf16, 256>(Q_vnni1.data()), K_sb1); }

      if (d < HD_BLKS - 1) {
        payloadK.set_x(kvGlobalX + (d + 1) * 16);
        K_both_u16 = __ESIMD_ENS::lsc_load_2d<uint16_t, 16, 16, 1, false, false,
          __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadK);
      }
    }
  }
  } // end if (kv_outer_start < kvOuterLoops) — degenerate-SWA prologue gate

  // ============================================================
  // OUTER LOOP — starts at kv_outer_start (SWA window-clip lower bound;
  // 0 when window_len <= 0). The kvOuterLoops upper bound is unchanged
  // (still based on kvSeqLen + IS_CAUSAL last-q cap above).
  // ============================================================
  for (int32_t outerIter = kv_outer_start; outerIter < kvOuterLoops; outerIter++) {
    uint32_t kv_start = outerIter * KV_CHUNK;
    uint32_t kv_row = kv_start + sg_i * KV_PER_SG;

    // Score scale (log2-base for exp2).
    ST_tile *= attnScoreMul;

    // ---- Boundary mask (always): zero out KV > kvSeqLen - 1 ----
    if (outerIter == kvOuterLoops - 1) {
      uint32_t kv_base = kv_start + sg_i * KV_PER_SG;
      #pragma unroll
      for (int qp = 0; qp < Q_PAIRS; qp++) {
        #pragma unroll
        for (int kv = 0; kv < 8; kv++) {
          if (kv_base + kv >= kvSeqLen)
            ST_tile.select<16, 1>(qp * 256 + kv * 16) = FP32_MIN;
          if (kv_base + 8 + kv >= kvSeqLen)
            ST_tile.select<16, 1>(qp * 256 + 128 + kv * 16) = FP32_MIN;
        }
      }
    }

    // ---- CAUSAL MASK ----
    // ST_tile layout: [Q_PAIRS=2][KV_PER_SG=16][Q_ROWS*Q_GRPS_PER_QP=16]
    //   qp = 0,1  → two qh tiles per this sg_j
    //   kv_idx = 0..15: kv_base + kv_idx, where kv_base = kv_start + sg_i*16
    //            (first half: kv=0..7; second half: kv+8 at slot 128+kv*16)
    //   row slot (inside the 16): corresponds to Q rows owned by sg_j & qp:
    //            sg_j * 32 + qp * 16 + [0..15]
    if constexpr (IS_CAUSAL) {
      uint32_t kv_base = kv_start + sg_i * KV_PER_SG;
      // Q absolute-position vector for the 16 Q-rows of (sg_j, qp).
      // absolute pos = local_q_row + causal_offset (= kv_len - q_len).
      #pragma unroll
      for (int qp = 0; qp < Q_PAIRS; qp++) {
        simd<int32_t, 16> q_pos;
        int32_t q_row_base = (int32_t)qGlobalY + sg_j * 32 + qp * 16 + causal_offset;
        #pragma unroll
        for (int r = 0; r < 16; r++) q_pos[r] = q_row_base + r;

        #pragma unroll
        for (int kv = 0; kv < 8; kv++) {
          int32_t k0 = (int32_t)(kv_base + kv);
          int32_t k1 = (int32_t)(kv_base + 8 + kv);
          simd<int32_t, 16> vk0(k0);
          simd<int32_t, 16> vk1(k1);
          auto mask0 = vk0 > q_pos;
          auto mask1 = vk1 > q_pos;
          ST_tile.select<16, 1>(qp * 256 + kv * 16).merge(FP32_MIN, mask0);
          ST_tile.select<16, 1>(qp * 256 + 128 + kv * 16).merge(FP32_MIN, mask1);
        }
      }
    }

    // ---- SWA BAND-MASK (lower bound) ----
    // window_len > 0 enables the lower edge of the band:
    //   kv_pos < q_pos - window_len + 1  →  -INF
    // Combined with the IS_CAUSAL upper edge (kv_pos > q_pos), this
    // produces the lower-tri band of width window_len that Gemma 4
    // SWA layers expect (sliding_window = 1024). For prefills with
    // q_len ≤ window_len the band check fires only on q rows whose
    // absolute position exceeds window_len — short prompts (≤ 1024)
    // see no masking and the kernel matches the causal-only path.
    if (window_len > 0) {
      uint32_t kv_base = kv_start + sg_i * KV_PER_SG;
      const int32_t wl = window_len;
      #pragma unroll
      for (int qp = 0; qp < Q_PAIRS; qp++) {
        simd<int32_t, 16> kv_lo;
        int32_t q_row_base = (int32_t)qGlobalY + sg_j * 32 + qp * 16 + causal_offset;
        #pragma unroll
        for (int r = 0; r < 16; r++) kv_lo[r] = q_row_base + r - wl + 1;

        #pragma unroll
        for (int kv = 0; kv < 8; kv++) {
          int32_t k0 = (int32_t)(kv_base + kv);
          int32_t k1 = (int32_t)(kv_base + 8 + kv);
          simd<int32_t, 16> vk0(k0);
          simd<int32_t, 16> vk1(k1);
          auto mask0 = vk0 < kv_lo;
          auto mask1 = vk1 < kv_lo;
          ST_tile.select<16, 1>(qp * 256 + kv * 16).merge(FP32_MIN, mask0);
          ST_tile.select<16, 1>(qp * 256 + 128 + kv * 16).merge(FP32_MIN, mask1);
        }
      }
    }

    simd<float, 32> local_max;
    #pragma unroll
    for (int qp = 0; qp < Q_PAIRS; qp++) {
      local_max.select<16, 1>(qp * 16) = ST_tile.select<16, 1>(qp * 256);
      #pragma unroll
      for (int kv = 1; kv < 8; kv++)
        local_max.select<16, 1>(qp * 16) = __ESIMD_NS::max<float, 16, float>(
          local_max.select<16, 1>(qp * 16),
          ST_tile.select<16, 1>(qp * 256 + kv * 16));
      #pragma unroll
      for (int kv = 0; kv < 8; kv++)
        local_max.select<16, 1>(qp * 16) = __ESIMD_NS::max<float, 16, float>(
          local_max.select<16, 1>(qp * 16),
          ST_tile.select<16, 1>(qp * 256 + 128 + kv * 16));
    }

    #pragma unroll
    for (int qp = 0; qp < Q_PAIRS; qp++) {
      uint32_t q_base = sg_j * 32 + qp * 16;
      slm_block_store<float, 16>(MAX_SLM_BASE + (sg_i * 128 + q_base) * 4,
        local_max.select<16, 1>(qp * 16));
    }

    // SLM visibility fence (r2r determinism). The named barrier below only
    // orders thread *execution* via the GTWY message gateway; it does NOT
    // drain the LSC/SLM store pipeline. Without this fence a consumer thread's
    // MAX_SLM load (line ~593) can race ahead of a producer's store commit and
    // read a stale value left over from a prior iteration/launch (slm_init does
    // not zero SLM) — scheduling-dependent, so the same Q/K/V produce differing
    // output run-to-run. Fencing here commits every producer's MAX_SLM stores
    // before it signals arrival, so `wait` (all 32 arrived) implies all stores
    // are visible to the subsequent global-max reduction.
    __ESIMD_NS::fence<__ESIMD_NS::fence_mask::global_coherent_fence |
                      __ESIMD_NS::fence_mask::local_barrier>();
    __esimd_nbarrier_arrive(0, 0, 32, 32);

    if (outerIter < kvOuterLoops - 1) {
      uint32_t next_kv_start = (outerIter + 1) * KV_CHUNK;
      uint32_t next_kv_row = next_kv_start + sg_i * KV_PER_SG;

      ST_next = 0;

      payloadK.set_y(TRANSLATE_KV_ROW(next_kv_row));
      payloadK.set_x(kvGlobalX);
      simd<uint16_t, 256> K_both_u16 = __ESIMD_ENS::lsc_load_2d<uint16_t, 16, 16, 1, false, false,
        __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadK);

      #pragma unroll
      for (int d = 0; d < HD_BLKS; d++) {
        if constexpr (!IS_PAGED) {
          payloadVpf.set_y(next_kv_start + (d >> 1) * 16);
          payloadVpf.set_x(kvGlobalX / 2 + sg_i * 16 + (d & 1) * 8);
          __ESIMD_ENS::lsc_prefetch_2d<uint32_t, 8, 16, 1, false, false,
            __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadVpf);
        }

        auto K_both = K_both_u16.bit_cast_view<bf16>();
        simd<bf16, 128> K_sb0(K_both.select<128, 1>(0).data());
        simd<bf16, 128> K_sb1(K_both.select<128, 1>(128).data());

        uint32_t q_slm_off0 = Q_SLM_BASE + (d * Q_TILES + sg_j * Q_PAIRS + 0) * 512;
        uint32_t q_slm_off1 = Q_SLM_BASE + (d * Q_TILES + sg_j * Q_PAIRS + 1) * 512;

        simd<bf16, 256> Q_vnni0, Q_vnni1;
        Q_vnni0.template bit_cast_view<uint32_t>().select<64, 1>(0) =
          slm_block_load<uint32_t, 64>(q_slm_off0);
        Q_vnni0.template bit_cast_view<uint32_t>().select<64, 1>(64) =
          slm_block_load<uint32_t, 64>(q_slm_off0 + 256);
        Q_vnni1.template bit_cast_view<uint32_t>().select<64, 1>(0) =
          slm_block_load<uint32_t, 64>(q_slm_off1);
        Q_vnni1.template bit_cast_view<uint32_t>().select<64, 1>(64) =
          slm_block_load<uint32_t, 64>(q_slm_off1 + 256);

        { auto acc = ST_next.select<128, 1>(0);
          acc = dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(acc.data()), simd<bf16, 256>(Q_vnni0.data()), K_sb0); }
        { auto acc = ST_next.select<128, 1>(128);
          acc = dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(acc.data()), simd<bf16, 256>(Q_vnni0.data()), K_sb1); }
        { auto acc = ST_next.select<128, 1>(256);
          acc = dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(acc.data()), simd<bf16, 256>(Q_vnni1.data()), K_sb0); }
        { auto acc = ST_next.select<128, 1>(384);
          acc = dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(acc.data()), simd<bf16, 256>(Q_vnni1.data()), K_sb1); }

        if (d < HD_BLKS - 1) {
          payloadK.set_x(kvGlobalX + (d + 1) * 16);
          K_both_u16 = __ESIMD_ENS::lsc_load_2d<uint16_t, 16, 16, 1, false, false,
            __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadK);
        }
      }
    }

    __esimd_nbarrier(0, 0, 32);  // wait: max sync complete

    simd<float, 32> global_max = FP32_MIN;
    #pragma unroll
    for (int si = 0; si < 8; si++) {
      #pragma unroll
      for (int qp = 0; qp < Q_PAIRS; qp++) {
        uint32_t q_base = sg_j * 32 + qp * 16;
        simd<float, 16> m = slm_block_load<float, 16>(MAX_SLM_BASE + (si * 128 + q_base) * 4);
        global_max.select<16, 1>(qp * 16) = __ESIMD_NS::max<float, 16, float>(
          global_max.select<16, 1>(qp * 16), m);
      }
    }
    global_max = __ESIMD_NS::max<float, 32, float>(global_max, fp32_max);

    delta = __ESIMD_NS::exp2<float, 32, float>(fp32_max - global_max);
    fp32_max = global_max;

    simd<float, 32> local_sum = 0;
    simd<bf16, 256> ST_bf16_0;
    simd<bf16, 256> ST_bf16_1;

    {
      simd<float, 16> gm = global_max.select<16, 1>(0);
      #pragma unroll
      for (int kv = 0; kv < 8; kv++) {
        simd<float, 16> s = __ESIMD_NS::exp2<float, 16, float>(
          ST_tile.select<16, 1>(kv * 16) - gm);
        ST_bf16_0.select<16, 1>(kv * 16) = s;
        local_sum.select<16, 1>(0) += s;
      }
      #pragma unroll
      for (int kv = 0; kv < 8; kv++) {
        simd<float, 16> s = __ESIMD_NS::exp2<float, 16, float>(
          ST_tile.select<16, 1>(128 + kv * 16) - gm);
        ST_bf16_0.select<16, 1>(128 + kv * 16) = s;
        local_sum.select<16, 1>(0) += s;
      }
    }
    {
      simd<float, 16> gm = global_max.select<16, 1>(16);
      #pragma unroll
      for (int kv = 0; kv < 8; kv++) {
        simd<float, 16> s = __ESIMD_NS::exp2<float, 16, float>(
          ST_tile.select<16, 1>(256 + kv * 16) - gm);
        ST_bf16_1.select<16, 1>(kv * 16) = s;
        local_sum.select<16, 1>(16) += s;
      }
      #pragma unroll
      for (int kv = 0; kv < 8; kv++) {
        simd<float, 16> s = __ESIMD_NS::exp2<float, 16, float>(
          ST_tile.select<16, 1>(256 + 128 + kv * 16) - gm);
        ST_bf16_1.select<16, 1>(128 + kv * 16) = s;
        local_sum.select<16, 1>(16) += s;
      }
    }

    // S scatter (unchanged layout, just bf16 payload).
    #pragma unroll
    for (int qp = 0; qp < Q_PAIRS; qp++) {
      auto& ST_bf16 = (qp == 0) ? ST_bf16_0 : ST_bf16_1;
      simd<uint16_t, 256> ST_bf16_u16 = ST_bf16.template bit_cast_view<uint16_t>();

      uint32_t tile_addr_qh0 = S_SLM_BASE + (sg_i * 16 + sg_j * Q_GRPS + qp * 2 + 0) * 256;
      uint32_t tile_addr_qh1 = S_SLM_BASE + (sg_i * 16 + sg_j * Q_GRPS + qp * 2 + 1) * 256;

      simd<uint32_t, 16> q_offsets;
      #pragma unroll
      for (int q = 0; q < 8; q++)
        q_offsets[q] = tile_addr_qh0 + q * 32;
      #pragma unroll
      for (int q = 0; q < 8; q++)
        q_offsets[8 + q] = tile_addr_qh1 + q * 32;

      #pragma unroll
      for (int kg = 0; kg < 4; kg++) {
        int kv_base = kg * 4;
        simd<uint32_t, 16> packed0 =
          simd<uint32_t, 16>(ST_bf16_u16.select<16, 1>((kv_base + 0) * 16)) |
          (simd<uint32_t, 16>(ST_bf16_u16.select<16, 1>((kv_base + 1) * 16)) << 16);
        simd<uint32_t, 16> packed1 =
          simd<uint32_t, 16>(ST_bf16_u16.select<16, 1>((kv_base + 2) * 16)) |
          (simd<uint32_t, 16>(ST_bf16_u16.select<16, 1>((kv_base + 3) * 16)) << 16);
        simd<uint32_t, 32> data;
        data.select<16, 1>(0) = packed0;
        data.select<16, 1>(16) = packed1;
        __ESIMD_ENS::lsc_slm_scatter<uint32_t, 2, __ESIMD_ENS::lsc_data_size::u32, 16>(
          q_offsets + kv_base * 2, data);
      }
    }

    // SLM visibility fence (r2r determinism) — same rationale as the MAX fence
    // above. Commits every producer's S_SLM scatter before signalling arrival so
    // the S×V reads (lines ~717/767, gated only by the GTWY named barrier) never
    // observe a stale softmax weight from a prior iteration.
    __ESIMD_NS::fence<__ESIMD_NS::fence_mask::global_coherent_fence |
                      __ESIMD_NS::fence_mask::local_barrier>();
    __esimd_nbarrier_arrive(0, 0, 32, 32);

    fp32_sum = fp32_sum * delta + local_sum;

    uint32_t kpf_row = kv_row + 2 * KV_CHUNK;

    uint32_t vRow0 = kv_start;
    payloadV.set_y(TRANSLATE_KV_ROW(vRow0));
    payloadV.set_x(kvGlobalX + sg_i * 32);
    simd<uint16_t, 256> V_vnni0_u16 = __ESIMD_ENS::lsc_load_2d<uint16_t, 16, 16, 1, false, true,
      __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadV);

    payloadV.set_x(kvGlobalX + sg_i * 32 + 16);
    simd<uint16_t, 256> V_vnni1_u16 = __ESIMD_ENS::lsc_load_2d<uint16_t, 16, 16, 1, false, true,
      __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadV);

    payloadKpf.set_y(TRANSLATE_KV_ROW(kpf_row));
    payloadKpf.set_x(kvGlobalX);
    __ESIMD_ENS::lsc_prefetch_2d<uint16_t, 16, 16, 1, false, false,
      __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadKpf);
    payloadKpf.set_x(kvGlobalX + 16);
    __ESIMD_ENS::lsc_prefetch_2d<uint16_t, 16, 16, 1, false, false,
      __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadKpf);

    #pragma unroll
    for (int qg = 0; qg < Q_GRPS; qg++) {
      #pragma unroll
      for (int db = 0; db < D_BLKS_PER_SG; db++) {
        #pragma unroll
        for (int q = 0; q < Q_ROWS; q++) {
          float d = delta[qg * Q_ROWS + q];
          A_tile.select<16, 1>((qg * D_BLKS_PER_SG + db) * 128 + q * 16) *= d;
        }
      }
    }

    __esimd_nbarrier(0, 0, 32);  // wait: S sync complete

    {
      uint32_t s_base = S_SLM_BASE + sg_j * Q_GRPS * 256;
      simd<bf16, 128> S0, S1, S2, S3;
      S0.template bit_cast_view<uint32_t>() = slm_block_load<uint32_t, 64>(s_base);
      S1.template bit_cast_view<uint32_t>() = slm_block_load<uint32_t, 64>(s_base + 256);
      S2.template bit_cast_view<uint32_t>() = slm_block_load<uint32_t, 64>(s_base + 512);
      S3.template bit_cast_view<uint32_t>() = slm_block_load<uint32_t, 64>(s_base + 768);

      auto V_vnni0 = V_vnni0_u16.bit_cast_view<bf16>();
      auto V_vnni1 = V_vnni1_u16.bit_cast_view<bf16>();

      { auto acc = A_tile.select<128, 1>(0 * 128);
        acc = dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(acc.data()), simd<bf16, 256>(V_vnni0.data()), simd<bf16, 128>(S0.data())); }
      { auto acc = A_tile.select<128, 1>(1 * 128);
        acc = dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(acc.data()), simd<bf16, 256>(V_vnni1.data()), simd<bf16, 128>(S0.data())); }
      { auto acc = A_tile.select<128, 1>(2 * 128);
        acc = dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(acc.data()), simd<bf16, 256>(V_vnni0.data()), simd<bf16, 128>(S1.data())); }
      { auto acc = A_tile.select<128, 1>(3 * 128);
        acc = dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(acc.data()), simd<bf16, 256>(V_vnni1.data()), simd<bf16, 128>(S1.data())); }
      { auto acc = A_tile.select<128, 1>(4 * 128);
        acc = dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(acc.data()), simd<bf16, 256>(V_vnni0.data()), simd<bf16, 128>(S2.data())); }
      { auto acc = A_tile.select<128, 1>(5 * 128);
        acc = dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(acc.data()), simd<bf16, 256>(V_vnni1.data()), simd<bf16, 128>(S2.data())); }
      { auto acc = A_tile.select<128, 1>(6 * 128);
        acc = dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(acc.data()), simd<bf16, 256>(V_vnni0.data()), simd<bf16, 128>(S3.data())); }
      { auto acc = A_tile.select<128, 1>(7 * 128);
        acc = dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(acc.data()), simd<bf16, 256>(V_vnni1.data()), simd<bf16, 128>(S3.data())); }
    }

    #pragma unroll
    for (int kv_blk = 1; kv_blk < KV_BLKS; kv_blk++) {
      uint32_t vRow = kv_start + kv_blk * 16;

      payloadV.set_y(TRANSLATE_KV_ROW(vRow));
      payloadV.set_x(kvGlobalX + sg_i * 32);
      V_vnni0_u16 = __ESIMD_ENS::lsc_load_2d<uint16_t, 16, 16, 1, false, true,
        __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadV);

      payloadV.set_x(kvGlobalX + sg_i * 32 + 16);
      V_vnni1_u16 = __ESIMD_ENS::lsc_load_2d<uint16_t, 16, 16, 1, false, true,
        __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadV);

      payloadKpf.set_y(TRANSLATE_KV_ROW(kpf_row));
      payloadKpf.set_x(kvGlobalX + (kv_blk * 2) * 16);
      __ESIMD_ENS::lsc_prefetch_2d<uint16_t, 16, 16, 1, false, false,
        __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadKpf);
      payloadKpf.set_x(kvGlobalX + (kv_blk * 2 + 1) * 16);
      __ESIMD_ENS::lsc_prefetch_2d<uint16_t, 16, 16, 1, false, false,
        __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadKpf);

      {
        uint32_t s_base = S_SLM_BASE + (kv_blk * 16 + sg_j * Q_GRPS) * 256;
        simd<bf16, 128> S0, S1, S2, S3;
        S0.template bit_cast_view<uint32_t>() = slm_block_load<uint32_t, 64>(s_base);
        S1.template bit_cast_view<uint32_t>() = slm_block_load<uint32_t, 64>(s_base + 256);
        S2.template bit_cast_view<uint32_t>() = slm_block_load<uint32_t, 64>(s_base + 512);
        S3.template bit_cast_view<uint32_t>() = slm_block_load<uint32_t, 64>(s_base + 768);

        auto V_vnni0 = V_vnni0_u16.bit_cast_view<bf16>();
        auto V_vnni1 = V_vnni1_u16.bit_cast_view<bf16>();

        { auto acc = A_tile.select<128, 1>(0 * 128);
          acc = dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(acc.data()), simd<bf16, 256>(V_vnni0.data()), simd<bf16, 128>(S0.data())); }
        { auto acc = A_tile.select<128, 1>(1 * 128);
          acc = dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(acc.data()), simd<bf16, 256>(V_vnni1.data()), simd<bf16, 128>(S0.data())); }
        { auto acc = A_tile.select<128, 1>(2 * 128);
          acc = dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(acc.data()), simd<bf16, 256>(V_vnni0.data()), simd<bf16, 128>(S1.data())); }
        { auto acc = A_tile.select<128, 1>(3 * 128);
          acc = dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(acc.data()), simd<bf16, 256>(V_vnni1.data()), simd<bf16, 128>(S1.data())); }
        { auto acc = A_tile.select<128, 1>(4 * 128);
          acc = dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(acc.data()), simd<bf16, 256>(V_vnni0.data()), simd<bf16, 128>(S2.data())); }
        { auto acc = A_tile.select<128, 1>(5 * 128);
          acc = dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(acc.data()), simd<bf16, 256>(V_vnni1.data()), simd<bf16, 128>(S2.data())); }
        { auto acc = A_tile.select<128, 1>(6 * 128);
          acc = dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(acc.data()), simd<bf16, 256>(V_vnni0.data()), simd<bf16, 128>(S3.data())); }
        { auto acc = A_tile.select<128, 1>(7 * 128);
          acc = dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(acc.data()), simd<bf16, 256>(V_vnni1.data()), simd<bf16, 128>(S3.data())); }
      }
    }

    ST_tile = ST_next;
  }

  // ============================================================
  // FINAL OUTPUT (bf16 store)
  // ============================================================
  #pragma unroll
  for (int qp = 0; qp < Q_PAIRS; qp++) {
    uint32_t q_base = sg_j * 32 + qp * 16;
    slm_block_store<float, 16>(SUM_SLM_BASE + (sg_i * 128 + q_base) * 4,
      fp32_sum.select<16, 1>(qp * 16));
  }

  barrier();

  simd<float, 32> total_sum = 0;
  #pragma unroll
  for (int si = 0; si < 8; si++) {
    #pragma unroll
    for (int qp = 0; qp < Q_PAIRS; qp++) {
      uint32_t q_base = sg_j * 32 + qp * 16;
      total_sum.select<16, 1>(qp * 16) += slm_block_load<float, 16>(
        SUM_SLM_BASE + (si * 128 + q_base) * 4);
    }
  }

  simd<float, 32> inv_sum;
  inv_sum.select<16, 1>(0)  = __ESIMD_NS::inv<float, 16>(total_sum.select<16, 1>(0));
  inv_sum.select<16, 1>(16) = __ESIMD_NS::inv<float, 16>(total_sum.select<16, 1>(16));

  uint32_t d_start = sg_i * D_BLKS_PER_SG * 16;
  simd<float, 32> alphaV;
  alphaV.select<16, 1>(0)  = block_load<float, 16>((float*)normAlpha + headIdx * HD + d_start);
  alphaV.select<16, 1>(16) = block_load<float, 16>((float*)normAlpha + headIdx * HD + d_start + 16);

  uint32_t outW = headQ * HD * sizeof(uint16_t) - 1;
  uint32_t outH = activationLength - 1;
  __ESIMD_ENS::config_2d_mem_access<uint16_t, 16, 8, 1> payloadO(
    (uint16_t*)out, outW, outH, outW, 0, 0);

  // Causal under-length guard: the Q row must be < activationLength. For rows
  // past the end of the Q length, we still would store but they are out of the
  // surface's row bound — lsc_store_2d clamps to heightQ so the trailing rows
  // are just discarded.
  #pragma unroll
  for (int qg = 0; qg < Q_GRPS; qg++) {
    #pragma unroll
    for (int db = 0; db < D_BLKS_PER_SG; db++) {
      simd<float, 128> fOut = A_tile.select<128, 1>((qg * D_BLKS_PER_SG + db) * 128);
      simd<float, 16> alpha = alphaV.select<16, 1>(db * 16);

      #pragma unroll
      for (int q = 0; q < Q_ROWS; q++) {
        float inv = inv_sum[qg * Q_ROWS + q];
        fOut.select<16, 1>(q * 16) *= (alpha * inv);
      }

      simd<bf16, 128> outTile = fOut;
      simd<uint16_t, 128> outTile_u16 = outTile.template bit_cast_view<uint16_t>();
      payloadO.set_x(headIdx * HD + d_start + db * 16);
      payloadO.set_y(qGlobalY + sg_j * 32 + qg * Q_ROWS);
      __ESIMD_ENS::lsc_store_2d<uint16_t, 16, 8, 1,
        __ESIMD_ENS::cache_hint::write_back, __ESIMD_ENS::cache_hint::write_back>(payloadO, outTile_u16);
    }
  }
}
