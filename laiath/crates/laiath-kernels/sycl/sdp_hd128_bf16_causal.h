// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// BF16 HD=128 GQA Flash Attention (prefill) with causal masking — flat or paged K/V.
//
// HD=128 sibling of `sdp_hd256_bf16_causal.h` (Llama-arch MiniCPM5-2B: 16 Q heads /
// 2 KV heads, head_dim 128). Same algorithm, same 32-thread work-group (8 sg_i x 4
// sg_j), same SLM barrier/fence protocol and same paged-row translation (including
// the speculative-prefetch page-index clamp) as the HD=256 kernel; only the head-dim
// dependent pieces change:
//   * HD_BLKS = 8 (QK^T DPAS loop over 8 d-blocks of 16).
//   * D_BLKS_PER_SG = 1: in the S x V phase each sg_i owns 16 output columns
//     (8 sg_i x 16 = 128) instead of 32, so A_tile is 4 x 128 fp32 (was 4 x 256).
//   * Cooperative Q load: 64 tiles of [16 q x 16 d] -> 2 tiles per thread (was 4).
//   * SLM: Q 32 KB + S 32 KB + MAX 4 KB + SUM 4 KB = 72 KB (was 104 KB).
//   * Score scale 1/sqrt(128).
//
// Why a sibling header and not a parameterised HD=256 kernel or the generic
// `esimd_attention.cpp` DPAS path (plan.md "Reuse before new kernel"):
//   * The HD=256 kernel bakes HD into its thread->column ownership (sg_i owns 32
//     columns = 2 d-blocks), its Q cooperative-load split and its K-prefetch
//     schedule (2 d-blocks per kv_blk). Templating it on HD would recompile the
//     Qwen3.5/3.6 + Gemma4 production kernel (byte-stability ULTs pin its output),
//     so the HD=256 header stays byte-unchanged and this file carries HD=128.
//   * `laiath_gqa_attention_prefill_dpas*` (esimd_attention.cpp) accepts HD 128 but
//     is the slow tier: one 8-row work-item per (head, m-tile), f32 Q/K/V converted
//     element-by-element to fp16 (bf16 range lost), an 8 KB private O_acc array
//     (sized for HD 256), and no causal early exit (every Q tile walks all seq_k),
//     i.e. ~2x the work at 131072 tokens on top of the per-tile inefficiency.
//
// Shapes:
//   Q:  [q_len, headQ, 128]  bf16 token-major
//   K:  [kv_len, headKv, 128] bf16 (flat)  |  pool layer slice [pool_rows, headKv, 128] (paged)
//   V:  same as K
//   O:  [q_len, headQ, 128]  bf16
//   normAlpha: [headQ, 128] f32 (all-ones for plain SDP)
//   Chunked prefill: Q row i has absolute position (kv_len - q_len) + i and attends
//   KV[0 .. kv_len - q_len + i] (history unmasked, current chunk causal).
//
// Grid: nd_range<2>({32 * headQ, (q_len + 127) / 128}, {32, 1}), doubleGRF.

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

// HD is a template parameter only so a wrong instantiation fails to compile
// (negative-control build: -DLAIATH_SDP_HD128_NEGCTL instantiates HD=120 in
// sdp_hd128_bf16_causal_lgrf.cpp and must hit the static_assert below). The work
// split is derived for exactly HD=128; any other value is rejected.
//
// EXT = true (Inkling2-loop attention, `laiath_esimd_sdp_hd128_bf16_relbias_sink*`):
// every addition sits under `if constexpr (EXT)`, so the EXT = false instantiations
// (MiniCPM5 callers) keep their code path. With EXT:
//   * relStates [q_len, headQ, 16] f32 (null = no bias) and relProj [relExtent][16]
//     f32 (ggml `attn_rel_bias` memory order, n_rel fastest): the additive score
//     bias(q, h, k) = sum_r relStates[q,h,r] * relProj[q_pos - k_pos][r] for
//     0 <= q_pos - k_pos < relExtent, 0 otherwise. Added after the 1/sqrt(128)
//     scale, unscaled (log2 domain: relStates are staged x LOG2E into SLM).
//     relStates are staged transposed rsT[r][q_local] (16 x 128 f32 = 8 KB SLM).
//   * sinkLogit [q_len, headQ] f32 (null = no sink): one extra zero-value logit per
//     (query, head), unscaled. Folded in as the initial online-softmax state
//     (running max = sink, sg_i 0 partial sum = 1), so it costs no extra pass.
//   * window > 0: sliding window, key allowed iff q_pos - k_pos < window; the KV
//     chunk loop starts at the first chunk any Q row of the WG can see.
template<uint32_t HD, bool IS_CAUSAL, bool IS_PAGED, bool EXT = false>
ESIMD_INLINE void sdpHd128Bf16Causal(
    uint8_t* qState,        // [q_len, headQ, HD]  bf16
    uint8_t* kState,        // [kv_len, headKv, HD] bf16 (flat) / pool layer slice (paged)
    uint8_t* vState,        // [kv_len, headKv, HD] bf16 (flat) / pool layer slice (paged)
    uint8_t* normAlpha,     // [headQ, HD] f32
    uint8_t* out,           // [q_len, headQ, HD]  bf16
    uint32_t activationLength,   // q_len
    uint32_t kvSeqLen,
    uint32_t headQ,
    uint32_t headKv,
    sycl::nd_item<2>& ndi,
    const int32_t* block_table = nullptr,
    uint32_t page_size = 0,
    uint32_t total_pool_rows = 0,
    const float* relStates = nullptr,   // EXT only
    const float* relProj = nullptr,     // EXT only
    uint32_t relExtent = 0,             // EXT only
    const float* sinkLogit = nullptr,   // EXT only
    uint32_t window = 0) {              // EXT only

  static_assert(HD == 128,
      "sdpHd128Bf16Causal: the thread/column split (8 sg_i x 16 cols, 8 d-blocks) is derived for HD=128 only");

  constexpr float INV_SQRT_HD = 0.08838834764831845f;   // 1/sqrt(128)
  constexpr float LOG2E = sycl::ext::intel::esimd::detail::log2e;
  constexpr float attnScoreMul = INV_SQRT_HD * LOG2E;
  constexpr uint32_t HD_BLKS = HD / 16;   // 8
  constexpr uint32_t Q_ROWS = 8;
  constexpr uint32_t WG_Q_ROWS = 128;
  constexpr uint32_t KV_CHUNK = 128;
  constexpr uint32_t KV_PER_SG = 16;
  constexpr uint32_t KV_BLKS = 8;
  constexpr uint32_t Q_PAIRS = 2;
  constexpr uint32_t Q_TILES = 8;
  constexpr uint32_t Q_GRPS = 4;
  constexpr uint32_t N_SG_I = 8;
  constexpr uint32_t D_BLKS_PER_SG = HD / (N_SG_I * 16);   // 1
  constexpr uint32_t Q_TILES_TOTAL = HD_BLKS * Q_TILES;    // 64 tiles of 512 B
  constexpr uint32_t Q_TILES_PER_THREAD = Q_TILES_TOTAL / 32;  // 2
  static_assert(D_BLKS_PER_SG == 1, "HD=128 split: one 16-col d-block per sg_i");
  static_assert(Q_TILES_PER_THREAD * 32 == Q_TILES_TOTAL, "Q tiles split evenly over 32 threads");

  constexpr uint32_t Q_SLM_BASE   = 0x00000;                         // 64 x 512 B = 32 KB
  constexpr uint32_t S_SLM_BASE   = Q_SLM_BASE + Q_TILES_TOTAL * 512; // 0x08000, 128 x 256 B = 32 KB
  constexpr uint32_t MAX_SLM_BASE = S_SLM_BASE + 0x8000;             // 0x10000, 8 x 128 x 4 B = 4 KB
  constexpr uint32_t SUM_SLM_BASE = MAX_SLM_BASE + 0x1000;           // 0x11000, 4 KB
  constexpr uint32_t TOTAL_SLM    = SUM_SLM_BASE + 0x1000;           // 0x12000 = 72 KB
  static_assert(S_SLM_BASE == 0x8000 && TOTAL_SLM == 0x12000, "HD=128 SLM map");
  // EXT: rsT[16 r][128 q] f32 after the base map (8 KB) -> 80 KB.
  constexpr uint32_t N_REL        = 16;
  constexpr uint32_t RS_SLM_BASE  = TOTAL_SLM;                       // 0x12000
  constexpr uint32_t TOTAL_SLM_K  = EXT ? (RS_SLM_BASE + N_REL * WG_Q_ROWS * 4) : TOTAL_SLM;
  static_assert(!EXT || TOTAL_SLM_K == 0x14000, "HD=128 EXT SLM map (80 KB)");
  static_assert(!EXT || IS_CAUSAL, "EXT (rel bias / sink / window) is causal only");

  __ESIMD_NS::slm_init(TOTAL_SLM_K);
  __esimd_nbarrier_init(1);

  int32_t tid = ndi.get_local_id(0);
  int32_t sg_i = tid & 7;
  int32_t sg_j = tid >> 3;
  int32_t headIdx = ndi.get_group(0);
  int32_t qBlock = ndi.get_group(1);

  int32_t groupSize = headQ / headKv;
  int32_t kvHeadIdx = headIdx / groupSize;

  uint32_t widthInByteQ  = headQ  * HD * sizeof(uint16_t) - 1;
  uint32_t widthInByteKV = headKv * HD * sizeof(uint16_t) - 1;
  uint32_t heightQ  = activationLength - 1;
  // Paged: surface height spans the physical pool, not the logical kv length.
  uint32_t heightKv = IS_PAGED ? (total_pool_rows - 1) : (kvSeqLen - 1);

  // Paged row translator — identical contract to the HD=256 kernel
  // (sdp_hd256_bf16_causal.h:130-211): the page index of a speculative
  // prefetch past the last logical page is clamped to the last in-window page
  // so no stale/sentinel block_table entry is ever dereferenced.
  const uint32_t n_paged_blocks = IS_PAGED ? (total_pool_rows / page_size) : 0u;
  const uint32_t n_logical_blocks = IS_PAGED
      ? ((kvSeqLen + page_size - 1) / page_size) : 0u;
  const uint32_t pi_max_inwindow = IS_PAGED
      ? ((n_logical_blocks > 0)
            ? ((n_logical_blocks <= n_paged_blocks
                  ? n_logical_blocks : n_paged_blocks) - 1)
            : 0u)
      : 0u;
  #define HD128_TRANSLATE_KV_ROW(abs_kv) \
      (IS_PAGED \
        ? ({ \
            const uint32_t _pi_raw = (abs_kv) / page_size; \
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
  // COOPERATIVE Q LOAD TO SLM: 64 tiles of [16 q x 8 u32 = 16 bf16], 2 per thread.
  // tile_id = d_blk * Q_TILES + q_tile (same SLM layout rule as HD=256).
  // ============================================================
  {
    __ESIMD_ENS::config_2d_mem_access<uint32_t, 8, 16, 1> payloadQ(
      (uint32_t*)qState, widthInByteQ, heightQ, widthInByteQ, 0, 0);

    #pragma unroll
    for (int t = 0; t < (int)Q_TILES_PER_THREAD; t++) {
      int tile_id = tid * Q_TILES_PER_THREAD + t;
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

  // EXT: stage this WG's rel states transposed, rsT[r][q_local] = rs[q,h,r] * LOG2E
  // (rows past q_len = 0). 32 threads x 4 q rows; the barrier below publishes it.
  const bool hasBias = EXT && (relStates != nullptr) && (relProj != nullptr) && (relExtent > 0);
  if constexpr (EXT) {
    if (hasBias) {
      #pragma unroll
      for (int i = 0; i < (int)(WG_Q_ROWS / 32); i++) {
        uint32_t ql = (uint32_t)tid * (WG_Q_ROWS / 32) + i;
        uint32_t qg = qGlobalY + ql;
        simd<float, 16> rv = 0.0f;
        if (qg < activationLength)
          rv = block_load<float, 16>(relStates + ((size_t)qg * headQ + headIdx) * N_REL);
        rv *= LOG2E;
        simd<uint32_t, 16> offs(RS_SLM_BASE + ql * 4, WG_Q_ROWS * 4);   // r stride 512 B
        slm_scatter<float, 16>(offs, rv);
      }
    }
  }

  barrier();

  static_assert(Q_GRPS * D_BLKS_PER_SG * 128 == 512, "A_tile = 4 q-groups x 1 d-block x [8 x 16]");
  simd<float, 512> A_tile = 0;
  simd<float, 512> ST_tile;
  simd<float, 512> ST_next;
  simd<float, 32> fp32_max = FP32_MIN;
  simd<float, 32> fp32_sum = 0;
  simd<float, 32> delta;

  int32_t kvOuterLoops = (kvSeqLen + KV_CHUNK - 1) / KV_CHUNK;

  // Causal offset: Q[0] has absolute position kv_len - q_len (chunked prefill).
  const int32_t causal_offset = (int32_t)(kvSeqLen - activationLength);

  // Early-exit cap under causal: this WG's Q rows need KV only up to its last
  // Q row's absolute position.
  if constexpr (IS_CAUSAL) {
    uint32_t last_q_in_wg = qGlobalY + WG_Q_ROWS - 1;
    if (last_q_in_wg >= activationLength) last_q_in_wg = activationLength - 1;
    int32_t needed = (int32_t)((last_q_in_wg + causal_offset + 1 + KV_CHUNK - 1) / KV_CHUNK);
    if (needed < kvOuterLoops) kvOuterLoops = needed;
  }

  // EXT sink: initial running max = sink logit (log2 domain), and the sink's
  // exp2(sink - max) = 1 is counted once, in the sg_i == 0 partial sum.
  // EXT window: first KV chunk any Q row of this WG can see. iterStart <=
  // chunk(first Q row) <= kvOuterLoops - 1, so the loop is never empty.
  int32_t iterStart = 0;
  if constexpr (EXT) {
    if (sinkLogit != nullptr) {
      simd<uint32_t, 32> qi(qGlobalY + sg_j * 32, 1);
      simd_mask<32> pad = qi >= activationLength;
      qi.merge(activationLength - 1, pad);
      simd<uint32_t, 32> off = (qi * headQ + (uint32_t)headIdx) * 4;
      simd<float, 32> sv = gather<float, 32>(sinkLogit, off);
      sv.merge(0.0f, pad);
      fp32_max = sv * LOG2E;
      if (sg_i == 0) fp32_sum = 1.0f;
    }
    if (window > 0) {
      int32_t lo = (int32_t)qGlobalY + causal_offset - (int32_t)window + 1;
      if (lo > 0) iterStart = lo / (int32_t)KV_CHUNK;
    }
  }
  const uint32_t kv0 = (uint32_t)iterStart * KV_CHUNK;

  __ESIMD_ENS::config_2d_mem_access<uint16_t, 16, 16, 1> payloadK(
    (uint16_t*)kState, widthInByteKV, heightKv, widthInByteKV, kvGlobalX, 0);
  __ESIMD_ENS::config_2d_mem_access<uint16_t, 16, 16, 1> payloadKpf(
    (uint16_t*)kState, widthInByteKV, heightKv, widthInByteKV, kvGlobalX, 0);
  __ESIMD_ENS::config_2d_mem_access<uint16_t, 16, 16, 1> payloadV(
    (uint16_t*)vState, widthInByteKV, heightKv, widthInByteKV, kvGlobalX, 0);
  __ESIMD_ENS::config_2d_mem_access<uint32_t, 8, 16, 1> payloadVpf(
    (uint32_t*)vState, widthInByteKV, heightKv, widthInByteKV, 0, 0);

  ST_tile = 0;

  // kvOuterLoops >= 1 always (kv_len >= 1 and the causal cap is >= 1 because
  // last_q_in_wg + causal_offset >= 0), so the prologue always has a chunk.
  // Prefetch K[0] and K[1].
  {
    uint32_t init_kv_row = kv0 + sg_i * KV_PER_SG;
    payloadKpf.set_y(HD128_TRANSLATE_KV_ROW(init_kv_row));
    #pragma unroll
    for (int d = 0; d < (int)HD_BLKS; d++) {
      payloadKpf.set_x(kvGlobalX + d * 16);
      __ESIMD_ENS::lsc_prefetch_2d<uint16_t, 16, 16, 1, false, false,
        __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadKpf);
    }
    if (kvOuterLoops - iterStart > 1) {
      uint32_t next_kv_row = kv0 + KV_CHUNK + sg_i * KV_PER_SG;
      payloadKpf.set_y(HD128_TRANSLATE_KV_ROW(next_kv_row));
      #pragma unroll
      for (int d = 0; d < (int)HD_BLKS; d++) {
        payloadKpf.set_x(kvGlobalX + d * 16);
        __ESIMD_ENS::lsc_prefetch_2d<uint16_t, 16, 16, 1, false, false,
          __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadKpf);
      }
    }
  }

  // ============================================================
  // PROLOGUE: QK[0] -> ST_tile
  // ============================================================
  {
    payloadK.set_y(HD128_TRANSLATE_KV_ROW(kv0 + sg_i * KV_PER_SG));
    payloadK.set_x(kvGlobalX);
    simd<uint16_t, 256> K_both_u16 = __ESIMD_ENS::lsc_load_2d<uint16_t, 16, 16, 1, false, false,
      __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadK);

    #pragma unroll
    for (int d = 0; d < (int)HD_BLKS; d++) {
      if constexpr (!IS_PAGED) {
        // V prefetch for this sg_i's 16-column slice, rows d*16 .. d*16+15
        // (8 d-steps cover the 128-row chunk).
        payloadVpf.set_y(kv0 + d * 16);
        payloadVpf.set_x(kvGlobalX / 2 + sg_i * 8);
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

      if (d < (int)HD_BLKS - 1) {
        payloadK.set_x(kvGlobalX + (d + 1) * 16);
        K_both_u16 = __ESIMD_ENS::lsc_load_2d<uint16_t, 16, 16, 1, false, false,
          __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadK);
      }
    }
  }

  // ============================================================
  // OUTER LOOP over 128-row KV chunks
  // ============================================================
  for (int32_t outerIter = iterStart; outerIter < kvOuterLoops; outerIter++) {
    uint32_t kv_start = outerIter * KV_CHUNK;
    uint32_t kv_row = kv_start + sg_i * KV_PER_SG;

    ST_tile *= attnScoreMul;

    // ---- EXT rel-pos bias (before the masks, which overwrite masked scores) ----
    // This thread's tile: q = Q0 + qp*16 + r (r = lane), k = kv_row + kvi.
    // dist = q - k spans [Q0 - kv_row - 15, Q0 - kv_row + 31]; P[j] holds
    // relProj[dmin + j][r_comp] (0 outside [0, relExtent)), and lane r of
    // P.select<16,1>(qp*16 + 15 - kvi) is exactly dist(qp, r, kvi).
    if constexpr (EXT) {
      const int32_t Q0 = (int32_t)qGlobalY + sg_j * 32 + causal_offset;
      const int32_t dmin = Q0 - (int32_t)kv_row - 15;
      const int32_t dmax = Q0 - (int32_t)kv_row + 31;
      if (hasBias && dmax >= 0 && dmin < (int32_t)relExtent) {
        simd<int32_t, 48> dist(dmin, 1);
        simd<int32_t, 48> dc = dist;
        dc.merge(0, dist < 0);
        dc.merge((int32_t)relExtent - 1, dist >= (int32_t)relExtent);
        simd_mask<48> outside = dc != dist;
        simd<uint32_t, 48> pOff = simd<uint32_t, 48>(dc) * (N_REL * 4);
        for (int rc = 0; rc < (int)N_REL; rc++) {
          simd<float, 48> P;
          #pragma unroll
          for (int g = 0; g < 3; g++) {
            simd<uint32_t, 16> o = pOff.select<16, 1>(g * 16) + (uint32_t)(rc * 4);
            P.select<16, 1>(g * 16) = gather<float, 16>(relProj, o);
          }
          P.merge(0.0f, outside);
          simd<float, 32> rsv = slm_block_load<float, 32>(
              RS_SLM_BASE + (rc * WG_Q_ROWS + sg_j * 32) * 4);
          #pragma unroll
          for (int qp = 0; qp < (int)Q_PAIRS; qp++) {
            simd<float, 16> rq = rsv.select<16, 1>(qp * 16);
            #pragma unroll
            for (int kvi = 0; kvi < 16; kvi++) {
              ST_tile.select<16, 1>(qp * 256 + (kvi >> 3) * 128 + (kvi & 7) * 16) +=
                  rq * P.select<16, 1>(qp * 16 + 15 - kvi);
            }
          }
        }
      }
    }

    // ---- Boundary mask: KV >= kvSeqLen -> FP32_MIN ----
    if (outerIter == kvOuterLoops - 1) {
      uint32_t kv_base = kv_start + sg_i * KV_PER_SG;
      #pragma unroll
      for (int qp = 0; qp < (int)Q_PAIRS; qp++) {
        #pragma unroll
        for (int kv = 0; kv < 8; kv++) {
          if (kv_base + kv >= kvSeqLen)
            ST_tile.select<16, 1>(qp * 256 + kv * 16) = FP32_MIN;
          if (kv_base + 8 + kv >= kvSeqLen)
            ST_tile.select<16, 1>(qp * 256 + 128 + kv * 16) = FP32_MIN;
        }
      }
    }

    // ---- CAUSAL MASK (absolute positions; layout as HD=256) ----
    if constexpr (IS_CAUSAL) {
      uint32_t kv_base = kv_start + sg_i * KV_PER_SG;
      #pragma unroll
      for (int qp = 0; qp < (int)Q_PAIRS; qp++) {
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

    // ---- EXT sliding-window mask: k_pos + window <= q_pos -> FP32_MIN ----
    // Skipped when this thread's largest distance is inside the window.
    if constexpr (EXT) {
      const int32_t Q0 = (int32_t)qGlobalY + sg_j * 32 + causal_offset;
      if (window > 0 && Q0 + 31 - (int32_t)kv_row >= (int32_t)window) {
        #pragma unroll
        for (int qp = 0; qp < (int)Q_PAIRS; qp++) {
          simd<int32_t, 16> lim(Q0 + qp * 16 - (int32_t)window, 1);   // q_pos - window
          #pragma unroll
          for (int kv = 0; kv < 8; kv++) {
            simd<int32_t, 16> vk0((int32_t)(kv_row + kv));
            simd<int32_t, 16> vk1((int32_t)(kv_row + 8 + kv));
            ST_tile.select<16, 1>(qp * 256 + kv * 16).merge(FP32_MIN, vk0 <= lim);
            ST_tile.select<16, 1>(qp * 256 + 128 + kv * 16).merge(FP32_MIN, vk1 <= lim);
          }
        }
      }
    }

    simd<float, 32> local_max;
    #pragma unroll
    for (int qp = 0; qp < (int)Q_PAIRS; qp++) {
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
    for (int qp = 0; qp < (int)Q_PAIRS; qp++) {
      uint32_t q_base = sg_j * 32 + qp * 16;
      slm_block_store<float, 16>(MAX_SLM_BASE + (sg_i * 128 + q_base) * 4,
        local_max.select<16, 1>(qp * 16));
    }

    // SLM visibility fence before the named-barrier arrive (r2r determinism;
    // same rationale as sdp_hd256_bf16_causal.h:529-539).
    __ESIMD_NS::fence<__ESIMD_NS::fence_mask::global_coherent_fence |
                      __ESIMD_NS::fence_mask::local_barrier>();
    __esimd_nbarrier_arrive(0, 0, 32, 32);

    if (outerIter < kvOuterLoops - 1) {
      uint32_t next_kv_start = (outerIter + 1) * KV_CHUNK;
      uint32_t next_kv_row = next_kv_start + sg_i * KV_PER_SG;

      ST_next = 0;

      payloadK.set_y(HD128_TRANSLATE_KV_ROW(next_kv_row));
      payloadK.set_x(kvGlobalX);
      simd<uint16_t, 256> K_both_u16 = __ESIMD_ENS::lsc_load_2d<uint16_t, 16, 16, 1, false, false,
        __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadK);

      #pragma unroll
      for (int d = 0; d < (int)HD_BLKS; d++) {
        if constexpr (!IS_PAGED) {
          payloadVpf.set_y(next_kv_start + d * 16);
          payloadVpf.set_x(kvGlobalX / 2 + sg_i * 8);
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

        if (d < (int)HD_BLKS - 1) {
          payloadK.set_x(kvGlobalX + (d + 1) * 16);
          K_both_u16 = __ESIMD_ENS::lsc_load_2d<uint16_t, 16, 16, 1, false, false,
            __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadK);
        }
      }
    }

    __esimd_nbarrier(0, 0, 32);  // wait: max sync complete

    simd<float, 32> global_max = FP32_MIN;
    #pragma unroll
    for (int si = 0; si < (int)N_SG_I; si++) {
      #pragma unroll
      for (int qp = 0; qp < (int)Q_PAIRS; qp++) {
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

    // S scatter into SLM: [128 kv x 128 q] bf16, layout identical to HD=256.
    #pragma unroll
    for (int qp = 0; qp < (int)Q_PAIRS; qp++) {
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

    // SLM visibility fence before the S-sync arrive (r2r determinism).
    __ESIMD_NS::fence<__ESIMD_NS::fence_mask::global_coherent_fence |
                      __ESIMD_NS::fence_mask::local_barrier>();
    __esimd_nbarrier_arrive(0, 0, 32, 32);

    fp32_sum = fp32_sum * delta + local_sum;

    uint32_t kpf_row = kv_row + 2 * KV_CHUNK;

    // V tile for kv_blk 0: 16 kv rows x this sg_i's 16 columns (VNNI).
    payloadV.set_y(HD128_TRANSLATE_KV_ROW(kv_start));
    payloadV.set_x(kvGlobalX + sg_i * 16);
    simd<uint16_t, 256> V_vnni0_u16 = __ESIMD_ENS::lsc_load_2d<uint16_t, 16, 16, 1, false, true,
      __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadV);

    // K prefetch for iter+2: one d-block per kv_blk step (8 d-blocks total).
    payloadKpf.set_y(HD128_TRANSLATE_KV_ROW(kpf_row));
    payloadKpf.set_x(kvGlobalX);
    __ESIMD_ENS::lsc_prefetch_2d<uint16_t, 16, 16, 1, false, false,
      __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadKpf);

    #pragma unroll
    for (int qg = 0; qg < (int)Q_GRPS; qg++) {
      #pragma unroll
      for (int q = 0; q < (int)Q_ROWS; q++) {
        float d = delta[qg * Q_ROWS + q];
        A_tile.select<16, 1>(qg * 128 + q * 16) *= d;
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

      { auto acc = A_tile.select<128, 1>(0 * 128);
        acc = dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(acc.data()), simd<bf16, 256>(V_vnni0.data()), simd<bf16, 128>(S0.data())); }
      { auto acc = A_tile.select<128, 1>(1 * 128);
        acc = dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(acc.data()), simd<bf16, 256>(V_vnni0.data()), simd<bf16, 128>(S1.data())); }
      { auto acc = A_tile.select<128, 1>(2 * 128);
        acc = dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(acc.data()), simd<bf16, 256>(V_vnni0.data()), simd<bf16, 128>(S2.data())); }
      { auto acc = A_tile.select<128, 1>(3 * 128);
        acc = dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(acc.data()), simd<bf16, 256>(V_vnni0.data()), simd<bf16, 128>(S3.data())); }
    }

    #pragma unroll
    for (int kv_blk = 1; kv_blk < (int)KV_BLKS; kv_blk++) {
      uint32_t vRow = kv_start + kv_blk * 16;

      payloadV.set_y(HD128_TRANSLATE_KV_ROW(vRow));
      payloadV.set_x(kvGlobalX + sg_i * 16);
      V_vnni0_u16 = __ESIMD_ENS::lsc_load_2d<uint16_t, 16, 16, 1, false, true,
        __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadV);

      payloadKpf.set_y(HD128_TRANSLATE_KV_ROW(kpf_row));
      payloadKpf.set_x(kvGlobalX + kv_blk * 16);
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

        { auto acc = A_tile.select<128, 1>(0 * 128);
          acc = dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(acc.data()), simd<bf16, 256>(V_vnni0.data()), simd<bf16, 128>(S0.data())); }
        { auto acc = A_tile.select<128, 1>(1 * 128);
          acc = dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(acc.data()), simd<bf16, 256>(V_vnni0.data()), simd<bf16, 128>(S1.data())); }
        { auto acc = A_tile.select<128, 1>(2 * 128);
          acc = dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(acc.data()), simd<bf16, 256>(V_vnni0.data()), simd<bf16, 128>(S2.data())); }
        { auto acc = A_tile.select<128, 1>(3 * 128);
          acc = dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(acc.data()), simd<bf16, 256>(V_vnni0.data()), simd<bf16, 128>(S3.data())); }
      }
    }

    ST_tile = ST_next;
  }

  // ============================================================
  // FINAL OUTPUT (bf16 store)
  // ============================================================
  #pragma unroll
  for (int qp = 0; qp < (int)Q_PAIRS; qp++) {
    uint32_t q_base = sg_j * 32 + qp * 16;
    slm_block_store<float, 16>(SUM_SLM_BASE + (sg_i * 128 + q_base) * 4,
      fp32_sum.select<16, 1>(qp * 16));
  }

  barrier();

  simd<float, 32> total_sum = 0;
  #pragma unroll
  for (int si = 0; si < (int)N_SG_I; si++) {
    #pragma unroll
    for (int qp = 0; qp < (int)Q_PAIRS; qp++) {
      uint32_t q_base = sg_j * 32 + qp * 16;
      total_sum.select<16, 1>(qp * 16) += slm_block_load<float, 16>(
        SUM_SLM_BASE + (si * 128 + q_base) * 4);
    }
  }

  simd<float, 32> inv_sum;
  inv_sum.select<16, 1>(0)  = __ESIMD_NS::inv<float, 16>(total_sum.select<16, 1>(0));
  inv_sum.select<16, 1>(16) = __ESIMD_NS::inv<float, 16>(total_sum.select<16, 1>(16));

  uint32_t d_start = sg_i * D_BLKS_PER_SG * 16;
  simd<float, 16> alpha = block_load<float, 16>((float*)normAlpha + headIdx * HD + d_start);

  uint32_t outW = headQ * HD * sizeof(uint16_t) - 1;
  uint32_t outH = activationLength - 1;
  __ESIMD_ENS::config_2d_mem_access<uint16_t, 16, 8, 1> payloadO(
    (uint16_t*)out, outW, outH, outW, 0, 0);

  // Rows past q_len fall outside the surface height and are dropped by the
  // 2D store's bounds clamp.
  #pragma unroll
  for (int qg = 0; qg < (int)Q_GRPS; qg++) {
    simd<float, 128> fOut = A_tile.select<128, 1>(qg * 128);

    #pragma unroll
    for (int q = 0; q < (int)Q_ROWS; q++) {
      float inv = inv_sum[qg * Q_ROWS + q];
      fOut.select<16, 1>(q * 16) *= (alpha * inv);
    }

    simd<bf16, 128> outTile = fOut;
    simd<uint16_t, 128> outTile_u16 = outTile.template bit_cast_view<uint16_t>();
    payloadO.set_x(headIdx * HD + d_start);
    payloadO.set_y(qGlobalY + sg_j * 32 + qg * Q_ROWS);
    __ESIMD_ENS::lsc_store_2d<uint16_t, 16, 8, 1,
      __ESIMD_ENS::cache_hint::write_back, __ESIMD_ENS::cache_hint::write_back>(payloadO, outTile_u16);
  }
  #undef HD128_TRANSLATE_KV_ROW
}
