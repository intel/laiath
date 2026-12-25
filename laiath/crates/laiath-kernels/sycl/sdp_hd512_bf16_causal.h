// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// BF16 HD=512 GQA Flash Attention (prefill), large-Q-tile + online softmax.
//
// SIBLING of `sdp_hd256_bf16_causal.h` (the 88-TFLOPS S^T flash kernel),
// re-derived for head_dim=512. The HD=256 kernel is left BYTE-UNCHANGED;
// this is an additive translation unit (Gemma4 §4h.1 / P5(c)).
//
// WHY A SIBLING (not a templated HD): the HD=256 kernel processes 128 Q rows
// per WG with a 64 KB Q-SLM tile (128×256×2). At HD=512 a 128-Q tile needs a
// 128 KB Q-SLM tile (128×512×2) which ALONE saturates the 128 KB Xe2 per-WG
// SLM cap, leaving zero room for the score/max/sum SLM → does not fit. The
// fix is to HALVE the Q tile to 64 rows: Q-SLM = 64×512×2 = 64 KB, total SLM
// = 84 KB (Q 64 KB + S 16 KB + MAX 2 KB + SUM 2 KB) which fits with margin,
// and the per-thread fp32 accumulator A_tile stays 1024 floats (16 Q × 64 D)
// — IDENTICAL register footprint to the proven HD=256 kernel (64 of 256 GRF
// in doubleGRF). See P5(c) feasibility note in the task report.
//
// Decomposition (vs HD=256 in [brackets]):
//   WG  = 32 threads (8 sg_i × 4 sg_j), doubleGRF.   [same]
//   WG_Q_ROWS = 64        [128]   — Q rows per WG (the SLM-forced halving)
//   HD = 512, HD_BLKS = 32  [256, 16]  — QK D-accumulation loop doubles
//   Q_GRPS = 2            [4]     — Q-row groups per sg_j (2×8 = 16 Q/sg_j)
//   Q_PAIRS = 1           [2]     — ST_tile holds ONE qp (16 Q rows) per thread
//   D_BLKS_PER_SG = 4     [2]     — VS output: each sg_i owns 64 D (4×16 = 512)
//   KV_CHUNK = 128, KV_PER_SG = 16, KV_BLKS = 8, Q_ROWS = 8   [same]
//
// Grid: nd_range<2>({32 * headQ, (q_len + 63) / 64}, {32, 1}).
//   ^^ groupV iterates 64-Q blocks (vs 128 for HD=256).
//
// Gemma4 FA shape: headQ=16, headKv=2 (GQA group=8), head_dim=512, CAUSAL,
// NO sliding window (window_len always 0 → SWA band-mask DCE'd), bf16 KV.
// Gemma4 pre-scales Q/K via learnable Q-norm/K-norm (scaling=1.0), so the
// caller requests QK_SCALE_INV_SQRT_HD=false (LOG2E only) exactly like the
// HD=256 SWA band kernel. Without that gate scores would be divided by
// sqrt(512) and softmax would flatten.
//
// Paged read: K/V are sourced from the shared FA pool via
// `block_table[abs_kv / page_size] * page_size + abs_kv % page_size`, with
// the same TRANSLATE_KV_ROW pi_max clamp / speculative-prefetch hardening as
// the HD=256 kernel (kept defensively even though FA KV is never evicted).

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

// HD=512 sibling of sdpHd256Bf16Causal. Same template surface:
//   IS_CAUSAL            — upper-triangular causal mask (kv_pos > q_pos → -INF)
//   IS_PAGED             — read K/V from the paged FA pool via block_table
//   QK_SCALE_INV_SQRT_HD — true: ×(1/sqrt(512))·log2e ; false: ×log2e only
//                          (Gemma4 FA uses false — Q/K-norm fold the scale).
template<bool IS_CAUSAL, bool IS_PAGED = false, bool QK_SCALE_INV_SQRT_HD = true>
ESIMD_INLINE void sdpHd512Bf16Causal(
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

  constexpr float INV_SQRT_HD = 0.044194174f;  // 1/sqrt(512)
  constexpr float LOG2E = sycl::ext::intel::esimd::detail::log2e;
  constexpr float attnScoreMul = QK_SCALE_INV_SQRT_HD ? (INV_SQRT_HD * LOG2E) : LOG2E;
  constexpr uint32_t HD = 512;
  constexpr uint32_t HD_BLKS = 32;   // HD / 16
  constexpr uint32_t Q_ROWS = 8;
  constexpr uint32_t WG_Q_ROWS = 64; // half of HD=256 (SLM-forced)
  constexpr uint32_t KV_CHUNK = 128;
  constexpr uint32_t KV_PER_SG = 16;
  constexpr uint32_t KV_BLKS = 8;
  constexpr uint32_t Q_PAIRS = 1;    // one 16-Q pair per thread (vs 2 in HD=256)
  constexpr uint32_t Q_TILES = 4;    // Q tiles per d_blk in SLM (4 sg_j × Q_PAIRS)
  constexpr uint32_t Q_GRPS = 2;     // Q-row groups per sg_j (2×8 = 16 Q rows)
  constexpr uint32_t D_BLKS_PER_SG = 4; // VS: each sg_i owns 64 D (4×16)

  // SLM layout (84 KB total, fits 128 KB Xe2 per-WG cap):
  //   Q   : 64 Q × 512 D × bf16 = 65536 B  (0x00000 .. 0x10000)
  //   S   : 64 Q × 128 KV × bf16 = 16384 B (0x10000 .. 0x14000)
  //   MAX : 8 sg_i × 64 Q × f32 = 2048 B   (0x14000 .. 0x14800)
  //   SUM : 8 sg_i × 64 Q × f32 = 2048 B   (0x14800 .. 0x15000)
  constexpr uint32_t Q_SLM_BASE   = 0x00000;
  constexpr uint32_t S_SLM_BASE   = 0x10000;
  constexpr uint32_t MAX_SLM_BASE = 0x14000;
  constexpr uint32_t SUM_SLM_BASE = 0x14800;
  constexpr uint32_t TOTAL_SLM    = 0x15000;

  __ESIMD_NS::slm_init(TOTAL_SLM);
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
  uint32_t heightKv = IS_PAGED ? (total_pool_rows - 1) : (kvSeqLen - 1);

  // Paged row translator — IDENTICAL semantics + hardening to the HD=256
  // kernel (pi_max clamp so speculative prefetches with _pi_raw past the
  // last in-window page read a populated bt entry, never a stale/sentinel
  // one). For FA window_len is always 0, but the clamp is kept as
  // belt-and-braces (and is a NO-OP when _pi_raw < n_logical_blocks).
  const uint32_t n_paged_blocks = IS_PAGED ? (total_pool_rows / page_size) : 0u;
  const uint32_t n_logical_blocks = IS_PAGED
      ? ((kvSeqLen + page_size - 1) / page_size) : 0u;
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
  // COOPERATIVE Q LOAD TO SLM
  // Tile [16 q × 8 u32 = 16 bf16]. The Q tile is [64 Q × 512 D] = 64 KB.
  // tiles = 64 Q / 16 × 512 D / 16 = 4 × 32 = 128 tiles, /32 threads = 4 each.
  // tile_id = tid*4 + t ; d_blk = tile_id / 4 (0..31) ; q_tile = tile_id % 4 (0..3).
  // (HD=256 had d_blk = tile_id>>3, q_tile = tile_id&7 because 128 Q / 16 = 8
  //  q_tiles per d_blk; here 64 Q / 16 = 4 q_tiles per d_blk.)
  // ============================================================
  {
    __ESIMD_ENS::config_2d_mem_access<uint32_t, 8, 16, 1> payloadQ(
      (uint32_t*)qState, widthInByteQ, heightQ, widthInByteQ, 0, 0);

    #pragma unroll
    for (int t = 0; t < 4; t++) {
      int tile_id = tid * 4 + t;
      int d_blk = tile_id >> 2;   // / 4   (0..31)
      int q_tile = tile_id & 3;   // % 4   (0..3)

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

  // A_tile: per-thread VS output partial = Q_GRPS(2)·Q_ROWS(8) × D_BLKS_PER_SG(4)·16
  //   = 16 Q × 64 D = 1024 floats (same as HD=256, just 16Q×64D vs 32Q×32D).
  simd<float, 1024> A_tile = 0;
  // ST_tile: per-thread score partial for ONE qp = [2 halves × KV(8) × 16] = 256.
  // (HD=256 had Q_PAIRS=2 → 512; here Q_PAIRS=1 → 256.)
  simd<float, 256> ST_tile;
  simd<float, 256> ST_next;
  simd<float, 16> fp32_max = FP32_MIN;
  simd<float, 16> fp32_sum = 0;
  simd<float, 16> delta;

  int32_t kvOuterLoops = (kvSeqLen + KV_CHUNK - 1) / KV_CHUNK;

  const int32_t causal_offset = (int32_t)(kvSeqLen - activationLength);

  if constexpr (IS_CAUSAL) {
    uint32_t last_q_in_wg = qGlobalY + WG_Q_ROWS - 1;
    if (last_q_in_wg >= activationLength) last_q_in_wg = activationLength - 1;
    int32_t needed = (int32_t)((last_q_in_wg + causal_offset + 1 + KV_CHUNK - 1) / KV_CHUNK);
    if (needed < kvOuterLoops) kvOuterLoops = needed;
  }

  // SWA window lower-bound clip — DCE'd for window_len <= 0 (FA always 0).
  int32_t kv_outer_start = 0;
  if (window_len > 0) {
    int32_t wg_kv_lo = (int32_t)qGlobalY + causal_offset - window_len + 1;
    if (wg_kv_lo > 0) {
      kv_outer_start = wg_kv_lo / (int32_t)KV_CHUNK;
    }
    if (kv_outer_start > kvOuterLoops) kv_outer_start = kvOuterLoops;
  }
  const uint32_t kv_chunk_origin = (uint32_t)kv_outer_start * KV_CHUNK;

  __ESIMD_ENS::config_2d_mem_access<uint16_t, 16, 16, 1> payloadK(
    (uint16_t*)kState, widthInByteKV, heightKv, widthInByteKV, kvGlobalX, 0);
  __ESIMD_ENS::config_2d_mem_access<uint16_t, 16, 16, 1> payloadKpf(
    (uint16_t*)kState, widthInByteKV, heightKv, widthInByteKV, kvGlobalX, 0);
  __ESIMD_ENS::config_2d_mem_access<uint16_t, 16, 16, 1> payloadV(
    (uint16_t*)vState, widthInByteKV, heightKv, widthInByteKV, kvGlobalX, 0);
  __ESIMD_ENS::config_2d_mem_access<uint32_t, 8, 16, 1> payloadVpf(
    (uint32_t*)vState, widthInByteKV, heightKv, widthInByteKV, 0, 0);

  ST_tile = 0;

  // ------------------------------------------------------------------
  // QK helper: produce ST → [2 halves(128) × 16] = 256 for ONE qp.
  // For each of HD_BLKS d-blks, load K[16 KV × 16 D] (two 8×16 sub-blocks
  // K_sb0/K_sb1 for the two KV halves), load this thread's 16 Q rows × 16 D
  // from SLM (Q_vnni), and accumulate 2 DPAS (one per KV half).
  // The single qp uses SLM Q tile (d_blk*Q_TILES + sg_j*Q_PAIRS + 0).
  // ------------------------------------------------------------------

  if (kv_outer_start < kvOuterLoops) {
  // Prefetch K[kv_outer_start] + K[kv_outer_start + 1].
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

  // PROLOGUE: QK[kv_outer_start] -> ST_tile
  {
    payloadK.set_y(TRANSLATE_KV_ROW(kv_chunk_origin + sg_i * KV_PER_SG));
    payloadK.set_x(kvGlobalX);
    simd<uint16_t, 256> K_both_u16 = __ESIMD_ENS::lsc_load_2d<uint16_t, 16, 16, 1, false, false,
      __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadK);

    #pragma unroll
    for (int d = 0; d < HD_BLKS; d++) {
      if constexpr (!IS_PAGED) {
        payloadVpf.set_y((d >> 1) * 16);
        payloadVpf.set_x(kvGlobalX / 2 + sg_i * 16 + (d & 1) * 8);
        __ESIMD_ENS::lsc_prefetch_2d<uint32_t, 8, 16, 1, false, false,
          __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadVpf);
      }

      auto K_both = K_both_u16.bit_cast_view<bf16>();
      simd<bf16, 128> K_sb0(K_both.select<128, 1>(0).data());
      simd<bf16, 128> K_sb1(K_both.select<128, 1>(128).data());

      uint32_t q_slm_off0 = Q_SLM_BASE + (d * Q_TILES + sg_j * Q_PAIRS + 0) * 512;

      simd<bf16, 256> Q_vnni0;
      Q_vnni0.template bit_cast_view<uint32_t>().select<64, 1>(0) =
        slm_block_load<uint32_t, 64>(q_slm_off0);
      Q_vnni0.template bit_cast_view<uint32_t>().select<64, 1>(64) =
        slm_block_load<uint32_t, 64>(q_slm_off0 + 256);

      { auto acc = ST_tile.select<128, 1>(0);
        acc = dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(acc.data()), simd<bf16, 256>(Q_vnni0.data()), K_sb0); }
      { auto acc = ST_tile.select<128, 1>(128);
        acc = dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(acc.data()), simd<bf16, 256>(Q_vnni0.data()), K_sb1); }

      if (d < HD_BLKS - 1) {
        payloadK.set_x(kvGlobalX + (d + 1) * 16);
        K_both_u16 = __ESIMD_ENS::lsc_load_2d<uint16_t, 16, 16, 1, false, false,
          __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadK);
      }
    }
  }
  } // end if (kv_outer_start < kvOuterLoops)

  // ============================================================
  // OUTER LOOP
  // ============================================================
  for (int32_t outerIter = kv_outer_start; outerIter < kvOuterLoops; outerIter++) {
    uint32_t kv_start = outerIter * KV_CHUNK;
    uint32_t kv_row = kv_start + sg_i * KV_PER_SG;

    ST_tile *= attnScoreMul;

    // ---- Boundary mask: zero out KV > kvSeqLen - 1 ----
    if (outerIter == kvOuterLoops - 1) {
      uint32_t kv_base = kv_start + sg_i * KV_PER_SG;
      #pragma unroll
      for (int kv = 0; kv < 8; kv++) {
        if (kv_base + kv >= kvSeqLen)
          ST_tile.select<16, 1>(kv * 16) = FP32_MIN;
        if (kv_base + 8 + kv >= kvSeqLen)
          ST_tile.select<16, 1>(128 + kv * 16) = FP32_MIN;
      }
    }

    // ---- CAUSAL MASK ----
    // ST_tile layout (single qp): [2 halves(128) × KV(8) × 16-lane].
    //   half 0: kv = kv_base + (0..7)   at slot kv*16
    //   half 1: kv = kv_base + 8 + (0..7) at slot 128 + kv*16
    // The 16 lanes are the Q rows owned by this (sg_j) for this qp:
    //   absolute pos = qGlobalY + sg_j*16 + lane + causal_offset.
    if constexpr (IS_CAUSAL) {
      uint32_t kv_base = kv_start + sg_i * KV_PER_SG;
      simd<int32_t, 16> q_pos;
      int32_t q_row_base = (int32_t)qGlobalY + sg_j * 16 + causal_offset;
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
        ST_tile.select<16, 1>(kv * 16).merge(FP32_MIN, mask0);
        ST_tile.select<16, 1>(128 + kv * 16).merge(FP32_MIN, mask1);
      }
    }

    // ---- SWA BAND-MASK (lower bound) — DCE'd for window_len <= 0 ----
    if (window_len > 0) {
      uint32_t kv_base = kv_start + sg_i * KV_PER_SG;
      const int32_t wl = window_len;
      simd<int32_t, 16> kv_lo;
      int32_t q_row_base = (int32_t)qGlobalY + sg_j * 16 + causal_offset;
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
        ST_tile.select<16, 1>(kv * 16).merge(FP32_MIN, mask0);
        ST_tile.select<16, 1>(128 + kv * 16).merge(FP32_MIN, mask1);
      }
    }

    // local_max over this thread's 16 KV × 16 Q (single qp).
    simd<float, 16> local_max;
    local_max = ST_tile.select<16, 1>(0);
    #pragma unroll
    for (int kv = 1; kv < 8; kv++)
      local_max = __ESIMD_NS::max<float, 16, float>(
        local_max, ST_tile.select<16, 1>(kv * 16));
    #pragma unroll
    for (int kv = 0; kv < 8; kv++)
      local_max = __ESIMD_NS::max<float, 16, float>(
        local_max, ST_tile.select<16, 1>(128 + kv * 16));

    {
      uint32_t q_base = sg_j * 16;
      slm_block_store<float, 16>(MAX_SLM_BASE + (sg_i * 64 + q_base) * 4, local_max);
    }

    // SLM visibility fence (r2r determinism). The named barrier below only
    // orders thread *execution* via the GTWY message gateway; it does NOT drain
    // the LSC/SLM store pipeline. Without this fence a consumer thread's MAX_SLM
    // load can race ahead of a producer's store commit and read a stale value
    // left over from a prior iteration/launch (slm_init does not zero SLM) —
    // scheduling-dependent, so the same Q/K/V produce differing output run-to-run.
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

        simd<bf16, 256> Q_vnni0;
        Q_vnni0.template bit_cast_view<uint32_t>().select<64, 1>(0) =
          slm_block_load<uint32_t, 64>(q_slm_off0);
        Q_vnni0.template bit_cast_view<uint32_t>().select<64, 1>(64) =
          slm_block_load<uint32_t, 64>(q_slm_off0 + 256);

        { auto acc = ST_next.select<128, 1>(0);
          acc = dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(acc.data()), simd<bf16, 256>(Q_vnni0.data()), K_sb0); }
        { auto acc = ST_next.select<128, 1>(128);
          acc = dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(acc.data()), simd<bf16, 256>(Q_vnni0.data()), K_sb1); }

        if (d < HD_BLKS - 1) {
          payloadK.set_x(kvGlobalX + (d + 1) * 16);
          K_both_u16 = __ESIMD_ENS::lsc_load_2d<uint16_t, 16, 16, 1, false, false,
            __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadK);
        }
      }
    }

    __esimd_nbarrier(0, 0, 32);  // wait: max sync complete

    simd<float, 16> global_max = FP32_MIN;
    #pragma unroll
    for (int si = 0; si < 8; si++) {
      uint32_t q_base = sg_j * 16;
      simd<float, 16> m = slm_block_load<float, 16>(MAX_SLM_BASE + (si * 64 + q_base) * 4);
      global_max = __ESIMD_NS::max<float, 16, float>(global_max, m);
    }
    global_max = __ESIMD_NS::max<float, 16, float>(global_max, fp32_max);

    delta = __ESIMD_NS::exp2<float, 16, float>(fp32_max - global_max);
    fp32_max = global_max;

    simd<float, 16> local_sum = 0;
    simd<bf16, 256> ST_bf16_0;

    {
      simd<float, 16> gm = global_max;
      #pragma unroll
      for (int kv = 0; kv < 8; kv++) {
        simd<float, 16> s = __ESIMD_NS::exp2<float, 16, float>(
          ST_tile.select<16, 1>(kv * 16) - gm);
        ST_bf16_0.select<16, 1>(kv * 16) = s;
        local_sum += s;
      }
      #pragma unroll
      for (int kv = 0; kv < 8; kv++) {
        simd<float, 16> s = __ESIMD_NS::exp2<float, 16, float>(
          ST_tile.select<16, 1>(128 + kv * 16) - gm);
        ST_bf16_0.select<16, 1>(128 + kv * 16) = s;
        local_sum += s;
      }
    }

    // S scatter to SLM (transpose KV-major → Q-major), single qp.
    // The S SLM region holds the [WG_Q_ROWS=64 Q × 128 KV] score matrix in
    // bf16 = 16 KB, organised as tiles of [8 Q × 16 KV] = 256 B. There are
    // Q_SUBTILES = 4 sg_j × Q_GRPS = 8 Q sub-tiles per kv_blk, and 8 kv_blks
    // (one per sg_i) → 8 × 8 = 64 tiles × 256 B = 16 KB. The HD=256 kernel
    // uses a leading multiplier of 16 because there 4·Q_GRPS = 16; here it is
    // Q_SUBTILES = 4·Q_GRPS = 8. tile index = sg_i·8 + sg_j·Q_GRPS + qh.
    {
      simd<uint16_t, 256> ST_bf16_u16 = ST_bf16_0.template bit_cast_view<uint16_t>();
      constexpr uint32_t Q_SUBTILES = 4 * Q_GRPS;  // = 8

      uint32_t tile_addr_qh0 = S_SLM_BASE + (sg_i * Q_SUBTILES + sg_j * Q_GRPS + 0) * 256;
      uint32_t tile_addr_qh1 = S_SLM_BASE + (sg_i * Q_SUBTILES + sg_j * Q_GRPS + 1) * 256;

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
    // the S×V reads (gated only by the GTWY named barrier) never observe a stale
    // softmax weight from a prior iteration.
    __ESIMD_NS::fence<__ESIMD_NS::fence_mask::global_coherent_fence |
                      __ESIMD_NS::fence_mask::local_barrier>();
    __esimd_nbarrier_arrive(0, 0, 32, 32);

    fp32_sum = fp32_sum * delta + local_sum;

    uint32_t kpf_row = kv_row + 2 * KV_CHUNK;

    // ---- VS phase ----
    // Each sg_i owns D_BLKS_PER_SG=4 × 16 = 64 D cols. The V tile per kv_blk
    // is [16 KV × 64 D]. We load V as 4 sub-tiles of [16 KV × 16 D] = 256 u16,
    // each transposed-loaded (false,true) to give VNNI [8 KV-pairs × 16 D].
    // A_tile is [Q_GRPS·Q_ROWS = 16 Q] × [D_BLKS_PER_SG·16 = 64 D].
    // Layout: A_tile[(qg*D_BLKS_PER_SG + db) * 128 + q*16 + d]   (q∈[0,8), 16-lane d).
    //
    // Deferred compensation: scale A_tile by delta before accumulating VS.
    #pragma unroll
    for (int qg = 0; qg < Q_GRPS; qg++) {
      #pragma unroll
      for (int db = 0; db < D_BLKS_PER_SG; db++) {
        #pragma unroll
        for (int q = 0; q < Q_ROWS; q++) {
          float dv = delta[qg * Q_ROWS + q];
          A_tile.select<16, 1>((qg * D_BLKS_PER_SG + db) * 128 + q * 16) *= dv;
        }
      }
    }

    __esimd_nbarrier(0, 0, 32);  // wait: S sync complete

    // Accumulate over the 8 kv_blks (each 16 KV) of this chunk.
    #pragma unroll
    for (int kv_blk = 0; kv_blk < KV_BLKS; kv_blk++) {
      uint32_t vRow = kv_start + kv_blk * 16;

      // Load V: 4 sub-tiles of [16 KV × 16 D] each, covering this sg_i's 64 D.
      // V_sub[db] = [16 KV × 16 D] transposed → bf16 VNNI [256].
      simd<uint16_t, 256> V_u16_0, V_u16_1, V_u16_2, V_u16_3;
      payloadV.set_y(TRANSLATE_KV_ROW(vRow));
      payloadV.set_x(kvGlobalX + sg_i * D_BLKS_PER_SG * 16 + 0 * 16);
      V_u16_0 = __ESIMD_ENS::lsc_load_2d<uint16_t, 16, 16, 1, false, true,
        __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadV);
      payloadV.set_x(kvGlobalX + sg_i * D_BLKS_PER_SG * 16 + 1 * 16);
      V_u16_1 = __ESIMD_ENS::lsc_load_2d<uint16_t, 16, 16, 1, false, true,
        __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadV);
      payloadV.set_x(kvGlobalX + sg_i * D_BLKS_PER_SG * 16 + 2 * 16);
      V_u16_2 = __ESIMD_ENS::lsc_load_2d<uint16_t, 16, 16, 1, false, true,
        __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadV);
      payloadV.set_x(kvGlobalX + sg_i * D_BLKS_PER_SG * 16 + 3 * 16);
      V_u16_3 = __ESIMD_ENS::lsc_load_2d<uint16_t, 16, 16, 1, false, true,
        __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadV);

      // K prefetch for iter+2 (this sg_i's KV row), all HD_BLKS.
      payloadKpf.set_y(TRANSLATE_KV_ROW(kpf_row));
      #pragma unroll
      for (int dd = 0; dd < 2; dd++) {
        payloadKpf.set_x(kvGlobalX + (kv_blk * 2 + dd) * 16);
        __ESIMD_ENS::lsc_prefetch_2d<uint16_t, 16, 16, 1, false, false,
          __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadKpf);
      }

      // S tile for this kv_blk: [16 Q × 16 KV] bf16 for this sg_j's 16 Q rows.
      // Read back the transposed S written by the scatter. Two qh sub-tiles
      // of 8 Q each. kv_blk aliases the writer's sg_i; leading multiplier is
      // Q_SUBTILES = 4·Q_GRPS = 8 (HD=256 uses 16 because there it is 4·4).
      constexpr uint32_t Q_SUBTILES = 4 * Q_GRPS;  // = 8
      uint32_t s_base = S_SLM_BASE + (kv_blk * Q_SUBTILES + sg_j * Q_GRPS) * 256;
      simd<bf16, 128> S0, S1;
      S0.template bit_cast_view<uint32_t>() = slm_block_load<uint32_t, 64>(s_base);
      S1.template bit_cast_view<uint32_t>() = slm_block_load<uint32_t, 64>(s_base + 256);

      auto V0 = V_u16_0.bit_cast_view<bf16>();
      auto V1 = V_u16_1.bit_cast_view<bf16>();
      auto V2 = V_u16_2.bit_cast_view<bf16>();
      auto V3 = V_u16_3.bit_cast_view<bf16>();

      // 8 DPAS: (Q_GRPS=2 qh) × (D_BLKS_PER_SG=4 d-blks).
      // A_tile[(qg*4 + db)*128] += V_db^T · S_qg
      { auto acc = A_tile.select<128, 1>((0 * D_BLKS_PER_SG + 0) * 128);
        acc = dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(acc.data()), simd<bf16, 256>(V0.data()), simd<bf16, 128>(S0.data())); }
      { auto acc = A_tile.select<128, 1>((0 * D_BLKS_PER_SG + 1) * 128);
        acc = dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(acc.data()), simd<bf16, 256>(V1.data()), simd<bf16, 128>(S0.data())); }
      { auto acc = A_tile.select<128, 1>((0 * D_BLKS_PER_SG + 2) * 128);
        acc = dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(acc.data()), simd<bf16, 256>(V2.data()), simd<bf16, 128>(S0.data())); }
      { auto acc = A_tile.select<128, 1>((0 * D_BLKS_PER_SG + 3) * 128);
        acc = dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(acc.data()), simd<bf16, 256>(V3.data()), simd<bf16, 128>(S0.data())); }
      { auto acc = A_tile.select<128, 1>((1 * D_BLKS_PER_SG + 0) * 128);
        acc = dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(acc.data()), simd<bf16, 256>(V0.data()), simd<bf16, 128>(S1.data())); }
      { auto acc = A_tile.select<128, 1>((1 * D_BLKS_PER_SG + 1) * 128);
        acc = dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(acc.data()), simd<bf16, 256>(V1.data()), simd<bf16, 128>(S1.data())); }
      { auto acc = A_tile.select<128, 1>((1 * D_BLKS_PER_SG + 2) * 128);
        acc = dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(acc.data()), simd<bf16, 256>(V2.data()), simd<bf16, 128>(S1.data())); }
      { auto acc = A_tile.select<128, 1>((1 * D_BLKS_PER_SG + 3) * 128);
        acc = dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(acc.data()), simd<bf16, 256>(V3.data()), simd<bf16, 128>(S1.data())); }
    }

    ST_tile = ST_next;
  }

  // ============================================================
  // FINAL OUTPUT (bf16 store)
  // ============================================================
  {
    uint32_t q_base = sg_j * 16;
    slm_block_store<float, 16>(SUM_SLM_BASE + (sg_i * 64 + q_base) * 4, fp32_sum);
  }

  barrier();

  simd<float, 16> total_sum = 0;
  #pragma unroll
  for (int si = 0; si < 8; si++) {
    uint32_t q_base = sg_j * 16;
    total_sum += slm_block_load<float, 16>(SUM_SLM_BASE + (si * 64 + q_base) * 4);
  }

  simd<float, 16> inv_sum = __ESIMD_NS::inv<float, 16>(total_sum);

  // This thread owns D cols [sg_i*64 .. sg_i*64+64). normAlpha is [headQ, HD].
  uint32_t d_start = sg_i * D_BLKS_PER_SG * 16;
  simd<float, 64> alphaV;
  #pragma unroll
  for (int db = 0; db < D_BLKS_PER_SG; db++) {
    alphaV.select<16, 1>(db * 16) =
      block_load<float, 16>((float*)normAlpha + headIdx * HD + d_start + db * 16);
  }

  uint32_t outW = headQ * HD * sizeof(uint16_t) - 1;
  uint32_t outH = activationLength - 1;
  __ESIMD_ENS::config_2d_mem_access<uint16_t, 16, 8, 1> payloadO(
    (uint16_t*)out, outW, outH, outW, 0, 0);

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
      payloadO.set_y(qGlobalY + sg_j * 16 + qg * Q_ROWS);
      __ESIMD_ENS::lsc_store_2d<uint16_t, 16, 8, 1,
        __ESIMD_ENS::cache_hint::write_back, __ESIMD_ENS::cache_hint::write_back>(payloadO, outTile_u16);
    }
  }

  #undef TRANSLATE_KV_ROW
}
