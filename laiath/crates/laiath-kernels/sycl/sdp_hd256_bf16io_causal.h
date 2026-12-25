// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// BF16-IO HD=256 GQA Flash Attention with causal masking — hybrid bf16/fp16 internal.
// Strategy: Q/K stay bf16 (no conversion), V converted bf16→fp16 before SxV DPAS.
//   QK uses bf16 DPAS (same throughput), SxV uses fp16 DPAS + fp16 accumulator.
//   Compensation is native fp16 multiply (no bf16 ALU overhead).
//   Softmax weights packed as fp16 VNNI (same as fp16 kernel).
//
// QK DPAS: dpas<8,8,float,float,bf16,bf16> (bf16 inputs, fp32 accum for softmax precision)
// S×V DPAS: dpas<8,8,fp16,fp16,fp16,fp16> (fp16 inputs, fp16 accum — native compensation)
//
// Shapes:
//   Q:  [q_len, headQ, 256]  bf16  row-major per token (token-major layout)
//   K:  [kv_len, headKv, 256]  bf16
//   V:  [kv_len, headKv, 256]  bf16
//   O:  [q_len, headQ, 256]  bf16
//   normAlpha: [headQ, 256] f32 (all-ones to match plain SDP; kept for compatibility)
//
// Grid: nd_range<2>({32 * headQ, groupV = (q_len + 127) / 128}, {32, 1}).
// WG   = 32 threads (8 sg_i × 4 sg_j), doubleGRF.

#pragma once

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>

using bf16 = sycl::ext::oneapi::bfloat16;
using fp16 = sycl::half;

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

template<bool IS_CAUSAL, bool IS_PAGED = false>
ESIMD_INLINE void sdpHd256Bf16IoCausal(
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
    uint32_t total_pool_rows = 0) {

  constexpr float INV_SQRT_HD = 0.0625f;       // 1/sqrt(256)
  constexpr float LOG2E = sycl::ext::intel::esimd::detail::log2e;
  constexpr float attnScoreMul = INV_SQRT_HD * LOG2E;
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
  const uint32_t n_paged_blocks = IS_PAGED ? (total_pool_rows / page_size) : 0u;
  #define TRANSLATE_KV_ROW(abs_kv) \
      (IS_PAGED \
        ? ({ \
            const uint32_t _pi_raw = (abs_kv) / page_size; \
            const uint32_t _pi = (_pi_raw < n_paged_blocks) ? _pi_raw : 0u; \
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

  // A_tile is fp16 accumulator for SxV (native compensation)
  simd<fp16, 1024> A_tile = 0;
  simd<float, 512> ST_tile;
  simd<float, 512> ST_next;
  simd<float, 32> fp32_max = FP32_MIN;
  simd<float, 32> fp32_sum = 0;
  // delta is fp16 for native multiply with fp16 accumulator
  simd<fp16, 32> delta;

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

  // K/V payloads use uint16 because bf16 type has the same 2-byte layout.
  __ESIMD_ENS::config_2d_mem_access<uint16_t, 16, 16, 1> payloadK(
    (uint16_t*)kState, widthInByteKV, heightKv, widthInByteKV, kvGlobalX, 0);
  __ESIMD_ENS::config_2d_mem_access<uint16_t, 16, 16, 1> payloadKpf(
    (uint16_t*)kState, widthInByteKV, heightKv, widthInByteKV, kvGlobalX, 0);
  __ESIMD_ENS::config_2d_mem_access<uint16_t, 16, 16, 1> payloadV(
    (uint16_t*)vState, widthInByteKV, heightKv, widthInByteKV, kvGlobalX, 0);
  __ESIMD_ENS::config_2d_mem_access<uint32_t, 8, 16, 1> payloadVpf(
    (uint32_t*)vState, widthInByteKV, heightKv, widthInByteKV, 0, 0);

  // Prefetch K[0] + K[1]
  {
    uint32_t init_kv_row = sg_i * KV_PER_SG;
    payloadKpf.set_y(TRANSLATE_KV_ROW(init_kv_row));
    #pragma unroll
    for (int d = 0; d < HD_BLKS; d++) {
      payloadKpf.set_x(kvGlobalX + d * 16);
      __ESIMD_ENS::lsc_prefetch_2d<uint16_t, 16, 16, 1, false, false,
        __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadKpf);
    }
    if (kvOuterLoops > 1) {
      uint32_t next_kv_row = KV_CHUNK + sg_i * KV_PER_SG;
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
  // PROLOGUE: QK[0] -> ST_tile (bf16 QK DPAS, unchanged)
  // ============================================================
  {
    ST_tile = 0;

    payloadK.set_y(TRANSLATE_KV_ROW(sg_i * KV_PER_SG));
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

  // ============================================================
  // OUTER LOOP
  // ============================================================
  for (int32_t outerIter = 0; outerIter < kvOuterLoops; outerIter++) {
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
    if constexpr (IS_CAUSAL) {
      uint32_t kv_base = kv_start + sg_i * KV_PER_SG;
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
    // MAX_SLM load (line ~398) can race ahead of a producer's store commit and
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

    // delta is fp16 for native compensation multiply
    simd<float, 32> delta_f32 = __ESIMD_NS::exp2<float, 32, float>(fp32_max - global_max);
    delta = delta_f32;  // fp32 → fp16 conversion
    fp32_max = global_max;

    simd<float, 32> local_sum = 0;
    // Softmax weights: fp32 → fp16 VNNI (same as fp16 kernel)
    simd<fp16, 256> ST_fp16_0;
    simd<fp16, 256> ST_fp16_1;

    {
      simd<float, 16> gm = global_max.select<16, 1>(0);
      #pragma unroll
      for (int kv = 0; kv < 8; kv++) {
        simd<float, 16> s = __ESIMD_NS::exp2<float, 16, float>(
          ST_tile.select<16, 1>(kv * 16) - gm);
        ST_fp16_0.select<16, 1>(kv * 16) = s;
        local_sum.select<16, 1>(0) += s;
      }
      #pragma unroll
      for (int kv = 0; kv < 8; kv++) {
        simd<float, 16> s = __ESIMD_NS::exp2<float, 16, float>(
          ST_tile.select<16, 1>(128 + kv * 16) - gm);
        ST_fp16_0.select<16, 1>(128 + kv * 16) = s;
        local_sum.select<16, 1>(0) += s;
      }
    }
    {
      simd<float, 16> gm = global_max.select<16, 1>(16);
      #pragma unroll
      for (int kv = 0; kv < 8; kv++) {
        simd<float, 16> s = __ESIMD_NS::exp2<float, 16, float>(
          ST_tile.select<16, 1>(256 + kv * 16) - gm);
        ST_fp16_1.select<16, 1>(kv * 16) = s;
        local_sum.select<16, 1>(16) += s;
      }
      #pragma unroll
      for (int kv = 0; kv < 8; kv++) {
        simd<float, 16> s = __ESIMD_NS::exp2<float, 16, float>(
          ST_tile.select<16, 1>(256 + 128 + kv * 16) - gm);
        ST_fp16_1.select<16, 1>(128 + kv * 16) = s;
        local_sum.select<16, 1>(16) += s;
      }
    }

    // S scatter (fp16 weights instead of bf16)
    #pragma unroll
    for (int qp = 0; qp < Q_PAIRS; qp++) {
      auto& ST_fp16 = (qp == 0) ? ST_fp16_0 : ST_fp16_1;
      simd<uint16_t, 256> ST_fp16_u16 = ST_fp16.template bit_cast_view<uint16_t>();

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
          simd<uint32_t, 16>(ST_fp16_u16.select<16, 1>((kv_base + 0) * 16)) |
          (simd<uint32_t, 16>(ST_fp16_u16.select<16, 1>((kv_base + 1) * 16)) << 16);
        simd<uint32_t, 16> packed1 =
          simd<uint32_t, 16>(ST_fp16_u16.select<16, 1>((kv_base + 2) * 16)) |
          (simd<uint32_t, 16>(ST_fp16_u16.select<16, 1>((kv_base + 3) * 16)) << 16);
        simd<uint32_t, 32> data;
        data.select<16, 1>(0) = packed0;
        data.select<16, 1>(16) = packed1;
        __ESIMD_ENS::lsc_slm_scatter<uint32_t, 2, __ESIMD_ENS::lsc_data_size::u32, 16>(
          q_offsets + kv_base * 2, data);
      }
    }

    // SLM visibility fence (r2r determinism) — same rationale as the MAX fence
    // above. Commits every producer's S_SLM scatter before signalling arrival so
    // the S×V reads (lines ~543/603, gated only by the GTWY named barrier) never
    // observe a stale softmax weight from a prior iteration.
    __ESIMD_NS::fence<__ESIMD_NS::fence_mask::global_coherent_fence |
                      __ESIMD_NS::fence_mask::local_barrier>();
    __esimd_nbarrier_arrive(0, 0, 32, 32);

    fp32_sum = fp32_sum * delta_f32 + local_sum;

    uint32_t kpf_row = kv_row + 2 * KV_CHUNK;

    // Load V as bf16, convert to fp16 for SxV DPAS
    uint32_t vRow0 = kv_start;
    payloadV.set_y(TRANSLATE_KV_ROW(vRow0));
    payloadV.set_x(kvGlobalX + sg_i * 32);
    simd<uint16_t, 256> V_bf16_u16_0 = __ESIMD_ENS::lsc_load_2d<uint16_t, 16, 16, 1, false, true,
      __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadV);

    payloadV.set_x(kvGlobalX + sg_i * 32 + 16);
    simd<uint16_t, 256> V_bf16_u16_1 = __ESIMD_ENS::lsc_load_2d<uint16_t, 16, 16, 1, false, true,
      __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadV);

    // Convert V from bf16 to fp16
    simd<fp16, 256> V_fp16_0, V_fp16_1;
    {
      auto V_bf16_0 = V_bf16_u16_0.bit_cast_view<bf16>();
      auto V_bf16_1 = V_bf16_u16_1.bit_cast_view<bf16>();
      // bf16 → fp32 → fp16 conversion
      #pragma unroll
      for (int i = 0; i < 16; i++) {
        simd<float, 16> cvt0 = V_bf16_0.select<16, 1>(i * 16);
        V_fp16_0.select<16, 1>(i * 16) = cvt0;
        simd<float, 16> cvt1 = V_bf16_1.select<16, 1>(i * 16);
        V_fp16_1.select<16, 1>(i * 16) = cvt1;
      }
    }

    payloadKpf.set_y(TRANSLATE_KV_ROW(kpf_row));
    payloadKpf.set_x(kvGlobalX);
    __ESIMD_ENS::lsc_prefetch_2d<uint16_t, 16, 16, 1, false, false,
      __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadKpf);
    payloadKpf.set_x(kvGlobalX + 16);
    __ESIMD_ENS::lsc_prefetch_2d<uint16_t, 16, 16, 1, false, false,
      __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadKpf);

    // Apply fp16 compensation to fp16 accumulator (native multiply)
    #pragma unroll
    for (int qg = 0; qg < Q_GRPS; qg++) {
      #pragma unroll
      for (int db = 0; db < D_BLKS_PER_SG; db++) {
        #pragma unroll
        for (int q = 0; q < Q_ROWS; q++) {
          fp16 d = delta[qg * Q_ROWS + q];
          A_tile.select<16, 1>((qg * D_BLKS_PER_SG + db) * 128 + q * 16) *= d;
        }
      }
    }

    __esimd_nbarrier(0, 0, 32);  // wait: S sync complete

    // SxV DPAS: fp16 × fp16 → fp16
    {
      uint32_t s_base = S_SLM_BASE + sg_j * Q_GRPS * 256;
      simd<fp16, 128> S0, S1, S2, S3;
      S0.template bit_cast_view<uint32_t>() = slm_block_load<uint32_t, 64>(s_base);
      S1.template bit_cast_view<uint32_t>() = slm_block_load<uint32_t, 64>(s_base + 256);
      S2.template bit_cast_view<uint32_t>() = slm_block_load<uint32_t, 64>(s_base + 512);
      S3.template bit_cast_view<uint32_t>() = slm_block_load<uint32_t, 64>(s_base + 768);

      { auto acc = A_tile.select<128, 1>(0 * 128);
        acc = dpas<8, 8, fp16, fp16, fp16, fp16>(simd<fp16, 128>(acc.data()), simd<fp16, 256>(V_fp16_0.data()), simd<fp16, 128>(S0.data())); }
      { auto acc = A_tile.select<128, 1>(1 * 128);
        acc = dpas<8, 8, fp16, fp16, fp16, fp16>(simd<fp16, 128>(acc.data()), simd<fp16, 256>(V_fp16_1.data()), simd<fp16, 128>(S0.data())); }
      { auto acc = A_tile.select<128, 1>(2 * 128);
        acc = dpas<8, 8, fp16, fp16, fp16, fp16>(simd<fp16, 128>(acc.data()), simd<fp16, 256>(V_fp16_0.data()), simd<fp16, 128>(S1.data())); }
      { auto acc = A_tile.select<128, 1>(3 * 128);
        acc = dpas<8, 8, fp16, fp16, fp16, fp16>(simd<fp16, 128>(acc.data()), simd<fp16, 256>(V_fp16_1.data()), simd<fp16, 128>(S1.data())); }
      { auto acc = A_tile.select<128, 1>(4 * 128);
        acc = dpas<8, 8, fp16, fp16, fp16, fp16>(simd<fp16, 128>(acc.data()), simd<fp16, 256>(V_fp16_0.data()), simd<fp16, 128>(S2.data())); }
      { auto acc = A_tile.select<128, 1>(5 * 128);
        acc = dpas<8, 8, fp16, fp16, fp16, fp16>(simd<fp16, 128>(acc.data()), simd<fp16, 256>(V_fp16_1.data()), simd<fp16, 128>(S2.data())); }
      { auto acc = A_tile.select<128, 1>(6 * 128);
        acc = dpas<8, 8, fp16, fp16, fp16, fp16>(simd<fp16, 128>(acc.data()), simd<fp16, 256>(V_fp16_0.data()), simd<fp16, 128>(S3.data())); }
      { auto acc = A_tile.select<128, 1>(7 * 128);
        acc = dpas<8, 8, fp16, fp16, fp16, fp16>(simd<fp16, 128>(acc.data()), simd<fp16, 256>(V_fp16_1.data()), simd<fp16, 128>(S3.data())); }
    }

    #pragma unroll
    for (int kv_blk = 1; kv_blk < KV_BLKS; kv_blk++) {
      uint32_t vRow = kv_start + kv_blk * 16;

      payloadV.set_y(TRANSLATE_KV_ROW(vRow));
      payloadV.set_x(kvGlobalX + sg_i * 32);
      V_bf16_u16_0 = __ESIMD_ENS::lsc_load_2d<uint16_t, 16, 16, 1, false, true,
        __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadV);

      payloadV.set_x(kvGlobalX + sg_i * 32 + 16);
      V_bf16_u16_1 = __ESIMD_ENS::lsc_load_2d<uint16_t, 16, 16, 1, false, true,
        __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadV);

      // Convert V from bf16 to fp16
      {
        auto V_bf16_0 = V_bf16_u16_0.bit_cast_view<bf16>();
        auto V_bf16_1 = V_bf16_u16_1.bit_cast_view<bf16>();
        #pragma unroll
        for (int i = 0; i < 16; i++) {
          simd<float, 16> cvt0 = V_bf16_0.select<16, 1>(i * 16);
          V_fp16_0.select<16, 1>(i * 16) = cvt0;
          simd<float, 16> cvt1 = V_bf16_1.select<16, 1>(i * 16);
          V_fp16_1.select<16, 1>(i * 16) = cvt1;
        }
      }

      payloadKpf.set_y(TRANSLATE_KV_ROW(kpf_row));
      payloadKpf.set_x(kvGlobalX + (kv_blk * 2) * 16);
      __ESIMD_ENS::lsc_prefetch_2d<uint16_t, 16, 16, 1, false, false,
        __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadKpf);
      payloadKpf.set_x(kvGlobalX + (kv_blk * 2 + 1) * 16);
      __ESIMD_ENS::lsc_prefetch_2d<uint16_t, 16, 16, 1, false, false,
        __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadKpf);

      {
        uint32_t s_base = S_SLM_BASE + (kv_blk * 16 + sg_j * Q_GRPS) * 256;
        simd<fp16, 128> S0, S1, S2, S3;
        S0.template bit_cast_view<uint32_t>() = slm_block_load<uint32_t, 64>(s_base);
        S1.template bit_cast_view<uint32_t>() = slm_block_load<uint32_t, 64>(s_base + 256);
        S2.template bit_cast_view<uint32_t>() = slm_block_load<uint32_t, 64>(s_base + 512);
        S3.template bit_cast_view<uint32_t>() = slm_block_load<uint32_t, 64>(s_base + 768);

        { auto acc = A_tile.select<128, 1>(0 * 128);
          acc = dpas<8, 8, fp16, fp16, fp16, fp16>(simd<fp16, 128>(acc.data()), simd<fp16, 256>(V_fp16_0.data()), simd<fp16, 128>(S0.data())); }
        { auto acc = A_tile.select<128, 1>(1 * 128);
          acc = dpas<8, 8, fp16, fp16, fp16, fp16>(simd<fp16, 128>(acc.data()), simd<fp16, 256>(V_fp16_1.data()), simd<fp16, 128>(S0.data())); }
        { auto acc = A_tile.select<128, 1>(2 * 128);
          acc = dpas<8, 8, fp16, fp16, fp16, fp16>(simd<fp16, 128>(acc.data()), simd<fp16, 256>(V_fp16_0.data()), simd<fp16, 128>(S1.data())); }
        { auto acc = A_tile.select<128, 1>(3 * 128);
          acc = dpas<8, 8, fp16, fp16, fp16, fp16>(simd<fp16, 128>(acc.data()), simd<fp16, 256>(V_fp16_1.data()), simd<fp16, 128>(S1.data())); }
        { auto acc = A_tile.select<128, 1>(4 * 128);
          acc = dpas<8, 8, fp16, fp16, fp16, fp16>(simd<fp16, 128>(acc.data()), simd<fp16, 256>(V_fp16_0.data()), simd<fp16, 128>(S2.data())); }
        { auto acc = A_tile.select<128, 1>(5 * 128);
          acc = dpas<8, 8, fp16, fp16, fp16, fp16>(simd<fp16, 128>(acc.data()), simd<fp16, 256>(V_fp16_1.data()), simd<fp16, 128>(S2.data())); }
        { auto acc = A_tile.select<128, 1>(6 * 128);
          acc = dpas<8, 8, fp16, fp16, fp16, fp16>(simd<fp16, 128>(acc.data()), simd<fp16, 256>(V_fp16_0.data()), simd<fp16, 128>(S3.data())); }
        { auto acc = A_tile.select<128, 1>(7 * 128);
          acc = dpas<8, 8, fp16, fp16, fp16, fp16>(simd<fp16, 128>(acc.data()), simd<fp16, 256>(V_fp16_1.data()), simd<fp16, 128>(S3.data())); }
      }
    }

    ST_tile = ST_next;
  }

  // ============================================================
  // FINAL OUTPUT (fp16 accumulator → fp32 → bf16 store)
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

  #pragma unroll
  for (int qg = 0; qg < Q_GRPS; qg++) {
    #pragma unroll
    for (int db = 0; db < D_BLKS_PER_SG; db++) {
      // Convert fp16 accumulator to fp32
      simd<float, 128> fOut = A_tile.select<128, 1>((qg * D_BLKS_PER_SG + db) * 128);
      simd<float, 16> alpha = alphaV.select<16, 1>(db * 16);

      #pragma unroll
      for (int q = 0; q < Q_ROWS; q++) {
        float inv = inv_sum[qg * Q_ROWS + q];
        fOut.select<16, 1>(q * 16) *= (alpha * inv);
      }

      // Convert fp32 → bf16 for output
      simd<bf16, 128> outTile = fOut;
      simd<uint16_t, 128> outTile_u16 = outTile.template bit_cast_view<uint16_t>();
      payloadO.set_x(headIdx * HD + d_start + db * 16);
      payloadO.set_y(qGlobalY + sg_j * 32 + qg * Q_ROWS);
      __ESIMD_ENS::lsc_store_2d<uint16_t, 16, 8, 1,
        __ESIMD_ENS::cache_hint::write_back, __ESIMD_ENS::cache_hint::write_back>(payloadO, outTile_u16);
    }
  }
}
