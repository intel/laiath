// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// ViT tiled/flash NONCAUSAL attention for Qwen3.5/3.6-VL vision support
// (Phase 4). Mirrors sdp_hd256_bf16io_causal.h structurally (dual-DPAS-dtype:
// QK=bf16 fp32-accum, S@V=fp16 fp16-accum, fp16 V VNNI via lsc_load_2d
// VNNI=true) but at HD=80 (padded from real 72) instead of HD=256, with the
// causal mask/early-exit deleted (every Q tile sweeps ALL KV chunks) and a
// head-major, per-head-plane addressing model (no bf16 output conversion).
//
// QK DPAS: dpas<8,8,float,float,bf16,bf16> (bf16 inputs, fp32 accum for softmax precision)
// S×V DPAS: dpas<8,8,fp16,fp16,fp16,fp16> (fp16 inputs, fp16 accum — native compensation)
//
// Shapes (head-major, REAL widths — only in-register tiles pad to HD=80):
//   Q/K/V: [n_heads, P, 72]  bf16
//   O:     [n_heads, P, 72]  f32
//
// Thread-role model:
//   sg_i (0..7) partitions the KV axis during QK: each owns 16 KV rows
//   (identical to the HD=256 reference, unaffected by HD).
//   S_SLM transpose resolves KV-partitioned scores into a complete, shared
//   128-KV softmax row per Q-row, read identically by ALL sg_i in S@V.
//   S@V + final store: sg_i partitions the output-D axis. HD_BLKS=5 (80/16)
//   does not divide across 8 threads: sg_i 0-4 each own exactly ONE d-block
//   (d_start = sg_i*16); sg_i 5,6,7 are IDLE during S@V and final-store (but
//   still fully run QK and the MAX_SLM/SUM_SLM fan-in).
//   NO cross-sg_i output/A_tile reduction of any kind.
//
// Grid: nd_range<2>({32 * n_heads, ceil(P/128)}, {32, 1}).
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

ESIMD_INLINE void vitFlashAttnNoncausal(
    uint8_t* qState,        // [n_heads, qRowCount, 72]  bf16, head-major (Q-TILE)
    uint8_t* kState,        // [n_heads, P, 72]  bf16, head-major (FULL P)
    uint8_t* vState,        // [n_heads, P, 72]  bf16, head-major (FULL P)
    uint8_t* out,           // [n_heads, qRowCount, 72]  f32,  head-major (Q-TILE)
    uint32_t p,             // K/V sequence length P (real, unpadded)
    uint32_t qRowCount,     // K2: # of Q rows THIS call owns, decoupled from p.
                            // Q/O buffers are qRowCount-tall (head-major stride
                            // qRowCount*HD_REAL); K/V stay P-tall. For an
                            // untiled full-P call, pass qRowCount == p.
    uint32_t nHeads,        // 16
    float    scale,         // 1/sqrt(head_dim), FFI-provided
    sycl::nd_item<2>& ndi) {

  constexpr float LOG2E = sycl::ext::intel::esimd::detail::log2e;
  const float attnScoreMul = scale * LOG2E;

  constexpr uint32_t HD = 80;            // padded from 72 (in-register only)
  constexpr uint32_t HD_REAL = 72;       // real plane width (host buffers)
  constexpr uint32_t HD_BLKS = 5;        // HD / 16
  constexpr uint32_t Q_ROWS = 8;
  constexpr uint32_t WG_Q_ROWS = 128;
  constexpr uint32_t KV_CHUNK = 128;     // unchanged from reference
  constexpr uint32_t KV_PER_SG = 16;
  constexpr uint32_t KV_BLKS = 8;
  constexpr uint32_t Q_PAIRS = 2;
  constexpr uint32_t Q_TILES = 8;
  constexpr uint32_t Q_GRPS = 4;
  constexpr uint32_t D_BLKS_PER_SG = 1;  // active sg_i own 1 d-block
  constexpr uint32_t N_DOUT_SG = 5;      // sg_i 0..4 active for S@V/store

  constexpr uint32_t Q_SLM_BASE   = 0x00000;
  constexpr uint32_t S_SLM_BASE   = 0x05000;
  constexpr uint32_t MAX_SLM_BASE = 0x0D000;
  constexpr uint32_t SUM_SLM_BASE = 0x0E000;
  constexpr uint32_t TOTAL_SLM    = 0x0F000;

  __ESIMD_NS::slm_init(TOTAL_SLM);
  __esimd_nbarrier_init(1);

  int32_t tid = ndi.get_local_id(0);
  int32_t sg_i = tid & 7;
  int32_t sg_j = tid >> 3;
  int32_t headIdx = ndi.get_group(0);
  int32_t qBlock = ndi.get_group(1);

  // Plain MHA: n_q_heads == n_kv_heads, groupSize=1, no GQA.
  int32_t kvHeadIdx = headIdx;

  // K2: Q-load / O-store heights are keyed on qRowCount (the # of Q rows this
  // call owns), NOT p. K/V lengths stay keyed on the full p (non-causal —
  // every Q row must see all P K/V rows).
  uint32_t activationLength = qRowCount;
  uint32_t kvSeqLen = p;

  // Per-head plane base pointers (head-major, REAL plane width HD_REAL=72 —
  // only in-register tiles pad to 80). K2: Q and O planes are qRowCount-tall,
  // so their per-head stride is qRowCount*HD_REAL; K/V planes are P-tall, so
  // theirs is p*HD_REAL. These MUST differ for a Q-tiled call (qRowCount<p),
  // else Q/O head addressing strides over the wrong span and corrupts across
  // heads.
  uint32_t qo_plane_elems = qRowCount * HD_REAL;
  uint32_t kv_plane_elems = p * HD_REAL;
  uint16_t* qHead = (uint16_t*)qState + (uint32_t)headIdx   * qo_plane_elems;
  uint16_t* kHead = (uint16_t*)kState + (uint32_t)kvHeadIdx * kv_plane_elems;
  uint16_t* vHead = (uint16_t*)vState + (uint32_t)kvHeadIdx * kv_plane_elems;
  float*    oHead = (float*)out       + (uint32_t)headIdx   * qo_plane_elems;

  // Widths/heights in bytes. Surface is 72-wide (real), NOT the whole-tensor
  // base and NOT HD(80)-wide. §E.2 hard invariant: this MUST stay
  // HD_REAL*2-1 (143), NOT HD*2-1 (159) — the LSC 2D block-load hardware
  // zero-fills any column beyond this configured width, which is what makes
  // d-block 4's pad columns (72-79) come back zero with no explicit-zero
  // code (see the 3 load sites below). Widening this to HD would silently
  // read/corrupt real neighbor-row/head data instead of zero-padding.
  uint32_t widthInByteQ  = HD_REAL * sizeof(uint16_t) - 1;   // 143
  uint32_t widthInByteKV = HD_REAL * sizeof(uint16_t) - 1;   // 143
  uint32_t heightQ  = activationLength - 1;
  uint32_t heightKv = kvSeqLen - 1;

  uint32_t qGlobalY = qBlock * WG_Q_ROWS;
  // Column offsets collapse to 0 — head selection is via the plane base ptr.
  uint32_t qGlobalX = 0;
  uint32_t kvGlobalX = 0;

  // ============================================================
  // COOPERATIVE Q LOAD TO SLM (load as u32 chunks, SLM layout unchanged)
  // Each thread loads 4 tiles of [16 q × 8 u32=16 bf16].
  // d_blk=4 reads uint32 cols 32-35 valid (real cols 64-71) / 36-39 OOB
  // (pad cols 72-79) — hardware zero-fills at the surface's configured
  // width (widthInByteQ, §E.2); no explicit-zero code needed (§E).
  // ============================================================
  {
    __ESIMD_ENS::config_2d_mem_access<uint32_t, 8, 16, 1> payloadQ(
      (uint32_t*)qHead, widthInByteQ, heightQ, widthInByteQ, 0, 0);

    #pragma unroll
    for (int t = 0; t < 4; t++) {
      int tile_id = tid * 4 + t;
      int d_blk = tile_id >> 3;
      int q_tile = tile_id & 7;

      payloadQ.set_x(d_blk * 8);
      payloadQ.set_y(qGlobalY + q_tile * 16);

      simd<uint32_t, 128> qTile = __ESIMD_ENS::lsc_load_2d<uint32_t, 8, 16, 1, true, false,
        __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadQ);

      // d_blk==4 (uint32 cols 32-39): the LSC 2D block-load hardware
      // zero-fills columns beyond the surface's configured width
      // (widthInByteQ = HD_REAL*2-1, see §E.2) — cols 36-39 (bf16 72-79,
      // pad) come back zero already; no explicit zeroing needed here.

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

  // K/V payloads use uint16 because bf16 type has the same 2-byte layout.
  __ESIMD_ENS::config_2d_mem_access<uint16_t, 16, 16, 1> payloadK(
    (uint16_t*)kHead, widthInByteKV, heightKv, widthInByteKV, kvGlobalX, 0);
  __ESIMD_ENS::config_2d_mem_access<uint16_t, 16, 16, 1> payloadKpf(
    (uint16_t*)kHead, widthInByteKV, heightKv, widthInByteKV, kvGlobalX, 0);
  __ESIMD_ENS::config_2d_mem_access<uint16_t, 16, 16, 1> payloadV(
    (uint16_t*)vHead, widthInByteKV, heightKv, widthInByteKV, kvGlobalX, 0);
  // Vpf prefetch is a perf-only cache hint (not required for correctness);
  // recomputed against the 72-wide pitch, offset sg_i*16 (D_BLKS_PER_SG=1).
  __ESIMD_ENS::config_2d_mem_access<uint32_t, 8, 16, 1> payloadVpf(
    (uint32_t*)vHead, widthInByteKV, heightKv, widthInByteKV, 0, 0);

  // Prefetch K[0] + K[1]
  {
    uint32_t init_kv_row = sg_i * KV_PER_SG;
    payloadKpf.set_y(init_kv_row);
    #pragma unroll
    for (int d = 0; d < HD_BLKS; d++) {
      payloadKpf.set_x(d * 16);
      __ESIMD_ENS::lsc_prefetch_2d<uint16_t, 16, 16, 1, false, false,
        __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadKpf);
    }
    if (kvOuterLoops > 1) {
      uint32_t next_kv_row = KV_CHUNK + sg_i * KV_PER_SG;
      payloadKpf.set_y(next_kv_row);
      #pragma unroll
      for (int d = 0; d < HD_BLKS; d++) {
        payloadKpf.set_x(d * 16);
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

    payloadK.set_y(sg_i * KV_PER_SG);
    payloadK.set_x(0);
    simd<uint16_t, 256> K_both_u16 = __ESIMD_ENS::lsc_load_2d<uint16_t, 16, 16, 1, false, false,
      __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadK);

    #pragma unroll
    for (int d = 0; d < HD_BLKS; d++) {
      // Vpf prefetch walks contiguous V rows.
      payloadVpf.set_y((d >> 1) * 16);
      payloadVpf.set_x(sg_i * 16 + (d & 1) * 8);
      __ESIMD_ENS::lsc_prefetch_2d<uint32_t, 8, 16, 1, false, false,
        __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadVpf);

      auto K_both = K_both_u16.bit_cast_view<bf16>();
      simd<bf16, 128> K_sb0(K_both.select<128, 1>(0).data());
      simd<bf16, 128> K_sb1(K_both.select<128, 1>(128).data());
      // d-block 4 (bf16 cols 64-79, real 64-71 / pad 72-79): payloadK's
      // width (widthInByteKV = HD_REAL*2-1, see §E.2) means the LSC 2D
      // block-load hardware zero-fills cols 72-79 already — K_sb0/K_sb1
      // come back pre-zeroed for the pad region, no explicit-zero needed.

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
        payloadK.set_x((d + 1) * 16);
        K_both_u16 = __ESIMD_ENS::lsc_load_2d<uint16_t, 16, 16, 1, false, false,
          __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadK);
      }
    }
  }

  // ============================================================
  // OUTER LOOP (noncausal: sweeps ALL kvOuterLoops, no skip)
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

    // SLM visibility fence (r2r determinism). See sdp_hd256_bf16io_causal.h
    // for the full rationale — copied byte-for-byte.
    __ESIMD_NS::fence<__ESIMD_NS::fence_mask::global_coherent_fence |
                      __ESIMD_NS::fence_mask::local_barrier>();
    __esimd_nbarrier_arrive(0, 0, 32, 32);

    if (outerIter < kvOuterLoops - 1) {
      uint32_t next_kv_start = (outerIter + 1) * KV_CHUNK;
      uint32_t next_kv_row = next_kv_start + sg_i * KV_PER_SG;

      ST_next = 0;

      payloadK.set_y(next_kv_row);
      payloadK.set_x(0);
      simd<uint16_t, 256> K_both_u16 = __ESIMD_ENS::lsc_load_2d<uint16_t, 16, 16, 1, false, false,
        __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadK);

      #pragma unroll
      for (int d = 0; d < HD_BLKS; d++) {
        payloadVpf.set_y(next_kv_start + (d >> 1) * 16);
        payloadVpf.set_x(sg_i * 16 + (d & 1) * 8);
        __ESIMD_ENS::lsc_prefetch_2d<uint32_t, 8, 16, 1, false, false,
          __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadVpf);

        auto K_both = K_both_u16.bit_cast_view<bf16>();
        simd<bf16, 128> K_sb0(K_both.select<128, 1>(0).data());
        simd<bf16, 128> K_sb1(K_both.select<128, 1>(128).data());
        // d-block 4: same hardware zero-fill as the prologue K load above
        // (payloadK's width is widthInByteKV = HD_REAL*2-1, §E.2) — no
        // explicit-zero needed for the pad cols 72-79.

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
          payloadK.set_x((d + 1) * 16);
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

    // S scatter (fp16 weights instead of bf16) — copied verbatim, unaffected
    // by HD (S_SLM is purely KV-axis/Q-axis).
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

    // SLM visibility fence (r2r determinism) — same rationale as the MAX
    // fence above. Copied byte-for-byte.
    __ESIMD_NS::fence<__ESIMD_NS::fence_mask::global_coherent_fence |
                      __ESIMD_NS::fence_mask::local_barrier>();
    __esimd_nbarrier_arrive(0, 0, 32, 32);

    fp32_sum = fp32_sum * delta_f32 + local_sum;

    uint32_t kpf_row = kv_row + 2 * KV_CHUNK;

    // Load V as bf16, convert to fp16 for SxV DPAS. Only active sg_i (< 5)
    // do real work here; idle sg_i (5,6,7) skip S@V + store entirely.
    if (sg_i < N_DOUT_SG) {
      uint32_t vRow0 = kv_start;
      payloadV.set_y(vRow0);
      payloadV.set_x(sg_i * 16);
      simd<uint16_t, 256> V_bf16_u16 = __ESIMD_ENS::lsc_load_2d<uint16_t, 16, 16, 1, false, true,
        __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadV);

      // Convert V from bf16 to fp16
      simd<fp16, 256> V_fp16;
      {
        auto V_bf16 = V_bf16_u16.bit_cast_view<bf16>();
        #pragma unroll
        for (int i = 0; i < 16; i++) {
          simd<float, 16> cvt = V_bf16.select<16, 1>(i * 16);
          V_fp16.select<16, 1>(i * 16) = cvt;
        }
      }
      // d-block 4 (sg_i==4, cols 64-79 of which 72-79 pad): payloadV's width
      // (widthInByteKV = HD_REAL*2-1, §E.2) means the LSC 2D block-load
      // hardware zero-fills cols 72-79 already (VNNI transform applied
      // post-clamp) — no explicit-zero needed.

      payloadKpf.set_y(kpf_row);
      payloadKpf.set_x(0);
      __ESIMD_ENS::lsc_prefetch_2d<uint16_t, 16, 16, 1, false, false,
        __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadKpf);
      payloadKpf.set_x(16);
      __ESIMD_ENS::lsc_prefetch_2d<uint16_t, 16, 16, 1, false, false,
        __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadKpf);

      // Apply fp16 compensation to fp16 accumulator (native multiply)
      #pragma unroll
      for (int qg = 0; qg < Q_GRPS; qg++) {
        #pragma unroll
        for (int q = 0; q < Q_ROWS; q++) {
          fp16 d = delta[qg * Q_ROWS + q];
          A_tile.select<16, 1>(qg * 128 + q * 16) *= d;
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
          acc = dpas<8, 8, fp16, fp16, fp16, fp16>(simd<fp16, 128>(acc.data()), simd<fp16, 256>(V_fp16.data()), simd<fp16, 128>(S0.data())); }
        { auto acc = A_tile.select<128, 1>(1 * 128);
          acc = dpas<8, 8, fp16, fp16, fp16, fp16>(simd<fp16, 128>(acc.data()), simd<fp16, 256>(V_fp16.data()), simd<fp16, 128>(S1.data())); }
        { auto acc = A_tile.select<128, 1>(2 * 128);
          acc = dpas<8, 8, fp16, fp16, fp16, fp16>(simd<fp16, 128>(acc.data()), simd<fp16, 256>(V_fp16.data()), simd<fp16, 128>(S2.data())); }
        { auto acc = A_tile.select<128, 1>(3 * 128);
          acc = dpas<8, 8, fp16, fp16, fp16, fp16>(simd<fp16, 128>(acc.data()), simd<fp16, 256>(V_fp16.data()), simd<fp16, 128>(S3.data())); }
      }

      #pragma unroll
      for (int kv_blk = 1; kv_blk < KV_BLKS; kv_blk++) {
        uint32_t vRow = kv_start + kv_blk * 16;

        payloadV.set_y(vRow);
        payloadV.set_x(sg_i * 16);
        V_bf16_u16 = __ESIMD_ENS::lsc_load_2d<uint16_t, 16, 16, 1, false, true,
          __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadV);

        // Convert V from bf16 to fp16
        {
          auto V_bf16 = V_bf16_u16.bit_cast_view<bf16>();
          #pragma unroll
          for (int i = 0; i < 16; i++) {
            simd<float, 16> cvt = V_bf16.select<16, 1>(i * 16);
            V_fp16.select<16, 1>(i * 16) = cvt;
          }
        }
        // d-block 4: same hardware zero-fill as the V load above — no
        // explicit-zero needed for the pad cols 72-79.

        payloadKpf.set_y(kpf_row);
        payloadKpf.set_x((kv_blk * 2) * 16);
        __ESIMD_ENS::lsc_prefetch_2d<uint16_t, 16, 16, 1, false, false,
          __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadKpf);
        payloadKpf.set_x((kv_blk * 2 + 1) * 16);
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
            acc = dpas<8, 8, fp16, fp16, fp16, fp16>(simd<fp16, 128>(acc.data()), simd<fp16, 256>(V_fp16.data()), simd<fp16, 128>(S0.data())); }
          { auto acc = A_tile.select<128, 1>(1 * 128);
            acc = dpas<8, 8, fp16, fp16, fp16, fp16>(simd<fp16, 128>(acc.data()), simd<fp16, 256>(V_fp16.data()), simd<fp16, 128>(S1.data())); }
          { auto acc = A_tile.select<128, 1>(2 * 128);
            acc = dpas<8, 8, fp16, fp16, fp16, fp16>(simd<fp16, 128>(acc.data()), simd<fp16, 256>(V_fp16.data()), simd<fp16, 128>(S2.data())); }
          { auto acc = A_tile.select<128, 1>(3 * 128);
            acc = dpas<8, 8, fp16, fp16, fp16, fp16>(simd<fp16, 128>(acc.data()), simd<fp16, 256>(V_fp16.data()), simd<fp16, 128>(S3.data())); }
        }
      }
    } else {
      // Idle sg_i (5,6,7): still must participate in the S sync barrier so
      // the active threads' wait(0,0,32) is satisfied (32 = full WG).
      __esimd_nbarrier(0, 0, 32);  // wait: S sync complete
    }

    ST_tile = ST_next;
  }

  // ============================================================
  // FINAL OUTPUT (fp16 accumulator → fp32 → f32 store, no bf16 conversion)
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

  // sg_i 0-4 store; sg_i 5,6,7 store nothing (idle for S@V + final store).
  if (sg_i < N_DOUT_SG) {
    uint32_t d_start = sg_i * 16;

    // Output surface: f32, real 72-wide plane (width bytes = 72*4-1 = 287).
    // K2: outH = qRowCount-1 (activationLength == qRowCount here). This is the
    // partial-last-Q-tile OOB guard: when qRowCount is not a multiple of 128,
    // the last qBlock's set_y(qGlobalY + ...) addresses rows >= qRowCount; the
    // LSC 2D block-store hardware clamps against this configured surface height
    // and DROPS those OOB rows (no host-side guard needed), exactly as the
    // §E.2 width-clamp drops the HD pad columns.
    uint32_t outW = HD_REAL * sizeof(float) - 1;
    uint32_t outH = activationLength - 1;
    __ESIMD_ENS::config_2d_mem_access<float, 16, 8, 1> payloadO(
      (float*)oHead, outW, outH, outW, 0, 0);

    bool is_last_dblk = (sg_i == N_DOUT_SG - 1);
    // sg_i 0-3: full 16-col store. sg_i=4: narrow 8-col store (cols 64-71
    // real only; cols 72-79 are pad and must not be written past the
    // 72-wide surface) — explicit narrow store, don't rely on clamp.

    #pragma unroll
    for (int qg = 0; qg < Q_GRPS; qg++) {
      // Convert fp16 accumulator to fp32 (no alpha scaling — plain SDP,
      // normAlpha is not part of this FFI contract).
      simd<float, 128> fOut = A_tile.select<128, 1>(qg * 128);

      #pragma unroll
      for (int q = 0; q < Q_ROWS; q++) {
        float inv = inv_sum[qg * Q_ROWS + q];
        fOut.select<16, 1>(q * 16) *= inv;
      }

      payloadO.set_x(d_start);
      payloadO.set_y(qGlobalY + sg_j * 32 + qg * Q_ROWS);

      if (!is_last_dblk) {
        __ESIMD_ENS::lsc_store_2d<float, 16, 8, 1,
          __ESIMD_ENS::cache_hint::write_back, __ESIMD_ENS::cache_hint::write_back>(payloadO, fOut);
      } else {
        // Narrow 8-column store: only cols 64-71 (real) of this d-block.
        __ESIMD_ENS::config_2d_mem_access<float, 8, 8, 1> payloadONarrow(
          (float*)oHead, outW, outH, outW, d_start, qGlobalY + sg_j * 32 + qg * Q_ROWS);
        simd<float, 64> fOutNarrow;
        #pragma unroll
        for (int q = 0; q < Q_ROWS; q++) {
          fOutNarrow.select<8, 1>(q * 8) = fOut.select<8, 1>(q * 16);
        }
        __ESIMD_ENS::lsc_store_2d<float, 8, 8, 1,
          __ESIMD_ENS::cache_hint::write_back, __ESIMD_ENS::cache_hint::write_back>(payloadONarrow, fOutNarrow);
      }
    }
  }
}
