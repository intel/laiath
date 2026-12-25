// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// BF16 HD=128 GQA Flash Attention (prefill), doubleGRF satellite-DLL TU.
//
// Exports (laiath_kernels_lgrf):
//   laiath_esimd_sdp_hd128_bf16_causal_paged_lgrf  paged K/V (engine FA pool, block_table)
//   laiath_esimd_sdp_hd128_bf16_relbias_sink[_paged]_lgrf  + rel-pos bias, sink, window (Inkling2)
// (The flat-K/V plain causal entry was removed: no caller. The flat relbias_sink
// entry is kept as recent work and as a test anchor of the EXT body.)
//
// Candidate (node 1): intra-WG KV-split (flash-decoding style). The 32-thread WG is
// split into S independent groups of 32/S threads. Every group owns the SAME
// (32*NSJ query rows, 1 head) tile (NSJ = 4/S) and walks an interleaved 1/S of the
// visible 128-token KV chunks (chunk c belongs to group c % S) with its own named
// barrier, so the groups' softmax / SLM-sync phases overlap each other's DPAS phases
// and the grid has S x more WGs of S x less serial work. One WG-wide barrier at the
// end merges the S online-softmax partials (skip-self: group 0 keeps its partial in
// registers, groups 1..S-1 publish fp32 O + max + sum to SLM). Per-thread tile math
// (dpas<8,8> QK/PV, accumulator types, doubleGRF) is the baseline's, unchanged.
// Causal: the per-element mask is applied only on chunks that touch the diagonal and
// fully masked chunks are never visited.
//
// Kernel bodies: the plain causal / non-causal entries run the KV-split body below
// (sdpHd128Bf16CausalKvSplit). The EXT entries (relbias_sink[_paged]) keep the
// single-group body of sdp_hd128_bf16_causal.h (sdpHd128Bf16Causal<..., EXT = true>),
// which the KV-split body does not implement (rel-pos bias, sink, sliding window).
//
// Both entries return -1 on an invalid argument (nothing is launched) so the
// caller can fall back; 0 means the kernel was submitted (async, in-order queue).

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

#if defined(_WIN32)
  #define LAIATH_LGRF_API __declspec(dllexport)
#else
  #define LAIATH_LGRF_API __attribute__((visibility("default")))
#endif

extern "C" __declspec(dllimport) void* laiath_get_active_queue_ptr(void);

static sycl::queue& get_queue() {
    // Re-fetch the shared queue pointer on every call (gpu_shutdown/gpu_init can
    // replace the queue within one process) — same rule as the HD=256 TU.
    // No local device selection: the queue comes only from laiath_gpu_init
    // (device_selection_guard_test); a null queue is fatal, as in
    // sdp_decode_multiq_v2_lgrf.cpp get_queue_lgrf().
    void* ptr = laiath_get_active_queue_ptr();
    if (!ptr) {
        std::fprintf(stderr, "[LAIATH-LGRF-SDP128] FATAL: main DLL active queue is null "
                             "(laiath_gpu_init not called)\n");
        std::abort();
    }
    return *reinterpret_cast<sycl::queue*>(ptr);
}

#define __ESIMD_NS sycl::ext::intel::esimd
#define __ESIMD_ENS sycl::ext::intel::experimental::esimd
#ifndef ESIMD_INLINE
#define ESIMD_INLINE inline __attribute__((always_inline))
#endif
#ifndef FP32_MIN
#define FP32_MIN -3.402823466e+38f
#endif
// FP32_MIN must stay finite. A causally fully masked chunk visited by a later KV group has every score = FP32_MIN, so
// its online-softmax step computes p = exp2(s*c - m*c) = exp2(0) = 1 and delta = 1: finite partials that the merge
// removes exactly (weight exp2((FP32_MIN - M) * c) underflows to 0). With -inf the same steps are (-inf) - (-inf) = NaN
// and the NaN survives the 0 weight. Enforced here instead of a per-chunk guard (measured +3% at 4096 tokens).
static_assert(FP32_MIN >= -3.402823466e+38f && FP32_MIN < -1.0e+38f,  // finite: >= -FLT_MAX
              "sdp_hd128: FP32_MIN is the finite mask sentinel; -inf turns fully masked chunk partials into NaN");

using namespace sycl::ext::intel::esimd;
using namespace sycl::ext::intel::esimd::xmx;
using namespace sycl::ext::intel::experimental::esimd;

using bf16 = sycl::ext::oneapi::bfloat16;

// EXT body (sdpHd128Bf16Causal<HD, IS_CAUSAL, IS_PAGED, EXT>) for the relbias_sink entries
// and the negative-control build.
#include "sdp_hd128_bf16_causal.h"
#include "sdp_hd128_relbias_sink_decode.h"

// Template parameters:
//   HD         : head dim (128 only)
//   IS_CAUSAL  : causal mask (chunked prefill: Q row i is at abs position kv_len-q_len+i)
//   IS_PAGED   : paged K/V through block_table
//   S          : KV-split groups per WG (1, 2 or 4); 32/S threads per group,
//                a WG covers 32*(4/S) query rows of one head.
// Grid: nd_range<2>({32 * headQ, ceil(q_len / (32*(4/S)))}, {32, 1}), doubleGRF.
template<uint32_t HD, bool IS_CAUSAL, bool IS_PAGED, uint32_t S>
ESIMD_INLINE void sdpHd128Bf16CausalKvSplit(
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
    uint32_t total_pool_rows = 0) {

  static_assert(HD == 128,
      "sdpHd128Bf16CausalKvSplit: the thread/column split (8 sg_i x 16 cols, 8 d-blocks) is derived for HD=128 only");
  static_assert(S == 1 || S == 2 || S == 4, "KV-split groups must be 1, 2 or 4");

  constexpr float INV_SQRT_HD = 0.08838834764831845f;   // 1/sqrt(128)
  constexpr float LOG2E = sycl::ext::intel::esimd::detail::log2e;
  constexpr float attnScoreMul = INV_SQRT_HD * LOG2E;
  constexpr uint32_t HD_BLKS = HD / 16;   // 8
  constexpr uint32_t Q_ROWS = 8;
  constexpr uint32_t KV_CHUNK = 128;
  constexpr uint32_t KV_PER_SG = 16;
  constexpr uint32_t KV_BLKS = 8;
  constexpr uint32_t Q_PAIRS = 2;
  constexpr uint32_t Q_GRPS = 4;                       // 8-row groups per sg_j
  constexpr uint32_t N_SG_I = 8;
  constexpr uint32_t NSJ = 4 / S;                      // sg_j per group
  constexpr uint32_t THR = N_SG_I * NSJ;               // threads per group
  constexpr uint32_t QROWS = 32 * NSJ;                 // q rows per WG
  constexpr uint32_t Q_TILES = 2 * NSJ;                // 16-row q tiles per d-block
  constexpr uint32_t TPK = Q_GRPS * NSJ;               // S tiles (8q x 16kv) per kv 16-block
  constexpr uint32_t Q_TILES_TOTAL = HD_BLKS * Q_TILES;               // 512 B tiles
  constexpr uint32_t Q_LOAD_ITERS = (Q_TILES_TOTAL + 31) / 32;

  constexpr uint32_t Q_SLM_BASE    = 0;
  constexpr uint32_t S_SLM_BASE    = Q_SLM_BASE + Q_TILES_TOTAL * 512;
  constexpr uint32_t S_SLM_HALF    = N_SG_I * TPK * 256;       // per group
  constexpr uint32_t MAX_SLM_BASE  = S_SLM_BASE + S * S_SLM_HALF;
  constexpr uint32_t MAX_SLM_HALF  = N_SG_I * QROWS * 4;
  constexpr uint32_t SUM_SLM_BASE  = MAX_SLM_BASE + S * MAX_SLM_HALF;
  constexpr uint32_t MXF_SLM_BASE  = SUM_SLM_BASE + S * MAX_SLM_HALF;
  constexpr uint32_t XCH_SLM_BASE  = MXF_SLM_BASE + S * QROWS * 4;
  constexpr uint32_t XCH_THREAD    = 2048;                     // 512 fp32 per thread
  constexpr uint32_t TOTAL_SLM     = XCH_SLM_BASE + (S - 1) * THR * XCH_THREAD;

  __ESIMD_NS::slm_init(TOTAL_SLM);
  __esimd_nbarrier_init(S + 1);  // id 0 is the implicit WG barrier; groups use ids 1..S

  int32_t tid = ndi.get_local_id(0);
  int32_t grp = tid / (int32_t)THR;          // KV-split group (0..S-1)
  int32_t lt  = tid % (int32_t)THR;
  int32_t sg_i = lt & 7;
  int32_t sg_j = lt >> 3;
  int32_t headIdx = ndi.get_group(0);
  int32_t qBlock = ndi.get_group(1);

  int32_t groupSize = headQ / headKv;
  int32_t kvHeadIdx = headIdx / groupSize;

  uint32_t widthInByteQ  = headQ  * HD * sizeof(uint16_t) - 1;
  uint32_t widthInByteKV = headKv * HD * sizeof(uint16_t) - 1;
  uint32_t heightQ  = activationLength - 1;
  // Paged: surface height spans the physical pool, not the logical kv length.
  uint32_t heightKv = IS_PAGED ? (total_pool_rows - 1) : (kvSeqLen - 1);

  // Paged row translator (page index of a speculative prefetch past the last logical
  // page is clamped to the last in-window page so no stale/sentinel entry is read).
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

  uint32_t qGlobalY = qBlock * QROWS;
  uint32_t qGlobalX = headIdx * HD;
  uint32_t kvGlobalX = kvHeadIdx * HD;

  // ============================================================
  // COOPERATIVE Q LOAD TO SLM (all S groups): tiles of [16 q x 16 d],
  // tile_id = d_blk * Q_TILES + q_tile.
  // ============================================================
  {
    __ESIMD_ENS::config_2d_mem_access<uint32_t, 8, 16, 1> payloadQ(
      (uint32_t*)qState, widthInByteQ, heightQ, widthInByteQ, 0, 0);

    #pragma unroll
    for (int t = 0; t < (int)Q_LOAD_ITERS; t++) {
      int tile_id = tid + t * 32;
      if (tile_id < (int)Q_TILES_TOTAL) {
        int d_blk = tile_id / (int)Q_TILES;
        int q_tile = tile_id % (int)Q_TILES;

        payloadQ.set_x((qGlobalX >> 1) + d_blk * 8);
        payloadQ.set_y(qGlobalY + q_tile * 16);

        simd<uint32_t, 128> qTile = __ESIMD_ENS::lsc_load_2d<uint32_t, 8, 16, 1, true, false,
          __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadQ);

        uint32_t slm_off = Q_SLM_BASE + tile_id * 512;
        slm_block_store<uint32_t, 64>(slm_off, qTile.select<64, 1>(0));
        slm_block_store<uint32_t, 64>(slm_off + 256, qTile.select<64, 1>(64));
      }
    }
  }

  barrier();

  simd<float, 512> A_tile = 0;
  simd<float, 512> ST_tile;
  simd<float, 512> ST_next;
  simd<float, 32> fp32_max = FP32_MIN;
  simd<float, 32> fp32_sum = 0;
  simd<float, 32> delta;

  int32_t kvChunks = (kvSeqLen + KV_CHUNK - 1) / KV_CHUNK;

  // Causal offset: Q[0] has absolute position kv_len - q_len (chunked prefill).
  const int32_t causal_offset = (int32_t)(kvSeqLen - activationLength);

  // Early-exit cap under causal: this WG's Q rows need KV only up to its last
  // Q row's absolute position.
  if constexpr (IS_CAUSAL) {
    uint32_t last_q_in_wg = qGlobalY + QROWS - 1;
    if (last_q_in_wg >= activationLength) last_q_in_wg = activationLength - 1;
    int32_t needed = (int32_t)((last_q_in_wg + causal_offset + 1 + KV_CHUNK - 1) / KV_CHUNK);
    if (needed < kvChunks) kvChunks = needed;
  }

  // This group's chunks: grp, grp+S, grp+2S, ... < kvChunks.
  const int32_t nMine = (kvChunks > grp) ? ((kvChunks - grp + (int32_t)S - 1) / (int32_t)S) : 0;

  constexpr uint32_t CHUNK_STRIDE = S * KV_CHUNK;

  const uint32_t S_BASE_G   = S_SLM_BASE + grp * S_SLM_HALF;
  const uint32_t MAX_BASE_G = MAX_SLM_BASE + grp * MAX_SLM_HALF;

  // Named-barrier ids must be compile-time constants: the group body is a generic
  // lambda instantiated once per group id G (dispatched on grp below).
  auto group_body = [&](auto G_c) __attribute__((always_inline)) {
  constexpr int G = decltype(G_c)::value;
  __ESIMD_ENS::config_2d_mem_access<uint16_t, 16, 16, 1> payloadK(
    (uint16_t*)kState, widthInByteKV, heightKv, widthInByteKV, kvGlobalX, 0);
  __ESIMD_ENS::config_2d_mem_access<uint16_t, 16, 16, 1> payloadKpf(
    (uint16_t*)kState, widthInByteKV, heightKv, widthInByteKV, kvGlobalX, 0);
  __ESIMD_ENS::config_2d_mem_access<uint16_t, 16, 16, 1> payloadV(
    (uint16_t*)vState, widthInByteKV, heightKv, widthInByteKV, kvGlobalX, 0);
  __ESIMD_ENS::config_2d_mem_access<uint32_t, 8, 16, 1> payloadVpf(
    (uint32_t*)vState, widthInByteKV, heightKv, widthInByteKV, 0, 0);

  ST_tile = 0;

  const uint32_t first_start = grp * KV_CHUNK;
  // Prefetch K[first] and K[second].
  {
    uint32_t init_kv_row = first_start + sg_i * KV_PER_SG;
    payloadKpf.set_y(HD128_TRANSLATE_KV_ROW(init_kv_row));
    #pragma unroll
    for (int d = 0; d < (int)HD_BLKS; d++) {
      payloadKpf.set_x(kvGlobalX + d * 16);
      __ESIMD_ENS::lsc_prefetch_2d<uint16_t, 16, 16, 1, false, false,
        __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadKpf);
    }
    if (nMine > 1) {
      uint32_t next_kv_row = first_start + CHUNK_STRIDE + sg_i * KV_PER_SG;
      payloadKpf.set_y(HD128_TRANSLATE_KV_ROW(next_kv_row));
      #pragma unroll
      for (int d = 0; d < (int)HD_BLKS; d++) {
        payloadKpf.set_x(kvGlobalX + d * 16);
        __ESIMD_ENS::lsc_prefetch_2d<uint16_t, 16, 16, 1, false, false,
          __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadKpf);
      }
    }
  }

  // One QK^T pass for a 128-token chunk: K tiles are loaded two d-blocks ahead
  // (3-deep register ring) so the load latency overlaps the DPAS of earlier blocks.
  auto qk_pass = [&](simd<float, 512>& ST, uint32_t kv_row_abs, uint32_t vpf_first)
      __attribute__((always_inline)) {
    payloadK.set_y(HD128_TRANSLATE_KV_ROW(kv_row_abs));
    simd<uint16_t, 256> Kb[3];
    payloadK.set_x(kvGlobalX);
    Kb[0] = __ESIMD_ENS::lsc_load_2d<uint16_t, 16, 16, 1, false, false,
          __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadK);
    payloadK.set_x(kvGlobalX + 16);
    Kb[1] = __ESIMD_ENS::lsc_load_2d<uint16_t, 16, 16, 1, false, false,
          __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadK);

    #pragma unroll
    for (int d = 0; d < (int)HD_BLKS; d++) {
      if (d + 2 < (int)HD_BLKS) {
        payloadK.set_x(kvGlobalX + (d + 2) * 16);
        Kb[(d + 2) % 3] = __ESIMD_ENS::lsc_load_2d<uint16_t, 16, 16, 1, false, false,
          __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadK);
      }
      if constexpr (!IS_PAGED) {
        payloadVpf.set_y(vpf_first + d * 16);
        payloadVpf.set_x(kvGlobalX / 2 + sg_i * 8);
        __ESIMD_ENS::lsc_prefetch_2d<uint32_t, 8, 16, 1, false, false,
          __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadVpf);
      }

      auto K_both = Kb[d % 3].bit_cast_view<bf16>();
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

      { auto acc = ST.select<128, 1>(0);
        acc = dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(acc.data()), simd<bf16, 256>(Q_vnni0.data()), K_sb0); }
      { auto acc = ST.select<128, 1>(128);
        acc = dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(acc.data()), simd<bf16, 256>(Q_vnni0.data()), K_sb1); }
      { auto acc = ST.select<128, 1>(256);
        acc = dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(acc.data()), simd<bf16, 256>(Q_vnni1.data()), K_sb0); }
      { auto acc = ST.select<128, 1>(384);
        acc = dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(acc.data()), simd<bf16, 256>(Q_vnni1.data()), K_sb1); }
    }
  };

  // ============================================================
  // PROLOGUE: QK[first] -> ST_tile
  // ============================================================
  qk_pass(ST_tile, first_start + sg_i * KV_PER_SG, first_start);

  // ============================================================
  // OUTER LOOP over this group's 128-row KV chunks
  // ============================================================
  for (int32_t outerIter = 0; outerIter < nMine; outerIter++) {
    uint32_t kv_start = first_start + outerIter * CHUNK_STRIDE;


    // ---- Boundary mask: KV >= kvSeqLen -> FP32_MIN (only the globally last chunk) ----
    if (kv_start + KV_CHUNK > kvSeqLen) {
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

    // ---- CAUSAL MASK: only chunks that touch this thread's diagonal ----
    if constexpr (IS_CAUSAL) {
      const int32_t thr_min_pos = (int32_t)(qGlobalY + sg_j * 32) + causal_offset;
      if ((int32_t)(kv_start + KV_CHUNK - 1) > thr_min_pos) {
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
      slm_block_store<float, 16>(MAX_BASE_G + (sg_i * QROWS + q_base) * 4,
        local_max.select<16, 1>(qp * 16));
    }

    // SLM visibility fence before the named-barrier arrive (r2r determinism).
    __ESIMD_NS::fence<__ESIMD_NS::fence_mask::global_coherent_fence |
                      __ESIMD_NS::fence_mask::local_barrier>();
    __esimd_nbarrier_arrive(G + 1, 0, THR, THR);

    if (outerIter < nMine - 1) {
      uint32_t next_kv_start = kv_start + CHUNK_STRIDE;
      uint32_t next_kv_row = next_kv_start + sg_i * KV_PER_SG;

      ST_next = 0;
      qk_pass(ST_next, next_kv_row, next_kv_start);
    }

    __esimd_nbarrier(0 /*wait*/, G + 1, THR);  // wait: max sync complete

    simd<float, 32> global_max = FP32_MIN;
    #pragma unroll
    for (int si = 0; si < (int)N_SG_I; si++) {
      #pragma unroll
      for (int qp = 0; qp < (int)Q_PAIRS; qp++) {
        uint32_t q_base = sg_j * 32 + qp * 16;
        simd<float, 16> m = slm_block_load<float, 16>(MAX_BASE_G + (si * QROWS + q_base) * 4);
        global_max.select<16, 1>(qp * 16) = __ESIMD_NS::max<float, 16, float>(
          global_max.select<16, 1>(qp * 16), m);
      }
    }
    global_max = __ESIMD_NS::max<float, 32, float>(global_max, fp32_max);

    delta = __ESIMD_NS::exp2<float, 32, float>((fp32_max - global_max) * attnScoreMul);
    fp32_max = global_max;

    // Scores are raw (unscaled): p = exp2(s*c - m*c) is one mad per vector; the
    // fp32 -> bf16 convert writes straight into the u32-interleaved (kv pair) S layout.
    simd<float, 32> local_sum = 0;
    simd<bf16, 256> PK[Q_PAIRS];     // [pair 0..7][16 lanes][2 kv] bf16 == u32 [pair][lane]
    #pragma unroll
    for (int qp = 0; qp < (int)Q_PAIRS; qp++) {
      simd<float, 16> gmc = global_max.select<16, 1>(qp * 16) * attnScoreMul;
      #pragma unroll
      for (int kv = 0; kv < 16; kv++) {
        const int base = qp * 256 + (kv < 8 ? kv * 16 : 128 + (kv - 8) * 16);
        simd<float, 16> sv = __ESIMD_NS::exp2<float, 16, float>(
          ST_tile.select<16, 1>(base) * attnScoreMul - gmc);
        PK[qp].select<16, 2>((kv >> 1) * 32 + (kv & 1)) = sv;
        local_sum.select<16, 1>(qp * 16) += sv;
      }
    }

    // S scatter into SLM: [128 kv x QROWS q] bf16 per group, tiles of 8q x 16kv.
    #pragma unroll
    for (int qp = 0; qp < (int)Q_PAIRS; qp++) {
      simd<uint32_t, 128> PKu = PK[qp].template bit_cast_view<uint32_t>();

      uint32_t tile_addr_qh0 = S_BASE_G + (sg_i * TPK + sg_j * Q_GRPS + qp * 2 + 0) * 256;
      uint32_t tile_addr_qh1 = S_BASE_G + (sg_i * TPK + sg_j * Q_GRPS + qp * 2 + 1) * 256;

      simd<uint32_t, 16> q_offsets;
      #pragma unroll
      for (int q = 0; q < 8; q++)
        q_offsets[q] = tile_addr_qh0 + q * 32;
      #pragma unroll
      for (int q = 0; q < 8; q++)
        q_offsets[8 + q] = tile_addr_qh1 + q * 32;

      #pragma unroll
      for (int kg = 0; kg < 4; kg++) {
        simd<uint32_t, 32> data = PKu.select<32, 1>(kg * 32);
        __ESIMD_ENS::lsc_slm_scatter<uint32_t, 2, __ESIMD_ENS::lsc_data_size::u32, 16>(
          q_offsets + kg * 8, data);
      }
    }

    // SLM visibility fence before the S-sync arrive (r2r determinism).
    __ESIMD_NS::fence<__ESIMD_NS::fence_mask::global_coherent_fence |
                      __ESIMD_NS::fence_mask::local_barrier>();
    __esimd_nbarrier_arrive(G + 1, 0, THR, THR);

    fp32_sum = fp32_sum * delta + local_sum;


    // V tiles (16 kv rows x this sg_i's 16 columns, VNNI): 3-deep register ring,
    // blocks 0 and 1 are issued before the S-sync wait, block k+2 before PV(k).
    simd<uint16_t, 256> Vb[3];
    payloadV.set_x(kvGlobalX + sg_i * 16);
    payloadV.set_y(HD128_TRANSLATE_KV_ROW(kv_start));
    Vb[0] = __ESIMD_ENS::lsc_load_2d<uint16_t, 16, 16, 1, false, true,
      __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadV);
    payloadV.set_y(HD128_TRANSLATE_KV_ROW(kv_start + 16));
    Vb[1] = __ESIMD_ENS::lsc_load_2d<uint16_t, 16, 16, 1, false, true,
      __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadV);

    #pragma unroll
    for (int qg = 0; qg < (int)Q_GRPS; qg++) {
      #pragma unroll
      for (int q = 0; q < (int)Q_ROWS; q++) {
        float d = delta[qg * Q_ROWS + q];
        A_tile.select<16, 1>(qg * 128 + q * 16) *= d;
      }
    }

    __esimd_nbarrier(0 /*wait*/, G + 1, THR);  // wait: S sync complete

    #pragma unroll
    for (int kv_blk = 0; kv_blk < (int)KV_BLKS; kv_blk++) {
      if (kv_blk + 2 < (int)KV_BLKS) {
        payloadV.set_y(HD128_TRANSLATE_KV_ROW(kv_start + (kv_blk + 2) * 16));
        Vb[(kv_blk + 2) % 3] = __ESIMD_ENS::lsc_load_2d<uint16_t, 16, 16, 1, false, true,
      __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadV);
      }

      // K prefetch for the group's iter+2: one d-block per kv_blk step.

      {
        uint32_t s_base = S_BASE_G + (kv_blk * TPK + sg_j * Q_GRPS) * 256;
        simd<bf16, 128> S0, S1, S2, S3;
        S0.template bit_cast_view<uint32_t>() = slm_block_load<uint32_t, 64>(s_base);
        S1.template bit_cast_view<uint32_t>() = slm_block_load<uint32_t, 64>(s_base + 256);
        S2.template bit_cast_view<uint32_t>() = slm_block_load<uint32_t, 64>(s_base + 512);
        S3.template bit_cast_view<uint32_t>() = slm_block_load<uint32_t, 64>(s_base + 768);

        auto V_vnni0 = Vb[kv_blk % 3].bit_cast_view<bf16>();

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
  };  // group_body

  if (nMine > 0) {
    if constexpr (S == 1) {
      group_body(std::integral_constant<int, 0>{});
    } else if constexpr (S == 2) {
      if (grp == 0) group_body(std::integral_constant<int, 0>{});
      else          group_body(std::integral_constant<int, 1>{});
    } else {
      if (grp == 0)      group_body(std::integral_constant<int, 0>{});
      else if (grp == 1) group_body(std::integral_constant<int, 1>{});
      else if (grp == 2) group_body(std::integral_constant<int, 2>{});
      else               group_body(std::integral_constant<int, 3>{});
    }
  }

  // ============================================================
  // MERGE of the S partial online-softmax states + FINAL OUTPUT
  // Every thread publishes its sum partial and running max; groups 1..S-1 also
  // publish their fp32 O partial. ONE WG-wide barrier, executed by every thread
  // (including groups with an empty slice: max=FP32_MIN, sum=0, weight 0).
  // ============================================================
  #pragma unroll
  for (int qp = 0; qp < (int)Q_PAIRS; qp++) {
    uint32_t q_base = sg_j * 32 + qp * 16;
    slm_block_store<float, 16>(SUM_SLM_BASE + grp * MAX_SLM_HALF + (sg_i * QROWS + q_base) * 4,
      fp32_sum.select<16, 1>(qp * 16));
  }
  slm_block_store<float, 32>(MXF_SLM_BASE + (grp * QROWS + sg_j * 32) * 4, fp32_max);
  if constexpr (S > 1) {
    if (grp > 0) {
      uint32_t xch = XCH_SLM_BASE + ((grp - 1) * THR + lt) * XCH_THREAD;
      #pragma unroll
      for (int i = 0; i < 8; i++)
        slm_block_store<float, 64>(xch + i * 256, A_tile.select<64, 1>(i * 64));
    }
  }

  barrier();

  if (grp == 0) {
    simd<float, 32> tot0 = 0;
    #pragma unroll
    for (int si = 0; si < (int)N_SG_I; si++) {
      #pragma unroll
      for (int qp = 0; qp < (int)Q_PAIRS; qp++) {
        uint32_t q_base = sg_j * 32 + qp * 16;
        tot0.select<16, 1>(qp * 16) += slm_block_load<float, 16>(
          SUM_SLM_BASE + (si * QROWS + q_base) * 4);
      }
    }

    simd<float, 32> f0;   // combined per-row scale applied to this group's own O
    if constexpr (S == 1) {
      f0 = __ESIMD_NS::inv<float, 32>(tot0);
    } else {
      simd<float, 32> mh[S];
      simd<float, 32> th[S];
      mh[0] = fp32_max;
      th[0] = tot0;
      simd<float, 32> M = fp32_max;
      #pragma unroll
      for (int h = 1; h < (int)S; h++) {
        mh[h] = slm_block_load<float, 32>(MXF_SLM_BASE + (h * QROWS + sg_j * 32) * 4);
        simd<float, 32> t = 0;
        #pragma unroll
        for (int si = 0; si < (int)N_SG_I; si++) {
          #pragma unroll
          for (int qp = 0; qp < (int)Q_PAIRS; qp++) {
            uint32_t q_base = sg_j * 32 + qp * 16;
            t.select<16, 1>(qp * 16) += slm_block_load<float, 16>(
              SUM_SLM_BASE + h * MAX_SLM_HALF + (si * QROWS + q_base) * 4);
          }
        }
        th[h] = t;
        M = __ESIMD_NS::max<float, 32, float>(M, mh[h]);
      }
      simd<float, 32> w0 = __ESIMD_NS::exp2<float, 32, float>((mh[0] - M) * attnScoreMul);
      simd<float, 32> L = w0 * th[0];
      #pragma unroll
      for (int h = 1; h < (int)S; h++) {
        simd<float, 32> wh = __ESIMD_NS::exp2<float, 32, float>((mh[h] - M) * attnScoreMul);
        L += wh * th[h];
        // fold h's weighted O partial: A += wh * A_h  (unnormalised, shared denominator L)
        uint32_t xch = XCH_SLM_BASE + ((h - 1) * THR + lt) * XCH_THREAD;
        #pragma unroll
        for (int qg = 0; qg < (int)Q_GRPS; qg++) {
          #pragma unroll
          for (int q = 0; q < (int)Q_ROWS; q++) {
            float wq = wh[qg * Q_ROWS + q];
            simd<float, 16> ah = slm_block_load<float, 16>(xch + (qg * 128 + q * 16) * 4);
            if (h == 1) {
              A_tile.select<16, 1>(qg * 128 + q * 16) =
                A_tile.select<16, 1>(qg * 128 + q * 16) * w0[qg * Q_ROWS + q] + ah * wq;
            } else {
              A_tile.select<16, 1>(qg * 128 + q * 16) += ah * wq;
            }
          }
        }
      }
      f0 = __ESIMD_NS::inv<float, 32>(L);
    }

    uint32_t d_start = sg_i * 16;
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
        float inv = f0[qg * Q_ROWS + q];
        fOut.select<16, 1>(q * 16) *= (alpha * inv);
      }

      simd<bf16, 128> outTile = fOut;
      simd<uint16_t, 128> outTile_u16 = outTile.template bit_cast_view<uint16_t>();
      payloadO.set_x(headIdx * HD + d_start);
      payloadO.set_y(qGlobalY + sg_j * 32 + qg * Q_ROWS);
      __ESIMD_ENS::lsc_store_2d<uint16_t, 16, 8, 1,
        __ESIMD_ENS::cache_hint::write_back, __ESIMD_ENS::cache_hint::write_back>(payloadO, outTile_u16);
    }
  }
  #undef HD128_TRANSLATE_KV_ROW
}


namespace {

// q_len == 1 calls of the paged EXT entry take the split-KV decode path
// (sdp_hd128_relbias_sink_decode.h); LAIATH_SDP_RELBIAS_DECODE_SPLIT=0 keeps the
// flash kernel for them. Read once per process.
bool relbias_decode_split_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("LAIATH_SDP_RELBIAS_DECODE_SPLIT");
        return !(e != nullptr && e[0] == '0' && e[1] == '\0');
    }();
    return on;
}

constexpr uint32_t kHd128 = 128;

// Shape checks shared by both entries. Returns false (and prints) on a shape
// the kernel cannot serve.
bool hd128_shape_ok(const char* who, int q_len, int kv_len, int n_q_heads,
                    int n_kv_heads, int is_causal) {
    if (q_len <= 0 || kv_len <= 0 || n_q_heads <= 0 || n_kv_heads <= 0) {
        std::fprintf(stderr, "[LAIATH-LGRF] %s: bad shape q_len=%d kv_len=%d n_q=%d n_kv=%d\n",
                     who, q_len, kv_len, n_q_heads, n_kv_heads);
        return false;
    }
    if (n_q_heads % n_kv_heads != 0) {
        std::fprintf(stderr, "[LAIATH-LGRF] %s: n_q_heads=%d not a multiple of n_kv_heads=%d\n",
                     who, n_q_heads, n_kv_heads);
        return false;
    }
    // Causal chunked prefill needs every Q row's absolute position in range.
    if (is_causal && kv_len < q_len) {
        std::fprintf(stderr, "[LAIATH-LGRF] %s: causal needs kv_len >= q_len (q_len=%d kv_len=%d)\n",
                     who, q_len, kv_len);
        return false;
    }
    return true;
}

// KV-split groups per WG used by every launch (4 groups x 8 threads, 32 q rows per WG).
// 4 beats 1 and 2 at the MiniCPM5-2B prefill shape; short or small calls stay correct
// because empty groups publish max=FP32_MIN / sum=0 and merge with weight 0.
constexpr uint32_t kSplit = 4;

template <bool IS_CAUSAL, bool IS_PAGED, uint32_t S>
void hd128_enqueue(sycl::queue& queue,
                   const uint16_t* q, const uint16_t* k, const uint16_t* v,
                   const float* norm_alpha, uint16_t* o,
                   int q_len, int kv_len, int n_q_heads, int n_kv_heads,
                   const int32_t* block_table, uint32_t page_size, uint32_t total_pool_rows) {
    constexpr int QROWS = 32 * (4 / S);
    const int groupH = n_q_heads;
    const int groupV = (q_len + QROWS - 1) / QROWS;
    sycl::nd_range<2> nd_range({(size_t)(32 * groupH), (size_t)groupV}, {32, 1});
    queue.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(nd_range, [=](sycl::nd_item<2> ndi) SYCL_ESIMD_KERNEL {
            sdpHd128Bf16CausalKvSplit<kHd128, IS_CAUSAL, IS_PAGED, S>(
                (uint8_t*)q, (uint8_t*)k, (uint8_t*)v,
                (uint8_t*)norm_alpha, (uint8_t*)o,
                q_len, kv_len, n_q_heads, n_kv_heads, ndi,
                block_table, page_size, total_pool_rows);
        });
    });
}

template <bool IS_PAGED>
int hd128_submit(const uint16_t* q, const uint16_t* k, const uint16_t* v,
                 const float* norm_alpha, uint16_t* o,
                 int q_len, int kv_len, int n_q_heads, int n_kv_heads, int is_causal,
                 const int32_t* block_table, uint32_t page_size, uint32_t total_pool_rows,
                 const char* who) {
    try {
        auto& queue = get_queue();
        #define HD128_ENQ(CAUSAL)             hd128_enqueue<CAUSAL, IS_PAGED, kSplit>(queue, q, k, v, norm_alpha, o, q_len, kv_len,                 n_q_heads, n_kv_heads, block_table, page_size, total_pool_rows)
        if (is_causal) { HD128_ENQ(true); } else { HD128_ENQ(false); }
        #undef HD128_ENQ
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH-LGRF] %s error: %s\n", who, e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH-LGRF] %s error: %s\n", who, e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH-LGRF] %s unknown foreign exception\n", who);
        return -3;
    }
}

// EXT (rel-pos bias / sink / sliding window) submit; causal only.
template <bool IS_PAGED>
int hd128_ext_submit(const uint16_t* q, const uint16_t* k, const uint16_t* v,
                     const float* norm_alpha, uint16_t* o,
                     int q_len, int kv_len, int n_q_heads, int n_kv_heads,
                     const int32_t* block_table, uint32_t page_size, uint32_t total_pool_rows,
                     const float* rel_states, const float* rel_proj, uint32_t rel_extent,
                     const float* sink, uint32_t window, const char* who) {
    try {
        auto& queue = get_queue();
        sycl::nd_range<2> nd_range({(size_t)(32 * n_q_heads), (size_t)((q_len + 127) / 128)},
                                   {32, 1});
        queue.submit([&](sycl::handler& cgh) {
            cgh.parallel_for(nd_range, [=](sycl::nd_item<2> ndi) SYCL_ESIMD_KERNEL {
                sdpHd128Bf16Causal<kHd128, true, IS_PAGED, true>(
                    (uint8_t*)q, (uint8_t*)k, (uint8_t*)v,
                    (uint8_t*)norm_alpha, (uint8_t*)o,
                    q_len, kv_len, n_q_heads, n_kv_heads, ndi,
                    block_table, page_size, total_pool_rows,
                    rel_states, rel_proj, rel_extent, sink, window);
            });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH-LGRF] %s error: %s\n", who, e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH-LGRF] %s error: %s\n", who, e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH-LGRF] %s unknown foreign exception\n", who);
        return -3;
    }
}

// EXT argument checks: bias pointers come as a pair with rel_extent > 0.
bool hd128_ext_args_ok(const char* who, const float* rel_states, const float* rel_proj,
                       int rel_extent, int window) {
    if ((rel_states == nullptr) != (rel_proj == nullptr)) {
        std::fprintf(stderr, "[LAIATH-LGRF] %s: rel_states and rel_proj must both be set or both null\n", who);
        return false;
    }
    if (rel_states != nullptr && rel_extent <= 0) {
        std::fprintf(stderr, "[LAIATH-LGRF] %s: rel_extent=%d must be > 0 with a bias\n", who, rel_extent);
        return false;
    }
    if (rel_extent < 0 || window < 0) {
        std::fprintf(stderr, "[LAIATH-LGRF] %s: negative rel_extent=%d / window=%d\n", who, rel_extent, window);
        return false;
    }
    return true;
}

#ifdef LAIATH_SDP_HD128_NEGCTL
// Negative-control build only (never set by build.rs): instantiating the body
// with HD=120 must fail the static_assert in sdp_hd128_bf16_causal.h.
[[maybe_unused]] void hd128_negctl(sycl::queue& queue) {
    queue.parallel_for(sycl::nd_range<2>({32, 1}, {32, 1}),
        [=](sycl::nd_item<2> ndi) SYCL_ESIMD_KERNEL {
            sdpHd128Bf16Causal<120, true, false>(nullptr, nullptr, nullptr, nullptr,
                                                 nullptr, 1, 1, 1, 1, ndi);
        });
}
#endif

} // namespace

// Paged K/V from the engine FA pool. Same argument order and invariants as
// `laiath_esimd_sdp_hd512_bf16_causal_paged_lgrf`:
//   * caller pre-offsets kv_pool_k/v to this FA layer's slice; a pool row is
//     `block_id * page_size + slot`, row stride n_kv * 128 bf16;
//   * block_table[i] = physical block of logical page i, valid for
//     i < ceil(kv_len / page_size);
//   * page_size >= 16 and a multiple of 16;
//   * total_pool_blocks = physical blocks in the layer slice (2D surface height);
//     0 falls back to n_blocks_per_session.
// The K/V of the current chunk must already be written to the pool.
extern "C" LAIATH_LGRF_API
int laiath_esimd_sdp_hd128_bf16_causal_paged_lgrf(
    const uint16_t* q,
    uint16_t* o,
    const float* norm_alpha,
    int q_len, int kv_len, int n_q_heads, int n_kv_heads,
    int is_causal,
    const uint16_t* kv_pool_k,
    const uint16_t* kv_pool_v,
    const int32_t*  block_table,
    int             page_size,
    int             n_blocks_per_session,
    int             fa_layer_rank,
    int             total_pool_blocks)
{
    const char* who = "esimd_sdp_hd128_bf16_causal_paged_lgrf";
    (void)fa_layer_rank;  // Option X: caller pre-offsets the pools
    if (q == nullptr || o == nullptr || norm_alpha == nullptr ||
        kv_pool_k == nullptr || kv_pool_v == nullptr || block_table == nullptr) {
        std::fprintf(stderr, "[LAIATH-LGRF] %s: null pointer\n", who);
        return -1;
    }
    if (page_size < 16 || (page_size % 16) != 0) {
        std::fprintf(stderr, "[LAIATH-LGRF] %s: page_size=%d must be a multiple of 16\n", who, page_size);
        return -1;
    }
    if (n_blocks_per_session <= 0) {
        std::fprintf(stderr, "[LAIATH-LGRF] %s: n_blocks_per_session=%d\n", who, n_blocks_per_session);
        return -1;
    }
    if (!hd128_shape_ok(who, q_len, kv_len, n_q_heads, n_kv_heads, is_causal)) return -1;
    const int64_t logical_blocks = ((int64_t)kv_len + page_size - 1) / page_size;
    if (logical_blocks > n_blocks_per_session) {
        std::fprintf(stderr, "[LAIATH-LGRF] %s: kv_len=%d needs %lld pages > n_blocks_per_session=%d\n",
                     who, kv_len, (long long)logical_blocks, n_blocks_per_session);
        return -1;
    }
    const uint32_t effective_pool_blocks =
        (total_pool_blocks > 0) ? (uint32_t)total_pool_blocks : (uint32_t)n_blocks_per_session;
    const uint32_t total_pool_rows = effective_pool_blocks * (uint32_t)page_size;
    return hd128_submit<true>(q, kv_pool_k, kv_pool_v, norm_alpha, o, q_len, kv_len,
                              n_q_heads, n_kv_heads, is_causal, block_table,
                              (uint32_t)page_size, total_pool_rows, who);
}

// ---------------------------------------------------------------------------
// Inkling2-loop attention (HD=128, causal): a flat and a paged entry plus
//   rel_states [q_len, n_q_heads, 16] f32, rel_proj [rel_extent][16] f32
//     (null pair = no bias): score += sum_r rel_states[q,h,r] * rel_proj[q_pos-k_pos][r]
//     for 0 <= q_pos - k_pos < rel_extent (0 otherwise), added after the
//     1/sqrt(128) scale, unscaled;
//   sink [q_len, n_q_heads] f32 (null = none): extra zero-value logit per
//     (query, head), unscaled (softmax over [scores, sink], sink column dropped);
//   window (0 = none): key allowed iff q_pos - k_pos < window.
// Q row i is at absolute position kv_len - q_len + i (chunked prefill / decode).
// The paged entry serves q_len == 1 with n_q_heads == 3 * n_kv_heads <= 24 by the
// split-KV decode kernel (sdp_hd128_relbias_sink_decode.h), else the flash kernel.
// Requires kv_len >= q_len. Returns -1 (nothing launched) on a bad argument.
// A sliding-window ring KV uses the paged entry with a modulo block table; the
// ring must hold window - 1 + q_len rows (all rows any Q row of the call sees).
// ---------------------------------------------------------------------------
extern "C" LAIATH_LGRF_API
int laiath_esimd_sdp_hd128_bf16_relbias_sink_lgrf(
    const uint16_t* q, const uint16_t* k, const uint16_t* v,
    const float* norm_alpha, uint16_t* o,
    int q_len, int kv_len, int n_q_heads, int n_kv_heads,
    const float* rel_states, const float* rel_proj, int rel_extent,
    const float* sink, int window)
{
    const char* who = "esimd_sdp_hd128_bf16_relbias_sink_lgrf";
    if (q == nullptr || k == nullptr || v == nullptr || norm_alpha == nullptr || o == nullptr) {
        std::fprintf(stderr, "[LAIATH-LGRF] %s: null pointer\n", who);
        return -1;
    }
    if (!hd128_shape_ok(who, q_len, kv_len, n_q_heads, n_kv_heads, 1)) return -1;
    if (!hd128_ext_args_ok(who, rel_states, rel_proj, rel_extent, window)) return -1;
    return hd128_ext_submit<false>(q, k, v, norm_alpha, o, q_len, kv_len, n_q_heads, n_kv_heads,
                                   nullptr, 0u, 0u, rel_states, rel_proj,
                                   (uint32_t)rel_extent, sink, (uint32_t)window, who);
}

extern "C" LAIATH_LGRF_API
int laiath_esimd_sdp_hd128_bf16_relbias_sink_paged_lgrf(
    const uint16_t* q,
    uint16_t* o,
    const float* norm_alpha,
    int q_len, int kv_len, int n_q_heads, int n_kv_heads,
    const uint16_t* kv_pool_k,
    const uint16_t* kv_pool_v,
    const int32_t*  block_table,
    int             page_size,
    int             n_blocks_per_session,
    int             total_pool_blocks,
    const float* rel_states, const float* rel_proj, int rel_extent,
    const float* sink, int window)
{
    const char* who = "esimd_sdp_hd128_bf16_relbias_sink_paged_lgrf";
    if (q == nullptr || o == nullptr || norm_alpha == nullptr ||
        kv_pool_k == nullptr || kv_pool_v == nullptr || block_table == nullptr) {
        std::fprintf(stderr, "[LAIATH-LGRF] %s: null pointer\n", who);
        return -1;
    }
    if (page_size < 16 || (page_size % 16) != 0) {
        std::fprintf(stderr, "[LAIATH-LGRF] %s: page_size=%d must be a multiple of 16\n", who, page_size);
        return -1;
    }
    if (n_blocks_per_session <= 0) {
        std::fprintf(stderr, "[LAIATH-LGRF] %s: n_blocks_per_session=%d\n", who, n_blocks_per_session);
        return -1;
    }
    if (!hd128_shape_ok(who, q_len, kv_len, n_q_heads, n_kv_heads, 1)) return -1;
    if (!hd128_ext_args_ok(who, rel_states, rel_proj, rel_extent, window)) return -1;
    const int64_t logical_blocks = ((int64_t)kv_len + page_size - 1) / page_size;
    if (logical_blocks > n_blocks_per_session) {
        std::fprintf(stderr, "[LAIATH-LGRF] %s: kv_len=%d needs %lld pages > n_blocks_per_session=%d\n",
                     who, kv_len, (long long)logical_blocks, n_blocks_per_session);
        return -1;
    }
    const uint32_t effective_pool_blocks =
        (total_pool_blocks > 0) ? (uint32_t)total_pool_blocks : (uint32_t)n_blocks_per_session;
    const uint32_t total_pool_rows = effective_pool_blocks * (uint32_t)page_size;
    if (sdp_relbias_decode::eligible(q_len, n_q_heads, n_kv_heads) &&
        relbias_decode_split_enabled()) {
        try {
            if (sdp_relbias_decode::submit(get_queue(), q, o, norm_alpha, kv_len, n_q_heads,
                                           n_kv_heads, kv_pool_k, kv_pool_v, block_table,
                                           page_size, rel_states, rel_proj, rel_extent,
                                           sink, window) == 0) {
                return 0;
            }
            std::fprintf(stderr, "[LAIATH-LGRF] %s: decode scratch alloc failed, flash path\n", who);
        } catch (const sycl::exception& e) {
            std::fprintf(stderr, "[LAIATH-LGRF] %s decode error: %s\n", who, e.what());
            return -1;
        }
    }
    return hd128_ext_submit<true>(q, kv_pool_k, kv_pool_v, norm_alpha, o, q_len, kv_len,
                                  n_q_heads, n_kv_heads, block_table, (uint32_t)page_size,
                                  total_pool_rows, rel_states, rel_proj, (uint32_t)rel_extent,
                                  sink, (uint32_t)window, who);
}
