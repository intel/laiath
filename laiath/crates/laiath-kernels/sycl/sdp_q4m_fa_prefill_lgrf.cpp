// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// qwen4moe prefill attention core (fa_indexer_prefill): causal paged GQA flash attention, HD 256,
// with an optional per-query mask over the indexer's 4-cell groups. doubleGRF (LGRF DLL).
//
// Replaces the decode-shaped `laiath_qwen4moe_sparse_fa_m` (one work-item per token x 2 heads x
// 64 selected cells, ~50x off the FLOP roofline at prefill shapes) for the prefill rows:
//   * rows whose prefix holds <= top_g complete groups ((p+1)/4 <= top_g, i.e. p <= 4*top_g+2):
//     laiath_qwen4exp_idx_select_m selects every group plus the tail, i.e. cells 0..p, so the
//     attention is exactly dense causal -> launched with mask == nullptr;
//   * the other rows: the caller builds a bitmask from the selected-cell list
//     (`laiath_qwen4moe_sel_group_mask_m`, bit g of word g/32 = 1 iff group g is selected or
//     g >= n_vis, the tail) and the kernel sets the scores of unselected groups to FP32_MIN before
//     the softmax: the same selected cells per query, dense DPAS tiles.
//
// Derived from sdp_hd256_bf16_causal.h (`sdpHd256Bf16Causal<true, /*IS_PAGED=*/true>`), same tiling
// (WG = 32 threads = 8 sg_i x 4 sg_j, 128 Q rows x 1 q head, KV chunk 128), same bf16 x bf16 -> f32
// DPAS for Q.K^T and P.V, f32 online softmax (exp2). Changes:
//   - Q is f32 [m, headQ, 256] (the fa_q layout), read with 2D f32 block loads and rounded to bf16
//     (RNE) in registers before the SLM stage (Q/K/V stay bf16 for the DPAS, as the KV pool);
//   - O is f32 [m, headQ, 256] (the fa_out layout), normalised by 1/l in f32 (no norm_alpha);
//   - runtime score scale (scale * log2e);
//   - HAS_MASK: rows with local index >= mask_row0 read mask[(row - mask_row0) * ld_mask + chunk];
//   - V rows >= kv_len of a tile are zeroed after the load (their P is exactly 0, but stale pool
//     rows past the written length may hold NaN/Inf and 0 * NaN = NaN in the DPAS).
// P is rounded to bf16 for the P.V DPAS (accepted), statistics stay f32.
//
// Unselected positions inside the causal range are removed through the score (FP32_MIN -> P = 0);
// their V still enters the DPAS multiplied by 0, so a NaN/Inf already present in an unselected,
// written V row would propagate here and not in the gather kernel (it would have come from an
// earlier NaN in the model; documented, not guarded).

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <type_traits>

#if defined(_WIN32)
  #define LAIATH_LGRF_API __declspec(dllexport)
#else
  #define LAIATH_LGRF_API __attribute__((visibility("default")))
#endif

using bf16 = sycl::ext::oneapi::bfloat16;

extern "C" __declspec(dllimport) void* laiath_get_active_queue_ptr(void);

static sycl::queue& q4mfa_get_queue() {
    // No local device selection: the queue comes only from laiath_gpu_init
    // (device_selection_guard_test); a null queue is fatal, as in
    // sdp_hd128_bf16_causal_lgrf.cpp get_queue().
    void* ptr = laiath_get_active_queue_ptr();
    if (!ptr) {
        std::fprintf(stderr, "[LAIATH-LGRF-Q4MFA] FATAL: main DLL active queue is null "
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

using namespace sycl::ext::intel::esimd;
using namespace sycl::ext::intel::esimd::xmx;
using namespace sycl::ext::intel::experimental::esimd;

namespace {

constexpr float Q4MFA_MIN = -3.402823466e+38f;
constexpr uint32_t Q4MFA_HD = 256;
constexpr uint32_t Q4MFA_KV_CHUNK = 128;      // = 32 groups of 4 = one mask word
constexpr int Q4MFA_KPOOL = 4;

// VNNI-transformed 16 (kv rows) x 16 (d) bf16 tile: element (k, d) at ((k >> 1) * 16 + d) * 2 + (k & 1).
// Zero rows k >= n_valid.
ESIMD_INLINE void q4mfa_zero_v_rows(simd<uint16_t, 256>& v, int32_t n_valid) {
#pragma unroll
  for (int k = 0; k < 16; k++)
    if (k >= n_valid) v.template select<16, 2>((k >> 1) * 32 + (k & 1)) = 0;
}

template <bool HAS_MASK>
ESIMD_INLINE void q4mFaPrefill(
    const float* qState,       // [qLen, headQ, HD] f32
    const uint16_t* kState,    // paged pool base (layer slice), row stride headKv*HD bf16
    const uint16_t* vState,
    float* out,                // [qLen, headQ, HD] f32
    uint32_t activationLength, // qLen
    uint32_t kvSeqLen,         // pos_start + qLen
    uint32_t headQ, uint32_t headKv,
    sycl::nd_item<2>& ndi,
    const int32_t* block_table, uint32_t page_size, uint32_t total_pool_rows,
    float attnScoreMul,
    const uint32_t* mask, uint32_t ld_mask, uint32_t mask_row0) {

  constexpr uint32_t HD = Q4MFA_HD;
  constexpr uint32_t HD_BLKS = 16;
  constexpr uint32_t Q_ROWS = 8;
  constexpr uint32_t WG_Q_ROWS = 128;
  constexpr uint32_t KV_CHUNK = Q4MFA_KV_CHUNK;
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

  uint32_t widthInByteQ  = headQ * HD * sizeof(float) - 1;
  uint32_t widthInByteKV = headKv * HD * sizeof(uint16_t) - 1;
  uint32_t heightQ  = activationLength - 1;
  uint32_t heightKv = total_pool_rows - 1;

  // Paged row translator (as sdp_hd256_bf16_causal.h): page index clamped to the last in-window page
  // so speculative prefetches past kv_len never read a stale / sentinel block-table entry.
  const uint32_t n_paged_blocks = total_pool_rows / page_size;
  const uint32_t n_logical_blocks = (kvSeqLen + page_size - 1) / page_size;
  const uint32_t pi_max_inwindow = (n_logical_blocks > 0)
      ? ((n_logical_blocks <= n_paged_blocks ? n_logical_blocks : n_paged_blocks) - 1) : 0u;
  #define Q4MFA_ROW(abs_kv) \
      ({ \
        const uint32_t _pi_raw = (abs_kv) / page_size; \
        const uint32_t _pi = (_pi_raw < n_logical_blocks) ? _pi_raw : pi_max_inwindow; \
        const uint32_t _slot = (abs_kv) - _pi_raw * page_size; \
        (uint32_t)(__ESIMD_NS::block_load<int32_t, 1>(block_table + _pi)[0]) * page_size + _slot; \
      })

  uint32_t qGlobalY = qBlock * WG_Q_ROWS;
  uint32_t qGlobalX = headIdx * HD;
  uint32_t kvGlobalX = kvHeadIdx * HD;

  // ============================================================
  // COOPERATIVE Q LOAD TO SLM: f32 [16 q x 16 d] 2D block -> bf16 RNE -> [8 d-pairs][16 q] u32
  // (the layout the transposed u32 load of the bf16 kernel produces). Rows >= qLen read as 0.
  // ============================================================
  {
    __ESIMD_ENS::config_2d_mem_access<float, 16, 16, 1> payloadQ(
      (float*)qState, widthInByteQ, heightQ, widthInByteQ, 0, 0);
    #pragma unroll
    for (int t = 0; t < 4; t++) {
      int tile_id = tid * 4 + t;
      int d_blk = tile_id >> 3;
      int q_tile = tile_id & 7;
      payloadQ.set_x(qGlobalX + d_blk * 16);
      payloadQ.set_y(qGlobalY + q_tile * 16);
      simd<float, 256> qf = __ESIMD_ENS::lsc_load_2d<float, 16, 16, 1, false, false,
        __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadQ);
      simd<bf16, 256> qb = qf;
      simd<uint32_t, 128> qu = qb.template bit_cast_view<uint32_t>();   // [16 q][8 pairs]
      simd<uint32_t, 128> qTile;
      #pragma unroll
      for (int p = 0; p < 8; p++) qTile.template select<16, 1>(p * 16) = qu.template select<16, 8>(p);
      uint32_t slm_off = Q_SLM_BASE + tile_id * 512;
      slm_block_store<uint32_t, 64>(slm_off, qTile.select<64, 1>(0));
      slm_block_store<uint32_t, 64>(slm_off + 256, qTile.select<64, 1>(64));
    }
  }

  barrier();

  simd<float, 1024> A_tile = 0;
  simd<float, 512> ST_tile;
  simd<float, 512> ST_next;
  simd<float, 32> fp32_max = Q4MFA_MIN;
  simd<float, 32> fp32_sum = 0;
  simd<float, 32> delta;
  // Per-row NaN flag over the attended (unmasked) scores: the hardware max / exp2 path does not carry a
  // NaN score through to O, so it is tracked explicitly and forces O = NaN for that row (as the gather
  // kernel / reference would produce). Masked (unselected, future, past-kv_len) scores never count.
  simd<float, 32> nan_seen = 0.0f;

  int32_t kvOuterLoops = (kvSeqLen + KV_CHUNK - 1) / KV_CHUNK;
  const int32_t causal_offset = (int32_t)(kvSeqLen - activationLength);
  {
    uint32_t last_q_in_wg = qGlobalY + WG_Q_ROWS - 1;
    if (last_q_in_wg >= activationLength) last_q_in_wg = activationLength - 1;
    int32_t needed = (int32_t)((last_q_in_wg + causal_offset + 1 + KV_CHUNK - 1) / KV_CHUNK);
    if (needed < kvOuterLoops) kvOuterLoops = needed;
  }
  // Mask applies to this WG at all only if some of its rows are >= mask_row0 (uniform).
  const bool wg_masked = HAS_MASK && (qGlobalY + WG_Q_ROWS > mask_row0);

  __ESIMD_ENS::config_2d_mem_access<uint16_t, 16, 16, 1> payloadK(
    (uint16_t*)kState, widthInByteKV, heightKv, widthInByteKV, kvGlobalX, 0);
  __ESIMD_ENS::config_2d_mem_access<uint16_t, 16, 16, 1> payloadKpf(
    (uint16_t*)kState, widthInByteKV, heightKv, widthInByteKV, kvGlobalX, 0);
  __ESIMD_ENS::config_2d_mem_access<uint16_t, 16, 16, 1> payloadV(
    (uint16_t*)vState, widthInByteKV, heightKv, widthInByteKV, kvGlobalX, 0);

  ST_tile = 0;

  // Prefetch K[0] + K[1].
  {
    uint32_t init_kv_row = sg_i * KV_PER_SG;
    payloadKpf.set_y(Q4MFA_ROW(init_kv_row));
    #pragma unroll
    for (int d = 0; d < HD_BLKS; d++) {
      payloadKpf.set_x(kvGlobalX + d * 16);
      __ESIMD_ENS::lsc_prefetch_2d<uint16_t, 16, 16, 1, false, false,
        __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadKpf);
    }
    if (kvOuterLoops > 1) {
      uint32_t next_kv_row = KV_CHUNK + sg_i * KV_PER_SG;
      payloadKpf.set_y(Q4MFA_ROW(next_kv_row));
      #pragma unroll
      for (int d = 0; d < HD_BLKS; d++) {
        payloadKpf.set_x(kvGlobalX + d * 16);
        __ESIMD_ENS::lsc_prefetch_2d<uint16_t, 16, 16, 1, false, false,
          __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadKpf);
      }
    }
  }

  // PROLOGUE: QK[0] -> ST_tile
  {
    payloadK.set_y(Q4MFA_ROW(sg_i * KV_PER_SG));
    payloadK.set_x(kvGlobalX);
    simd<uint16_t, 256> K_both_u16 = __ESIMD_ENS::lsc_load_2d<uint16_t, 16, 16, 1, false, false,
      __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadK);
    #pragma unroll
    for (int d = 0; d < HD_BLKS; d++) {
      auto K_both = K_both_u16.bit_cast_view<bf16>();
      simd<bf16, 128> K_sb0(K_both.select<128, 1>(0).data());
      simd<bf16, 128> K_sb1(K_both.select<128, 1>(128).data());
      uint32_t q_slm_off0 = Q_SLM_BASE + (d * Q_TILES + sg_j * Q_PAIRS + 0) * 512;
      uint32_t q_slm_off1 = Q_SLM_BASE + (d * Q_TILES + sg_j * Q_PAIRS + 1) * 512;
      simd<bf16, 256> Q_vnni0, Q_vnni1;
      Q_vnni0.template bit_cast_view<uint32_t>().select<64, 1>(0) = slm_block_load<uint32_t, 64>(q_slm_off0);
      Q_vnni0.template bit_cast_view<uint32_t>().select<64, 1>(64) = slm_block_load<uint32_t, 64>(q_slm_off0 + 256);
      Q_vnni1.template bit_cast_view<uint32_t>().select<64, 1>(0) = slm_block_load<uint32_t, 64>(q_slm_off1);
      Q_vnni1.template bit_cast_view<uint32_t>().select<64, 1>(64) = slm_block_load<uint32_t, 64>(q_slm_off1 + 256);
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

  for (int32_t outerIter = 0; outerIter < kvOuterLoops; outerIter++) {
    uint32_t kv_start = outerIter * KV_CHUNK;
    uint32_t kv_row = kv_start + sg_i * KV_PER_SG;

    ST_tile *= attnScoreMul;

    // Boundary mask: KV >= kvSeqLen.
    if (outerIter == kvOuterLoops - 1) {
      uint32_t kv_base = kv_start + sg_i * KV_PER_SG;
      #pragma unroll
      for (int qp = 0; qp < Q_PAIRS; qp++) {
        #pragma unroll
        for (int kv = 0; kv < 8; kv++) {
          if (kv_base + kv >= kvSeqLen)
            ST_tile.select<16, 1>(qp * 256 + kv * 16) = Q4MFA_MIN;
          if (kv_base + 8 + kv >= kvSeqLen)
            ST_tile.select<16, 1>(qp * 256 + 128 + kv * 16) = Q4MFA_MIN;
        }
      }
    }

    // CAUSAL MASK. ST_tile layout: [Q_PAIRS][KV 16 (2 x 8)][16 q rows of (sg_j, qp)].
    {
      uint32_t kv_base = kv_start + sg_i * KV_PER_SG;
      #pragma unroll
      for (int qp = 0; qp < Q_PAIRS; qp++) {
        simd<int32_t, 16> q_pos;
        int32_t q_row_base = (int32_t)qGlobalY + sg_j * 32 + qp * 16 + causal_offset;
        #pragma unroll
        for (int r = 0; r < 16; r++) q_pos[r] = q_row_base + r;
        #pragma unroll
        for (int kv = 0; kv < 8; kv++) {
          simd<int32_t, 16> vk0((int32_t)(kv_base + kv));
          simd<int32_t, 16> vk1((int32_t)(kv_base + 8 + kv));
          auto mask0 = vk0 > q_pos;
          auto mask1 = vk1 > q_pos;
          ST_tile.select<16, 1>(qp * 256 + kv * 16).merge(Q4MFA_MIN, mask0);
          ST_tile.select<16, 1>(qp * 256 + 128 + kv * 16).merge(Q4MFA_MIN, mask1);
        }
      }
    }

    // GROUP MASK (indexer selection): word outerIter of the row covers this 128-cell chunk;
    // this sg_i's 16 cells are groups 4*sg_i .. 4*sg_i+3 of the word.
    if constexpr (HAS_MASK) {
      if (wg_masked) {
        #pragma unroll
        for (int qp = 0; qp < Q_PAIRS; qp++) {
          const uint32_t lrow0 = qGlobalY + sg_j * 32 + qp * 16;
          if (lrow0 + 16 > mask_row0) {
            simd<uint32_t, 16> lrow(lrow0, 1);
            simd_mask<16> use = (lrow >= mask_row0) & (lrow < activationLength);
            simd<uint32_t, 16> mr = lrow - mask_row0;
            mr.merge(0u, !use);
            simd<uint32_t, 16> offs = (mr * ld_mask + (uint32_t)outerIter) * (uint32_t)sizeof(uint32_t);
            simd<uint32_t, 16> w = __ESIMD_NS::gather<uint32_t, 16>(mask, offs, use);
            w.merge(0xFFFFFFFFu, !use);
            w = w >> (uint32_t)(sg_i * 4);
            simd_mask<16> off0 = (w & 1u) == 0u;
            simd_mask<16> off1 = (w & 2u) == 0u;
            simd_mask<16> off2 = (w & 4u) == 0u;
            simd_mask<16> off3 = (w & 8u) == 0u;
            #pragma unroll
            for (int kv = 0; kv < 8; kv++) {
              ST_tile.select<16, 1>(qp * 256 + kv * 16).merge(Q4MFA_MIN, kv < 4 ? off0 : off1);
              ST_tile.select<16, 1>(qp * 256 + 128 + kv * 16).merge(Q4MFA_MIN, kv < 4 ? off2 : off3);
            }
          }
        }
      }
    }

    #pragma unroll
    for (int qp = 0; qp < Q_PAIRS; qp++) {
      #pragma unroll
      for (int kv = 0; kv < 16; kv++) {
        // Bit test, not sv != sv: icpx's default fp-model=fast may fold the self-compare away.
        simd<float, 16> sv = ST_tile.select<16, 1>(qp * 256 + kv * 16);
        simd<uint32_t, 16> sb = sv.template bit_cast_view<uint32_t>();
        nan_seen.select<16, 1>(qp * 16).merge(1.0f, (sb & 0x7FFFFFFFu) > 0x7F800000u);
      }
    }

    simd<float, 32> local_max;
    #pragma unroll
    for (int qp = 0; qp < Q_PAIRS; qp++) {
      local_max.select<16, 1>(qp * 16) = ST_tile.select<16, 1>(qp * 256);
      #pragma unroll
      for (int kv = 1; kv < 8; kv++)
        local_max.select<16, 1>(qp * 16) = __ESIMD_NS::max<float, 16, float>(
          local_max.select<16, 1>(qp * 16), ST_tile.select<16, 1>(qp * 256 + kv * 16));
      #pragma unroll
      for (int kv = 0; kv < 8; kv++)
        local_max.select<16, 1>(qp * 16) = __ESIMD_NS::max<float, 16, float>(
          local_max.select<16, 1>(qp * 16), ST_tile.select<16, 1>(qp * 256 + 128 + kv * 16));
    }

    #pragma unroll
    for (int qp = 0; qp < Q_PAIRS; qp++) {
      uint32_t q_base = sg_j * 32 + qp * 16;
      slm_block_store<float, 16>(MAX_SLM_BASE + (sg_i * 128 + q_base) * 4, local_max.select<16, 1>(qp * 16));
    }

    __ESIMD_NS::fence<__ESIMD_NS::fence_mask::global_coherent_fence | __ESIMD_NS::fence_mask::local_barrier>();
    __esimd_nbarrier_arrive(0, 0, 32, 32);

    if (outerIter < kvOuterLoops - 1) {
      uint32_t next_kv_start = (outerIter + 1) * KV_CHUNK;
      uint32_t next_kv_row = next_kv_start + sg_i * KV_PER_SG;
      ST_next = 0;
      payloadK.set_y(Q4MFA_ROW(next_kv_row));
      payloadK.set_x(kvGlobalX);
      simd<uint16_t, 256> K_both_u16 = __ESIMD_ENS::lsc_load_2d<uint16_t, 16, 16, 1, false, false,
        __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadK);
      #pragma unroll
      for (int d = 0; d < HD_BLKS; d++) {
        auto K_both = K_both_u16.bit_cast_view<bf16>();
        simd<bf16, 128> K_sb0(K_both.select<128, 1>(0).data());
        simd<bf16, 128> K_sb1(K_both.select<128, 1>(128).data());
        uint32_t q_slm_off0 = Q_SLM_BASE + (d * Q_TILES + sg_j * Q_PAIRS + 0) * 512;
        uint32_t q_slm_off1 = Q_SLM_BASE + (d * Q_TILES + sg_j * Q_PAIRS + 1) * 512;
        simd<bf16, 256> Q_vnni0, Q_vnni1;
        Q_vnni0.template bit_cast_view<uint32_t>().select<64, 1>(0) = slm_block_load<uint32_t, 64>(q_slm_off0);
        Q_vnni0.template bit_cast_view<uint32_t>().select<64, 1>(64) = slm_block_load<uint32_t, 64>(q_slm_off0 + 256);
        Q_vnni1.template bit_cast_view<uint32_t>().select<64, 1>(0) = slm_block_load<uint32_t, 64>(q_slm_off1);
        Q_vnni1.template bit_cast_view<uint32_t>().select<64, 1>(64) = slm_block_load<uint32_t, 64>(q_slm_off1 + 256);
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

    __esimd_nbarrier(0, 0, 32);

    simd<float, 32> global_max = Q4MFA_MIN;
    #pragma unroll
    for (int si = 0; si < 8; si++) {
      #pragma unroll
      for (int qp = 0; qp < Q_PAIRS; qp++) {
        uint32_t q_base = sg_j * 32 + qp * 16;
        simd<float, 16> m = slm_block_load<float, 16>(MAX_SLM_BASE + (si * 128 + q_base) * 4);
        global_max.select<16, 1>(qp * 16) = __ESIMD_NS::max<float, 16, float>(global_max.select<16, 1>(qp * 16), m);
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
        simd<float, 16> s = __ESIMD_NS::exp2<float, 16, float>(ST_tile.select<16, 1>(kv * 16) - gm);
        ST_bf16_0.select<16, 1>(kv * 16) = s;
        local_sum.select<16, 1>(0) += s;
      }
      #pragma unroll
      for (int kv = 0; kv < 8; kv++) {
        simd<float, 16> s = __ESIMD_NS::exp2<float, 16, float>(ST_tile.select<16, 1>(128 + kv * 16) - gm);
        ST_bf16_0.select<16, 1>(128 + kv * 16) = s;
        local_sum.select<16, 1>(0) += s;
      }
    }
    {
      simd<float, 16> gm = global_max.select<16, 1>(16);
      #pragma unroll
      for (int kv = 0; kv < 8; kv++) {
        simd<float, 16> s = __ESIMD_NS::exp2<float, 16, float>(ST_tile.select<16, 1>(256 + kv * 16) - gm);
        ST_bf16_1.select<16, 1>(kv * 16) = s;
        local_sum.select<16, 1>(16) += s;
      }
      #pragma unroll
      for (int kv = 0; kv < 8; kv++) {
        simd<float, 16> s = __ESIMD_NS::exp2<float, 16, float>(ST_tile.select<16, 1>(256 + 128 + kv * 16) - gm);
        ST_bf16_1.select<16, 1>(128 + kv * 16) = s;
        local_sum.select<16, 1>(16) += s;
      }
    }

    #pragma unroll
    for (int qp = 0; qp < Q_PAIRS; qp++) {
      auto& ST_bf16 = (qp == 0) ? ST_bf16_0 : ST_bf16_1;
      simd<uint16_t, 256> ST_bf16_u16 = ST_bf16.template bit_cast_view<uint16_t>();
      uint32_t tile_addr_qh0 = S_SLM_BASE + (sg_i * 16 + sg_j * Q_GRPS + qp * 2 + 0) * 256;
      uint32_t tile_addr_qh1 = S_SLM_BASE + (sg_i * 16 + sg_j * Q_GRPS + qp * 2 + 1) * 256;
      simd<uint32_t, 16> q_offsets;
      #pragma unroll
      for (int q = 0; q < 8; q++) q_offsets[q] = tile_addr_qh0 + q * 32;
      #pragma unroll
      for (int q = 0; q < 8; q++) q_offsets[8 + q] = tile_addr_qh1 + q * 32;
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
        __ESIMD_ENS::lsc_slm_scatter<uint32_t, 2, __ESIMD_ENS::lsc_data_size::u32, 16>(q_offsets + kv_base * 2, data);
      }
    }

    __ESIMD_NS::fence<__ESIMD_NS::fence_mask::global_coherent_fence | __ESIMD_NS::fence_mask::local_barrier>();
    __esimd_nbarrier_arrive(0, 0, 32, 32);

    fp32_sum = fp32_sum * delta + local_sum;

    uint32_t kpf_row = kv_row + 2 * KV_CHUNK;

    uint32_t vRow0 = kv_start;
    payloadV.set_y(Q4MFA_ROW(vRow0));
    payloadV.set_x(kvGlobalX + sg_i * 32);
    simd<uint16_t, 256> V_vnni0_u16 = __ESIMD_ENS::lsc_load_2d<uint16_t, 16, 16, 1, false, true,
      __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadV);
    payloadV.set_x(kvGlobalX + sg_i * 32 + 16);
    simd<uint16_t, 256> V_vnni1_u16 = __ESIMD_ENS::lsc_load_2d<uint16_t, 16, 16, 1, false, true,
      __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadV);
    if (vRow0 + 16 > kvSeqLen) {
      q4mfa_zero_v_rows(V_vnni0_u16, (int32_t)kvSeqLen - (int32_t)vRow0);
      q4mfa_zero_v_rows(V_vnni1_u16, (int32_t)kvSeqLen - (int32_t)vRow0);
    }

    payloadKpf.set_y(Q4MFA_ROW(kpf_row));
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

    __esimd_nbarrier(0, 0, 32);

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
      payloadV.set_y(Q4MFA_ROW(vRow));
      payloadV.set_x(kvGlobalX + sg_i * 32);
      V_vnni0_u16 = __ESIMD_ENS::lsc_load_2d<uint16_t, 16, 16, 1, false, true,
        __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadV);
      payloadV.set_x(kvGlobalX + sg_i * 32 + 16);
      V_vnni1_u16 = __ESIMD_ENS::lsc_load_2d<uint16_t, 16, 16, 1, false, true,
        __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadV);
      if (vRow + 16 > kvSeqLen) {
        q4mfa_zero_v_rows(V_vnni0_u16, (int32_t)kvSeqLen - (int32_t)vRow);
        q4mfa_zero_v_rows(V_vnni1_u16, (int32_t)kvSeqLen - (int32_t)vRow);
      }

      payloadKpf.set_y(Q4MFA_ROW(kpf_row));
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
  #undef Q4MFA_ROW

  // FINAL OUTPUT (f32 store, rows >= qLen dropped by the 2D surface bound).
  {
    simd<uint32_t, 32> qnan = 0x7FC00000u;
    fp32_sum.merge(qnan.template bit_cast_view<float>().read(), nan_seen != 0.0f);
  }
  #pragma unroll
  for (int qp = 0; qp < Q_PAIRS; qp++) {
    uint32_t q_base = sg_j * 32 + qp * 16;
    slm_block_store<float, 16>(SUM_SLM_BASE + (sg_i * 128 + q_base) * 4, fp32_sum.select<16, 1>(qp * 16));
  }
  barrier();
  simd<float, 32> total_sum = 0;
  #pragma unroll
  for (int si = 0; si < 8; si++) {
    #pragma unroll
    for (int qp = 0; qp < Q_PAIRS; qp++) {
      uint32_t q_base = sg_j * 32 + qp * 16;
      total_sum.select<16, 1>(qp * 16) += slm_block_load<float, 16>(SUM_SLM_BASE + (si * 128 + q_base) * 4);
    }
  }
  simd<float, 32> inv_sum;
  inv_sum.select<16, 1>(0)  = __ESIMD_NS::inv<float, 16>(total_sum.select<16, 1>(0));
  inv_sum.select<16, 1>(16) = __ESIMD_NS::inv<float, 16>(total_sum.select<16, 1>(16));

  uint32_t d_start = sg_i * D_BLKS_PER_SG * 16;
  uint32_t outW = headQ * HD * sizeof(float) - 1;
  uint32_t outH = activationLength - 1;
  __ESIMD_ENS::config_2d_mem_access<float, 16, 8, 1> payloadO(out, outW, outH, outW, 0, 0);
  #pragma unroll
  for (int qg = 0; qg < Q_GRPS; qg++) {
    #pragma unroll
    for (int db = 0; db < D_BLKS_PER_SG; db++) {
      simd<float, 128> fOut = A_tile.select<128, 1>((qg * D_BLKS_PER_SG + db) * 128);
      #pragma unroll
      for (int q = 0; q < Q_ROWS; q++) { const float iv = inv_sum[qg * Q_ROWS + q]; fOut.select<16, 1>(q * 16) *= iv; }
      payloadO.set_x(headIdx * HD + d_start + db * 16);
      payloadO.set_y(qGlobalY + sg_j * 32 + qg * Q_ROWS);
      __ESIMD_ENS::lsc_store_2d<float, 16, 8, 1,
        __ESIMD_ENS::cache_hint::write_back, __ESIMD_ENS::cache_hint::write_back>(payloadO, fOut);
    }
  }
}


template <bool HAS_MASK, bool GATE, bool SKIP = false>
ESIMD_INLINE void q4mFaPrefill2(
    const float* qState,       // [qLen, headQ, HD] f32 (GATE: bf16 RNE, uint16_t)
    const uint16_t* kState,    // paged pool base (layer slice), row stride headKv*HD bf16
    const uint16_t* vState,
    float* out,                // [qLen, headQ, HD] f32
    uint32_t activationLength, // qLen
    uint32_t kvSeqLen,         // pos_start + qLen
    uint32_t headQ, uint32_t headKv,
    sycl::nd_item<2>& ndi,
    const int32_t* block_table, uint32_t page_size, uint32_t total_pool_rows,
    float attnScoreMul,
    const uint32_t* mask, uint32_t ld_mask, uint32_t mask_row0,
    const float* gate_qg, uint16_t* out_bf16, int32_t page_shift) {

  constexpr uint32_t HD = Q4MFA_HD;
  constexpr uint32_t HD_BLKS = 16;
  constexpr uint32_t Q_ROWS = 8;
  constexpr uint32_t WG_Q_ROWS = 128;
  constexpr uint32_t KV_CHUNK = Q4MFA_KV_CHUNK;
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

  // SKIP (q4m_dec I): active-chunk list (u32, compacted in place over the OR words) + its length after TOTAL_SLM.
  constexpr uint32_t LIST_SLM = TOTAL_SLM;
  constexpr uint32_t LIST_CAP = 4096;
  constexpr uint32_t NACT_SLM = TOTAL_SLM + LIST_CAP * 4;
  __ESIMD_NS::slm_init(SKIP ? NACT_SLM + 64 : TOTAL_SLM);
  __esimd_nbarrier_init(1);

  int32_t tid = ndi.get_local_id(0);
  int32_t sg_i = tid & 7;
  int32_t sg_j = tid >> 3;
  int32_t headIdx = ndi.get_group(0);
  int32_t qBlock = (int32_t)ndi.get_group_range(1) - 1 - (int32_t)ndi.get_group(1);  // v2: heavy first

  int32_t groupSize = headQ / headKv;
  int32_t kvHeadIdx = headIdx / groupSize;

  uint32_t widthInByteQ  = headQ * HD * sizeof(float) - 1;
  uint32_t widthInByteKV = headKv * HD * sizeof(uint16_t) - 1;
  uint32_t heightQ  = activationLength - 1;
  uint32_t heightKv = total_pool_rows - 1;

  // Paged row translator (as sdp_hd256_bf16_causal.h): page index clamped to the last in-window page
  // so speculative prefetches past kv_len never read a stale / sentinel block-table entry.
  const uint32_t n_paged_blocks = total_pool_rows / page_size;
  const uint32_t n_logical_blocks = (kvSeqLen + page_size - 1) / page_size;
  const uint32_t pi_max_inwindow = (n_logical_blocks > 0)
      ? ((n_logical_blocks <= n_paged_blocks ? n_logical_blocks : n_paged_blocks) - 1) : 0u;
  #define Q4MFA_ROW(abs_kv) \
      ({ \
        const uint32_t _pi_raw = (abs_kv) / page_size; \
        const uint32_t _pi = (_pi_raw < n_logical_blocks) ? _pi_raw : pi_max_inwindow; \
        const uint32_t _slot = (abs_kv) - _pi_raw * page_size; \
        (uint32_t)(__ESIMD_NS::block_load<int32_t, 1>(block_table + _pi)[0]) * page_size + _slot; \
      })

  // v2: the row translator of a whole outer iteration as one 16-lane block-table gather.
  auto q4mfa_rows16 = [&](simd<uint32_t, 16> abs_kv) SYCL_ESIMD_FUNCTION {
    simd<uint32_t, 16> pi_raw = page_shift >= 0 ? simd<uint32_t, 16>(abs_kv >> (uint32_t)page_shift) : simd<uint32_t, 16>(abs_kv / page_size);
    simd<uint32_t, 16> pi = pi_raw;
    pi.merge(simd<uint32_t, 16>(pi_max_inwindow), pi_raw >= n_logical_blocks);
    simd<uint32_t, 16> slot = abs_kv - pi_raw * page_size;
    simd<int32_t, 16> b = __ESIMD_NS::gather<int32_t, 16>(block_table, pi * (uint32_t)sizeof(int32_t));
    return simd<uint32_t, 16>(b) * page_size + slot;
  };

  uint32_t qGlobalY = qBlock * WG_Q_ROWS;
  uint32_t qGlobalX = headIdx * HD;
  uint32_t kvGlobalX = kvHeadIdx * HD;

  // ============================================================
  // COOPERATIVE Q LOAD TO SLM: f32 [16 q x 16 d] 2D block -> bf16 RNE -> [8 d-pairs][16 q] u32
  // (the layout the transposed u32 load of the bf16 kernel produces). Rows >= qLen read as 0.
  // ============================================================
  {
    __ESIMD_ENS::config_2d_mem_access<float, 16, 16, 1> payloadQ(
      (float*)qState, widthInByteQ, heightQ, widthInByteQ, 0, 0);
    const uint32_t widthInByteQb = headQ * HD * sizeof(uint16_t) - 1;
    __ESIMD_ENS::config_2d_mem_access<uint16_t, 16, 16, 1> payloadQb(
      (uint16_t*)qState, widthInByteQb, heightQ, widthInByteQb, 0, 0);
    #pragma unroll
    for (int t = 0; t < 4; t++) {
      int tile_id = tid * 4 + t;
      int d_blk = tile_id >> 3;
      int q_tile = tile_id & 7;
      payloadQ.set_x(qGlobalX + d_blk * 16);
      payloadQ.set_y(qGlobalY + q_tile * 16);
      simd<uint32_t, 128> qu;   // [16 q][8 pairs]
      if constexpr (GATE) {
        payloadQb.set_x(qGlobalX + d_blk * 16);
        payloadQb.set_y(qGlobalY + q_tile * 16);
        simd<uint16_t, 256> qr = __ESIMD_ENS::lsc_load_2d<uint16_t, 16, 16, 1, false, false,
          __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadQb);
        qu = qr.template bit_cast_view<uint32_t>();
      } else {
      simd<float, 256> qf = __ESIMD_ENS::lsc_load_2d<float, 16, 16, 1, false, false,
        __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadQ);
      simd<bf16, 256> qb = qf;
      qu = qb.template bit_cast_view<uint32_t>();
      }
      simd<uint32_t, 128> qTile;
      #pragma unroll
      for (int p = 0; p < 8; p++) qTile.template select<16, 1>(p * 16) = qu.template select<16, 8>(p);
      uint32_t slm_off = Q_SLM_BASE + tile_id * 512;
      slm_block_store<uint32_t, 64>(slm_off, qTile.select<64, 1>(0));
      slm_block_store<uint32_t, 64>(slm_off + 256, qTile.select<64, 1>(64));
    }
  }

  barrier();

  simd<float, 1024> A_tile = 0;
  simd<float, 512> ST_tile;
  simd<float, 512> ST_next;
  simd<float, 32> fp32_max = Q4MFA_MIN;
  simd<float, 32> fp32_sum = 0;
  simd<float, 32> delta;
  // Per-row NaN flag over the attended (unmasked) scores: the hardware max / exp2 path does not carry a
  // NaN score through to O, so it is tracked explicitly and forces O = NaN for that row (as the gather
  // kernel / reference would produce). Masked (unselected, future, past-kv_len) scores never count.
  simd<float, 32> nan_seen = 0.0f;

  int32_t kvOuterLoops = (kvSeqLen + KV_CHUNK - 1) / KV_CHUNK;
  const int32_t causal_offset = (int32_t)(kvSeqLen - activationLength);
  {
    uint32_t last_q_in_wg = qGlobalY + WG_Q_ROWS - 1;
    if (last_q_in_wg >= activationLength) last_q_in_wg = activationLength - 1;
    int32_t needed = (int32_t)((last_q_in_wg + causal_offset + 1 + KV_CHUNK - 1) / KV_CHUNK);
    if (needed < kvOuterLoops) kvOuterLoops = needed;
  }
  // Mask applies to this WG at all only if some of its rows are >= mask_row0 (uniform).
  const bool wg_masked = HAS_MASK && (qGlobalY + WG_Q_ROWS > mask_row0);

  // SKIP (q4m_dec I, LAIATH_Q4M_FA_SKIP): a KV chunk whose group-mask word is 0 for every row of this WG is all
  // FP32_MIN scores for every row: its max does not move the running max, P = 0, delta = 1, so the chunk changes
  // nothing (a row that has seen only masked scores so far accumulates P = exp2(0) garbage that the first real max
  // multiplies by delta = 0, so skipping it gives the same result). Only WGs whose rows are all masked rows build the
  // list; the WG's last chunk (diagonal / tail groups) is always kept. Chunk order is unchanged (ascending).
  int32_t nAct = kvOuterLoops;
  bool use_list = false;
  if constexpr (SKIP) {
    if (wg_masked && qGlobalY >= mask_row0 && (uint32_t)kvOuterLoops <= LIST_CAP) {
      use_list = true;
      const uint32_t nch = (uint32_t)kvOuterLoops;
      const uint32_t nspan = (nch + 15) / 16;
      for (uint32_t sp = (uint32_t)tid; sp < nspan; sp += 32)
        slm_block_store<uint32_t, 16>(LIST_SLM + sp * 64, simd<uint32_t, 16>(0u));
      barrier();
      simd<uint32_t, 16> lane16(0u, 1u);
      for (uint32_t sp = 0; sp < nspan; sp++) {
        simd<uint32_t, 16> cidx = lane16 + sp * 16;
        simd_mask<16> cin = cidx < nch;
        simd<uint32_t, 16> w = 0u;
        #pragma unroll
        for (int r = 0; r < 4; r++) {
          const uint32_t row = qGlobalY + (uint32_t)tid * 4 + r;
          if (row < activationLength) {
            simd<uint32_t, 16> offs = ((row - mask_row0) * ld_mask + cidx) * (uint32_t)sizeof(uint32_t);
            w |= __ESIMD_NS::gather<uint32_t, 16>(mask, offs, cin);
          }
        }
        simd_mask<16> nz = (w != 0u) & cin;
        if (nz.any())
          __ESIMD_NS::slm_atomic_update<__ESIMD_NS::atomic_op::bit_or, uint32_t, 16>(LIST_SLM + cidx * 4u, w, nz);
      }
      barrier();
      if (tid == 0) {
        uint32_t base = 0;
        for (uint32_t sp = 0; sp < nspan; sp++) {
          simd<uint32_t, 16> cidx = lane16 + sp * 16;
          simd<uint32_t, 16> w = slm_block_load<uint32_t, 16>(LIST_SLM + sp * 64);
          simd<uint32_t, 16> act = 0u;
          act.merge(1u, ((w != 0u) | (cidx == nch - 1)) & (cidx < nch));
          simd<uint32_t, 32> tmp = 0u;
          simd<uint32_t, 16> pre = act;
          #pragma unroll
          for (int k = 1; k < 16; k <<= 1) {
            tmp.select<16, 1>(16) = pre;
            pre = pre + tmp.select<16, 1>(16 - k);
          }
          simd<uint32_t, 16> dst = (pre - act + base) * 4u + LIST_SLM;
          __ESIMD_NS::slm_scatter<uint32_t, 16>(dst, cidx, act != 0u);
          base += pre[15];
        }
        slm_scalar_store<uint32_t>(NACT_SLM, base);
      }
      barrier();
      nAct = (int32_t)slm_scalar_load<uint32_t>(NACT_SLM);
    }
  }
  auto chunk_of = [&](int32_t it) SYCL_ESIMD_FUNCTION -> int32_t {
    if constexpr (SKIP) { if (use_list) return (int32_t)slm_scalar_load<uint32_t>(LIST_SLM + (uint32_t)it * 4u); }
    return it;
  };
  const int32_t c_first = chunk_of(0);
  const int32_t c_second = nAct > 1 ? chunk_of(1) : c_first + 1;

  __ESIMD_ENS::config_2d_mem_access<uint16_t, 16, 16, 1> payloadK(
    (uint16_t*)kState, widthInByteKV, heightKv, widthInByteKV, kvGlobalX, 0);
  __ESIMD_ENS::config_2d_mem_access<uint16_t, 16, 16, 1> payloadKpf(
    (uint16_t*)kState, widthInByteKV, heightKv, widthInByteKV, kvGlobalX, 0);
  __ESIMD_ENS::config_2d_mem_access<uint16_t, 16, 16, 1> payloadV(
    (uint16_t*)vState, widthInByteKV, heightKv, widthInByteKV, kvGlobalX, 0);

  ST_tile = 0;

  // Prefetch K[0] + K[1].
  {
    uint32_t init_kv_row = c_first * KV_CHUNK + sg_i * KV_PER_SG;
    payloadKpf.set_y(Q4MFA_ROW(init_kv_row));
    #pragma unroll
    for (int d = 0; d < HD_BLKS; d++) {
      payloadKpf.set_x(kvGlobalX + d * 16);
      __ESIMD_ENS::lsc_prefetch_2d<uint16_t, 16, 16, 1, false, false,
        __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadKpf);
    }
    if (nAct > 1) {
      uint32_t next_kv_row = c_second * KV_CHUNK + sg_i * KV_PER_SG;
      payloadKpf.set_y(Q4MFA_ROW(next_kv_row));
      #pragma unroll
      for (int d = 0; d < HD_BLKS; d++) {
        payloadKpf.set_x(kvGlobalX + d * 16);
        __ESIMD_ENS::lsc_prefetch_2d<uint16_t, 16, 16, 1, false, false,
          __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadKpf);
      }
    }
  }

  // PROLOGUE: QK[0] -> ST_tile
  {
    payloadK.set_y(Q4MFA_ROW(c_first * KV_CHUNK + sg_i * KV_PER_SG));
    payloadK.set_x(kvGlobalX);
    simd<uint16_t, 256> K_both_u16 = __ESIMD_ENS::lsc_load_2d<uint16_t, 16, 16, 1, false, false,
      __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadK);
    #pragma unroll
    for (int d = 0; d < HD_BLKS; d++) {
      auto K_both = K_both_u16.bit_cast_view<bf16>();
      simd<bf16, 128> K_sb0(K_both.select<128, 1>(0).data());
      simd<bf16, 128> K_sb1(K_both.select<128, 1>(128).data());
      uint32_t q_slm_off0 = Q_SLM_BASE + (d * Q_TILES + sg_j * Q_PAIRS + 0) * 512;
      uint32_t q_slm_off1 = Q_SLM_BASE + (d * Q_TILES + sg_j * Q_PAIRS + 1) * 512;
      simd<bf16, 256> Q_vnni0, Q_vnni1;
      Q_vnni0.template bit_cast_view<uint32_t>().select<64, 1>(0) = slm_block_load<uint32_t, 64>(q_slm_off0);
      Q_vnni0.template bit_cast_view<uint32_t>().select<64, 1>(64) = slm_block_load<uint32_t, 64>(q_slm_off0 + 256);
      Q_vnni1.template bit_cast_view<uint32_t>().select<64, 1>(0) = slm_block_load<uint32_t, 64>(q_slm_off1);
      Q_vnni1.template bit_cast_view<uint32_t>().select<64, 1>(64) = slm_block_load<uint32_t, 64>(q_slm_off1 + 256);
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

  int32_t c_next = c_second;
  for (int32_t it = 0; it < nAct; it++) {
    const int32_t outerIter = SKIP ? (it == 0 ? c_first : c_next) : it;   // chunk index
    if constexpr (SKIP) c_next = it + 1 < nAct ? chunk_of(it + 1) : outerIter + 1;
    const int32_t c_pf = SKIP ? (it + 2 < nAct ? chunk_of(it + 2) : c_next + 1) : outerIter + 2;
    uint32_t kv_start = outerIter * KV_CHUNK;
    uint32_t kv_row = kv_start + sg_i * KV_PER_SG;
    simd<uint32_t, 16> rq_abs(kv_start, 16);              // lanes 0..7: V rows kv_start + 16 i
    rq_abs[8] = (SKIP ? (uint32_t)c_next * KV_CHUNK : kv_start + KV_CHUNK) + sg_i * KV_PER_SG;   // next K row
    rq_abs[9] = (uint32_t)c_pf * KV_CHUNK + sg_i * KV_PER_SG;                                     // K prefetch row
    simd<uint32_t, 16> rq = q4mfa_rows16(rq_abs);
    if (GATE && it == nAct - 1) {  // v2 GATE: pull this WG's gate tiles toward L2 now; the epilogue loads them.
      const uint32_t gW = headQ * HD * 2 * sizeof(float) - 1;
      __ESIMD_ENS::config_2d_mem_access<float, 16, 8, 1> payloadGp((float*)gate_qg, gW, activationLength - 1, gW, 0, 0);
      #pragma unroll
      for (int qg = 0; qg < Q_GRPS; qg++) {
        #pragma unroll
        for (int db = 0; db < D_BLKS_PER_SG; db++) {
          payloadGp.set_x(headIdx * 2 * HD + HD + sg_i * D_BLKS_PER_SG * 16 + db * 16);
          payloadGp.set_y(qBlock * WG_Q_ROWS + sg_j * 32 + qg * Q_ROWS);
          __ESIMD_ENS::lsc_prefetch_2d<float, 16, 8, 1, false, false,
            __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadGp);
        }
      }
    }

    ST_tile *= attnScoreMul;

    // Boundary mask: KV >= kvSeqLen.
    if (outerIter == kvOuterLoops - 1) {
      uint32_t kv_base = kv_start + sg_i * KV_PER_SG;
      #pragma unroll
      for (int qp = 0; qp < Q_PAIRS; qp++) {
        #pragma unroll
        for (int kv = 0; kv < 8; kv++) {
          if (kv_base + kv >= kvSeqLen)
            ST_tile.select<16, 1>(qp * 256 + kv * 16) = Q4MFA_MIN;
          if (kv_base + 8 + kv >= kvSeqLen)
            ST_tile.select<16, 1>(qp * 256 + 128 + kv * 16) = Q4MFA_MIN;
        }
      }
    }

    // CAUSAL MASK. ST_tile layout: [Q_PAIRS][KV 16 (2 x 8)][16 q rows of (sg_j, qp)].
    // v2: only chunks whose last cell is past the WG's first query position (uniform branch; others are no-ops).
    if ((int32_t)(kv_start + KV_CHUNK - 1) > (int32_t)qGlobalY + causal_offset) {
      uint32_t kv_base = kv_start + sg_i * KV_PER_SG;
      #pragma unroll
      for (int qp = 0; qp < Q_PAIRS; qp++) {
        simd<int32_t, 16> q_pos;
        int32_t q_row_base = (int32_t)qGlobalY + sg_j * 32 + qp * 16 + causal_offset;
        #pragma unroll
        for (int r = 0; r < 16; r++) q_pos[r] = q_row_base + r;
        #pragma unroll
        for (int kv = 0; kv < 8; kv++) {
          simd<int32_t, 16> vk0((int32_t)(kv_base + kv));
          simd<int32_t, 16> vk1((int32_t)(kv_base + 8 + kv));
          auto mask0 = vk0 > q_pos;
          auto mask1 = vk1 > q_pos;
          ST_tile.select<16, 1>(qp * 256 + kv * 16).merge(Q4MFA_MIN, mask0);
          ST_tile.select<16, 1>(qp * 256 + 128 + kv * 16).merge(Q4MFA_MIN, mask1);
        }
      }
    }

    // GROUP MASK (indexer selection): word outerIter of the row covers this 128-cell chunk;
    // this sg_i's 16 cells are groups 4*sg_i .. 4*sg_i+3 of the word.
    if constexpr (HAS_MASK) {
      if (wg_masked) {
        #pragma unroll
        for (int qp = 0; qp < Q_PAIRS; qp++) {
          const uint32_t lrow0 = qGlobalY + sg_j * 32 + qp * 16;
          if (lrow0 + 16 > mask_row0) {
            simd<uint32_t, 16> lrow(lrow0, 1);
            simd_mask<16> use = (lrow >= mask_row0) & (lrow < activationLength);
            simd<uint32_t, 16> mr = lrow - mask_row0;
            mr.merge(0u, !use);
            simd<uint32_t, 16> offs = (mr * ld_mask + (uint32_t)outerIter) * (uint32_t)sizeof(uint32_t);
            simd<uint32_t, 16> w = __ESIMD_NS::gather<uint32_t, 16>(mask, offs, use);
            w.merge(0xFFFFFFFFu, !use);
            w = w >> (uint32_t)(sg_i * 4);
            simd_mask<16> off0 = (w & 1u) == 0u;
            simd_mask<16> off1 = (w & 2u) == 0u;
            simd_mask<16> off2 = (w & 4u) == 0u;
            simd_mask<16> off3 = (w & 8u) == 0u;
            #pragma unroll
            for (int kv = 0; kv < 8; kv++) {
              ST_tile.select<16, 1>(qp * 256 + kv * 16).merge(Q4MFA_MIN, kv < 4 ? off0 : off1);
              ST_tile.select<16, 1>(qp * 256 + 128 + kv * 16).merge(Q4MFA_MIN, kv < 4 ? off2 : off3);
            }
          }
        }
      }
    }

    #pragma unroll
    for (int qp = 0; qp < Q_PAIRS; qp++) {
      #pragma unroll
      for (int kv = 0; kv < 16; kv++) {
        // Bit test, not sv != sv: icpx's default fp-model=fast may fold the self-compare away.
        simd<float, 16> sv = ST_tile.select<16, 1>(qp * 256 + kv * 16);
        simd<uint32_t, 16> sb = sv.template bit_cast_view<uint32_t>();
        nan_seen.select<16, 1>(qp * 16).merge(1.0f, (sb & 0x7FFFFFFFu) > 0x7F800000u);
      }
    }

    simd<float, 32> local_max;
    #pragma unroll
    for (int qp = 0; qp < Q_PAIRS; qp++) {
      local_max.select<16, 1>(qp * 16) = ST_tile.select<16, 1>(qp * 256);
      #pragma unroll
      for (int kv = 1; kv < 8; kv++)
        local_max.select<16, 1>(qp * 16) = __ESIMD_NS::max<float, 16, float>(
          local_max.select<16, 1>(qp * 16), ST_tile.select<16, 1>(qp * 256 + kv * 16));
      #pragma unroll
      for (int kv = 0; kv < 8; kv++)
        local_max.select<16, 1>(qp * 16) = __ESIMD_NS::max<float, 16, float>(
          local_max.select<16, 1>(qp * 16), ST_tile.select<16, 1>(qp * 256 + 128 + kv * 16));
    }

    #pragma unroll
    for (int qp = 0; qp < Q_PAIRS; qp++) {
      uint32_t q_base = sg_j * 32 + qp * 16;
      slm_block_store<float, 16>(MAX_SLM_BASE + (sg_i * 128 + q_base) * 4, local_max.select<16, 1>(qp * 16));
    }

    __ESIMD_NS::fence<__ESIMD_NS::fence_mask::global_coherent_fence | __ESIMD_NS::fence_mask::local_barrier>();
    __esimd_nbarrier_arrive(0, 0, 32, 32);

    if (it < nAct - 1) {
      uint32_t next_kv_start = (outerIter + 1) * KV_CHUNK;
      uint32_t next_kv_row = next_kv_start + sg_i * KV_PER_SG;
      ST_next = 0;
      payloadK.set_y(rq[8]);
      payloadK.set_x(kvGlobalX);
      simd<uint16_t, 256> K_both_u16 = __ESIMD_ENS::lsc_load_2d<uint16_t, 16, 16, 1, false, false,
        __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadK);
      #pragma unroll
      for (int d = 0; d < HD_BLKS; d++) {
        auto K_both = K_both_u16.bit_cast_view<bf16>();
        simd<bf16, 128> K_sb0(K_both.select<128, 1>(0).data());
        simd<bf16, 128> K_sb1(K_both.select<128, 1>(128).data());
        uint32_t q_slm_off0 = Q_SLM_BASE + (d * Q_TILES + sg_j * Q_PAIRS + 0) * 512;
        uint32_t q_slm_off1 = Q_SLM_BASE + (d * Q_TILES + sg_j * Q_PAIRS + 1) * 512;
        simd<bf16, 256> Q_vnni0, Q_vnni1;
        Q_vnni0.template bit_cast_view<uint32_t>().select<64, 1>(0) = slm_block_load<uint32_t, 64>(q_slm_off0);
        Q_vnni0.template bit_cast_view<uint32_t>().select<64, 1>(64) = slm_block_load<uint32_t, 64>(q_slm_off0 + 256);
        Q_vnni1.template bit_cast_view<uint32_t>().select<64, 1>(0) = slm_block_load<uint32_t, 64>(q_slm_off1);
        Q_vnni1.template bit_cast_view<uint32_t>().select<64, 1>(64) = slm_block_load<uint32_t, 64>(q_slm_off1 + 256);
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

    __esimd_nbarrier(0, 0, 32);

    simd<float, 32> global_max = Q4MFA_MIN;
    #pragma unroll
    for (int si = 0; si < 8; si++) {
      #pragma unroll
      for (int qp = 0; qp < Q_PAIRS; qp++) {
        uint32_t q_base = sg_j * 32 + qp * 16;
        simd<float, 16> m = slm_block_load<float, 16>(MAX_SLM_BASE + (si * 128 + q_base) * 4);
        global_max.select<16, 1>(qp * 16) = __ESIMD_NS::max<float, 16, float>(global_max.select<16, 1>(qp * 16), m);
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
        simd<float, 16> s = __ESIMD_NS::exp2<float, 16, float>(ST_tile.select<16, 1>(kv * 16) - gm);
        ST_bf16_0.select<16, 1>(kv * 16) = s;
        local_sum.select<16, 1>(0) += s;
      }
      #pragma unroll
      for (int kv = 0; kv < 8; kv++) {
        simd<float, 16> s = __ESIMD_NS::exp2<float, 16, float>(ST_tile.select<16, 1>(128 + kv * 16) - gm);
        ST_bf16_0.select<16, 1>(128 + kv * 16) = s;
        local_sum.select<16, 1>(0) += s;
      }
    }
    {
      simd<float, 16> gm = global_max.select<16, 1>(16);
      #pragma unroll
      for (int kv = 0; kv < 8; kv++) {
        simd<float, 16> s = __ESIMD_NS::exp2<float, 16, float>(ST_tile.select<16, 1>(256 + kv * 16) - gm);
        ST_bf16_1.select<16, 1>(kv * 16) = s;
        local_sum.select<16, 1>(16) += s;
      }
      #pragma unroll
      for (int kv = 0; kv < 8; kv++) {
        simd<float, 16> s = __ESIMD_NS::exp2<float, 16, float>(ST_tile.select<16, 1>(256 + 128 + kv * 16) - gm);
        ST_bf16_1.select<16, 1>(128 + kv * 16) = s;
        local_sum.select<16, 1>(16) += s;
      }
    }

    #pragma unroll
    for (int qp = 0; qp < Q_PAIRS; qp++) {
      auto& ST_bf16 = (qp == 0) ? ST_bf16_0 : ST_bf16_1;
      simd<uint16_t, 256> ST_bf16_u16 = ST_bf16.template bit_cast_view<uint16_t>();
      uint32_t tile_addr_qh0 = S_SLM_BASE + (sg_i * 16 + sg_j * Q_GRPS + qp * 2 + 0) * 256;
      uint32_t tile_addr_qh1 = S_SLM_BASE + (sg_i * 16 + sg_j * Q_GRPS + qp * 2 + 1) * 256;
      simd<uint32_t, 16> q_offsets;
      #pragma unroll
      for (int q = 0; q < 8; q++) q_offsets[q] = tile_addr_qh0 + q * 32;
      #pragma unroll
      for (int q = 0; q < 8; q++) q_offsets[8 + q] = tile_addr_qh1 + q * 32;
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
        __ESIMD_ENS::lsc_slm_scatter<uint32_t, 2, __ESIMD_ENS::lsc_data_size::u32, 16>(q_offsets + kv_base * 2, data);
      }
    }

    __ESIMD_NS::fence<__ESIMD_NS::fence_mask::global_coherent_fence | __ESIMD_NS::fence_mask::local_barrier>();
    __esimd_nbarrier_arrive(0, 0, 32, 32);

    fp32_sum = fp32_sum * delta + local_sum;

    uint32_t kpf_row = kv_row + 2 * KV_CHUNK;

    uint32_t vRow0 = kv_start;
    payloadV.set_y(rq[0]);
    payloadV.set_x(kvGlobalX + sg_i * 32);
    simd<uint16_t, 256> V_vnni0_u16 = __ESIMD_ENS::lsc_load_2d<uint16_t, 16, 16, 1, false, true,
      __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadV);
    payloadV.set_x(kvGlobalX + sg_i * 32 + 16);
    simd<uint16_t, 256> V_vnni1_u16 = __ESIMD_ENS::lsc_load_2d<uint16_t, 16, 16, 1, false, true,
      __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadV);
    if (vRow0 + 16 > kvSeqLen) {
      q4mfa_zero_v_rows(V_vnni0_u16, (int32_t)kvSeqLen - (int32_t)vRow0);
      q4mfa_zero_v_rows(V_vnni1_u16, (int32_t)kvSeqLen - (int32_t)vRow0);
    }

    payloadKpf.set_y(rq[9]);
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

    __esimd_nbarrier(0, 0, 32);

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
      payloadV.set_y(rq[kv_blk]);
      payloadV.set_x(kvGlobalX + sg_i * 32);
      V_vnni0_u16 = __ESIMD_ENS::lsc_load_2d<uint16_t, 16, 16, 1, false, true,
        __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadV);
      payloadV.set_x(kvGlobalX + sg_i * 32 + 16);
      V_vnni1_u16 = __ESIMD_ENS::lsc_load_2d<uint16_t, 16, 16, 1, false, true,
        __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadV);
      if (vRow + 16 > kvSeqLen) {
        q4mfa_zero_v_rows(V_vnni0_u16, (int32_t)kvSeqLen - (int32_t)vRow);
        q4mfa_zero_v_rows(V_vnni1_u16, (int32_t)kvSeqLen - (int32_t)vRow);
      }

      payloadKpf.set_y(rq[9]);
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
  #undef Q4MFA_ROW

  // FINAL OUTPUT (f32 store, rows >= qLen dropped by the 2D surface bound).
  {
    simd<uint32_t, 32> qnan = 0x7FC00000u;
    fp32_sum.merge(qnan.template bit_cast_view<float>().read(), nan_seen != 0.0f);
  }
  #pragma unroll
  for (int qp = 0; qp < Q_PAIRS; qp++) {
    uint32_t q_base = sg_j * 32 + qp * 16;
    slm_block_store<float, 16>(SUM_SLM_BASE + (sg_i * 128 + q_base) * 4, fp32_sum.select<16, 1>(qp * 16));
  }
  barrier();
  // v2 GATE: issue the gate loads (qg [t][head][q 256 | gate 256] f32) before the sum reduction.
  simd<float, 1024> gq;
  if constexpr (GATE) {
    const uint32_t gW = headQ * HD * 2 * sizeof(float) - 1;
    __ESIMD_ENS::config_2d_mem_access<float, 16, 8, 1> payloadG((float*)gate_qg, gW, activationLength - 1, gW, 0, 0);
    const uint32_t d0 = sg_i * D_BLKS_PER_SG * 16;
    #pragma unroll
    for (int qg = 0; qg < Q_GRPS; qg++) {
      #pragma unroll
      for (int db = 0; db < D_BLKS_PER_SG; db++) {
        payloadG.set_x(headIdx * 2 * HD + HD + d0 + db * 16);
        payloadG.set_y(qGlobalY + sg_j * 32 + qg * Q_ROWS);
        gq.select<128, 1>((qg * D_BLKS_PER_SG + db) * 128) = __ESIMD_ENS::lsc_load_2d<float, 16, 8, 1, false, false,
          __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadG);
      }
    }
  }
  simd<float, 32> total_sum = 0;
  #pragma unroll
  for (int si = 0; si < 8; si++) {
    #pragma unroll
    for (int qp = 0; qp < Q_PAIRS; qp++) {
      uint32_t q_base = sg_j * 32 + qp * 16;
      total_sum.select<16, 1>(qp * 16) += slm_block_load<float, 16>(SUM_SLM_BASE + (si * 128 + q_base) * 4);
    }
  }
  simd<float, 32> inv_sum;
  inv_sum.select<16, 1>(0)  = __ESIMD_NS::inv<float, 16>(total_sum.select<16, 1>(0));
  inv_sum.select<16, 1>(16) = __ESIMD_NS::inv<float, 16>(total_sum.select<16, 1>(16));

  uint32_t d_start = sg_i * D_BLKS_PER_SG * 16;
  uint32_t outW = headQ * HD * sizeof(float) - 1;
  uint32_t outH = activationLength - 1;
  __ESIMD_ENS::config_2d_mem_access<float, 16, 8, 1> payloadO(out, outW, outH, outW, 0, 0);
  const uint32_t outBW = headQ * HD * sizeof(uint16_t) - 1;
  __ESIMD_ENS::config_2d_mem_access<uint16_t, 16, 8, 1> payloadB(out_bf16, outBW, outH, outBW, 0, 0);
  #pragma unroll
  for (int qg = 0; qg < Q_GRPS; qg++) {
    #pragma unroll
    for (int db = 0; db < D_BLKS_PER_SG; db++) {
      simd<float, 128> fOut = A_tile.select<128, 1>((qg * D_BLKS_PER_SG + db) * 128);
      #pragma unroll
      for (int q = 0; q < Q_ROWS; q++) { const float iv = inv_sum[qg * Q_ROWS + q]; fOut.select<16, 1>(q * 16) *= iv; }
      if constexpr (GATE) {
        // = laiath_qwen4moe_fa_gate_bf16: RNE_bf16(o * (1 / (1 + exp(-g)))), o the normalised f32 output.
        simd<float, 128> g = gq.select<128, 1>((qg * D_BLKS_PER_SG + db) * 128);
        simd<float, 128> sg = 1.0f / (1.0f + __ESIMD_NS::exp(-g));
        simd<float, 128> y = sg * fOut;
        simd<uint32_t, 128> u = y.template bit_cast_view<uint32_t>();
        simd<uint32_t, 128> lsb = (u >> 16) & 1;
        u = (u + 0x7FFFu + lsb) >> 16;
        payloadB.set_x(headIdx * HD + d_start + db * 16);
        payloadB.set_y(qGlobalY + sg_j * 32 + qg * Q_ROWS);
        __ESIMD_ENS::lsc_store_2d<uint16_t, 16, 8, 1,
          __ESIMD_ENS::cache_hint::write_back, __ESIMD_ENS::cache_hint::write_back>(payloadB, convert<uint16_t>(u));
      } else {
      payloadO.set_x(headIdx * HD + d_start + db * 16);
      payloadO.set_y(qGlobalY + sg_j * 32 + qg * Q_ROWS);
      __ESIMD_ENS::lsc_store_2d<float, 16, 8, 1,
        __ESIMD_ENS::cache_hint::write_back, __ESIMD_ENS::cache_hint::write_back>(payloadO, fOut);
      }
    }
  }
}


// ============================================================================================================
// q4m_dec I: SPARSE prefill FA (LAIATH_Q4M_FA_SPARSE). Rows that carry an indexer selection attend only their
// selected cells; the masked dense kernel above still walks every causal 128-cell chunk (union over 128 rows of
// one head = nearly every chunk at 31K). Here a WG = 16 consecutive query tokens x the 8 q heads of one kv head
// (128 DPAS rows, as before), and it walks only the union of the 16 tokens' selected 4-cell groups, compacted
// into tiles of 32 groups (128 cells) by q4mfa_sp_plan. K/V of a tile come from 4-row 2D block loads (one group
// each, same register layout as the 16-row loads), the per-token selection inside the tile is one u32 word per
// token (bit k = group k of the tile), the causal mask uses the real cell positions. Same cells, same bf16
// DPAS / f32 online softmax as the masked kernel; only the chunking of the cells differs (not bitwise vs the
// masked path; deterministic).
//
// Plan layout per 16-token tile b (u32, stride q4mfa_sp_plan_stride(ld_mask)): [0] = nT (tiles of 32 groups),
// [1] = U (groups), [16 ..) list of nT*32 absolute group indices (ascending, padded with the last), then
// [16 + 32*ld_mask ..) words [nT][16 tokens].
// ============================================================================================================
inline uint32_t q4mfa_sp_plan_stride(uint32_t ld_mask) { return 16u + 48u * ld_mask; }

template <bool GATE, bool NB1 = false>
ESIMD_INLINE void q4mFaPrefillSp(
    const float* qState, const uint16_t* kState, const uint16_t* vState, float* out,
    uint32_t activationLength, uint32_t kvSeqLen, uint32_t headQ, uint32_t headKv,
    sycl::nd_item<2>& ndi,
    const int32_t* block_table, uint32_t page_size, uint32_t total_pool_rows,
    float attnScoreMul, const uint32_t* plan, uint32_t plan_stride,
    const float* gate_qg, uint16_t* out_bf16, int32_t page_shift) {

  constexpr uint32_t HD = Q4MFA_HD;
  constexpr uint32_t HD_BLKS = 16;
  constexpr uint32_t Q_ROWS = 8;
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
  const int32_t kvHeadIdx = ndi.get_group(0);
  const uint32_t tb = ndi.get_group(1);
  const uint32_t token0 = tb * 16;
  const uint32_t head0 = (uint32_t)kvHeadIdx * Q_TILES;   // first q head of this kv head (GQA 8)

  const uint32_t* pl = plan + (size_t)tb * plan_stride;
  const int32_t nT = (int32_t)pl[0];
  const uint32_t* glist = pl + 16;
  const uint32_t* gwords = pl + 16 + 32 * ((plan_stride - 16) / 48);

  uint32_t widthInByteQ  = headQ * HD * sizeof(float) - 1;
  uint32_t widthInByteKV = headKv * HD * sizeof(uint16_t) - 1;
  uint32_t heightQ  = activationLength - 1;
  uint32_t heightKv = total_pool_rows - 1;
  const uint32_t n_paged_blocks = total_pool_rows / page_size;
  const uint32_t n_logical_blocks = (kvSeqLen + page_size - 1) / page_size;
  const uint32_t pi_max_inwindow = (n_logical_blocks > 0)
      ? ((n_logical_blocks <= n_paged_blocks ? n_logical_blocks : n_paged_blocks) - 1) : 0u;
  auto rows16 = [&](simd<uint32_t, 16> abs_kv) SYCL_ESIMD_FUNCTION {
    simd<uint32_t, 16> pi_raw = page_shift >= 0 ? simd<uint32_t, 16>(abs_kv >> (uint32_t)page_shift) : simd<uint32_t, 16>(abs_kv / page_size);
    simd<uint32_t, 16> pi = pi_raw;
    pi.merge(simd<uint32_t, 16>(pi_max_inwindow), pi_raw >= n_logical_blocks);
    simd<uint32_t, 16> slot = abs_kv - pi_raw * page_size;
    simd<int32_t, 16> b = __ESIMD_NS::gather<int32_t, 16>(block_table, pi * (uint32_t)sizeof(int32_t));
    return simd<uint32_t, 16>(b) * page_size + slot;
  };
  // Physical rows of the 32 groups of tile j (first cell of each group; a group never crosses a page).
  auto tile_rows = [&](int32_t j, simd<uint32_t, 32>& g, simd<uint32_t, 32>& r) SYCL_ESIMD_FUNCTION {
    g = __ESIMD_NS::block_load<uint32_t, 32>(glist + (uint32_t)j * 32);
    r.select<16, 1>(0) = rows16(g.select<16, 1>(0) * 4u);
    r.select<16, 1>(16) = rows16(g.select<16, 1>(16) * 4u);
  };

  // Q: tile q_tile = q head head0 + q_tile, 16 tokens from token0 (rows >= qLen read as 0).
  {
    __ESIMD_ENS::config_2d_mem_access<float, 16, 16, 1> payloadQ((float*)qState, widthInByteQ, heightQ, widthInByteQ, 0, 0);
    const uint32_t widthInByteQb = headQ * HD * sizeof(uint16_t) - 1;
    __ESIMD_ENS::config_2d_mem_access<uint16_t, 16, 16, 1> payloadQb((uint16_t*)qState, widthInByteQb, heightQ, widthInByteQb, 0, 0);
    #pragma unroll
    for (int t = 0; t < 4; t++) {
      int tile_id = tid * 4 + t;
      int d_blk = tile_id >> 3;
      int q_tile = tile_id & 7;
      simd<uint32_t, 128> qu;
      if constexpr (GATE) {
        payloadQb.set_x((head0 + q_tile) * HD + d_blk * 16);
        payloadQb.set_y(token0);
        simd<uint16_t, 256> qr = __ESIMD_ENS::lsc_load_2d<uint16_t, 16, 16, 1, false, false,
          __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadQb);
        qu = qr.template bit_cast_view<uint32_t>();
      } else {
        payloadQ.set_x((head0 + q_tile) * HD + d_blk * 16);
        payloadQ.set_y(token0);
        simd<float, 256> qf = __ESIMD_ENS::lsc_load_2d<float, 16, 16, 1, false, false,
          __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadQ);
        simd<bf16, 256> qb = qf;
        qu = qb.template bit_cast_view<uint32_t>();
      }
      simd<uint32_t, 128> qTile;
      #pragma unroll
      for (int p = 0; p < 8; p++) qTile.template select<16, 1>(p * 16) = qu.template select<16, 8>(p);
      uint32_t slm_off = Q_SLM_BASE + tile_id * 512;
      slm_block_store<uint32_t, 64>(slm_off, qTile.select<64, 1>(0));
      slm_block_store<uint32_t, 64>(slm_off + 256, qTile.select<64, 1>(64));
    }
  }
  barrier();

  simd<float, 1024> A_tile = 0;
  simd<float, 512> ST_tile;
  simd<float, 512> ST_next;
  simd<float, 32> fp32_max = Q4MFA_MIN;
  simd<float, 32> fp32_sum = 0;
  simd<float, 32> delta;
  simd<float, 32> nan_seen = 0.0f;
  const int32_t causal_offset = (int32_t)(kvSeqLen - activationLength);
  const int32_t pos0 = (int32_t)token0 + causal_offset;   // position of lane 0

  __ESIMD_ENS::config_2d_mem_access<uint16_t, 16, 4, 2> payloadK((uint16_t*)kState, widthInByteKV, heightKv, widthInByteKV, 0, 0);
  __ESIMD_ENS::config_2d_mem_access<uint16_t, 16, 4, 2> payloadV((uint16_t*)vState, widthInByteKV, heightKv, widthInByteKV, 0, 0);
  const uint32_t kvGlobalX = (uint32_t)kvHeadIdx * HD;
  // NB1 (q4m_dec I3): one 4-row x 16-column message per (group, d-block), each built from a fresh payload and landing
  // directly in its final K / V register slot. The NBlocks=2 form returns both d-blocks interleaved, so every load
  // went through one temp + copy (IGC reused one temp and one payload register: the gathers were serialized,
  // stall sampling: ~49% SBID stall on those copies).

  // K of this sg_i's 16 cells (groups 4 sg_i .. 4 sg_i + 3 of the tile), d-blocks 2 dp, 2 dp + 1:
  // [blk][16 cells][16 d] (cell 4 k + c = cell c of group k), the 16x16 row-major layout of the dense kernel.
  auto loadK2 = [&](simd<uint32_t, 4> r4, int dp) SYCL_ESIMD_FUNCTION {
    simd<uint16_t, 512> kk;
    if constexpr (NB1) {
      #pragma unroll
      for (int k = 0; k < 4; k++) {
        #pragma unroll
        for (int h = 0; h < 2; h++) {
          __ESIMD_ENS::config_2d_mem_access<uint16_t, 16, 4, 1> pk((uint16_t*)kState, widthInByteKV, heightKv, widthInByteKV,
                                                                   kvGlobalX + dp * 32 + h * 16, r4[k]);
          kk.select<64, 1>(h * 256 + k * 64) = __ESIMD_ENS::lsc_load_2d<uint16_t, 16, 4, 1, false, false,
            __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(pk);
        }
      }
      return kk;
    }
    payloadK.set_x(kvGlobalX + dp * 32);
    #pragma unroll
    for (int k = 0; k < 4; k++) {
      payloadK.set_y(r4[k]);
      simd<uint16_t, 128> v = __ESIMD_ENS::lsc_load_2d<uint16_t, 16, 4, 2, false, false,
        __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadK);
      kk.select<64, 1>(k * 64) = v.select<64, 1>(0);
      kk.select<64, 1>(256 + k * 64) = v.select<64, 1>(64);
    }
    return kk;
  };
  auto qk_tile = [&](simd<float, 512>& acc_tile, simd<uint32_t, 4> r4) SYCL_ESIMD_FUNCTION {
    simd<uint16_t, 512> Kc = loadK2(r4, 0);
    #pragma unroll
    for (int dp = 0; dp < 8; dp++) {
      simd<uint16_t, 512> Kn;
      if (dp < 7) Kn = loadK2(r4, dp + 1);
      #pragma unroll
      for (int h = 0; h < 2; h++) {
        const int d = dp * 2 + h;
        auto K_both = Kc.bit_cast_view<bf16>();
        simd<bf16, 128> K_sb0(K_both.select<128, 1>(h * 256).data());
        simd<bf16, 128> K_sb1(K_both.select<128, 1>(h * 256 + 128).data());
        uint32_t q_slm_off0 = Q_SLM_BASE + (d * Q_TILES + sg_j * Q_PAIRS + 0) * 512;
        uint32_t q_slm_off1 = Q_SLM_BASE + (d * Q_TILES + sg_j * Q_PAIRS + 1) * 512;
        simd<bf16, 256> Q_vnni0, Q_vnni1;
        Q_vnni0.template bit_cast_view<uint32_t>().select<64, 1>(0) = slm_block_load<uint32_t, 64>(q_slm_off0);
        Q_vnni0.template bit_cast_view<uint32_t>().select<64, 1>(64) = slm_block_load<uint32_t, 64>(q_slm_off0 + 256);
        Q_vnni1.template bit_cast_view<uint32_t>().select<64, 1>(0) = slm_block_load<uint32_t, 64>(q_slm_off1);
        Q_vnni1.template bit_cast_view<uint32_t>().select<64, 1>(64) = slm_block_load<uint32_t, 64>(q_slm_off1 + 256);
        { auto acc = acc_tile.select<128, 1>(0);
          acc = dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(acc.data()), simd<bf16, 256>(Q_vnni0.data()), K_sb0); }
        { auto acc = acc_tile.select<128, 1>(128);
          acc = dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(acc.data()), simd<bf16, 256>(Q_vnni0.data()), K_sb1); }
        { auto acc = acc_tile.select<128, 1>(256);
          acc = dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(acc.data()), simd<bf16, 256>(Q_vnni1.data()), K_sb0); }
        { auto acc = acc_tile.select<128, 1>(384);
          acc = dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(acc.data()), simd<bf16, 256>(Q_vnni1.data()), K_sb1); }
      }
      if (dp < 7) Kc = Kn;
    }
  };

  simd<uint32_t, 32> g_cur, r_cur, g_nxt, r_nxt;
  if (nT > 0) {
    tile_rows(0, g_cur, r_cur);
    ST_tile = 0;
    qk_tile(ST_tile, r_cur.select<4, 1>(sg_i * 4));
  }

  for (int32_t it = 0; it < nT; it++) {
    if (it + 1 < nT) tile_rows(it + 1, g_nxt, r_nxt);
    simd<uint32_t, 16> wtok = __ESIMD_NS::block_load<uint32_t, 16>(gwords + (uint32_t)it * 16);
    if (GATE && it == nT - 1) {
      const uint32_t gW = headQ * HD * 2 * sizeof(float) - 1;
      __ESIMD_ENS::config_2d_mem_access<float, 16, 8, 1> payloadGp((float*)gate_qg, gW, activationLength - 1, gW, 0, 0);
      #pragma unroll
      for (int qg = 0; qg < Q_GRPS; qg++) {
        #pragma unroll
        for (int db = 0; db < D_BLKS_PER_SG; db++) {
          payloadGp.set_x((head0 + sg_j * 2 + qg / 2) * 2 * HD + HD + sg_i * D_BLKS_PER_SG * 16 + db * 16);
          payloadGp.set_y(token0 + (qg & 1) * Q_ROWS);
          __ESIMD_ENS::lsc_prefetch_2d<float, 16, 8, 1, false, false,
            __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadGp);
        }
      }
    }

    ST_tile *= attnScoreMul;

    // CAUSAL MASK on the real cell positions (lanes = 16 tokens, the same for both qp = heads). Uniform branch:
    // only tiles whose last group reaches past lane 0's position (groups ascending, padding = last group).
    if ((int32_t)(g_cur[31] * 4 + 3) > pos0) {
      simd<int32_t, 16> q_pos(pos0, 1);
      simd<uint32_t, 4> g4 = g_cur.select<4, 1>(sg_i * 4);
      #pragma unroll
      for (int c = 0; c < 16; c++) {
        simd<int32_t, 16> vk((int32_t)(g4[c >> 2] * 4 + (c & 3)));
        auto mk = vk > q_pos;
        #pragma unroll
        for (int qp = 0; qp < Q_PAIRS; qp++)
          ST_tile.select<16, 1>(qp * 256 + (c < 8 ? c * 16 : 128 + (c - 8) * 16)).merge(Q4MFA_MIN, mk);
      }
    }
    // SELECTION: bit 4 sg_i + k of the token's tile word = group k of this sg_i's cells.
    {
      simd<uint32_t, 16> w = wtok >> (uint32_t)(sg_i * 4);
      simd_mask<16> off0 = (w & 1u) == 0u;
      simd_mask<16> off1 = (w & 2u) == 0u;
      simd_mask<16> off2 = (w & 4u) == 0u;
      simd_mask<16> off3 = (w & 8u) == 0u;
      #pragma unroll
      for (int qp = 0; qp < Q_PAIRS; qp++) {
        #pragma unroll
        for (int kv = 0; kv < 8; kv++) {
          ST_tile.select<16, 1>(qp * 256 + kv * 16).merge(Q4MFA_MIN, kv < 4 ? off0 : off1);
          ST_tile.select<16, 1>(qp * 256 + 128 + kv * 16).merge(Q4MFA_MIN, kv < 4 ? off2 : off3);
        }
      }
    }

    #pragma unroll
    for (int qp = 0; qp < Q_PAIRS; qp++) {
      #pragma unroll
      for (int kv = 0; kv < 16; kv++) {
        simd<float, 16> sv = ST_tile.select<16, 1>(qp * 256 + kv * 16);
        simd<uint32_t, 16> sb = sv.template bit_cast_view<uint32_t>();
        nan_seen.select<16, 1>(qp * 16).merge(1.0f, (sb & 0x7FFFFFFFu) > 0x7F800000u);
      }
    }

    simd<float, 32> local_max;
    #pragma unroll
    for (int qp = 0; qp < Q_PAIRS; qp++) {
      local_max.select<16, 1>(qp * 16) = ST_tile.select<16, 1>(qp * 256);
      #pragma unroll
      for (int kv = 1; kv < 8; kv++)
        local_max.select<16, 1>(qp * 16) = __ESIMD_NS::max<float, 16, float>(
          local_max.select<16, 1>(qp * 16), ST_tile.select<16, 1>(qp * 256 + kv * 16));
      #pragma unroll
      for (int kv = 0; kv < 8; kv++)
        local_max.select<16, 1>(qp * 16) = __ESIMD_NS::max<float, 16, float>(
          local_max.select<16, 1>(qp * 16), ST_tile.select<16, 1>(qp * 256 + 128 + kv * 16));
    }
    #pragma unroll
    for (int qp = 0; qp < Q_PAIRS; qp++) {
      uint32_t q_base = sg_j * 32 + qp * 16;
      slm_block_store<float, 16>(MAX_SLM_BASE + (sg_i * 128 + q_base) * 4, local_max.select<16, 1>(qp * 16));
    }
    __ESIMD_NS::fence<__ESIMD_NS::fence_mask::global_coherent_fence | __ESIMD_NS::fence_mask::local_barrier>();
    __esimd_nbarrier_arrive(0, 0, 32, 32);

    if (it < nT - 1) {
      ST_next = 0;
      qk_tile(ST_next, r_nxt.select<4, 1>(sg_i * 4));
    }

    __esimd_nbarrier(0, 0, 32);

    simd<float, 32> global_max = Q4MFA_MIN;
    #pragma unroll
    for (int si = 0; si < 8; si++) {
      #pragma unroll
      for (int qp = 0; qp < Q_PAIRS; qp++) {
        uint32_t q_base = sg_j * 32 + qp * 16;
        simd<float, 16> m = slm_block_load<float, 16>(MAX_SLM_BASE + (si * 128 + q_base) * 4);
        global_max.select<16, 1>(qp * 16) = __ESIMD_NS::max<float, 16, float>(global_max.select<16, 1>(qp * 16), m);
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
        simd<float, 16> s = __ESIMD_NS::exp2<float, 16, float>(ST_tile.select<16, 1>(kv * 16) - gm);
        ST_bf16_0.select<16, 1>(kv * 16) = s;
        local_sum.select<16, 1>(0) += s;
      }
      #pragma unroll
      for (int kv = 0; kv < 8; kv++) {
        simd<float, 16> s = __ESIMD_NS::exp2<float, 16, float>(ST_tile.select<16, 1>(128 + kv * 16) - gm);
        ST_bf16_0.select<16, 1>(128 + kv * 16) = s;
        local_sum.select<16, 1>(0) += s;
      }
    }
    {
      simd<float, 16> gm = global_max.select<16, 1>(16);
      #pragma unroll
      for (int kv = 0; kv < 8; kv++) {
        simd<float, 16> s = __ESIMD_NS::exp2<float, 16, float>(ST_tile.select<16, 1>(256 + kv * 16) - gm);
        ST_bf16_1.select<16, 1>(kv * 16) = s;
        local_sum.select<16, 1>(16) += s;
      }
      #pragma unroll
      for (int kv = 0; kv < 8; kv++) {
        simd<float, 16> s = __ESIMD_NS::exp2<float, 16, float>(ST_tile.select<16, 1>(256 + 128 + kv * 16) - gm);
        ST_bf16_1.select<16, 1>(128 + kv * 16) = s;
        local_sum.select<16, 1>(16) += s;
      }
    }

    #pragma unroll
    for (int qp = 0; qp < Q_PAIRS; qp++) {
      auto& ST_bf16 = (qp == 0) ? ST_bf16_0 : ST_bf16_1;
      simd<uint16_t, 256> ST_bf16_u16 = ST_bf16.template bit_cast_view<uint16_t>();
      uint32_t tile_addr_qh0 = S_SLM_BASE + (sg_i * 16 + sg_j * Q_GRPS + qp * 2 + 0) * 256;
      uint32_t tile_addr_qh1 = S_SLM_BASE + (sg_i * 16 + sg_j * Q_GRPS + qp * 2 + 1) * 256;
      simd<uint32_t, 16> q_offsets;
      #pragma unroll
      for (int q = 0; q < 8; q++) q_offsets[q] = tile_addr_qh0 + q * 32;
      #pragma unroll
      for (int q = 0; q < 8; q++) q_offsets[8 + q] = tile_addr_qh1 + q * 32;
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
        __ESIMD_ENS::lsc_slm_scatter<uint32_t, 2, __ESIMD_ENS::lsc_data_size::u32, 16>(q_offsets + kv_base * 2, data);
      }
    }
    __ESIMD_NS::fence<__ESIMD_NS::fence_mask::global_coherent_fence | __ESIMD_NS::fence_mask::local_barrier>();
    __esimd_nbarrier_arrive(0, 0, 32, 32);

    fp32_sum = fp32_sum * delta + local_sum;

    // V of 16-cell block kv_blk (groups 4 kv_blk .. +3), VNNI, both d-blocks of this sg_i in one message per group.
    auto loadV = [&](int kv_blk, simd<uint16_t, 256>& v0, simd<uint16_t, 256>& v1) SYCL_ESIMD_FUNCTION {
      if constexpr (NB1) {
        #pragma unroll
        for (int k = 0; k < 4; k++) {
          __ESIMD_ENS::config_2d_mem_access<uint16_t, 16, 4, 1> pv0((uint16_t*)vState, widthInByteKV, heightKv, widthInByteKV,
                                                                    kvGlobalX + sg_i * 32, r_cur[kv_blk * 4 + k]);
          __ESIMD_ENS::config_2d_mem_access<uint16_t, 16, 4, 1> pv1((uint16_t*)vState, widthInByteKV, heightKv, widthInByteKV,
                                                                    kvGlobalX + sg_i * 32 + 16, r_cur[kv_blk * 4 + k]);
          v0.select<64, 1>(k * 64) = __ESIMD_ENS::lsc_load_2d<uint16_t, 16, 4, 1, false, true,
            __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(pv0);
          v1.select<64, 1>(k * 64) = __ESIMD_ENS::lsc_load_2d<uint16_t, 16, 4, 1, false, true,
            __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(pv1);
        }
        return;
      }
      payloadV.set_x(kvGlobalX + sg_i * 32);
      #pragma unroll
      for (int k = 0; k < 4; k++) {
        payloadV.set_y(r_cur[kv_blk * 4 + k]);
        simd<uint16_t, 128> v = __ESIMD_ENS::lsc_load_2d<uint16_t, 16, 4, 2, false, true,
          __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadV);
        v0.select<64, 1>(k * 64) = v.select<64, 1>(0);
        v1.select<64, 1>(k * 64) = v.select<64, 1>(64);
      }
    };
    simd<uint16_t, 256> V_vnni0_u16, V_vnni1_u16;
    loadV(0, V_vnni0_u16, V_vnni1_u16);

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

    __esimd_nbarrier(0, 0, 32);

    #pragma unroll
    for (int kv_blk = 0; kv_blk < KV_BLKS; kv_blk++) {
      simd<uint16_t, 256> Vn0, Vn1;
      if (kv_blk + 1 < KV_BLKS) loadV(kv_blk + 1, Vn0, Vn1);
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
      if (kv_blk + 1 < KV_BLKS) { V_vnni0_u16 = Vn0; V_vnni1_u16 = Vn1; }
    }

    ST_tile = ST_next;
    g_cur = g_nxt;
    r_cur = r_nxt;
  }

  // FINAL OUTPUT: q row sg_j*32 + qg*8 + q = head head0 + sg_j*2 + qg/2, token token0 + (qg&1)*8 + q.
  {
    simd<uint32_t, 32> qnan = 0x7FC00000u;
    fp32_sum.merge(qnan.template bit_cast_view<float>().read(), nan_seen != 0.0f);
  }
  #pragma unroll
  for (int qp = 0; qp < Q_PAIRS; qp++) {
    uint32_t q_base = sg_j * 32 + qp * 16;
    slm_block_store<float, 16>(SUM_SLM_BASE + (sg_i * 128 + q_base) * 4, fp32_sum.select<16, 1>(qp * 16));
  }
  barrier();
  simd<float, 1024> gq;
  if constexpr (GATE) {
    const uint32_t gW = headQ * HD * 2 * sizeof(float) - 1;
    __ESIMD_ENS::config_2d_mem_access<float, 16, 8, 1> payloadG((float*)gate_qg, gW, activationLength - 1, gW, 0, 0);
    const uint32_t d0 = sg_i * D_BLKS_PER_SG * 16;
    #pragma unroll
    for (int qg = 0; qg < Q_GRPS; qg++) {
      #pragma unroll
      for (int db = 0; db < D_BLKS_PER_SG; db++) {
        payloadG.set_x((head0 + sg_j * 2 + qg / 2) * 2 * HD + HD + d0 + db * 16);
        payloadG.set_y(token0 + (qg & 1) * Q_ROWS);
        gq.select<128, 1>((qg * D_BLKS_PER_SG + db) * 128) = __ESIMD_ENS::lsc_load_2d<float, 16, 8, 1, false, false,
          __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadG);
      }
    }
  }
  simd<float, 32> total_sum = 0;
  #pragma unroll
  for (int si = 0; si < 8; si++) {
    #pragma unroll
    for (int qp = 0; qp < Q_PAIRS; qp++) {
      uint32_t q_base = sg_j * 32 + qp * 16;
      total_sum.select<16, 1>(qp * 16) += slm_block_load<float, 16>(SUM_SLM_BASE + (si * 128 + q_base) * 4);
    }
  }
  simd<float, 32> inv_sum;
  inv_sum.select<16, 1>(0)  = __ESIMD_NS::inv<float, 16>(total_sum.select<16, 1>(0));
  inv_sum.select<16, 1>(16) = __ESIMD_NS::inv<float, 16>(total_sum.select<16, 1>(16));

  uint32_t d_start = sg_i * D_BLKS_PER_SG * 16;
  uint32_t outW = headQ * HD * sizeof(float) - 1;
  uint32_t outH = activationLength - 1;
  __ESIMD_ENS::config_2d_mem_access<float, 16, 8, 1> payloadO(out, outW, outH, outW, 0, 0);
  const uint32_t outBW = headQ * HD * sizeof(uint16_t) - 1;
  __ESIMD_ENS::config_2d_mem_access<uint16_t, 16, 8, 1> payloadB(out_bf16, outBW, outH, outBW, 0, 0);
  #pragma unroll
  for (int qg = 0; qg < Q_GRPS; qg++) {
    const uint32_t hq_ = head0 + sg_j * 2 + qg / 2;
    const uint32_t ty = token0 + (qg & 1) * Q_ROWS;
    #pragma unroll
    for (int db = 0; db < D_BLKS_PER_SG; db++) {
      simd<float, 128> fOut = A_tile.select<128, 1>((qg * D_BLKS_PER_SG + db) * 128);
      #pragma unroll
      for (int q = 0; q < Q_ROWS; q++) { const float iv = inv_sum[qg * Q_ROWS + q]; fOut.select<16, 1>(q * 16) *= iv; }
      if constexpr (GATE) {
        simd<float, 128> g = gq.select<128, 1>((qg * D_BLKS_PER_SG + db) * 128);
        simd<float, 128> sg = 1.0f / (1.0f + __ESIMD_NS::exp(-g));
        simd<float, 128> y = sg * fOut;
        simd<uint32_t, 128> u = y.template bit_cast_view<uint32_t>();
        simd<uint32_t, 128> lsb = (u >> 16) & 1;
        u = (u + 0x7FFFu + lsb) >> 16;
        payloadB.set_x(hq_ * HD + d_start + db * 16);
        payloadB.set_y(ty);
        __ESIMD_ENS::lsc_store_2d<uint16_t, 16, 8, 1,
          __ESIMD_ENS::cache_hint::write_back, __ESIMD_ENS::cache_hint::write_back>(payloadB, convert<uint16_t>(u));
      } else {
        payloadO.set_x(hq_ * HD + d_start + db * 16);
        payloadO.set_y(ty);
        __ESIMD_ENS::lsc_store_2d<float, 16, 8, 1,
          __ESIMD_ENS::cache_hint::write_back, __ESIMD_ENS::cache_hint::write_back>(payloadO, fOut);
      }
    }
  }
}

} // namespace

// ---------------------------------------------------------------------------
// Causal paged GQA attention for prefill rows [pos_start, pos_start + m):
//   out[t, h] = softmax_j(scale * q[t, h] . K[j]) V[j] over j <= pos_start + t, restricted for
//   rows t >= mask_row0 (mask != nullptr) to the cells whose group bit is set in
//   mask[(t - mask_row0) * ld_mask + j / 128] bit (j / 4) % 32.
// q / out [m, n_heads, 256] f32 (64 B aligned), K/V pools bf16 pre-offset to the layer slice,
// row(pos) = bt[pos / page_size] * page_size + pos % page_size, row stride kv_stride = n_kv * 256,
// pool_rows = rows addressable from the pool base. The K/V of all m rows must be in the pool.
// Returns -4 (nothing launched) for an unsupported shape, -1/-2/-3 for an exception.
// ---------------------------------------------------------------------------
extern "C" LAIATH_LGRF_API
int laiath_qwen4moe_fa_prefill_lgrf(
    const float* q, const uint16_t* k_pool, const uint16_t* v_pool, const int32_t* block_table,
    int n_blocks, int page_size, int kv_stride, int pool_rows,
    int pos_start, int m, int n_heads, int n_kv, float scale,
    const uint32_t* mask, int ld_mask, int mask_row0, float* out)
{
    if (m == 0) return 0;
    if (!q || !k_pool || !v_pool || !block_table || !out) return -4;
    if (m < 0 || pos_start < 0 || n_kv <= 0 || n_heads <= 0 || (n_heads % n_kv) != 0) return -4;
    if (kv_stride != n_kv * (int)Q4MFA_HD) return -4;
    if (page_size < 16 || (page_size % 16) != 0) return -4;
    const long kv_len = (long)pos_start + m;
    if ((kv_len + page_size - 1) / page_size > n_blocks) return -4;
    if (pool_rows < page_size) return -4;
    if ((((uintptr_t)q) & 63) || (((uintptr_t)out) & 63) || (((uintptr_t)k_pool) & 63) || (((uintptr_t)v_pool) & 63))
        return -4;
    if (mask) {
        if (mask_row0 < 0 || mask_row0 > m) return -4;
        if ((long)ld_mask < (kv_len + Q4MFA_KV_CHUNK - 1) / Q4MFA_KV_CHUNK) return -4;
    }
    try {
        auto& queue = q4mfa_get_queue();
        const uint32_t groupH = (uint32_t)n_heads;
        const uint32_t groupV = ((uint32_t)m + 127) / 128;
        const uint32_t qlen = (uint32_t)m, kvl = (uint32_t)kv_len, hq = (uint32_t)n_heads, hk = (uint32_t)n_kv;
        const uint32_t ps = (uint32_t)page_size, prow = (uint32_t)pool_rows;
        const float mul = scale * 1.4426950408889634f;
        const uint32_t ldm = (uint32_t)ld_mask, mr0 = (uint32_t)mask_row0;
        sycl::nd_range<2> nd_range({(size_t)(32 * groupH), (size_t)groupV}, {32, 1});
        if (mask) {
            queue.submit([&](sycl::handler& cgh) {
                cgh.parallel_for(nd_range, [=](sycl::nd_item<2> ndi) SYCL_ESIMD_KERNEL {
                    q4mFaPrefill<true>(q, k_pool, v_pool, out, qlen, kvl, hq, hk, ndi,
                                       block_table, ps, prow, mul, mask, ldm, mr0);
                });
            });
        } else {
            queue.submit([&](sycl::handler& cgh) {
                cgh.parallel_for(nd_range, [=](sycl::nd_item<2> ndi) SYCL_ESIMD_KERNEL {
                    q4mFaPrefill<false>(q, k_pool, v_pool, out, qlen, kvl, hq, hk, ndi,
                                        block_table, ps, prow, mul, nullptr, 0u, 0u);
                });
            });
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH-LGRF] qwen4moe_fa_prefill error: %s\n", e.what()); return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH-LGRF] qwen4moe_fa_prefill error: %s\n", e.what()); return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH-LGRF] qwen4moe_fa_prefill unknown foreign exception\n"); return -3;
    }
}

// ---------------------------------------------------------------------------
// Group bitmask from the selected-cell list of laiath_qwen4exp_idx_select_m, rows
// [pos_start, pos_start + m): for row t (p = pos_start + t, n_vis = (p+1)/4, k = min(n_vis, top_g)),
// words w < ceil((pos_start + m) / 128) of mask[t * ld_mask ..] get bit g % 32 of word g / 32 set iff
// group g is one of the k selected groups (sel[t * ld_sel + 4 i] / 4, i < k) or g >= n_vis (the
// partial tail group; positions past p are removed by the causal mask). Integer atomics only.
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// v2 (LAIATH_Q4M_FA_V2, engine side): same math and bits as laiath_qwen4moe_fa_prefill_lgrf, faster schedule:
// one block-table gather per KV chunk instead of a dependent scalar load per 2D load, causal mask only on the
// chunks that reach past the WG's first row, heavy (late) q blocks dispatched first. gate_qg != nullptr fuses
// laiath_qwen4moe_fa_gate_bf16 into the epilogue: out_bf16 [m, n_heads * 256] = RNE_bf16(o * sigmoid(gate)), gate
// read from the interleaved q+gate projection [m][n_heads][q 256 | gate 256] f32 (out unused); with gate_qg the q
// input is bf16 [m, n_heads, 256] (the RNE copy the kernel rounds f32 q to; laiath_qwen4moe_fa_q_rmsrope_qg_bf16).
// ---------------------------------------------------------------------------
extern "C" LAIATH_LGRF_API
int laiath_qwen4moe_fa_prefill2_lgrf(
    const float* q, const uint16_t* k_pool, const uint16_t* v_pool, const int32_t* block_table,
    int n_blocks, int page_size, int kv_stride, int pool_rows,
    int pos_start, int m, int n_heads, int n_kv, float scale,
    const uint32_t* mask, int ld_mask, int mask_row0, float* out, const float* gate_qg, uint16_t* out_bf16)
{
    if (m == 0) return 0;
    if (!q || !k_pool || !v_pool || !block_table) return -4;
    if (gate_qg ? (!out_bf16 || (((uintptr_t)gate_qg) & 63) || (((uintptr_t)out_bf16) & 63)) : !out) return -4;
    if (m < 0 || pos_start < 0 || n_kv <= 0 || n_heads <= 0 || (n_heads % n_kv) != 0) return -4;
    if (kv_stride != n_kv * (int)Q4MFA_HD) return -4;
    if (page_size < 16 || (page_size % 16) != 0) return -4;
    const long kv_len = (long)pos_start + m;
    if ((kv_len + page_size - 1) / page_size > n_blocks) return -4;
    if (pool_rows < page_size) return -4;
    if ((((uintptr_t)q) & 63) || (!gate_qg && (((uintptr_t)out) & 63)) || (((uintptr_t)k_pool) & 63) || (((uintptr_t)v_pool) & 63))
        return -4;
    if (mask) {
        if (mask_row0 < 0 || mask_row0 > m) return -4;
        if ((long)ld_mask < (kv_len + Q4MFA_KV_CHUNK - 1) / Q4MFA_KV_CHUNK) return -4;
    }
    try {
        auto& queue = q4mfa_get_queue();
        const uint32_t groupH = (uint32_t)n_heads;
        const uint32_t groupV = ((uint32_t)m + 127) / 128;
        const uint32_t qlen = (uint32_t)m, kvl = (uint32_t)kv_len, hq = (uint32_t)n_heads, hk = (uint32_t)n_kv;
        const uint32_t ps = (uint32_t)page_size, prow = (uint32_t)pool_rows;
        const float mul = scale * 1.4426950408889634f;
        const uint32_t ldm = (uint32_t)ld_mask, mr0 = (uint32_t)mask_row0;
        sycl::nd_range<2> nd_range({(size_t)(32 * groupH), (size_t)groupV}, {32, 1});
        const bool gt = gate_qg != nullptr;
        // page_size a power of two -> shift (the v16 integer division is a long emulated sequence).
        const int32_t pshift = (page_size & (page_size - 1)) == 0 ? __builtin_ctz((unsigned)page_size) : -1;
        auto launch = [&](auto has_mask, auto gate, auto skip) {
            constexpr bool HM = decltype(has_mask)::value, GT = decltype(gate)::value, SK = decltype(skip)::value;
            queue.submit([&](sycl::handler& cgh) {
                cgh.parallel_for(nd_range, [=](sycl::nd_item<2> ndi) SYCL_ESIMD_KERNEL {
                    q4mFaPrefill2<HM, GT, SK>(q, k_pool, v_pool, out, qlen, kvl, hq, hk, ndi,
                                          block_table, ps, prow, mul, HM ? mask : nullptr, HM ? ldm : 0u, HM ? mr0 : 0u,
                                          gate_qg, out_bf16, pshift);
                });
            });
        };
        using T = std::true_type; using F = std::false_type;
        // LAIATH_Q4M_FA_SKIP=1 (q4m_dec I): masked launches skip KV chunks no row of the WG selected (same bits).
        const bool skip = [] { const char* e = std::getenv("LAIATH_Q4M_FA_SKIP"); return e && std::atoi(e) != 0; }();   // read per call (tests toggle it)
        if (mask) {
            if (skip) { if (gt) launch(T{}, T{}, T{}); else launch(T{}, F{}, T{}); }
            else { if (gt) launch(T{}, T{}, F{}); else launch(T{}, F{}, F{}); }
        }
        else { if (gt) launch(F{}, T{}, F{}); else launch(F{}, F{}, F{}); }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH-LGRF] qwen4moe_fa_prefill2 error: %s\n", e.what()); return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH-LGRF] qwen4moe_fa_prefill2 error: %s\n", e.what()); return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH-LGRF] qwen4moe_fa_prefill2 unknown foreign exception\n"); return -3;
    }
}

// ---------------------------------------------------------------------------
// q4m_dec I: sparse prefill FA (see q4mFaPrefillSp). All m rows [pos_start, pos_start + m) carry a selection:
// mask [m, ld_mask] as laiath_qwen4moe_sel_group_mask_m writes it (mask_row0 = 0). plan: scratch of
// ceil(m / 16) * laiath_qwen4moe_fa_sp_plan_stride(ld_mask) u32 (64 B aligned). GQA 8 (n_heads == 8 n_kv) only.
// Two launches: plan (per 16-token tile: union of the selected groups up to the tile's last position,
// compacted ascending, + per-token tile words), then the FA. -4 = unsupported shape.
// ---------------------------------------------------------------------------
extern "C" LAIATH_LGRF_API
int laiath_qwen4moe_fa_sp_plan_stride(int ld_mask) { return (int)q4mfa_sp_plan_stride((uint32_t)ld_mask); }

extern "C" LAIATH_LGRF_API
int laiath_qwen4moe_fa_prefill_sp_lgrf(
    const float* q, const uint16_t* k_pool, const uint16_t* v_pool, const int32_t* block_table,
    int n_blocks, int page_size, int kv_stride, int pool_rows,
    int pos_start, int m, int n_heads, int n_kv, float scale,
    const uint32_t* mask, int ld_mask, uint32_t* plan, float* out, const float* gate_qg, uint16_t* out_bf16)
{
    if (m == 0) return 0;
    if (!q || !k_pool || !v_pool || !block_table || !mask || !plan) return -4;
    if (gate_qg ? (!out_bf16 || (((uintptr_t)gate_qg) & 63) || (((uintptr_t)out_bf16) & 63)) : !out) return -4;
    if (m < 0 || pos_start < 0 || n_kv <= 0 || n_heads != 8 * n_kv) return -4;
    if (kv_stride != n_kv * (int)Q4MFA_HD) return -4;
    if (page_size < 16 || (page_size % 16) != 0) return -4;
    const long kv_len = (long)pos_start + m;
    if ((kv_len + page_size - 1) / page_size > n_blocks) return -4;
    if (pool_rows < page_size) return -4;
    if ((((uintptr_t)q) & 63) || (!gate_qg && (((uintptr_t)out) & 63)) || (((uintptr_t)k_pool) & 63) ||
        (((uintptr_t)v_pool) & 63) || (((uintptr_t)plan) & 63))
        return -4;
    if ((long)ld_mask < (kv_len + Q4MFA_KV_CHUNK - 1) / Q4MFA_KV_CHUNK) return -4;
    try {
        auto& queue = q4mfa_get_queue();
        const uint32_t ntile = ((uint32_t)m + 15) / 16;
        const uint32_t qlen = (uint32_t)m, kvl = (uint32_t)kv_len, hq = (uint32_t)n_heads, hk = (uint32_t)n_kv;
        const uint32_t ps = (uint32_t)page_size, prow = (uint32_t)pool_rows, p0 = (uint32_t)pos_start;
        const float mul = scale * 1.4426950408889634f;
        const uint32_t ldm = (uint32_t)ld_mask, pst = q4mfa_sp_plan_stride(ldm);
        const uint32_t nw_max = (uint32_t)((kv_len + Q4MFA_KV_CHUNK - 1) / Q4MFA_KV_CHUNK);
        // (1) plan
        queue.submit([&](sycl::handler& cgh) {
            sycl::local_accessor<uint32_t, 1> wv(sycl::range<1>(nw_max), cgh);
            sycl::local_accessor<uint32_t, 1> pre(sycl::range<1>(nw_max + 1), cgh);
            cgh.parallel_for(sycl::nd_range<1>((size_t)ntile * 256, 256), [=](sycl::nd_item<1> it) {
                const uint32_t b = it.get_group(0), lid = it.get_local_id(0);
                const uint32_t t0 = b * 16, nt = (qlen - t0) < 16u ? (qlen - t0) : 16u;
                const uint32_t lastpos = p0 + t0 + nt - 1, gmax = lastpos / 4, nw = lastpos / 128 + 1;
                uint32_t* pl = plan + (size_t)b * pst;
                uint32_t* list = pl + 16;
                uint32_t* words = pl + 16 + 32 * ldm;
                const uint32_t* mrow = mask + (size_t)t0 * ldm;
                for (uint32_t c = lid; c < nw; c += 256) {
                    uint32_t w = 0;
                    for (uint32_t t = 0; t < nt; t++) w |= mrow[(size_t)t * ldm + c];
                    if (c == nw - 1) { const uint32_t hb = gmax & 31u; w &= hb == 31u ? 0xFFFFFFFFu : ((2u << hb) - 1u); }
                    wv[c] = w;
                    pre[c] = (uint32_t)sycl::popcount(w);
                }
                sycl::group_barrier(it.get_group());
                if (lid == 0) {
                    uint32_t s = 0;
                    for (uint32_t c = 0; c < nw; c++) { const uint32_t v = pre[c]; pre[c] = s; s += v; }
                    pre[nw] = s;
                }
                sycl::group_barrier(it.get_group());
                const uint32_t U = pre[nw], nT = (U + 31) / 32;
                for (uint32_t c = lid; c < nw; c += 256) {
                    uint32_t w = wv[c], k = pre[c];
                    while (w) { const uint32_t bb = (uint32_t)sycl::ctz(w); list[k++] = c * 32 + bb; w &= w - 1; }
                }
                // pad to whole tiles with the last group (its bits stay 0 in the words below)
                if (U > 0) {
                    uint32_t lastg = 0;
                    for (uint32_t c = nw; c-- > 0;) { if (wv[c]) { lastg = c * 32 + 31 - (uint32_t)sycl::clz(wv[c]); break; } }
                    for (uint32_t p = U + lid; p < nT * 32; p += 256) list[p] = lastg;
                }
                it.barrier(sycl::access::fence_space::global_and_local);
                for (uint32_t idx = lid; idx < nT * 16; idx += 256) {
                    const uint32_t j = idx / 16, t = idx % 16;
                    uint32_t word = 0;
                    if (t < nt) {
                        const uint32_t* mr = mrow + (size_t)t * ldm;
                        for (uint32_t k = 0; k < 32; k++) {
                            const uint32_t p = j * 32 + k;
                            if (p < U) { const uint32_t g = list[p]; word |= ((mr[g >> 5] >> (g & 31u)) & 1u) << k; }
                        }
                    }
                    words[idx] = word;
                }
                if (lid == 0) { pl[0] = nT; pl[1] = U; }
            });
        });
        // (2) FA
        sycl::nd_range<2> nd_range({(size_t)(32 * hk), (size_t)ntile}, {32, 1});
        const int32_t pshift = (page_size & (page_size - 1)) == 0 ? __builtin_ctz((unsigned)page_size) : -1;
        // NB1 K/V loads (q4m_dec I3, see q4mFaPrefillSp; bitwise equal, -21..-26% on real masks) by default;
        // LAIATH_Q4M_FA_SP_NB1=0 = the original NBlocks=2 loads (read per call; ULT A/B).
        const char* c16e = std::getenv("LAIATH_Q4M_FA_SP_NB1");
        const bool c16 = !(c16e && c16e[0] == '0');
        auto launch = [&](auto gate, auto c16t) {
            constexpr bool GT = decltype(gate)::value;
            constexpr bool CT = decltype(c16t)::value;
            queue.submit([&](sycl::handler& cgh) {
                cgh.parallel_for(nd_range, [=](sycl::nd_item<2> ndi) SYCL_ESIMD_KERNEL {
                    q4mFaPrefillSp<GT, CT>(q, k_pool, v_pool, out, qlen, kvl, hq, hk, ndi, block_table, ps, prow, mul,
                                       plan, pst, gate_qg, out_bf16, pshift);
                });
            });
        };
        if (gate_qg) { if (c16) launch(std::true_type{}, std::true_type{}); else launch(std::true_type{}, std::false_type{}); }
        else { if (c16) launch(std::false_type{}, std::true_type{}); else launch(std::false_type{}, std::false_type{}); }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH-LGRF] qwen4moe_fa_prefill_sp error: %s\n", e.what()); return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH-LGRF] qwen4moe_fa_prefill_sp error: %s\n", e.what()); return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH-LGRF] qwen4moe_fa_prefill_sp unknown foreign exception\n"); return -3;
    }
}

extern "C" LAIATH_LGRF_API
int laiath_qwen4moe_sel_group_mask_m(
    const int32_t* sel, int ld_sel, int pos_start, int m, int top_g, uint32_t* mask, int ld_mask)
{
    if (m == 0) return 0;
    if (!sel || !mask || m < 0 || pos_start < 0 || top_g <= 0) return -4;
    if (ld_sel < Q4MFA_KPOOL * top_g + Q4MFA_KPOOL - 1) return -4;
    const long n_words = ((long)pos_start + m + Q4MFA_KV_CHUNK - 1) / Q4MFA_KV_CHUNK;
    if (ld_mask < n_words || n_words > 16384) return -4;
    try {
        auto& queue = q4mfa_get_queue();
        constexpr int WG = 256;
        const int nw = (int)n_words;
        queue.submit([&](sycl::handler& h) {
            sycl::local_accessor<uint32_t, 1> words(sycl::range<1>((size_t)nw), h);
            h.parallel_for(sycl::nd_range<1>((size_t)m * WG, WG), [=](sycl::nd_item<1> it) {
                const int t = (int)it.get_group(0);
                const int lid = (int)it.get_local_id(0);
                const int p = pos_start + t;
                const int n_vis = (p + 1) / Q4MFA_KPOOL;
                const int k = n_vis < top_g ? n_vis : top_g;
                for (int w = lid; w < nw; w += WG) {
                    const int g0 = w * 32;
                    uint32_t v;
                    if (g0 >= n_vis) v = 0xFFFFFFFFu;
                    else if (g0 + 32 <= n_vis) v = 0u;
                    else v = ~((1u << (uint32_t)(n_vis - g0)) - 1u);
                    words[w] = v;
                }
                sycl::group_barrier(it.get_group());
                const int32_t* s = sel + (size_t)t * ld_sel;
                for (int i = lid; i < k; i += WG) {
                    const int g = s[Q4MFA_KPOOL * i] / Q4MFA_KPOOL;
                    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                     sycl::access::address_space::local_space> a(words[g >> 5]);
                    a.fetch_or(1u << (uint32_t)(g & 31));
                }
                sycl::group_barrier(it.get_group());
                for (int w = lid; w < nw; w += WG) mask[(size_t)t * ld_mask + w] = words[w];
            });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH-LGRF] qwen4moe_sel_group_mask error: %s\n", e.what()); return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH-LGRF] qwen4moe_sel_group_mask error: %s\n", e.what()); return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH-LGRF] qwen4moe_sel_group_mask unknown foreign exception\n"); return -3;
    }
}
