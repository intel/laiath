// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Paged bf16 GQA flash prefill, head_dim 128, page 64, GQA group 16 (MiniCPM5-15B) or group 8 (MiniCPM5-2B).
// doubleGRF: lives in the LGRF satellite DLL (laiath_kernels_lgrf.dll), exported as
// laiath_gqa_attention_prefill_dpas_bf16_paged_hd128. Returns -1 for any other shape; the Rust wrapper
// (attention.rs, group 16 only) then falls back to the generic laiath_gqa_attention_prefill_dpas_bf16_paged.
// GROUP 8 (template G=8, 2 queries x 8 heads per thread, the 16 DPAS lanes = (query-in-pair, head), 32 queries
// per WG): always the f32-accumulate arm (HP=true), which needs dst != q and dst 256 B aligned (returns -1 otherwise). It stages a
// single bf16 Q image in the thread's own dst rows (4 KB of the 8 heads of its first query) and reloads one
// 512 B slice per QK step; f32 P*V accumulation removes the fp16-accumulator error and overflow exposure (V
// bf16->fp16 convert still saturates for |v| > 65504). Direct entry only: the dispatching wrapper stays group 16.
// Produced by kernel_optimizer run minicpm5_prefill_attn_dpas_paged_hd128_r1_20261127 (node 2).
// kernel_slot.cpp -- candidate node 2 = node 1 + bf16io finishing recipe (V convert in SxV, barrier-before-comp,
// l-group comp, early comp convert, peeled last iteration). Base node 1: Pattern A GQA flash prefill (1 query x 16 GQA heads per
// thread, 16-thread WG shares V through SLM) grafted to paged bf16 K/V + f32 Q/O.
//   QK^T : dpas<8,8,float,float,bf16,bf16>  (K raw bf16 straight from the pool, Q rounded to bf16 once)
//   P*V  : dpas<8,8,fp16,fp16,fp16,fp16>    (V bf16->fp16 converted before SLM staging, fp16 acc)
//   paging: 2D block-load y coordinate = block_table[blk]*64 + row (page_size 64 == one K/V iteration)
// HP variant (template HP=true, entry laiath_gqa_attention_prefill_dpas_bf16_paged_hd128_hp; WP-PF4A
// chunk-0 arm only, V04 drift fix): P*V accumulates in f32 (dpas<8,8,float,float,fp16,fp16>) and Q enters
// QK^T as a bf16 hi+lo pair (two DPAS per tile, ~16-bit Q mantissa, f32 accumulate). The f32 O^T
// (128 GRF) does not fit next to the 64-GRF register Q image, so the HP thread writes its hi/lo Q
// image once into its OWN 8 KB dst rows (16 heads x 128 f32 == 2 x 4 KB bf16) and reloads one 512 B
// hi or lo slice per QK step; the epilogue overwrites those rows with the output. Requires dst != q.
#include <sycl/sycl.hpp>
#include <cstdint>

#if defined(_WIN32)
  #define LAIATH_API __declspec(dllexport)
#else
  #define LAIATH_API __attribute__((visibility("default")))
#endif

// Shared queue lives in the main DLL (re-fetched per call; never cached).
extern "C" __declspec(dllimport) void* laiath_get_active_queue_ptr(void);
// No active queue -> nullptr (launch returns -1); no device-selector fallback.
static sycl::queue* get_queue() {
  return static_cast<sycl::queue*>(laiath_get_active_queue_ptr());
}

#include <sycl/ext/intel/esimd.hpp>
#include <cstdio>
#include <cmath>
#include <cfloat>
#include <type_traits>

using fp16 = sycl::half;
using bf16 = sycl::ext::oneapi::bfloat16;
#define __ESIMD_NS sycl::ext::intel::esimd
#define __ESIMD_ENS sycl::ext::intel::experimental::esimd
#undef ESIMD_INLINE
#define ESIMD_INLINE inline __attribute__((always_inline))
#define FP32_MIN -3.402823466e+38f

using namespace sycl::ext::intel::esimd;
using namespace sycl::ext::intel::esimd::xmx;
using namespace sycl::ext::intel::experimental::esimd;

namespace {

// G = GQA group size (q heads per kv head): 16 (original design, 1 query x 16 heads per thread, 16 queries per WG)
// or 8 (MiniCPM5-2B: 2 queries x 8 heads per thread, the 16 DPAS lanes = (query-in-pair, head), 32 queries per
// WG; each WG still covers 256 (query, head) rows per K/V tile, so SLM/register budgets are unchanged).
template <bool HP, int G>
struct PfAttnPagedFunctor {
  static_assert(G == 16 || G == 8, "supported: G=16 and G=8");
  // HP: f32 P x V accumulator + Q image staged in the thread's own dst rows. G=16 additionally splits Q
  // into a bf16 hi+lo pair (QSTRIDE 256, 2 parts); G=8 stages a single bf16 Q (the engine rounds Q to bf16
  // anyway, as K1 does), QSTRIDE 128, 1 part.
  static constexpr int QSTRIDE = (G == 16) ? 256 : 128;
  static constexpr int NPART = (G == 16) ? 2 : 1;
  static constexpr int QPT = 16 / G;        // queries per thread
  static constexpr int QPW = 16 * QPT;      // queries per work-group
  const float* Q;
  const uint16_t* Kp;
  const uint16_t* Vp;
  const int32_t* bt;
  float* O;
  int seqQ, seqK, nQH, nKVH, qStart;
  float scaleLog2;

  void operator()(sycl::nd_item<2> ndi) const SYCL_ESIMD_KERNEL {
    const float attnScoreMul = scaleLog2;
    constexpr uint32_t slmSize = 2 * 64 * 128 * sizeof(fp16);
    constexpr uint32_t baseOffsetInc16[16] = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
    __ESIMD_NS::slm_init(slmSize);

    const int32_t lid = ndi.get_local_id(1);
    const int32_t hhq = lid;
    const int32_t hhv = lid & 0x3;
    const int32_t vvv = lid >> 2;
    const int32_t hhpref = lid & 0x1;
    const int32_t vvpref = lid >> 1;
    const int32_t h = ndi.get_group(0);
    const int32_t kvHeadIdx = ndi.get_group(1);
    const int32_t headIdx = kvHeadIdx * G;

    // HP: Q lives in the dst-row image and O accumulates in f32; the unused member shrinks to 16.
    simd<bf16, HP ? 16 : 16 * 128> bf16QState;
    simd<float, 16 * 32> tempBuffer;
    simd<float, 16 * 64> tempOutput;
    auto tempBufferAsFp16 = tempBuffer.template bit_cast_view<fp16>();
    auto tempBufferAsBf16 = tempBuffer.template bit_cast_view<bf16>();
    simd<fp16, HP ? 16 : 16 * 128> finalOutput = 0;
    simd<float, HP ? 16 * 128 : 16> finalOutputF = 0;
    simd<float, 16> fp32SoftMaxTemp = 0;
    simd<float, 16> fp32HistoricMaxTemp = FP32_MIN;
    simd<uint32_t, 16> baseOffsetInc16AsVector(baseOffsetInc16);

    // causal / length limit of this thread's query row (last attendable kv position)
    const int32_t thisQ = h * QPW + hhq * QPT;
    const bool validQ = thisQ < seqQ;
    int32_t lim = qStart + thisQ;
    if (lim > seqK - 1) lim = seqK - 1;
    if (!validQ) lim = -1;
    simd<int32_t, 16> limVec(lim);
    if constexpr (G == 8) {
      // lanes 8..15 carry the thread's second query (thisQ + 1)
      int32_t lim1 = qStart + thisQ + 1;
      if (lim1 > seqK - 1) lim1 = seqK - 1;
      if (thisQ + 1 >= seqQ) lim1 = -1;
      limVec.select<8, 1>(8) = lim1;
      // scalar `lim` stays the smaller (first-query) bound: it decides whether a block needs masking
    }
    int32_t maxQ = h * QPW + QPW - 1;
    if (maxQ > seqQ - 1) maxQ = seqQ - 1;
    int32_t kvSeqOutLoopCount = (qStart + maxQ) / 64 + 1;
    const int32_t totalBlocks = (seqK + 63) / 64;
    if (kvSeqOutLoopCount > totalBlocks) kvSeqOutLoopCount = totalBlocks;

    const uint32_t widthInByteQ = 128 * sizeof(float) - 1;
    const uint32_t widthInByteKV = nKVH * 128 * sizeof(fp16) - 1;
    const uint32_t heightQ = (uint32_t)nQH * (uint32_t)seqQ - 1;
    const uint32_t heightKv = 0x00FFFFFFu;  // pool rows unknown; only page rows named by block_table are touched

    uint32_t kCoordX = kvHeadIdx * 128;
    uint32_t vCoordX = kvHeadIdx * 128 + hhv * 32;
    uint32_t prefCoordX = (kvHeadIdx * 128 >> 1) + hhpref * 32;

    int32_t physK = bt[0];  // page of K block loopIdx
    int32_t physN = physK;

    __ESIMD_ENS::config_2d_mem_access<fp16, 16, 16, 1> payloadK(
      (fp16*)Kp, widthInByteKV, heightKv, widthInByteKV, kCoordX, (uint32_t)physK * 64);
    __ESIMD_ENS::config_2d_mem_access<fp16, 16, 16, 2> payloadV(
      (fp16*)Vp, widthInByteKV, heightKv, widthInByteKV, vCoordX, (uint32_t)physK * 64 + vvv * 16);
    __ESIMD_ENS::config_2d_mem_access<uint32_t, 16, 8, 1> payloadPrefK(
      (uint32_t*)Kp, widthInByteKV, heightKv, widthInByteKV, prefCoordX, (uint32_t)physK * 64 + vvpref * 8);

    unsigned int slmOffsetV = lid * 512 * sizeof(fp16);

    // initial prefetch of K block 0
    #pragma unroll
    for (int32_t kk = 0; kk < 2; kk++) {
      __ESIMD_ENS::lsc_prefetch_2d<uint32_t, 16, 8, 1, false, false,
        __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadPrefK);
      payloadPrefK.set_x(prefCoordX + 16 * kk + 16);
    }

    // Zero this thread's V rows at or past seq_k (tail of the last live page). Their softmax
    // weight is 0, but 0 * NaN/Inf in the P x V DPAS would poison the output (stale or
    // uninitialised pool rows). VNNI layout of the 16x32 chunk: [arr 2][row pair 8][col 16][2].
    auto zeroTailV = [&](auto&& v, int32_t blk) SYCL_ESIMD_FUNCTION __attribute__((always_inline)) {
      const int32_t rowsValid = seqK - (blk * 64 + vvv * 16);
      if (rowsValid < 16) {
        simd<int32_t, 32> par = simd<int32_t, 32>(0, 1) & 1;
        #pragma unroll
        for (int a = 0; a < 2; a++) {
          #pragma unroll
          for (int p = 0; p < 8; p++) {
            simd<int32_t, 32> row = par + 2 * p;
            v.template select<32, 1>(a * 256 + p * 32).merge(fp16(0.0f), row >= rowsValid);
          }
        }
      }
    };

    // first V block (bf16 bits) -> fp16
    tempBufferAsFp16.select<512, 1>(0) =
      __ESIMD_ENS::lsc_load_2d<fp16, 16, 16, 2, false, true,
      __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadV);
    #pragma unroll
    for (int ci = 0; ci < 32; ci++) {
      simd<float, 16> cvt = tempBufferAsBf16.select<16, 1>(16 * ci);
      tempBufferAsFp16.select<16, 1>(16 * ci) = cvt;
    }
    zeroTailV(tempBufferAsFp16.select<512, 1>(0), 0);

    // HP Q image, staged in this thread's own dst rows starting at [thisQ][headIdx][0] (f32 rows of 512 B), per nn
    // (16 d), each part the VNNI B image of the !HP bf16QState slice (128 u32 = 512 B):
    //   G=16: [hi 128 u32][lo 128 u32] per nn, 16 nn = 8 KB (the thread's 16 head rows of its single query).
    //   G=8 (f32-acc): a single bf16 image, [128 u32] per nn, 8 nn = 1024 u32 = 4 KB (inside the 8 head rows
    //   of its first query; the 8 rows are 4 KB).
    // Alignment: qImg is a multiple of 512 B from dst (G=8: 4 KB per query-row of 8 heads * 512 B), the reloads
    // use alignment<256> and the G=8 stores alignment<64>, so dst must be 256 B aligned (checked by the host
    // entry for G=8; G=16 reloads rely on the same dst alignment of the engine's allocations).
    // Only touched when validQ (rows past seq_q do not exist in dst).
    uint32_t* qImg = (uint32_t*)(O + ((size_t)thisQ * (size_t)nQH + (size_t)headIdx) * 128);
    // G=8 reload base (see QK loop). Invalid rows (thisQ >= seq_q) read a discarded slice from a READ-ONLY address, never
    // from dst (a valid thread writes those rows: Q image, then output): the first 256 B boundary inside this session's
    // K page 0 (page = 64 rows * nKVH * 256 B >= 16 KB; the slice read is 8 nn * 512 B = 4 KB, so +255 B stays inside the
    // page). Its K was written before this launch; this kernel only writes dst.
    const uint32_t* qImgRd = validQ ? (const uint32_t*)qImg
        : (const uint32_t*)(((uintptr_t)(Kp + (size_t)bt[0] * 64 * (size_t)nKVH * 128) + 255) & ~(uintptr_t)255);

    // Q: f32 [q][head][128] -> bf16 VNNI B operand images (16 (query, head) rows as lanes)
    if constexpr (G == 8) {
      auto qB32 = bf16QState.template bit_cast_view<uint32_t>();
      __ESIMD_ENS::config_2d_mem_access<uint32_t, 8, 8, 1> payloadQa(
        (uint32_t*)Q, widthInByteQ, heightQ, widthInByteQ, 0u, (uint32_t)thisQ * (uint32_t)nQH + headIdx);
      __ESIMD_ENS::config_2d_mem_access<uint32_t, 8, 8, 1> payloadQb(
        (uint32_t*)Q, widthInByteQ, heightQ, widthInByteQ, 0u, (uint32_t)(thisQ + 1) * (uint32_t)nQH + headIdx);
      if (!HP || validQ) {
      #pragma unroll
      for (int32_t kk = 0; kk < 16; kk++) {
        simd<uint32_t, 64> rawA =
          __ESIMD_ENS::lsc_load_2d<uint32_t, 8, 8, 1, true, false,
          __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadQa);
        simd<uint32_t, 64> rawB =
          __ESIMD_ENS::lsc_load_2d<uint32_t, 8, 8, 1, true, false,
          __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadQb);
        payloadQa.set_x(8 * (kk + 1));
        payloadQb.set_x(8 * (kk + 1));
        // transposed blocks are [col 8][row 8]; lanes 0..7 = query 0 heads, lanes 8..15 = query 1 heads
        #pragma unroll
        for (int p2 = 0; p2 < 4; p2++) {
          simd<float, 16> x0, x1;
          x0.template select<8, 1>(0) = rawA.template select<8, 1>(16 * p2).template bit_cast_view<float>();
          x0.template select<8, 1>(8) = rawB.template select<8, 1>(16 * p2).template bit_cast_view<float>();
          x1.template select<8, 1>(0) = rawA.template select<8, 1>(16 * p2 + 8).template bit_cast_view<float>();
          x1.template select<8, 1>(8) = rawB.template select<8, 1>(16 * p2 + 8).template bit_cast_view<float>();
          simd<bf16, 32> pk;
          pk.template select<16, 2>(0) = simd<bf16, 16>(x0);
          pk.template select<16, 2>(1) = simd<bf16, 16>(x1);
          if constexpr (!HP) {
            qB32.template select<16, 1>(128 * (kk >> 1) + 16 * ((kk & 1) * 4 + p2)) =
              pk.template bit_cast_view<uint32_t>();
          } else {
            // single bf16 Q image: per nn [128 u32]; this p2 slice is 16 u32 at (kk&1)*64 + 16*p2
            __ESIMD_NS::block_store<uint32_t, 16>(
              qImg + (kk >> 1) * 128 + (kk & 1) * 64 + 16 * p2, pk.template bit_cast_view<uint32_t>(),
              __ESIMD_NS::properties{__ESIMD_NS::alignment<64>});
          }
        }
      }
      if constexpr (HP) {
        __ESIMD_NS::fence<__ESIMD_NS::memory_kind::global, __ESIMD_NS::fence_flush_op::none,
                          __ESIMD_NS::fence_scope::group>();
      }
      }
    } else
    if (!HP || validQ) {
      auto qB32 = bf16QState.template bit_cast_view<uint32_t>();
      __ESIMD_ENS::config_2d_mem_access<uint32_t, 8, 16, 1> payloadQ(
        (uint32_t*)Q, widthInByteQ, heightQ, widthInByteQ, 0u, (uint32_t)thisQ * (uint32_t)nQH + headIdx);
      #pragma unroll
      for (int32_t kk = 0; kk < 16; kk++) {
        simd<uint32_t, 128> raw =
          __ESIMD_ENS::lsc_load_2d<uint32_t, 8, 16, 1, true, false,
          __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadQ);
        payloadQ.set_x(8 * (kk + 1));
        simd<float, 128> t = raw.template bit_cast_view<float>();
        if constexpr (!HP) {
          #pragma unroll
          for (int p2 = 0; p2 < 4; p2++) {
            simd<bf16, 32> pk;
            pk.template select<16, 2>(0) = simd<bf16, 16>(t.template select<16, 1>(32 * p2));
            pk.template select<16, 2>(1) = simd<bf16, 16>(t.template select<16, 1>(32 * p2 + 16));
            qB32.template select<16, 1>(128 * (kk >> 1) + 16 * ((kk & 1) * 4 + p2)) =
              pk.template bit_cast_view<uint32_t>();
          }
        } else {
          simd<uint32_t, 64> hiW, loW;
          #pragma unroll
          for (int p2 = 0; p2 < 4; p2++) {
            simd<float, 16> a = t.template select<16, 1>(32 * p2);
            simd<float, 16> b = t.template select<16, 1>(32 * p2 + 16);
            simd<bf16, 16> ah = a;
            simd<bf16, 16> bh = b;
            simd<float, 16> ar = a - simd<float, 16>(ah);
            simd<float, 16> br = b - simd<float, 16>(bh);
            simd<bf16, 32> pk, pl;
            pk.template select<16, 2>(0) = ah;
            pk.template select<16, 2>(1) = bh;
            pl.template select<16, 2>(0) = simd<bf16, 16>(ar);
            pl.template select<16, 2>(1) = simd<bf16, 16>(br);
            hiW.template select<16, 1>(16 * p2) = pk.template bit_cast_view<uint32_t>();
            loW.template select<16, 1>(16 * p2) = pl.template bit_cast_view<uint32_t>();
          }
          const uint32_t off = (uint32_t)(kk >> 1) * 256 + (uint32_t)(kk & 1) * 64;
          __ESIMD_NS::block_store<uint32_t, 64>(qImg + off, hiW,
            __ESIMD_NS::properties{__ESIMD_NS::alignment<256>});
          __ESIMD_NS::block_store<uint32_t, 64>(qImg + off + 128, loW,
            __ESIMD_NS::properties{__ESIMD_NS::alignment<256>});
        }
      }
      // HP: own image stores must be visible to this thread's own image loads below.
      if constexpr (HP) {
        __ESIMD_NS::fence<__ESIMD_NS::memory_kind::global, __ESIMD_NS::fence_flush_op::none,
                          __ESIMD_NS::fence_scope::group>();
      }
    }

    // store first V to SLM
    {
      simd<uint32_t, 32> simdSlmOffsetsV;
      simdSlmOffsetsV.select<16, 1>(0) = baseOffsetInc16AsVector;
      simdSlmOffsetsV.select<16, 1>(16) = baseOffsetInc16AsVector + 16;
      simdSlmOffsetsV.select<32, 1>(0) = simdSlmOffsetsV.select<32, 1>(0) * 16 * sizeof(fp16) + slmOffsetV;
      #pragma unroll
      for (int kk = 0; kk < 2; kk++) {
        __ESIMD_ENS::lsc_slm_scatter<uint32_t, 8, __ESIMD_ENS::lsc_data_size::u32, 16>(
          simdSlmOffsetsV.select<16, 1>(16 * kk),
          tempBufferAsFp16.template bit_cast_view<uint32_t>().select<128, 1>(128 * kk));
      }
    }

    // One KV block iteration. NotLast=false is the peeled final iteration (no next-block
    // V load / convert / SLM scatter / K prefetch / block-table hop).
    auto body = [&](auto notLastTag, int32_t loopIdx) SYCL_ESIMD_FUNCTION __attribute__((always_inline)) {
      constexpr bool notLast = decltype(notLastTag)::value;
      uint32_t slmPingpongLoad = (loopIdx & 0x1) * 64 * 128 * sizeof(fp16);
      uint32_t slmPingpongStore = ((loopIdx + 1) & 0x1) * 64 * 128 * sizeof(fp16);
      auto tempQkAsFp16 = tempOutput.template bit_cast_view<fp16>();
      simd<fp16, 512> fp16VState;
      simd<fp16, 32> compensationTemp;
      simd<float, 16> compF;  // HP: f32 compensation (the tempBuffer copy is overwritten by the P pack)
      tempOutput = 0;

      if constexpr (notLast) physN = bt[loopIdx + 1];
      const int32_t kvBlockStart = loopIdx * 64;

      // ===== Q @ K^T (bf16 DPAS) =====
      #pragma unroll
      for (int32_t nn = 0; nn < 8; nn++) {
        payloadK.set_x(kCoordX + 16 * nn);
        if constexpr (HP && G == 8) {
          // G=8 f32-acc: K is loaded and consumed per 16-key chunk (8 GRF in flight instead of a 32 GRF tile) and the
          // Q slice is a plain reload from the staged dst image. The 192 GRF of S/O accumulators leave ~64 GRF; with
          // the whole-tile order the finalizer hoisted the next nn's K+Q loads (32+8 GRF) and spilled them
          // (1536 B); this order needs no spill. Each S tile still accumulates over nn in the same order (bit-identical
          // results). Invalid rows (thisQ >= seq_q) read their read-only qImgRd slice (K page 0, see qImgRd) instead of
          // branching (a branch or a predicated load measured +6% at seq_q 17): their lim is -1, so every score is
          // overwritten by the mask below and the stored output skips them.
          simd<uint32_t, 128> qPart;
          qPart.template select<64, 1>(0) = __ESIMD_NS::block_load<uint32_t, 64>(
            qImgRd + nn * QSTRIDE, __ESIMD_NS::properties{__ESIMD_NS::alignment<256>});
          qPart.template select<64, 1>(64) = __ESIMD_NS::block_load<uint32_t, 64>(
            qImgRd + nn * QSTRIDE + 64, __ESIMD_NS::properties{__ESIMD_NS::alignment<256>});
          auto qB = qPart.template bit_cast_view<bf16>();
          #pragma unroll
          for (int32_t l = 0; l < 4; l++) {
            payloadK.set_y((uint32_t)physK * 64 + 16 * l);
            tempBufferAsFp16.select<256, 1>(256 * l) =
              __ESIMD_ENS::lsc_load_2d<fp16, 16, 16, 1, false, false,
              __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadK);
            #pragma unroll
            for (int32_t kk = 2 * l; kk < 2 * l + 2; kk++) {
              auto ccTile = tempOutput.select<128, 1>(128 * kk);
              auto bbTile = tempBufferAsBf16.select<128, 1>(128 * kk);
              ccTile = dpas<8, 8, float, float, bf16, bf16>(
                simd<float, 128>(ccTile.data()),
                simd<bf16, 256>(qB.data()),
                simd<bf16, 128>(bbTile.data()));
            }
          }
          continue;
        }
        #pragma unroll
        for (int32_t l = 0; l < 4; l++) {
          payloadK.set_y((uint32_t)physK * 64 + 16 * l);
          tempBufferAsFp16.select<256, 1>(256 * l) =
            __ESIMD_ENS::lsc_load_2d<fp16, 16, 16, 1, false, false,
            __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadK);
        }
        if constexpr (!HP) {
          #pragma unroll
          for (int32_t kk = 0; kk < 8; kk++) {
            auto ccTile = tempOutput.select<128, 1>(128 * kk);
            auto aaTile = bf16QState.template select<256, 1>(256 * nn);
            auto bbTile = tempBufferAsBf16.select<128, 1>(128 * kk);
            ccTile = dpas<8, 8, float, float, bf16, bf16>(
              simd<float, 128>(ccTile.data()),
              simd<bf16, 256>(aaTile.data()),
              simd<bf16, 128>(bbTile.data()));
          }
        } else {
          // Q hi then Q lo over the same K tiles (f32 accumulate); invalid rows use Q = 0.
          #pragma unroll
          for (int32_t part = 0; part < NPART; part++) {
            simd<uint32_t, 128> qPart = 0;
            if (validQ) {
              qPart.template select<64, 1>(0) = __ESIMD_NS::block_load<uint32_t, 64>(
                qImg + nn * QSTRIDE + part * 128, __ESIMD_NS::properties{__ESIMD_NS::alignment<256>});
              qPart.template select<64, 1>(64) = __ESIMD_NS::block_load<uint32_t, 64>(
                qImg + nn * QSTRIDE + part * 128 + 64, __ESIMD_NS::properties{__ESIMD_NS::alignment<256>});
            }
            auto qB = qPart.template bit_cast_view<bf16>();
            #pragma unroll
            for (int32_t kk = 0; kk < 8; kk++) {
              auto ccTile = tempOutput.select<128, 1>(128 * kk);
              auto bbTile = tempBufferAsBf16.select<128, 1>(128 * kk);
              ccTile = dpas<8, 8, float, float, bf16, bf16>(
                simd<float, 128>(ccTile.data()),
                simd<bf16, 256>(qB.data()),
                simd<bf16, 128>(bbTile.data()));
            }
          }
        }
      }

      // causal / seq_k mask (only for blocks that can contain masked positions)
      if (kvBlockStart + 63 > lim) {
        simd<int32_t, 16> limv = limVec;
        #pragma unroll
        for (int kk = 0; kk < 8; kk++) {
          #pragma unroll
          for (int m = 0; m < 8; m++) {
            simd<int32_t, 16> kvv(kvBlockStart + kk * 8 + m);
            tempOutput.select<16, 1>(kk * 128 + m * 16).merge(FP32_MIN, kvv > limv);
          }
        }
      }

      // ===== V load for next block (raw bf16 bits; converted later, inside the SxV DPAS) =====
      if constexpr (notLast) {
        payloadV.set_y((uint32_t)physN * 64 + vvv * 16);
        fp16VState =
          __ESIMD_ENS::lsc_load_2d<fp16, 16, 16, 2, false, true,
          __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadV);
      }

      // ===== Softmax =====
      {
        auto fp32CurrentMaxTemp = tempBuffer.select<16, 1>(0);
        auto fp32SoftMaxCompensation = tempBuffer.select<16, 1>(16);
        auto fp32Exp2Temp = tempBuffer.select<16, 1>(32);
        simd<float, 8 * 16> ttemp;
        fp32CurrentMaxTemp = fp32HistoricMaxTemp;

        #pragma unroll
        for (int kk = 0; kk < 4; kk++) {
          ttemp.select<32, 1>(32 * kk) = __ESIMD_NS::max<float, 32, float>(
            tempOutput.select<32, 1>(64 * kk),
            tempOutput.select<32, 1>(64 * kk + 32));
        }
        #pragma unroll
        for (int kkk = 0; kkk < 6; ++kkk) {
          #pragma unroll
          for (int kk = 0; kk < 4; kk++) {
            ttemp.select<32, 1>(32 * kk) =
              __ESIMD_NS::max<float, 32, float>(
                ttemp.select<32, 1>(32 * kk),
                tempOutput.select<32, 1>((4 * kkk + kk) * 32 + 16 * 16));
          }
        }
        ttemp.select<64, 1>(0) = __ESIMD_NS::max<float, 64, float>(ttemp.select<64, 1>(0), ttemp.select<64, 1>(64));
        ttemp.select<32, 1>(0) = __ESIMD_NS::max<float, 32, float>(ttemp.select<32, 1>(0), ttemp.select<32, 1>(32));
        ttemp.select<16, 1>(0) = __ESIMD_NS::max<float, 16, float>(ttemp.select<16, 1>(0), ttemp.select<16, 1>(16));
        fp32CurrentMaxTemp.merge(
          ttemp.select<16, 1>(0),
          ttemp.select<16, 1>(0) > fp32CurrentMaxTemp);

        fp32Exp2Temp.select<16, 1>(0) = fp32CurrentMaxTemp.select<16, 1>(0) * attnScoreMul;

        #pragma unroll
        for (int k = 0; k < 8; k++) {
          #pragma unroll
          for (int kk = 0; kk < 2; kk++) {
            ttemp.select<16, 1>(16 * kk) = tempOutput.select<16, 1>(128 * k + 32 * kk) * attnScoreMul - fp32Exp2Temp.select<16, 1>(0);
            ttemp.select<16, 1>(16 * kk + 32) = tempOutput.select<16, 1>(128 * k + 32 * kk + 16) * attnScoreMul - fp32Exp2Temp.select<16, 1>(0);
          }
          #pragma unroll
          for (int kk = 0; kk < 2; kk++) {
            ttemp.select<16, 1>(16 * kk + 64) = tempOutput.select<16, 1>(128 * k + 64 + 32 * kk) * attnScoreMul - fp32Exp2Temp.select<16, 1>(0);
            ttemp.select<16, 1>(16 * kk + 64 + 32) = tempOutput.select<16, 1>(128 * k + 64 + 32 * kk + 16) * attnScoreMul - fp32Exp2Temp.select<16, 1>(0);
          }
          #pragma unroll
          for (int kk = 0; kk < 8; kk++) {
            tempOutput.select<16, 1>(128 * k + 16 * kk) = __ESIMD_NS::exp2<float, 16, float>(ttemp.select<16, 1>(16 * kk));
          }
        }

        fp32SoftMaxCompensation = fp32HistoricMaxTemp * attnScoreMul - fp32Exp2Temp.select<16, 1>(0);
        fp32SoftMaxCompensation = __ESIMD_NS::exp2<float, 16, float>(fp32SoftMaxCompensation);
        fp32SoftMaxTemp.select<16, 1>(0) = fp32SoftMaxTemp.select<16, 1>(0) * fp32SoftMaxCompensation.select<16, 1>(0);

        // EARLY fp32 -> fp16 convert of the compensation (latency hidden by the sum reduction below)
        if constexpr (!HP) {
          compensationTemp.select<16, 1>(0) = fp32SoftMaxCompensation;
          compensationTemp.select<16, 1>(16) = fp32SoftMaxCompensation;
        } else {
          compF = fp32SoftMaxCompensation;
        }

        #pragma unroll
        for (int kk = 0; kk < 4; kk++) {
          ttemp.select<32, 1>(32 * kk) = tempOutput.select<32, 1>(64 * kk) + tempOutput.select<32, 1>(64 * kk + 32);
        }
        #pragma unroll
        for (int kkk = 0; kkk < 6; ++kkk) {
          #pragma unroll
          for (int kk = 0; kk < 4; kk++) {
            ttemp.select<32, 1>(32 * kk) = ttemp.select<32, 1>(32 * kk) + tempOutput.select<32, 1>((4 * kkk + kk) * 32 + 16 * 16);
          }
        }
        ttemp.select<64, 1>(0) = ttemp.select<64, 1>(0) + ttemp.select<64, 1>(64);
        ttemp.select<32, 1>(0) = ttemp.select<32, 1>(0) + ttemp.select<32, 1>(32);
        ttemp.select<16, 1>(0) = ttemp.select<16, 1>(0) + ttemp.select<16, 1>(16);
        fp32SoftMaxTemp.select<16, 1>(0) = fp32SoftMaxTemp.select<16, 1>(0) + ttemp.select<16, 1>(0);
        fp32HistoricMaxTemp = fp32CurrentMaxTemp;

        // pack softmax weights fp32 -> fp16 VNNI
        #pragma unroll
        for (int k = 0; k < 4; k++) {
          #pragma unroll
          for (int kk = 0; kk < 2; kk++) {
            tempBufferAsFp16.select<32, 2>(128 * k + 64 * kk) = tempOutput.select<32, 1>(128 * k + 64 * kk);
          }
          #pragma unroll
          for (int kk = 0; kk < 2; kk++) {
            tempBufferAsFp16.select<32, 2>(128 * k + 64 * kk + 1) = tempOutput.select<32, 1>(128 * k + 64 * kk + 32);
          }
        }
        #pragma unroll
        for (int k = 0; k < 4; k++) {
          #pragma unroll
          for (int kk = 0; kk < 2; kk++) {
            tempQkAsFp16.select<32, 2>(128 * k + 64 * kk) = tempOutput.select<32, 1>(128 * k + 512 + 64 * kk);
          }
          #pragma unroll
          for (int kk = 0; kk < 2; kk++) {
            tempQkAsFp16.select<32, 2>(128 * k + 64 * kk + 1) = tempOutput.select<32, 1>(128 * k + 512 + 64 * kk + 32);
          }
        }
      }

      // barrier BEFORE the compensation multiply: SLM loads issue right away, compensation ALU overlaps
      barrier();

      // ===== P x V (fp16 DPAS): output-half (l) outer, compensate half l just before its DPAS =====
      auto vAsBf16 = fp16VState.template bit_cast_view<bf16>();
      #pragma unroll
      for (int l = 0; l < 2; l++) {
        if constexpr (!HP) {
          #pragma unroll
          for (int kk = 0; kk < 32; kk++) {
            finalOutput.template select<32, 1>(1024 * l + 32 * kk) =
              finalOutput.template select<32, 1>(1024 * l + 32 * kk) * compensationTemp.select<32, 1>(0);
          }
        } else {
          #pragma unroll
          for (int kk = 0; kk < 64; kk++) {
            finalOutputF.template select<16, 1>(1024 * l + 16 * kk) =
              finalOutputF.template select<16, 1>(1024 * l + 16 * kk) * compF;
          }
        }
        #pragma unroll
        for (int half = 0; half < 2; half++) {
          #pragma unroll
          for (int nn = 0; nn < 2; nn++) {
            #pragma unroll
            for (int ll = 0; ll < 2; ll++) {
              tempQkAsFp16.select<512, 1>(1024 + 512 * ll) =
                slm_block_load<fp16, 512>(slmPingpongLoad +
                  16 * 128 * 2 * half * sizeof(fp16) +
                  16 * 128 * nn * sizeof(fp16) +
                  16 * 64 * l * sizeof(fp16) +
                  512 * ll * sizeof(fp16));
            }
            simd<fp16, 256> aaVal = (half == 0)
              ? simd<fp16, 256>(tempBufferAsFp16.select<256, 1>(256 * nn))
              : simd<fp16, 256>(tempQkAsFp16.select<256, 1>(256 * nn));
            #pragma unroll
            for (int ll = 0; ll < 8; ll++) {
              auto bbTile = tempQkAsFp16.select<128, 1>(1024 + 128 * ll);
              if constexpr (!HP) {
                auto ccTile = finalOutput.template select<128, 1>(1024 * l + 128 * ll);
                ccTile = dpas<8, 8, fp16, fp16, fp16, fp16>(
                  simd<fp16, 128>(ccTile.data()),
                  aaVal,
                  simd<fp16, 128>(bbTile.data()));
              } else {
                auto ccTile = finalOutputF.template select<128, 1>(1024 * l + 128 * ll);
                ccTile = dpas<8, 8, float, float, fp16, fp16>(
                  simd<float, 128>(ccTile.data()),
                  aaVal,
                  simd<fp16, 128>(bbTile.data()));
              }
              if constexpr (notLast) {
                if (l == 0) {
                  // V bf16 -> fp16: one 16-element chunk per DPAS (XVE works under XMX)
                  const int ci = (half * 2 + nn) * 8 + ll;
                  simd<float, 16> cvt = vAsBf16.select<16, 1>(16 * ci);
                  fp16VState.select<16, 1>(16 * ci) = cvt;
                }
              }
            }
          }
        }
      }

      if constexpr (notLast) {
        // stage next V block (already fp16) in SLM
        zeroTailV(fp16VState, loopIdx + 1);
        simd<uint32_t, 32> simdSlmOffsetsV;
        simdSlmOffsetsV.select<16, 1>(0) = baseOffsetInc16AsVector;
        simdSlmOffsetsV.select<16, 1>(16) = baseOffsetInc16AsVector + 16;
        simdSlmOffsetsV.select<32, 1>(0) = simdSlmOffsetsV.select<32, 1>(0) * 16 * sizeof(fp16) + slmOffsetV + slmPingpongStore;
        #pragma unroll
        for (int kk = 0; kk < 2; kk++) {
          __ESIMD_ENS::lsc_slm_scatter<uint32_t, 8, __ESIMD_ENS::lsc_data_size::u32, 16>(
            simdSlmOffsetsV.select<16, 1>(16 * kk),
            fp16VState.template bit_cast_view<uint32_t>().select<128, 1>(128 * kk));
        }
        // prefetch K of next block
        payloadPrefK.set_y((uint32_t)physN * 64 + vvpref * 8);
        #pragma unroll
        for (int32_t kk = 0; kk < 2; kk++) {
          payloadPrefK.set_x(prefCoordX + 16 * kk);
          __ESIMD_ENS::lsc_prefetch_2d<uint32_t, 16, 8, 1, false, false,
            __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadPrefK);
        }
        physK = physN;
      }
    };

    for (int32_t loopIdx = 0; loopIdx + 1 < kvSeqOutLoopCount; loopIdx++) {
      body(std::true_type{}, loopIdx);
    }
    body(std::false_type{}, kvSeqOutLoopCount - 1);

    // ===== epilogue: O^T[d][head] (fp16) * 1/sum -> f32 out[q][head][d] =====
    if (validQ) {
      simd<float, 16> inv = 1.0f / fp32SoftMaxTemp;
      float* outBase = O + (size_t)thisQ * nQH * 128;
      simd<uint32_t, 16> simdOffsets = (baseOffsetInc16AsVector + (uint32_t)headIdx) * 128 * sizeof(float);
      simd_mask<16> storeMask = 1;
      if constexpr (G == 8) {
        // lane = qi * 8 + head: second query's rows are nQH rows further on; mask it off past seq_q
        simdOffsets = ((baseOffsetInc16AsVector >> 3) * (uint32_t)nQH + (baseOffsetInc16AsVector & 7u) + (uint32_t)headIdx) *
                      128 * sizeof(float);
        storeMask = (baseOffsetInc16AsVector < 8u) | (thisQ + 1 < seqQ);
      }
      #pragma unroll
      for (int kk = 0; kk < 16; kk++) {
        simd<float, 128> t;
        if constexpr (!HP) t = finalOutput.template select<128, 1>(128 * kk);
        else t = finalOutputF.template select<128, 1>(128 * kk);
        #pragma unroll
        for (int j = 0; j < 8; j++) {
          t.select<16, 1>(16 * j) = t.select<16, 1>(16 * j) * inv;
        }
        __ESIMD_ENS::lsc_scatter<uint32_t, 8, __ESIMD_ENS::lsc_data_size::u32,
          __ESIMD_ENS::cache_hint::write_back, __ESIMD_ENS::cache_hint::write_back, 16, uint32_t>(
          (uint32_t*)outBase, simdOffsets, t.template bit_cast_view<uint32_t>(), storeMask);
        simdOffsets += 8 * sizeof(float);
      }
    }
  }
};

}  // namespace

template <bool HP, int G>
static int launch_paged_hd128(
    const float* q, float* dst, int seq_q, int seq_k, int n_q_heads, int n_kv_heads, int head_dim,
    float scale, int q_start_pos, const uint16_t* kv_pool_k, const uint16_t* kv_pool_v,
    const int32_t* block_table, int page_size)
{
  if (head_dim != 128 || page_size != 64) return -1;
  if (n_kv_heads <= 0 || n_q_heads != G * n_kv_heads) return -1;
  if (kv_pool_k == nullptr || kv_pool_v == nullptr || block_table == nullptr) return -1;
  if (HP && (q == nullptr || dst == nullptr || (const void*)q == (const void*)dst)) return -1;  // HP: dst rows hold the Q image
  // G=8 stages/reloads its Q image with alignment<256>/<64> block accesses at 512 B multiples from dst.
  if constexpr (G == 8) { if (((uintptr_t)dst & 255) != 0) return -1; }
  if (seq_q <= 0) return 0;
  if (seq_k <= 0 || q_start_pos < 0) return -1;
  try {
    sycl::queue* qp = get_queue();
    if (!qp) return -1;
    auto& queue = *qp;
    constexpr int QPW = 16 * (16 / G);
    const int groupH = (seq_q + QPW - 1) / QPW;
    sycl::nd_range<2> ndr({(size_t)groupH, (size_t)n_kv_heads * 16}, {1, 16});
    PfAttnPagedFunctor<HP, G> fn{q, kv_pool_k, kv_pool_v, block_table, dst,
                              seq_q, seq_k, n_q_heads, n_kv_heads, q_start_pos,
                              scale * 1.4426950408889634f};
    queue.submit([&](sycl::handler& cgh) { cgh.parallel_for(ndr, fn); });
    return 0;
  } catch (const sycl::exception& e) {
    std::fprintf(stderr, "[LAIATH] dpas bf16 attention error: %s\n", e.what());
    return -1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[LAIATH] dpas bf16 attention error: %s\n", e.what());
    return -2;
  } catch (...) {
    std::fprintf(stderr, "[LAIATH] dpas bf16 attention unknown foreign exception\n");
    return -3;
  }
}

extern "C" LAIATH_API
int laiath_gqa_attention_prefill_dpas_bf16_paged_hd128(
    const float*    q,
    float*          dst,
    int seq_q, int seq_k, int n_q_heads, int n_kv_heads, int head_dim,
    float scale, int q_start_pos,
    const uint16_t* kv_pool_k,
    const uint16_t* kv_pool_v,
    const int32_t*  block_table,
    int             page_size,
    int             fa_layer_rank)
{
  (void)fa_layer_rank;
  if (n_kv_heads > 0 && n_q_heads == 8 * n_kv_heads)
    return launch_paged_hd128<true, 8>(q, dst, seq_q, seq_k, n_q_heads, n_kv_heads, head_dim, scale,
                                        q_start_pos, kv_pool_k, kv_pool_v, block_table, page_size);
  return launch_paged_hd128<false, 16>(q, dst, seq_q, seq_k, n_q_heads, n_kv_heads, head_dim, scale,
                                       q_start_pos, kv_pool_k, kv_pool_v, block_table, page_size);
}

// High-precision variant (f32 P*V accumulator, bf16 hi+lo Q) for the WP-PF4A chunk-0 arm.
// Same shapes/contract as above, plus dst must not alias q. Returns -1 for any other shape.
extern "C" LAIATH_API
int laiath_gqa_attention_prefill_dpas_bf16_paged_hd128_hp(
    const float*    q,
    float*          dst,
    int seq_q, int seq_k, int n_q_heads, int n_kv_heads, int head_dim,
    float scale, int q_start_pos,
    const uint16_t* kv_pool_k,
    const uint16_t* kv_pool_v,
    const int32_t*  block_table,
    int             page_size,
    int             fa_layer_rank)
{
  (void)fa_layer_rank;
  return launch_paged_hd128<true, 16>(q, dst, seq_q, seq_k, n_q_heads, n_kv_heads, head_dim, scale,
                                  q_start_pos, kv_pool_k, kv_pool_v, block_table, page_size);
}
