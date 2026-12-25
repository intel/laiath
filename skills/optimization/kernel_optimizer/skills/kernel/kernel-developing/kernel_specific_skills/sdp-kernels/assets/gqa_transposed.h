// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// gqa_transposed.h — GQA prefill kernel, generalized from
// flash.attn.b.mha128.h's transposed thread shape: each thread handles
// 16 CONSECUTIVE QUERIES x 1 HEAD (not 1 query x 16 heads like the
// flash.attn.b.mha128.gqa.precomputed.h sample, which only works
// when headQ/headKv == 16). This shape works for ANY headQ/headKv ratio:
// the kv-head lookup is a single extra division (kvHeadIdx = qHeadIdx /
// groupSize), and the DPAS/tempOutput tile layout is IDENTICAL to the
// precomputed sample's (same kk/m loop structure) -- only the meaning of
// the 16 SIMD lanes changes (16 queries here vs 16 heads there), so the
// causal-masking code is identical, just fed per-query boundaries
// instead of per-head-but-same-query boundaries.
//
// Q layout:  [qlen, headQ, 128]  contiguous, fp16
// K/V layout:[kvlen, headKv, 128] contiguous, fp16 (NOT paged)
// normAlpha: [headQ, 128] fp32, expected all-ones (attn_scale is baked
//            into attnScoreMul below; kernel expects RAW Q, no host prescale)

template<bool IS_CAUSAL>
ESIMD_INLINE void flashAttnGQATransposed(
  uint8_t* qState,
  uint8_t* kState,
  uint8_t* vState,
  uint8_t* normAlpha,
  uint8_t* out,
  uint32_t activationLength,
  uint32_t kvSeqLen,
  uint32_t history_len,
  uint32_t headQ,
  uint32_t headKv,
  sycl::nd_item<2>& ndi) {
  constexpr float matMulQuantCoeff = 0.08838834764831844f; // 1/sqrt(128)
  constexpr float attnScoreMul = matMulQuantCoeff * sycl::ext::intel::esimd::detail::log2e;
  constexpr uint32_t slmSizeV = 2 * 64 * 128 * sizeof(fp16);
  constexpr uint32_t baseOffsetInc16[16] = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
  __ESIMD_NS::slm_init(slmSizeV);
  constexpr uint32_t slmOffsetBaseV = 0;

  int32_t localLinearId = ndi.get_local_id(0);
  int32_t hhq = localLinearId & 0xf;
  int32_t hhv = localLinearId & 0x3;
  int32_t vvv = localLinearId >> 2;
  int32_t hhpref = localLinearId & 0x1;
  int32_t vvpref = localLinearId >> 1;
  int32_t h = ndi.get_group(1);   // query-block index (256 queries/workgroup)
  int32_t v = ndi.get_group(0);   // Q head index, 0..headQ-1

  int32_t groupSize = (int32_t)(headQ / headKv);
  int32_t qHeadIdx = v;
  int32_t kvHeadIdx = v / groupSize;

  simd<fp16, 16 * 128> fp16QState;
  simd<float, 16 * 32> tempBuffer;
  simd<float, 16 * 64> tempOutput;
  auto tempBufferAsFp16 = tempBuffer.template bit_cast_view<fp16>();
  auto ui32Temp = tempBuffer.template bit_cast_view<uint32_t>();
  simd<fp16, 16 * 128> finalOutput = 0;
  simd<float, 16> fp32SoftMaxTemp = 0;
  simd<float, 16> fp32HistoricMaxTemp = FP32_MIN;
  simd<uint32_t, 16> baseOffsetInc16AsVector(baseOffsetInc16);

  int32_t this_q_pos_base = h * 256 + hhq * 16;

  // Per-lane causal boundary: 16 DISTINCT consecutive queries (this thread's tile)
  simd<int32_t, 16> causal_boundaries;
  if constexpr (IS_CAUSAL) {
    #pragma unroll
    for (int i = 0; i < 16; i++) {
      int32_t qpos = this_q_pos_base + i;
      causal_boundaries[i] = (qpos < (int32_t)activationLength)
        ? (int32_t)(history_len + (uint32_t)qpos) : -1;
    }
  }

  // Workgroup-level early-exit shortcut (skip tiles fully beyond ALL 256 queries)
  int32_t kvSeqOutLoopCount;
  if constexpr (IS_CAUSAL) {
    int32_t max_q_in_workgroup = h * 256 + 255;
    max_q_in_workgroup = (max_q_in_workgroup < (int32_t)activationLength - 1)
      ? max_q_in_workgroup : ((int32_t)activationLength - 1);
    int32_t max_kv_pos_in_workgroup = (int32_t)history_len + max_q_in_workgroup;
    kvSeqOutLoopCount = (max_kv_pos_in_workgroup + 64) / 64;
    int32_t total_kv_blocks = ((int32_t)kvSeqLen + 63) / 64;
    kvSeqOutLoopCount = (kvSeqOutLoopCount < total_kv_blocks) ? kvSeqOutLoopCount : total_kv_blocks;
  } else {
    kvSeqOutLoopCount = ((int32_t)kvSeqLen + 63) / 64;
  }
  kvSeqOutLoopCount = kvSeqOutLoopCount - 1;  // main loop excludes the last (boundary) tile

  uint32_t widthInByteQ = headQ * 128 * sizeof(fp16) - 1;
  uint32_t widthInByteKV = headKv * 128 * sizeof(fp16) - 1;
  uint32_t heightQ = activationLength - 1;
  uint32_t heightKv = kvSeqLen - 1;

  uint32_t qCoordX = (uint32_t)qHeadIdx * 128 >> 1;
  uint32_t qCoordY = (uint32_t)(h * 256 + hhq * 16);
  uint32_t kCoordX = (uint32_t)kvHeadIdx * 128;
  uint32_t kCoordY = 0;
  uint32_t vCoordX = (uint32_t)kvHeadIdx * 128 + (uint32_t)hhv * 32;
  uint32_t vCoordY = (uint32_t)vvv * 16;
  uint32_t prefCoordX = ((uint32_t)kvHeadIdx * 128 >> 1) + (uint32_t)hhpref * 32;
  uint32_t prefCoordYK = (uint32_t)vvpref * 8;

  __ESIMD_ENS::config_2d_mem_access<fp16, 16, 16, 1> payloadK(
    (fp16*)kState, widthInByteKV, heightKv, widthInByteKV, kCoordX, kCoordY);
  __ESIMD_ENS::config_2d_mem_access<fp16, 16, 16, 2> payloadV(
    (fp16*)vState, widthInByteKV, heightKv, widthInByteKV, vCoordX, vCoordY);
  __ESIMD_ENS::config_2d_mem_access<uint32_t, 16, 8, 1> payloadPrefK(
    (uint32_t*)kState, widthInByteKV, heightKv, widthInByteKV, prefCoordX, prefCoordYK);

  unsigned int slmOffsetV = slmOffsetBaseV + localLinearId * 512 * sizeof(fp16);

  #pragma unroll
  for (int32_t kk = 0; kk < 2; kk++) {
    __ESIMD_ENS::lsc_prefetch_2d<uint32_t, 16, 8, 1, false, false,
      __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadPrefK);
    payloadPrefK.set_x(prefCoordX + 16 * kk);
  }
  prefCoordYK += 64;
  payloadPrefK.set_y(prefCoordYK);

  tempBufferAsFp16.select<512, 1>(0) =
    __ESIMD_ENS::lsc_load_2d<fp16, 16, 16, 2, false, true,
    __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadV);
  vCoordY += 64;
  payloadV.set_y(vCoordY);

  {
    __ESIMD_ENS::config_2d_mem_access<uint32_t, 8, 16, 1> payloadQ(
      (uint32_t*)qState, widthInByteQ, heightQ, widthInByteQ, qCoordX, qCoordY);
    #pragma unroll
    for (int32_t kk = 0; kk < 8; kk++) {
      fp16QState.template bit_cast_view<uint32_t>().select<128, 1>(128 * kk) =
        __ESIMD_ENS::lsc_load_2d<uint32_t, 8, 16, 1, true, false,
        __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadQ);
      qCoordX += 8;
      payloadQ.set_x(qCoordX);
    }
  }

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

  int loopIdx;
  for (loopIdx = 0; loopIdx < kvSeqOutLoopCount; loopIdx++) {
    uint32_t slmPingpongLoad = loopIdx & 0x1;
    uint32_t slmPingpongStore = (loopIdx + 1) & 0x1;
    slmPingpongLoad = slmPingpongLoad * 64 * 128 * sizeof(fp16);
    slmPingpongStore = slmPingpongStore * 64 * 128 * sizeof(fp16);
    auto tempQkAsFp16 = tempOutput.template bit_cast_view<fp16>();
    simd<fp16, 512> fp16VState;
    tempOutput = 0;

    int32_t kv_block_start = loopIdx * 64;

    {
      #pragma unroll
      for (int32_t nn = 0; nn < 8; nn++) {
        payloadK.set_x(kCoordX + 16 * nn);
        #pragma unroll
        for (int32_t l = 0; l < 4; l++) {
          payloadK.set_y(kCoordY + 16 * l);
          tempBufferAsFp16.select<256, 1>(256 * l) =
            __ESIMD_ENS::lsc_load_2d<fp16, 16, 16, 1, false, false,
            __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadK);
        }
        #pragma unroll
        for (int32_t kk = 0; kk < 8; kk++) {
          auto ccTile = tempOutput.select<128, 1>(128 * kk);
          auto aaTile = fp16QState.select<256, 1>(256 * nn);
          auto bbTile = tempBufferAsFp16.select<128, 1>(128 * kk);
          ccTile = dpas<8, 8, float, float, fp16, fp16>(
            simd<float, 128>(ccTile.data()),
            simd<fp16, 256>(aaTile.data()),
            simd<fp16, 128>(bbTile.data()));
        }
      }
      kCoordY += 64;
    }

    // Causal mask, applied every main-loop iteration (per-QUERY lane boundary).
    // Identical tile-address math to flash.attn.b.mha128.gqa.precomputed.h;
    // only the semantic meaning of the 16 lanes differs (queries here, heads there).
    if constexpr (IS_CAUSAL) {
      #pragma unroll
      for (int kk = 0; kk < 8; kk++) {
        #pragma unroll
        for (int m = 0; m < 8; m++) {
          int32_t kv_pos = kv_block_start + kk * 8 + m;
          int base_idx = kk * 128 + m * 16;
          simd<int, 16> v_kv_pos(kv_pos);
          auto mask = v_kv_pos > causal_boundaries;
          tempOutput.select<16, 1>(base_idx).merge(FP32_MIN, mask);
        }
      }
    }

    fp16VState =
      __ESIMD_ENS::lsc_load_2d<fp16, 16, 16, 2, false, true,
      __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadV);
    vCoordY += 64;
    payloadV.set_y(vCoordY);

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

      simd<fp16, 32> compensationTemp;
      compensationTemp.select<16, 1>(0) = fp32SoftMaxCompensation;
      compensationTemp.select<16, 1>(16) = fp32SoftMaxCompensation;
      #pragma unroll
      for (int kk = 0; kk < 64; kk++) {
        finalOutput.select<32, 1>(32 * kk) = finalOutput.select<32, 1>(32 * kk) * compensationTemp.select<32, 1>(0);
      }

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

    barrier();

    {
      #pragma unroll
      for (int nn = 0; nn < 2; nn++) {
        #pragma unroll
        for (int l = 0; l < 2; l++) {
          #pragma unroll
          for (int ll = 0; ll < 2; ll++) {
            tempQkAsFp16.select<512, 1>(1024 + 512 * ll) =
              slm_block_load<fp16, 512>(slmOffsetBaseV +
                slmPingpongLoad +
                16 * 128 * nn * sizeof(fp16) +
                16 * 64 * l * sizeof(fp16) +
                512 * ll * sizeof(fp16)
              );
          }
          #pragma unroll
          for (int ll = 0; ll < 8; ll++) {
            auto ccTile = finalOutput.select<128, 1>(1024 * l + 128 * ll);
            auto aaTile = tempBufferAsFp16.select<256, 1>(256 * nn);
            auto bbTile = tempQkAsFp16.select<128, 1>(1024 + 128 * ll);
            ccTile = dpas<8, 8, fp16, fp16, fp16, fp16>(
              simd<fp16, 128>(ccTile.data()),
              simd<fp16, 256>(aaTile.data()),
              simd<fp16, 128>(bbTile.data()));
          }
        }
      }
      #pragma unroll
      for (int nn = 0; nn < 2; nn++) {
        #pragma unroll
        for (int l = 0; l < 2; l++) {
          #pragma unroll
          for (int ll = 0; ll < 2; ll++) {
            tempQkAsFp16.select<512, 1>(1024 + 512 * ll) =
              slm_block_load<fp16, 512>(slmOffsetBaseV +
                slmPingpongLoad +
                16 * 128 * 2 * sizeof(fp16) +
                16 * 128 * nn * sizeof(fp16) +
                16 * 64 * l * sizeof(fp16) +
                512 * ll * sizeof(fp16)
              );
          }
          #pragma unroll
          for (int ll = 0; ll < 8; ll++) {
            auto ccTile = finalOutput.select<128, 1>(1024 * l + 128 * ll);
            auto aaTile = tempQkAsFp16.select<256, 1>(256 * nn);
            auto bbTile = tempQkAsFp16.select<128, 1>(1024 + 128 * ll);
            ccTile = dpas<8, 8, fp16, fp16, fp16, fp16>(
              simd<fp16, 128>(ccTile.data()),
              simd<fp16, 256>(aaTile.data()),
              simd<fp16, 128>(bbTile.data()));
          }
        }
      }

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
    }

    #pragma unroll
    for (int32_t kk = 0; kk < 2; kk++) {
      __ESIMD_ENS::lsc_prefetch_2d<uint32_t, 16, 8, 1, false, false,
        __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadPrefK);
      payloadPrefK.set_x(prefCoordX + 16 * kk);
    }
    prefCoordYK += 64;
    payloadPrefK.set_y(prefCoordYK);
  }

  // ===== LAST LOOP — boundary (kvSeqLen) + causal =====
  {
    uint32_t slmPingpongLoad = (loopIdx) & 0x1;
    slmPingpongLoad = slmPingpongLoad * 64 * 128 * sizeof(fp16);
    auto tempQkAsFp16 = tempOutput.template bit_cast_view<fp16>();
    tempOutput = 0;

    int32_t kv_block_start = loopIdx * 64;

    {
      #pragma unroll
      for (int32_t nn = 0; nn < 8; nn++) {
        payloadK.set_x(kCoordX + 16 * nn);
        #pragma unroll
        for (int32_t l = 0; l < 4; l++) {
          payloadK.set_y(kCoordY + 16 * l);
          tempBufferAsFp16.select<256, 1>(256 * l) =
            __ESIMD_ENS::lsc_load_2d<fp16, 16, 16, 1, false, false,
            __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(payloadK);
        }
        #pragma unroll
        for (int32_t kk = 0; kk < 8; kk++) {
          auto ccTile = tempOutput.select<128, 1>(128 * kk);
          auto aaTile = fp16QState.select<256, 1>(256 * nn);
          auto bbTile = tempBufferAsFp16.select<128, 1>(128 * kk);
          ccTile = dpas<8, 8, float, float, fp16, fp16>(
            simd<float, 128>(ccTile.data()),
            simd<fp16, 256>(aaTile.data()),
            simd<fp16, 128>(bbTile.data()));
        }
      }
    }

    {
      auto fp32CurrentMaxTemp = tempBuffer.select<16, 1>(0);
      auto fp32SoftMaxCompensation = tempBuffer.select<16, 1>(16);
      auto fp32Exp2Temp = tempBuffer.select<16, 1>(32);
      auto softmaxPositions = ui32Temp.select<16, 1>(48);
      simd<float, 8 * 16> ttemp;

      // kvSeqLen boundary mask
      softmaxPositions.select<16, 1>(0) = baseOffsetInc16AsVector + loopIdx * 64;
      #pragma unroll
      for (int k = 0; k < 4; k++) {
        #pragma unroll
        for (int kk = 0; kk < 16; kk++) {
          tempOutput.select<16, 1>(256 * k + 16 * kk).merge(FP32_MIN, softmaxPositions.select<16, 0>(kk) >= kvSeqLen);
        }
        softmaxPositions.select<16, 1>(0) = softmaxPositions.select<16, 1>(0) + 16;
      }

      // Causal mask (per-query lane boundary), same tile-address math as the main loop
      if constexpr (IS_CAUSAL) {
        #pragma unroll
        for (int kk = 0; kk < 8; kk++) {
          #pragma unroll
          for (int m = 0; m < 8; m++) {
            int32_t kv_pos = kv_block_start + kk * 8 + m;
            int base_idx = kk * 128 + m * 16;
            #pragma unroll
            for (int q_idx = 0; q_idx < 16; q_idx++) {
              tempOutput[base_idx + q_idx].merge(FP32_MIN, kv_pos > causal_boundaries[q_idx]);
            }
          }
        }
      }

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

      if (loopIdx != 0) {
        fp32SoftMaxTemp.select<16, 1>(0) = fp32SoftMaxTemp.select<16, 1>(0) * fp32SoftMaxCompensation.select<16, 1>(0);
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

      if (loopIdx != 0) {
        simd<fp16, 32> compensationTemp;
        compensationTemp.select<16, 1>(0) = fp32SoftMaxCompensation;
        compensationTemp.select<16, 1>(16) = fp32SoftMaxCompensation;
        #pragma unroll
        for (int kk = 0; kk < 64; kk++) {
          finalOutput.select<32, 1>(32 * kk) = finalOutput.select<32, 1>(32 * kk) * compensationTemp.select<32, 1>(0);
        }
      }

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

    barrier();

    {
      #pragma unroll
      for (int nn = 0; nn < 2; nn++) {
        #pragma unroll
        for (int l = 0; l < 2; l++) {
          #pragma unroll
          for (int ll = 0; ll < 2; ll++) {
            tempQkAsFp16.select<512, 1>(1024 + 512 * ll) =
              slm_block_load<fp16, 512>(slmOffsetBaseV +
                slmPingpongLoad +
                16 * 128 * nn * sizeof(fp16) +
                16 * 64 * l * sizeof(fp16) +
                512 * ll * sizeof(fp16)
              );
          }
          #pragma unroll
          for (int ll = 0; ll < 8; ll++) {
            auto ccTile = finalOutput.select<128, 1>(1024 * l + 128 * ll);
            auto aaTile = tempBufferAsFp16.select<256, 1>(256 * nn);
            auto bbTile = tempQkAsFp16.select<128, 1>(1024 + 128 * ll);
            ccTile = dpas<8, 8, fp16, fp16, fp16, fp16>(
              simd<fp16, 128>(ccTile.data()),
              simd<fp16, 256>(aaTile.data()),
              simd<fp16, 128>(bbTile.data()));
          }
        }
      }
      #pragma unroll
      for (int nn = 0; nn < 2; nn++) {
        #pragma unroll
        for (int l = 0; l < 2; l++) {
          #pragma unroll
          for (int ll = 0; ll < 2; ll++) {
            tempQkAsFp16.select<512, 1>(1024 + 512 * ll) =
              slm_block_load<fp16, 512>(slmOffsetBaseV +
                slmPingpongLoad +
                16 * 128 * 2 * sizeof(fp16) +
                16 * 128 * nn * sizeof(fp16) +
                16 * 64 * l * sizeof(fp16) +
                512 * ll * sizeof(fp16)
              );
          }
          #pragma unroll
          for (int ll = 0; ll < 8; ll++) {
            auto ccTile = finalOutput.select<128, 1>(1024 * l + 128 * ll);
            auto aaTile = tempQkAsFp16.select<256, 1>(256 * nn);
            auto bbTile = tempQkAsFp16.select<128, 1>(1024 + 128 * ll);
            ccTile = dpas<8, 8, fp16, fp16, fp16, fp16>(
              simd<fp16, 128>(ccTile.data()),
              simd<fp16, 256>(aaTile.data()),
              simd<fp16, 128>(bbTile.data()));
          }
        }
      }
    }
  }

  // Output normalization
  simd<float, 16> softMaxDividor;
  simd<float, 128> alphaV;
  alphaV = block_load<float, 128>((float*)normAlpha + qHeadIdx * 128);
  simd<uint32_t, 16> simdOffsets;
  simd_mask<16> mask;
  softMaxDividor.select<16, 1>(0) = fp32SoftMaxTemp;
  softMaxDividor = 1.0f / softMaxDividor;

  #pragma unroll
  for (int kk = 0; kk < 64; kk++) {
    simd<float, 32> alphaMul;
    simd<float, 32> f16Temp = finalOutput.select<32, 1>(32 * kk);
    alphaMul.select<16, 1>(0) = alphaV[2 * kk] * softMaxDividor.select<16, 1>(0);
    alphaMul.select<16, 1>(16) = alphaV[2 * kk + 1] * softMaxDividor.select<16, 1>(0);
    f16Temp = f16Temp * alphaMul;
    fp16QState.select<16, 2>(32 * kk) = f16Temp.select<16, 1>(0);
    fp16QState.select<16, 2>(32 * kk + 1) = f16Temp.select<16, 1>(16);
  }

  simdOffsets = baseOffsetInc16AsVector;
  simdOffsets = simdOffsets + 256 * h + 16 * hhq;
  mask = simdOffsets < activationLength;
  simdOffsets = simdOffsets * headQ * 128 * sizeof(fp16) + (uint32_t)qHeadIdx * 128 * sizeof(fp16);
  #pragma unroll
  for (int kk = 0; kk < 16; kk++) {
    __ESIMD_ENS::lsc_scatter<uint32_t, 4, __ESIMD_ENS::lsc_data_size::u32,
      __ESIMD_ENS::cache_hint::write_back, __ESIMD_ENS::cache_hint::write_back, 16, uint32_t>(
      (uint32_t*)out, simdOffsets, fp16QState.template bit_cast_view<uint32_t>().select<64, 1>(64 * kk), mask);
    simdOffsets += 4 * sizeof(uint32_t);
  }
}

template<bool IS_CAUSAL>
struct GQATransposedFunctor {
  uint8_t* Q; uint8_t* K; uint8_t* V; uint8_t* normAlpha; uint8_t* O;
  int activationLength; int kvSeqLen; int history_len; int headQ; int headKv;
  void operator()(sycl::nd_item<2> ndi) const SYCL_ESIMD_KERNEL {
    flashAttnGQATransposed<IS_CAUSAL>(
      Q, K, V, normAlpha, O, activationLength, kvSeqLen, history_len, headQ, headKv, ndi);
  }
};
