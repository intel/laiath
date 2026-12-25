// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// ============================================================================
// kernel_slot.cpp — node 1 candidate: qsa_sparse_sdp_chunk_prefill
// ============================================================================
// Pattern (design_agent node 1 = Form A of dsa-qsa-sparse-attention):
//   One hardware workgroup of ONE thread per (query i, kv-head group g).
//   The program walks that query's selected token list as a CONTROL-FLOW loop
//   with uniform scalar bases (never a varying-index lane gather), stages the
//   selected tokens COMPACTLY into SLM arenas (exact bytes: unselected tokens
//   are never touched; each selected token is read exactly once per group),
//   and consumes dense 16-token windows with DPAS on XMX.
//
// Implementation decisions (recorded in the node trace):
//   * QK^T: tokens-on-M. K enters the DPAS A-operand straight from its native
//     row-major form (re-staged transposed-by-d-chunk at load time, so every
//     a_tile is one contiguous SLM block load). The design's heads-on-M rule
//     is honored where it matters: the AV matmul consumes P[heads x tokens]
//     row-major as its A-operand via a 512 B SLM bounce written per window
//     (the shipped sdp-hd256 remedy for the scores handoff; register
//     transposes measured ~20% of kernel time there, SLM bounce is cheap).
//     This also removes the per-call VNNI assembly tax a heads-on-M QK would
//     pay on the STREAMED operand (K) — the transpose cost moves to Q, which
//     is packed exactly once per query-program.
//   * V is repacked at stage time into the exact DPAS b_tile VNNI-blocked
//     byte order, so AV b_tiles are plain contiguous SLM block loads.
//   * Numerics follow the bf16io verdict: bf16 everywhere DPAS consumes it,
//     fp32 accumulators (scores and output), fp32 online-softmax state,
//     P produced round-to-nearest-even bf16.
//   * AV accumulator = heads0..7 full-depth (8 KB, dpas C tiles accumulated
//     in place) + heads8..11 compacted 4-row strips (4 KB, fresh-C extraction)
//     = 12 KB live fp32. That footprint is why this candidate builds with
//     grf=double (std GRF is 8 KB/thread — cannot hold 12 KB of accumulator).
//   * No barriers anywhere (WG = 1 thread): data-dependent trip counts of the
//     selection-driven walk are legal and hang-proof.
//
// Output layout: out[i][g*12+h][d] bf16 — buffers/output.bin ordering.
// ============================================================================

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include "ult_config.h"

using namespace sycl::ext::intel::esimd;
using namespace sycl::ext::intel::esimd::xmx;
namespace esimd_ns = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;

using fp16 = sycl::half;
using bf16 = sycl::ext::oneapi::bfloat16;

// ---- problem constants (Input Contract) ------------------------------------
static constexpr unsigned SQ    = 4096;
static constexpr unsigned HQ    = 24;
static constexpr unsigned HKV   = 2;
static constexpr unsigned GQA   = 12;
static constexpr unsigned HD    = 256;
static constexpr unsigned SKVN  = 131072;
static constexpr unsigned NBSEL = 512;
static constexpr unsigned BSZ   = 4;

// ---- tiling constants -------------------------------------------------------
static constexpr unsigned WTOK  = 16;                     // staged tokens per window
static constexpr unsigned SLOTS = WTOK / BSZ;             // 4 granule slots per window
static constexpr unsigned PAIRS = WTOK / 2;               // 8 token pairs per window (VA)

// ---- SLM map (byte offsets) --------------------------------------------------
static constexpr unsigned SL_QT    = 0;           // Q^T VNNI [16c][8kp][16h] u32
static constexpr unsigned SL_KT    = 8192;        // K [16c][16t][16dk] bf16
static constexpr unsigned SL_VA    = 16384;       // V vnni [16dc][8tp][16n] u32
static constexpr unsigned SL_PB    = 24576;       // P bounce [16h][16t] u16
static constexpr unsigned SL_SEL   = 25088;       // selection row copy, compact 4B/block
static constexpr unsigned SL_SCHED = 25088u + NBSEL * 4u;   // runs: (base,len) pairs
static constexpr unsigned SLM_TOTAL = 25088u + NBSEL * 4u + NBSEL * 8u + 512u;

static constexpr float SCALE_NAT  = 0.0625f;                 // 1/sqrt(256)

// Accurate e^x for ESIMD lanes: Horner + integer-exponent assembly, ~1 ulp.
// Needed because the hw exp2 approximation carries percent-level error that
// aggregates over ~hundreds of online-softmax windows (see diff_probe note).
ESIMD_INLINE simd<float,16> expPrec16(const simd<float,16>& x){
  // input clamp: x > ln(FLT_MAX) saturates; x < -103.97 produces denormal/0
  const simd<float,16> XMAX( 88.722839053f);
  const simd<float,16> XMIN(-103.972084f);
  simd<float,16> xs = esimd_ns::min<float,16,float>(
      esimd_ns::max<float,16,float>(x, XMIN), XMAX);
  const simd<float,16> L2E(1.4426950408889634f);
  const simd<float,16> LN2HI(0.693145751953125f);      // float-precision split!
  const simd<float,16> LN2LO(1.428606765330187e-06f);
  const simd<float,16> HALF(0.5f);
  const simd<float,16> ONE(1.0f);
  // round-to-nearest integer part k = rint(x*log2e) via (x + 12582912)-12582912 magic
  const simd<float,16> MAGIC(12582912.0f);            // 1.5*2^23
  simd<float,16> t = xs * L2E;
  simd<float,16> kk = (t + MAGIC) - MAGIC;
  simd<float,16> xf = xs - kk * LN2HI - kk * LN2LO;
  // degree-5 minimax poly on [-ln2/2, ln2/2]
  const simd<float,16> c2(0.5f), c3(1.0f/6.0f), c4(1.0f/24.0f), c5(1.0f/120.0f), c6(1.0f/720.0f);
  simd<float,16> p = c6*xf + c5; p = p*xf + c4; p = p*xf + c3; p = p*xf + HALF;
  p = p*xf + ONE;
  // scale by 2^kk : construct float bits (k+127)<<23
  simd<int,16> ki = esimd_ns::convert<int, float, 16>(kk);
  simd<int,16> ei = (ki + 127) << 23;
  simd<float,16> sc = ei.template bit_cast_view<float>().read();
  return p * sc;
}
static constexpr float LOG2E      = 1.4426950408889634f;  // log2(e)/sqrt(256)
static constexpr float F32MIN    = -3.402823466e38f;

static const uint32_t STRIDE16_ELEMS_B8[8] = {0, 64, 128, 192, 256, 320, 384, 448};

// ---- per-(query, group) streaming state -------------------------------------
struct QSARun {
  const unsigned short* q_;
  const unsigned short* k_;
  const unsigned short* v_;
  const int*            bi_;
  unsigned short*       o_;
  unsigned              qi;
  unsigned              gi;
  unsigned              windx;

  simd<float, 16>   mprev;
  simd<float, 16>   lsum;
  simd<float, 2048> accLo;    // heads 0..7  : [z*128 + m*16 + dn]
  simd<float, 1024> accHi;    // heads 8..11 : [z*64 + r4*16 + dn]
};

// TEMPORARY debug capture (removed before ship): one-shot window-0 dump.

// ---- stage up to 4 consecutive tokens at `pos` into arena slot `wslot` -------
// Loads are issued per TOKEN-PAIR (1 KB halves), never as whole 2 KB granules,
// so the staging read temporaries stay small enough to avoid GRF spill.
ESIMD_INLINE void stageGranule(QSARun& st, const unsigned pos,
                               const unsigned wslot, const unsigned ntok /*1..4*/) {
  // -- K: per-TOKEN loads -------------------------------------------------------
  // [t][g][d] is group-interleaved (HKV stride between same-group tokens), so
  // ANY multi-token contiguous grab mixes groups -- staged rows must come from
  // explicitly addressed tokens. Row footprint is 16 halves = 32 BYTES.
  {
    #pragma unroll
    for (int c = 0; c < 16; ++c) {
      simd<uint16_t, 64> kv((uint16_t)0);
      #pragma unroll
      for (int mloc = 0; mloc < 4; ++mloc)
        if ((unsigned)mloc < ntok) {
          const unsigned tk = pos + (unsigned)mloc;
          const unsigned short* ktok = st.k_ +
              ((((size_t)tk * HKV) + st.gi) * HD) + (unsigned)c * 16u;
          simd<uint32_t, 8> rc =
              block_load<uint32_t, 8>(reinterpret_cast<const uint32_t*>(ktok));
          auto rcH = rc.template bit_cast_view<uint16_t>().read();
          kv.select<16, 1>((unsigned)mloc * 16u) = rcH;
        }
      slm_block_store<uint16_t, 64>(SL_KT + (unsigned)c * 512u + wslot * 128u, kv);
    }
  }
  // -- V: per-PAIR loads, halves = adjacent tokens (AV dpas k-dim VNNI form) ----
  {
    #pragma unroll
    for (int mp = 0; mp < 2; ++mp) {
      const unsigned tA = pos + (unsigned)(2 * mp);
      const unsigned tB = tA + 1u;
      const bool hasB = ((unsigned)(2 * mp + 1)) < ntok;
      const unsigned short* va = st.v_ + ((((size_t)tA * HKV) + st.gi) * HD);
      simd<uint32_t, 128> ra =
          block_load<uint32_t, 128>(reinterpret_cast<const uint32_t*>(va));
      auto raH = ra.template bit_cast_view<uint16_t>();
      simd<uint32_t, 128> rbv(hasB
          ? block_load<uint32_t, 128>(
                reinterpret_cast<const uint32_t*>(st.v_ +
                    ((((size_t)tB * HKV) + st.gi) * HD)))
          : simd<uint32_t, 128>(0u));
      auto rbH = rbv.template bit_cast_view<uint16_t>();
      const unsigned gpair = wslot * 2u + (unsigned)mp;
      #pragma unroll
      for (int dc = 0; dc < 16; ++dc) {
        simd<uint16_t, 32> pk((uint16_t)0);
        pk.select<16, 2>(0) = raH.select<16, 1>((unsigned)dc * 16u);
        pk.select<16, 2>(1) = rbH.select<16, 1>((unsigned)dc * 16u);
        slm_block_store<uint16_t, 32>(SL_VA + (unsigned)dc * 512u + gpair * 64u, pk);
      }
    }
  }
}

// ---- consume one dense window of vTok valid tokens ---------------------------
ESIMD_INLINE void consumeWindow(QSARun& st, const unsigned vTok) {
  // Fences: enforce staging->consume ordering for the compiler (WG=1 keeps
  // every thread at identical barrier counts, so these are deadlock-free).
  barrier();
  // -- scores ------------------------------------------------------------------
  simd<float, 128> sLo(0.0f);      // [m=tok 0..7 ][n=heads]
  simd<float, 128> sHi(0.0f);      // [m=tok 8..15][n=heads]
  {
    auto plo = sLo.select<128, 1>(0);
    auto phi = sHi.select<128, 1>(0);
    #pragma unroll
    for (int c = 0; c < 16; ++c) {
      simd<bf16, 256> bq   = slm_block_load<bf16, 256>(SL_QT + (unsigned)c * 512u);
      simd<bf16, 128> aklo = slm_block_load<bf16, 128>(SL_KT + (unsigned)c * 512u);
      simd<bf16, 128> akhi = slm_block_load<bf16, 128>(SL_KT + (unsigned)c * 512u + 256u);
      plo = dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(plo.data()), bq, aklo);
      phi = dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(phi.data()), bq, akhi);
    }
    plo *= SCALE_NAT;
    phi *= SCALE_NAT;

  }

  // -- pad-token masking (only ever fires on the final window) ------------------
  if (vTok < WTOK) {
    for (int m = 0; m < 16; ++m) {
      if ((unsigned)m >= vTok) {
        sLo.select<16, 1>((unsigned)m * 16u) = F32MIN;
        sHi.select<16, 1>((unsigned)m * 16u) = F32MIN;
      }
    }
  }

  // -- online softmax update (vectorized over 16 head lanes) --------------------
  simd<float, 16> red = sLo.select<16, 1>(0);
  #pragma unroll
  for (int m = 1; m < 8; ++m)
    red = esimd_ns::max<float, 16, float>(red, sLo.select<16, 1>(16 * m));
  #pragma unroll
  for (int m = 0; m < 8; ++m)
    red = esimd_ns::max<float, 16, float>(red, sHi.select<16, 1>(16 * m));

  simd<float, 16> mnew = esimd_ns::max<float, 16, float>(red, st.mprev);
  simd<float, 16> alpha =
      esimd_ns::exp2<float, 16, float>((st.mprev - mnew) * simd<float, 16>(LOG2E));
  st.mprev = mnew;

  #pragma unroll
  for (int m = 0; m < 8; ++m)
    sLo.select<16, 1>(16 * m) =
        esimd_ns::exp2<float, 16, float>((sLo.select<16, 1>(16 * m) - mnew) * simd<float, 16>(LOG2E));
  #pragma unroll
  for (int m = 0; m < 8; ++m)
    sHi.select<16, 1>(16 * m) =
        esimd_ns::exp2<float, 16, float>((sHi.select<16, 1>(16 * m) - mnew) * simd<float, 16>(LOG2E));

  // rescale running accumulators by alpha (per head row)
  #pragma unroll
  for (int z = 0; z < 16; ++z) {
    #pragma unroll
    for (int m = 0; m < 8; ++m)
      st.accLo.select<16, 1>((unsigned)(z * 128 + m * 16)) *= simd<float, 16>(alpha[m]);
    #pragma unroll
    for (int r4 = 0; r4 < 4; ++r4)
      st.accHi.select<16, 1>((unsigned)(z * 64 + r4 * 16)) *= simd<float, 16>(alpha[8 + r4]);
  }
  st.lsum *= alpha;

  {
    simd<float, 16> colSum = sLo.select<16, 1>(0);
    #pragma unroll
    for (int m = 1; m < 8; ++m) colSum += sLo.select<16, 1>(16 * m);
    #pragma unroll
    for (int m = 0; m < 8; ++m) colSum += sHi.select<16, 1>(16 * m);
    st.lsum += colSum;
  }

  // -- publish P rows [heads][16t] bf16 into the SLM bounce ----------------------
  {
    simd<bf16, 16> prow((bf16)0.0f);
    #pragma unroll
    for (int h = 0; h < GQA; ++h) {
      prow.select<8, 1>(0) = sLo.select<8, 16>(h).read();
      prow.select<8, 1>(8) = sHi.select<8, 16>(h).read();
      slm_block_store<bf16, 16>(SL_PB + (unsigned)h * 32u, prow);
    }
  }

  // -- AV pass against both head M-tiles -----------------------------------------
  {
    simd<bf16, 128> paLo = slm_block_load<bf16, 128>(SL_PB);
    simd<bf16, 128> paHi = slm_block_load<bf16, 128>(SL_PB + 256u);

    barrier();
    #pragma unroll
    for (int z = 0; z < 16; ++z) {
      simd<uint32_t, 128> vaRaw = slm_block_load<uint32_t, 128>(SL_VA + (unsigned)z * 512u);
      simd<bf16, 256> vb = vaRaw.template bit_cast_view<bf16>().read();

      auto plo = st.accLo.select<128, 1>((unsigned)z * 128u);
      plo = dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(plo.data()), vb, paLo);

      // heads 8..11 occupy tile rows m=0..3 of the second M-tile
      auto href = st.accHi.select<64, 1>((unsigned)z * 64u);
      {
        simd<float, 128> cfresh(0.0f);
        cfresh = dpas<8, 8, float, float, bf16, bf16>(cfresh, vb, paHi);
        #pragma unroll
        for (int r4 = 0; r4 < 4; ++r4)
          href.select<16, 1>((unsigned)r4 * 16u) += cfresh.select<16, 1>((unsigned)r4 * 16u);
      }
    }
  }
}

// ============================================================================
struct QSASlotKernel {
  unsigned short* ptrs[5];
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    const unsigned itemId = (unsigned)it.get_group_linear_id();

    slm_init(SLM_TOTAL);

    QSARun st;
    st.q_ = reinterpret_cast<const unsigned short*>(ptrs[0]);
    st.k_ = reinterpret_cast<const unsigned short*>(ptrs[1]);
    st.v_ = reinterpret_cast<const unsigned short*>(ptrs[2]);
    st.bi_ = reinterpret_cast<const int*>(ptrs[3]);
    st.o_ = reinterpret_cast<unsigned short*>(ptrs[4]);
    const unsigned qi = itemId >> 1;
    const unsigned gi = itemId & 1u;
    st.qi = qi;
    st.gi = gi;
    st.windx = 0;
    const unsigned plen = SKVN - SQ + qi + 1;   // causal prefix tokens

    st.mprev = F32MIN;
    st.lsum = 0.0f;
    st.accLo = 0.0f;
    st.accHi = 0.0f;

    // ========================================================================
    // A. Pre-pack Q^T into SLM as DPAS b_tile VNNI words, exactly once.
    //    qt word (c*128 + kp*16 + h) = {Q[h][16c+2kp], Q[h][16c+2kp+1]}
    // ========================================================================
    {
      const unsigned qRowElem = (qi * HQ + gi * GQA) * HD;
      const simd<uint32_t, 8> offInc(STRIDE16_ELEMS_B8);
      #pragma unroll
      for (int h = 0; h < GQA; ++h) {
        simd<uint32_t, 128> rw =
            block_load<uint32_t, 128>(
                reinterpret_cast<const uint32_t*>(st.q_ + qRowElem + (unsigned)h * HD));
        #pragma unroll
        for (int c = 0; c < 16; ++c) {
          simd<uint32_t, 8> vals = rw.select<8, 1>((unsigned)c * 8u);
          simd<uint32_t, 8> offs =
              simd<uint32_t, 8>(SL_QT + (unsigned)c * 512u + (unsigned)h * 4u) + offInc;
          esx::lsc_slm_scatter<uint32_t, 1, esx::lsc_data_size::u32, 8>(offs, vals);
        }
      }
    }

    // B. Copy the selection row into SLM (COMPACT: one int per selected block --
    //    never scale storage with NBSEL); init P-bounce pad head rows.
    {
      const int* brow = st.bi_ + (size_t)qi * NBSEL;
      for (int i = 0; i < (int)NBSEL; ++i) {
        simd<uint32_t, 1> v =
            block_load<uint32_t, 1>(reinterpret_cast<const uint32_t*>(brow) + (size_t)i);
        slm_block_store<uint32_t, 1>(SL_SEL + (unsigned)i * 4u, v);
      }
      simd<uint16_t, 16> zz((uint16_t)0);
      #pragma unroll
      for (int h = GQA; h < 16; ++h)
        slm_block_store<uint16_t, 16>(SL_PB + (unsigned)h * 32u, zz);
    }

    // ========================================================================
    // C. Scan the ascending/deduped/causal selection into maximal runs.
    // ========================================================================
    unsigned nruns = 0;
    {
      unsigned runBase = 0, runLen = 0;
      bool haveRun = false;
      for (unsigned j = 0; j < NBSEL; ++j) {
        uint32_t cur = slm_block_load<uint32_t, 1>(SL_SEL + j * 4u)[0];
        if (cur >= plen) break;                    // beyond causal bound: tail only
        unsigned eff = BSZ;
        if (cur + BSZ > plen) eff = plen - cur;    // partial tail block (>=1)
        if (!haveRun) {
          runBase = cur; runLen = eff; haveRun = true;
        } else if (cur == runBase + runLen && (runLen % BSZ) == 0) {
          runLen += eff;                           // merge token-contiguous runs
        } else {
          simd<uint32_t, 1> sb(runBase);           // close previous run
          simd<uint32_t, 1> sl(runLen);
          slm_block_store<uint32_t, 1>(SL_SCHED + nruns * 8u + 0u, sb);
          slm_block_store<uint32_t, 1>(SL_SCHED + nruns * 8u + 4u, sl);
          ++nruns;
          runBase = cur; runLen = eff;
        }
        if (eff < BSZ) break;                      // partial block ends the walk
      }
      if (haveRun) {
        simd<uint32_t, 1> sb(runBase);
        simd<uint32_t, 1> sl(runLen);
        slm_block_store<uint32_t, 1>(SL_SCHED + nruns * 8u + 0u, sb);
        slm_block_store<uint32_t, 1>(SL_SCHED + nruns * 8u + 4u, sl);
        ++nruns;
      }
    }

    // ========================================================================
    // D. Streaming walk: fill arena, consume dense windows.
    // ========================================================================
    unsigned wslotFill = 0;
    unsigned vTokStaged = 0;
    for (unsigned r = 0; r < nruns; ++r) {
      const unsigned rb = slm_block_load<uint32_t, 1>(SL_SCHED + r * 8u + 0u)[0];
      const unsigned rl = slm_block_load<uint32_t, 1>(SL_SCHED + r * 8u + 4u)[0];
      unsigned pos = rb, rem = rl;
      while (rem > 0) {
        if (wslotFill == SLOTS) {
          consumeWindow(st, vTokStaged);   // true staged count -- never WTOK
          ++st.windx;
          wslotFill = 0; vTokStaged = 0;
        }
        const unsigned spaceTok = (SLOTS - wslotFill) * BSZ;
        const unsigned chunk = (rem < spaceTok) ? rem : spaceTok;
        const unsigned ragged = chunk & 3u;
        const unsigned fulls = chunk >> 2;
        for (unsigned i = 0; i < fulls; ++i)
          stageGranule(st, pos + i * BSZ, wslotFill + i, 4);
        if (ragged)
          stageGranule(st, pos + fulls * BSZ, wslotFill + fulls, ragged);
        pos += chunk;
        rem -= chunk;
        wslotFill += fulls + (ragged ? 1u : 0u);
        vTokStaged += chunk;
      }
    }
    if (wslotFill > 0) { consumeWindow(st, vTokStaged); ++st.windx; }

    // ========================================================================
    // E. Normalize and store: out[i][g*12+h][d]
    // ========================================================================
    {
      simd<float, 16> dinv = st.lsum + simd<float, 16>(1e-30f);
      simd<float, 16> invl = simd<float, 16>(1.0f) / dinv;
      const unsigned oHead = (qi * HQ + gi * GQA) * HD;
      #pragma unroll
      for (int h = 0; h < GQA; ++h) {
        simd<bf16, HD> obf((bf16)0.0f);
        #pragma unroll
        for (int z = 0; z < 16; ++z) {
          if (h < 8)
            obf.select<16, 1>((unsigned)z * 16u) =
                st.accLo.select<16, 1>((unsigned)(z * 128 + h * 16)).read() *
                simd<float, 16>(invl[h]);
          else
            obf.select<16, 1>((unsigned)z * 16u) =
                st.accHi.select<16, 1>((unsigned)(z * 64 + (h - 8) * 16)).read() *
                simd<float, 16>(invl[h]);
        }
        simd<uint16_t, HD> obits = obf.template bit_cast_view<uint16_t>().read();
        block_store<uint16_t, HD>(st.o_ + oHead + (unsigned)h * HD, obits);
      }
    }
  }
};

void kernel_slot_run(sycl::queue& q, void** dev_ptrs, int n) {
  (void)n;
  QSASlotKernel kern;
  for (int i = 0; i < 5; ++i) kern.ptrs[i] = static_cast<unsigned short*>(dev_ptrs[i]);
  q.submit([&](sycl::handler& h) {
    h.parallel_for<class qsa_sparse_sdp_chunk_prefill_slot>(
        sycl::nd_range<1>(sycl::range<1>(SQ * HKV), sycl::range<1>(1)), kern);
  });
  // TEMPORARY debug dump (once): raw capture region to a binary file
}

int kernel_slot_alloc_intermediates(sycl::queue& q) { (void)q; return 0; }
void kernel_slot_free_intermediates(sycl::queue& q) { (void)q; }

void qsa_sparse_sdp_chunk_prefill(sycl::queue& q, void** dev_ptrs, int n) {
  kernel_slot_run(q, dev_ptrs, n);
}
