// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// ============================================================================
// kernel_slot.cpp — node 4 candidate: qsa_sparse_sdp_chunk_prefill (sweep)
// ============================================================================
// Pattern (design_agent node 4 = sdp-xmx-dpas-patterns §3 "V as the PV
// B-operand: 2D-VNNI ENABLED in production"): Direct 2D-VNNI V-operand
// supply — eliminate the V staging arena — plus the (T, window) SLM-budget
// re-grid the halved arena re-opens.
//
// Provenance: incremental delta on node 3's verified source
// (memory/nodes/3.cpp, 32.82 ms = 8.01x, golden-ULT PASS, 89.2% roofline).
// Node 3's kernel-scoped profile: latency/issue-bound with the memory path
// saturated at the REQUEST level (l3_busy 98.4%, SLM 2486 GB/s, DRAM read
// 383 GB/s ~ 65% of roofline input; stalls sbid 41.4% + dist_or_acc 42.6%;
// residency pinned at 8 threads/XE-core by the 32 KB SLM arena, not by GRF).
// V was half the staged KV bytes and paid the most expensive path in the
// kernel: 4 x 512 B global messages per window -> SLM arena write -> SLM
// block read per AV b_tile (write+read ~= half of the 2486 GB/s SLM traffic)
// and ~2 KB of the ~4 KB per-thread arena.
//
// THE DELTA (exactly one, per the design's one-delta discipline):
//   The AV dpas B-operand b_tile is u32[k_pair*16+n] = {V[2kp][d n],
//   V[2kp+1][d n]} (VNNI over the TOKEN axis, n = d lane) — dpas-operand-
//   patterns Pattern-2 orientation. The hardware VNNI-transformed 2D load
//   (lsc_load_2d<T, W, H, NB, false, /*Transformed=*/true>) reads exactly
//   that operand straight from a [K-rows x N-cols] memory tile with rows =
//   tokens / cols = d — which is V's NATURAL [t][g][d] layout at pitch
//   HKV*HD*2 = 1024 B, group half at +g*512 B. So each AV b_tile's real part
//   is ONE 2D descriptor per (window granule, d-chunk):
//       base = v_bytes + tok0*1024 + g*512,  x = z*16 ELEMENTS (u16),
//       surface width 512 B - 1, height 4 rows (the granule) - 1,
//       pitch 1024 B - 1,  block = 16 u16 (32 B = one d-chunk) x 4 rows.
//   The coalesced run schedule makes this legal: runs are multiples of the
//   4-token selected block, so at WTOK=4 (SLOTS=1) every window IS one
//   granule — row-contiguous in V. For WTOK>4 a window can span run
//   boundaries, so the V2D path issues one descriptor PER GRANULE (SLOTS x 16
//   per window, each placed at its own k_pair offset in the b_tile) — still
//   branch-free, still zero SLM V traffic. Garbage/stale-token lanes are
//   harmless: their P columns are exp(F32MIN - mnew) = 0 (trap 8.5 masking),
//   and every granule start is 4-aligned <= SKVN-4, so all reads stay in
//   bounds (the slot-position simd is zero-initialized so the first partial
//   window cannot form a wild address).
//   Consequences per the design: (1) per-window V traffic becomes 16
//   descriptors instead of 4 global block loads + 32 SLM stores + 16 SLM
//   loads (52 -> 16 messages; zero SLM V bytes); (2) the per-thread arena
//   halves (~4 KB -> ~2 KB, K only), re-opening the (T, WTOK) grid: T=6/8 at
//   WTOK=4 fit 2 WGs/XE-core -> 12/16 resident threads vs node 3's 8; (3) V
//   load latency is covered by the resident-thread multiplier (GRF headroom
//   is exhausted: node 3 reaches r255; the consume-loop unroll stays capped).
//
// HARDWARE-CONSTRAINED GEOMETRY (verified against the installed oneAPI 2026.1
// header's own static_asserts, experimental/esimd/memory.hpp
// check_lsc_block_2d_restrictions, Transformed branch):
//   sizeof(T) in {1,2}; BlockWidth <= 16 ELEMENTS (= 32 B for u16);
//   BlockWidth*NBlocks*sizeof(T) <= 64; BlockHeight*sizeof(T) >= 4,
//   BlockHeight <= 32; NBlocks a power of 2 (blocks stack VERTICALLY = more
//   K rows, not wider N). So the design's literal "full-width 512 B" /
//   "per-d-half 256 B" descriptor options are ILLEGAL for the VNNI transform
//   — the width caps at one 32 B d-chunk. The v_load_granularity tunable is
//   therefore exposed as the legal form of the same message-count-vs-register
//   -pressure trade: "single" = one descriptor in flight per AV d-chunk step
//   (unroll 4) vs "pair" = TWO descriptors' tiles in flight per step (the AV
//   loop runs z in pairs; unroll 2). K stays SLM-staged: K^T 2D-VNNI is the
//   bisected-DISABLED operand (sdp-xmx-dpas-patterns §3) and register-
//   assembled K b_tiles are the shuffle-heavy ~20%-of-kernel class sdp-hd256
//   measured — the QK path is carried over VERBATIM.
//
// 2D-VNNI BISECT DISCIPLINE (mandatory per the pattern's source skills): the
//   staged-V path is kept in the source behind the V2D_ template flag and
//   remains selectable at runtime (env ULT_QSA_VSTAGED=1) as the
//   gather/staged reference. The bisect matrix run on the golden ULT this
//   attempt: staged vs direct at k=4 (WTOK=4, the short reduction that
//   EXPOSES a wrong-axis transpose) and staged vs direct at k=16 (WTOK=16,
//   the long reduction). The staged configs are exactly node 3's measured
//   shapes (cfg0 anchor T1/WTOK16/contig 32 KB; cfg1 T4/WTOK4/strided 32 KB).
//
// MERGE RE-GEOMETRY (forced by the halved arena): node 3's whole-partial
//   tree merge needs floor(T/2)*12416 B of concurrent slots overlaying the
//   walk footprint — which no longer fits once the arena halves (T=4 needs
//   24832 B over a 22528 B footprint). The merge is re-cut PIECEWISE: the
//   tree rounds are unchanged (slot = (lid >> (r+1)), R = ceil(log2 T)) but
//   each round publishes/folds in 3 pieces — [m,l + accLo z0..7], [accLo
//   z8..15], [accHi] — with a barrier pair per piece, so the concurrent
//   slot space drops to floor(T/2)*4224 B (slot stride 4224 = 128 B state +
//   4096 B acc data). Receiver-side flash self-compensation factors
//   (a0, alpha) are computed once at the state piece and reused for the acc
//   pieces. Barriers stay straight-line, reached by every thread including
//   empty-subset ones (hygiene 6a): 6 per round, R rounds — once per walk,
//   negligible next to it.
//
// Ordered SLM budget (cross-arch 4; allocation grid [..,16,24,32,48,64] KB;
// B70: 64 KB/XE-core -> 2 WGs/XE-core needs <= 32 KB):
//   walk footprint = 12288 (QT 8 KB + sched 2 KB + nruns) + T*arena_bytes
//   arena_bytes    = WTOK*512 (K window) + 512 (P bounce)      [V2D]
//                  = WTOK*1024 + 512  (K + V vnni + P bounce)  [staged]
//   merge needs    = floor(T/2) * 4224 B concurrent piecewise slots,
//                    overlaid into the dead walk footprint.
//   Ladder (V2D path; env ULT_QSA_CFG, default 4 = measured best):
//     cfg0 (T=1, WTOK=4,  contig)  14848 B -> 16 KB -> 4 WG/XE ->  4 thr/core
//     cfg1 (T=2, WTOK=4,  contig)  17408 B -> 24 KB -> 2 WG/XE ->  4 thr/core
//     cfg2 (T=4, WTOK=4,  contig)  22528 B -> 24 KB -> 2 WG/XE ->  8 thr/core
//     cfg3 (T=4, WTOK=4,  strided) as cfg2  (node 3's shape + the V delta)
//     cfg4 (T=4, WTOK=8,  strided) 30720 B -> 32 KB -> 2 WG/XE ->  8 thr/core
//          <- DEFAULT (measured best: the halved arena lets WTOK=8 fit the
//          2-WG residency node 3 could not afford, halving DPAS contractions
//          per token)
//     cfg5 (T=6, WTOK=4,  contig)  27648 B -> 32 KB -> 2 WG/XE -> 12 thr/core
//     cfg6 (T=6, WTOK=4,  strided) as cfg5
//     cfg7 (T=8, WTOK=4,  contig)  32768 B -> 32 KB -> 2 WG/XE -> 16 thr/core
//     cfg8 (T=8, WTOK=4,  strided) as cfg7
//     cfg9 (T=4, WTOK=4,  strided, VPAIR) granularity A/B at the cfg3 corner
//     cfg10(T=8, WTOK=4,  strided, VPAIR) granularity A/B at the cfg8 corner
//     cfg11(T=16,WTOK=4,  strided) 53248 B -> 64 KB -> 1 WG/XE -> 16 thr/core
//          (1-WG-of-16 probe: same residency, no 2-WG interleave, 4 merge
//          rounds)
//     cfg12(T=1, WTOK=16, contig)  20992 B -> 24 KB -> 2 WG/XE ->  2 thr/core
//          (long-reduction k=16 direct-V bisect point)
//     cfg13(T=4, WTOK=8,  contig)  policy A/B at the cfg4 corner
//     cfg14(T=4, WTOK=8,  strided, VPAIR) granularity A/B at the cfg4 corner
//     cfg15(T=8, WTOK=8,  strided) 49152 B -> 48 KB -> 1 WG/XE ->  8 thr/core
//     cfg16(T=2, WTOK=8,  strided) 21504 B -> 24 KB -> 2 WG/XE ->  4 thr/core
//   Staged bisect ladder (env ULT_QSA_VSTAGED=1, then ULT_QSA_CFG 0/1):
//     vcfg0 (T=1, WTOK=16, contig) 29184 B -> 32 KB  (node 3 cfg0 anchor)
//     vcfg1 (T=4, WTOK=4,  strided) 30720 B -> 32 KB (node 3 cfg8 anchor)
//   (T>=5, WTOK=16, V2D) merges exceed the 64 KB grid — static_asserted out;
//   (T=12, WTOK=4) = 43008 B -> 48 KB -> 1 WG of 12 — between cfg8 and
//   cfg11, not wired.
//
// Tunables (node_type sweep; runtime-selected per process — no rebuild needed):
//   threads_per_query_group : template T_ in {1,2,4,6,8,16}  (ULT_QSA_CFG)
//   window_tokens           : template WTOK_ in {4,8,16}     (ULT_QSA_CFG)
//   run_partition_policy    : template STRIDED_ {false=contig, true=strided}
//   v_load_granularity      : template VPAIR_ {false=single, true=pair} — the
//                             legal reinterpretation documented above
//   (plus the bisect flag ULT_QSA_VSTAGED, an impl debug/bisect control, not
//   a design tunable)
//
// Output layout: out[i][g*12+h][d] bf16 -- buffers/output.bin ordering.
// Numerics: bf16 only as DPAS operands; fp32 accumulators/softmax state per
// thread; fp32 merge rescale exp(m_t - M) (sdp-bf16 verdict). NON-CAUSAL
// contract: every selected block contributes ALL 4 tokens (no plen cut).
// ============================================================================

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include "ult_config.h"
#include <cstdlib>

using namespace sycl::ext::intel::esimd;
using namespace sycl::ext::intel::esimd::xmx;
namespace esimd_ns = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;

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

// V addressing: [t][g][d] bf16 -- token stride 1024 B, group half 512 B.
static constexpr unsigned VTOK_B  = HKV * HD * 2u;   // 1024
static constexpr unsigned VGRP_B  = HD * 2u;         // 512

// ---- numerics constants (nodes 2/3, unchanged) ------------------------------
static constexpr float SCALE_NAT = 0.0625f;               // 1/sqrt(256)
static constexpr float LOG2E     = 1.4426950408889634f;   // log2(e)
static constexpr float F32MIN    = -3.402823466e38f;

// The ordering fence node 2/3 issued twice per window as part of barrier():
// __esimd_fence(global_coherent | local_barrier) WITHOUT the WG barrier op.
// Thread-local SLM/global ordering -- legal under divergent per-thread walk
// trip counts (a real barrier there would hang, hygiene 6a).
static constexpr uint8_t QSA_FENCE_CNTL =
    (uint8_t)(fence_mask::global_coherent_fence | fence_mask::local_barrier);

static const uint32_t STRIDE16_ELEMS_B8[8] = {0, 64, 128, 192, 256, 320, 384, 448};
static const uint32_t SLOTIDX4_B4[4] = {0, 1, 2, 3};   // granule-slot lane ids

// ---- merge geometry (node 4: PIECEWISE tree) --------------------------------
// Per-pair slot (stride 4224 B): m [16 f32] @ +0, l [16 f32] @ +64, acc piece
// data @ +128. Piece 0 publishes m/l + accLo chunks 0..7 (8 x 512 B); piece 1
// accLo chunks 8..15 (8 x 512 B); piece 2 accHi chunks 0..15 (16 x 256 B).
// 128 + 4096 = 4224 => every piece fits its slot exactly.
static constexpr unsigned MERGE_ACC_OFF   = 128u;
static constexpr unsigned MERGE_SLOT_STRIDE = 4224u;

// ---- SLM map (byte offsets; walk footprint only -- merge slots overlay it) ---
template <unsigned T_, unsigned WTOK_, bool V2D_>
struct QsaSlmMap {
  static constexpr unsigned T       = T_;
  static constexpr unsigned WTOK    = WTOK_;
  static constexpr unsigned SLOTS   = WTOK_ / BSZ;      // 4-token granules/window
  static constexpr unsigned QT      = 0;                    // Q^T VNNI [16c][8kp][16h] u32
  static constexpr unsigned SCHED   = 8192;                 // compact run words, 4 B/run
  static constexpr unsigned NRUNS   = SCHED + NBSEL * 4u;   // nruns word
  static constexpr unsigned ARB     = 12288;                // per-thread arenas [T x arena]
  static constexpr unsigned KT_CSTRIDE  = WTOK_ * 32u;      // K bytes per d-chunk
  static constexpr unsigned VA_DSTRIDE  = WTOK_ * 32u;      // V bytes per d-chunk (staged)
  static constexpr unsigned VB_LOADED   = WTOK_ * 16u;      // bf16 lanes per b_tile
  static constexpr unsigned K_BYTES = WTOK_ * 512u;
  static constexpr unsigned V_BYTES = V2D_ ? 0u : WTOK_ * 512u;
  static constexpr unsigned PB_BYTES = 512u;                // P bounce [16h][16t] bf16
  static constexpr unsigned KT_OFF = 0;
  static constexpr unsigned VA_OFF = K_BYTES;
  static constexpr unsigned PB_OFF = K_BYTES + V_BYTES;
  static constexpr unsigned ARENA  = K_BYTES + V_BYTES + PB_BYTES;
  static constexpr unsigned TOTAL  = ARB + T_ * ARENA;      // walk footprint = allocation
  // Arena bases relative to `arb`:
  //   V2D:    [+0, +WTOK*512) K window [16c][WTOK t][16dk] bf16
  //           [+WTOK*512, +512) P bounce [16h][16t] bf16
  //   staged: [+0, +WTOK*512) K window; [+WTOK*512, +WTOK*1024) V vnni;
  //           [+WTOK*1024, +512) P bounce

  static_assert(WTOK_ >= BSZ && WTOK_ <= 16 && (WTOK_ % BSZ) == 0,
                "window_tokens must be a multiple of the 4-token granule in [4,16]");
  static_assert(TOTAL <= 65536u,
                "ordered-budget rule (cross-arch 4): walk footprint exceeds the "
                "64 KB/XE-core SLM budget -- this (T, window) split does not fit");
  // Piecewise tree merge: round r has floor(T/2^(r+1)) senders publishing into
  // distinct 4224 B slots, so at most floor(T/2) slots are live at once.
  static_assert(T_ == 1u || (T_ >> 1u) * MERGE_SLOT_STRIDE <= TOTAL,
                "ordered-budget rule: the piecewise tree merge's concurrent "
                "slots do not overlay the walk footprint -- this (T, window) "
                "split does not fit");
};

// ---- per-(query, group) streaming state --------------------------------------
struct QSAState {
  const unsigned short* q_;
  const unsigned short* k_;
  const unsigned short* v_;
  const int*            bi_;
  unsigned short*       o_;
  unsigned              qi;
  unsigned              gi;
  unsigned              ktBase;   // this thread's arena bases (runtime)
  unsigned              vaBase;
  unsigned              pbBase;
  // Window granule start tokens, lane = slot. MUST stay a register simd: a
  // runtime-indexed local ARRAY (gpos[wslotFill+i]) cannot promote to
  // registers, lands in per-thread scratch, and the scratch allocation
  // crushes occupancy (measured 1.4-3x on every config, StackUsage 32768 B
  // warning). The write side is a branchless merge-select on the slot lane.
  simd<uint32_t, 4> gposv;

  simd<float, 16>   mprev;
  simd<float, 16>   lsum;
  simd<float, 2048> accLo;    // heads 0..7  : [z*128 + m*16 + dn]
  simd<float, 1024> accHi;    // heads 8..11 : [z*64 + r4*16 + dn]
};

// ---- stage up to 4 consecutive tokens at `pos` into arena slot `wslot` -------
// (node 3 verbatim K half; the V half is compile-time dead under V2D_. [t][g][d]
// interleave forbids any multi-token contiguous grab, so K rows come from
// explicitly addressed tokens; V is no longer staged at all under V2D_.)
template <typename MAP_, bool V2D_>
ESIMD_INLINE void stageGranule(QSAState& st, const unsigned pos,
                               const unsigned wslot, const unsigned ntok /*1..4*/) {
  {
    #pragma unroll
    for (int mloc = 0; mloc < 4; ++mloc)
      if ((unsigned)mloc < ntok) {
        const unsigned tk = pos + (unsigned)mloc;
        const unsigned short* ktok = st.k_ + ((((size_t)tk * HKV) + st.gi) * HD);
        simd<uint32_t, 128> row =
            block_load<uint32_t, 128>(reinterpret_cast<const uint32_t*>(ktok));
        auto rowH = row.template bit_cast_view<uint16_t>().read();
        #pragma unroll
        for (int c = 0; c < 16; ++c)
          slm_block_store<uint16_t, 16>(
              st.ktBase +
                  (unsigned)c * MAP_::KT_CSTRIDE + wslot * 128u + (unsigned)mloc * 32u,
              rowH.select<16, 1>((unsigned)c * 16u));
      }
  }
  if constexpr (!V2D_) {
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
        // st.vaBase already carries MAP_::VA_OFF (arb + VA_OFF) -- do NOT add
        // it again here (node 3's double-add put the V stores 8 KB above the
        // AV b_tile reads, i.e. past the SLM allocation -> all-zero output).
        slm_block_store<uint16_t, 32>(st.vaBase +
                                          (unsigned)dc * MAP_::VA_DSTRIDE + gpair * 64u, pk);
      }
    }
  }
}

// ---- prefetch up to 4 upcoming tokens' K/V rows (node 3 verbatim) ------------
// Under V2D the V prefetch still warms the exact lines the per-chunk 2D
// descriptors will read (line-granular warming; DRAM bytes unchanged).
ESIMD_INLINE void prefetchGranule(QSAState& st, const unsigned pos, const unsigned ntok) {
  #pragma unroll
  for (int mloc = 0; mloc < 4; ++mloc)
    if ((unsigned)mloc < ntok) {
      const unsigned tk = pos + (unsigned)mloc;
      const uint32_t* kp = reinterpret_cast<const uint32_t*>(
          st.k_ + ((((size_t)tk * HKV) + st.gi) * HD));
      const uint32_t* vp = reinterpret_cast<const uint32_t*>(
          st.v_ + ((((size_t)tk * HKV) + st.gi) * HD));
      esx::lsc_prefetch<uint32_t, 64, esx::lsc_data_size::default_size, esx::cache_hint::cached, esx::cache_hint::cached>(kp);
      esx::lsc_prefetch<uint32_t, 64, esx::lsc_data_size::default_size, esx::cache_hint::cached, esx::cache_hint::cached>(kp + 64);
      esx::lsc_prefetch<uint32_t, 64, esx::lsc_data_size::default_size, esx::cache_hint::cached, esx::cache_hint::cached>(vp);
      esx::lsc_prefetch<uint32_t, 64, esx::lsc_data_size::default_size, esx::cache_hint::cached, esx::cache_hint::cached>(vp + 64);
    }
}

// ---- consume one dense window of vTok valid tokens ---------------------------
// Node 3's body: scores (QK dpas over the SLM K arena + Q^T zone), pad-token
// masking BEFORE the running-max reduction (trap 8.5), online softmax update,
// P bounce, AV pass. The ONLY delta is the AV pass's B-operand supply:
//   V2D_  : hardware VNNI-transformed 2D loads straight from global (one
//           descriptor per (window granule, d-chunk); b_tile real part placed
//           at granule k_pair offsets; pad/stale lanes zero via P columns).
//   !V2D_ : node 3's SLM-staged V vnni reads (the bisect reference path).
template <typename MAP_, bool V2D_, bool VPAIR_>
ESIMD_INLINE void consumeWindow(QSAState& st, const unsigned vTok) {
  static constexpr unsigned WTOK = MAP_::WTOK;
  static constexpr bool HAS_HI = (WTOK > 8u);
  esimd_ns::fence<QSA_FENCE_CNTL>();   // was barrier(); ordering fence only

  // -- scores ------------------------------------------------------------------
  simd<float, 128> sLo(0.0f);      // [m=tok 0..7 ][n=heads]
  simd<float, 128> sHi(HAS_HI ? 0.0f : F32MIN);  // [m=tok 8..15][n=heads]
  {
    auto plo = sLo.select<128, 1>(0);
    // Unroll capped at 4 (node 2's measured spill fix: the 12 KB fp32
    // accumulator pair is live through the loop; unbounded unroll kept too
    // many 512 B operand loads in flight).
    if constexpr (HAS_HI) {
      auto phi = sHi.select<128, 1>(0);
      #pragma unroll 4
      for (int c = 0; c < 16; ++c) {
        simd<bf16, 256> bq   = slm_block_load<bf16, 256>(MAP_::QT + (unsigned)c * 512u);
        simd<bf16, 128> aklo = slm_block_load<bf16, 128>(st.ktBase + (unsigned)c * MAP_::KT_CSTRIDE);
        simd<bf16, 128> akhi = slm_block_load<bf16, 128>(st.ktBase + (unsigned)c * MAP_::KT_CSTRIDE + 256u);
        plo = dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(plo.data()), bq, aklo);
        phi = dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(phi.data()), bq, akhi);
      }
      plo *= SCALE_NAT;
      phi *= SCALE_NAT;
    } else {
      #pragma unroll 4
      for (int c = 0; c < 16; ++c) {
        simd<bf16, 256> bq   = slm_block_load<bf16, 256>(MAP_::QT + (unsigned)c * 512u);
        simd<bf16, 128> aklo = slm_block_load<bf16, 128>(st.ktBase + (unsigned)c * MAP_::KT_CSTRIDE);
        plo = dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(plo.data()), bq, aklo);
      }
      plo *= SCALE_NAT;
    }
  }

  // -- pad-token masking BEFORE the running-max reduction (trap 8.5) ------------
  if (vTok < 8u) {
    for (int m = 0; m < 8; ++m) {
      if ((unsigned)m >= vTok) {
        sLo.select<16, 1>((unsigned)m * 16u) = F32MIN;
      }
    }
  }
  if constexpr (HAS_HI) {
    if (vTok < 16u) {
      for (int m = 0; m < 8; ++m) {
        if ((unsigned)m + 8u >= vTok) {
          sHi.select<16, 1>((unsigned)m * 16u) = F32MIN;
        }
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

  // -- publish P rows [heads][16t] bf16 into this thread's SLM bounce ------------
  {
    simd<bf16, 16> prow((bf16)0.0f);
    #pragma unroll
    for (int h = 0; h < GQA; ++h) {
      prow.select<8, 1>(0) = sLo.select<8, 16>(h).read();
      prow.select<8, 1>(8) = sHi.select<8, 16>(h).read();
      slm_block_store<bf16, 16>(st.pbBase + (unsigned)h * 32u, prow);
    }
  }

  // -- AV pass against both head M-tiles -----------------------------------------
  if constexpr (V2D_) {
    // Direct 2D-VNNI V supply (node 4 delta). b_tile word (k_pair, n) =
    // {V[2kp][d n], V[2kp+1][d n]}: the VNNI-transformed load reads the
    // [token-rows x d-cols] tile straight from global (V's natural layout,
    // pitch 1024 B, group half at +g*512). One descriptor per (window
    // granule, d-chunk); granule s lands at b_tile k_pair offset 2s (bf16
    // lane offset s*64). Pad/stale-token lanes are killed by their zero P
    // columns; all granule starts are 4-aligned <= SKVN-4 (in bounds).
    esimd_ns::fence<QSA_FENCE_CNTL>();   // was barrier(); ordering fence only
    simd<bf16, 128> paLo = slm_block_load<bf16, 128>(st.pbBase);
    simd<bf16, 128> paHi = slm_block_load<bf16, 128>(st.pbBase + 256u);

    // Payloads: one per window granule (base folds the token offset, so the
    // surface height stays a small field; x picks the d-chunk per load).
    esx::config_2d_mem_access<uint16_t, 16, 4, 1> vpay[MAP_::SLOTS];
    #pragma unroll
    for (unsigned s = 0; s < MAP_::SLOTS; ++s) {
      const uint16_t* vbase =
          reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(st.v_) +
              (size_t)st.gposv[s] * VTOK_B + (size_t)st.gi * VGRP_B);
      vpay[s] = esx::config_2d_mem_access<uint16_t, 16, 4, 1>(
          vbase, VGRP_B - 1u, BSZ - 1u, VTOK_B - 1u, 0, 0);
    }

    if constexpr (VPAIR_) {
      // v_load_granularity = "pair": two descriptors' tiles in flight per AV
      // step (the AV loop runs z in pairs; unroll 2 keeps the register
      // window the unroll-cap-4 spill lesson bounds).
      #pragma unroll 2
      for (int z = 0; z < 16; z += 2) {
        simd<bf16, 256> vbA((bf16)0.0f);
        simd<bf16, 256> vbB((bf16)0.0f);
        #pragma unroll
        for (unsigned s = 0; s < MAP_::SLOTS; ++s) {
          vpay[s].set_x((int)(z * 16));
          simd<uint16_t, 64> vrA = esx::lsc_load_2d<uint16_t, 16, 4, 1, false, true,
              esx::cache_hint::cached, esx::cache_hint::cached>(vpay[s]);
          vbA.template select<64, 1>((int)s * 64) =
              vrA.template bit_cast_view<bf16>().read();
          vpay[s].set_x((int)((z + 1) * 16));
          simd<uint16_t, 64> vrB = esx::lsc_load_2d<uint16_t, 16, 4, 1, false, true,
              esx::cache_hint::cached, esx::cache_hint::cached>(vpay[s]);
          vbB.template select<64, 1>((int)s * 64) =
              vrB.template bit_cast_view<bf16>().read();
        }
        {
          auto plo = st.accLo.select<128, 1>((unsigned)z * 128u);
          plo = dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(plo.data()), vbA, paLo);
          simd<float, 128> cfresh(0.0f);
          cfresh = dpas<8, 8, float, float, bf16, bf16>(cfresh, vbA, paHi);
          auto href = st.accHi.select<64, 1>((unsigned)z * 64u);
          #pragma unroll
          for (int r4 = 0; r4 < 4; ++r4)
            href.select<16, 1>((unsigned)r4 * 16u) += cfresh.select<16, 1>((unsigned)r4 * 16u);
        }
        {
          const unsigned z1 = (unsigned)z + 1u;
          auto plo = st.accLo.select<128, 1>(z1 * 128u);
          plo = dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(plo.data()), vbB, paLo);
          simd<float, 128> cfresh(0.0f);
          cfresh = dpas<8, 8, float, float, bf16, bf16>(cfresh, vbB, paHi);
          auto href = st.accHi.select<64, 1>(z1 * 64u);
          #pragma unroll
          for (int r4 = 0; r4 < 4; ++r4)
            href.select<16, 1>((unsigned)r4 * 16u) += cfresh.select<16, 1>((unsigned)r4 * 16u);
        }
      }
    } else {
      // v_load_granularity = "single": one descriptor in flight per d-chunk.
      #pragma unroll 4
      for (int z = 0; z < 16; ++z) {
        simd<bf16, 256> vb((bf16)0.0f);
        #pragma unroll
        for (unsigned s = 0; s < MAP_::SLOTS; ++s) {
          vpay[s].set_x((int)(z * 16));
          simd<uint16_t, 64> vr = esx::lsc_load_2d<uint16_t, 16, 4, 1, false, true,
              esx::cache_hint::cached, esx::cache_hint::cached>(vpay[s]);
          vb.template select<64, 1>((int)s * 64) =
              vr.template bit_cast_view<bf16>().read();
        }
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
  } else {
    // Staged V path (node 3 verbatim) -- the bisect reference.
    {
      simd<bf16, 128> paLo = slm_block_load<bf16, 128>(st.pbBase);
      simd<bf16, 128> paHi = slm_block_load<bf16, 128>(st.pbBase + 256u);

      esimd_ns::fence<QSA_FENCE_CNTL>();   // was barrier(); ordering fence only
      // Unroll capped at 4 (node 2's measured accumulator-live-pressure cap).
      #pragma unroll 4
      for (int z = 0; z < 16; ++z) {
        // b_tile: staged pairs occupy the first VB_LOADED bf16 lanes; the pad
        // pair lanes stay zero, so their token columns contribute exactly 0.
        simd<bf16, 256> vb((bf16)0.0f);
        vb.template select<MAP_::VB_LOADED, 1>(0) =
            slm_block_load<bf16, MAP_::VB_LOADED>(st.vaBase + (unsigned)z * MAP_::VA_DSTRIDE);

        auto plo = st.accLo.select<128, 1>((unsigned)z * 128u);
        plo = dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(plo.data()), vb, paLo);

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
}

// ============================================================================
// The templated cooperative slot kernel
// ============================================================================
template <unsigned T_, unsigned WTOK_, bool STRIDED_, bool V2D_, bool VPAIR_>
struct QsaSlotKernel {
  static constexpr unsigned WTOK    = WTOK_;
  static constexpr unsigned SLOTS   = WTOK_ / BSZ;
  static constexpr unsigned THREADS = T_;
  using Map = QsaSlmMap<T_, WTOK_, V2D_>;

  unsigned short* ptrs[5];

  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    slm_init< Map::TOTAL >();

    const unsigned lid = (unsigned)it.get_local_linear_id();
    const unsigned grp = (unsigned)it.get_group_linear_id();
    const unsigned qi = grp >> 1;
    const unsigned gi = grp & 1u;

    QSAState st;
    st.q_ = reinterpret_cast<const unsigned short*>(ptrs[0]);
    st.k_ = reinterpret_cast<const unsigned short*>(ptrs[1]);
    st.v_ = reinterpret_cast<const unsigned short*>(ptrs[2]);
    st.bi_ = reinterpret_cast<const int*>(ptrs[3]);
    st.o_ = reinterpret_cast<unsigned short*>(ptrs[4]);
    st.qi = qi;
    st.gi = gi;
    const unsigned arb = Map::ARB + lid * Map::ARENA;
    st.ktBase = arb + Map::KT_OFF;
    st.vaBase = arb + Map::VA_OFF;
    st.pbBase = arb + Map::PB_OFF;
    // Zero-init the granule positions: a partial window's unstaged granule
    // slots must address VALID memory (their P columns are zero, so the
    // values are irrelevant -- but a wild address is not). Register simd --
    // never a runtime-indexed local array (see QSAState note).
    st.gposv = simd<uint32_t, 4>(0u);

    st.mprev = F32MIN;
    st.lsum  = 0.0f;
    st.accLo = 0.0f;
    st.accHi = 0.0f;

    // ========================================================================
    // A. Pre-pack Q^T into SLM as DPAS b_tile VNNI words, cooperatively
    //    (heads strided across the T threads; every byte written exactly
    //    once). qt word (c*128 + kp*16 + h) = {Q[h][16c+2kp], Q[h][16c+2kp+1]}
    // ========================================================================
    {
      const unsigned qRowElem = (qi * HQ + gi * GQA) * HD;
      const simd<uint32_t, 8> offInc(STRIDE16_ELEMS_B8);
      for (unsigned h = lid; h < GQA; h += THREADS) {
        simd<uint32_t, 128> rw =
            block_load<uint32_t, 128>(
                reinterpret_cast<const uint32_t*>(st.q_ + qRowElem + h * HD));
        #pragma unroll
        for (int c = 0; c < 16; ++c) {
          simd<uint32_t, 8> vals = rw.select<8, 1>((unsigned)c * 8u);
          simd<uint32_t, 8> offs =
              simd<uint32_t, 8>(Map::QT + (unsigned)c * 512u + h * 4u) + offInc;
          esx::lsc_slm_scatter<uint32_t, 1, esx::lsc_data_size::u32, 8>(offs, vals);
        }
      }
    }

    // ========================================================================
    // B. Thread 0 scans the ascending/deduped selection row straight from
    //    DRAM registers (16 x 128 B block loads) into maximal token runs,
    //    compacted to ONE u32 per run ((base>>2) | (len>>2)<<16; starts
    //    4-aligned per contract). NON-CAUSAL contract: every selected block
    //    contributes ALL BSZ tokens (starts span [0, SKV-4]; no plen cut).
    //    Runs merge on exact token contiguity (cur == runBase + runLen).
    // ========================================================================
    if (lid == 0) {
      unsigned nruns = 0;
      unsigned runBase = 0, runLen = 0;
      bool haveRun = false;
      const uint32_t* brow = reinterpret_cast<const uint32_t*>(st.bi_ + (size_t)qi * NBSEL);
      for (unsigned k = 0; k < NBSEL / 32u; ++k) {
        simd<uint32_t, 32> ch = block_load<uint32_t, 32>(brow + k * 32u);
        #pragma unroll 4
        for (unsigned j = 0; j < 32u; ++j) {
          const uint32_t cur = ch[j];
          if (!haveRun) {
            runBase = cur; runLen = BSZ; haveRun = true;
          } else if (cur == runBase + runLen) {
            runLen += BSZ;
          } else {
            slm_block_store<uint32_t, 1>(
                Map::SCHED + nruns * 4u,
                simd<uint32_t, 1>((runBase >> 2) | ((runLen >> 2) << 16)));
            ++nruns;
            runBase = cur; runLen = BSZ;
          }
        }
      }
      if (haveRun) {
        slm_block_store<uint32_t, 1>(
            Map::SCHED + nruns * 4u,
            simd<uint32_t, 1>((runBase >> 2) | ((runLen >> 2) << 16)));
        ++nruns;
      }
      slm_block_store<uint32_t, 1>(Map::NRUNS, simd<uint32_t, 1>(nruns));
    }

    // Zero this thread's P-bounce pad head rows (12..15) once; real rows are
    // fully rewritten per window by the AV handoff.
    {
      simd<uint16_t, 16> zz((uint16_t)0);
      #pragma unroll
      for (int h = GQA; h < 16; ++h)
        slm_block_store<uint16_t, 16>(st.pbBase + (unsigned)h * 32u, zz);
    }

    barrier();  // #1: Q^T + run schedule published to the WG

    // ========================================================================
    // C. Disjoint run-schedule partition across the T threads (node 3
    //    verbatim). Empty subsets are legal: the thread publishes l=0 /
    //    m=F32MIN / acc=0 at the merge and still reaches every barrier.
    // ========================================================================
    const unsigned nruns = slm_block_load<uint32_t, 1>(Map::NRUNS)[0];
    unsigned r0, r1, rStep;
    if (STRIDED_) {
      r0 = lid; r1 = nruns; rStep = THREADS;
    } else {
      const unsigned chunk = (nruns + THREADS - 1u) / THREADS;
      r0 = lid * chunk;
      r1 = (nruns < r0 + chunk) ? nruns : (r0 + chunk);
      rStep = 1u;
    }

    // ========================================================================
    // D. Streaming walk over this thread's OWN run subset (node 3's body,
    //    private arena, NO barriers anywhere inside -- trip counts differ
    //    per thread by construction; ordering fences live in consumeWindow).
    //    Delta: gpos[slot] records each granule's start token for the V2D
    //    descriptors.
    // ========================================================================
    unsigned wslotFill = 0;
    unsigned vTokStaged = 0;
    for (unsigned r = r0; r < r1; r += rStep) {
      const uint32_t w = slm_block_load<uint32_t, 1>(Map::SCHED + r * 4u)[0];
      const unsigned rb = (w & 0xFFFFu) << 2;
      const unsigned rl = (w >> 16) << 2;
      unsigned pos = rb, rem = rl;
      while (rem > 0) {
        if (wslotFill == SLOTS) {
          // Depth-2 consume-boundary prefetch (node 2's measured lever).
          prefetchGranule(st, pos, rem < 4u ? rem : 4u);
          if (rem > 4u)
            prefetchGranule(st, pos + 4u, rem < 8u ? rem - 4u : 4u);
          consumeWindow<Map, V2D_, VPAIR_>(st, vTokStaged);   // true staged count
          wslotFill = 0; vTokStaged = 0;
        }
        const unsigned spaceTok = (SLOTS - wslotFill) * BSZ;
        const unsigned chunk = (rem < spaceTok) ? rem : spaceTok;
        const unsigned ragged = chunk & 3u;      // dead by construction (non-causal)
        const unsigned fulls = chunk >> 2;
        for (unsigned i = 0; i < fulls; ++i) {
          const unsigned slot = wslotFill + i;
          const unsigned p4 = pos + i * BSZ;
          // Record the granule's start token at lane `slot` -- branchless,
          // register-resident (no runtime-indexed local array; see QSAState).
          // merge(a, b, m) = m ? a : b (alt_ui.hpp) -- new value first.
          st.gposv = merge(simd<uint32_t, 4>(p4), st.gposv,
                           simd<uint32_t, 4>(SLOTIDX4_B4) == simd<uint32_t, 4>(slot));
          stageGranule<Map, V2D_>(st, p4, slot, 4);
        }
        if (ragged) {
          const unsigned slot = wslotFill + fulls;
          const unsigned p4 = pos + fulls * BSZ;
          st.gposv = merge(simd<uint32_t, 4>(p4), st.gposv,
                           simd<uint32_t, 4>(SLOTIDX4_B4) == simd<uint32_t, 4>(slot));
          stageGranule<Map, V2D_>(st, p4, slot, ragged);
        }
        pos += chunk;
        rem -= chunk;
        wslotFill += fulls + (ragged ? 1u : 0u);
        vTokStaged += chunk;
      }
    }
    if (wslotFill > 0) { consumeWindow<Map, V2D_, VPAIR_>(st, vTokStaged); }

    barrier();  // #2: every thread's walk (and arena writes) complete

    // ========================================================================
    // E. End-of-walk flash merge via SLM reduction slots -- node 3's PAIRWISE
    //    TREE (slot = (lid >> (r+1)), skip-self, R = ceil(log2 T)) re-cut
    //    PIECEWISE so the concurrent slot space drops to floor(T/2)*4224 B:
    //    the halved walk footprint no longer overlays node 3's whole-partial
    //    12416 B slots. Per round: piece 0 publishes m/l + accLo z0..7 and the
    //    receiver computes its flash self-compensation factors (a0, alpha)
    //    once; pieces 1/2 publish/fold accLo z8..15 and accHi against the
    //    register-resident factors. Barriers: 6 per round, straight-line,
    //    reached by every thread including empty-subset ones (hygiene 6a);
    //    fold order fixed per round -> run-to-run deterministic. Empty
    //    subsets publish m=F32MIN/l=0/acc=0 and underflow to exact zero mass.
    // ========================================================================
    if (THREADS > 1u) {
      constexpr unsigned ROUNDS = (T_ <= 2u ? 1u : (T_ <= 4u ? 2u : (T_ <= 8u ? 3u : 4u)));
      static_assert((1u << ROUNDS) >= T_, "merge rounds must cover T");
      for (unsigned r = 0, step = 1u; r < ROUNDS; ++r, step <<= 1u) {
        const unsigned phase = lid % (step << 1u);
        const bool is_send = (phase == step);
        const bool is_recv = (phase == 0u) && (lid + step < THREADS);
        const unsigned slot = (lid >> (r + 1u)) * MERGE_SLOT_STRIDE;

        // -- piece 0: state + accLo z 0..7 -----------------------------------
        if (is_send) {
          slm_block_store<float, 16>(slot, st.mprev);
          slm_block_store<float, 16>(slot + 64u, st.lsum);
          #pragma unroll 4
          for (int z = 0; z < 8; ++z)
            slm_block_store<float, 128>(slot + MERGE_ACC_OFF + (unsigned)z * 512u,
                st.accLo.select<128, 1>((unsigned)z * 128u).read());
        }
        barrier();
        simd<float, 16> a0(1.0f), malpha(0.0f);
        if (is_recv) {
          const simd<float, 16> ms = slm_block_load<float, 16>(slot);
          const simd<float, 16> ls = slm_block_load<float, 16>(slot + 64u);
          const simd<float, 16> M = esimd_ns::max<float, 16, float>(st.mprev, ms);
          // self compensation: receiver partial carries exp(s - m_recv) mass;
          // re-reference it (and the sender) to M.
          a0 = esimd_ns::exp2<float, 16, float>((st.mprev - M) * simd<float, 16>(LOG2E));
          malpha = esimd_ns::exp2<float, 16, float>((ms - M) * simd<float, 16>(LOG2E));
          st.lsum = st.lsum * a0 + ls * malpha;
          st.mprev = M;
          #pragma unroll 4
          for (int z = 0; z < 8; ++z) {
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
              auto aref = st.accLo.select<16, 1>((unsigned)(z * 128 + m * 16));
              aref *= simd<float, 16>(a0[m]);
              simd<float, 16> part = slm_block_load<float, 16>(
                  slot + MERGE_ACC_OFF + (unsigned)z * 512u + (unsigned)m * 64u);
              aref += part * simd<float, 16>(malpha[m]);
            }
          }
        }
        barrier();

        // -- piece 1: accLo z 8..15 (overlays piece 0's folded data) ---------
        if (is_send) {
          #pragma unroll 4
          for (int z = 8; z < 16; ++z)
            slm_block_store<float, 128>(slot + MERGE_ACC_OFF + (unsigned)(z - 8) * 512u,
                st.accLo.select<128, 1>((unsigned)z * 128u).read());
        }
        barrier();
        if (is_recv) {
          #pragma unroll 4
          for (int z = 8; z < 16; ++z) {
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
              auto aref = st.accLo.select<16, 1>((unsigned)(z * 128 + m * 16));
              aref *= simd<float, 16>(a0[m]);
              simd<float, 16> part = slm_block_load<float, 16>(
                  slot + MERGE_ACC_OFF + (unsigned)(z - 8) * 512u + (unsigned)m * 64u);
              aref += part * simd<float, 16>(malpha[m]);
            }
          }
        }
        barrier();

        // -- piece 2: accHi z 0..15 -------------------------------------------
        if (is_send) {
          #pragma unroll 4
          for (int z = 0; z < 16; ++z)
            slm_block_store<float, 64>(slot + MERGE_ACC_OFF + (unsigned)z * 256u,
                st.accHi.select<64, 1>((unsigned)z * 64u).read());
        }
        barrier();
        if (is_recv) {
          #pragma unroll 4
          for (int z = 0; z < 16; ++z) {
            #pragma unroll
            for (int r4 = 0; r4 < 4; ++r4) {
              auto href = st.accHi.select<16, 1>((unsigned)(z * 64 + r4 * 16));
              href *= simd<float, 16>(a0[8 + r4]);
              simd<float, 16> part = slm_block_load<float, 16>(
                  slot + MERGE_ACC_OFF + (unsigned)z * 256u + (unsigned)r4 * 64u);
              href += part * simd<float, 16>(malpha[8 + r4]);
            }
          }
        }
        barrier();  // round complete: slots reusable by the next round
      }
    }

    // ========================================================================
    // F. Normalize and store (thread 0): out[i][g*12+h][d]  (node 3 verbatim)
    // ========================================================================
    if (lid == 0u) {
      simd<float, 16> dinv = st.lsum + simd<float, 16>(1e-30f);
      simd<float, 16> invl = simd<float, 16>(1.0f) / dinv;
      const unsigned oHead = (qi * HQ + gi * GQA) * HD;
      #pragma unroll
      for (int h = 0; h < GQA; ++h) {
        // Store in two 128-half chunks: halves the live obf/obits temporaries
        // riding on top of the 12 KB accumulator in this section.
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
          simd<bf16, 128> obf((bf16)0.0f);
          #pragma unroll
          for (int zz = 0; zz < 8; ++zz) {
            const int z = half * 8 + zz;
            if (h < 8)
              obf.select<16, 1>((unsigned)zz * 16u) =
                  st.accLo.select<16, 1>((unsigned)(z * 128 + h * 16)).read() *
                  simd<float, 16>(invl[h]);
            else
              obf.select<16, 1>((unsigned)zz * 16u) =
                  st.accHi.select<16, 1>((unsigned)(z * 64 + (h - 8) * 16)).read() *
                  simd<float, 16>(invl[h]);
          }
          simd<uint16_t, 128> obits = obf.template bit_cast_view<uint16_t>().read();
          block_store<uint16_t, 128>(st.o_ + oHead + (unsigned)h * HD + (unsigned)half * 128u,
                                     obits);
        }
      }
    }
  }
};

// ---- dispatch ladder (macro-free switch over compile-time shapes) ------------
template <unsigned T_, unsigned WTOK_, bool STRIDED_, bool V2D_, bool VPAIR_> class QsaSlotKern;

template <unsigned T_, unsigned WTOK_, bool STRIDED_, bool V2D_, bool VPAIR_>
static inline void qsa_submit(sycl::queue& q, unsigned short* const p[5]) {
  QsaSlotKernel<T_, WTOK_, STRIDED_, V2D_, VPAIR_> k;
  for (int i = 0; i < 5; ++i) k.ptrs[i] = p[i];
  q.submit([&](sycl::handler& h) {
    // GLOBAL range must scale with T_: nd_range's first range is the TOTAL
    // work-item count, so WGs = global/local. (SQ*HKV, T_) would launch only
    // SQ*HKV/T_ WGs -- the upper half of the (query, group) grid silently
    // never executes (node 3's observed zero-tail defect).
    h.parallel_for<class QsaSlotKern<T_, WTOK_, STRIDED_, V2D_, VPAIR_>>(
        sycl::nd_range<1>(sycl::range<1>(SQ * HKV * T_), sycl::range<1>(T_)), k);
  });
}

static int g_qsa_cfg = -1;      // resolved once per process (env ULT_QSA_CFG)
static int g_qsa_vstaged = -1;  // env ULT_QSA_VSTAGED: staged-V bisect path

void kernel_slot_run(sycl::queue& q, void** dev_ptrs, int n) {
  (void)n;
  if (g_qsa_vstaged < 0) {
    const char* vs = std::getenv("ULT_QSA_VSTAGED");
    g_qsa_vstaged = (vs && std::atoi(vs)) ? 1 : 0;
  }
  unsigned short* p[5];
  for (int i = 0; i < 5; ++i) p[i] = static_cast<unsigned short*>(dev_ptrs[i]);
  if (g_qsa_vstaged) {
    // Staged-V BISECT ladder (impl debug/reference path, not a design
    // tunable): the two node-3 anchor shapes, both V2D_=false.
    if (g_qsa_cfg < 0) {
      const char* e = std::getenv("ULT_QSA_CFG");
      int c = e ? std::atoi(e) : 1;
      if (c < 0 || c > 1) c = 1;
      g_qsa_cfg = c;
    }
    switch (g_qsa_cfg) {
      case 0: qsa_submit<1, 16, false, false, false>(q, p); break;  // node 3 cfg0 anchor
      case 1: qsa_submit<4, 4,  true, false, false>(q, p); break;   // node 3 cfg8 anchor
      default: qsa_submit<4, 4, true, false, false>(q, p); break;
    }
    return;
  }
  if (g_qsa_cfg < 0) {
    const char* e = std::getenv("ULT_QSA_CFG");
    int c = e ? std::atoi(e) : 4;
    if (c < 0 || c > 16) c = 4;
    g_qsa_cfg = c;
  }
  switch (g_qsa_cfg) {
    case 0:  qsa_submit<1,  4,  false, true, false>(q, p); break;  // 16 KB, 4 WGs/XE
    case 1:  qsa_submit<2,  4,  false, true, false>(q, p); break;  // 24 KB, 4 thr/core
    case 2:  qsa_submit<4,  4,  false, true, false>(q, p); break;  // 24 KB, 8 thr/core
    case 3:  qsa_submit<4,  4,  true,  true, false>(q, p); break;  // node-3 shape + V delta
    case 4:  qsa_submit<4,  8,  true,  true, false>(q, p); break;  // 32 KB, 8 thr/core <- default (measured best)
    case 5:  qsa_submit<6,  4,  false, true, false>(q, p); break;  // 32 KB, 12 thr/core
    case 6:  qsa_submit<6,  4,  true,  true, false>(q, p); break;
    case 7:  qsa_submit<8,  4,  false, true, false>(q, p); break;  // 32 KB, 16 thr/core
    case 8:  qsa_submit<8,  4,  true,  true, false>(q, p); break;
    case 9:  qsa_submit<4,  4,  true,  true, true >(q, p); break;  // V granularity pair @ cfg3
    case 10: qsa_submit<8,  4,  true,  true, true >(q, p); break;  // V granularity pair @ cfg8
    case 11: qsa_submit<16, 4,  true,  true, false>(q, p); break;  // 64 KB, 1 WG of 16
    case 12: qsa_submit<1,  16, false, true, false>(q, p); break;  // 24 KB, 2 thr/core (k=16 bisect)
    case 13: qsa_submit<4,  8,  false, true, false>(q, p); break;  // policy A/B @ cfg4
    case 14: qsa_submit<4,  8,  true,  true, true >(q, p); break;  // V granularity pair @ cfg4
    case 15: qsa_submit<8,  8,  true,  true, false>(q, p); break;  // 48 KB, 1 WG of 8
    case 16: qsa_submit<2,  8,  true,  true, false>(q, p); break;  // 24 KB, 4 thr/core
    default: qsa_submit<4,  8,  true,  true, false>(q, p); break;
  }
}

int kernel_slot_alloc_intermediates(sycl::queue& q) { (void)q; return 0; }
void kernel_slot_free_intermediates(sycl::queue& q) { (void)q; }

void qsa_sparse_sdp_chunk_prefill(sycl::queue& q, void** dev_ptrs, int n) {
  kernel_slot_run(q, dev_ptrs, n);
}
