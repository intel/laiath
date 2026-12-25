// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// ============================================================================
// CANDIDATE (node 6, on node 4): node-4 kernel + register-held lookahead of the SLM publish ring
// (PIPE=1), optional split named barrier (SPLIT_BARRIER=1), Q A-operand moved out of GRF (Q_SRC).
// PIPE=0,Q_SRC=0 reproduces node 4 (USE_SLM=1 walk) exactly.
// GQA-native split-KV flash-decoding DPAS ESIMD kernel.
//
// Replaces the 3-kernel chain  repeat_kv(K) , repeat_kv(V) , gqa_attention_noncausal
// with TWO ESIMD launches (phase 1 KV walk, phase 2 fixed-order merge) and no
// 4x-expanded K/V, no f32 score round-trip.
//
// Shapes: head_dim 256, n_kv_heads 2, n_q_heads 8 (group 4), seq_q 15 ->
// 60 rows per kv head (padded to 64 = 8 DPAS M-tiles of 8 rows).
// Row r of kv head h  <->  Q/dst row (h*rows + r)  (q_head = h*group + r/seq_q).
//
// Phase 1: grid = n_kv x n_chunks work-groups, WG = ceil(rows/8) threads. Thread
//   t owns M-tile t (rows 8t..8t+7): Q (A operand) + O accumulator + running
//   max/sum stay in registers for the whole chunk; all threads of a WG walk the
//   same token range so each K/V tile is fetched from DRAM once per WG.
//   QK^T : K^T B operand by u32 lsc_gather (SOA == VNNI).
//   PV   : V B operand by lsc_load_2d VNNI (surface height = seq_k -> OOB rows
//          zero-fill).
// Phase 2: deterministic fixed-order merge over chunks. No atomics.
// ============================================================================
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/common.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <algorithm>

namespace esimd = sycl::ext::intel::esimd;
namespace xe = sycl::ext::intel::experimental::esimd;
using namespace sycl::ext::intel::esimd;
using namespace sycl::ext::intel::esimd::xmx;
using bf16 = sycl::ext::oneapi::bfloat16;

// ---- tunables --------------------------------------------------------------
#ifndef CHUNKS_PER_HEAD_TARGET
#define CHUNKS_PER_HEAD_TARGET 12
#endif
#ifndef PIPE
#define PIPE 1                 // 1: register-held lookahead (group i+1 loads in flight during compute(i))
#endif
#ifndef SPLIT_BARRIER
#define SPLIT_BARRIER 0        // PIPE=1: 1 = nbarrier arrive/wait split with next-next loads in window
#endif
#ifndef Q_SRC
#define Q_SRC 1                // 0 GRF, 1 SLM (published once per WG), 2 re-load from global per kt
#endif
#ifndef FENCE_GLOBAL
#define FENCE_GLOBAL 1         // fence before nbarrier arrive: 1 = global_coherent|local, 0 = local only
#endif
#ifndef GROUP_TILES
#define GROUP_TILES 1          // 16-token tiles per online-softmax group (= SLM publish granularity)
#endif
#ifndef USE_SLM
#define USE_SLM 1              // 1: cooperative SLM publish; 0: node 3 path
#endif
#ifndef SLM_DBUF
#define SLM_DBUF 1             // 1: double-buffered, one barrier per group
#endif
#ifndef STAGE_SPLIT
#define STAGE_SPLIT 0          // 1: next-group loads before compute, SLM store after (needs DBUF)
#endif
#ifndef PF_DIST
#define PF_DIST 0
#endif
#ifndef PF_CACHE
#define PF_CACHE 0             // 0: L1 cached + L3 cached; 1: L1 uncached + L3 cached
#endif
#ifndef MAX_CHUNKS
#define MAX_CHUNKS 32          // phase-2 gathers all chunk stats in one simd<.,32>
#endif
#ifndef P2_DSLICES
#define P2_DSLICES 2           // phase-2 d-slices per row (256/P2_DSLICES floats each)
#endif

namespace {

constexpr int HD = 256;
constexpr int KS = HD / 16;      // QK k-steps
constexpr int OS = HD / 16;      // PV output N-tiles
constexpr int MT = 8;            // DPAS M-tile rows
constexpr float NEG = -1.0e30f;
constexpr float LOG2E = 1.4426950408889634f;

// one online-softmax group of G 16-token tiles
template <int G, bool MASKED>
ESIMD_INLINE void do_group(const simd<bf16, MT * 16> (&qt)[KS],
                           simd<float, MT * 16> (&O)[OS],
                           simd<float, MT * 16>& lsum,
                           simd<float, MT>& rmax,
                           const uint32_t* ku,
                           xe::config_2d_mem_access<uint16_t, 16, 16, 1>& vpay,
                           int tok0, int limit, int seq_k, float sl2) {
  simd<float, MT * 16> S[G];
  simd<uint32_t, 16> iota16;
#pragma unroll
  for (int i = 0; i < 16; i++) iota16[i] = (uint32_t)i;

#pragma unroll
  for (int g = 0; g < G; g++) {
    const int tok = tok0 + g * 16;
    simd<uint32_t, 16> trow = iota16 + (uint32_t)tok;
    simd<uint32_t, 16> tadr = trow;
    if constexpr (MASKED) tadr = esimd::min<uint32_t, 16>(trow, (uint32_t)(seq_k - 1));
    const simd<uint32_t, 16> boff0 = tadr * 512u;
    simd<float, MT * 16> acc = 0.0f;
#pragma unroll
    for (int kt = 0; kt < KS; kt++) {
      simd<uint32_t, 16> boff = boff0 + (uint32_t)(kt * 32);
      simd<bf16, 16 * 16> b;
      b.template bit_cast_view<uint32_t>() =
          xe::lsc_gather<uint32_t, 8, xe::lsc_data_size::u32, xe::cache_hint::cached,
                         xe::cache_hint::cached, 16, uint32_t>(ku, boff);
      acc = dpas<8, MT, float, float, bf16, bf16>(acc, b, qt[kt]);
    }
    S[g] = acc * sl2;
    if constexpr (MASKED) {
      simd_mask<16> bad = trow >= (uint32_t)limit;
#pragma unroll
      for (int m = 0; m < MT; m++) {
        simd<float, 16> row = S[g].template select<16, 1>(m * 16);
        row.merge(simd<float, 16>(NEG), bad);
        S[g].template select<16, 1>(m * 16) = row;
      }
    }
  }

  // ---- online softmax (exp2 domain) ----
  simd<float, MT * 16> Mx = S[0];
  if constexpr (G > 1) {  // G == 1: S[0] is already the max (no empty loop instantiated)
#pragma unroll
    for (int g = 1; g < G; g++) Mx = esimd::max<float, MT * 16>(Mx, S[g]);
  }
  simd<float, MT> tmax;
#pragma unroll
  for (int m = 0; m < MT; m++) {
    simd<float, 16> r = Mx.template select<16, 1>(m * 16);
    tmax[m] = hmax<float, float, 16>(r);
  }
  simd<float, MT> new_max = esimd::max<float, MT>(rmax, tmax);
  simd<float, MT> corr = esimd::exp2<float, MT>(rmax - new_max);
  rmax = new_max;

  simd<bf16, MT * 16> Pb[G];
#pragma unroll
  for (int m = 0; m < MT; m++) {
    simd<float, 16> psum = 0.0f;
#pragma unroll
    for (int g = 0; g < G; g++) {
      simd<float, 16> p = esimd::exp2<float, 16>(S[g].template select<16, 1>(m * 16) - new_max[m]);
      psum += p;
      Pb[g].template select<16, 1>(m * 16) = p;
    }
    lsum.template select<16, 1>(m * 16) = lsum.template select<16, 1>(m * 16) * corr[m] + psum;
  }
#pragma unroll
  for (int ot = 0; ot < OS; ot++) {
#pragma unroll
    for (int m = 0; m < MT; m++)
      O[ot].template select<16, 1>(m * 16) = O[ot].template select<16, 1>(m * 16) * corr[m];
  }

  // ---- PV ----
#pragma unroll
  for (int ot = 0; ot < OS; ot++) {
#pragma unroll
    for (int g = 0; g < G; g++) {
      vpay.set_x(ot * 16);
      vpay.set_y(tok0 + g * 16);
      auto vu16 = xe::lsc_load_2d<uint16_t, 16, 16, 1, false, true, xe::cache_hint::cached,
                                  xe::cache_hint::cached>(vpay);
      simd<bf16, 16 * 16> vb;
      vb.template bit_cast_view<uint16_t>() = vu16;
      O[ot] = dpas<8, MT, float, float, bf16, bf16>(O[ot], vb, Pb[g]);
    }
  }
}


// ============ SLM cooperative-publish path (USE_SLM) ==========================
// SLM per buffer: G*16 K images (512 B each) then G*16 V images (512 B each).
constexpr uint32_t K_IMG_BYTES = 512;
template <int G> constexpr uint32_t slm_buf_bytes() { return (uint32_t)G * 2u * 16u * K_IMG_BYTES; }
template <int G> constexpr uint32_t slm_v_base() { return (uint32_t)G * 16u * K_IMG_BYTES; }

// Thread t (of 8) fetches K images kt in {2t,2t+1} and V images ot in {2t,2t+1} for each tile g.
template <int G, bool MASKED>
ESIMD_INLINE void load_imgs(simd<uint32_t, 128> (&ki)[2 * G], simd<uint16_t, 256> (&vi)[2 * G],
                            const uint32_t* ku,
                            xe::config_2d_mem_access<uint16_t, 16, 16, 1>& vpay,
                            int tok0, int seq_k, int t) {
  simd<uint32_t, 16> iota16;
#pragma unroll
  for (int i = 0; i < 16; i++) iota16[i] = (uint32_t)i;
#pragma unroll
  for (int g = 0; g < G; g++) {
    const int tok = tok0 + g * 16;
    simd<uint32_t, 16> trow = iota16 + (uint32_t)tok;
    simd<uint32_t, 16> tadr = trow;
    if constexpr (MASKED) tadr = esimd::min<uint32_t, 16>(trow, (uint32_t)(seq_k - 1));
    const simd<uint32_t, 16> boff0 = tadr * 512u;
#pragma unroll
    for (int j = 0; j < 2; j++) {
      const int kt = 2 * t + j;
      simd<uint32_t, 16> boff = boff0 + (uint32_t)(kt * 32);
      ki[g * 2 + j] = xe::lsc_gather<uint32_t, 8, xe::lsc_data_size::u32, xe::cache_hint::cached,
                                     xe::cache_hint::cached, 16, uint32_t>(ku, boff);
    }
#pragma unroll
    for (int j = 0; j < 2; j++) {
      const int ot = 2 * t + j;
      vpay.set_x(ot * 16);
      vpay.set_y(tok);
      vi[g * 2 + j] = xe::lsc_load_2d<uint16_t, 16, 16, 1, false, true, xe::cache_hint::cached,
                                      xe::cache_hint::cached>(vpay);
    }
  }
}

template <int G>
ESIMD_INLINE void store_imgs(uint32_t buf, const simd<uint32_t, 128> (&ki)[2 * G],
                             const simd<uint16_t, 256> (&vi)[2 * G], int t) {
#pragma unroll
  for (int g = 0; g < G; g++) {
#pragma unroll
    for (int j = 0; j < 2; j++) {
      const uint32_t img = (uint32_t)(g * 16 + 2 * t + j) * K_IMG_BYTES;
      slm_block_store<uint32_t, 128>(buf + img, ki[g * 2 + j]);
      slm_block_store<uint16_t, 256>(buf + slm_v_base<G>() + img, vi[g * 2 + j]);
    }
  }
}

// one online-softmax group of G tiles, B operands read from SLM buffer at byte offset `buf`
constexpr int QN = (Q_SRC == 0) ? KS : 1;
struct QCtx {
  uint32_t qslm;          // Q_SRC=1: SLM byte offset of this thread's Q image (KS * 256 B)
  const uint16_t* qrows;  // Q_SRC=2: q_b + kvh*rows*HD
  int t, rows;
};

ESIMD_INLINE simd<bf16, MT * 16> get_q(const simd<bf16, MT * 16> (&qt)[QN], const QCtx& qc, int kt) {
  if constexpr (Q_SRC == 0) {
    return qt[kt];
  } else if constexpr (Q_SRC == 1) {
    simd<bf16, MT * 16> a;
    a.template bit_cast_view<uint16_t>() = slm_block_load<uint16_t, MT * 16>(qc.qslm + (uint32_t)kt * 256u);
    return a;
  } else {
    simd<bf16, MT * 16> a;
#pragma unroll
    for (int m = 0; m < MT; m++) {
      int r = qc.t * MT + m;
      if (r > qc.rows - 1) r = qc.rows - 1;
      simd<uint16_t, 16> raw = block_load<uint16_t, 16>(qc.qrows + (size_t)r * HD + kt * 16);
      a.template bit_cast_view<uint16_t>().template select<16, 1>(m * 16) = raw;
    }
    return a;
  }
}

template <int G, bool MASKED>
ESIMD_INLINE void do_group_slm(const simd<bf16, MT * 16> (&qt)[QN], const QCtx& qc,
                               simd<float, MT * 16> (&O)[OS],
                               simd<float, MT * 16>& lsum,
                               simd<float, MT>& rmax,
                               uint32_t buf, int tok0, int limit, float sl2) {
  simd<float, MT * 16> S[G];
  simd<uint32_t, 16> iota16;
#pragma unroll
  for (int i = 0; i < 16; i++) iota16[i] = (uint32_t)i;

#pragma unroll
  for (int g = 0; g < G; g++) {
    simd<float, MT * 16> acc = 0.0f;
#pragma unroll
    for (int kt = 0; kt < KS; kt++) {
      simd<bf16, 16 * 16> b;
      b.template bit_cast_view<uint32_t>() =
          slm_block_load<uint32_t, 128>(buf + (uint32_t)(g * 16 + kt) * K_IMG_BYTES);
      acc = dpas<8, MT, float, float, bf16, bf16>(acc, b, get_q(qt, qc, kt));
    }
    S[g] = acc * sl2;
    if constexpr (MASKED) {
      simd<uint32_t, 16> trow = iota16 + (uint32_t)(tok0 + g * 16);
      simd_mask<16> bad = trow >= (uint32_t)limit;
#pragma unroll
      for (int m = 0; m < MT; m++) {
        simd<float, 16> row = S[g].template select<16, 1>(m * 16);
        row.merge(simd<float, 16>(NEG), bad);
        S[g].template select<16, 1>(m * 16) = row;
      }
    }
  }

  simd<float, MT * 16> Mx = S[0];
  if constexpr (G > 1) {  // G == 1: S[0] is already the max (no empty loop instantiated)
#pragma unroll
    for (int g = 1; g < G; g++) Mx = esimd::max<float, MT * 16>(Mx, S[g]);
  }
  simd<float, MT> tmax;
#pragma unroll
  for (int m = 0; m < MT; m++) {
    simd<float, 16> r = Mx.template select<16, 1>(m * 16);
    tmax[m] = hmax<float, float, 16>(r);
  }
  simd<float, MT> new_max = esimd::max<float, MT>(rmax, tmax);
  simd<float, MT> corr = esimd::exp2<float, MT>(rmax - new_max);
  rmax = new_max;

  simd<bf16, MT * 16> Pb[G];
#pragma unroll
  for (int m = 0; m < MT; m++) {
    simd<float, 16> psum = 0.0f;
#pragma unroll
    for (int g = 0; g < G; g++) {
      simd<float, 16> p = esimd::exp2<float, 16>(S[g].template select<16, 1>(m * 16) - new_max[m]);
      psum += p;
      Pb[g].template select<16, 1>(m * 16) = p;
    }
    lsum.template select<16, 1>(m * 16) = lsum.template select<16, 1>(m * 16) * corr[m] + psum;
  }
#pragma unroll
  for (int ot = 0; ot < OS; ot++) {
#pragma unroll
    for (int m = 0; m < MT; m++)
      O[ot].template select<16, 1>(m * 16) = O[ot].template select<16, 1>(m * 16) * corr[m];
  }

#pragma unroll
  for (int ot = 0; ot < OS; ot++) {
#pragma unroll
    for (int g = 0; g < G; g++) {
      simd<bf16, 16 * 16> vb;
      vb.template bit_cast_view<uint16_t>() =
          slm_block_load<uint16_t, 256>(buf + slm_v_base<G>() + (uint32_t)(g * 16 + ot) * K_IMG_BYTES);
      O[ot] = dpas<8, MT, float, float, bf16, bf16>(O[ot], vb, Pb[g]);
    }
  }
}

// WG-uniform walk of one chunk with cooperative SLM publish. All 8 threads execute identical
// barrier sequences (ng / nfull depend only on tok_begin/tok_end, which are WG-uniform).
[[maybe_unused]] ESIMD_INLINE void slm_fence_before_arrive() {
#if FENCE_GLOBAL
  esimd::fence<esimd::fence_mask::global_coherent_fence | esimd::fence_mask::local_barrier>();
#else
  esimd::fence<esimd::fence_mask::local_barrier>();
#endif
}
[[maybe_unused]] ESIMD_INLINE void nb_arrive() { __esimd_nbarrier_arrive(0, 0, 8, 8); }
[[maybe_unused]] ESIMD_INLINE void nb_wait() { __esimd_nbarrier(0, 0, 8); }

template <int G>
ESIMD_INLINE void walk_slm(const simd<bf16, MT * 16> (&qt)[QN], const QCtx& qc,
                           simd<float, MT * 16> (&O)[OS],
                           simd<float, MT * 16>& lsum,
                           simd<float, MT>& rmax,
                           const uint32_t* ku,
                           xe::config_2d_mem_access<uint16_t, 16, 16, 1>& vpay,
                           int tok_begin, int tok_end, int seq_k, int t, float sl2) {
  constexpr int GRAN = 16 * G;
  constexpr uint32_t BB = slm_buf_bytes<G>();
  const int ntok = tok_end - tok_begin;
  const int nfull = ntok / GRAN;
  const int ng = (ntok + GRAN - 1) / GRAN;
  simd<uint32_t, 128> ki[2 * G];
  simd<uint16_t, 256> vi[2 * G];

#if PIPE
  // Register-held lookahead: staging regs hold group i+1 (in flight) during compute(i); stored to
  // slot (i+1)&1 after compute(i); the loads of group i+2 are issued right after the publish sync.
  if (0 < nfull) load_imgs<G, false>(ki, vi, ku, vpay, tok_begin, seq_k, t);
  else           load_imgs<G, true>(ki, vi, ku, vpay, tok_begin, seq_k, t);
  store_imgs<G>(0, ki, vi, t);
#if SPLIT_BARRIER
  slm_fence_before_arrive();
  nb_arrive();
  nb_wait();
#else
  barrier();
#endif
  if (1 < ng) {
    if (1 < nfull) load_imgs<G, false>(ki, vi, ku, vpay, tok_begin + GRAN, seq_k, t);
    else           load_imgs<G, true>(ki, vi, ku, vpay, tok_begin + GRAN, seq_k, t);
  }
  for (int i = 0; i < nfull; i++) {
    const int ni = i + 1;
    do_group_slm<G, false>(qt, qc, O, lsum, rmax, (uint32_t)(i & 1) * BB, tok_begin + i * GRAN, tok_end, sl2);
    if (ni < ng) store_imgs<G>((uint32_t)(ni & 1) * BB, ki, vi, t);
    const int n2 = i + 2;
#if SPLIT_BARRIER
    slm_fence_before_arrive();
    nb_arrive();
    if (n2 < ng) {
      if (n2 < nfull) load_imgs<G, false>(ki, vi, ku, vpay, tok_begin + n2 * GRAN, seq_k, t);
      else            load_imgs<G, true>(ki, vi, ku, vpay, tok_begin + n2 * GRAN, seq_k, t);
    }
    nb_wait();
#else
    barrier();
    if (n2 < ng) {
      if (n2 < nfull) load_imgs<G, false>(ki, vi, ku, vpay, tok_begin + n2 * GRAN, seq_k, t);
      else            load_imgs<G, true>(ki, vi, ku, vpay, tok_begin + n2 * GRAN, seq_k, t);
    }
#endif
  }
  if (ng > nfull)
    do_group_slm<G, true>(qt, qc, O, lsum, rmax, (uint32_t)(nfull & 1) * BB, tok_begin + nfull * GRAN, tok_end, sl2);
#else
  // node-4 schedule (load -> store -> compute -> barrier)
  if (0 < nfull) load_imgs<G, false>(ki, vi, ku, vpay, tok_begin, seq_k, t);
  else           load_imgs<G, true>(ki, vi, ku, vpay, tok_begin, seq_k, t);
  store_imgs<G>(0, ki, vi, t);
  barrier();
  for (int i = 0; i < nfull; i++) {
    const int ni = i + 1;
    if (ni < ng) {
      if (ni < nfull) load_imgs<G, false>(ki, vi, ku, vpay, tok_begin + ni * GRAN, seq_k, t);
      else            load_imgs<G, true>(ki, vi, ku, vpay, tok_begin + ni * GRAN, seq_k, t);
      store_imgs<G>((uint32_t)(ni & 1) * BB, ki, vi, t);
    }
    do_group_slm<G, false>(qt, qc, O, lsum, rmax, (uint32_t)(i & 1) * BB, tok_begin + i * GRAN, tok_end, sl2);
    barrier();
  }
  if (ng > nfull)
    do_group_slm<G, true>(qt, qc, O, lsum, rmax, (uint32_t)(nfull & 1) * BB, tok_begin + nfull * GRAN, tok_end, sl2);
#endif
}

// WG-cooperative prefetch of one group's K and V rows: thread t takes rows t, t+8, ...
// Each row is 512 B (K row, V row). Targets clamped to the WG chunk end (<= seq_k) - 1.
template <int G>
ESIMD_INLINE void pf_group(const uint16_t* kh, const uint16_t* vh, int tok0, int tok_end, int t) {
  constexpr int GRAN = 16 * G;
  constexpr xe::cache_hint L1H = PF_CACHE ? xe::cache_hint::uncached : xe::cache_hint::cached;
  if (tok0 >= tok_end) return;
#pragma unroll
  for (int j = 0; j < GRAN / 8; j++) {
    int row = tok0 + j * 8 + t;
    row = row < tok_end - 1 ? row : tok_end - 1;
    xe::lsc_prefetch<uint64_t, 64, xe::lsc_data_size::default_size, L1H, xe::cache_hint::cached>(
        reinterpret_cast<const uint64_t*>(kh + (size_t)row * HD));
    xe::lsc_prefetch<uint64_t, 64, xe::lsc_data_size::default_size, L1H, xe::cache_hint::cached>(
        reinterpret_cast<const uint64_t*>(vh + (size_t)row * HD));
  }
}

} // namespace

// ---- persistent scratch ----------------------------------------------------
static float* g_scr_o = nullptr;   // [n_kv][MAX_CHUNKS][rows][256]
static float* g_scr_m = nullptr;   // [n_kv][MAX_CHUNKS][64]
static float* g_scr_l = nullptr;   // [n_kv][MAX_CHUNKS][64]
static size_t g_scr_o_cap = 0, g_scr_ml_cap = 0;
// Heap-held and intentionally never deleted: a namespace-scope `sycl::context` object would be
// default-constructed at DLL load (default-selector context; throws with no device) and destroyed
// at DLL unload after the SYCL runtime may already be torn down.
static sycl::context* g_scr_ctx = nullptr;

// Single-threaded host contract (same as attention_noncausal.cpp's file-static scratch): callers
// submit on the engine's active in-order queue from one host thread.
static int ensure_scratch(sycl::queue& q, int n_kv, int rows) {
  size_t o_need = (size_t)n_kv * MAX_CHUNKS * rows * HD;
  size_t ml_need = (size_t)n_kv * MAX_CHUNKS * 64;
  if (g_scr_ctx && *g_scr_ctx != q.get_context()) {  // different context: drop (old buffers leaked)
    g_scr_o = g_scr_m = g_scr_l = nullptr; g_scr_o_cap = g_scr_ml_cap = 0;
    delete g_scr_ctx; g_scr_ctx = nullptr;
  }
  if (o_need > g_scr_o_cap) {
    if (g_scr_o) { q.wait(); sycl::free(g_scr_o, q); }
    g_scr_o = sycl::malloc_device<float>(o_need, q);
    g_scr_o_cap = g_scr_o ? o_need : 0;
  }
  if (ml_need > g_scr_ml_cap) {
    if (g_scr_m) { q.wait(); sycl::free(g_scr_m, q); sycl::free(g_scr_l, q); }
    g_scr_m = sycl::malloc_device<float>(ml_need, q);
    g_scr_l = sycl::malloc_device<float>(ml_need, q);
    g_scr_ml_cap = (g_scr_m && g_scr_l) ? ml_need : 0;
  }
  if (!g_scr_ctx) g_scr_ctx = new sycl::context(q.get_context());
  return (g_scr_o && g_scr_m && g_scr_l) ? 0 : -1;
}

// ---- host entry ------------------------------------------------------------
// q_b  : bf16 [n_q_heads, seq_q, 256]       k/v : bf16, head h at + h*kv_head_stride_elems, row stride 256
// dst  : f32  [n_q_heads, seq_q, 256]
// returns 0 ok, 1 shape not supported.
static int gqa_nc_native(sycl::queue& q, const uint16_t* q_b, const uint16_t* k, const uint16_t* v,
                         float* dst, int seq_q, int seq_k, int n_q, int n_kv, int head_dim,
                         float scale, long long kv_head_stride_elems) {
  if (head_dim != HD || n_kv <= 0 || n_q % n_kv != 0 || seq_k <= 0 || seq_q <= 0) return 1;
  const int group = n_q / n_kv;
  const int rows = group * seq_q;
  if (rows > 64 || rows <= 0) return 1;
  if (ensure_scratch(q, n_kv, rows) != 0) return 1;
  constexpr int G = GROUP_TILES;
  constexpr int GRAN = 16 * G;
  const int nthr = (rows + MT - 1) / MT;
  // CHUNKS_PER_HEAD_TARGET is a compile-time tunable checked here, and seq_k >= 1 makes
  // (seq_k + 63) / 64 >= 1, so nc_t is in [1, MAX_CHUNKS] with one two-operand min (no
  // initializer_list min, no runtime clamp).
  static_assert(CHUNKS_PER_HEAD_TARGET >= 1 && CHUNKS_PER_HEAD_TARGET <= MAX_CHUNKS,
                "CHUNKS_PER_HEAD_TARGET must be in [1, MAX_CHUNKS]");
  const int nc_t = std::min<int>(CHUNKS_PER_HEAD_TARGET, (seq_k + 63) / 64);
  int chunk_len = (seq_k + nc_t - 1) / nc_t;
  chunk_len = (chunk_len + GRAN - 1) / GRAN * GRAN;
  const int nc = (seq_k + chunk_len - 1) / chunk_len;

  float* o_scr = g_scr_o; float* m_scr = g_scr_m; float* l_scr = g_scr_l;
  const float sl2 = scale * LOG2E;
  const long long kvs = kv_head_stride_elems;

  // ---------------- phase 1 ----------------
  const bool use_slm = (USE_SLM != 0) && (nthr == 8);
  constexpr uint32_t RING_BYTES = slm_buf_bytes<GROUP_TILES>() * 2u;
  constexpr uint32_t SLM_BYTES = RING_BYTES + (Q_SRC == 1 ? 8u * KS * 256u : 0u);
  auto launch1 = [&](auto slm_tag) {
  constexpr bool SLMP = decltype(slm_tag)::value;
  q.submit([&](sycl::handler& cgh) {
    cgh.parallel_for(
        sycl::nd_range<3>(sycl::range<3>((size_t)n_kv, (size_t)nc, (size_t)nthr),
                          sycl::range<3>(1, 1, (size_t)nthr)),
        [=](sycl::nd_item<3> ndi) SYCL_ESIMD_KERNEL {
          if constexpr (SLMP) { slm_init<SLM_BYTES>();
#if PIPE && SPLIT_BARRIER
            __esimd_nbarrier_init(1);
#endif
          }
          const int kvh = (int)ndi.get_group(0);
          const int c = (int)ndi.get_group(1);
          const int t = (int)ndi.get_local_id(2);
          const int tok_begin = c * chunk_len;
          const int tok_end = std::min(tok_begin + chunk_len, seq_k);
          const int ntok = tok_end - tok_begin;

          const uint32_t* ku = reinterpret_cast<const uint32_t*>(k + (size_t)kvh * (size_t)kvs);
          const uint16_t* vh = v + (size_t)kvh * (size_t)kvs;

          // Q A operand (Q_SRC: 0 GRF, 1 SLM image published once per thread, 2 global per kt)
          constexpr bool QGRF = (!SLMP) || (Q_SRC == 0);
          simd<bf16, MT * 16> qt[QGRF ? KS : 1];
          QCtx qc;
          qc.t = t; qc.rows = rows;
          qc.qslm = RING_BYTES + (uint32_t)t * (KS * 256u);
          qc.qrows = q_b + (size_t)kvh * rows * HD;
          if constexpr (QGRF || Q_SRC == 1) {
            simd<bf16, MT * 16> qtmp[KS];
#pragma unroll
            for (int m = 0; m < MT; m++) {
              int r = t * MT + m;
              if (r > rows - 1) r = rows - 1;
              const uint16_t* qp = q_b + ((size_t)kvh * rows + r) * HD;
#pragma unroll
              for (int kt = 0; kt < KS; kt++) {
                simd<uint16_t, 16> raw = block_load<uint16_t, 16>(qp + kt * 16);
                qtmp[kt].template bit_cast_view<uint16_t>().template select<16, 1>(m * 16) = raw;
              }
            }
            if constexpr (QGRF) {
#pragma unroll
              for (int kt = 0; kt < KS; kt++) qt[kt] = qtmp[kt];
            } else {
#pragma unroll
              for (int kt = 0; kt < KS; kt++)
                slm_block_store<uint16_t, MT * 16>(qc.qslm + (uint32_t)kt * 256u,
                                                   qtmp[kt].template bit_cast_view<uint16_t>());
              esimd::fence<esimd::fence_mask::local_barrier>();
            }
          }

          simd<float, MT * 16> O[OS];
#pragma unroll
          for (int ot = 0; ot < OS; ot++) O[ot] = 0.0f;
          simd<float, MT * 16> lsum = 0.0f;
          simd<float, MT> rmax = NEG;

          xe::config_2d_mem_access<uint16_t, 16, 16, 1> vpay(const_cast<uint16_t*>(vh),
                                                              (uint32_t)(HD * 2) - 1u,
                                                              (uint32_t)seq_k - 1u,
                                                              (uint32_t)(HD * 2) - 1u, 0, 0);

          const int nfull = ntok / GRAN;
          if constexpr (SLMP) {
            walk_slm<G>(qt, qc, O, lsum, rmax, ku, vpay, tok_begin, tok_end, seq_k, t, sl2);
          } else {
          const uint16_t* kh16 = k + (size_t)kvh * (size_t)kvs;
#if PF_DIST > 0
#pragma unroll
          for (int d = 0; d < PF_DIST; d++) pf_group<G>(kh16, vh, tok_begin + d * GRAN, tok_end, t);
#endif
          for (int i = 0; i < nfull; i++) {
#if PF_DIST > 0
            pf_group<G>(kh16, vh, tok_begin + (i + PF_DIST) * GRAN, tok_end, t);
#endif
            do_group<G, false>(qt, O, lsum, rmax, ku, vpay, tok_begin + i * GRAN, tok_end, seq_k, sl2);
          }
          if (ntok - nfull * GRAN > 0)
            do_group<G, true>(qt, O, lsum, rmax, ku, vpay, tok_begin + nfull * GRAN, tok_end, seq_k, sl2);
          }

          // row sums
          simd<float, MT> lrow;
#pragma unroll
          for (int m = 0; m < MT; m++) {
            simd<float, 16> r16 = lsum.template select<16, 1>(m * 16);
            lrow[m] = reduce<float>(r16, std::plus<>());
          }
          const size_t mlbase = ((size_t)kvh * MAX_CHUNKS + c) * 64 + (size_t)t * MT;
          block_store<float, MT>(m_scr + mlbase, rmax);
          block_store<float, MT>(l_scr + mlbase, lrow);

          // partial O (real rows only)
#pragma unroll
          for (int m = 0; m < MT; m++) {
            const int r = t * MT + m;
            if (r < rows) {
              float* op = o_scr + (((size_t)kvh * MAX_CHUNKS + c) * rows + r) * HD;
#pragma unroll
              for (int ot = 0; ot < OS; ot++)
                block_store<float, 16>(op + ot * 16, O[ot].template select<16, 1>(m * 16));
            }
          }
        });
  });
  };
  if (use_slm) launch1(std::true_type{}); else launch1(std::false_type{});

  // ---------------- phase 2 ----------------
  constexpr int DS = HD / P2_DSLICES;
  q.submit([&](sycl::handler& cgh) {
    cgh.parallel_for(
        sycl::nd_range<2>(sycl::range<2>((size_t)n_kv * rows, (size_t)P2_DSLICES), sycl::range<2>(1, 1)),
        [=](sycl::nd_item<2> ndi) SYCL_ESIMD_KERNEL {
          const int row = (int)ndi.get_group(0);
          const int ds = (int)ndi.get_group(1);
          const int kvh = row / rows;
          const int r = row - kvh * rows;
          simd<uint32_t, MAX_CHUNKS> cidx;
#pragma unroll
          for (int i = 0; i < MAX_CHUNKS; i++) cidx[i] = (uint32_t)i;
          simd_mask<MAX_CHUNKS> dead = cidx >= (uint32_t)nc;
          simd<uint32_t, MAX_CHUNKS> cc = esimd::min<uint32_t, MAX_CHUNKS>(cidx, (uint32_t)(nc - 1));
          simd<uint32_t, MAX_CHUNKS> offs = (((uint32_t)kvh * MAX_CHUNKS + cc) * 64u + (uint32_t)r) * 4u;
          // Explicit all-on mask + zero pass_thru: the offsets-only overload feeds an undefined pass_thru.
          simd<float, MAX_CHUNKS> mv = gather<float, MAX_CHUNKS>(m_scr, offs, simd_mask<MAX_CHUNKS>(1),
                                                                 simd<float, MAX_CHUNKS>(0.0f));
          simd<float, MAX_CHUNKS> lv = gather<float, MAX_CHUNKS>(l_scr, offs, simd_mask<MAX_CHUNKS>(1),
                                                                 simd<float, MAX_CHUNKS>(0.0f));
          mv.merge(simd<float, MAX_CHUNKS>(NEG), dead);
          const float M = hmax<float, float, MAX_CHUNKS>(mv);
          simd<float, MAX_CHUNKS> w = esimd::exp2<float, MAX_CHUNKS>(mv - M);
          simd<float, MAX_CHUNKS> wl = w * lv;
          wl.merge(simd<float, MAX_CHUNKS>(0.0f), dead);
          const float den = reduce<float>(wl, std::plus<>());
          const float inv = den > 0.0f ? 1.0f / den : 0.0f;
          simd<float, DS> acc = 0.0f;
          for (int cI = 0; cI < nc; cI++) {
            const float wc = w[cI];
            const float* op = o_scr + (((size_t)kvh * MAX_CHUNKS + cI) * rows + r) * HD + ds * DS;
            simd<float, DS> pv = block_load<float, DS>(op);
            acc += pv * wc;
          }
          acc = acc * inv;
          block_store<float, DS>(dst + (size_t)row * HD + ds * DS, acc);
        });
  });
  return 0;
}

// Exported production entry (LGRF DLL). Uses the main DLL's active in-order queue; no host sync.
// Returns 0 ok, 1 shape unsupported / scratch alloc failure (caller falls back to repeat_kv + oneDNN path).
extern "C" __declspec(dllimport) void* laiath_get_active_queue_ptr(void);

extern "C" __declspec(dllexport) int laiath_esimd_gqa_nc_native(
    const uint16_t* q_b, const uint16_t* k, const uint16_t* v, float* dst,
    int seq_q, int seq_k, int n_q_heads, int n_kv_heads, int head_dim, float scale,
    long long kv_head_stride_elems) {
  void* ptr = laiath_get_active_queue_ptr();
  if (!ptr) {
    std::fprintf(stderr, "[GQA-NC-NATIVE] FATAL: main DLL active queue is null\n");
    std::abort();
  }
  sycl::queue& q = *reinterpret_cast<sycl::queue*>(ptr);
  // No C++ exception may cross the extern "C" boundary into Rust. A throw after phase 1 was
  // submitted is still safe to fall back from: the fallback chain rewrites all of dst, and the
  // scratch is private to this kernel and fully rewritten (chunks < nc) by every call.
  try {
    return gqa_nc_native(q, q_b, k, v, dst, seq_q, seq_k, n_q_heads, n_kv_heads, head_dim, scale,
                         kv_head_stride_elems);
  } catch (const sycl::exception& e) {
    std::fprintf(stderr, "[GQA-NC-NATIVE] sycl error: %s (falling back)\n", e.what());
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[GQA-NC-NATIVE] std error: %s (falling back)\n", e.what());
  } catch (...) {
    std::fprintf(stderr, "[GQA-NC-NATIVE] unknown exception (falling back)\n");
  }
  return 1;
}
