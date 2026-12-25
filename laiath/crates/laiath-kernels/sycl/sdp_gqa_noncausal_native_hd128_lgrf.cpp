// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// laiath_esimd_gqa_nc_native_hd128 (kernel_optimizer run mc5-dspark-draft-attn-hd128-t137, CHUNKS_PER_KV=12, GROUP_TILES=1)
#ifndef CHUNKS_PER_KV
#define CHUNKS_PER_KV 12
#endif
#ifndef GROUP_TILES
#define GROUP_TILES 1
#endif
// ============================================================================
// CANDIDATE node 1: GQA-native split-KV DPAS flash-decoding, head_dim 128
// (hd128 port of laiath_esimd_gqa_nc_native, sdp_gqa_noncausal_native_lgrf.cpp).
//
// Replaces repeat_kv(K), repeat_kv(V), gqa_attention_noncausal with TWO ESIMD
// launches (phase 1 KV walk, phase 2 fixed-order merge); K/V are read from the
// n_kv=2 cache exactly once per chunk; no expanded K/V, no f32 score round trip.
//
// Row r of kv head h <-> Q head h*group + r/seq_q, query r%seq_q; rows = group*seq_q
// (<= 128). Phase 1 grid = n_kv x n_chunks x nthr work-groups (nthr = ceil(rows/8)
// threads, one 8-row DPAS M-tile each, Q/O/max/sum in registers); all threads of a WG
// walk the same token range and share each 16*G-token K/V group through a double
// buffered SLM publish ring (cooperative load, one barrier per group, register held
// lookahead of the next group). Phase 2: deterministic fixed-order merge, no atomics.
//
// Tunables: CHUNKS_PER_KV (target chunks per kv head, compile-time default, host
// runtime value), GROUP_TILES (G: 16-token tiles per SLM stage; KV_TILE = 16*G).
// ============================================================================
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/common.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cmath>
#include <algorithm>

namespace esimd = sycl::ext::intel::esimd;
namespace xe = sycl::ext::intel::experimental::esimd;
using namespace sycl::ext::intel::esimd;
using namespace sycl::ext::intel::esimd::xmx;
using bf16 = sycl::ext::oneapi::bfloat16;

// KV_TILE = 16 * GROUP_TILES tokens per SLM stage (defaults at file top).
#ifndef MAX_CHUNKS
#define MAX_CHUNKS 64
#endif
#ifndef P2_DSLICES
#define P2_DSLICES 2
#endif
#ifndef SLOT_SEQ_Q
#define SLOT_SEQ_Q 7
#endif
#ifndef SLOT_SEQ_K
#define SLOT_SEQ_K 6045
#endif

namespace {

constexpr int HD = 128;
constexpr int KS = HD / 16;      // QK k-steps (8)
constexpr int OS = HD / 16;      // PV output N-tiles (8)
constexpr int MT = 8;            // DPAS M-tile rows
constexpr int MLR = 128;         // per-chunk m/l row stride (max rows)
constexpr float NEG = -1.0e30f;
constexpr float LOG2E = 1.4426950408889634f;
constexpr uint32_t IMG_BYTES = 512;  // one K^T VNNI image (16 tokens x 16 k) or V VNNI image (16 tok x 16 d)

template <int G> constexpr uint32_t slm_buf_bytes() { return (uint32_t)G * 2u * 8u * IMG_BYTES; }
template <int G> constexpr uint32_t slm_v_base() { return (uint32_t)G * 8u * IMG_BYTES; }

// Thread t fetches images e = t, t+nthr, ... (< 8*G) for both K and V of the group.
// image e = g*8 + j  (g = 16-token tile, j = k-step for K / d-tile for V)
template <int G, int JM, bool MASKED>
ESIMD_INLINE void load_imgs(simd<uint32_t, 128> (&ki)[JM], simd<uint16_t, 256> (&vi)[JM],
                            const uint32_t* ku,
                            xe::config_2d_mem_access<uint16_t, 16, 16, 1>& vpay,
                            int tok0, int seq_k, int t, int nthr) {
  simd<uint32_t, 16> iota16;
#pragma unroll
  for (int i = 0; i < 16; i++) iota16[i] = (uint32_t)i;
#pragma unroll
  for (int jj = 0; jj < JM; jj++) {
    const int e = t + jj * nthr;
    if (e < G * 8) {
      const int g = e >> 3;
      const int j = e & 7;
      const int tok = tok0 + g * 16;
      simd<uint32_t, 16> trow = iota16 + (uint32_t)tok;
      simd<uint32_t, 16> tadr = trow;
      if constexpr (MASKED) tadr = esimd::min<uint32_t, 16>(trow, (uint32_t)(seq_k - 1));
      const simd<uint32_t, 16> boff = tadr * 256u + (uint32_t)(j * 32);
      ki[jj] = xe::lsc_gather<uint32_t, 8, xe::lsc_data_size::u32, xe::cache_hint::cached,
                              xe::cache_hint::cached, 16, uint32_t>(ku, boff);
      vpay.set_x(j * 16);
      vpay.set_y(tok);
      vi[jj] = xe::lsc_load_2d<uint16_t, 16, 16, 1, false, true, xe::cache_hint::cached,
                               xe::cache_hint::cached>(vpay);
    }
  }
}

template <int G, int JM>
ESIMD_INLINE void store_imgs(uint32_t buf, const simd<uint32_t, 128> (&ki)[JM],
                             const simd<uint16_t, 256> (&vi)[JM], int t, int nthr) {
#pragma unroll
  for (int jj = 0; jj < JM; jj++) {
    const int e = t + jj * nthr;
    if (e < G * 8) {
      const uint32_t img = (uint32_t)e * IMG_BYTES;
      slm_block_store<uint32_t, 128>(buf + img, ki[jj]);
      slm_block_store<uint16_t, 256>(buf + slm_v_base<G>() + img, vi[jj]);
    }
  }
}

// one online-softmax group of G 16-token tiles, B operands read from SLM at byte offset `buf`
template <int G, bool MASKED>
ESIMD_INLINE void do_group_slm(const simd<bf16, MT * 16> (&qt)[KS],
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
          slm_block_load<uint32_t, 128>(buf + (uint32_t)(g * 8 + kt) * IMG_BYTES);
      acc = dpas<8, MT, float, float, bf16, bf16>(acc, b, qt[kt]);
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
  if constexpr (G > 1) {  // G == 1 (the default GROUP_TILES): S[0] is already the max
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
          slm_block_load<uint16_t, 256>(buf + slm_v_base<G>() + (uint32_t)(g * 8 + ot) * IMG_BYTES);
      O[ot] = dpas<8, MT, float, float, bf16, bf16>(O[ot], vb, Pb[g]);
    }
  }
}

// WG-uniform walk of one chunk with cooperative SLM publish and register-held lookahead.
// All threads of the WG execute identical barrier sequences (ng/nfull depend only on chunk bounds).
template <int G, int JM>
ESIMD_INLINE void walk_slm(const simd<bf16, MT * 16> (&qt)[KS],
                           simd<float, MT * 16> (&O)[OS],
                           simd<float, MT * 16>& lsum,
                           simd<float, MT>& rmax,
                           const uint32_t* ku,
                           xe::config_2d_mem_access<uint16_t, 16, 16, 1>& vpay,
                           int tok_begin, int tok_end, int seq_k, int t, int nthr, float sl2) {
  constexpr int GRAN = 16 * G;
  constexpr uint32_t BB = slm_buf_bytes<G>();
  const int ntok = tok_end - tok_begin;
  const int nfull = ntok / GRAN;
  const int ng = (ntok + GRAN - 1) / GRAN;
  simd<uint32_t, 128> ki[JM];
  simd<uint16_t, 256> vi[JM];

  if (0 < nfull) load_imgs<G, JM, false>(ki, vi, ku, vpay, tok_begin, seq_k, t, nthr);
  else           load_imgs<G, JM, true>(ki, vi, ku, vpay, tok_begin, seq_k, t, nthr);
  store_imgs<G, JM>(0, ki, vi, t, nthr);
  barrier();
  if (1 < ng) {
    if (1 < nfull) load_imgs<G, JM, false>(ki, vi, ku, vpay, tok_begin + GRAN, seq_k, t, nthr);
    else           load_imgs<G, JM, true>(ki, vi, ku, vpay, tok_begin + GRAN, seq_k, t, nthr);
  }
  for (int i = 0; i < nfull; i++) {
    const int ni = i + 1;
    do_group_slm<G, false>(qt, O, lsum, rmax, (uint32_t)(i & 1) * BB, tok_begin + i * GRAN, tok_end, sl2);
    if (ni < ng) store_imgs<G, JM>((uint32_t)(ni & 1) * BB, ki, vi, t, nthr);
    const int n2 = i + 2;
    barrier();
    if (n2 < ng) {
      if (n2 < nfull) load_imgs<G, JM, false>(ki, vi, ku, vpay, tok_begin + n2 * GRAN, seq_k, t, nthr);
      else            load_imgs<G, JM, true>(ki, vi, ku, vpay, tok_begin + n2 * GRAN, seq_k, t, nthr);
    }
  }
  if (ng > nfull)
    do_group_slm<G, true>(qt, O, lsum, rmax, (uint32_t)(nfull & 1) * BB, tok_begin + nfull * GRAN, tok_end, sl2);
}

} // namespace

// ---- persistent scratch ----------------------------------------------------
static float* g_scr_o = nullptr;   // [n_kv][MAX_CHUNKS][rows][HD]
static float* g_scr_m = nullptr;   // [n_kv][MAX_CHUNKS][MLR]
static float* g_scr_l = nullptr;   // [n_kv][MAX_CHUNKS][MLR]
static size_t g_scr_o_cap = 0, g_scr_ml_cap = 0;
static sycl::context* g_scr_ctx = nullptr;   // heap-held, never deleted at unload (see hd256 file)

static int ensure_scratch(sycl::queue& q, int n_kv, int rows) {
  size_t o_need = (size_t)n_kv * MAX_CHUNKS * rows * HD;
  size_t ml_need = (size_t)n_kv * MAX_CHUNKS * MLR;
  if (g_scr_ctx && *g_scr_ctx != q.get_context()) {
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

template <int JM>
static void launch_phase1(sycl::queue& q, const uint16_t* q_b, const uint16_t* k, const uint16_t* v,
                          int seq_k, int n_kv, int nc, int nthr, int rows, int chunk_len, float sl2,
                          long long kvs) {
  constexpr int G = GROUP_TILES;
  constexpr int GRAN = 16 * G;
  constexpr uint32_t SLM_BYTES = slm_buf_bytes<G>() * 2u;
  float* o_scr = g_scr_o; float* m_scr = g_scr_m; float* l_scr = g_scr_l;
  q.submit([&](sycl::handler& cgh) {
    cgh.parallel_for(
        sycl::nd_range<3>(sycl::range<3>((size_t)n_kv, (size_t)nc, (size_t)nthr),
                          sycl::range<3>(1, 1, (size_t)nthr)),
        [=](sycl::nd_item<3> ndi) SYCL_ESIMD_KERNEL {
          slm_init<SLM_BYTES>();
          const int kvh = (int)ndi.get_group(0);
          const int c = (int)ndi.get_group(1);
          const int t = (int)ndi.get_local_id(2);
          const int tok_begin = c * chunk_len;
          const int tok_end = std::min(tok_begin + chunk_len, seq_k);

          const uint32_t* ku = reinterpret_cast<const uint32_t*>(k + (size_t)kvh * (size_t)kvs);
          const uint16_t* vh = v + (size_t)kvh * (size_t)kvs;

          // Q A operand, resident in GRF for the whole chunk
          simd<bf16, MT * 16> qt[KS];
#pragma unroll
          for (int m = 0; m < MT; m++) {
            int r = t * MT + m;
            if (r > rows - 1) r = rows - 1;
            simd<uint16_t, HD> raw = block_load<uint16_t, HD>(q_b + ((size_t)kvh * rows + r) * HD);
#pragma unroll
            for (int kt = 0; kt < KS; kt++)
              qt[kt].template bit_cast_view<uint16_t>().template select<16, 1>(m * 16) =
                  raw.template select<16, 1>(kt * 16);
          }

          simd<float, MT * 16> O[OS];
#pragma unroll
          for (int ot = 0; ot < OS; ot++) O[ot] = 0.0f;
          simd<float, MT * 16> lsum = 0.0f;
          simd<float, MT> rmax = NEG;

          // V surface: height = seq_k so rows >= seq_k zero-fill (never read the NaN sentinels)
          xe::config_2d_mem_access<uint16_t, 16, 16, 1> vpay(const_cast<uint16_t*>(vh),
                                                              (uint32_t)(HD * 2) - 1u,
                                                              (uint32_t)seq_k - 1u,
                                                              (uint32_t)(HD * 2) - 1u, 0, 0);

          walk_slm<G, JM>(qt, O, lsum, rmax, ku, vpay, tok_begin, tok_end, seq_k, t, nthr, sl2);

          simd<float, MT> lrow;
#pragma unroll
          for (int m = 0; m < MT; m++) {
            simd<float, 16> r16 = lsum.template select<16, 1>(m * 16);
            lrow[m] = reduce<float>(r16, std::plus<>());
          }
          const size_t mlbase = ((size_t)kvh * MAX_CHUNKS + c) * MLR + (size_t)t * MT;
          block_store<float, MT>(m_scr + mlbase, rmax);
          block_store<float, MT>(l_scr + mlbase, lrow);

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
  (void)GRAN;
}

// q_b : bf16 [n_q_heads, seq_q, 128]    k/v : bf16, kv head h at + h*kv_head_stride_elems, row stride 128
// dst : f32  [n_q_heads, seq_q, 128]
// returns 0 ok, nonzero (no work submitted) on unsupported shape.
static int gqa_nc_native_hd128(sycl::queue& q, const uint16_t* q_b, const uint16_t* k, const uint16_t* v,
                               float* dst, int seq_q, int seq_k, int n_q, int n_kv, int head_dim,
                               float scale, long long kv_head_stride_elems) {
  if (head_dim != HD || n_kv <= 0 || n_q % n_kv != 0 || seq_k <= 0 || seq_q <= 0) return 1;
  const int group = n_q / n_kv;
  const int rows = group * seq_q;
  if (rows > MLR || rows <= 0) return 1;
  if (ensure_scratch(q, n_kv, rows) != 0) return 1;
  constexpr int G = GROUP_TILES;
  constexpr int GRAN = 16 * G;
  const int nthr = (rows + MT - 1) / MT;
  // CHUNKS_PER_KV is a compile-time tunable checked here, and seq_k >= 1 makes
  // (seq_k + 63) / 64 >= 1, so nc_t is in [1, MAX_CHUNKS] without a runtime clamp.
  static_assert(CHUNKS_PER_KV >= 1 && CHUNKS_PER_KV <= MAX_CHUNKS,
                "CHUNKS_PER_KV must be in [1, MAX_CHUNKS]");
  const int nc_t = std::min<int>(CHUNKS_PER_KV, (seq_k + 63) / 64);
  int chunk_len = (seq_k + nc_t - 1) / nc_t;
  chunk_len = (chunk_len + GRAN - 1) / GRAN * GRAN;
  const int nc = (seq_k + chunk_len - 1) / chunk_len;
  const float sl2 = scale * LOG2E;
  const long long kvs = kv_head_stride_elems;

  const int jm_need = (G * 8 + nthr - 1) / nthr;
  if (jm_need <= 1)      launch_phase1<1>(q, q_b, k, v, seq_k, n_kv, nc, nthr, rows, chunk_len, sl2, kvs);
  else if (jm_need <= 2) launch_phase1<2>(q, q_b, k, v, seq_k, n_kv, nc, nthr, rows, chunk_len, sl2, kvs);
  else if (jm_need <= 4) launch_phase1<4>(q, q_b, k, v, seq_k, n_kv, nc, nthr, rows, chunk_len, sl2, kvs);
  else return 1;  // rows < 16 (group < 16) unsupported: JM=8 spills

  // ---------------- phase 2: fixed-order merge ----------------
  float* o_scr = g_scr_o; float* m_scr = g_scr_m; float* l_scr = g_scr_l;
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
          simd<uint32_t, MAX_CHUNKS> offs = (((uint32_t)kvh * MAX_CHUNKS + cc) * (uint32_t)MLR + (uint32_t)r) * 4u;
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
// Returns 0 ok, nonzero (no work submitted / fallback) on unsupported shape or failure.
extern "C" __declspec(dllimport) void* laiath_get_active_queue_ptr(void);

extern "C" __declspec(dllexport) int laiath_esimd_gqa_nc_native_hd128(
    const uint16_t* q_b, const uint16_t* k, const uint16_t* v, float* dst,
    int seq_q, int seq_k, int n_q_heads, int n_kv_heads, int head_dim, float scale,
    long long kv_head_stride_elems) {
  void* ptr = laiath_get_active_queue_ptr();
  if (!ptr) {
    std::fprintf(stderr, "[GQA-NC-NATIVE-HD128] FATAL: main DLL active queue is null\n");
    std::abort();
  }
  sycl::queue& q = *reinterpret_cast<sycl::queue*>(ptr);
  try {
    return gqa_nc_native_hd128(q, q_b, k, v, dst, seq_q, seq_k, n_q_heads, n_kv_heads, head_dim,
                               scale, kv_head_stride_elems);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[GQA-NC-NATIVE-HD128] error: %s (falling back)\n", e.what());
  } catch (...) {
    std::fprintf(stderr, "[GQA-NC-NATIVE-HD128] unknown exception (falling back)\n");
  }
  return 1;
}
