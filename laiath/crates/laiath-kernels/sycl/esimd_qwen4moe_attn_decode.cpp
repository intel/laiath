// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// qwen4moe decode sparse FA (GQA 8) + split-K combine in ONE launch (kernel_optimizer run
// q4m_s1p_attn_decode_r1, node 1; std GRF). Qwen4Moe only; new symbol only. Replaces, at m = 1,
// the decode call of laiath_qwen4moe_sparse_fa_m (sparse FA launch + combine launch) in
// forward/qwen4moe_attn.rs fa_indexer_decode; q_prep / score / select stay the existing
// laiath_qwen4exp_idx_* entries, called unchanged. Prefill keeps laiath_qwen4moe_sparse_fa_m.
//
// One 16-thread work-group per (kv head, 64-cell chunk of the selected list); each K/V row is
// read once for all 8 q heads of the GQA group. The split-K partials are combined in the SAME
// launch by the last-arriving work-group of each kv head (integer arrival ticket in `ctr`,
// combine in fixed chunk order): deterministic run to run, no float atomics.
//
// Layouts: q [n_heads, 256] f32; k_pool / v_pool paged bf16 (row stride kv_stride elements, kv
// head h at h*256), row(p) = (fa_rank*n_blocks + bt[p/64])*64 + p%64; sel = selected cells of
// laiath_qwen4exp_idx_select_m (runs of 4 consecutive cells, n_sel = 4*min(n_vis, top_g) +
// (pos+1)%4); out [n_heads, 256] f32.
// Scratch: part_acc f32 [n_heads, 33, 256]; part_ml f32 [n_heads, 128] (m at h*128+c, l at
// h*128+64+c); ctr u32 [n_kv * 16], zero-initialised ONCE by the caller (the last work-group of
// each kv head resets its entry to 0, so no per-call memset).
// Only GQA 8, head dim 256, page 64, top_g <= 512; anything else returns -4 without launching.
// Returns 0, -4 bad args, -1 SYCL / other exception.

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <limits>
#include "ffi.h"

extern sycl::queue& get_queue();

namespace {
namespace q4a {
using namespace sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::esimd;
#ifndef Q4M_AD_COMB_HB
#define Q4M_AD_COMB_HB 1
#endif
constexpr int HD = 256, CH = 64, NT = 16, GQA = 8, MAXC = 33, PAGE = 64;
constexpr uint32_t SLM_Q = 0, SLM_S = 8192, SLM_T = 8192 + 2048, SLM_TOTAL = 8192 + 2048 + 64;
constexpr float NEG_INF = -std::numeric_limits<float>::infinity();
constexpr auto UNC = sycl::ext::oneapi::experimental::properties{
    cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::write_back>};
constexpr auto UNCL = sycl::ext::oneapi::experimental::properties{
    cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::cached>};

template <int N>
ESIMD_INLINE simd<float, N> bf2f(simd<uint16_t, N> raw) {
  simd<uint32_t, N> u = convert<uint32_t>(raw);
  u = u << 16;
  return simd<float, N>(u.template bit_cast_view<float>());
}

struct Args {
  const float* q; const uint16_t* kp; const uint16_t* vp; const int32_t* bt; const int32_t* sel;
  float* out; float* pacc; float* pml; uint32_t* ctr;
  int fa_rank, n_blocks, kv_stride, pos, top_g, n_kv; float scale;
};

ESIMD_INLINE uint32_t row_of(const Args& a, int cell) {
  return (uint32_t)((a.fa_rank * a.n_blocks + a.bt[cell >> 6]) * PAGE + (cell & (PAGE - 1)));
}

ESIMD_INLINE void body(const Args& a, sycl::nd_item<1> it) {
  slm_init<SLM_TOTAL>();
  const int g = (int)it.get_group(0);
  const int t = (int)it.get_local_id(0);
  const int kvh = g % a.n_kv, c = g / a.n_kv;
  const int n_vis = (a.pos + 1) >> 2;
  const int ng = n_vis < a.top_g ? n_vis : a.top_g;
  const int n_sel = 4 * ng + ((a.pos + 1) & 3);
  const int nch = (n_sel + CH - 1) / CH;
  if (c >= nch) return;                       // WG-uniform, before any barrier
  const int jb = c * CH;
  const int ncell = (n_sel - jb) < CH ? (n_sel - jb) : CH;
  const int h0 = kvh * GQA;
  const size_t kvoff = (size_t)kvh * HD;

  // ---- Q (8 heads x 256 f32) -> SLM
  {
    const float* qp = a.q + (size_t)h0 * HD + t * 128;
    simd<float, 64> q0 = block_load<float, 64>(qp);
    simd<float, 64> q1 = block_load<float, 64>(qp + 64);
    slm_block_store<float, 64>(SLM_Q + t * 512, q0);
    slm_block_store<float, 64>(SLM_Q + t * 512 + 256, q1);
  }
  // ---- row bases of all 16 runs (one gather for sel, one for the block table)
  simd<uint32_t, 16> roff = simd<uint32_t, 16>(0, 16);                 // byte offset of sel[jb + 4r]
  simd<int32_t, 16> jr = jb + simd<int32_t, 16>(0, 4);
  simd_mask<16> rok = jr < n_sel;
  simd<int32_t, 16> cell = gather<int32_t, 16>(a.sel + jb, roff, rok, simd<int32_t, 16>(0));
  simd<uint32_t, 16> boff = (simd<uint32_t, 16>(cell) >> 6) << 2;
  simd<int32_t, 16> pg = gather<int32_t, 16>(a.bt, boff);
  simd<uint32_t, 16> rowv = simd<uint32_t, 16>((a.fa_rank * a.n_blocks + pg) * PAGE) + (simd<uint32_t, 16>(cell) & (PAGE - 1));
  uint32_t rv[16];
#pragma unroll
  for (int r = 0; r < 16; ++r) rv[r] = rowv[r];
  const int jk = jb + 4 * t;
  const uint32_t rk = rowv[t];
  simd<uint16_t, 256> kraw[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint16_t* p = a.kp + (size_t)(rk + i) * a.kv_stride + kvoff;
    kraw[i].template select<128, 1>(0) = block_load<uint16_t, 128>(p);
    kraw[i].template select<128, 1>(128) = block_load<uint16_t, 128>(p + 128);
  }
  barrier();                                   // Q visible

  // ---- scores s[h][cell]
  simd<float, 32> sc;
#pragma unroll
  for (int pr = 0; pr < 2; ++pr) {
    simd<float, 256> k0 = bf2f<256>(kraw[2 * pr]);
    simd<float, 256> k1 = bf2f<256>(kraw[2 * pr + 1]);
#pragma unroll 1
    for (int h = 0; h < GQA; ++h) {
      simd<float, 256> qh;
#pragma unroll
      for (int u = 0; u < 4; ++u) qh.template select<64, 1>(64 * u) = slm_block_load<float, 64>(SLM_Q + h * 1024 + u * 256);
      simd<float, 16> a0 = 0.f, a1 = 0.f, b0 = 0.f, b1 = 0.f;
#pragma unroll
      for (int i = 0; i < 16; i += 2) {
        a0 += qh.template select<16, 1>(16 * i) * k0.template select<16, 1>(16 * i);
        a1 += qh.template select<16, 1>(16 * (i + 1)) * k0.template select<16, 1>(16 * (i + 1));
        b0 += qh.template select<16, 1>(16 * i) * k1.template select<16, 1>(16 * i);
        b1 += qh.template select<16, 1>(16 * (i + 1)) * k1.template select<16, 1>(16 * (i + 1));
      }
      const float d0 = reduce<float>(a0 + a1, std::plus<>());
      const float d1 = reduce<float>(b0 + b1, std::plus<>());
      sc[h * 4 + 2 * pr] = (jk + 2 * pr < n_sel) ? d0 * a.scale : NEG_INF;
      sc[h * 4 + 2 * pr + 1] = (jk + 2 * pr + 1 < n_sel) ? d1 * a.scale : NEG_INF;
    }
  }
  simd<uint16_t, 16> vraw[CH];
#pragma unroll
  for (int r = 0; r < 16; ++r)
#pragma unroll
    for (int i = 0; i < 4; ++i)
      vraw[4 * r + i] = block_load<uint16_t, 16>(a.vp + (size_t)(rv[r] + i) * a.kv_stride + kvoff + 16 * t);
#pragma unroll
  for (int h = 0; h < GQA; ++h)
    slm_block_store<float, 4>(SLM_S + (h * 64 + 4 * t) * 4, sc.template select<4, 1>(h * 4));
  barrier();                                   // scores visible

  // ---- chunk softmax (redundant in every thread: deterministic, no second barrier)
  simd<float, GQA * CH> p;
  simd<float, GQA> mh, lh;
#pragma unroll
  for (int h = 0; h < GQA; ++h) {
    simd<float, CH> s = slm_block_load<float, CH>(SLM_S + h * CH * 4);
    const float m = hmax<float>(s);
    simd<float, CH> e = esx::exp(s - m);
    mh[h] = m; lh[h] = reduce<float>(e, std::plus<>());
    p.template select<CH, 1>(h * CH) = e;
  }

  // ---- PV: thread t owns d-slice [16t, 16t+16) of all 8 heads
  simd<float, GQA * 16> acc = 0.f;
#pragma unroll
  for (int cc = 0; cc < CH; ++cc) {
    if (cc < ncell) {                          // WG-uniform; only the last chunk can be partial
      simd<float, 16> v = bf2f<16>(vraw[cc]);
#pragma unroll
      for (int h = 0; h < GQA; ++h) { const float pj = p[h * CH + cc]; acc.template select<16, 1>(h * 16) += pj * v; }
    }
  }
  // ---- partial store
#pragma unroll
  for (int h = 0; h < GQA; ++h)
    block_store<float, 16>(a.pacc + ((size_t)(h0 + h) * MAXC + c) * HD + 16 * t, acc.template select<16, 1>(h * 16), UNC);
  if (t == 0) {
    simd<uint32_t, 16> off;
    simd<float, 16> val;
#pragma unroll
    for (int h = 0; h < 8; ++h) {
      off[2 * h] = (uint32_t)(((h0 + h) * 128 + c) * 4);
      off[2 * h + 1] = (uint32_t)(((h0 + h) * 128 + 64 + c) * 4);
      val[2 * h] = mh[h]; val[2 * h + 1] = lh[h];
    }
    scatter<float, 16>(a.pml, off, val, UNC);
  }
  // ---- ticket
  fence<memory_kind::global, fence_flush_op::none, fence_scope::gpu>();
  barrier();
  if (t == 0) {
    simd<uint32_t, 1> off((uint32_t)(kvh * 16));
    simd<uint32_t, 1> old = atomic_update<atomic_op::inc, uint32_t, 1>(a.ctr, off, simd_mask<1>(1));
    slm_block_store<uint32_t, 4>(SLM_T, simd<uint32_t, 4>(old[0]));
  }
  barrier();
  const uint32_t old = slm_block_load<uint32_t, 4>(SLM_T)[0];
  if (old != (uint32_t)(nch - 1)) return;      // WG-uniform
  if (t == 0) {
    simd<uint32_t, 1> off((uint32_t)(kvh * 16));
    atomic_update<atomic_op::store, uint32_t, 1>(a.ctr, off, simd<uint32_t, 1>(0u), simd_mask<1>(1));
  }
  // ---- combine (last WG of this kv head): fixed chunk order, HB heads' partial loads in flight together
  simd<int, CH> ci = simd<int, CH>(0, 1);
  simd_mask<CH> cv = ci < nch;
  constexpr int HB = Q4M_AD_COMB_HB;
#pragma unroll 1
  for (int hb = 0; hb < GQA; hb += HB) {
    simd<float, 16> pv[HB][MAXC];
#pragma unroll
    for (int x = 0; x < HB; ++x)
#pragma unroll
      for (int cc = 0; cc < MAXC; ++cc) {
        const int cq = cc < nch ? cc : nch - 1;
        // Explicit pred + zero pass_thru: the props-only overload feeds an undefined pass_thru.
        pv[x][cc] = block_load<float, 16>(a.pacc + ((size_t)(h0 + hb + x) * MAXC + cq) * HD + 16 * t,
                                          simd_mask<1>(1), simd<float, 16>(0.0f), UNCL);
      }
#pragma unroll
    for (int x = 0; x < HB; ++x) {
      const int hg = h0 + hb + x;
      simd<float, CH> m = block_load<float, CH>(a.pml + hg * 128, UNCL);
      simd<float, CH> l = block_load<float, CH>(a.pml + hg * 128 + 64, UNCL);
      m = merge(m, simd<float, CH>(NEG_INF), cv);
      l = merge(l, simd<float, CH>(0.f), cv);
      const float M = hmax<float>(m);
      simd<float, CH> w = esx::exp(m - M);
      const float L = reduce<float>(w * l, std::plus<>());
      simd<float, 16> o = 0.f;
#pragma unroll
      for (int cc = 0; cc < MAXC; ++cc) { const float wc = w[cc]; o += wc * pv[x][cc]; }
      o = o * (1.0f / L);
      block_store<float, 16>(a.out + (size_t)hg * HD + 16 * t, o);
    }
  }
}
} // namespace q4a
} // namespace

// returns 0 on success
extern "C" LAIATH_API
int laiath_qwen4moe_sparse_fa_gqa8_decode(
    const float* q, const uint16_t* k_pool, const uint16_t* v_pool, const int32_t* block_table,
    int fa_rank, int n_blocks, int page_size, int kv_stride, const int32_t* sel, int pos, int top_g,
    int n_heads, int n_kv, float scale, float* out, float* part_acc, float* part_ml, uint32_t* ctr)
{
  using namespace q4a;
  if (page_size != PAGE || n_kv <= 0 || n_heads != n_kv * GQA || kv_stride < n_kv * HD) return -4;
  if (top_g <= 0 || top_g > 512 || pos < 0 || n_blocks <= 0 || (pos / PAGE) >= n_blocks) return -4;
  try {
    auto& queue = get_queue();
    Args a{q, k_pool, v_pool, block_table, sel, out, part_acc, part_ml, ctr, fa_rank, n_blocks, kv_stride, pos, top_g, n_kv, scale};
    queue.submit([&](sycl::handler& h) {
      h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t)n_kv * MAXC * NT), sycl::range<1>(NT)),
                     [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { body(a, it); });
    });
    return 0;
  } catch (...) { std::fprintf(stderr, "[LAIATH] qwen4moe sparse fa gqa8 decode error\n"); return -1; }
}
