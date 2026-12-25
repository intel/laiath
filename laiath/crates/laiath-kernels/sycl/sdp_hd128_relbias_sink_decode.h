// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Split-KV two-phase decode (q_len == 1) for the Inkling2-loop attention:
// HD 128, GQA 3 q heads per kv head, rel-pos bias (16-wide), sink logit,
// sliding window, paged (ring or identity) KV pool. Included by
// sdp_hd128_bf16_causal_lgrf.cpp (doubleGRF satellite TU; served through
// laiath_esimd_sdp_hd128_bf16_relbias_sink_paged_lgrf when q_len == 1) and by
// sdp_cascade_shared_lgrf.cpp (laiath_sdp_cascade_relbias_sink_paged_hd128, the
// n-row cascade that reuses phase1_core / phase2_body / make_plan bit for bit).
//
// Semantics are those of the EXT path of sdp_hd128_bf16_causal.h at q_len 1:
//   q_pos = kv_len - 1; score = q.k / sqrt(128) + bias(dist), bias =
//   rel_states[h] . rel_proj[dist] for 0 <= dist < rel_extent (0 otherwise);
//   key allowed iff dist < window (window 0 = all); softmax over [scores, sink]
//   with a zero-value sink; out = softmax.V * norm_alpha[h] (per channel).
//
// Phase 1: one ESIMD thread per (kv head, KV split of `spc` 16-row sub-pages);
//   K/V rows are read once for the 3 q heads of the kv head; online softmax in
//   the log2 domain; writes (acc, max, sum) partials.
// Phase 2: one thread per (q head, 32-channel quarter) merges the splits in
//   fixed order (no atomics: run-to-run bit-identical; the split count depends
//   only on kv_len, window and n_kv), folds in the sink, scales by norm_alpha.
//
// Scratch: one persistent device buffer sized for N_Q_MAX heads x S_CAP splits,
// allocated on first use on the shared queue (re-allocated only if the queue is
// replaced). Calls are serialised by the in-order queue, so reuse is safe.
#pragma once

#include <mutex>

namespace sdp_relbias_decode {

namespace es = sycl::ext::intel::esimd;

constexpr int HD = 128;
constexpr int G = 3;            // q heads per kv head
constexpr int N_REL = 16;       // rel_states / rel_proj width
constexpr int S_CAP = 512;      // max KV splits per head
constexpr int N_Q_MAX = 24;     // q heads the scratch is sized for
constexpr int CHUNK_TOKENS = 32;
constexpr float LOG2E_F = 1.4426950408889634f;
constexpr float QK_SCALE = 0.08838834764831845f * LOG2E_F;
constexpr float NEG_BIG = -3.0e38f;
constexpr size_t PART_OUT_FLOATS = (size_t)N_Q_MAX * S_CAP * HD;
constexpr size_t PART_MAX_FLOATS = (size_t)N_Q_MAX * S_CAP;

ESIMD_INLINE es::simd<float, HD> ld_bf16_row(const uint16_t* p) {
  es::simd<uint16_t, HD> r = es::block_load<uint16_t, HD>(p);
  es::simd<uint32_t, HD> w = r;
  w = w << 16;
  return w.template bit_cast_view<float>().read();
}

struct P1Args {
  const uint16_t* q; const uint16_t* kp; const uint16_t* vp;
  const int32_t* block_table; const float* rel_states; const float* rel_proj;
  float* part_out; float* part_max; float* part_sum;
  int32_t kv_len, lo, n_kv, page_size, rel_extent;
  int32_t sp_first, sp_total_end, spc;
};

// K/V row source of phase1_core: the 16 rows of one sub-page straight from the
// paged pool. `page(sp)` positions on sub-page sp; k(i)/v(i) return row 15 - i
// of it as f32; `page_end()` follows the sub-page's last V read. The cascade
// (sdp_cascade_shared_lgrf.cpp) supplies an SLM source with the same interface,
// so both paths run the one arithmetic below (the build's deterministic fp flags
// keep the source order, so equal inputs give equal bits).
struct GlobalKv {
  const P1Args& a;
  uint32_t kvh;
  const uint16_t* kb;
  const uint16_t* vb;
  ESIMD_INLINE GlobalKv(const P1Args& a_, uint32_t kvh_) : a(a_), kvh(kvh_), kb(nullptr), vb(nullptr) {}
  ESIMD_INLINE void page(int32_t sp) {
    const int32_t page_start = sp * 16;
    const int32_t pi = page_start / a.page_size;
    const int32_t slot = page_start - pi * a.page_size;
    const int32_t blk = a.block_table[pi];
    const size_t row0 = (size_t)(uint32_t)blk * (uint32_t)a.page_size + (uint32_t)slot;
    kb = a.kp + (row0 * a.n_kv + kvh) * HD;
    vb = a.vp + (row0 * a.n_kv + kvh) * HD;
  }
  ESIMD_INLINE es::simd<float, HD> k(int i) const { return ld_bf16_row(kb + (size_t)(15 - i) * a.n_kv * HD); }
  ESIMD_INLINE es::simd<float, HD> v(int i) const { return ld_bf16_row(vb + (size_t)(15 - i) * a.n_kv * HD); }
  ESIMD_INLINE void page_end() {}
};

template <class Kv>
ESIMD_INLINE void phase1_core(const P1Args& a, uint32_t kvh, uint32_t split, Kv& src) {
  const int32_t sp_begin = a.sp_first + (int32_t)split * a.spc;
  int32_t sp_end = sp_begin + a.spc;
  if (sp_end > a.sp_total_end) sp_end = a.sp_total_end;
  const bool has_bias = (a.rel_states != nullptr) && (a.rel_proj != nullptr) && (a.rel_extent > 0);

  es::simd<float, HD> qs[G];
  es::simd<float, 16> rs[G];
#pragma unroll
  for (int h = 0; h < G; h++) {
    const uint32_t qh = kvh * G + h;
    qs[h] = ld_bf16_row(a.q + (size_t)qh * HD) * QK_SCALE;
    if (has_bias) rs[h] = es::block_load<float, 16>(a.rel_states + (size_t)qh * N_REL) * LOG2E_F;
    else rs[h] = 0.0f;
  }
  float m[G]; float l[G];
  es::simd<float, HD> acc[G];
#pragma unroll
  for (int h = 0; h < G; h++) { m[h] = NEG_BIG; l[h] = 0.0f; acc[h] = 0.0f; }

  const es::simd<int32_t, 16> lane(0, 1);

  for (int32_t sp = sp_begin; sp < sp_end; sp++) {
    const int32_t page_start = sp * 16;
    src.page(sp);
    const bool full = (page_start >= a.lo) && (page_start + 16 <= a.kv_len);

    // Lane i holds position page_start + 15 - i (distance dmin + i).
    es::simd<float, 16> sc[G];
#pragma unroll
    for (int i = 0; i < 16; i++) {
      es::simd<float, HD> kf = src.k(i);
#pragma unroll
      for (int h = 0; h < G; h++) sc[h][i] = es::reduce<float>(qs[h] * kf, std::plus<>());
    }
    if (has_bias) {
      const int32_t dmin = a.kv_len - 1 - (page_start + 15);
      if (dmin < a.rel_extent) {
        es::simd<float, 256> P;
        if (dmin >= 0 && dmin + 15 < a.rel_extent) {
          P = es::block_load<float, 256>(a.rel_proj + (size_t)dmin * N_REL);
        } else {
          es::simd<uint32_t, 256> offs;
#pragma unroll
          for (int i = 0; i < 16; i++) {
            int32_t d = dmin + i;
            int32_t dc = d < 0 ? 0 : (d >= a.rel_extent ? a.rel_extent - 1 : d);
            offs.template select<16, 1>(i * 16) = es::simd<uint32_t, 16>(0, 1) + (uint32_t)dc * 16u;
          }
          P = es::gather<float, 256>(a.rel_proj, offs * (uint32_t)sizeof(float));
#pragma unroll
          for (int i = 0; i < 16; i++) {
            if (dmin + i < 0 || dmin + i >= a.rel_extent) P.template select<16, 1>(i * 16) = 0.0f;
          }
        }
#pragma unroll
        for (int h = 0; h < G; h++) {
          es::simd<float, 256> prod = P * rs[h].template replicate<16>();
          es::simd<float, 16> b = 0.0f;
#pragma unroll
          for (int r = 0; r < 16; r++) b += prod.template select<16, 16>(r);
          sc[h] += b;
        }
      }
    }
    if (!full) {
      es::simd<int32_t, 16> pos = (page_start + 15) - lane;
      es::simd_mask<16> ok = (pos >= a.lo) & (pos < a.kv_len);
#pragma unroll
      for (int h = 0; h < G; h++) sc[h] = es::merge(sc[h], es::simd<float, 16>(NEG_BIG), ok);
    }
    es::simd<float, 16> p[G];
#pragma unroll
    for (int h = 0; h < G; h++) {
      float pm = es::hmax<float>(sc[h]);
      float mn = pm > m[h] ? pm : m[h];
      float corr = es::exp2(es::simd<float, 1>(m[h] - mn))[0];
      p[h] = es::exp2(sc[h] - mn);
      l[h] = l[h] * corr + es::reduce<float>(p[h], std::plus<>());
      acc[h] *= corr;
      m[h] = mn;
    }
    if (full) {
#pragma unroll
      for (int i = 0; i < 16; i++) {
        es::simd<float, HD> vf = src.v(i);
#pragma unroll
        for (int h = 0; h < G; h++) acc[h] += vf * (float)p[h][i];
      }
    } else {
#pragma unroll
      for (int i = 0; i < 16; i++) {
        const int32_t pos = page_start + 15 - i;
        if (pos >= a.lo && pos < a.kv_len) {
          es::simd<float, HD> vf = src.v(i);
#pragma unroll
          for (int h = 0; h < G; h++) acc[h] += vf * (float)p[h][i];
        }
      }
    }
    src.page_end();
  }
#pragma unroll
  for (int h = 0; h < G; h++) {
    const size_t qh = (size_t)kvh * G + h;
    es::block_store<float, HD>(a.part_out + (qh * S_CAP + split) * HD, acc[h]);
    a.part_max[qh * S_CAP + split] = m[h];
    a.part_sum[qh * S_CAP + split] = l[h];
  }
}

ESIMD_INLINE void phase1_body(const P1Args& a, uint32_t id) {
  const uint32_t kvh = id % (uint32_t)a.n_kv;
  const uint32_t split = id / (uint32_t)a.n_kv;
  GlobalKv src(a, kvh);
  phase1_core(a, kvh, split, src);
}

struct P2Args {
  const float* part_out; const float* part_max; const float* part_sum;
  const float* sink; const float* norm_alpha; uint16_t* o;
  int32_t n_splits;
};

ESIMD_INLINE void phase2_body(const P2Args& a, uint32_t id) {
  const uint32_t h = id / 4, quarter = id % 4;
  const float* pmx = a.part_max + (size_t)h * S_CAP;
  const float* psm = a.part_sum + (size_t)h * S_CAP;
  const float* po = a.part_out + (size_t)h * S_CAP * HD + quarter * 32;
  const es::simd<int32_t, 16> lane(0, 1);
  const int32_t nch = (a.n_splits + 15) / 16;

  float M = NEG_BIG;
  for (int32_t c = 0; c < nch; c++) {
    es::simd<float, 16> mv = es::block_load<float, 16>(pmx + c * 16);
    mv = es::merge(mv, es::simd<float, 16>(NEG_BIG), (lane + c * 16) < a.n_splits);
    float cm = es::hmax<float>(mv);
    M = cm > M ? cm : M;
  }
  float sink_l2 = 0.0f;
  const bool has_sink = (a.sink != nullptr);
  if (has_sink) {
    sink_l2 = a.sink[h] * LOG2E_F;
    M = sink_l2 > M ? sink_l2 : M;
  }
  es::simd<float, 32> acc = 0.0f;
  float denom = 0.0f;
  for (int32_t c = 0; c < nch; c++) {
    es::simd<float, 16> mv = es::block_load<float, 16>(pmx + c * 16);
    es::simd<float, 16> sv = es::block_load<float, 16>(psm + c * 16);
    es::simd_mask<16> ok = (lane + c * 16) < a.n_splits;
    es::simd<float, 16> w = es::exp2(mv - M);
    w = es::merge(w, es::simd<float, 16>(0.0f), ok);
    // Lanes past n_splits hold stale or never-written scratch (possibly NaN/Inf):
    // select them out; 0 * NaN would poison the denominator.
    sv = es::merge(sv, es::simd<float, 16>(0.0f), ok);
    denom += es::reduce<float>(w * sv, std::plus<>());
    const int32_t rem = a.n_splits - c * 16;
    const int32_t cnt = rem < 16 ? rem : 16;
    for (int32_t j = 0; j < cnt; j++) {
      es::simd<float, 32> ov = es::block_load<float, 32>(po + (size_t)(c * 16 + j) * HD);
      acc += ov * (float)w[j];
    }
  }
  if (has_sink) denom += es::exp2(es::simd<float, 1>(sink_l2 - M))[0];
  // denom >= 1 whenever n_splits >= 1 (the max split contributes exp2(0) * its sum) or a sink is present; the
  // guard only keeps a degenerate empty reduction finite (NaN still propagates: NaN != 0).
  const float inv = denom != 0.0f ? 1.0f / denom : 0.0f;
  es::simd<float, 32> al = es::block_load<float, 32>(a.norm_alpha + (size_t)h * HD + quarter * 32);
  es::simd<float, 32> res = acc * al * inv;
  es::simd<sycl::ext::oneapi::bfloat16, 32> ob = res;
  es::simd<uint16_t, 32> ou = ob.template bit_cast_view<uint16_t>();
  es::block_store<uint16_t, 32>(a.o + (size_t)h * HD + quarter * 32, ou);
}

struct Plan { int lo, sp_first, sp_end, spc, n_splits; };

// Long-context global plan (window == 0, kv_len >= GLOBAL_MIN_KV): aim for about
// GLOBAL_TARGET_THREADS phase-1 threads, each streaming a longer run of whole
// 32-token sub-chunks, instead of one 32-token split per thread (fewer per-split
// prologues/epilogues and fewer partials for phase 2). Measured on Arc B390 PTL
// (kernel_optimizer run s2p_decode8k_sdp_relbias_decode_r3): global kv 8320
// 0.404 -> 0.322 ms. SWA calls (window > 0) and short global calls keep the
// 32-token plan, so their device work is unchanged (same code, same splits).
constexpr int GLOBAL_TARGET_THREADS = 384;
constexpr int GLOBAL_MIN_KV = 2048;

// Split plan: depends only on kv_len, window and n_kv (fixed per call shape).
inline Plan make_plan(int kv_len, int window, int n_kv) {
  Plan pl;
  const int lo = (window > 0 && kv_len > window) ? kv_len - window : 0;
  pl.lo = lo;
  pl.sp_first = lo / 16;
  pl.sp_end = (kv_len + 15) / 16;
  const int npg = pl.sp_end - pl.sp_first;
  static_assert(CHUNK_TOKENS / 16 >= 1, "at least one 16-token sub-page per split");
  int spc = CHUNK_TOKENS / 16;
  if (window == 0 && kv_len >= GLOBAL_MIN_KV && n_kv > 0) {
    int tgt = (GLOBAL_TARGET_THREADS + n_kv / 2) / n_kv;  // splits per kv head
    if (tgt < 1) tgt = 1;
    if (tgt > S_CAP) tgt = S_CAP;
    int want = (npg + tgt - 1) / tgt;                     // sub-pages per split
    want = (want + 1) & ~1;                               // whole 32-token sub-chunks
    if (want > spc) spc = want;
  }
  while ((npg + spc - 1) / spc > S_CAP) spc *= 2;
  pl.spc = spc;
  pl.n_splits = (npg + spc - 1) / spc;
  return pl;
}

// Shapes this path serves; anything else keeps the flash kernel.
inline bool eligible(int q_len, int n_q_heads, int n_kv_heads) {
  return q_len == 1 && n_kv_heads > 0 && n_q_heads == G * n_kv_heads && n_q_heads <= N_Q_MAX;
}

// Persistent scratch on the given queue: (acc | max | sum) partials.
inline float* scratch(sycl::queue& queue) {
  static std::mutex mu;
  static float* buf = nullptr;
  static sycl::queue* owner = nullptr;
  static sycl::context* owner_ctx = nullptr;
  std::lock_guard<std::mutex> lk(mu);
  if (buf != nullptr && owner == &queue && *owner_ctx == queue.get_context()) return buf;
  if (buf != nullptr) {
    sycl::free(buf, *owner_ctx);
    delete owner_ctx;
    buf = nullptr; owner = nullptr; owner_ctx = nullptr;
  }
  buf = sycl::malloc_device<float>(PART_OUT_FLOATS + 2 * PART_MAX_FLOATS, queue);
  if (buf != nullptr) {
    owner = &queue;
    owner_ctx = new sycl::context(queue.get_context());
  }
  return buf;
}

// Submits phase 1 + phase 2. Caller has validated pointers/shape and `eligible`.
// Returns 0 when submitted, -1 when the scratch could not be allocated.
inline int submit(sycl::queue& queue, const uint16_t* q, uint16_t* o, const float* norm_alpha,
                  int kv_len, int n_q_heads, int n_kv_heads,
                  const uint16_t* kv_pool_k, const uint16_t* kv_pool_v,
                  const int32_t* block_table, int page_size,
                  const float* rel_states, const float* rel_proj, int rel_extent,
                  const float* sink, int window) {
  float* part = scratch(queue);
  if (part == nullptr) return -1;
  const Plan pl = make_plan(kv_len, window, n_kv_heads);

  P1Args a1;
  a1.q = q; a1.kp = kv_pool_k; a1.vp = kv_pool_v; a1.block_table = block_table;
  a1.rel_states = rel_states; a1.rel_proj = rel_proj;
  a1.part_out = part;
  a1.part_max = part + PART_OUT_FLOATS;
  a1.part_sum = part + PART_OUT_FLOATS + PART_MAX_FLOATS;
  a1.kv_len = kv_len; a1.lo = pl.lo; a1.n_kv = n_kv_heads; a1.page_size = page_size;
  a1.rel_extent = rel_extent;
  a1.sp_first = pl.sp_first; a1.sp_total_end = pl.sp_end; a1.spc = pl.spc;
  const size_t n1 = (size_t)n_kv_heads * pl.n_splits;
  queue.submit([&](sycl::handler& cgh) {
    cgh.parallel_for(sycl::range<1>(n1), [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
      phase1_body(a1, (uint32_t)idx[0]);
    });
  });

  P2Args a2;
  a2.part_out = a1.part_out; a2.part_max = a1.part_max; a2.part_sum = a1.part_sum;
  a2.sink = sink; a2.norm_alpha = norm_alpha; a2.o = o;
  a2.n_splits = pl.n_splits;
  const size_t n2 = (size_t)n_q_heads * 4;
  queue.submit([&](sycl::handler& cgh) {
    cgh.parallel_for(sycl::range<1>(n2), [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
      phase2_body(a2, (uint32_t)idx[0]);
    });
  });
  return 0;
}

}  // namespace sdp_relbias_decode
