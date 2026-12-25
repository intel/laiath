// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// qwen4moe MTP DRAFT LM head over a vocabulary SUBSET (task 12-07 S1 perf, K-M11). Qwen4Moe only; new symbols only.
//
// The draft token of an MTP round is only a guess: the verify pass decides every emitted token, so restricting
// the draft argmax to a row subset changes acceptance, never output. The subset is two row ranges of the Q8_0
// output weight:
//   rows [0, n_lo)        -- the low ids (BPE merge order: the most frequent tokens of the vocabulary)
//   rows [hi_lo, nrows)   -- the trailing control / special block (<|im_end|>, <think>, <tool_call>, ...)
// so the pass reads (n_lo + nrows - hi_lo) rows instead of nrows (PTL: the full 248320 x 2048 head is 540 MB at
// ~98 GB/s = 5.5 ms; a 65536 + 276 row subset is 143 MB).
//
// NUMERICS: per row, the SAME f32 operation sequence as laiath_qwen4moe_lm_head_rows_q8_0 at m = 1 (VT = 1,
// R = 8, CHB = 8; esimd_qwen4moe_lm_head_rows.cpp:118-141), which is bit-identical to the M=1 aosparity matvec.
// So the logit of every subset row equals the full-head logit bit for bit, and
//   argmax[0] = the lowest index of the maximum over the subset rows (NaN never taken; 0 when no row > -inf),
// i.e. laiath_argmax_f32 applied to the full-head logits with every row outside the subset removed. The returned
// index is the global row id. Finalize: same total-order rule `(ov > mv) || (ov == mv && oi < mi)`.
//
// SCHEDULE: work-item t < t_lo handles rows [t*R, t*R+R) of the low range; work-item t >= t_lo handles rows
// [hi_lo + (t-t_lo)*R, ..) of the high range. A row past its range's end loads the range's last row (result
// discarded): no OOB load and no row of the gap [n_lo, hi_lo) is read. No SLM, no barriers in the main pass.
//
// Layouts: sc fp16 [nrows * ncols/32], va int8 [nrows * ncols] (SOA of weights.rs q8_0_kq_view), x f32 [ncols],
// argmax int32 [1]. Returns 0, -4 bad args (1 <= n_lo <= hi_lo <= nrows violated, ncols % 256 != 0, null pointer,
// sc/va/x not 16 B aligned), -1/-2/-3 SYCL / std / foreign exception.
//
// K-M18 Q4 PRE-PASS over the same subset (laiath_qwen4moe_draft_head_subset_q4r_q8_0): a caller-owned 4-bit shadow
// of the subset rows only (shadow row s = global row s for s < n_lo, hi_lo + (s - n_lo) after; built once by
// laiath_qwen4moe_draft_subset_q4_build with the conversion of esimd_qwen4moe_draft_head_q4r.cpp) ranks the subset:
//   K1 coarse : cl[t*R + r] = 4-bit logit of the work-item slot (same t -> rows mapping as MainK), pv[t] = slot max
//   K2 max    : mx = max(pv)                                           (1 work-group)
//   K3 rescore: MainKT<true> = MainK's body TEXTUALLY (same template, same loads, same f32 tree) run only by the
//               work-items holding a row with cl >= mx - tau; the best is taken over those rows only
//   K4 argmax : the finalize of the Q8_0 subset path (same kernel)
// Every rescored logit is bit-identical to the Q8_0 subset kernel's, so the result is the lowest index of the
// maximum over the rescored rows: equal to laiath_qwen4moe_draft_head_subset_q8_0 whenever its argmax row is
// rescored (the q4r rule of round 6, dhq4; tau from LAIATH_Q4M_DRAFT_HEAD_Q4_TAU). The verify pass decides every
// emitted token either way. LAIATH_Q4M_DRAFT_HEAD_Q4_CHECK=1 also runs the Q8_0 subset kernel and counts mismatches
// on the host (blocking; experiments only).
//
// ROWS (qwen4moe MTP batch, KB1: laiath_qwen4moe_draft_head_subset_q4r_q8_0_rows, m <= 16 session rows, one shared
// shadow): the same four kernels over a 2-D range (work-item slot t, row j; j fastest, so the m work-items of a
// slot run side by side on the same weight lines). Each work-item runs the one-row body TEXTUALLY (the same
// `run(t, j)` member the one-row kernels call with j = 0) on x row j, its coarse slots cl[j], max mx[j],
// partials pv/pi[j]; K2 and K4 take one work-group per row. So argmax[j] equals the one-row call on x row j, bit
// for bit, for every j. Four submissions per call for every m (the coarse max and the final argmax each need
// every partial of a row: a grid-wide dependency one launch cannot order). No CHECK pass on the rows entry.

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>
#include "ffi.h"
#include "exec_ctx.h"

using namespace sycl::ext::intel::esimd;

extern sycl::queue& get_queue();

namespace q4m_draft_subset {

constexpr int QK = 32;
constexpr int R = 8;
constexpr int CHB = 8;
constexpr int FIN_WG = 256;

// CAND = false: the Q8_0 subset pass. CAND = true (K-M18 rescore): the same body, run only when one of the
// work-item's rows is a candidate (cl[t*R + r] >= mx[0] - tau), the best taken over candidate rows only.
template <bool CAND>
struct MainKT {
  const sycl::half* sc;
  const int8_t* va;
  const float* x;
  float* pv;   // [nthreads]
  int* pi;     // [nthreads]
  int nrows, ncols, n_lo, hi_lo, t_lo;
  const float* cl;   // CAND only: [nthreads * R] coarse logits per work-item slot
  const float* mx;   // CAND only: [1] coarse maximum
  float tau;         // CAND only

  int nthreads;      // rows entry: partial stride per row j (unused at j = 0)

  void operator()(sycl::id<1> idx) const SYCL_ESIMD_KERNEL { run((int)idx[0], 0); }

  // One work-item: slot t of input row j (j = 0 for the one-row kernels).
  inline void run(int t, int j) const {
    const float* x = this->x + (size_t)j * ncols;
    float* pv = this->pv + (size_t)j * nthreads;
    int* pi = this->pi + (size_t)j * nthreads;
    const float* cl = this->cl + (size_t)j * nthreads * R;
    const float* mx = this->mx + j;
    const bool lo = t < t_lo;
    const int row0 = lo ? t * R : hi_lo + (t - t_lo) * R;
    const int rend = lo ? n_lo : nrows;   // exclusive end of this work-item's range
    const int bpr = ncols / QK;

    simd<float, R> clv = 0.0f;
    float thr = 0.0f;
    if constexpr (CAND) {
      clv = block_load<float, R>(cl + (size_t)t * R, properties{alignment<16>});
      thr = mx[0] - tau;
      simd_mask<R> any_c = clv >= thr;
      if (!any_c.any()) {
        pv[t] = -std::numeric_limits<float>::infinity();
        pi[t] = 0;
        return;
      }
    }

    int rowc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) rowc[r] = (row0 + r < rend) ? row0 + r : rend - 1;

    simd<float, R> acc = 0.0f;
    for (int c = 0; c < bpr; c += CHB) {
      simd<int8_t, CHB * QK> w[R];
      simd<sycl::half, CHB> d[R];
#pragma unroll
      for (int r = 0; r < R; ++r) {
        w[r] = block_load<int8_t, CHB * QK>(va + (size_t)rowc[r] * ncols + (size_t)c * QK, properties{alignment<16>});
        d[r] = block_load<sycl::half, CHB>(sc + (size_t)rowc[r] * bpr + c, properties{alignment<16>});
      }
#pragma unroll
      for (int k = 0; k < CHB; ++k) {
        const int col = (c + k) * QK;
        simd<float, QK> in_v = block_load<float, QK>(x + col);
        // Same element-wise operations, same tree as lm_head_rows VT=1 at M=1 (G = R).
        simd<float, R * QK> p;
        simd<float, R> dv;
#pragma unroll
        for (int r = 0; r < R; ++r) {
          simd<float, QK> w_f = convert<float>(w[r].template select<QK, 1>(k * QK).read());
          dv.template select<1, 1>(r) = (float)(sycl::half)d[r][k];
          p.template select<QK, 1>(r * QK) = w_f * in_v;
        }
        auto p2 = p.template bit_cast_view<float, R, QK>();
        simd<float, R * 16> s16 = p2.template select<R, 1, 16, 1>(0, 0) + p2.template select<R, 1, 16, 1>(0, 16);
        auto q2 = s16.template bit_cast_view<float, R, 16>();
        simd<float, R * 8> s8 = q2.template select<R, 1, 8, 1>(0, 0) + q2.template select<R, 1, 8, 1>(0, 8);
        auto e2 = s8.template bit_cast_view<float, R, 8>();
        simd<float, R * 4> s4 = e2.template select<R, 1, 4, 1>(0, 0) + e2.template select<R, 1, 4, 1>(0, 4);
        auto f2 = s4.template bit_cast_view<float, R, 4>();
        simd<float, R * 2> s2 = f2.template select<R, 1, 2, 1>(0, 0) + f2.template select<R, 1, 2, 1>(0, 2);
        simd<float, R> s1 = s2.template select<R, 2>(0) + s2.template select<R, 2>(1);
        simd<float, R> tmp = dv * s1;
        acc = acc + tmp;
      }
    }

    float bv = -std::numeric_limits<float>::infinity();
    int bi = 0;
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const float v = (float)acc[r];
      bool take = row0 + r < rend && v > bv;
      if constexpr (CAND) take = take && ((float)clv[r] >= thr);
      if (take) {
        bv = v;
        bi = row0 + r;
      }
    }
    pv[t] = bv;
    pi[t] = bi;
  }
};
using MainK = MainKT<false>;

// K-M18 K1: 4-bit coarse logits of the work-item slot rows (MainK's t -> rows mapping) + slot max. Shadow row of a
// global row: row (low range) or n_lo + (row - hi_lo) (tail). Arithmetic of the q4r CoarseK; never output.
struct CoarseSubK {
  const uint8_t* q4;
  const sycl::half* d4;
  const float* x;
  float* cl;   // [nthreads * R]
  float* pv;   // [nthreads]
  int nrows, ncols, n_lo, hi_lo, t_lo;
  int nthreads;   // rows entry: partial stride per row j (unused at j = 0)

  void operator()(sycl::id<1> idx) const SYCL_ESIMD_KERNEL { run((int)idx[0], 0); }

  // One work-item: slot t of input row j (j = 0 for the one-row kernel).
  inline void run(int t, int j) const {
    const float* x = this->x + (size_t)j * ncols;
    float* cl = this->cl + (size_t)j * nthreads * R;
    float* pv = this->pv + (size_t)j * nthreads;
    const bool lo = t < t_lo;
    const int row0 = lo ? t * R : hi_lo + (t - t_lo) * R;
    const int rend = lo ? n_lo : nrows;
    const int sbase = lo ? 0 : n_lo - hi_lo;   // shadow row = global row + sbase
    const int bpr = ncols / QK;
    int srow[R];
#pragma unroll
    for (int r = 0; r < R; ++r) srow[r] = ((row0 + r < rend) ? row0 + r : rend - 1) + sbase;
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    for (int c = 0; c < bpr; c += CHB) {
      simd<uint8_t, CHB * 16> w[R];
      simd<sycl::half, CHB> d[R];
#pragma unroll
      for (int r = 0; r < R; ++r) {
        w[r] = block_load<uint8_t, CHB * 16>(q4 + ((size_t)srow[r] * bpr + c) * 16, properties{alignment<16>});
        d[r] = block_load<sycl::half, CHB>(d4 + (size_t)srow[r] * bpr + c, properties{alignment<16>});
      }
#pragma unroll
      for (int k = 0; k < CHB; ++k) {
        simd<float, QK> in_v = block_load<float, QK>(x + (size_t)(c + k) * QK);
        simd<float, 16> x_lo = in_v.template select<16, 1>(0);
        simd<float, 16> x_hi = in_v.template select<16, 1>(16);
#pragma unroll
        for (int r = 0; r < R; ++r) {
          simd<uint8_t, 16> b8 = w[r].template select<16, 1>(k * 16);
          simd<int32_t, 16> bi = b8;
          simd<float, 16> lo4 = convert<float>((bi & 15) - 8);
          simd<float, 16> hi4 = convert<float>((bi >> 4) - 8);
          float s = detail::sum<float, float, 16>(lo4 * x_lo + hi4 * x_hi);
          acc[r] = acc[r] + (float)(sycl::half)d[r][k] * s;
        }
      }
    }
    float bv = -std::numeric_limits<float>::infinity();
    simd<float, R> out;
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const float v = (row0 + r < rend) ? acc[r] : -std::numeric_limits<float>::infinity();
      out.template select<1, 1>(r) = v;
      if (v > bv) bv = v;
    }
    block_store<float, R>(cl + (size_t)t * R, out, properties{alignment<16>});
    pv[t] = bv;
  }
};

// Rows entry: work-item (t, j) of range<2>(nthreads, m) runs K::run(t, j).
template <class K>
struct Rows2D {
  K k;
  void operator()(sycl::id<2> id) const SYCL_ESIMD_KERNEL { k.run((int)id[0], (int)id[1]); }
};

class draft_subset_finalize;
class draft_subset_q4_convert;
class draft_subset_q4_max;
class draft_subset_finalize_rows;
class draft_subset_q4_max_rows;

static float* g_pv = nullptr;
static int* g_pi = nullptr;
static size_t g_cap = 0;
static float* g_cl = nullptr;   // K-M18: [g_cap * R]
static float* g_mx = nullptr;   // K-M18: [16]
static int* g_chk = nullptr;    // K-M18 check: [4]

constexpr int ROWS_MAX = 16;   // rows entry: m <= ROWS_MAX (g_mx holds one maximum per row)

// Per-work-item scratch, sized for the full vocabulary so changing the subset never re-allocates; `m` rows of it for
// the rows entry (grows once to the largest m used).
static int ensure_scratch(sycl::queue& q, int nrows, bool q4, int m = 1) {
  const size_t need = ((size_t)((nrows + R - 1) / R) + 1) * (size_t)m;
  if (need > g_cap) {
    q.wait();
    for (void* p : {(void*)g_pv, (void*)g_pi, (void*)g_cl})
      if (p) sycl::free(p, q);
    g_cl = nullptr;
    g_pv = sycl::malloc_device<float>(need, q);
    g_pi = sycl::malloc_device<int>(need, q);
    if (!g_pv || !g_pi) { g_cap = 0; return -2; }
    g_cap = need;
  }
  if (q4 && !g_cl) {
    g_cl = sycl::malloc_device<float>(g_cap * R, q);
    if (!g_mx) g_mx = sycl::malloc_device<float>(ROWS_MAX, q);
    if (!g_chk) g_chk = sycl::malloc_device<int>(4, q);
    if (!g_cl || !g_mx || !g_chk) return -2;
  }
  return 0;
}

static void finalize(sycl::queue& q, const float* pv, const int* pi, int* argmax, int nthreads) {
  LAIATH_COUNT_SUBMIT();
  q.submit([&](sycl::handler& h) {
    sycl::local_accessor<float, 1> s_val(FIN_WG, h);
    sycl::local_accessor<int, 1> s_idx(FIN_WG, h);
    h.parallel_for<draft_subset_finalize>(
        sycl::nd_range<1>(FIN_WG, FIN_WG), [=](sycl::nd_item<1> item) {
          const int tid = (int)item.get_local_id(0);
          float bv = -std::numeric_limits<float>::infinity();
          int bi = 0;
          for (int i = tid; i < nthreads; i += FIN_WG) {
            const float ov = pv[i];
            const int oi = pi[i];
            if ((ov > bv) || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
          }
          s_val[tid] = bv;
          s_idx[tid] = bi;
          sycl::group_barrier(item.get_group());
          for (int stride = FIN_WG / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
              const float ov = s_val[tid + stride];
              const int oi = s_idx[tid + stride];
              const float mv = s_val[tid];
              const int mi = s_idx[tid];
              if ((ov > mv) || (ov == mv && oi < mi)) { s_val[tid] = ov; s_idx[tid] = oi; }
            }
            sycl::group_barrier(item.get_group());
          }
          if (tid == 0) argmax[0] = s_idx[0];
        });
  });
}

static int launch(sycl::queue& q, const sycl::half* sc, const int8_t* va, const float* x, int* argmax, int nrows,
                  int ncols, int n_lo, int hi_lo) {
  const int t_lo = (n_lo + R - 1) / R;
  const int t_hi = (nrows - hi_lo + R - 1) / R;
  const int nthreads = t_lo + t_hi;
  int rc = ensure_scratch(q, nrows, false);
  if (rc != 0) return rc;
  float* pv = g_pv;
  int* pi = g_pi;
  LAIATH_COUNT_SUBMIT();
  q.submit([&](sycl::handler& h) {
    h.parallel_for(sycl::range<1>(nthreads),
                   MainK{sc, va, x, pv, pi, nrows, ncols, n_lo, hi_lo, t_lo, nullptr, nullptr, 0.0f, nthreads});
  });
  finalize(q, pv, pi, argmax, nthreads);
  return 0;
}

// K-M18: 4-bit shadow of the subset rows; per (row, 32-block) the conversion of esimd_qwen4moe_draft_head_q4r.cpp
// (d4 = (half)(max|d8*q8| / 7), q4 = clamp(rint(f / d4), -8, 7) + 8, byte j = q4_j | q4_{j+16} << 4).
static void build_shadow(sycl::queue& q, const sycl::half* sc, const int8_t* va, uint8_t* q4, sycl::half* d4,
                         int ncols, int n_lo, int hi_lo, size_t ns) {
  const size_t bpr = (size_t)(ncols / QK);
  const size_t nblk = ns * bpr;
  const size_t nlo = (size_t)n_lo, hlo = (size_t)hi_lo;
  q.submit([&](sycl::handler& h) {
    h.parallel_for<draft_subset_q4_convert>(sycl::range<1>(nblk), [=](sycl::id<1> id) {
      const size_t b = id[0];
      const size_t srow = b / bpr;
      const size_t grow = srow < nlo ? srow : srow - nlo + hlo;
      const size_t gb = grow * bpr + b % bpr;
      const float d8 = (float)sc[gb];
      const int8_t* src = va + gb * QK;
      float f[QK];
      float amax = 0.0f;
      for (int k = 0; k < QK; ++k) {
        f[k] = d8 * (float)src[k];
        amax = sycl::fmax(amax, sycl::fabs(f[k]));
      }
      const sycl::half hd = (sycl::half)(amax / 7.0f);
      const float df = (float)hd;
      const float inv = df > 0.0f ? 1.0f / df : 0.0f;
      int qv[QK];
      for (int k = 0; k < QK; ++k) {
        int v = (int)sycl::rint(f[k] * inv);
        v = v < -8 ? -8 : (v > 7 ? 7 : v);
        qv[k] = v + 8;
      }
      for (int j = 0; j < 16; ++j) q4[b * 16 + j] = (uint8_t)(qv[j] | (qv[j + 16] << 4));
      d4[b] = hd;
    });
  });
}

static void max_reduce(sycl::queue& q, const float* pv, float* mx, int nthreads) {
  LAIATH_COUNT_SUBMIT();
  q.submit([&](sycl::handler& h) {
    sycl::local_accessor<float, 1> s_val(FIN_WG, h);
    h.parallel_for<draft_subset_q4_max>(sycl::nd_range<1>(FIN_WG, FIN_WG), [=](sycl::nd_item<1> item) {
      const int tid = (int)item.get_local_id(0);
      float bv = -std::numeric_limits<float>::infinity();
      for (int i = tid; i < nthreads; i += FIN_WG) {
        const float ov = pv[i];
        if (ov > bv) bv = ov;
      }
      s_val[tid] = bv;
      sycl::group_barrier(item.get_group());
      for (int stride = FIN_WG / 2; stride > 0; stride >>= 1) {
        if (tid < stride && s_val[tid + stride] > s_val[tid]) s_val[tid] = s_val[tid + stride];
        sycl::group_barrier(item.get_group());
      }
      if (tid == 0) mx[0] = s_val[0];
    });
  });
}

static bool check_on() {
  static const bool on = [] {
    const char* v = std::getenv("LAIATH_Q4M_DRAFT_HEAD_Q4_CHECK");
    return v && v[0] == '1';
  }();
  return on;
}

struct CheckStats {
  long calls = 0, mism = 0, cand_sum = 0, cand_max = 0;
};
static CheckStats g_cs;

// Blocking: the Q8_0 subset argmax of the same x vs the q4r result, candidate count from the coarse slots.
static int run_check(sycl::queue& q, const sycl::half* sc, const int8_t* va, const float* x, int* argmax, int nrows,
                     int ncols, int n_lo, int hi_lo, int nthreads, float tau) {
  int rc = launch(q, sc, va, x, g_chk, nrows, ncols, n_lo, hi_lo);
  if (rc != 0) return rc;
  q.wait();
  int got = 0, ref = 0;
  float mxv = 0.0f;
  std::vector<float> cl((size_t)nthreads * R);
  q.memcpy(&got, argmax, sizeof(int));
  q.memcpy(&ref, g_chk, sizeof(int));
  q.memcpy(&mxv, g_mx, sizeof(float));
  q.memcpy(cl.data(), g_cl, cl.size() * sizeof(float));
  q.wait();
  long cand = 0;
  for (float v : cl) cand += v >= mxv - tau;
  g_cs.calls++;
  g_cs.cand_sum += cand;
  if (cand > g_cs.cand_max) g_cs.cand_max = cand;
  if (got != ref) {
    g_cs.mism++;
    std::fprintf(stderr, "[q4m_dh_sub_q4r] MISMATCH call=%ld got=%d ref=%d max=%g cand=%ld\n", g_cs.calls, got, ref,
                 mxv, cand);
  }
  if (g_cs.calls % 256 == 0)
    std::fprintf(stderr, "[q4m_dh_sub_q4r] check calls=%ld mismatches=%ld cand_mean=%.1f cand_max=%ld tau=%g n_lo=%d\n",
                 g_cs.calls, g_cs.mism, (double)g_cs.cand_sum / g_cs.calls, g_cs.cand_max, tau, n_lo);
  return 0;
}

static int launch_q4r(sycl::queue& q, const sycl::half* sc, const int8_t* va, const uint8_t* q4, const sycl::half* d4,
                      const float* x, int* argmax, int nrows, int ncols, int n_lo, int hi_lo, float tau) {
  const int t_lo = (n_lo + R - 1) / R;
  const int t_hi = (nrows - hi_lo + R - 1) / R;
  const int nthreads = t_lo + t_hi;
  int rc = ensure_scratch(q, nrows, true);
  if (rc != 0) return rc;
  float* pv = g_pv;
  int* pi = g_pi;
  float* cl = g_cl;
  float* mx = g_mx;
  LAIATH_COUNT_SUBMIT();
  q.submit([&](sycl::handler& h) {
    h.parallel_for(sycl::range<1>(nthreads), CoarseSubK{q4, d4, x, cl, pv, nrows, ncols, n_lo, hi_lo, t_lo, nthreads});
  });
  max_reduce(q, pv, mx, nthreads);
  // In-order queue: K3 overwrites pv after K2 has read it.
  LAIATH_COUNT_SUBMIT();
  q.submit([&](sycl::handler& h) {
    h.parallel_for(sycl::range<1>(nthreads),
                   MainKT<true>{sc, va, x, pv, pi, nrows, ncols, n_lo, hi_lo, t_lo, cl, mx, tau, nthreads});
  });
  finalize(q, pv, pi, argmax, nthreads);
  if (check_on()) return run_check(q, sc, va, x, argmax, nrows, ncols, n_lo, hi_lo, nthreads, tau);
  return 0;
}

// Rows entry K2: max over pv row j -> mx[j] (work-group j); the reduction of max_reduce per row.
static void max_reduce_rows(sycl::queue& q, const float* pv, float* mx, int nthreads, int m) {
  LAIATH_COUNT_SUBMIT();
  q.submit([&](sycl::handler& h) {
    sycl::local_accessor<float, 1> s_val(FIN_WG, h);
    h.parallel_for<draft_subset_q4_max_rows>(sycl::nd_range<1>((size_t)m * FIN_WG, FIN_WG), [=](sycl::nd_item<1> item) {
      const int j = (int)item.get_group(0);
      const float* pvj = pv + (size_t)j * nthreads;
      const int tid = (int)item.get_local_id(0);
      float bv = -std::numeric_limits<float>::infinity();
      for (int i = tid; i < nthreads; i += FIN_WG) {
        const float ov = pvj[i];
        if (ov > bv) bv = ov;
      }
      s_val[tid] = bv;
      sycl::group_barrier(item.get_group());
      for (int stride = FIN_WG / 2; stride > 0; stride >>= 1) {
        if (tid < stride && s_val[tid + stride] > s_val[tid]) s_val[tid] = s_val[tid + stride];
        sycl::group_barrier(item.get_group());
      }
      if (tid == 0) mx[j] = s_val[0];
    });
  });
}

// Rows entry K4: argmax of row j's partials -> argmax[j] (work-group j); the rule of finalize per row.
static void finalize_rows(sycl::queue& q, const float* pv, const int* pi, int* argmax, int nthreads, int m) {
  LAIATH_COUNT_SUBMIT();
  q.submit([&](sycl::handler& h) {
    sycl::local_accessor<float, 1> s_val(FIN_WG, h);
    sycl::local_accessor<int, 1> s_idx(FIN_WG, h);
    h.parallel_for<draft_subset_finalize_rows>(
        sycl::nd_range<1>((size_t)m * FIN_WG, FIN_WG), [=](sycl::nd_item<1> item) {
          const int j = (int)item.get_group(0);
          const float* pvj = pv + (size_t)j * nthreads;
          const int* pij = pi + (size_t)j * nthreads;
          const int tid = (int)item.get_local_id(0);
          float bv = -std::numeric_limits<float>::infinity();
          int bi = 0;
          for (int i = tid; i < nthreads; i += FIN_WG) {
            const float ov = pvj[i];
            const int oi = pij[i];
            if ((ov > bv) || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
          }
          s_val[tid] = bv;
          s_idx[tid] = bi;
          sycl::group_barrier(item.get_group());
          for (int stride = FIN_WG / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
              const float ov = s_val[tid + stride];
              const int oi = s_idx[tid + stride];
              const float mv = s_val[tid];
              const int mi = s_idx[tid];
              if ((ov > mv) || (ov == mv && oi < mi)) { s_val[tid] = ov; s_idx[tid] = oi; }
            }
            sycl::group_barrier(item.get_group());
          }
          if (tid == 0) argmax[j] = s_idx[0];
        });
  });
}

static int launch_q4r_rows(sycl::queue& q, const sycl::half* sc, const int8_t* va, const uint8_t* q4,
                           const sycl::half* d4, const float* x, int* argmax, int nrows, int ncols, int n_lo,
                           int hi_lo, float tau, int m) {
  const int t_lo = (n_lo + R - 1) / R;
  const int t_hi = (nrows - hi_lo + R - 1) / R;
  const int nthreads = t_lo + t_hi;
  int rc = ensure_scratch(q, nrows, true, m);
  if (rc != 0) return rc;
  float* pv = g_pv;
  int* pi = g_pi;
  float* cl = g_cl;
  float* mx = g_mx;
  const sycl::range<2> grid((size_t)nthreads, (size_t)m);
  LAIATH_COUNT_SUBMIT();
  q.submit([&](sycl::handler& h) {
    h.parallel_for(grid, Rows2D<CoarseSubK>{CoarseSubK{q4, d4, x, cl, pv, nrows, ncols, n_lo, hi_lo, t_lo, nthreads}});
  });
  max_reduce_rows(q, pv, mx, nthreads, m);
  // In-order queue: K3 overwrites pv after K2 has read it.
  LAIATH_COUNT_SUBMIT();
  q.submit([&](sycl::handler& h) {
    h.parallel_for(grid, Rows2D<MainKT<true>>{
                             MainKT<true>{sc, va, x, pv, pi, nrows, ncols, n_lo, hi_lo, t_lo, cl, mx, tau, nthreads}});
  });
  finalize_rows(q, pv, pi, argmax, nthreads, m);
  return 0;
}

}  // namespace q4m_draft_subset

extern "C" LAIATH_API int laiath_qwen4moe_draft_head_subset_q8_0(
    const uint16_t* sc, const int8_t* va, const float* x, int32_t* argmax, int nrows, int ncols, int n_lo,
    int hi_lo) {
  using namespace q4m_draft_subset;
  LAIATH_EXEC_CTX_GUARD("laiath_qwen4moe_draft_head_subset_q8_0");  // KD2b: MTP draft head keeps process-static device scratch, not per-card
  try {
    if (!sc || !va || !x || !argmax) return -4;
    if (n_lo < 1 || n_lo > hi_lo || hi_lo > nrows) return -4;
    if (ncols < QK * CHB || ncols % (QK * CHB) != 0) return -4;
    if (((uintptr_t)sc | (uintptr_t)va | (uintptr_t)x) & 15) return -4;
    return launch(get_queue(), (const sycl::half*)sc, va, x, (int*)argmax, nrows, ncols, n_lo, hi_lo);
  } catch (const sycl::exception& e) {
    std::fprintf(stderr, "[LAIATH] qwen4moe_draft_head_subset_q8_0 error: %s\n", e.what());
    return -1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[LAIATH] qwen4moe_draft_head_subset_q8_0 error: %s\n", e.what());
    return -2;
  } catch (...) {
    std::fprintf(stderr, "[LAIATH] qwen4moe_draft_head_subset_q8_0 unknown foreign exception\n");
    return -3;
  }
}

static bool subset_args_ok(const uint16_t* sc, const int8_t* va, int nrows, int ncols, int n_lo, int hi_lo) {
  using namespace q4m_draft_subset;
  if (!sc || !va) return false;
  if (n_lo < 1 || n_lo > hi_lo || hi_lo > nrows) return false;
  if (ncols < QK * CHB || ncols % (QK * CHB) != 0) return false;
  return true;
}

// K-M18: fill the caller-owned subset shadow q4 u8 [ns * ncols/32 * 16], d4 fp16 [ns * ncols/32] with
// ns = n_lo + nrows - hi_lo (queued; deterministic). Returns 0, -4 bad args (as the subset head, or q4/d4 null or
// not 16 B aligned), -1/-2/-3 SYCL / std / foreign exception.
extern "C" LAIATH_API int laiath_qwen4moe_draft_subset_q4_build(
    const uint16_t* sc, const int8_t* va, uint8_t* q4, uint16_t* d4, int nrows, int ncols, int n_lo, int hi_lo) {
  using namespace q4m_draft_subset;
  try {
    if (!subset_args_ok(sc, va, nrows, ncols, n_lo, hi_lo) || !q4 || !d4) return -4;
    if (((uintptr_t)q4 | (uintptr_t)d4) & 15) return -4;
    const size_t ns = (size_t)n_lo + (size_t)(nrows - hi_lo);
    build_shadow(get_queue(), (const sycl::half*)sc, va, q4, (sycl::half*)d4, ncols, n_lo, hi_lo, ns);
    return 0;
  } catch (const sycl::exception& e) {
    std::fprintf(stderr, "[LAIATH] qwen4moe_draft_subset_q4_build error: %s\n", e.what());
    return -1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[LAIATH] qwen4moe_draft_subset_q4_build error: %s\n", e.what());
    return -2;
  } catch (...) {
    std::fprintf(stderr, "[LAIATH] qwen4moe_draft_subset_q4_build unknown foreign exception\n");
    return -3;
  }
}

// K-M18: draft argmax over the subset with the 4-bit pre-pass (q4 / d4 from laiath_qwen4moe_draft_subset_q4_build
// with the same nrows / ncols / n_lo / hi_lo). Four launches on the LAIATH queue. Returns 0, -4 bad args, -2
// scratch allocation failure, -1/-2/-3 SYCL / std / foreign exception.
extern "C" LAIATH_API int laiath_qwen4moe_draft_head_subset_q4r_q8_0(
    const uint16_t* sc, const int8_t* va, const uint8_t* q4, const uint16_t* d4, const float* x, int32_t* argmax,
    int nrows, int ncols, int n_lo, int hi_lo, float tau) {
  using namespace q4m_draft_subset;
  LAIATH_EXEC_CTX_GUARD("laiath_qwen4moe_draft_head_subset_q4r_q8_0");  // KD2b: MTP draft head keeps process-static device scratch, not per-card
  try {
    if (!subset_args_ok(sc, va, nrows, ncols, n_lo, hi_lo) || !q4 || !d4 || !x || !argmax) return -4;
    if (((uintptr_t)sc | (uintptr_t)va | (uintptr_t)x | (uintptr_t)q4 | (uintptr_t)d4) & 15) return -4;
    return launch_q4r(get_queue(), (const sycl::half*)sc, va, q4, (const sycl::half*)d4, x, (int*)argmax, nrows,
                      ncols, n_lo, hi_lo, tau);
  } catch (const sycl::exception& e) {
    std::fprintf(stderr, "[LAIATH] qwen4moe_draft_head_subset_q4r_q8_0 error: %s\n", e.what());
    return -1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[LAIATH] qwen4moe_draft_head_subset_q4r_q8_0 error: %s\n", e.what());
    return -2;
  } catch (...) {
    std::fprintf(stderr, "[LAIATH] qwen4moe_draft_head_subset_q4r_q8_0 unknown foreign exception\n");
    return -3;
  }
}

// qwen4moe MTP batch (KB1): laiath_qwen4moe_draft_head_subset_q4r_q8_0 over m <= 16 rows x [m, ncols] -> argmax[m] in
// the same four launches (any m), one shared shadow; argmax[j] is bit-identical to the one-row call on x row j.
// Existing one-row entry considered; rejected because its signature has no row count and adding one would change
// the merged solo call site (plan.md section 4 reuse rule). Returns 0, -4 bad args (as the one-row entry, or m
// outside 1..16), -2 scratch allocation failure, -1/-2/-3 SYCL / std / foreign exception.
extern "C" LAIATH_API int laiath_qwen4moe_draft_head_subset_q4r_q8_0_rows(
    const uint16_t* sc, const int8_t* va, const uint8_t* q4, const uint16_t* d4, const float* x, int32_t* argmax,
    int nrows, int ncols, int n_lo, int hi_lo, float tau, int m) {
  using namespace q4m_draft_subset;
  try {
    if (!subset_args_ok(sc, va, nrows, ncols, n_lo, hi_lo) || !q4 || !d4 || !x || !argmax) return -4;
    if (m < 1 || m > ROWS_MAX) return -4;
    if (((uintptr_t)sc | (uintptr_t)va | (uintptr_t)x | (uintptr_t)q4 | (uintptr_t)d4) & 15) return -4;
    return launch_q4r_rows(get_queue(), (const sycl::half*)sc, va, q4, (const sycl::half*)d4, x, (int*)argmax, nrows,
                           ncols, n_lo, hi_lo, tau, m);
  } catch (const sycl::exception& e) {
    std::fprintf(stderr, "[LAIATH] qwen4moe_draft_head_subset_q4r_q8_0_rows error: %s\n", e.what());
    return -1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[LAIATH] qwen4moe_draft_head_subset_q4r_q8_0_rows error: %s\n", e.what());
    return -2;
  } catch (...) {
    std::fprintf(stderr, "[LAIATH] qwen4moe_draft_head_subset_q4r_q8_0_rows unknown foreign exception\n");
    return -3;
  }
}
