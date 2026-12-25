// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// dGPU (B70) variant of esimd_qwen4moe_lm_head_rows.cpp: origin/main 0711a3d3b's file VERBATIM except for this header, the namespace
// renames (q4m_lm_head_rows -> q4m_lm_head_rows_dgpu) and the `_dgpu` suffix on every exported entry. The MTP batch branch re-tuned esimd_qwen4moe_lm_head_rows.cpp for the PTL iGPU; every other device keeps
// main's exact kernels through these symbols (the Rust wrappers pick them when `gpu::q4m_igpu_batch_kernels()` is
// false). Do not edit the body: regenerate from origin/main (0711a3d3b) if main's kernel changes.
// qwen4moe MTP verify LM head for m = 1..20 rows in ONE launch over the weight, with a fused per-row argmax
// (task 12-05-qwen4-35b-a3b-s2-perf, round 3, lm_head track; row cap 20 by row groups, KD-GDNIN). Qwen4Moe only.
//
// Replaces, for the m rows of an MTP verify chunk, the per-row loop
//   for r in 0..m:
//     laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd(sc, va, x + r*ncols, logits, nrows, ncols)
//     laiath_argmax_f32(logits, nrows, 0, 0, &argmax[r])
// which reads the 540 MB Q8_0 output weight (248320 x 2048) once per row.
//
// NUMERICS (bit-identical to the M=1 aosparity kernel, esimd_dequant_matvec.cpp:866):
//   per (row, token): one f32 accumulator, blocks b = 0..ncols/32-1 in increasing order,
//     acc = acc + d_b * S_b,   S_b = sum32(w_f * x_b) by the ESIMD `detail::sum` tree
//     (halves 16|16, 8|8, 4|4, 2|2, 1|1 -> esimd/math.hpp reduce_single), d_b = (float)half scale,
//     w_f = convert<float>(int8 block).
//   The SYCL TUs are compiled with -fno-associative-math -ffp-contract=off (build.rs
//   deterministic_fp_args), so each IEEE op is kept as written. Variant VT=0 writes the expression
//   textually as the M=1 kernel (`sums += d * detail::sum<float,float,32>(w_f * in_v)`). Variant
//   VT=1 evaluates the SAME element-wise operations of the same tree for G = R*M (row, token) pairs
//   at once (one wide add per tree level instead of G narrow ones; the accumulate `acc += d * S` is
//   one G-wide mul + one G-wide add): every output element sees the identical sequence of f32
//   roundings, only the instruction packing changes. Both are checked bit-for-bit against the M=1
//   kernel by tests/gpu_qwen4moe_lm_head_rows_test.rs.
//
// ARGMAX (same result as laiath_argmax_f32 with mask_eos = 0, element_wise_int4.cpp:3538):
//   that kernel returns the lowest index whose value equals the maximum (strict `>` scan from
//   (-inf, 0), ties to the lower index in its trees); NaN is never taken, and when no value exceeds
//   -inf the result is 0. Here every work-item scans its own rows in increasing order from
//   (-inf, 0) with strict `>`, writes one (value, index) partial per token, and a finalize kernel
//   reduces the partials with the same rule `(ov > mv) || (ov == mv && oi < mi)`. The rule is a
//   total order on the candidates, so the result does not depend on the reduction shape and is the
//   reference's result for every input (NaN and +-inf included).
//
// SCHEDULE: one ESIMD work-item per R consecutive weight rows (R*M accumulators, no SLM, no
// barriers). Per chunk of CHB blocks the work-item issues R weight loads of CHB*32 B and R scale
// loads, then per block loads the M x 32 input floats once (L1 hits) and reuses them for its R rows.
// The weight is streamed from DRAM exactly once for all M tokens.
//
// ROW GROUPS (KD-GDNIN, m = 9..20; m = 6..8 run one M-row grid): ng = ceil(m / 5) row groups (rows [5 g, 5 g + 5), the last group the rest) in
// the same rows launch: work-item (t, g) = id (t * ng + g) runs the M = 5 (last group: M = T) body of work-item t
// on the rows of group g, so each (row, token) value and each (value, index) partial is the M <= 5 kernel's one
// (bit-identical to the M=1 kernel). The ng work-items of one weight-row tile are adjacent, so the tile is read
// from DRAM once and the other groups hit the cache. The finalize kernel reduces the m rows' partials as before.
//
// Layouts: sc fp16 [nrows * ncols/32], va int8 [nrows * ncols] (SOA of weights.rs q8_0_kq_view),
// x f32 [m, ncols], logits f32 [m, nrows] (may be null: not written), argmax int32 [m].
// Returns 0, -4 bad args (m outside 1..20, ncols % 256 != 0, null pointer, sc/va/x not 16 B
// aligned), -1/-2/-3 SYCL / std / foreign exception.

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>
#include <cstdio>
#include <limits>
#include "ffi.h"

using namespace sycl::ext::intel::esimd;

extern sycl::queue& get_queue();

// Shipped schedule (B70 micro-benchmark, 248320 x 2048, tests/gpu_qwen4moe_lm_head_rows_test.rs):
// m <= 3: R = 8, CHB = 8; m = 4, 5: R = 4, CHB = 4 (R*M accumulators stay in registers); m = 6..8: one M-row grid,
// R = 4, CHB = 8; m = 9..20: row groups (below) on R = 4, CHB = 4; VT = 1.

namespace q4m_lm_head_rows_dgpu {

constexpr int QK = 32;
constexpr int GROUP = 5;   // rows of one row group (m <= GROUP: one M-row grid)
constexpr int M_MAX = 20;  // row cap (= LM_HEAD_ROWS_M_MAX)
static_assert(M_MAX > GROUP && M_MAX <= 4 * GROUP, "row groups 2..4 above GROUP");
constexpr int FIN_WG = 256;

// Work-item t of an M-row grid: rows t * R .. t * R + R - 1 of the weight for the M token rows at x (logits row j
// at logits + j * nrows when logits is non-null; partials of token j at pv / pi + j * nthreads + t).
template <int M, int R, int CHB, int VT>
ESIMD_INLINE void lmh_body(int t, const sycl::half* sc, const int8_t* va, const float* x, float* logits, float* pv,
                           int* pi, int nrows, int ncols, int nthreads) {
    constexpr int G = R * M;
    const int row0 = t * R;
    const int bpr = ncols / QK;

    // Rows past nrows load the last valid row (results discarded): no OOB load.
    int rowc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) rowc[r] = (row0 + r < nrows) ? row0 + r : nrows - 1;

    simd<float, G> acc = 0.0f;   // VT=1: acc[r*M + j]
    float sums[R][M];            // VT=0
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
      for (int j = 0; j < M; ++j) sums[r][j] = 0.0f;

    for (int c = 0; c < bpr; c += CHB) {
      simd<int8_t, CHB * QK> w[R];
      simd<sycl::half, CHB> d[R];
#pragma unroll
      for (int r = 0; r < R; ++r) {
        w[r] = block_load<int8_t, CHB * QK>(va + (size_t)rowc[r] * ncols + (size_t)c * QK,
                                             properties{alignment<16>});
        d[r] = block_load<sycl::half, CHB>(sc + (size_t)rowc[r] * bpr + c,
                                            properties{alignment<(CHB * 2 >= 16 ? 16 : CHB * 2)>});
      }
#pragma unroll
      for (int k = 0; k < CHB; ++k) {
        const int col = (c + k) * QK;
        simd<float, QK> in_v[M];
#pragma unroll
        for (int j = 0; j < M; ++j) in_v[j] = block_load<float, QK>(x + (size_t)j * ncols + col);

        if constexpr (VT == 0) {
#pragma unroll
          for (int r = 0; r < R; ++r) {
            float dd = (float)(sycl::half)d[r][k];
            simd<float, QK> w_f = convert<float>(w[r].template select<QK, 1>(k * QK).read());
#pragma unroll
            for (int j = 0; j < M; ++j)
              // TEXTUALLY IDENTICAL to the M=1 kernel's inner op.
              sums[r][j] += dd * detail::sum<float, float, QK>(w_f * in_v[j]);
          }
        } else {
          // Products p[g] = w_f[r] * x[j] (g = r*M + j), then the detail::sum tree level by level
          // over all G vectors at once: level L adds element i and element i + n/2 of each vector.
          simd<float, G * QK> p;
          simd<float, G> dv;
#pragma unroll
          for (int r = 0; r < R; ++r) {
            simd<float, QK> w_f = convert<float>(w[r].template select<QK, 1>(k * QK).read());
            dv.template select<M, 1>(r * M) = (float)(sycl::half)d[r][k];
#pragma unroll
            for (int j = 0; j < M; ++j) p.template select<QK, 1>((r * M + j) * QK) = w_f * in_v[j];
          }
          auto p2 = p.template bit_cast_view<float, G, QK>();
          simd<float, G * 16> s16 = p2.template select<G, 1, 16, 1>(0, 0) + p2.template select<G, 1, 16, 1>(0, 16);
          auto q2 = s16.template bit_cast_view<float, G, 16>();
          simd<float, G * 8> s8 = q2.template select<G, 1, 8, 1>(0, 0) + q2.template select<G, 1, 8, 1>(0, 8);
          auto e2 = s8.template bit_cast_view<float, G, 8>();
          simd<float, G * 4> s4 = e2.template select<G, 1, 4, 1>(0, 0) + e2.template select<G, 1, 4, 1>(0, 4);
          auto f2 = s4.template bit_cast_view<float, G, 4>();
          simd<float, G * 2> s2 = f2.template select<G, 1, 2, 1>(0, 0) + f2.template select<G, 1, 2, 1>(0, 2);
          simd<float, G> s1 = s2.template select<G, 2>(0) + s2.template select<G, 2>(1);
          simd<float, G> tmp = dv * s1;
          acc = acc + tmp;
        }
      }
    }

    float res[R][M];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
      for (int j = 0; j < M; ++j) res[r][j] = (VT == 0) ? sums[r][j] : (float)acc[r * M + j];

    if (logits != nullptr) {
#pragma unroll
      for (int j = 0; j < M; ++j)
#pragma unroll
        for (int r = 0; r < R; ++r)
          if (row0 + r < nrows) logits[(size_t)j * nrows + row0 + r] = res[r][j];
    }
#pragma unroll
    for (int j = 0; j < M; ++j) {
      float bv = -std::numeric_limits<float>::infinity();
      int bi = 0;
#pragma unroll
      for (int r = 0; r < R; ++r) {
        if (row0 + r < nrows && res[r][j] > bv) {
          bv = res[r][j];
          bi = row0 + r;
        }
      }
      pv[(size_t)j * nthreads + t] = bv;
      pi[(size_t)j * nthreads + t] = bi;
    }
}

template <int M, int R, int CHB, int VT>
struct MainK {
  const sycl::half* sc;
  const int8_t* va;
  const float* x;
  float* logits;   // nullable
  float* pv;       // [M][nthreads]
  int* pi;         // [M][nthreads]
  int nrows, ncols, nthreads;

  void operator()(sycl::id<1> idx) const SYCL_ESIMD_KERNEL {
    lmh_body<M, R, CHB, VT>((int)idx[0], sc, va, x, logits, pv, pi, nrows, ncols, nthreads);
  }
};

// Row-group form (m in GROUP + 1 .. M_MAX): work-item id = t * ng + g runs work-item t of the M = GROUP grid on row
// group g (the last group, g = ng - 1, of T rows: the M = T body).
template <int T, int R, int CHB>
struct MainKG {
  const sycl::half* sc;
  const int8_t* va;
  const float* x;
  float* logits;   // nullable
  float* pv;       // [m][nthreads]
  int* pi;         // [m][nthreads]
  int nrows, ncols, nthreads, ng;

  void operator()(sycl::id<1> idx) const SYCL_ESIMD_KERNEL {
    static_assert(T >= 1 && T <= GROUP, "last row group of 1..GROUP rows");
    const int id = (int)idx[0];
    const int t = id / ng;
    const int g = id - t * ng;
    const size_t r0 = (size_t)g * GROUP;
    float* lg = logits != nullptr ? logits + r0 * nrows : nullptr;
    if (g < ng - 1)
      lmh_body<GROUP, R, CHB, 1>(t, sc, va, x + r0 * ncols, lg, pv + r0 * nthreads, pi + r0 * nthreads, nrows, ncols,
                                 nthreads);
    else
      lmh_body<T, R, CHB, 1>(t, sc, va, x + r0 * ncols, lg, pv + r0 * nthreads, pi + r0 * nthreads, nrows, ncols,
                             nthreads);
  }
};

class lmh_rows_finalize;

static float* g_pv = nullptr;
static int* g_pi = nullptr;
static size_t g_cap = 0;   // elements per array

class lmh_rows_finalize2;

// Level-1 partials of the two-level finalize: FIN_NB chunk winners per token row.
constexpr int FIN_NB = 64;
static float* g_p2v = nullptr;
static int* g_p2i = nullptr;

// Argmax finalize in two launches (KD-LMH-FIN): work-group (j, b) reduces chunk b of token j's nthreads partials to
// one (value, index) candidate, then one work-group per token reduces its FIN_NB candidates. Every level uses the
// rule `(ov > mv) || (ov == mv && oi < mi)` from the candidate (-inf, 0); the rule is a total order on candidates
// (NaN never taken), so the winner does not depend on the reduction shape: the result equals the former one-level
// reduce (one 256-thread work-group per token scanning all partials, ~95 us at m 8) for every input.
static void finalize(sycl::queue& q, const float* pv, const int* pi, int* argmax, int nthreads, int m) {
  float* p2v = g_p2v;
  int* p2i = g_p2i;
  const int chunk = (nthreads + FIN_NB - 1) / FIN_NB;
  q.submit([&](sycl::handler& h) {
    sycl::local_accessor<float, 1> s_val(FIN_WG, h);
    sycl::local_accessor<int, 1> s_idx(FIN_WG, h);
    h.parallel_for<lmh_rows_finalize>(
        sycl::nd_range<1>((size_t)m * FIN_NB * FIN_WG, FIN_WG), [=](sycl::nd_item<1> item) {
          const int g = (int)item.get_group(0);
          const int j = g / FIN_NB;
          const int b = g - j * FIN_NB;
          const int tid = (int)item.get_local_id(0);
          const int lo = b * chunk;
          const int hi = lo + chunk < nthreads ? lo + chunk : nthreads;
          float bv = -std::numeric_limits<float>::infinity();
          int bi = 0;
          for (int i = lo + tid; i < hi; i += FIN_WG) {
            const float ov = pv[(size_t)j * nthreads + i];
            const int oi = pi[(size_t)j * nthreads + i];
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
          if (tid == 0) { p2v[g] = s_val[0]; p2i[g] = s_idx[0]; }
        });
  });
  q.submit([&](sycl::handler& h) {
    sycl::local_accessor<float, 1> s_val(FIN_NB, h);
    sycl::local_accessor<int, 1> s_idx(FIN_NB, h);
    h.parallel_for<lmh_rows_finalize2>(
        sycl::nd_range<1>((size_t)m * FIN_NB, FIN_NB), [=](sycl::nd_item<1> item) {
          const int j = (int)item.get_group(0);
          const int tid = (int)item.get_local_id(0);
          s_val[tid] = p2v[j * FIN_NB + tid];
          s_idx[tid] = p2i[j * FIN_NB + tid];
          sycl::group_barrier(item.get_group());
          for (int stride = FIN_NB / 2; stride > 0; stride >>= 1) {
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

// Partial (value, index) buffers: M_MAX rows x the work-items of the smallest R of any schedule (2), so switching
// schedules or row counts never re-allocates.
static bool ensure_partials(sycl::queue& q, int nrows) {
  const size_t need = (size_t)M_MAX * (size_t)((nrows + 1) / 2);
  if (!g_p2v) {
    g_p2v = sycl::malloc_device<float>((size_t)M_MAX * FIN_NB, q);
    g_p2i = sycl::malloc_device<int>((size_t)M_MAX * FIN_NB, q);
    if (!g_p2v || !g_p2i) return false;
  }
  if (need > g_cap) {
    if (g_pv) {
      q.wait();
      sycl::free(g_pv, q);
      sycl::free(g_pi, q);
    }
    g_pv = sycl::malloc_device<float>(need, q);
    g_pi = sycl::malloc_device<int>(need, q);
    if (!g_pv || !g_pi) { g_cap = 0; return false; }
    g_cap = need;
  }
  return true;
}

template <int M, int R, int CHB, int VT>
static int launch(sycl::queue& q, const sycl::half* sc, const int8_t* va, const float* x, float* logits,
                  int* argmax, int nrows, int ncols) {
  const int nthreads = (nrows + R - 1) / R;
  if (!ensure_partials(q, nrows)) return -2;
  float* pv = g_pv;
  int* pi = g_pi;
  q.submit([&](sycl::handler& h) {
    h.parallel_for(sycl::range<1>(nthreads),
                   MainK<M, R, CHB, VT>{sc, va, x, logits, pv, pi, nrows, ncols, nthreads});
  });
  finalize(q, pv, pi, argmax, nthreads, M);
  return 0;
}

// m in GROUP + 1 .. M_MAX: ng row groups, the last of T rows; same two launches.
template <int T, int R, int CHB>
static int launch_g(sycl::queue& q, const sycl::half* sc, const int8_t* va, const float* x, float* logits,
                    int* argmax, int nrows, int ncols, int m, int ng) {
  const int nthreads = (nrows + R - 1) / R;
  if (!ensure_partials(q, nrows)) return -2;
  float* pv = g_pv;
  int* pi = g_pi;
  q.submit([&](sycl::handler& h) {
    h.parallel_for(sycl::range<1>((size_t)nthreads * ng),
                   MainKG<T, R, CHB>{sc, va, x, logits, pv, pi, nrows, ncols, nthreads, ng});
  });
  finalize(q, pv, pi, argmax, nthreads, m);
  return 0;
}

// Row-group dispatch (m > GROUP) on the m >= 4 schedule (R = 4, CHB = 4).
static int dispatch_g(sycl::queue& q, const sycl::half* sc, const int8_t* va, const float* x, float* logits,
                      int* argmax, int nrows, int ncols, int m) {
  const int ng = (m + GROUP - 1) / GROUP;
  switch (m - GROUP * (ng - 1)) {
    case 1: return launch_g<1, 4, 4>(q, sc, va, x, logits, argmax, nrows, ncols, m, ng);
    case 2: return launch_g<2, 4, 4>(q, sc, va, x, logits, argmax, nrows, ncols, m, ng);
    case 3: return launch_g<3, 4, 4>(q, sc, va, x, logits, argmax, nrows, ncols, m, ng);
    case 4: return launch_g<4, 4, 4>(q, sc, va, x, logits, argmax, nrows, ncols, m, ng);
    case 5: return launch_g<5, 4, 4>(q, sc, va, x, logits, argmax, nrows, ncols, m, ng);
    default: return -4;
  }
}

template <int R, int CHB, int VT>
static int dispatch_m(sycl::queue& q, const sycl::half* sc, const int8_t* va, const float* x, float* logits,
                      int* argmax, int nrows, int ncols, int m) {
  switch (m) {
    case 1: return launch<1, R, CHB, VT>(q, sc, va, x, logits, argmax, nrows, ncols);
    case 2: return launch<2, R, CHB, VT>(q, sc, va, x, logits, argmax, nrows, ncols);
    case 3: return launch<3, R, CHB, VT>(q, sc, va, x, logits, argmax, nrows, ncols);
    case 4: return launch<4, R, CHB, VT>(q, sc, va, x, logits, argmax, nrows, ncols);
    case 5: return launch<5, R, CHB, VT>(q, sc, va, x, logits, argmax, nrows, ncols);
    default: return -4;
  }
}

static bool args_ok(const void* sc, const void* va, const float* x, const int* argmax, int nrows, int ncols,
                    int m, int chb) {
  if (!sc || !va || !x || !argmax) return false;
  if (m < 1 || m > M_MAX || nrows < 1 || ncols < QK * chb || ncols % (QK * chb) != 0) return false;
  if (((uintptr_t)sc | (uintptr_t)va | (uintptr_t)x) & 15) return false;
  return true;
}

}  // namespace q4m_lm_head_rows_dgpu

// Shipped configuration (see the schedule note above).
extern "C" LAIATH_API int laiath_qwen4moe_lm_head_rows_q8_0_dgpu(
    const uint16_t* sc, const int8_t* va, const float* x, float* logits, int32_t* argmax,
    int nrows, int ncols, int m) {
  using namespace q4m_lm_head_rows_dgpu;
  try {
    if (!args_ok(sc, va, x, argmax, nrows, ncols, m, 8)) return -4;
    auto& q = get_queue();
    if (m <= 3)
      return dispatch_m<8, 8, 1>(q, (const sycl::half*)sc, va, x, logits, (int*)argmax, nrows, ncols, m);
    if (m <= GROUP)
      return dispatch_m<4, 4, 1>(q, (const sycl::half*)sc, va, x, logits, (int*)argmax, nrows, ncols, m);
    // m = 6..8 (the batched verify at N = 4, M = 2): one M-row grid, R = 4, CHB = 8 (B70 sweep, m = 8: 1792 us vs
    // 2192 us for the 5 + 3 row groups; m = 6: 1331 vs 1840). Same per-(row, token) operations as every schedule.
    if (m <= 8) {
      const sycl::half* s = (const sycl::half*)sc;
      if (m == 6) return launch<6, 4, 8, 1>(q, s, va, x, logits, (int*)argmax, nrows, ncols);
      if (m == 7) return launch<7, 4, 8, 1>(q, s, va, x, logits, (int*)argmax, nrows, ncols);
      return launch<8, 4, 8, 1>(q, s, va, x, logits, (int*)argmax, nrows, ncols);
    }
    return dispatch_g(q, (const sycl::half*)sc, va, x, logits, (int*)argmax, nrows, ncols, m);
  } catch (const sycl::exception& e) {
    std::fprintf(stderr, "[LAIATH] qwen4moe_lm_head_rows_q8_0 error: %s\n", e.what());
    return -1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[LAIATH] qwen4moe_lm_head_rows_q8_0 error: %s\n", e.what());
    return -2;
  } catch (...) {
    std::fprintf(stderr, "[LAIATH] qwen4moe_lm_head_rows_q8_0 unknown foreign exception\n");
    return -3;
  }
}
