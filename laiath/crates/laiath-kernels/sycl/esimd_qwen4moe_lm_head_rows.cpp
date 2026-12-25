// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// qwen4moe MTP verify LM head for m = 1..5 rows in ONE weight pass, with a fused per-row argmax
// (task 12-05-qwen4-35b-a3b-s2-perf, round 3, lm_head track). Qwen4Moe only; new symbols only.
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
// Layouts: sc fp16 [nrows * ncols/32], va int8 [nrows * ncols] (SOA of weights.rs q8_0_kq_view),
// x f32 [m, ncols], logits f32 [m, nrows] (may be null: not written), argmax int32 [m].
// Returns 0, -4 bad args (m outside 1..80, ncols % 256 != 0, null pointer, sc/va/x not 16 B
// aligned), -1/-2/-3 SYCL / std / foreign exception.
//
// ROW TILES (qwen4moe MTP batch, KB1: m = 6..80, BATCH_ROWS_MAX): MainKTiled, one work-item per R = 4 weight
// rows, CHB = 4, the accumulators of ALL m rows in registers (R x 80 f32 = 20 GRF, layout [tile][r][j]); per
// chunk the weight slices are loaded once and the input rows are walked in tiles of MT = 4..6 rows (tl_mt:
// fewest tiles, then row slots; unrolled over the possible tiles, a tile at or past m skipped by a uniform
// branch; a tile row past m reads row m - 1, not stored). Each tile runs the VT = 1 element-wise sequence for G = R * MT pairs, so every (row, token) output is
// the M=1 kernel's value bit for bit; the weight is streamed from DRAM once for all m rows. The argmax finalize
// is two-level (m x FIN_NB chunk work-groups, then m work-groups; see finalize). The entry makes exactly three
// submissions (rows pass + two finalize levels) for every m: the finalize needs every partial of a row, which a
// single launch cannot order without a grid-wide sync.

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>
#include <cstdio>
#include <limits>
#include "ffi.h"
#include "exec_ctx.h"

using namespace sycl::ext::intel::esimd;

extern sycl::queue& get_queue();

// Shipped schedule (B70 micro-benchmark, 248320 x 2048, tests/gpu_qwen4moe_lm_head_rows_test.rs):
// m <= 3: R = 8, CHB = 8; m >= 4: R = 4, CHB = 4 (R*M accumulators stay in registers); VT = 1.

namespace q4m_lm_head_rows {

constexpr int QK = 32;
constexpr int M_MAX = 80;      // laiath_kernels::qwen4moe::BATCH_ROWS_MAX
constexpr int M_SMALL = 5;     // m <= M_SMALL: the per-m instantiations (unchanged)
constexpr int FIN_WG = 256;
constexpr int TL_R = 4, TL_CHB = 4;  // row-tile schedule (rows per tile MT: tl_mt below)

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
    constexpr int G = R * M;
    const int t = (int)idx[0];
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
};

// Row-tile pass (m = 6..80). See ROW TILES above. The pass is ALU-bound on PTL (cost ~ row slots = tiles x MT:
// 7.3 / 10.9 / 14.5 ms at 2 / 3 / 4 tiles of 5), so MT is chosen per m (tl_mt) for the fewest tiles / row slots; per
// (row, token) the operation sequence does not depend on MT (only the instruction packing G = R * MT changes).
template <int MT>
struct MainKTiled {
  const sycl::half* sc;
  const int8_t* va;
  const float* x;
  float* logits;   // nullable
  float* pv;       // [m][nthreads]
  int* pi;         // [m][nthreads]
  int nrows, ncols, nthreads, m;

  void operator()(sycl::id<1> idx) const SYCL_ESIMD_KERNEL {
    constexpr int R = TL_R, CHB = TL_CHB, NT = (M_MAX + MT - 1) / MT;
    constexpr int G = R * MT;
    const int t = (int)idx[0];
    const int row0 = t * R;
    const int bpr = ncols / QK;
    const int nt = (m + MT - 1) / MT;

    int rowc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) rowc[r] = (row0 + r < nrows) ? row0 + r : nrows - 1;

    simd<float, NT * G> acc = 0.0f;   // acc[tt*G + r*MT + j]
    for (int c = 0; c < bpr; c += CHB) {
      simd<int8_t, CHB * QK> w[R];
      simd<sycl::half, CHB> d[R];
#pragma unroll
      for (int r = 0; r < R; ++r) {
        w[r] = block_load<int8_t, CHB * QK>(va + (size_t)rowc[r] * ncols + (size_t)c * QK, properties{alignment<16>});
        d[r] = block_load<sycl::half, CHB>(sc + (size_t)rowc[r] * bpr + c, properties{alignment<8>});
      }
#pragma unroll
      for (int k = 0; k < CHB; ++k) {
        const int col = (c + k) * QK;
        simd<float, G> dv;
        simd<float, QK> w_f[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
          w_f[r] = convert<float>(w[r].template select<QK, 1>(k * QK).read());
          dv.template select<MT, 1>(r * MT) = (float)(sycl::half)d[r][k];
        }
#pragma unroll
        for (int tt = 0; tt < NT; ++tt) {
          if (tt < nt) {
            simd<float, QK> in_v[MT];
#pragma unroll
            for (int j = 0; j < MT; ++j) {
              const int jr = tt * MT + j < m ? tt * MT + j : m - 1;
              in_v[j] = block_load<float, QK>(x + (size_t)jr * ncols + col);
            }
            simd<float, G * QK> p;
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
              for (int j = 0; j < MT; ++j) p.template select<QK, 1>((r * MT + j) * QK) = w_f[r] * in_v[j];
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
            simd<float, G> a = acc.template select<G, 1>(tt * G);
            a = a + tmp;
            acc.template select<G, 1>(tt * G) = a;
          }
        }
      }
    }

#pragma unroll
    for (int tt = 0; tt < NT; ++tt) {
      if (tt < nt) {
#pragma unroll
        for (int j = 0; j < MT; ++j) {
          const int jj = tt * MT + j;
          if (jj < m) {
            float bv = -std::numeric_limits<float>::infinity();
            int bi = 0;
#pragma unroll
            for (int r = 0; r < R; ++r) {
              const float v = acc[tt * G + r * MT + j];
              if (logits != nullptr && row0 + r < nrows) logits[(size_t)jj * nrows + row0 + r] = v;
              if (row0 + r < nrows && v > bv) {
                bv = v;
                bi = row0 + r;
              }
            }
            pv[(size_t)jj * nthreads + t] = bv;
            pi[(size_t)jj * nthreads + t] = bi;
          }
        }
      }
    }
  }
};

class lmh_rows_finalize;
class lmh_rows_finalize2;

static float* g_pv = nullptr;
static int* g_pi = nullptr;
static size_t g_cap = 0;   // elements per array

// Level-1 candidates of the two-level finalize: FIN_NB chunk winners per token row, M_MAX rows (allocated once).
constexpr int FIN_NB = 64;
static float* g_p2v = nullptr;
static int* g_p2i = nullptr;

// Argmax finalize in two launches (two-level, as PR #323 672a645b2): work-group (j, b) reduces chunk b of row j's
// nthreads partials to one (value, index) candidate, then one work-group per row reduces its FIN_NB candidates.
// Every level uses the rule `(ov > mv) || (ov == mv && oi < mi)` from the candidate (-inf, 0); the rule is a total
// order on candidates (NaN never taken), so the winner does not depend on the reduction shape and equals the former
// one-level reduce (one 256-thread work-group per row scanning all ~62K partials, m work-groups on the whole GPU).
static void finalize(sycl::queue& q, const float* pv, const int* pi, float* p2v, int* p2i, int* argmax,
                     int nthreads, int m) {
  const int chunk = (nthreads + FIN_NB - 1) / FIN_NB;
  LAIATH_COUNT_SUBMIT();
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
  LAIATH_COUNT_SUBMIT();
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

// Partial arrays: sized for the per-m schedules at their smallest R (2) with M_SMALL rows, and for the row-tile
// schedule (R = TL_R) with M_MAX rows, so no call re-allocates after the first of each kind.
struct Partials {
  float* pv;
  int* pi;
  float* p2v;
  int* p2i;
};

static int ensure_partials(sycl::queue& q, int nrows, bool tiled, Partials& pt) {
  const size_t need_small = (size_t)M_SMALL * (size_t)((nrows + 1) / 2);
  const size_t need_tiled = (size_t)M_MAX * (size_t)((nrows + TL_R - 1) / TL_R);
  const size_t need = tiled ? (need_small > need_tiled ? need_small : need_tiled) : need_small;
  if (laiath_exec_tls_ctx) {
    // Multi-card (KD2b, S9): this card's own grow-only partials (a grow drains the queue first, as below).
    pt.pv = static_cast<float*>(laiath_ctx_scratch("qwen4moe.lm_head_rows.pv", need * sizeof(float)));
    pt.pi = static_cast<int*>(laiath_ctx_scratch("qwen4moe.lm_head_rows.pi", need * sizeof(int)));
    pt.p2v = static_cast<float*>(laiath_ctx_scratch("qwen4moe.lm_head_rows.p2v", (size_t)M_MAX * FIN_NB * sizeof(float)));
    pt.p2i = static_cast<int*>(laiath_ctx_scratch("qwen4moe.lm_head_rows.p2i", (size_t)M_MAX * FIN_NB * sizeof(int)));
    return (pt.pv && pt.pi && pt.p2v && pt.p2i) ? 0 : -2;
  }
  if (!g_p2v) {
    g_p2v = sycl::malloc_device<float>((size_t)M_MAX * FIN_NB, q);
    g_p2i = sycl::malloc_device<int>((size_t)M_MAX * FIN_NB, q);
    if (!g_p2v || !g_p2i) return -2;
  }
  if (need > g_cap) {
    if (g_pv) {
      q.wait();
      sycl::free(g_pv, q);
      sycl::free(g_pi, q);
    }
    g_pv = sycl::malloc_device<float>(need, q);
    g_pi = sycl::malloc_device<int>(need, q);
    if (!g_pv || !g_pi) { g_cap = 0; return -2; }
    g_cap = need;
  }
  pt = Partials{g_pv, g_pi, g_p2v, g_p2i};
  return 0;
}

template <int M, int R, int CHB, int VT>
static int launch(sycl::queue& q, const sycl::half* sc, const int8_t* va, const float* x, float* logits,
                  int* argmax, int nrows, int ncols) {
  const int nthreads = (nrows + R - 1) / R;
  Partials pt{};
  const int rc = ensure_partials(q, nrows, false, pt);
  if (rc != 0) return rc;
  float* pv = pt.pv;
  int* pi = pt.pi;
  LAIATH_COUNT_SUBMIT();
  q.submit([&](sycl::handler& h) {
    h.parallel_for(sycl::range<1>(nthreads),
                   MainK<M, R, CHB, VT>{sc, va, x, logits, pv, pi, nrows, ncols, nthreads});
  });
  finalize(q, pv, pi, pt.p2v, pt.p2i, argmax, nthreads, M);
  return 0;
}

// Rows per tile for m rows over MT in {4, 5, 6}: the fewest tiles ceil(m / MT), then the fewest row slots
// tiles * MT (PTL, 248320 x 2048: m = 9 as 3 tiles of 3 = 8.8 ms vs 2 tiles of 5 = 7.4 ms; m = 12 as 2 x 6 = 9.0 ms
// vs 3 x 5 = 10.9 ms; m = 8 as 2 x 4 = 6.1 ms vs 2 x 5 = 7.3 ms).
static int tl_mt(int m) {
  int best = 5, tiles = (m + 4) / 5, slots = tiles * 5;
  for (int mt = 4; mt <= 6; ++mt) {
    const int tl = (m + mt - 1) / mt, sl = tl * mt;
    if (tl < tiles || (tl == tiles && sl < slots)) { best = mt; tiles = tl; slots = sl; }
  }
  return best;
}

static int launch_tiled(sycl::queue& q, const sycl::half* sc, const int8_t* va, const float* x, float* logits,
                        int* argmax, int nrows, int ncols, int m) {
  const int nthreads = (nrows + TL_R - 1) / TL_R;
  Partials pt{};
  const int rc = ensure_partials(q, nrows, true, pt);
  if (rc != 0) return rc;
  float* pv = pt.pv;
  int* pi = pt.pi;
  LAIATH_COUNT_SUBMIT();
  auto run = [&](auto mtc) {
    constexpr int MT = decltype(mtc)::value;
    q.submit([&](sycl::handler& h) {
      h.parallel_for(sycl::range<1>(nthreads), MainKTiled<MT>{sc, va, x, logits, pv, pi, nrows, ncols, nthreads, m});
    });
  };
  switch (tl_mt(m)) {
    case 4: run(std::integral_constant<int, 4>{}); break;
    case 6: run(std::integral_constant<int, 6>{}); break;
    default: run(std::integral_constant<int, 5>{}); break;
  }
  finalize(q, pv, pi, pt.p2v, pt.p2i, argmax, nthreads, m);
  return 0;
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
    default:
      if (m < 1 || m > M_MAX) return -4;
      return launch_tiled(q, sc, va, x, logits, argmax, nrows, ncols, m);  // m = 6..80, schedule-independent
  }
}

static bool args_ok(const void* sc, const void* va, const float* x, const int* argmax, int nrows, int ncols,
                    int m, int chb) {
  if (!sc || !va || !x || !argmax) return false;
  if (m < 1 || m > M_MAX || nrows < 1 || ncols < QK * chb || ncols % (QK * chb) != 0) return false;
  if (m > M_SMALL && ncols % (QK * TL_CHB) != 0) return false;
  if (((uintptr_t)sc | (uintptr_t)va | (uintptr_t)x) & 15) return false;
  return true;
}

}  // namespace q4m_lm_head_rows

// Shipped configuration (see the schedule note above).
extern "C" LAIATH_API int laiath_qwen4moe_lm_head_rows_q8_0(
    const uint16_t* sc, const int8_t* va, const float* x, float* logits, int32_t* argmax,
    int nrows, int ncols, int m) {
  using namespace q4m_lm_head_rows;
  try {
    if (!args_ok(sc, va, x, argmax, nrows, ncols, m, 8)) return -4;
    auto& q = get_queue();
    if (m <= 3)
      return dispatch_m<8, 8, 1>(q, (const sycl::half*)sc, va, x, logits, (int*)argmax, nrows, ncols, m);
    return dispatch_m<4, 4, 1>(q, (const sycl::half*)sc, va, x, logits, (int*)argmax, nrows, ncols, m);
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
