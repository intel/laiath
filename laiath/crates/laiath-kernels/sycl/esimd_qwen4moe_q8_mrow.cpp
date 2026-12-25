// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// qwen4moe MTP verify: m-row (m = 2..5) Q8_0 SOA matvec over up to THREE weight matrices that share one
// f32 input, in ONE launch, one weight read for all m rows (task 12-05-qwen4-35b-a3b-s2-perf, round 3,
// q8 track). Qwen4Moe only; new symbols only.
//
// Replaces, for the m rows of an MTP verify chunk, the per-row loop of
// quant_matvec_batched_soa_kq_no_onednn (utils.rs Q8_0 arm)
//   for each matrix i, for t in 0..m:
//     laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd(sc_i, va_i, x + t*ncols, out_i + t*nrows_i, nrows_i, ncols)
// e.g. the FA layer's Q+gate (8192 x 2048), K (512 x 2048) and V (512 x 2048) projections of the
// normed hidden state: 9 launches -> 1.
//
// NUMERICS (bit-identical to the M=1 aosparity kernel, esimd_dequant_matvec.cpp:866):
//   per (weight row n, input row t): one f32 accumulator, blocks b = 0..NB-1 in increasing order,
//     acc = fma(d_b, S_b, acc) from acc = +0.0f,   S_b = sum32(w_f * x_b) by the ESIMD `detail::sum`
//     tree (halves 16|16, 8|8, 4|4, 2|2, 1|1: esimd/math.hpp reduce_single, every add rounded),
//     d_b = (float)half scale, w_f = convert<float>(int8 block).
//   The SYCL TUs are compiled with -fno-associative-math -fno-reciprocal-math -ffp-contract=off
//   (build.rs deterministic_fp_args): the tree keeps its source order, but the ESIMD (VC) backend
//   still forms a `mad` for `sum += d * S` (B70 JIT ISA of the M=1 kernel: mul(32), add(16/8/4/1),
//   then `mad (1) sum = sum + d * S`), i.e. a fused multiply-add per block. Here the S_b of different
//   blocks are computed in parallel (K split over the work-group, the tree evaluated for many
//   32-vectors at once, the layout of esimd_qwen4moe_lm_head_rows.cpp VT=1) and written to SLM; the
//   chain `acc = acc + d_b * S_b` then runs in block order with d and S in registers, so the backend
//   forms the same `mad` per block. The accumulator starts from a RUNTIME zero (Mats::zero): from a
//   literal 0.0f the backend folds step 0 into a mul and fuses step 1's mul instead (measured: a few
//   ulp off in ~4% of the outputs). With an M-wide accumulator (m >= 2) the result is bit-identical
//   to the per-row loop; an M=1 instantiation pairs differently and is not offered (m = 1 is the M=1
//   kernel). Checked bit-for-bit against the per-row loop for every shipped (m, schedule) by
//   tests/gpu_qwen4moe_q8_mrow_test.rs and r2r_qwen4moe_q8_mrow.
//
// SCHEDULE (template M, R, BPT; NB = ncols / 32 = 64):
//   one work-group of KS = NB / BPT ESIMD threads per R consecutive weight rows of one matrix.
//   Thread k owns blocks [k*BPT, k*BPT + BPT): it loads the R weight slices (R x BPT*32 int8) and
//   the m x BPT*32 input floats once, computes S for its blocks for all R x m pairs and stores them
//   to SLM s[(r*M + j)*NB + b]. After one barrier, thread r < R loads the NB scales of weight row r,
//   runs the m accumulate chains of that row (an m-wide fma per block) and writes
//   out_i[j*nrows_i + row]. Work-groups 0..e0-1 cover matrix 0, e0..e1-1 matrix 1, e1..e2-1 matrix 2.
//   SLM is written once (disjoint slots per thread) and read once after the barrier: no reuse, no
//   second barrier.
//
// Layouts: sc_i fp16 [nrows_i * NB], va_i int8 [nrows_i * ncols] (SOA of weights.rs q8_0_kq_view),
// x f32 [m, ncols], out_i f32 [m, nrows_i]. Requires ncols == 2048, nrows_i % R == 0 (nrows_i == 0
// = matrix unused; matrix 0 must be used), sc/va/x 16 B aligned, out 4 B aligned.
// m outside 1..80 is refused (-4). Returns 0, -4 bad args (nothing launched), -1/-2/-3 SYCL / std / foreign exception.
//
// ROW TILES (qwen4moe MTP batch, KB1: m = 1 and m = 6..80, BATCH_ROWS_MAX): the same work-group / thread layout;
// each thread loads its R weight slices ONCE into registers and walks ceil(m / MT) input-row tiles of MT = 5 rows
// inside the work-item (per tile: inputs, S into SLM, barrier, the M = 5 accumulate chains, barrier before the SLM
// slots are reused). A tile row past m loads input row m - 1 (results not written). Every output lane runs the
// M = 5 instantiation's arithmetic, so row t equals the per-row M=1 loop on row t (bit-identical; m = 2..5 keep
// their own instantiations, unchanged). The weights are read from memory once per launch for all m rows; one
// q.submit per call (LAIATH_COUNT_SUBMIT).

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>
#include <cstdio>
#include "ffi.h"

using namespace sycl::ext::intel::esimd;

extern sycl::queue& get_queue();

namespace q4m_q8_mrow {

constexpr int QK = 32;
constexpr int NB = 64;  // ncols = 2048
constexpr int M_MIN = 1;  // m = 1 and m > 5 run the row-tile path (M = 5 lanes, see ROW TILES)
constexpr int M_MAX = 80; // laiath_kernels::qwen4moe::BATCH_ROWS_MAX
constexpr int MT = 5;     // row-tile width of the row-tile path

struct Mats {
  const sycl::half* sc[3];
  const int8_t* va[3];
  float* out[3];
  int nrows[3];
  int e0, e1;  // work-group prefix ends of matrices 0 and 1
  // Runtime 0.0f (set by the host): the accumulators start from it so the compiler cannot fold the
  // first `0 + d*S` into a mul and then fuse the second step's mul instead (that pairs
  // round(d0*S0 + round(d1*S1)) where the M=1 kernel computes fma(d1, S1, fma(d0, S0, 0))).
  float zero;
};

template <int M, int R, int BPT, bool TILED>
SYCL_ESIMD_FUNCTION static inline void body(sycl::nd_item<1> it, const Mats& mt, const float* x, int m) {
  constexpr int KS = NB / BPT;
  constexpr int W = BPT * QK;  // floats / int8 per thread slice
  constexpr int G = M * BPT;   // 32-vectors per tree evaluation
  static_assert(NB % BPT == 0, "BPT must divide NB");
  static_assert(KS >= R, "need one thread per weight row for the accumulate chains");
  slm_init<R * M * NB * 4>();

  const int k = (int)it.get_local_id(0);
  const int wg = (int)it.get_group(0);
  const int mat = wg < mt.e0 ? 0 : (wg < mt.e1 ? 1 : 2);
  const int wg0 = mat == 0 ? 0 : (mat == 1 ? mt.e0 : mt.e1);
  // Constant-index field picks: a runtime index into the by-value kernel argument copies it to private memory.
  const sycl::half* sc = mat == 0 ? mt.sc[0] : (mat == 1 ? mt.sc[1] : mt.sc[2]);
  const int8_t* va = mat == 0 ? mt.va[0] : (mat == 1 ? mt.va[1] : mt.va[2]);
  float* out = mat == 0 ? mt.out[0] : (mat == 1 ? mt.out[1] : mt.out[2]);
  const int nrows = mat == 0 ? mt.nrows[0] : (mat == 1 ? mt.nrows[1] : mt.nrows[2]);
  const int row0 = (wg - wg0) * R;
  constexpr int ncols = NB * QK;
  const int c0 = k * BPT;

  // Weight slices + scales of the R rows first (memory-level parallelism), then the inputs.
  simd<int8_t, W> w[R];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const size_t row = (size_t)(row0 + r);
    w[r] = block_load<int8_t, W>(va + row * ncols + (size_t)c0 * QK, properties{alignment<16>});
  }
  // Scales of the accumulate-chain row (thread k < R) are loop-invariant across row tiles.
  simd<float, NB> dv;
  if (TILED && k < R)
    dv = convert<float>(block_load<sycl::half, NB>(sc + (size_t)(row0 + k) * NB, properties{alignment<16>}));
  const int ntiles = TILED ? (m + M - 1) / M : 1;
  for (int tt = 0; tt < ntiles; ++tt) {
  const int j0 = tt * M;
  simd<float, M * W> xin;
#pragma unroll
  for (int j = 0; j < M; ++j) {
    // TILED: a tile row past m re-reads row m - 1 (its outputs are not written).
    const int jr = TILED ? (j0 + j < m ? j0 + j : m - 1) : j;
#pragma unroll
    for (int q = 0; q < BPT; ++q)
      xin.template select<QK, 1>(j * W + q * QK) =
          block_load<float, QK>(x + (size_t)jr * ncols + (size_t)(c0 + q) * QK, properties{alignment<16>});
  }

#pragma unroll
  for (int r = 0; r < R; ++r) {
    simd<float, W> w_f = convert<float>(w[r]);
    // p[g], g = j*BPT + q: the 32 products of block c0+q with input row j.
    simd<float, G * QK> p;
#pragma unroll
    for (int j = 0; j < M; ++j) p.template select<W, 1>(j * W) = w_f * xin.template select<W, 1>(j * W);
    // detail::sum tree, level by level over all G vectors at once.
    auto p2 = p.template bit_cast_view<float, G, QK>();
    simd<float, G * 16> s16 = p2.template select<G, 1, 16, 1>(0, 0) + p2.template select<G, 1, 16, 1>(0, 16);
    auto q2 = s16.template bit_cast_view<float, G, 16>();
    simd<float, G * 8> s8 = q2.template select<G, 1, 8, 1>(0, 0) + q2.template select<G, 1, 8, 1>(0, 8);
    auto e2 = s8.template bit_cast_view<float, G, 8>();
    simd<float, G * 4> s4 = e2.template select<G, 1, 4, 1>(0, 0) + e2.template select<G, 1, 4, 1>(0, 4);
    auto f2 = s4.template bit_cast_view<float, G, 4>();
    simd<float, G * 2> s2 = f2.template select<G, 1, 2, 1>(0, 0) + f2.template select<G, 1, 2, 1>(0, 2);
    simd<float, G> s1 = s2.template select<G, 2>(0) + s2.template select<G, 2>(1);
#pragma unroll
    for (int j = 0; j < M; ++j) {
      simd<float, BPT> sj = s1.template select<BPT, 1>(j * BPT);
      slm_block_store<float, BPT>((uint32_t)(((r * M + j) * NB + c0) * 4), sj);
    }
  }

  barrier();

  if (k < R) {
    const int r = k;
    simd<float, M * NB> tv;
#pragma unroll
    for (int i = 0; i < M * NB / 64; ++i)
      tv.template select<64, 1>(i * 64) = slm_block_load<float, 64>((uint32_t)((r * M * NB + i * 64) * 4));
    const size_t row = (size_t)(row0 + r);
    if constexpr (!TILED)  // m = 2..5: loaded here as before (unchanged schedule)
      dv = convert<float>(block_load<sycl::half, NB>(sc + row * NB, properties{alignment<16>}));
    simd<float, M> acc = mt.zero;
#pragma unroll
    for (int b = 0; b < NB; ++b) {
      simd<float, M> tmp = dv[b] * tv.template select<M, (M > 1 ? NB : 1)>(b);
      acc = acc + tmp;
    }
#pragma unroll
    for (int j = 0; j < M; ++j)
      if (!TILED || j0 + j < m) out[(size_t)(j0 + j) * nrows + row] = acc[j];
  }
  if (TILED && tt + 1 < ntiles) barrier();  // SLM slots are rewritten by the next tile
  }
}

template <int M, int R, int BPT, bool TILED>
static void launch(sycl::queue& q, const Mats& mt, const float* x, int n_wg, int m) {
  constexpr int KS = NB / BPT;
  LAIATH_COUNT_SUBMIT();
  q.submit([&](sycl::handler& h) {
    h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t)n_wg * KS), sycl::range<1>(KS)),
                   [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { body<M, R, BPT, TILED>(it, mt, x, m); });
  });
}

template <int R, int BPT>
static int dispatch_m(sycl::queue& q, const Mats& mt, const float* x, int n_wg, int m) {
  switch (m) {
    case 2: launch<2, R, BPT, false>(q, mt, x, n_wg, m); return 0;
    case 3: launch<3, R, BPT, false>(q, mt, x, n_wg, m); return 0;
    case 4: launch<4, R, BPT, false>(q, mt, x, n_wg, m); return 0;
    case 5: launch<5, R, BPT, false>(q, mt, x, n_wg, m); return 0;
    default:
      if (m < M_MIN || m > M_MAX) return -4;
      launch<MT, R, BPT, true>(q, mt, x, n_wg, m);  // m = 1 or 6..80: row tiles of MT
      return 0;
  }
}

// Validates and fills the descriptor; returns the total work-group count, or -4.
static int setup(Mats& mt, const uint16_t* const sc[3], const int8_t* const va[3], float* const out[3],
                 const int nrows[3], const float* x, int ncols, int m, int R) {
  if (!x || ncols != NB * QK || m < M_MIN || m > M_MAX) return -4;
  if ((uintptr_t)x & 15) return -4;
  int wg = 0;
  int ends[3];
  for (int i = 0; i < 3; ++i) {
    const int n = nrows[i];
    if (n < 0 || n % R != 0 || (i == 0 && n == 0)) return -4;
    if (n > 0) {
      if (!sc[i] || !va[i] || !out[i]) return -4;
      if ((((uintptr_t)sc[i]) | ((uintptr_t)va[i])) & 15) return -4;
      if ((uintptr_t)out[i] & 3) return -4;
    }
    mt.sc[i] = (const sycl::half*)sc[i];
    mt.va[i] = va[i];
    mt.out[i] = out[i];
    mt.nrows[i] = n;
    wg += n / R;
    ends[i] = wg;
  }
  mt.zero = 0.0f;
  mt.e0 = ends[0];
  mt.e1 = ends[1];
  return wg;
}

}  // namespace q4m_q8_mrow

// Shipped schedule (B70 micro-benchmark, tests/gpu_qwen4moe_q8_mrow_test.rs): R = 8, BPT = 4.
extern "C" LAIATH_API int laiath_qwen4moe_q8_0_mrow(
    const uint16_t* sc0, const int8_t* va0, float* out0, int nrows0,
    const uint16_t* sc1, const int8_t* va1, float* out1, int nrows1,
    const uint16_t* sc2, const int8_t* va2, float* out2, int nrows2,
    const float* x, int ncols, int m) {
  using namespace q4m_q8_mrow;
  try {
    const uint16_t* sc[3] = {sc0, sc1, sc2};
    const int8_t* va[3] = {va0, va1, va2};
    float* out[3] = {out0, out1, out2};
    const int nr[3] = {nrows0, nrows1, nrows2};
    Mats mt;
    const int n_wg = setup(mt, sc, va, out, nr, x, ncols, m, 8);
    if (n_wg < 0) return n_wg;
    return dispatch_m<8, 4>(get_queue(), mt, x, n_wg, m);
  } catch (const sycl::exception& e) {
    std::fprintf(stderr, "[LAIATH] qwen4moe_q8_0_mrow error: %s\n", e.what());
    return -1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[LAIATH] qwen4moe_q8_0_mrow error: %s\n", e.what());
    return -2;
  } catch (...) {
    std::fprintf(stderr, "[LAIATH] qwen4moe_q8_0_mrow unknown foreign exception\n");
    return -3;
  }
}
