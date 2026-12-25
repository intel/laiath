// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// qwen4moe MTP verify GDN layer over m = 2..5 rows with ONE read of the projection weights (S2 perf r3, GDN
// track). Qwen4Moe only; new symbols only; the m = 1 AR decode kernels (esimd_qwen4moe_gdn_inproj.cpp,
// esimd_qwen4moe_gdn_core_decode.cpp) are not touched. Per row, every output is bit-identical to the AR step
// (laiath_qwen4moe_gdn_inproj_decode + laiath_qwen4moe_gdn_core_decode on that row): the per-row operation
// sequence (accumulation order, fma / mul / add chain, reductions) is the m = 1 kernels' one, only the weight
// read is shared across rows.
//
// E1 laiath_qwen4moe_gdn_inproj_rows (1 launch, m = 2..20): the m = 1 in-proj grid (alpha | beta | gate | qkv,
//    12352 rows, KS 4, TPW 2, WAVE_DEPTH 10, transposed 2D block loads), every lane keeps m accumulators: one weight
//    block message feeds m row dots (the int8 -> f32 conversion is shared, each row's fma chain is the m = 1 chain).
//    Outputs row-major [m][rows] per projection. m <= 5 is one M-row grid; m in 6..20 (KD-GDNIN, row cap 20 for the
//    batched MTP verify N x M) runs ceil(m / 5) row groups of the same body in the same launch (a grid dimension
//    interleaved with the tile pairs; the last group takes the remaining 1..5 rows).
//    Merge of main into the MTP batch branch: the rows entry takes m = 1..80 and runs m = 1 and m = 6..80 on the
//    row-tile variant launch_tiled (KB1, below); the row-group form launch_g is no longer reached by the entry.
// E2 laiath_qwen4moe_gdn_core_rows (m + 1 launches): K1 of the AR core once per row (the recurrence and the conv
//    are sequential across rows), with the recurrence state read from state_in[t] and written to state_out[t]
//    (the per-row snapshot chain without a state copy), then ONE K2 (Q8_0 ssm_out matvec) for all m rows: each
//    512-wide weight chunk is dequantized once and multiplied into the m rows' accumulators.
// Fixed-order reductions, no atomics: deterministic run to run.
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <cstdint>
#include <cstdio>
#include <cmath>
#include <utility>
#include <type_traits>
#include "ffi.h"

extern sycl::queue& get_queue();

// ============================================================================================================
// E1: m-row input projections (mirror of esimd_qwen4moe_gdn_inproj.cpp node 5 at its shipped config)
// ============================================================================================================
namespace q4m_gvr_inproj {

constexpr int KS = 4, TPW = 2, WDEPTH = 10, NPCHAIN = 4, WCACHE = 2;
constexpr int K = 2048;
constexpr int QK = 32;
constexpr int NB = K / QK;        // 64 blocks per row
constexpr int SG = 16;
constexpr int NB_SG = NB / KS;    // 16 blocks per sub-group (CHUNK_BLK 1, BLK_PER_MSG 1)
constexpr int NMSG = NB_SG;
constexpr int WD = WDEPTH < NMSG ? WDEPTH : NMSG;
constexpr int N_A = 32, N_B = 32, N_G = 4096, N_Q = 8192;
constexpr int OFF_B = N_A;
constexpr int OFF_G = OFF_B + N_B;
constexpr int OFF_Q = OFF_G + N_G;
constexpr int N_ALL = OFF_Q + N_Q;  // 12352
constexpr int N_TILES = N_ALL / SG; // 772
constexpr int GROUP = 5;          // rows of one row group: the pre-KD-GDNIN M <= 5 kernel
constexpr int M_MAX = 20;         // row cap (= GDN_INPROJ_ROWS_M_MAX)
static_assert(M_MAX <= 4 * GROUP && M_MAX > GROUP, "row groups 2..4 above GROUP");
static_assert(N_TILES % TPW == 0, "tiles per WG must divide 772");
// CHUNK_BLK 1: chunk ci, block j = 0 -> scale dword offset ci * KS / 2, half (ks & 1); messages used: SMASK
constexpr int smask_calc() {
  int m = 0;
  for (int ci = 0; ci < NB_SG; ++ci) m |= 1 << ((ci * (KS / 2)) >> 3);
  return m;
}
constexpr int SMASK = smask_calc();
static_assert(SMASK < 16, "scale offsets fit 4 messages");

typedef uint32_t u32x8 __attribute__((ext_vector_type(8)));
typedef uint32_t u32x2 __attribute__((ext_vector_type(2)));
typedef int int2_t __attribute__((ext_vector_type(2)));

}  // namespace q4m_gvr_inproj

#ifdef __SYCL_DEVICE_ONLY__
// base is a 64-bit address: `long long`, not `long` (32 bits on Windows LLP64, device code
// included; a truncated base faults the 2D block load, UR_RESULT_ERROR_DEVICE_LOST).
SYCL_EXTERNAL extern "C" q4m_gvr_inproj::u32x8
__builtin_IB_subgroup_block_read_flat_transpose_u32_k8(
    long long base, int width_minus_one, int height_minus_one, int pitch_minus_one,
    q4m_gvr_inproj::int2_t coord);
SYCL_EXTERNAL extern "C" q4m_gvr_inproj::u32x8
__builtin_IB_subgroup_block_read_cacheopts_transpose_u32_k8(
    long long base, int width_minus_one, int height_minus_one, int pitch_minus_one,
    q4m_gvr_inproj::int2_t coord, int cache_opt);
#endif

namespace q4m_gvr_inproj {

static inline u32x8 ld2d_t8(const void* base, int wbytes, int h, int pitch, int x, int y, int lane) {
#ifdef __SYCL_DEVICE_ONLY__
  (void)lane;
  int2_t c = {x, y};
  return __builtin_IB_subgroup_block_read_flat_transpose_u32_k8((long long)base, wbytes - 1, h - 1, pitch - 1, c);
#else
  u32x8 r;
  const uint8_t* p = (const uint8_t*)base;
  for (int i = 0; i < 8; ++i) {
    const int xx = x + i, yy = y + lane;
    uint32_t v = 0;
    if (xx * 4 < wbytes && yy < h) v = *(const uint32_t*)(p + (size_t)yy * pitch + (size_t)xx * 4);
    r[i] = v;
  }
  return r;
#endif
}

static inline u32x8 ld2d_t8_w(const void* base, int wbytes, int h, int pitch, int x, int y, int lane) {
#ifdef __SYCL_DEVICE_ONLY__
  (void)lane;
  int2_t c = {x, y};
  return __builtin_IB_subgroup_block_read_cacheopts_transpose_u32_k8(
      (long long)base, wbytes - 1, h - 1, pitch - 1, c, WCACHE);
#else
  return ld2d_t8(base, wbytes, h, pitch, x, y, lane);
#endif
}

static inline u32x2 sg_read2(const uint32_t* p, int lane) {
#ifdef __SYCL_DEVICE_ONLY__
  (void)lane;
  return __spirv_SubgroupBlockReadINTEL<u32x2>((const __attribute__((opencl_global)) uint32_t*)p);
#else
  u32x2 r;
  r[0] = p[lane];
  r[1] = p[lane + SG];
  return r;
#endif
}

static inline float half_of(uint32_t u, int sh) {
  return (float)sycl::bit_cast<sycl::half>((uint16_t)((u >> sh) & 0xffffu));
}

// one Q8_0 block for M rows: 32 int8 (this lane's weight row) . 32 lane-uniform x of each row. Per row the chain
// is the m = 1 block_dot (CONV 2, NPCHAIN 4): p[k % 4] = fma(q[k], x[k], p[k % 4]), (p0 + p1) + (p2 + p3).
template <int M>
static inline void block_dot_m(const u32x8& wv, const u32x2 (&xr)[M], const sycl::sub_group& sg, float (&res)[M]) {
  float p[M][NPCHAIN];
#pragma unroll
  for (int t = 0; t < M; ++t)
#pragma unroll
    for (int c = 0; c < NPCHAIN; ++c) p[t][c] = 0.f;
#pragma unroll
  for (int k = 0; k < 32; ++k) {
    const float qf = (float)(((int32_t)(wv[k >> 2] << (24 - 8 * (k & 3)))) >> 24);
#pragma unroll
    for (int t = 0; t < M; ++t) {
      const float xk = sycl::bit_cast<float>(sycl::select_from_group(sg, (uint32_t)xr[t][k >> 4], (size_t)(k & 15)));
      p[t][k % NPCHAIN] = sycl::fma(qf, xk, p[t][k % NPCHAIN]);
    }
  }
#pragma unroll
  for (int t = 0; t < M; ++t) res[t] = (p[t][0] + p[t][1]) + (p[t][2] + p[t][3]);
}

// One work-group's tile pair (`wg` in 0 .. N_TILES / TPW) of M rows starting at row r0: rows r0 .. r0 + M - 1 of x
// and of every output (output row r at out + r * nrows). `part` is the WG's SLM (>= M * KS * TPW * SG floats). Per
// row the operation sequence is the m = 1 kernel's whatever M and r0.
template <int M>
static inline void inproj_body(const sycl::nd_item<1>& it, int wg, float* part, int r0, const float* x,
                               const sycl::half* qkv_sc, const int8_t* qkv_va, const sycl::half* a_sc,
                               const int8_t* a_va, const sycl::half* b_sc, const int8_t* b_va, const sycl::half* g_sc,
                               const int8_t* g_va, float* qkv, float* alpha, float* beta, float* gate) {
  sycl::sub_group sg = it.get_sub_group();
  const int lane = (int)sg.get_local_linear_id();
  const int sgl = (int)sg.get_group_linear_id();
  const int ks = sgl % KS;
  const int t = sgl / KS;
  const int g0 = (wg * TPW + t) * SG;

  const sycl::half* sc;
  const int8_t* va;
  float* out;
  int base, nrows;
  if (g0 < OFF_B) { sc = a_sc; va = a_va; out = alpha; base = 0; nrows = N_A; }
  else if (g0 < OFF_G) { sc = b_sc; va = b_va; out = beta; base = OFF_B; nrows = N_B; }
  else if (g0 < OFF_Q) { sc = g_sc; va = g_va; out = gate; base = OFF_G; nrows = N_G; }
  else { sc = qkv_sc; va = qkv_va; out = qkv; base = OFF_Q; nrows = N_Q; }
  const int row0 = g0 - base;
  const float* xg = x + (size_t)r0 * K;
  out += (size_t)r0 * nrows;

  auto blk_of = [&](int m) { return ks + m * KS; };

  u32x8 sv[4];
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    if ((SMASK >> s) & 1)
      sv[s] = ld2d_t8(sc, NB * 2, nrows, NB * 2, ks / 2 + 8 * s, row0, lane);
    else
      sv[s] = u32x8(0u);
  }

  u32x8 w[NB_SG];
#pragma unroll
  for (int m = 0; m < WD; ++m) w[m] = ld2d_t8_w(va, K, nrows, K, blk_of(m) * 8, row0, lane);

  float acc[M];
#pragma unroll
  for (int r = 0; r < M; ++r) acc[r] = 0.f;
#pragma unroll
  for (int m = 0; m < NMSG; ++m) {
    if (m + WD < NMSG) w[m + WD] = ld2d_t8_w(va, K, nrows, K, blk_of(m + WD) * 8, row0, lane);
    const int b = blk_of(m);
    u32x2 xr[M];
#pragma unroll
    for (int r = 0; r < M; ++r)
      xr[r] = sg_read2(reinterpret_cast<const uint32_t*>(xg + (size_t)r * K) + QK * b, lane);
    float p[M];
    block_dot_m<M>(w[m], xr, sg, p);
    const int off = m * (KS / 2);
    const float s = half_of(sv[off >> 3][off & 7], (ks & 1) * 16);
#pragma unroll
    for (int r = 0; r < M; ++r) acc[r] = sycl::fma(s, p[r], acc[r]);
  }

#pragma unroll
  for (int r = 0; r < M; ++r) part[((r * KS + ks) * TPW + t) * SG + lane] = acc[r];
  sycl::group_barrier(it.get_group());
  if (ks == 0) {
#pragma unroll
    for (int r = 0; r < M; ++r) {
      float tot = acc[r];
#pragma unroll
      for (int s = 1; s < KS; ++s) tot += part[((r * KS + s) * TPW + t) * SG + lane];
      out[(size_t)r * nrows + row0 + lane] = tot;
    }
  }
}

// m <= GROUP: one M-row grid (the pre-KD-GDNIN kernel).
template <int M>
void launch(sycl::queue& q, const float* x,
            const sycl::half* qkv_sc, const int8_t* qkv_va, const sycl::half* a_sc, const int8_t* a_va,
            const sycl::half* b_sc, const int8_t* b_va, const sycl::half* g_sc, const int8_t* g_va,
            float* qkv, float* alpha, float* beta, float* gate) {
  constexpr int n_wg = N_TILES / TPW;
  constexpr int wg_size = TPW * KS * SG;
  LAIATH_COUNT_SUBMIT();
  q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>((size_t)n_wg * wg_size), sycl::range<1>(wg_size)),
      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        auto& part = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[M * KS * TPW * SG]>(it.get_group());
        inproj_body<M>(it, (int)it.get_group_linear_id(), part, 0, x, qkv_sc, qkv_va, a_sc, a_va, b_sc, b_va, g_sc,
                       g_va, qkv, alpha, beta, gate);
      });
}

// m in GROUP + 1 .. M_MAX (KD-GDNIN row-group grid): ng = ceil(m / GROUP) row groups, the last of T rows, in ONE
// launch of ng * N_TILES / TPW work-groups. WG g runs tile pair g / ng for row group g % ng (the ng groups of one
// tile pair are adjacent WGs, so the weight tile they share is read from DRAM once and served from cache to the
// others); full groups run the M = GROUP body, the last group the M = T body.
template <int T>
void launch_g(sycl::queue& q, int ng, const float* x,
              const sycl::half* qkv_sc, const int8_t* qkv_va, const sycl::half* a_sc, const int8_t* a_va,
              const sycl::half* b_sc, const int8_t* b_va, const sycl::half* g_sc, const int8_t* g_va,
              float* qkv, float* alpha, float* beta, float* gate) {
  static_assert(T >= 1 && T <= GROUP, "last row group of 1..GROUP rows");
  constexpr int n_wg = N_TILES / TPW;
  constexpr int wg_size = TPW * KS * SG;
  q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>((size_t)n_wg * ng * wg_size), sycl::range<1>(wg_size)),
      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        auto& part = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[GROUP * KS * TPW * SG]>(it.get_group());
        const int g = (int)it.get_group_linear_id();
        const int wg = g / ng;
        const int gg = g - wg * ng;
        if (gg < ng - 1)
          inproj_body<GROUP>(it, wg, part, gg * GROUP, x, qkv_sc, qkv_va, a_sc, a_va, b_sc, b_va, g_sc, g_va, qkv,
                             alpha, beta, gate);
        else
          inproj_body<T>(it, wg, part, gg * GROUP, x, qkv_sc, qkv_va, a_sc, a_va, b_sc, b_va, g_sc, g_va, qkv,
                         alpha, beta, gate);
      });
}

// Row-tile variant (qwen4moe MTP batch, KB1: m = 1 and m = 6..80): the same grid, sub-group roles and weight
// messages, but every sub-group loads ALL its NMSG weight messages (16 rows x 16 blocks) and the scales into
// registers ONCE (grf_size 256), then walks ceil(m / MT) row tiles inside the work-item: per tile the M = MT
// block_dot_m chains (the m = 1 chain per row), the fixed-order KS partial sum through SLM, barrier, store, and a
// second barrier before the partial slots are reused. A tile row past m reads row m - 1 (not stored). Row t is
// bit-identical to laiath_qwen4moe_gdn_inproj_decode on row t; the weights are read once per launch.
// w[] / sf[] are indexed only through static_for (compile-time indices): with `#pragma unroll` inside the runtime
// tile loop the front end kept runtime indices and IGC placed w[] + sf[] in private memory (576 B per lane,
// zeinfo private_size 9216), whose first launch faulted under the L0 V2 adapter (kernel-debug-handoff-2.json).
// The per-row operation order is unchanged.
template <int... Is, class F>
static inline void static_for(std::integer_sequence<int, Is...>, F&& f) {
  (f(std::integral_constant<int, Is>{}), ...);
}
constexpr int MT = 4;
void launch_tiled(sycl::queue& q, const float* x,
                  const sycl::half* qkv_sc, const int8_t* qkv_va, const sycl::half* a_sc, const int8_t* a_va,
                  const sycl::half* b_sc, const int8_t* b_va, const sycl::half* g_sc, const int8_t* g_va,
                  float* qkv, float* alpha, float* beta, float* gate, int m) {
  constexpr int n_wg = N_TILES / TPW;
  constexpr int wg_size = TPW * KS * SG;
  sycl::ext::oneapi::experimental::properties props{sycl::ext::intel::experimental::grf_size<256>};
  LAIATH_COUNT_SUBMIT();
  q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>((size_t)n_wg * wg_size), sycl::range<1>(wg_size)), props,
      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        auto& part = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[MT * KS * TPW * SG]>(it.get_group());
        sycl::sub_group sg = it.get_sub_group();
        const int lane = (int)sg.get_local_linear_id();
        const int sgl = (int)sg.get_group_linear_id();
        const int ks = sgl % KS;
        const int t = sgl / KS;
        const int g0 = ((int)it.get_group_linear_id() * TPW + t) * SG;

        const sycl::half* sc;
        const int8_t* va;
        float* out;
        int base, nrows;
        if (g0 < OFF_B) { sc = a_sc; va = a_va; out = alpha; base = 0; nrows = N_A; }
        else if (g0 < OFF_G) { sc = b_sc; va = b_va; out = beta; base = OFF_B; nrows = N_B; }
        else if (g0 < OFF_Q) { sc = g_sc; va = g_va; out = gate; base = OFF_G; nrows = N_G; }
        else { sc = qkv_sc; va = qkv_va; out = qkv; base = OFF_Q; nrows = N_Q; }
        const int row0 = g0 - base;

        auto blk_of = [&](int mm) { return ks + mm * KS; };

        u32x8 sv[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          if ((SMASK >> s) & 1)
            sv[s] = ld2d_t8(sc, NB * 2, nrows, NB * 2, ks / 2 + 8 * s, row0, lane);
          else
            sv[s] = u32x8(0u);
        }
        constexpr auto msgs = std::make_integer_sequence<int, NMSG>{};
        float sf[NMSG];
        static_for(msgs, [&](auto mc) {
          constexpr int mm = decltype(mc)::value;
          constexpr int off = mm * (KS / 2);
          sf[mm] = half_of(sv[off >> 3][off & 7], (ks & 1) * 16);
        });
        u32x8 w[NMSG];
        static_for(msgs, [&](auto mc) {
          constexpr int mm = decltype(mc)::value;
          w[mm] = ld2d_t8_w(va, K, nrows, K, blk_of(mm) * 8, row0, lane);
        });

        const int ntiles = (m + MT - 1) / MT;
        for (int tt = 0; tt < ntiles; ++tt) {
          const int j0 = tt * MT;
          float acc[MT];
#pragma unroll
          for (int r = 0; r < MT; ++r) acc[r] = 0.f;
          static_for(msgs, [&](auto mc) {
            constexpr int mm = decltype(mc)::value;
            const int b = blk_of(mm);
            u32x2 xr[MT];
#pragma unroll
            for (int r = 0; r < MT; ++r) {
              const int jr = j0 + r < m ? j0 + r : m - 1;
              xr[r] = sg_read2(reinterpret_cast<const uint32_t*>(x + (size_t)jr * K) + QK * b, lane);
            }
            float p[MT];
            block_dot_m<MT>(w[mm], xr, sg, p);
#pragma unroll
            for (int r = 0; r < MT; ++r) acc[r] = sycl::fma(sf[mm], p[r], acc[r]);
          });
#pragma unroll
          for (int r = 0; r < MT; ++r) part[((r * KS + ks) * TPW + t) * SG + lane] = acc[r];
          sycl::group_barrier(it.get_group());
          if (ks == 0) {
#pragma unroll
            for (int r = 0; r < MT; ++r) {
              float tot = acc[r];
#pragma unroll
              for (int s = 1; s < KS; ++s) tot += part[((r * KS + s) * TPW + t) * SG + lane];
              if (j0 + r < m) out[(size_t)(j0 + r) * nrows + row0 + lane] = tot;
            }
          }
          if (tt + 1 < ntiles) sycl::group_barrier(it.get_group());  // part slots are rewritten by the next tile
        }
      });
}

}  // namespace q4m_gvr_inproj

// Row range 1..=80 (BATCH_ROWS_MAX): m = 2..5 keep their own instantiations (unchanged); m = 1 and 6..80 run the
// row-tile variant (launch_tiled). One q.submit per call.
extern "C" LAIATH_API
int laiath_qwen4moe_gdn_inproj_rows(
    const float* x,
    const uint16_t* qkv_sc, const int8_t* qkv_va,
    const uint16_t* alpha_sc, const int8_t* alpha_va,
    const uint16_t* beta_sc, const int8_t* beta_va,
    const uint16_t* gate_sc, const int8_t* gate_va,
    float* qkv, float* alpha, float* beta, float* gate,
    int m, int n_qkv, int n_ab, int n_gate, int k)
{
    using namespace q4m_gvr_inproj;
    if (!x || !qkv_sc || !qkv_va || !alpha_sc || !alpha_va || !beta_sc || !beta_va
        || !gate_sc || !gate_va || !qkv || !alpha || !beta || !gate) return -4;
    static_assert(N_A == N_B, "alpha and beta share the n_ab row count");
    if (m < 1 || m > 80 || n_qkv != N_Q || n_ab != N_A || n_gate != N_G || k != K) return -4;
    const uintptr_t surf = (uintptr_t)qkv_sc | (uintptr_t)qkv_va | (uintptr_t)alpha_sc
        | (uintptr_t)alpha_va | (uintptr_t)beta_sc | (uintptr_t)beta_va
        | (uintptr_t)gate_sc | (uintptr_t)gate_va;
    if (surf & 63) return -4;
    if (((uintptr_t)x & 15) || ((uintptr_t)qkv & 3) || ((uintptr_t)alpha & 3)
        || ((uintptr_t)beta & 3) || ((uintptr_t)gate & 3)) return -4;
    try {
        sycl::queue& q = get_queue();
        auto* qs = reinterpret_cast<const sycl::half*>(qkv_sc);
        auto* as = reinterpret_cast<const sycl::half*>(alpha_sc);
        auto* bs = reinterpret_cast<const sycl::half*>(beta_sc);
        auto* gs = reinterpret_cast<const sycl::half*>(gate_sc);
        switch (m) {
            case 2: launch<2>(q, x, qs, qkv_va, as, alpha_va, bs, beta_va, gs, gate_va, qkv, alpha, beta, gate); break;
            case 3: launch<3>(q, x, qs, qkv_va, as, alpha_va, bs, beta_va, gs, gate_va, qkv, alpha, beta, gate); break;
            case 4: launch<4>(q, x, qs, qkv_va, as, alpha_va, bs, beta_va, gs, gate_va, qkv, alpha, beta, gate); break;
            case 5: launch<5>(q, x, qs, qkv_va, as, alpha_va, bs, beta_va, gs, gate_va, qkv, alpha, beta, gate); break;
            default:
                launch_tiled(q, x, qs, qkv_va, as, alpha_va, bs, beta_va, gs, gate_va, qkv, alpha, beta, gate, m);
                break;
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] qwen4moe gdn_inproj rows error: %s\n", e.what()); return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] qwen4moe gdn_inproj rows error: %s\n", e.what()); return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] qwen4moe gdn_inproj rows unknown foreign exception\n"); return -3;
    }
}

// ============================================================================================================
// E2: GDN core over m rows: K1 per row (mirror of esimd_qwen4moe_gdn_core_decode.cpp K1 at its shipped config
// K1_R 2, K1_T 16, K1_HOIST 1, K1_COAL 1, Y_PRE 1, K1_GHOIST 1, PF_CHUNKS 1, PF_POS 0, K1_SHINT 0; the state is
// read from state_in and written to state_out), one K2 over m rows (mirror of K2 at K2_TW 32, K2_ROWS 2,
// K2_PRE 2, K2_SRING 1, K2_DSC 0, K2_DREP 0, K2_WHINT 0).
// ============================================================================================================
namespace q4m_gvr_core {
namespace esimd = sycl::ext::intel::esimd;
namespace xmem = sycl::ext::intel::experimental::esimd;
using namespace sycl::ext::intel::esimd;

#ifndef Q4M_GVR_K2_GRF
#define Q4M_GVR_K2_GRF 3   // m-row K2 uses grf_size 256 from this m on (accumulators: K2_ROWS * m * 8 GRF)
#endif

constexpr int NV = 32, NQK = 16, SK = 128, QKV = 8192, HIDDEN = 2048, VD = NV * SK, KDIM = VD;
constexpr float QSCALE = 0.08838834764831845f;  // 1/sqrt(128)
constexpr int R = 2, T = 16;                     // K1 rows per thread, threads per WG
constexpr int ROWS_WG = R * T;
constexpr int S = SK / ROWS_WG;                  // 4 WGs per v-head
constexpr int NP = SK / R;                       // 64 sum(o^2) partials per head
constexpr int K2_TW = 32, K2_RW = 2, K2_NPRE = 2;

static void submit_k1(sycl::queue& q, const float* qkv, const float* alpha, const float* beta,
                      const float* conv_state, const float* conv_w, const float* ssm_a,
                      const float* dt_bias, const float* state_in, float* state_out, float* o, float* part,
                      const float* gate, const float* ssm_norm, float* conv_state_new,
                      const void* pf_scales, const void* pf_values, bool pf) {
  q.submit([&](sycl::handler& cgh) {
    cgh.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(NV * S * T), sycl::range<1>(T)),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          const int wg = (int)it.get_group(0);
          const int tid = (int)it.get_local_id(0);
          const int hh = wg / S;
          const int s = wg % S;
          const int qk = hh & (NQK - 1);
          const int row0 = s * ROWS_WG + tid * R;

          // ---- 1. state-row loads first
          simd<float, R * SK> st;
#pragma unroll
          for (int r = 0; r < R; r++)
            st.template select<SK, 1>(r * SK) =
                block_load<float, SK>(state_in + (size_t)hh * SK * SK + (size_t)(row0 + r) * SK);

          // ---- 1b. v-channel conv inputs of the owned rows
          const int cv0 = 4096 + hh * SK + row0;
          simd<float, R> vcs0, vcs1, vcs2, vw0, vw1, vw2, vw3, vx;
          {
            simd<float, 3 * R> cs = block_load<float, 3 * R>(conv_state + (size_t)cv0 * 3, properties{alignment<8>});
            simd<float, 4 * R> cw = block_load<float, 4 * R>(conv_w + (size_t)cv0 * 4, properties{alignment<16>});
            vcs0 = cs.template select<R, 3>(0);
            vcs1 = cs.template select<R, 3>(1);
            vcs2 = cs.template select<R, 3>(2);
            vw0 = cw.template select<R, 4>(0);
            vw1 = cw.template select<R, 4>(1);
            vw2 = cw.template select<R, 4>(2);
            vw3 = cw.template select<R, 4>(3);
            vx = block_load<float, R>(qkv + cv0, properties{alignment<8>});
          }

          // ---- gate / ssm_norm of the owned rows
          simd<float, R> gtv = block_load<float, R>(gate + hh * SK + row0, properties{alignment<8>});
          simd<float, R> nwv = block_load<float, R>(ssm_norm + row0, properties{alignment<8>});

          // ---- per-head gate scalars
          const float al_ = alpha[hh], dtb_ = dt_bias[hh], sa_ = ssm_a[hh], be_ = beta[hh];

          // ---- 2. conv1d + SiLU of the q / k channels, once per WG
          constexpr int CPT = 256 / T;
          slm_init<256 * 4>();
          {
            const int cc = tid * CPT;
            const int part_ = cc / SK;
            const int c0 = part_ * 2048 + qk * SK + (cc % SK);
            simd<float, CPT> cs0, cs1, cs2, w0, w1, w2, w3;
            simd<float, CPT * 3> csb = block_load<float, CPT * 3>(conv_state + (size_t)c0 * 3, properties{alignment<16>});
            simd<float, CPT * 4> cwb = block_load<float, CPT * 4>(conv_w + (size_t)c0 * 4, properties{alignment<16>});
            cs0 = csb.template select<CPT, 3>(0);
            cs1 = csb.template select<CPT, 3>(1);
            cs2 = csb.template select<CPT, 3>(2);
            w0 = cwb.template select<CPT, 4>(0);
            w1 = cwb.template select<CPT, 4>(1);
            w2 = cwb.template select<CPT, 4>(2);
            w3 = cwb.template select<CPT, 4>(3);
            simd<float, CPT> x = block_load<float, CPT>(qkv + c0);
            simd<float, CPT> a = w0 * cs0 + w1 * cs1;
            a += w2 * cs2;
            a += w3 * x;
            simd<float, CPT> act = a / (1.0f + esimd::exp(-a));
            slm_block_store<float, CPT>(cc * 4, act);
            if (hh < NQK && s == 0) {
              simd<float, CPT * 3> nb;
              nb.template select<CPT, 3>(0) = cs1;
              nb.template select<CPT, 3>(1) = cs2;
              nb.template select<CPT, 3>(2) = x;
              block_store<float, CPT * 3>(conv_state_new + (size_t)c0 * 3, nb, properties{alignment<16>});
            }
          }
          float g_val, b_val;
          {
            const float x_ = al_ + dtb_;
            const float sp = (x_ > 20.0f) ? x_ : sycl::log(1.0f + sycl::exp(x_));
            const float gl = sa_ * sp;
            g_val = sycl::exp2(gl * 1.4426950408889634f);
            b_val = 1.0f / (1.0f + sycl::exp(-be_));
          }
          barrier();
          simd<float, SK> qv = slm_block_load<float, SK>(0);
          simd<float, SK> kv_ = slm_block_load<float, SK>(SK * 4);
          float q_sq = detail::sum<float, float, SK>(qv * qv);
          float k_sq = detail::sum<float, float, SK>(kv_ * kv_);
          qv = qv * (1.0f / sycl::sqrt(q_sq + 1e-12f));
          kv_ = kv_ * (1.0f / sycl::sqrt(k_sq + 1e-12f));
          qv = qv * QSCALE;

          // ---- 4. v channels of the owned rows (conv + SiLU), their conv state
          simd<float, R> v_cur;
          {
            simd<float, R> av = vw0 * vcs0 + vw1 * vcs1;
            av += vw2 * vcs2;
            av += vw3 * vx;
#pragma unroll
            for (int r = 0; r < R; r++) {
              const float acc = av[r];
              v_cur[r] = acc / (1.0f + sycl::exp(-acc));
            }
            simd<float, 3 * R> nv;
            nv.template select<R, 3>(0) = vcs1;
            nv.template select<R, 3>(1) = vcs2;
            nv.template select<R, 3>(2) = vx;
            block_store<float, 3 * R>(conv_state_new + (size_t)cv0 * 3, nv, properties{alignment<8>});
          }

          // ---- 5. gated delta rule
          simd<float, R> kvm, ov;
#pragma unroll
          for (int r = 0; r < R; r++) {
            st.template select<SK, 1>(r * SK) *= g_val;
            kvm[r] = detail::sum<float, float, SK>(st.template select<SK, 1>(r * SK).read() * kv_);
          }
          simd<float, R> delta = (v_cur - kvm) * b_val;
#pragma unroll
          for (int r = 0; r < R; r++) {
            { const float dr = delta[r]; st.template select<SK, 1>(r * SK) += kv_ * dr; }
            ov[r] = detail::sum<float, float, SK>(st.template select<SK, 1>(r * SK).read() * qv);
          }
#pragma unroll
          for (int r = 0; r < R; r++)
            block_store<float, SK>(state_out + (size_t)hh * SK * SK + (size_t)(row0 + r) * SK,
                                   st.template select<SK, 1>(r * SK).read());
          {
            simd<float, R> gs = 1.0f / (1.0f + esimd::exp(-gtv));
            simd<float, R> yp = ov * nwv;
            yp = yp * gs;
            block_store<float, R>(o + hh * SK + row0, yp, properties{alignment<8>});
            part[hh * (SK / R) + s * T + tid] = detail::sum<float, float, R>(ov * ov);
          }
          if (pf) {
            // ssm_out L3 prefetch of the rows K2 reads (row g == this global thread id), fire-and-forget
            const size_t g = (size_t)it.get_global_id(0);
            const uint8_t* rv = (const uint8_t*)pf_values + g * KDIM;
            xmem::lsc_prefetch<uint64_t, 64, xmem::lsc_data_size::default_size,
                               xmem::cache_hint::uncached, xmem::cache_hint::cached>(
                reinterpret_cast<const uint64_t*>(rv));
            xmem::lsc_prefetch<uint64_t, 32, xmem::lsc_data_size::default_size,
                               xmem::cache_hint::uncached, xmem::cache_hint::cached>(
                reinterpret_cast<const uint64_t*>((const uint8_t*)pf_scales + g * (KDIM / 32) * 2));
          }
        });
  });
}

template <int... Js, class F>
SYCL_ESIMD_FUNCTION static inline void for_slots(std::integer_sequence<int, Js...>, F&& f) {
  (f(std::integral_constant<int, Js>{}), ...);
}

// K2 over M rows: per row the m = 1 K2 sequence (prologue y = y_pre * rsqrt(mean(o^2) + 1e-6) into SLM,
// d = convert(scale) expanded per 32, wd = convert(w) * d, acc += wd * y, out = sum(acc)); wd is computed once
// per weight chunk and reused by the M rows.
template <int M>
SYCL_ESIMD_FUNCTION static inline void k2m_body(sycl::nd_item<1> it, const float* o, const float* part,
                                               const void* scales, const void* values, float* out) {
  constexpr int RW = K2_RW;
  constexpr int COLS = KDIM / K2_TW;                   // 128 columns per thread (prologue)
  constexpr int CW = COLS < 128 ? COLS : 128;
  constexpr int NC = COLS / CW;
  constexpr int NB = KDIM / 512;                       // 8 weight chunks of 512 per row
  constexpr int PRE = (K2_NPRE < NB) ? K2_NPRE : NB;
  slm_init<M * KDIM * 4>();
  const int tid = (int)it.get_local_id(0);
  const int row0 = (int)it.get_global_id(0) * RW;
  const int8_t* rv = (const int8_t*)values + (size_t)row0 * KDIM;
  const sycl::half* rs = (const sycl::half*)scales + (size_t)row0 * (KDIM / 32);

  simd<int8_t, 512> w[RW][PRE];
#pragma unroll
  for (int r = 0; r < RW; r++)
#pragma unroll
    for (int j = 0; j < PRE; j++)
      w[r][j] = block_load<int8_t, 512>(rv + (size_t)r * KDIM + j * 512, properties{alignment<16>});
  simd<sycl::half, 16> sc[RW][PRE];
#pragma unroll
  for (int r = 0; r < RW; r++)
#pragma unroll
    for (int j = 0; j < PRE; j++)
      sc[r][j] = block_load<sycl::half, 16>(rs + (size_t)r * (KDIM / 32) + j * 16, properties{alignment<16>});
  // prologue, per row t
#pragma unroll
  for (int t = 0; t < M; t++) {
#pragma unroll
    for (int c = 0; c < NC; c++) {
      const int col0 = tid * COLS + c * CW;
      const int hd = col0 / SK;
      simd<float, NP> pp = block_load<float, NP>(part + (size_t)t * (NV * NP) + hd * NP);
      const float sq = detail::sum<float, float, NP>(pp);
      const float rsq = 1.0f / sycl::sqrt(sq / 128.0f + 1e-6f);
      simd<float, CW> yp = block_load<float, CW>(o + (size_t)t * KDIM + col0);
      yp = yp * rsq;
      slm_block_store<float, CW>((t * KDIM + col0) * 4, yp);
    }
  }
  barrier();

  simd<float, 128> acc[RW][M];
#pragma unroll
  for (int r = 0; r < RW; r++)
#pragma unroll
    for (int t = 0; t < M; t++) acc[r][t] = 0.0f;

  auto step = [&](const int i, auto Jc, auto REFc) SYCL_ESIMD_FUNCTION {
    constexpr int J = decltype(Jc)::value;
    constexpr bool REF = decltype(REFc)::value;
    simd<float, 16> d16[RW];
#pragma unroll
    for (int r = 0; r < RW; r++) d16[r] = convert<float>(sc[r][J].read());
#pragma unroll
    for (int sub = 0; sub < 4; sub++) {
      simd<float, 128> wd[RW];
#pragma unroll
      for (int r = 0; r < RW; r++) {
        wd[r] = convert<float>(w[r][J].template select<128, 1>(sub * 128).read());
        simd<float, 128> dexp;
#pragma unroll
        for (int b4 = 0; b4 < 4; b4++) {
          const float dv = d16[r][sub * 4 + b4];
          dexp.template select<32, 1>(b4 * 32) = dv;
        }
        wd[r] = wd[r] * dexp;
      }
#pragma unroll
      for (int t = 0; t < M; t++) {
        simd<float, 128> yv = slm_block_load<float, 128>((t * KDIM + i * 512 + sub * 128) * 4);
#pragma unroll
        for (int r = 0; r < RW; r++) acc[r][t] += wd[r] * yv;
      }
    }
    if constexpr (REF) {
#pragma unroll
      for (int r = 0; r < RW; r++) {
        w[r][J] = block_load<int8_t, 512>(rv + (size_t)r * KDIM + (i + PRE) * 512, properties{alignment<16>});
        sc[r][J] = block_load<sycl::half, 16>(rs + (size_t)r * (KDIM / 32) + (i + PRE) * 16, properties{alignment<16>});
      }
    }
  };
  constexpr int NG = NB / PRE, REM = NB % PRE;
#pragma nounroll
  for (int g = 0; g < NG - 1; g++) {
    const int i0 = g * PRE;
    for_slots(std::make_integer_sequence<int, PRE>{}, [&](auto Jc) SYCL_ESIMD_FUNCTION {
      step(i0 + decltype(Jc)::value, Jc, std::true_type{});
    });
  }
  for_slots(std::make_integer_sequence<int, PRE>{}, [&](auto Jc) SYCL_ESIMD_FUNCTION {
    step((NG - 1) * PRE + decltype(Jc)::value, Jc, std::bool_constant<(decltype(Jc)::value < REM)>{});
  });
  if constexpr (REM > 0) {
    for_slots(std::make_integer_sequence<int, REM>{}, [&](auto Jc) SYCL_ESIMD_FUNCTION {
      step(NG * PRE + decltype(Jc)::value, Jc, std::false_type{});
    });
  }
#pragma unroll
  for (int t = 0; t < M; t++)
#pragma unroll
    for (int r = 0; r < RW; r++) out[(size_t)t * HIDDEN + row0 + r] = detail::sum<float, float, 128>(acc[r][t]);
}

template <int M>
static void submit_k2m(sycl::queue& q, const float* o, const float* part, const void* scales, const void* values,
                       float* out) {
  static_assert((HIDDEN / K2_RW) % K2_TW == 0, "bad K2 shape");
  q.submit([&](sycl::handler& cgh) {
    if constexpr (M >= Q4M_GVR_K2_GRF) {
      sycl::ext::oneapi::experimental::properties props{sycl::ext::intel::experimental::grf_size<256>};
      cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(HIDDEN / K2_RW), sycl::range<1>(K2_TW)), props,
                       [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { k2m_body<M>(it, o, part, scales, values, out); });
    } else {
      cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(HIDDEN / K2_RW), sycl::range<1>(K2_TW)),
                       [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { k2m_body<M>(it, o, part, scales, values, out); });
    }
  });
}

}  // namespace q4m_gvr_core

namespace {
inline bool q4m_gvr_overlap(const void* a, size_t na, const void* b, size_t nb) {
    const uintptr_t pa = (uintptr_t)a, pb = (uintptr_t)b;
    return pa < pb + nb && pb < pa + na;
}
struct Q4mGvrRange { const void* p; size_t n; };
}  // namespace

extern "C" LAIATH_API
int laiath_qwen4moe_gdn_core_rows(
    const float* qkv, const float* alpha, const float* beta, const float* gate,
    const float* const* conv_in, float* const* conv_out,
    const float* const* state_in, float* const* state_out,
    const float* conv_w, const float* ssm_a, const float* dt_bias, const float* ssm_norm,
    const uint16_t* ssm_out_scales, const int8_t* ssm_out_values,
    float* out, float* o_scratch, float* part_scratch,
    int m, int n_qk_heads, int n_v_heads, int s_k, int hidden)
{
    using namespace q4m_gvr_core;
    if (!qkv || !alpha || !beta || !gate || !conv_in || !conv_out || !state_in || !state_out || !conv_w || !ssm_a
        || !dt_bias || !ssm_norm || !ssm_out_scales || !ssm_out_values || !out || !o_scratch || !part_scratch) return -4;
    if (m < 2 || m > 5 || n_qk_heads != NQK || n_v_heads != NV || s_k != SK || hidden != HIDDEN) return -4;
    constexpr size_t F = sizeof(float);
    const size_t mm = (size_t)m;
    uintptr_t a16 = (uintptr_t)qkv | (uintptr_t)gate | (uintptr_t)conv_w | (uintptr_t)ssm_norm
        | (uintptr_t)o_scratch | (uintptr_t)part_scratch;
    const uintptr_t a64 = (uintptr_t)ssm_out_scales | (uintptr_t)ssm_out_values;
    const uintptr_t a4 = (uintptr_t)alpha | (uintptr_t)beta | (uintptr_t)ssm_a | (uintptr_t)dt_bias | (uintptr_t)out;
    for (int t = 0; t < m; t++) {
        if (!conv_in[t] || !conv_out[t] || !state_in[t] || !state_out[t]) return -4;
        a16 |= (uintptr_t)conv_in[t] | (uintptr_t)conv_out[t] | (uintptr_t)state_in[t] | (uintptr_t)state_out[t];
    }
    if ((a16 & 15) || (a64 & 63) || (a4 & 3)) return -4;
    // Per row: its written ranges (state_out, conv_out) must not overlap each other, its read ranges or the
    // shared written ranges (o_scratch, part_scratch, out); the shared written ranges must not overlap any read.
    const Q4mGvrRange rd_shared[] = {
        {qkv, mm * QKV * F}, {alpha, mm * NV * F}, {beta, mm * NV * F}, {gate, mm * VD * F},
        {conv_w, (size_t)QKV * 4 * F}, {ssm_a, (size_t)NV * F}, {dt_bias, (size_t)NV * F}, {ssm_norm, (size_t)SK * F},
        {ssm_out_scales, (size_t)HIDDEN * (KDIM / 32) * 2}, {ssm_out_values, (size_t)HIDDEN * KDIM}};
    const Q4mGvrRange wr_shared[] = {
        {out, mm * HIDDEN * F}, {o_scratch, mm * VD * F}, {part_scratch, mm * NV * NP * F}};
    const size_t SB = (size_t)NV * SK * SK * F, CB = (size_t)QKV * 3 * F;
    for (size_t i = 0; i < 3; i++) {
        for (size_t j = i + 1; j < 3; j++)
            if (q4m_gvr_overlap(wr_shared[i].p, wr_shared[i].n, wr_shared[j].p, wr_shared[j].n)) return -4;
        for (const auto& r : rd_shared)
            if (q4m_gvr_overlap(wr_shared[i].p, wr_shared[i].n, r.p, r.n)) return -4;
    }
    for (int t = 0; t < m; t++) {
        const Q4mGvrRange wr[] = {{state_out[t], SB}, {conv_out[t], CB}};
        const Q4mGvrRange rd[] = {{state_in[t], SB}, {conv_in[t], CB}};
        if (q4m_gvr_overlap(wr[0].p, wr[0].n, wr[1].p, wr[1].n)) return -4;
        for (const auto& w : wr) {
            for (const auto& r : rd) if (q4m_gvr_overlap(w.p, w.n, r.p, r.n)) return -4;
            for (const auto& r : rd_shared) if (q4m_gvr_overlap(w.p, w.n, r.p, r.n)) return -4;
            for (const auto& r : wr_shared) if (q4m_gvr_overlap(w.p, w.n, r.p, r.n)) return -4;
        }
    }
    try {
        sycl::queue& q = get_queue();
        for (int t = 0; t < m; t++) {
            submit_k1(q, qkv + (size_t)t * QKV, alpha + (size_t)t * NV, beta + (size_t)t * NV, conv_in[t], conv_w,
                      ssm_a, dt_bias, state_in[t], state_out[t], o_scratch + (size_t)t * VD,
                      part_scratch + (size_t)t * NV * NP, gate + (size_t)t * VD, ssm_norm, conv_out[t],
                      ssm_out_scales, ssm_out_values, t + 1 == m);
        }
        switch (m) {
            case 2: submit_k2m<2>(q, o_scratch, part_scratch, ssm_out_scales, ssm_out_values, out); break;
            case 3: submit_k2m<3>(q, o_scratch, part_scratch, ssm_out_scales, ssm_out_values, out); break;
            case 4: submit_k2m<4>(q, o_scratch, part_scratch, ssm_out_scales, ssm_out_values, out); break;
            default: submit_k2m<5>(q, o_scratch, part_scratch, ssm_out_scales, ssm_out_values, out); break;
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] qwen4moe gdn core rows SYCL error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] qwen4moe gdn core rows error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] qwen4moe gdn core rows unknown error\n");
        return -3;
    }
}
