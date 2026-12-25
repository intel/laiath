// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// 12-11 S2 KR-K1b (B70 / dGPU ragged DFlash2 verify): the dense R-row kernels of the qwen4moe verify forward, R = 1..32
// independent rows (the rows of up to 4 sessions x 8) in ONE device submission per call, each weight read once for
// all R rows. Row r of every output is, bit for bit, the solo entry the S1 solo verify runs on that row alone (the
// per-row operation sequence is the solo kernel's; only which thread computes a value and the weight-sharing change).
//
// E1 laiath_qwen4moe_df2b_fa_qkv_rrow: FA Q+gate [8192 x 2048], K [512 x 2048] and V [512 x 2048] Q8_0 SOA projections
//    of one input in ONE launch. Row r of each output = laiath_esimd_dequant_matvec_q8_0_soa_bf16in_decode_order_m
//    (Q+gate) / ..._bf16in_kv_decode_order_m (K, V) on row r: both solo kernels run the body of
//    `submit_q8_0_soa_typed<4, 512, 2, uint16_t, float>` per (weight row n, input row) (esimd_dequant_matvec.cpp:1690):
//      K split KS = 2 (thread k_tid owns columns [k_tid * 1024, k_tid * 1024 + 1024)), two VL = 512 chunks c per
//      thread, w_f = convert<float>(int8) * (float)half_scale per 32-block, dot_c = reduce<float>(in_f * w_f) (the
//      ESIMD halving tree, esimd/math.hpp reduce_single), simd<float, 8> partials p (zeros) with p[c] += dot_c,
//      part = reduce<float>(p), then out = part(k_tid 0) + part(k_tid 1).
//    Here each thread dequantizes chunk c of its RW weight rows into registers and streams the R input rows past it
//    (dots to SLM; partials and the K-split tail after one barrier), so the weight block is loaded and dequantized once per launch for all rows (the solo decode-order
//    kernels dequantize it again for every row or row chunk of 16). The partials start from a RUNTIME zero (kernel
//    argument `zero`, 0.0f): from a literal 0.0f the compiler may fold `0 + dot` (the sign of a -0 dot would change).
//    The input is f32: x holds bf16-representable values (the verify FA input is the dual-rounded `scratch`, the same
//    bytes as the bf16 `scratch_bf16` the solo kernels read: laiath_esimd_f32_bf16_round_dual), so in_f equals the
//    solo kernels' shift-widened bf16 bit for bit and the widening is not redone per row.
// E2 laiath_qwen4moe_df2b_fa_o_rrow: FA o [2048 x 4096] Q8_0 SOA, bf16 input [R, 4096] -> bf16 out [R, 2048] + the
//    same values widened to f32 (= laiath_esimd_dequant_matvec_q8_0_soa_bf16io_f32_decode_order_m on row r: body
//    `submit_q8_0_soa_typed<4, 512, 4, uint16_t, uint16_t>`, KS = 4, final reduce<float>(simd<float, 4>), bf16 cast).
//    The input stays bf16 (the gate output g16 has no f32 twin); it is widened once per (row, chunk) per thread and
//    reused by the thread's RW weight rows.
// E3 laiath_qwen4moe_df2b_gdn_inproj_rrow: GDN in-proj alpha|beta|gate|qkv Q8_0 SOA, K 2048. R = 1 (sched 0) calls
//    laiath_qwen4moe_gdn_inproj_decode(m = 1) itself; R >= 2 runs the ESIMD row-group form (q4m_df2b_inproj_e) with the
//    m = 1 per-row chain (blocks ks + 4m, p[k % 4] fma, (p0+p1)+(p2+p3), fma(scale), acc0+acc1+acc2+acc3); the SIMT
//    copy of the rows_dgpu body (q4m_df2b_inproj) stays as ULT schedules.
// E4 laiath_qwen4moe_df2b_lm_head_rrow_q8_0: LM head Q8_0 rows (dgpu VT = 1 per-row tree, acc + d * S), SIMD lane =
//    weight row (16 per work-item), every int8 converted once for all R input rows (R a template parameter, 1..32),
//    x staged per work-group in SLM (R <= 3: the memory-bound rows keep the 4-rows-per-work-item schedule, RowsS);
//    then the dgpu two-level argmax finalize (lowest index of the max, NaN never taken): 3 submissions. One schedule
//    (sched 0); other sched values are refused.
//
// Existing entries considered (plan rule: extend by a parameter or sentinel first):
//   - the decode-order m-row kernels (esimd_dequant_matvec.cpp:6608-7050) take any m and are the solo verify's: their
//     contract is the 1-row rung ladder per row, with one weight pass per row or per 16-row chunk (KR-K0: linear in R,
//     Q+gate 7.2 us/row, 13 % of roofline at R = 32). A weight-sharing schedule cannot be a sentinel of that template
//     without changing the shipped solo kernel the rows must equal, so the new schedule is a new symbol.
//   - laiath_qwen4moe_q8_mrow (esimd_qwen4moe_q8_mrow.cpp, 3 matrices sharing one input, m 1..80): the aosparity
//     per-block chain, not the decode-order 512-chunk chain; its rows do not equal the FA solo verify's.
//
// Hazards: SLM dots [NCH][32][KS][ROWS_WG] are written once per (chunk, input row, k_tid, row) slot before the one barrier and
// read after it; E4's two SLM x-chunk buffers alternate, each written only after the barrier that ends the reads of
// it; every output element has one writer; fixed-order reductions, no atomics: deterministic run to run.
// Returns 0 (one submission; E4 three); -4 bad args (nothing launched); -1/-2/-3 SYCL / std / foreign exception.

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <type_traits>
#include <utility>
#include "ffi.h"

using namespace sycl::ext::intel::esimd;

extern sycl::queue& get_queue();

namespace q4m_df2b_fa {

constexpr int QK = 32;
constexpr int VL = 512;
constexpr int BPI = VL / QK;   // 16 blocks per chunk
constexpr int KPT = 1024;      // columns per k-thread (ncols / KS for both shapes)
constexpr int NCH = KPT / VL;  // 2 chunks per k-thread
constexpr int R_MAX = 32;      // row cap (R_SERVE_MAX)
constexpr int NRT = 4;         // row threads per work-group (the solo ROWS = 4)

struct Mats {
  const sycl::half* sc[3];
  const int8_t* va[3];
  float* out[3];      // f32 out [R, nrows] (E1), or the f32 twin (E2)
  uint16_t* out16;    // E2: bf16 out [R, nrows]
  int nrows[3];
  int e0, e1;         // work-group prefix ends of matrices 0 and 1
};

// One work-group: NRT row threads x KS k-threads; row thread rt owns weight rows n0 + rt * RW .. + RW - 1.
template <int KS, int RW, int TT, typename InT, bool DUAL>
struct FaK {
  Mats mt;
  const InT* x;
  int R, ncols;
  float zero;

  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    constexpr int ROWS_WG = NRT * RW;
    constexpr int LOCAL = NRT * KS;
    slm_init<NCH * R_MAX * KS * ROWS_WG * (int)sizeof(float)>();
    const int lid = (int)it.get_local_id(0);
    const int g = (int)it.get_group(0);
    const int mi = g < mt.e0 ? 0 : (g < mt.e1 ? 1 : 2);
    const int gl = g - (mi == 0 ? 0 : (mi == 1 ? mt.e0 : mt.e1));
    const sycl::half* sc = mt.sc[mi];
    const int8_t* va = mt.va[mi];
    const int nrows = mt.nrows[mi];
    const int k_tid = lid % KS;
    const int rt = lid / KS;
    const int n0 = gl * ROWS_WG + rt * RW;
    const int bpr = ncols / QK;
    const int k_start = k_tid * KPT;

    // Chunk-outer: per chunk c the w_f of the RW rows (the solo body's dequant expression per 32-block) stays in
    // registers while the R input rows stream past it TT at a time (runtime loop, not unrolled: one in_f live). Each
    // dot goes to SLM d[c][t][k_tid][row] (the RW rows of a thread contiguous: one store per input row).
#pragma nounroll
    for (int c = 0; c < NCH; ++c) {
      const int k_base = k_start + c * VL;
      const int blk_base = k_base / QK;
      simd<float, VL> w_f[RW];
#pragma unroll
      for (int r = 0; r < RW; ++r) {
        const int n = n0 + r;
        simd<int8_t, VL> qv = block_load<int8_t, VL>(va + (size_t)n * bpr * QK + (size_t)blk_base * QK);
        simd<sycl::half, BPI> sc_h = block_load<sycl::half, BPI>(sc + (size_t)n * bpr + blk_base);
#pragma unroll
        for (int b = 0; b < BPI; b++) {
          sycl::half sh = sc_h[b];
          float d = (float)sh;
          simd<int8_t, QK> qs = qv.template select<QK, 1>(b * QK);
          simd<float, QK> wblk = convert<float>(qs) * d;
          w_f[r].template select<QK, 1>(b * QK) = wblk;
        }
      }
#pragma nounroll
      for (int t0 = 0; t0 < R; t0 += TT) {
#pragma unroll
        for (int tt = 0; tt < TT; ++tt) {
          const int t = (t0 + tt < R) ? t0 + tt : R - 1;   // tail: re-reads the last row, stored to its own slot
          simd<float, VL> in_f;
          if constexpr (std::is_same_v<InT, uint16_t>) {
            // bf16 -> f32 widening is exact (the solo kernels' u16 << 16 gives the same bits); the bfloat16 load
            // converts with one move per register instead of a widen + shift pair.
            using sycl::ext::oneapi::bfloat16;
            const bfloat16* xb = reinterpret_cast<const bfloat16*>(x + (size_t)t * ncols + k_base);
#pragma unroll
            for (int q = 0; q < VL / 64; q++) in_f.template select<64, 1>(q * 64) = block_load<bfloat16, 64>(xb + q * 64);
          } else {
#pragma unroll
            for (int q = 0; q < VL / 64; q++)
              in_f.template select<64, 1>(q * 64) = block_load<float, 64>(x + (size_t)t * ncols + k_base + q * 64);
          }
          simd<float, RW> dv;
#pragma unroll
          for (int r = 0; r < RW; ++r) dv[r] = reduce<float>(in_f * w_f[r], std::plus<>());
          const uint32_t off = (uint32_t)((((c * R_MAX + t) * KS + k_tid) * ROWS_WG + rt * RW) * (int)sizeof(float));
          slm_block_store<float, RW>(off, dv);
        }
      }
    }
    barrier();

    // Per output (row, input row): per k_tid the solo partials p (zeros) with p[c] += dot_c and part = reduce<float>(p),
    // then the solo K-split tail: KS = 2 -> part0 + part1; KS = 4 -> reduce<float>(simd<float, 4>).
    const int nout = ROWS_WG * R;
    for (int i = lid; i < nout; i += LOCAL) {
      const int lr = i / R;
      const int t = i - lr * R;
      const int n = gl * ROWS_WG + lr;
      simd<float, KS> parts;
#pragma unroll
      for (int k = 0; k < KS; ++k) {
        simd<float, 8> partial_sums = zero;
#pragma unroll
        for (int c = 0; c < NCH; ++c) {
          const uint32_t off = (uint32_t)((((c * R_MAX + t) * KS + k) * ROWS_WG + lr) * (int)sizeof(float));
          partial_sums[c] += slm_block_load<float, 1>(off)[0];
        }
        parts[k] = reduce<float>(partial_sums, std::plus<>());
      }
      float result;
      if constexpr (KS == 2) {
        result = parts[0] + parts[1];
      } else {
        result = reduce<float>(parts, std::plus<>());
      }
      if constexpr (DUAL) {
        using sycl::ext::oneapi::bfloat16;
        bfloat16 bv = static_cast<bfloat16>(result);
        mt.out16[(size_t)t * nrows + n] = sycl::bit_cast<uint16_t>(bv);
        mt.out[mi][(size_t)t * nrows + n] = static_cast<float>(bv);
      } else {
        mt.out[mi][(size_t)t * nrows + n] = result;
      }
    }
  }
};

template <int KS, int RW, int TT, typename InT, bool DUAL>
static void launch(sycl::queue& q, const Mats& mt, int n_wg, const InT* x, int R, int ncols) {
  const FaK<KS, RW, TT, InT, DUAL> k{mt, x, R, ncols, 0.0f};
  LAIATH_COUNT_SUBMIT();
  q.submit([&](sycl::handler& h) {
    sycl::ext::oneapi::experimental::properties props{sycl::ext::intel::experimental::grf_size<256>};
    h.parallel_for(sycl::nd_range<1>((size_t)n_wg * NRT * KS, (size_t)NRT * KS), props, k);
  });
}

}  // namespace q4m_df2b_fa

namespace {
using q4m_df2b_fa::Mats;
using q4m_df2b_fa::launch;
template <int RW, int TT>
int fa_qkv_go(sycl::queue& q, const Mats& mt, int n_wg, const float* x, int R) {
  launch<2, RW, TT, float, false>(q, mt, n_wg, x, R, 2048);
  return 0;
}
template <int RW, int TT>
int fa_o_go(sycl::queue& q, const Mats& mt, int n_wg, const uint16_t* x, int R) {
  launch<4, RW, TT, uint16_t, true>(q, mt, n_wg, x, R, 4096);
  return 0;
}
inline bool a16(const void* p) { return ((uintptr_t)p & 15) == 0; }
}  // namespace

// E1. x f32 [R, 2048] (bf16-representable values); q_* the Q+gate matrix (nq rows, nq % (4 * rw) == 0; nq == 0 = not
// computed), k_* / v_* the K and V matrices (nkv rows each; nkv == 0 = K / V not computed; nq + nkv > 0); outputs f32 [R, nq] / [R, nkv]. sc / va / x 16 B
// aligned, outputs 4 B aligned, R in 1..32. `sched` 0 = shipped schedule, else rw * 16 + tt (ULT sweep).
extern "C" LAIATH_API int laiath_qwen4moe_df2b_fa_qkv_rrow(
    const float* x,
    const uint16_t* q_sc, const int8_t* q_va, float* q_out, int nq,
    const uint16_t* k_sc, const int8_t* k_va, float* k_out,
    const uint16_t* v_sc, const int8_t* v_va, float* v_out, int nkv,
    int R, int sched) {
  using namespace q4m_df2b_fa;
  const int rw = sched == 0 ? 2 : sched / 16, tt = sched == 0 ? 1 : sched % 16;
  const int rows_wg = NRT * rw;
  if (!x || R < 1 || R > R_MAX || rw < 1 || nq < 0 || nkv < 0 || nq + nkv == 0) return -4;
  if (nq > 0 && (!q_sc || !q_va || !q_out || nq % rows_wg != 0 || !a16(q_sc) || !a16(q_va))) return -4;
  if (nkv > 0 && (!k_sc || !k_va || !k_out || !v_sc || !v_va || !v_out || nkv % rows_wg != 0 || !a16(k_sc)
                  || !a16(k_va) || !a16(v_sc) || !a16(v_va))) return -4;
  if (!a16(x)) return -4;
  if (((uintptr_t)q_out | (uintptr_t)k_out | (uintptr_t)v_out) & 3) return -4;
  Mats mt{};
  mt.sc[0] = (const sycl::half*)q_sc; mt.va[0] = q_va; mt.out[0] = q_out; mt.nrows[0] = nq;
  mt.sc[1] = (const sycl::half*)k_sc; mt.va[1] = k_va; mt.out[1] = k_out; mt.nrows[1] = nkv;
  mt.sc[2] = (const sycl::half*)v_sc; mt.va[2] = v_va; mt.out[2] = v_out; mt.nrows[2] = nkv;
  mt.e0 = nq / rows_wg;
  mt.e1 = mt.e0 + nkv / rows_wg;
  const int n_wg = mt.e1 + nkv / rows_wg;
  try {
    sycl::queue& q = get_queue();
    switch (rw * 16 + tt) {
      case 0x11: return fa_qkv_go<1, 1>(q, mt, n_wg, x, R);
      case 0x12: return fa_qkv_go<1, 2>(q, mt, n_wg, x, R);
      case 0x21: return fa_qkv_go<2, 1>(q, mt, n_wg, x, R);
      case 0x22: return fa_qkv_go<2, 2>(q, mt, n_wg, x, R);
      default: return -4;
    }
  } catch (const sycl::exception& e) {
    std::fprintf(stderr, "[LAIATH] qwen4moe df2b fa_qkv_rrow error: %s\n", e.what()); return -1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[LAIATH] qwen4moe df2b fa_qkv_rrow error: %s\n", e.what()); return -2;
  } catch (...) {
    std::fprintf(stderr, "[LAIATH] qwen4moe df2b fa_qkv_rrow unknown foreign exception\n"); return -3;
  }
}

// E2. x bf16 [R, 4096]; o_* the o matrix (nrows rows, nrows % (4 * rw) == 0, ncols 4096); out16 bf16 [R, nrows], out_f32
// f32 [R, nrows] (the bf16 value widened). sc / va / x 16 B aligned, R in 1..32. `sched` as E1.
extern "C" LAIATH_API int laiath_qwen4moe_df2b_fa_o_rrow(
    const uint16_t* x, const uint16_t* o_sc, const int8_t* o_va, uint16_t* out16, float* out_f32, int nrows,
    int R, int sched) {
  using namespace q4m_df2b_fa;
  const int rw = sched == 0 ? 2 : sched / 16, tt = sched == 0 ? 1 : sched % 16;
  const int rows_wg = NRT * rw;
  if (!x || !o_sc || !o_va || !out16 || !out_f32 || R < 1 || R > R_MAX || rw < 1 || nrows <= 0
      || nrows % rows_wg != 0) return -4;
  if (!a16(x) || !a16(o_sc) || !a16(o_va) || ((uintptr_t)out16 & 1) || ((uintptr_t)out_f32 & 3)) return -4;
  Mats mt{};
  mt.sc[0] = (const sycl::half*)o_sc; mt.va[0] = o_va; mt.out[0] = out_f32; mt.out16 = out16; mt.nrows[0] = nrows;
  mt.e0 = nrows / rows_wg;
  mt.e1 = mt.e0;
  try {
    sycl::queue& q = get_queue();
    switch (rw * 16 + tt) {
      case 0x11: return fa_o_go<1, 1>(q, mt, mt.e0, x, R);
      case 0x12: return fa_o_go<1, 2>(q, mt, mt.e0, x, R);
      case 0x21: return fa_o_go<2, 1>(q, mt, mt.e0, x, R);
      case 0x22: return fa_o_go<2, 2>(q, mt, mt.e0, x, R);
      default: return -4;
    }
  } catch (const sycl::exception& e) {
    std::fprintf(stderr, "[LAIATH] qwen4moe df2b fa_o_rrow error: %s\n", e.what()); return -1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[LAIATH] qwen4moe df2b fa_o_rrow error: %s\n", e.what()); return -2;
  } catch (...) {
    std::fprintf(stderr, "[LAIATH] qwen4moe df2b fa_o_rrow unknown foreign exception\n"); return -3;
  }
}

// ============================================================================================================
// E3: GDN in-proj R-row. inproj_body and its helpers below are dgpu_esimd_qwen4moe_gdn_verify_rows.cpp's E1 code
// VERBATIM (namespace q4m_gvr_inproj_dgpu -> q4m_df2b_inproj; GROUP / M_MAX constants dropped: the grid below sizes
// the row groups), i.e. origin/main 0711a3d3b's m-row in-proj, whose per-row chain is the m = 1 AR decode kernel's.
// ============================================================================================================
namespace q4m_df2b_inproj {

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

}  // namespace q4m_df2b_inproj

#ifdef __SYCL_DEVICE_ONLY__
// base is a 64-bit address: `long long`, not `long` (32 bits on Windows LLP64, device code
// included; a truncated base faults the 2D block load, UR_RESULT_ERROR_DEVICE_LOST).
SYCL_EXTERNAL extern "C" q4m_df2b_inproj::u32x8
__builtin_IB_subgroup_block_read_flat_transpose_u32_k8(
    long long base, int width_minus_one, int height_minus_one, int pitch_minus_one,
    q4m_df2b_inproj::int2_t coord);
SYCL_EXTERNAL extern "C" q4m_df2b_inproj::u32x8
__builtin_IB_subgroup_block_read_cacheopts_transpose_u32_k8(
    long long base, int width_minus_one, int height_minus_one, int pitch_minus_one,
    q4m_df2b_inproj::int2_t coord, int cache_opt);
#endif

namespace q4m_df2b_inproj {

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

}  // namespace q4m_df2b_inproj

namespace q4m_df2b_inproj {

// R-row grid: ng = ceil(R / GROUP) row groups (the last of T rows) in ONE launch of ng * N_TILES / TPW work-groups;
// WG g runs tile pair g / ng for row group g % ng (the groups of one tile pair are adjacent WGs: the shared weight
// tile is read from DRAM once). Full groups run the M = GROUP body, the last group the M = T body; per row the
// operation sequence is the m = 1 chain whatever GROUP, T and the group index (inproj_body above, verbatim).
template <int GROUP, int T, bool BIG>
void launch_r(sycl::queue& q, int ng, const float* x,
              const sycl::half* qkv_sc, const int8_t* qkv_va, const sycl::half* a_sc, const int8_t* a_va,
              const sycl::half* b_sc, const int8_t* b_va, const sycl::half* g_sc, const int8_t* g_va,
              float* qkv, float* alpha, float* beta, float* gate) {
  static_assert(T >= 1 && T <= GROUP, "last row group of 1..GROUP rows");
  constexpr int n_wg = N_TILES / TPW;
  constexpr int wg_size = TPW * KS * SG;
  auto body = [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
    auto& part = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[GROUP * KS * TPW * SG]>(it.get_group());
    const int g = (int)it.get_group_linear_id();
    const int wg = g / ng;
    const int gg = g - wg * ng;
    if (gg < ng - 1)
      inproj_body<GROUP>(it, wg, part, gg * GROUP, x, qkv_sc, qkv_va, a_sc, a_va, b_sc, b_va, g_sc, g_va, qkv, alpha,
                         beta, gate);
    else
      inproj_body<T>(it, wg, part, gg * GROUP, x, qkv_sc, qkv_va, a_sc, a_va, b_sc, b_va, g_sc, g_va, qkv, alpha,
                     beta, gate);
  };
  const sycl::nd_range<1> nd(sycl::range<1>((size_t)n_wg * ng * wg_size), sycl::range<1>(wg_size));
  LAIATH_COUNT_SUBMIT();
  if constexpr (BIG) {
    sycl::ext::oneapi::experimental::properties props{sycl::ext::intel::experimental::grf_size<256>};
    q.parallel_for(nd, props, body);
  } else {
    q.parallel_for(nd, body);
  }
}

template <int GROUP, bool BIG, int... Ts>
int dispatch_t(std::integer_sequence<int, Ts...>, sycl::queue& q, int R, const float* x,
               const sycl::half* qs, const int8_t* qv, const sycl::half* as, const int8_t* av, const sycl::half* bs,
               const int8_t* bv, const sycl::half* gs, const int8_t* gv, float* qkv, float* al, float* be, float* ga) {
  const int ng = (R + GROUP - 1) / GROUP;
  const int tl = R - GROUP * (ng - 1);
  int rc = -4;
  ((tl == Ts + 1 ? (launch_r<GROUP, Ts + 1, BIG>(q, ng, x, qs, qv, as, av, bs, bv, gs, gv, qkv, al, be, ga), rc = 0)
                 : 0), ...);
  return rc;
}

template <int GROUP, bool BIG>
int dispatch(sycl::queue& q, int R, const float* x, const sycl::half* qs, const int8_t* qv, const sycl::half* as,
             const int8_t* av, const sycl::half* bs, const int8_t* bv, const sycl::half* gs, const int8_t* gv,
             float* qkv, float* al, float* be, float* ga) {
  return dispatch_t<GROUP, BIG>(std::make_integer_sequence<int, GROUP>{}, q, R, x, qs, qv, as, av, bs, bv, gs, gv,
                                qkv, al, be, ga);
}

}  // namespace q4m_df2b_inproj

// E3 (ESIMD form, shipped). One thread = (16 consecutive weight rows = the 16 lanes of one SIMT sub-group of the m = 1
// kernel, K slice ks = that sub-group's ks, one row group of T input rows); a work-group = the 4 ks threads of one
// 16-row group. Per (weight row, input row) the operation sequence is inproj_body's (the m = 1 chain):
//   for the 16 blocks blk = ks + 4 m (m = 0..15, in order): p[c] = fma(q_k, x_k, p[c]) for k = 0..31 (c = k % 4, from
//   0), res = (p0 + p1) + (p2 + p3), acc = fma((float)half_scale, res, acc) (from 0); then tot = acc(ks 0) +
//   acc(ks 1) + acc(ks 2) + acc(ks 3) (left to right).
// q_k is the sign-extended byte k of the lane's 32-byte weight block (the SIMT `(int32)(w << (24 - 8 (k & 3))) >> 24`,
// here a strided int8 -> f32 move from the gathered dwords), x_k the input row's float k (a scalar region operand),
// fma = xesimd::fma (the SIMT sycl::fma). Lanes are weight rows, so one fma instruction feeds 16 rows of one input
// row and the int8 conversion is shared by the T input rows of the group.
namespace q4m_df2b_inproj_e {
namespace xesimd = sycl::ext::intel::experimental::esimd;
constexpr int K = 2048, QK = 32, NB = 64, KS = 4, NBK = NB / KS;
constexpr int N_A = 32, N_B = 32, N_G = 4096, N_Q = 8192;
constexpr int NL = (N_A + N_B + N_G + N_Q) / 16;   // 772 lane groups
constexpr int TG_MAX = 8;

struct Ptrs {
  const sycl::half* sc[4];   // alpha, beta, gate, qkv
  const int8_t* va[4];
  float* out[4];
  const float* x;
  float zero;   // runtime 0.0f: the chains start from it (no folding of the first fma / add)
};

template <int T>
ESIMD_INLINE void body(const Ptrs& P, int L, int ks, int r0) {
  int mi, row0, nrows;
  if (L < 2) { mi = 0; row0 = L * 16; nrows = N_A; }
  else if (L < 4) { mi = 1; row0 = (L - 2) * 16; nrows = N_B; }
  else if (L < 4 + N_G / 16) { mi = 2; row0 = (L - 4) * 16; nrows = N_G; }
  else { mi = 3; row0 = (L - 4 - N_G / 16) * 16; nrows = N_Q; }
  // Constant-index select chains, not P.va[mi]: a runtime index into the kernel-argument arrays makes
  // IGC <= 2.36 (ocloc -device ptl) die with a floating point exception (CI LAIATH-ci #1791). Same pointers.
  const int8_t* va = mi == 0 ? P.va[0] : mi == 1 ? P.va[1] : mi == 2 ? P.va[2] : P.va[3];
  const sycl::half* sc = mi == 0 ? P.sc[0] : mi == 1 ? P.sc[1] : mi == 2 ? P.sc[2] : P.sc[3];
  simd<uint32_t, 16> lane(0, 1);
  const simd<uint32_t, 16> woff = (lane + (uint32_t)row0) * (uint32_t)K;          // byte offset of each lane's row
  const simd<uint32_t, 16> soff = (lane + (uint32_t)row0) * (uint32_t)(NB * 2);   // byte offset of its scale row
  simd<float, 16> acc[T];
#pragma unroll
  for (int t = 0; t < T; ++t) acc[t] = P.zero;
#pragma unroll 2
  for (int m = 0; m < NBK; ++m) {
    const int blk = ks + m * KS;
    simd<uint32_t, 128> w = xesimd::lsc_gather<uint32_t, 8, xesimd::lsc_data_size::u32>(
        reinterpret_cast<const uint32_t*>(va + (size_t)blk * QK), woff);   // w[c * 16 + lane] = dword c of the block
    simd<uint32_t, 16> s32 = xesimd::lsc_gather<uint32_t, 1, xesimd::lsc_data_size::u16u32>(
        reinterpret_cast<const uint32_t*>(sc + blk), soff);
    simd<uint16_t, 16> s16 = convert<uint16_t>(s32);
    simd<sycl::half, 16> sh = s16.template bit_cast_view<sycl::half>();
    simd<float, 16> sf = sh;
    simd<float, QK> xv[T];
#pragma unroll
    for (int t = 0; t < T; ++t) xv[t] = block_load<float, QK>(P.x + (size_t)(r0 + t) * K + blk * QK);
    simd<float, 16> p[T][4];
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
      for (int c = 0; c < 4; ++c) p[t][c] = P.zero;
    auto wb = w.template bit_cast_view<int8_t>();
#pragma unroll
    for (int k = 0; k < QK; ++k) {
      // byte (k & 3) of dword (k >> 2) of each lane: bytes (c * 16 + lane) * 4 + (k & 3)
      simd<float, 16> q = convert<float>(wb.template select<16, 4>((k >> 2) * 64 + (k & 3)).read());
#pragma unroll
      for (int t = 0; t < T; ++t) p[t][k % 4] = xesimd::fma(q, simd<float, 16>(xv[t][k]), p[t][k % 4]);
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
      simd<float, 16> res = (p[t][0] + p[t][1]) + (p[t][2] + p[t][3]);
      acc[t] = xesimd::fma(sf, res, acc[t]);
    }
  }
  // K-split combine through SLM: slot [ks][t][16]; thread ks sums rows t = ks, ks + 4, ...
#pragma unroll
  for (int t = 0; t < T; ++t) slm_block_store<float, 16>((uint32_t)(((ks * TG_MAX + t) * 16) * 4), acc[t]);
  barrier();
  float* out = mi == 0 ? P.out[0] : mi == 1 ? P.out[1] : mi == 2 ? P.out[2] : P.out[3];   // see va above
#pragma unroll
  for (int t = 0; t < T; ++t) {
    if (t % KS == ks) {
      simd<float, 16> tot = slm_block_load<float, 16>((uint32_t)(((0 * TG_MAX + t) * 16) * 4));
#pragma unroll
      for (int s = 1; s < KS; ++s) tot += slm_block_load<float, 16>((uint32_t)(((s * TG_MAX + t) * 16) * 4));
      block_store<float, 16>(out + (size_t)(r0 + t) * nrows + row0, tot);
    }
  }
}

template <int GROUP, int TL>
struct Kern {
  Ptrs P;
  int ng;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    slm_init<KS * TG_MAX * 16 * 4>();
    const int g = (int)it.get_group(0);
    const int ks = (int)it.get_local_id(0);
    const int L = g / ng;
    const int gg = g - L * ng;
    if (gg < ng - 1) body<GROUP>(P, L, ks, gg * GROUP);
    else body<TL>(P, L, ks, gg * GROUP);
  }
};

template <int GROUP, int TL>
void launch(sycl::queue& q, const Ptrs& P, int ng) {
  static_assert(GROUP <= TG_MAX && TL >= 1 && TL <= GROUP, "row group");
  LAIATH_COUNT_SUBMIT();
  q.submit([&](sycl::handler& h) {
    h.parallel_for(sycl::nd_range<1>((size_t)NL * ng * KS, KS), Kern<GROUP, TL>{P, ng});
  });
}

template <int GROUP, int... Ts>
int dispatch_t(std::integer_sequence<int, Ts...>, sycl::queue& q, const Ptrs& P, int R) {
  const int ng = (R + GROUP - 1) / GROUP;
  const int tl = R - GROUP * (ng - 1);
  int rc = -4;
  ((tl == Ts + 1 ? (launch<GROUP, Ts + 1>(q, P, ng), rc = 0) : 0), ...);
  return rc;
}
template <int GROUP>
int dispatch(sycl::queue& q, const Ptrs& P, int R) {
  return dispatch_t<GROUP>(std::make_integer_sequence<int, GROUP>{}, q, P, R);
}

}  // namespace q4m_df2b_inproj_e

extern "C" LAIATH_API int laiath_qwen4moe_gdn_inproj_decode(
    const float* x, const uint16_t* qkv_sc, const int8_t* qkv_va, const uint16_t* alpha_sc, const int8_t* alpha_va,
    const uint16_t* beta_sc, const int8_t* beta_va, const uint16_t* gate_sc, const int8_t* gate_va, float* qkv,
    float* alpha, float* beta, float* gate, int n_qkv, int n_ab, int n_gate, int k, int m);

// E3. GDN input projections (alpha | beta | gate | qkv, Q8_0 SOA, K 2048) over R = 1..32 rows in ONE launch. Row t of
// every output equals laiath_qwen4moe_gdn_inproj_decode on row t, and so row t of laiath_qwen4moe_gdn_inproj_rows_dgpu
// (the solo verify's m-row kernel, whose per-row chain is the m = 1 one): inproj_body is that file's E1 body verbatim.
// Existing entry considered: laiath_qwen4moe_gdn_inproj_rows_dgpu takes m 2..20 only (KR-K0: -4 at R = 1 and R > 20)
// and its file is a verbatim copy of origin/main ("do not edit the body"); a wider row range there would change the
// shipped symbol, so this is a new symbol with the same per-row chain and a row-group grid sized for 1..32. `sched` 0 =
// shipped (R = 1: the decode entry, sel 0x1; R >= 2: ESIMD groups of 5, 0x105); 0x104/0x106 ESIMD groups of 4/6;
// GROUP * 16 + big_grf = the SIMT copy (ULT).
extern "C" LAIATH_API int laiath_qwen4moe_df2b_gdn_inproj_rrow(
    const float* x,
    const uint16_t* qkv_sc, const int8_t* qkv_va, const uint16_t* alpha_sc, const int8_t* alpha_va,
    const uint16_t* beta_sc, const int8_t* beta_va, const uint16_t* gate_sc, const int8_t* gate_va,
    float* qkv, float* alpha, float* beta, float* gate, int R, int sched) {
  using namespace q4m_df2b_inproj;
  if (!x || !qkv_sc || !qkv_va || !alpha_sc || !alpha_va || !beta_sc || !beta_va || !gate_sc || !gate_va || !qkv
      || !alpha || !beta || !gate || R < 1 || R > 32) return -4;
  const uintptr_t surf = (uintptr_t)qkv_sc | (uintptr_t)qkv_va | (uintptr_t)alpha_sc | (uintptr_t)alpha_va
      | (uintptr_t)beta_sc | (uintptr_t)beta_va | (uintptr_t)gate_sc | (uintptr_t)gate_va;
  if (surf & 63) return -4;
  if (((uintptr_t)x | (uintptr_t)qkv | (uintptr_t)alpha | (uintptr_t)beta | (uintptr_t)gate) & 15) return -4;
  // R = 1 default: the solo AR decode kernel itself (sel 0x1), so the row is the solo entry's by construction and
  // rule (a) holds with t == solo; that entry counts no submit, so this one does.
  const int sel = sched != 0 ? sched : (R == 1 ? 0x1 : 0x105);
  if (sel == 0x1) {
    if (R != 1) return -4;
    LAIATH_COUNT_SUBMIT();
    return laiath_qwen4moe_gdn_inproj_decode(x, qkv_sc, qkv_va, alpha_sc, alpha_va, beta_sc, beta_va, gate_sc,
                                             gate_va, qkv, alpha, beta, gate, N_Q, N_A, N_G, K, 1);
  }
  try {
    sycl::queue& q = get_queue();
    auto* qs = reinterpret_cast<const sycl::half*>(qkv_sc);
    auto* as = reinterpret_cast<const sycl::half*>(alpha_sc);
    auto* bs = reinterpret_cast<const sycl::half*>(beta_sc);
    auto* gs = reinterpret_cast<const sycl::half*>(gate_sc);
#define Q4M_DF2B_INP(G, B) \
    case G * 16 + B: return dispatch<G, B>(q, R, x, qs, qkv_va, as, alpha_va, bs, beta_va, gs, gate_va, qkv, alpha, beta, gate);
    q4m_df2b_inproj_e::Ptrs P{{as, bs, gs, qs}, {alpha_va, beta_va, gate_va, qkv_va}, {alpha, beta, gate, qkv}, x, 0.0f};
    switch (sel) {
      case 0x104: return q4m_df2b_inproj_e::dispatch<4>(q, P, R);
      case 0x105: return q4m_df2b_inproj_e::dispatch<5>(q, P, R);
      case 0x106: return q4m_df2b_inproj_e::dispatch<6>(q, P, R);
      Q4M_DF2B_INP(5, 0)
      Q4M_DF2B_INP(5, 1)
      Q4M_DF2B_INP(6, 1)
      Q4M_DF2B_INP(8, 1)
      default: return -4;
    }
#undef Q4M_DF2B_INP
  } catch (const sycl::exception& e) {
    std::fprintf(stderr, "[LAIATH] qwen4moe df2b gdn_inproj_rrow error: %s\n", e.what()); return -1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[LAIATH] qwen4moe df2b gdn_inproj_rrow error: %s\n", e.what()); return -2;
  } catch (...) {
    std::fprintf(stderr, "[LAIATH] qwen4moe df2b gdn_inproj_rrow unknown foreign exception\n"); return -3;
  }
}

// ============================================================================================================
// E4. LM head rows (Q8_0 SOA [nrows x ncols], the 248320 x 2048 output weight) over R = 1..32 rows + per-row argmax.
// ============================================================================================================
// NUMERICS: per (weight row, input row) the VT = 1 sequence of laiath_qwen4moe_lm_head_rows_q8_0_dgpu (= the M = 1
// aosparity matvec, esimd_dequant_matvec.cpp:866): blocks b = 0..ncols/32-1 in increasing order, p = w_f * x_b with
// w_f = convert<float>(int8 block), the 16|16, 8|8, 4|4, 2|2, 1|1 tree, tmp = d_b * S_b, acc = acc + tmp from 0.
// The argmax rule and its two-level finalize are that file's (lowest index of the maximum, NaN never taken).
// SCHEDULE: SIMD lane = weight row. One work-item owns LW = 16 consecutive weight rows (one SIMD16 register holds one
// value of each of them); per block pair it gathers the 16 rows' int8 blocks once (lsc u32 x 8 per lane), converts
// every int8 to f32 once for ALL R input rows, then per input row r runs the tree (level 1 as 4 groups of 64 lanes: Pa + Pb, pairs q and q + 16) as full-width SIMD16 instructions
// with x[r][k] as a scalar-broadcast operand (no horizontal reduction, no select/mov regioning): 32 mul + 31 add + the
// scale mul + the accumulate per (block, input row, 16 weight rows). R is a template parameter (1..32, ladder in the
// entry) so the R accumulators live in registers. A work-group of WG = 16 threads (256 weight rows)
// stages the x tiles (input row r, block k) of CK blocks in SLM (double buffered, one barrier per chunk), so x leaves
// L2 once per work-group instead of once per thread (the per-thread x loads aliased in L1: row stride 8 KB). The tree is the baseline's, pair for pair and in the same order; every
// mul and add is a separate instruction (fp contract off), so each (row, input row) value is the dgpu kernel's bit
// for bit. The argmax partial of a work-item is the 16-lane reduction of the rule (lowest index of the maximum; NaN
// and lanes not above -inf give (-inf, 0) as the previous per-thread partial did): nrows / 16 partials per row, then
// the same two-level finalize. Three submissions per call for every R (rows pass + two finalize levels).
// Existing entry considered: laiath_qwen4moe_lm_head_rows_q8_0_dgpu takes m 1..20 (KR-K0: -4 at R > 20) and re-reads
// the head per row group (linear past 5 rows); its file is a verbatim origin/main copy, so this is a new symbol. The iGPU
// tiled kernel (esimd_qwen4moe_lm_head_rows.cpp, m 1..80) measured slower than the dgpu kernel on B70 (KR-K1b probe).
// For R >= 4 the previous E4 schedule (one work-item per RW = 4 rows, input-row tiles of MT, horizontal tree) was
// replaced by this one from kernel_optimizer run q4m_s2p_r2_lm_head_rrow_r20 node 2 (golden ULT R = 20: 5.25 -> 2.50
// ms, max_abs_err 0); it stays for R <= R_SMALL (= 3) as RowsS, where it streams the memory-bound head faster.
namespace q4m_df2b_lmh {

constexpr int QK = 32;
constexpr int R_MAX = 32;
constexpr int WG = 16;   // threads per work-group (they share the SLM-staged x chunk)
constexpr int LW = 16;   // weight rows per work-item = SIMD lanes
constexpr int R_SMALL = 3;   // R <= R_SMALL runs RowsS (4 weight rows per work-item)
constexpr int RW_S = 4;
constexpr int WG_S = 32;   // RowsS work-group size (nd_range)
constexpr int FIN_WG = 256;
constexpr int FIN_NB = 64;
namespace xesimd = sycl::ext::intel::experimental::esimd;

template <int W>
static inline void amax_step(simd<float, 16>& v, simd<int, 16>& ix) {
  simd<float, W> a = v.template select<W, 1>(0);
  simd<float, W> b = v.template select<W, 1>(W);
  simd<int, W> ia = ix.template select<W, 1>(0);
  simd<int, W> ib = ix.template select<W, 1>(W);
  simd_mask<W> m = (b > a) | ((b == a) & (ib < ia));
  v.template select<W, 1>(0) = merge(b, a, m);
  ix.template select<W, 1>(0) = merge(ib, ia, m);
}

template <int R, bool BIG>   // BIG: 256-GRF launch (distinct kernel name)
struct RowsK {
  const sycl::half* sc;
  const int8_t* va;
  const float* x;
  float* logits;   // nullable
  float* pv;       // [R][nthreads]
  int* pi;         // [R][nthreads]
  int nrows, ncols, nthreads;

  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    constexpr int CK = R > 24 ? 2 : 4;           // blocks per staged x chunk
    constexpr int NITEM = R * CK;                // x tiles (one input row, one block) per chunk
    constexpr int J = (NITEM + WG - 1) / WG;     // tiles loaded per thread
    constexpr uint32_t BUF = NITEM * 128;        // bytes of one x chunk buffer
    slm_init<2 * BUF>();
    const int l = (int)it.get_local_id(0);
    const int t = (int)it.get_group(0) * WG + l;
    const bool live = t < nthreads;              // the grid is padded to whole work-groups; padded threads recompute
    const int tt = live ? t : nthreads - 1;      // the last work-item's rows (barriers need every thread) and store nothing
    const int row0 = tt * LW;
    const int bpr = ncols / QK;
    const int nv = nrows - row0;   // >= 1
    simd<uint32_t, 16> lane(0, 1);
    simd<uint32_t, 16> lcl = lane;
    lcl.merge(simd<uint32_t, 16>((uint32_t)(nv - 1)), lane >= (uint32_t)nv);   // tail lanes re-read the last row
    const simd<uint32_t, 16> woff = lcl * (uint32_t)ncols;
    const simd<uint32_t, 16> soff = lcl * (uint32_t)(bpr * 2);
    const int8_t* vb = va + (size_t)row0 * ncols;
    const sycl::half* sb = sc + (size_t)row0 * bpr;

    simd<float, 16> acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;

    // x chunk c = blocks c * CK .. c * CK + CK - 1 of all R rows, staged in SLM by the work-group (tile item = r * CK + k).
    simd<float, QK> xr[J];
    const int nchunk = bpr / CK;
#pragma unroll
    for (int j = 0; j < J; ++j) {
      const int item = l + WG * j;
      if (item < NITEM) xr[j] = block_load<float, QK>(x + (size_t)(item / CK) * ncols + (size_t)(item % CK) * QK);
    }
#pragma unroll
    for (int j = 0; j < J; ++j) {
      const int item = l + WG * j;
      if (item < NITEM) slm_block_store<float, QK>((uint32_t)item * 128u, xr[j]);
    }
    barrier();

    simd<uint32_t, 128> wn = xesimd::lsc_gather<uint32_t, 8, xesimd::lsc_data_size::u32>(
        reinterpret_cast<const uint32_t*>(vb), woff);
    simd<uint32_t, 16> sn = xesimd::lsc_gather<uint32_t, 1, xesimd::lsc_data_size::u16u32>(
        reinterpret_cast<const uint32_t*>(sb), soff);
#pragma nounroll
    for (int c = 0; c < nchunk; ++c) {
      const bool more = c + 1 < nchunk;
      if (more) {
#pragma unroll
        for (int j = 0; j < J; ++j) {
          const int item = l + WG * j;
          if (item < NITEM)
            xr[j] = block_load<float, QK>(x + (size_t)(item / CK) * ncols + (size_t)((c + 1) * CK + item % CK) * QK);
        }
      }
      const uint32_t cur = (uint32_t)(c & 1) * BUF;
#pragma nounroll
      for (int k = 0; k < CK; ++k) {
        const int b = c * CK + k;
        simd<uint32_t, 128> w0 = wn;     // w0[c * 16 + lane] = dword c of block b
        simd<uint32_t, 16> s32 = sn;     // scale of block b (fp16 bits, widened)
        {
          const int bq = b + 1 < bpr ? b + 1 : b;   // next block (the last iteration re-reads its own, unused)
          wn = xesimd::lsc_gather<uint32_t, 8, xesimd::lsc_data_size::u32>(
              reinterpret_cast<const uint32_t*>(vb + (size_t)bq * QK), woff);
          sn = xesimd::lsc_gather<uint32_t, 1, xesimd::lsc_data_size::u16u32>(
              reinterpret_cast<const uint32_t*>(sb + bq), soff);
        }
        simd<uint16_t, 16> h0 = convert<uint16_t>(s32);
        simd<float, 16> dv = h0.template bit_cast_view<sycl::half>().read();
        auto wb = w0.template bit_cast_view<int8_t>();
        const simd<float, 16> zf((float)(nrows < 0));
        simd<float, 16> wf[QK];
        // zf is 0.0f at run time (nrows >= 1) but opaque to the compiler: x + 0.0f is exact for the integer-valued
        // converts, and it stops IGC from rematerializing the int8 -> f32 convert once per input row (-14 % time at R = 20).
#pragma unroll
        for (int q = 0; q < QK; ++q)
          wf[q] = convert<float>(wb.template select<16, 4>((q >> 2) * 64 + (q & 3)).read()) + zf;
#pragma unroll
        for (int r = 0; r < R; ++r) {
          simd<float, QK> xv = slm_block_load<float, QK>(cur + (uint32_t)(r * CK * 128) + (uint32_t)k * 128u);
          simd<float, 256> s1;
#pragma unroll
          for (int g = 0; g < 4; ++g) {
            simd<float, 64> Pa, Pb;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              const float xa = xv[g * 4 + i];
              const float xb = xv[g * 4 + i + 16];
              Pa.template select<16, 1>(i * 16) = wf[g * 4 + i] * xa;
              Pb.template select<16, 1>(i * 16) = wf[g * 4 + i + 16] * xb;
            }
            s1.template select<64, 1>(g * 64) = Pa + Pb;
          }
          simd<float, 128> s2 = s1.template select<128, 1>(0) + s1.template select<128, 1>(128);
          simd<float, 64> s4 = s2.template select<64, 1>(0) + s2.template select<64, 1>(64);
          simd<float, 32> s8 = s4.template select<32, 1>(0) + s4.template select<32, 1>(32);
          simd<float, 16> S = s8.template select<16, 1>(0) + s8.template select<16, 1>(16);
          simd<float, 16> tmp = dv * S;
          acc[r] = acc[r] + tmp;
        }
      }
      if (more) {
        const uint32_t nxt = (uint32_t)((c + 1) & 1) * BUF;
#pragma unroll
        for (int j = 0; j < J; ++j) {
          const int item = l + WG * j;
          if (item < NITEM) slm_block_store<float, QK>(nxt + (uint32_t)item * 128u, xr[j]);
        }
      }
      barrier();
    }

    if (!live) return;
    const bool full = nv >= LW;
    const simd<int, 16> gi = simd<int, 16>(0, 1) + row0;
#pragma unroll
    for (int r = 0; r < R; ++r) {
      simd<float, 16> v = acc[r];
      if (logits != nullptr) {
        float* lp = logits + (size_t)r * nrows + row0;
        if (full) {
          block_store<float, 16>(lp, v, properties{alignment<4>});
        } else {
          simd<uint32_t, 16> o(0, 4);
          scatter<float, 16>(lp, o, v, lane < (uint32_t)nv);
        }
      }
      simd_mask<16> valid = (v > -std::numeric_limits<float>::infinity()) & (gi < nrows);
      simd<float, 16> bv = merge(v, simd<float, 16>(-std::numeric_limits<float>::infinity()), valid);
      simd<int, 16> bi = merge(gi, simd<int, 16>(0), valid);
      amax_step<8>(bv, bi);
      amax_step<4>(bv, bi);
      amax_step<2>(bv, bi);
      amax_step<1>(bv, bi);
      pv[(size_t)r * nthreads + t] = bv[0];
      pi[(size_t)r * nthreads + t] = bi[0];
    }
  }
};

// R <= R_SMALL: the previous E4 schedule (one work-item per RW = 4 weight rows, the R input rows as one tile of MT = R,
// horizontal tree per (weight row, input row), 256 GRF). At R 1..3 the head is memory-bound and this schedule streams
// it faster than RowsK (B70 warm b2b, argmax only: R 1 / 2 / 3 = 912 / 923 / 941 us vs 976 / 981 / 980 us; RowsK
// wins from R 4: 998 vs 1027 us). Values are the same dgpu per-row sequence, bit for bit.
template <int RW, int CHB, int MT>
struct RowsS {
  const sycl::half* sc;
  const int8_t* va;
  const float* x;
  float* logits;   // nullable
  float* pv;       // [R][nthreads]
  int* pi;         // [R][nthreads]
  int nrows, ncols, nthreads, R;

  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    constexpr int G = RW * MT;
    const int t = (int)it.get_global_id(0);
    if (t >= nthreads) return;   // the nd_range is padded to whole work-groups; no barrier in this kernel
    const int row0 = t * RW;
    const int bpr = ncols / QK;
    int rowc[RW];
#pragma unroll
    for (int r = 0; r < RW; ++r) rowc[r] = (row0 + r < nrows) ? row0 + r : nrows - 1;   // no OOB load
    const int ntile = (R + MT - 1) / MT;   // 1 (MT = R)
#pragma nounroll
    for (int tt = 0; tt < ntile; ++tt) {
      const int j0 = tt * MT;
      int jr[MT];
#pragma unroll
      for (int j = 0; j < MT; ++j) jr[j] = j0 + j < R ? j0 + j : R - 1;   // tail rows re-read row R - 1, not stored
      simd<float, G> acc = 0.0f;   // acc[r * MT + j]
#pragma nounroll
      for (int c = 0; c < bpr; c += CHB) {
        simd<int8_t, CHB * QK> w[RW];
        simd<sycl::half, CHB> d[RW];
#pragma unroll
        for (int r = 0; r < RW; ++r) {
          w[r] = block_load<int8_t, CHB * QK>(va + (size_t)rowc[r] * ncols + (size_t)c * QK, properties{alignment<16>});
          d[r] = block_load<sycl::half, CHB>(sc + (size_t)rowc[r] * bpr + c,
                                             properties{alignment<(CHB * 2 >= 16 ? 16 : CHB * 2)>});
        }
#pragma unroll
        for (int k = 0; k < CHB; ++k) {
          const int col = (c + k) * QK;
          simd<float, QK> in_v[MT];
#pragma unroll
          for (int j = 0; j < MT; ++j) in_v[j] = block_load<float, QK>(x + (size_t)jr[j] * ncols + col);
          simd<float, G * QK> p;
          simd<float, G> dv;
#pragma unroll
          for (int r = 0; r < RW; ++r) {
            simd<float, QK> w_f = convert<float>(w[r].template select<QK, 1>(k * QK).read());
            dv.template select<MT, 1>(r * MT) = (float)(sycl::half)d[r][k];
#pragma unroll
            for (int j = 0; j < MT; ++j) p.template select<QK, 1>((r * MT + j) * QK) = w_f * in_v[j];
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
#pragma unroll
      for (int j = 0; j < MT; ++j) {
        const int jj = j0 + j;
        if (jj < R) {
          float bv = -std::numeric_limits<float>::infinity();
          int bi = 0;
#pragma unroll
          for (int r = 0; r < RW; ++r) {
            const float v = acc[r * MT + j];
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
};

class df2b_lmh_fin1;
class df2b_lmh_fin2;

static float* g_pv = nullptr;
static int* g_pi = nullptr;
static size_t g_cap = 0;
static float* g_p2v = nullptr;
static int* g_p2i = nullptr;

// Two-level argmax finalize of laiath_qwen4moe_lm_head_rows_q8_0_dgpu (rule (ov > mv) || (ov == mv && oi < mi)).
static void finalize(sycl::queue& q, const float* pv, const int* pi, int* argmax, int nthreads, int m) {
  float* p2v = g_p2v;
  int* p2i = g_p2i;
  const int chunk = (nthreads + FIN_NB - 1) / FIN_NB;
  q.submit([&](sycl::handler& h) {
    sycl::local_accessor<float, 1> s_val(FIN_WG, h);
    sycl::local_accessor<int, 1> s_idx(FIN_WG, h);
    h.parallel_for<df2b_lmh_fin1>(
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
    h.parallel_for<df2b_lmh_fin2>(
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

// Partials for R_MAX rows x the work-items of the schedule with the most (RowsS, RW_S rows each): sized once per
// process for the largest nrows, never re-allocated per call.
static bool ensure_partials(sycl::queue& q, int nrows) {
  const size_t need = (size_t)R_MAX * (size_t)((nrows + RW_S - 1) / RW_S);
  if (!g_p2v) {
    g_p2v = sycl::malloc_device<float>((size_t)R_MAX * FIN_NB, q);
    g_p2i = sycl::malloc_device<int>((size_t)R_MAX * FIN_NB, q);
    if (!g_p2v || !g_p2i) {   // free a half-made pair so the next call retries both
      sycl::free(g_p2v, q); sycl::free(g_p2i, q); g_p2v = nullptr; g_p2i = nullptr; return false;
    }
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

template <int R>
static int launch(sycl::queue& q, const sycl::half* sc, const int8_t* va, const float* x, float* logits,
                  int* argmax, int nrows, int ncols) {
  constexpr bool BIG = R > 24;
  const int nthreads = (nrows + LW - 1) / LW;
  if (!ensure_partials(q, nrows)) return -2;
  float* pv = g_pv;
  int* pi = g_pi;
  LAIATH_COUNT_SUBMIT();
  const int ngrp = (nthreads + WG - 1) / WG;
  q.submit([&](sycl::handler& h) {
    const RowsK<R, BIG> k{sc, va, x, logits, pv, pi, nrows, ncols, nthreads};
    const sycl::nd_range<1> nd((size_t)ngrp * WG, WG);
    if constexpr (BIG) {
      sycl::ext::oneapi::experimental::properties props{sycl::ext::intel::experimental::grf_size<256>};
      h.parallel_for(nd, props, k);
    } else {
      h.parallel_for(nd, k);
    }
  });
  finalize(q, pv, pi, argmax, nthreads, R);
  return 0;
}

template <int MT>
static int launch_small(sycl::queue& q, const sycl::half* sc, const int8_t* va, const float* x, float* logits,
                        int* argmax, int nrows, int ncols) {
  const int nthreads = (nrows + RW_S - 1) / RW_S;
  if (!ensure_partials(q, nrows)) return -2;
  float* pv = g_pv;
  int* pi = g_pi;
  LAIATH_COUNT_SUBMIT();
  q.submit([&](sycl::handler& h) {
    const RowsS<RW_S, 4, MT> k{sc, va, x, logits, pv, pi, nrows, ncols, nthreads, MT};
    sycl::ext::oneapi::experimental::properties props{sycl::ext::intel::experimental::grf_size<256>};
    // nd_range, not range: a plain range whose size needs rounding (nthreads 1025 at nrows 4097) makes the runtime
    // launch its range-rounding wrapper kernel, whose ESIMD JIT build fails on B70 ("Internal linker error").
    const size_t gsz = (size_t)((nthreads + WG_S - 1) / WG_S) * WG_S;
    h.parallel_for(sycl::nd_range<1>(gsz, WG_S), props, k);
  });
  finalize(q, pv, pi, argmax, nthreads, MT);
  return 0;
}

template <int R>
static int dispatch(sycl::queue& q, const sycl::half* sc, const int8_t* va, const float* x, float* logits,
                    int* argmax, int nrows, int ncols, int Rr) {
  if (Rr == R) {
    if constexpr (R <= R_SMALL) return launch_small<R>(q, sc, va, x, logits, argmax, nrows, ncols);
    else return launch<R>(q, sc, va, x, logits, argmax, nrows, ncols);
  }
  if constexpr (R < R_MAX) return dispatch<R + 1>(q, sc, va, x, logits, argmax, nrows, ncols, Rr);
  return -4;
}

}  // namespace q4m_df2b_lmh

// E4 entry. sc fp16 [nrows * ncols/32], va int8 [nrows * ncols], x f32 [R, ncols], logits f32 [R, nrows] or null,
// argmax i32 [R]. R in 1..32, ncols % 256 == 0, sc / va / x 16 B aligned. `sched` 0 = the one shipped schedule; any
// other value is an unsupported schedule (-4, nothing submitted).
extern "C" LAIATH_API int laiath_qwen4moe_df2b_lm_head_rrow_q8_0(
    const uint16_t* sc, const int8_t* va, const float* x, float* logits, int32_t* argmax, int nrows, int ncols,
    int R, int sched) {
  using namespace q4m_df2b_lmh;
  if (!sc || !va || !x || !argmax || R < 1 || R > R_MAX || nrows < 1 || ncols < 256 || ncols % 256 != 0) return -4;
  if (((uintptr_t)sc | (uintptr_t)va | (uintptr_t)x) & 15) return -4;
  if (sched != 0) return -4;
  try {
    auto& q = get_queue();
    return dispatch<1>(q, (const sycl::half*)sc, va, x, logits, (int*)argmax, nrows, ncols, R);
  } catch (const sycl::exception& e) {
    std::fprintf(stderr, "[LAIATH] qwen4moe df2b lm_head_rrow error: %s\n", e.what()); return -1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[LAIATH] qwen4moe df2b lm_head_rrow error: %s\n", e.what()); return -2;
  } catch (...) {
    std::fprintf(stderr, "[LAIATH] qwen4moe df2b lm_head_rrow unknown foreign exception\n"); return -3;
  }
}
