// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// qwen4moe decode GDN input projections fused into ONE launch (kernel_optimizer run
// q4m_s1p_gdn_inproj_decode_r1, node 5: KS 4, TILES_PER_WG 2, CHUNK_BLK 1, WAVE_DEPTH 10,
// CONV 2, NPCHAIN 4, WCACHE 2; std GRF). Qwen4Moe only; new symbol only. Replaces, at m = 1,
// hidden 2048, the four Q8_0 SOA matvecs of the f32 GDN decode path (layers/gdn.rs):
//   laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd(qkv_sc,   qkv_va,   x, qkv,   8192, 2048)
//   laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd(alpha_sc, alpha_va, x, alpha,   32, 2048)
//   laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd(beta_sc,  beta_va,  x, beta,    32, 2048)
//   laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd(gate_sc,  gate_va,  x, gate,  4096, 2048)
//
// The 12352 rows of the four projections form one grid in stage order alpha | beta | gate | qkv
// (boundaries 32 / 64 / 4160 are 16-aligned, so a 16-row sub-group tile never spans two
// projections). Lane j of a sub-group owns row j of its tile; Q8_0 blocks arrive through
// transposed 2D block loads (one message = 16 rows x 32 B), x is lane-uniform (sub-group block
// read + select_from_group broadcast). KS = 4 sub-groups split K per tile; partials meet in SLM
// and sub-group ks = 0 adds them in fixed order: no atomics, deterministic run to run.
// The four weight buffers are read in place (SOA layout of weights.rs convert_layers_to_soa:
// scales fp16 [rows * 64], values int8 [rows * 2048]); nothing is repacked or copied.
//
// Layouts: x f32 [m][2048]; *_sc fp16 [rows * 64]; *_va int8 [rows * 2048]; outputs f32 [m][rows].
// Device pointers on the LAIATH queue. Returns 0, -4 bad args (shape, m outside 1..5, null,
// alignment: the 2D block-load surfaces need 64 B aligned bases), -1/-2/-3 SYCL / std / foreign
// exception.
//
// m rows (K-M7, MTP verify, m <= Q4M_GI_MAX_M): the same grid and the same weight messages; each lane
// keeps one accumulator per row and runs, per row, exactly the m = 1 arithmetic (block_dot over that
// row's x, fma into that row's accumulator, the same fixed-order KS partial sum), so row r is
// bit-identical to an m = 1 call on x[r] (the TUs are built without reassociation / contraction,
// build.rs deterministic_fp_args). The weights are read once for all m rows. m = 1 is the template
// instance M = 1 of the same code.

#include <sycl/sycl.hpp>
#include <cstdint>
#include <cstdio>
#include <type_traits>
#include "ffi.h"

extern sycl::queue& get_queue();

#ifndef Q4M_GI_KS
#define Q4M_GI_KS 4
#endif
#ifndef Q4M_GI_TILES_PER_WG
#define Q4M_GI_TILES_PER_WG 2
#endif
#ifndef Q4M_GI_BLK_PER_MSG
#define Q4M_GI_BLK_PER_MSG 1
#endif
#ifndef Q4M_GI_WAVE_DEPTH
#define Q4M_GI_WAVE_DEPTH 10
#endif
#ifndef Q4M_GI_CHUNK_BLK
#define Q4M_GI_CHUNK_BLK 1
#endif
#ifndef Q4M_GI_NPCHAIN
#define Q4M_GI_NPCHAIN 4
#endif
#ifndef Q4M_GI_CONV
#define Q4M_GI_CONV 2
#endif
#ifndef Q4M_GI_WCACHE
#define Q4M_GI_WCACHE 2
#endif
#define Q4M_GI_MAX_M 5

namespace q4m_gdn_inproj_n5 {

constexpr int K = 2048;
constexpr int QK = 32;
constexpr int NB = K / QK;                 // 64 blocks per row
constexpr int SG = 16;
constexpr int TPW = Q4M_GI_TILES_PER_WG;
constexpr int MB = Q4M_GI_BLK_PER_MSG;            // blocks per weight message
constexpr int CB = Q4M_GI_CHUNK_BLK;              // blocks per interleave chunk
constexpr int NCH = NB / (CB * Q4M_GI_KS);        // chunks per sub-group
constexpr int NB_SG = NB / Q4M_GI_KS;             // blocks per sub-group
constexpr int NMSG = NB_SG / MB;           // weight messages per sub-group
constexpr int WD = Q4M_GI_WAVE_DEPTH < NMSG ? Q4M_GI_WAVE_DEPTH : NMSG;
static_assert(NB % (CB * Q4M_GI_KS) == 0, "Q4M_GI_KS * Q4M_GI_CHUNK_BLK must divide 64");
static_assert(CB % MB == 0 && ((CB % 2) == 0 || (CB == 1 && Q4M_GI_KS % 2 == 0)), "chunk shape");
static_assert(CB <= 16, "one scale message covers 16 blocks");
constexpr int smask_calc() {
  int m = 0;
  for (int ci = 0; ci < NCH; ++ci)
    for (int j = 0; j < CB; ++j) m |= 1 << ((ci * ((Q4M_GI_KS * CB) / 2) + j / 2) >> 3);
  return m;
}
constexpr int SMASK = smask_calc();
static_assert(SMASK < 16, "scale offsets fit 4 messages");
static_assert(MB == 1 || MB == 2, "Q4M_GI_BLK_PER_MSG 1 or 2");

constexpr int N_A = 32, N_B = 32, N_G = 4096, N_Q = 8192;
constexpr int OFF_B = N_A;
constexpr int OFF_G = OFF_B + N_B;
constexpr int OFF_Q = OFF_G + N_G;
constexpr int N_ALL = OFF_Q + N_Q;         // 12352
constexpr int N_TILES = N_ALL / SG;        // 772
static_assert(N_TILES % TPW == 0, "tiles per WG must divide 772");

typedef uint32_t u32x8 __attribute__((ext_vector_type(8)));
typedef uint32_t u32x16 __attribute__((ext_vector_type(16)));
typedef uint32_t u32x2 __attribute__((ext_vector_type(2)));
typedef signed char i8x32 __attribute__((ext_vector_type(32)));
typedef int int2_t __attribute__((ext_vector_type(2)));

}  // namespace q4m_gdn_inproj_n5

#ifdef __SYCL_DEVICE_ONLY__
// base is a 64-bit address: `long long`, not `long` (32 bits on Windows LLP64, device code
// included; a truncated base faults the 2D block load, UR_RESULT_ERROR_DEVICE_LOST).
SYCL_EXTERNAL extern "C" q4m_gdn_inproj_n5::u32x8
__builtin_IB_subgroup_block_read_flat_transpose_u32_k8(
    long long base, int width_minus_one, int height_minus_one, int pitch_minus_one,
    q4m_gdn_inproj_n5::int2_t coord);
#if Q4M_GI_WCACHE
SYCL_EXTERNAL extern "C" q4m_gdn_inproj_n5::u32x8
__builtin_IB_subgroup_block_read_cacheopts_transpose_u32_k8(
    long long base, int width_minus_one, int height_minus_one, int pitch_minus_one,
    q4m_gdn_inproj_n5::int2_t coord, int cache_opt);
#endif
#endif

namespace q4m_gdn_inproj_n5 {

// Transposed 2D block load: 16 rows x 8 dwords at (x dwords, y rows);
// lane j gets row y+j's dwords x..x+7. Out-of-surface elements read 0.
static inline u32x8 ld2d_t8(const void* base, int wbytes, int h, int pitch,
                            int x, int y, int lane) {
#ifdef __SYCL_DEVICE_ONLY__
  (void)lane;
  int2_t c = {x, y};
  return __builtin_IB_subgroup_block_read_flat_transpose_u32_k8(
      (long long)base, wbytes - 1, h - 1, pitch - 1, c);
#else
  u32x8 r;
  const uint8_t* p = (const uint8_t*)base;
  for (int i = 0; i < 8; ++i) {
    const int xx = x + i, yy = y + lane;
    uint32_t v = 0;
    if (xx * 4 < wbytes && yy < h)
      v = *(const uint32_t*)(p + (size_t)yy * pitch + (size_t)xx * 4);
    r[i] = v;
  }
  return r;
#endif
}

// weight-stream variant: optional LSC cache-control (Q4M_GI_WCACHE = LSC_LDCC value)
static inline u32x8 ld2d_t8_w(const void* base, int wbytes, int h, int pitch,
                              int x, int y, int lane) {
#if Q4M_GI_WCACHE && defined(__SYCL_DEVICE_ONLY__)
  (void)lane;
  int2_t c = {x, y};
  return __builtin_IB_subgroup_block_read_cacheopts_transpose_u32_k8(
      (long long)base, wbytes - 1, h - 1, pitch - 1, c, Q4M_GI_WCACHE);
#else
  return ld2d_t8(base, wbytes, h, pitch, x, y, lane);
#endif
}

static inline u32x2 sg_read2(const uint32_t* p, int lane) {
#ifdef __SYCL_DEVICE_ONLY__
  (void)lane;
  return __spirv_SubgroupBlockReadINTEL<u32x2>(
      (const __attribute__((opencl_global)) uint32_t*)p);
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

// one Q8_0 block: 32 int8 (this lane's row) . 32 lane-uniform x
static inline float block_dot(const u32x8& wv, const u32x2& xr,
                              const sycl::sub_group& sg) {
#if Q4M_GI_CONV == 0
  const i8x32 q = __builtin_bit_cast(i8x32, wv);
#endif
  float p[Q4M_GI_NPCHAIN];
#pragma unroll
  for (int c = 0; c < Q4M_GI_NPCHAIN; ++c) p[c] = 0.f;
#pragma unroll
  for (int k = 0; k < 32; ++k) {
    const float xk = sycl::bit_cast<float>(
        sycl::select_from_group(sg, (uint32_t)xr[k >> 4], (size_t)(k & 15)));
#if Q4M_GI_CONV == 0
    const float qf = (float)q[k];
#elif Q4M_GI_CONV == 1
    const float qf = (float)(int8_t)(uint8_t)(wv[k >> 2] >> (8 * (k & 3)));
#else
    // sign-extend via shift pair on int32 (no byte regions)
    const float qf = (float)(((int32_t)(wv[k >> 2] << (24 - 8 * (k & 3)))) >> 24);
#endif
    p[k % Q4M_GI_NPCHAIN] = sycl::fma(qf, xk, p[k % Q4M_GI_NPCHAIN]);
  }
#if Q4M_GI_NPCHAIN == 4
  return (p[0] + p[1]) + (p[2] + p[3]);
#elif Q4M_GI_NPCHAIN == 2
  return p[0] + p[1];
#else
  return p[0];
#endif
}

}  // namespace q4m_gdn_inproj_n5


namespace {

template <int M>
void q4m_gdn_inproj_launch(
    sycl::queue& q, const float* x,
    const sycl::half* qkv_sc, const int8_t* qkv_va,
    const sycl::half* a_sc, const int8_t* a_va,
    const sycl::half* b_sc, const int8_t* b_va,
    const sycl::half* g_sc, const int8_t* g_va,
    float* qkv, float* alpha, float* beta, float* gate) {
  using namespace q4m_gdn_inproj_n5;
  constexpr int n_wg = N_TILES / TPW;
  constexpr int wg_size = TPW * Q4M_GI_KS * SG;
  q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>((size_t)n_wg * wg_size),
                        sycl::range<1>(wg_size)),
      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
#if Q4M_GI_KS > 1
        auto& part = *sycl::ext::oneapi::group_local_memory_for_overwrite<
            float[M * Q4M_GI_KS * TPW * SG]>(it.get_group());
#endif
        sycl::sub_group sg = it.get_sub_group();
        const int lane = (int)sg.get_local_linear_id();
        const int sgl = (int)sg.get_group_linear_id();
        const int ks = sgl % Q4M_GI_KS;
        const int t = sgl / Q4M_GI_KS;
        const int g0 = ((int)it.get_group_linear_id() * TPW + t) * SG;

        // sub-group-uniform stage select
        const sycl::half* sc;
        const int8_t* va;
        float* out;
        int base, nrows;
        if (g0 < OFF_B) { sc = a_sc; va = a_va; out = alpha; base = 0; nrows = N_A; }
        else if (g0 < OFF_G) { sc = b_sc; va = b_va; out = beta; base = OFF_B; nrows = N_B; }
        else if (g0 < OFF_Q) { sc = g_sc; va = g_va; out = gate; base = OFF_G; nrows = N_G; }
        else { sc = qkv_sc; va = qkv_va; out = qkv; base = OFF_Q; nrows = N_Q; }
        const int row0 = g0 - base;

        // block index of message m (compile-time pattern, runtime ks)
        auto blk_of = [&](int m) {
          const int bi = m * MB;               // block ordinal inside this SG
          const int ci = bi / CB, j = bi % CB;
          return (ks + ci * Q4M_GI_KS) * CB + j;
        };

        // scales: transposed loads at x = ks*CB/2 + 8*s; the scale dword of
        // (chunk ci, block j) sits at constant offset ci*Q4M_GI_KS*CB/2 + j/2 from
        // ks*CB/2 -> message (off >> 3), element (off & 7). Only the messages
        // some block uses are issued (compile-time mask SMASK).
        u32x8 sv[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          if ((SMASK >> s) & 1)
            sv[s] = ld2d_t8(sc, NB * 2, nrows, NB * 2, (ks * CB) / 2 + 8 * s,
                            row0, lane);
          else
            sv[s] = u32x8(0u);
        }

        // weight wave
        u32x8 w[NB_SG];
#pragma unroll
        for (int m = 0; m < WD; ++m) {
#pragma unroll
          for (int u = 0; u < MB; ++u)
            w[m * MB + u] = ld2d_t8_w(va, K, nrows, K, (blk_of(m) + u) * 8, row0, lane);
        }

        float acc[M];
#pragma unroll
        for (int r = 0; r < M; ++r) acc[r] = 0.f;
#pragma unroll
        for (int m = 0; m < NMSG; ++m) {
          if (m + WD < NMSG) {
#pragma unroll
            for (int u = 0; u < MB; ++u)
              w[(m + WD) * MB + u] =
                  ld2d_t8_w(va, K, nrows, K, (blk_of(m + WD) + u) * 8, row0, lane);
          }
#pragma unroll
          for (int u = 0; u < MB; ++u) {
            const int bi = m * MB + u;
            const int ci = bi / CB, j = bi % CB;
            const int b = blk_of(m) + u;
            const int off = ci * ((Q4M_GI_KS * CB) / 2) + (j >> 1);
            const int hsh = (CB == 1) ? (ks & 1) * 16 : (j & 1) * 16;
            const float s = half_of(sv[off >> 3][off & 7], hsh);
#pragma unroll
            for (int r = 0; r < M; ++r) {
              const u32x2 xr = sg_read2(reinterpret_cast<const uint32_t*>(x) + r * K + QK * b, lane);
              const float p = block_dot(w[bi], xr, sg);
              acc[r] = sycl::fma(s, p, acc[r]);
            }
          }
        }

#if Q4M_GI_KS > 1
#pragma unroll
        for (int r = 0; r < M; ++r) part[((r * Q4M_GI_KS + ks) * TPW + t) * SG + lane] = acc[r];
        sycl::group_barrier(it.get_group());
        if (ks == 0) {
#pragma unroll
          for (int r = 0; r < M; ++r) {
            float tot = acc[r];
#pragma unroll
            for (int s = 1; s < Q4M_GI_KS; ++s) tot += part[((r * Q4M_GI_KS + s) * TPW + t) * SG + lane];
            out[(size_t)r * nrows + row0 + lane] = tot;
          }
        }
#else
#pragma unroll
        for (int r = 0; r < M; ++r) out[(size_t)r * nrows + row0 + lane] = acc[r];
#endif
      });
}

} // namespace

extern "C" LAIATH_API
int laiath_qwen4moe_gdn_inproj_decode(
    const float* x,
    const uint16_t* qkv_sc, const int8_t* qkv_va,
    const uint16_t* alpha_sc, const int8_t* alpha_va,
    const uint16_t* beta_sc, const int8_t* beta_va,
    const uint16_t* gate_sc, const int8_t* gate_va,
    float* qkv, float* alpha, float* beta, float* gate,
    int n_qkv, int n_ab, int n_gate, int k, int m)
{
    using namespace q4m_gdn_inproj_n5;
    if (!x || !qkv_sc || !qkv_va || !alpha_sc || !alpha_va || !beta_sc || !beta_va
        || !gate_sc || !gate_va || !qkv || !alpha || !beta || !gate) return -4;
    // alpha and beta share one row count (n_ab); a single comparison covers both.
    static_assert(N_A == N_B, "alpha and beta projections must have the same row count");
    if (n_qkv != N_Q || n_ab != N_A || n_gate != N_G || k != K) return -4;
    if (m < 1 || m > Q4M_GI_MAX_M) return -4;
    const uintptr_t surf = (uintptr_t)qkv_sc | (uintptr_t)qkv_va | (uintptr_t)alpha_sc
        | (uintptr_t)alpha_va | (uintptr_t)beta_sc | (uintptr_t)beta_va
        | (uintptr_t)gate_sc | (uintptr_t)gate_va;
    if (surf & 63) return -4;
    if (((uintptr_t)x & 15) || ((uintptr_t)qkv & 3) || ((uintptr_t)alpha & 3)
        || ((uintptr_t)beta & 3) || ((uintptr_t)gate & 3)) return -4;
    try {
        sycl::queue& q = get_queue();
        auto launch = [&](auto Mc) {
            q4m_gdn_inproj_launch<decltype(Mc)::value>(q, x,
                reinterpret_cast<const sycl::half*>(qkv_sc), qkv_va,
                reinterpret_cast<const sycl::half*>(alpha_sc), alpha_va,
                reinterpret_cast<const sycl::half*>(beta_sc), beta_va,
                reinterpret_cast<const sycl::half*>(gate_sc), gate_va,
                qkv, alpha, beta, gate);
        };
        switch (m) {
            case 1: launch(std::integral_constant<int, 1>{}); break;
            case 2: launch(std::integral_constant<int, 2>{}); break;
            case 3: launch(std::integral_constant<int, 3>{}); break;
            case 4: launch(std::integral_constant<int, 4>{}); break;
            default: launch(std::integral_constant<int, 5>{}); break;
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] qwen4moe gdn_inproj decode error: %s\n", e.what()); return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] qwen4moe gdn_inproj decode error: %s\n", e.what()); return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] qwen4moe gdn_inproj decode unknown foreign exception\n"); return -3;
    }
}
