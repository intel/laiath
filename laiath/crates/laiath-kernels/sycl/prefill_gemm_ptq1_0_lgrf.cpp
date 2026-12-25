// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// PTQ1_0 (ggml type 143) prefill GEMM entry, doubleGRF LGRF satellite (laiath_kernels_lgrf.dll).
//   Y[M,N] (f32, row-major) = X[M,K] (f32, row-major) x W[N,K]^T, W = 28-B/128-elem PTQ1_0 blocks
//   [N][K/128][28] read in place (no repack, no persistent copy).
//
// Source: kernel_optimizer run laiath_ptq1_0_gemm_5120x17408_s1perf_prefill_r2, node 7 (measured
// in doubleGRF, the reason this lives in the LGRF DLL). ULT M=2517 N=5120 K=17408 (FFN down):
// 17.10 ms vs 23.18 ms for the main-DLL oneDNN chain (1.356x), default tolerance gate pass,
// run-to-run bit-identical.
//
// Dispatch (per call):
//   fused path   : long-K / small-N shapes (K >= 16384 && K > N; the node-7 auto rule) with
//                  N % 16 == 0, (K/128) % 4 == 0 (16-B weight-row pitch for the 2D block load),
//                  64-B aligned `packed` / `output`, 16-B aligned `input`.
//                  (1) ESIMD f32->bf16 stage of X into the shared pgq staging arena (main DLL,
//                      laiath_pgq_staging_scratch; M*K*2 bytes, below the oneDNN path's own need),
//                  (2) one fused kernel: WG 256(M) x 256(N), 32 threads, thread tile 32x64,
//                      weights decoded in registers into a double-buffered VNNI bf16 SLM tile per
//                      128-wide K block, bf16 DPAS, f32 accumulate, fixed K order (deterministic).
//   short-K path : K < 16384 && K < N (FFN gate/up n=17408 k=5120 and the other K=5120 N>K
//                  projections), same tile / alignment rules, same X stage, then sk::pt_fused_gemm
//                  (kernel_optimizer run laiath_ptq1_0_gemm_17408x5120_s1perf_prefill_r4, node 3):
//                  persistent 12-WG grid stride over the same 256x256 tiles with a continuous
//                  cross-tile weight-block stream and two named split barriers instead of the
//                  per-block barrier(). ULT N=17408 K=5120 M=4096: 22.02 ms vs 28.80 ms (1.308x).
//                  Also taken by the out proj N=5120 K=6144 (K > N; run
//                  laiath_ptq1_0_gemm_5120x6144_s1perf_prefill_r6, node 1): ULT M=4096 8.58 ms vs
//                  11.60 ms oneDNN chain (1.35x). Other K > N shapes (e.g. N=1024 K=5120) stay on oneDNN.
//   otherwise    : laiath_esimd_gemm_ptq1_0_onednn (main DLL; the previous body of this symbol:
//                  ESIMD s8 unpack + bf16 stage + deterministic oneDNN bf16 x s8 matmul).
//   LAIATH_PTQ1_0_GEMM_FUSED=0 forces the oneDNN path for every shape.
// Return: 0 ok; -1 bad shape (output untouched); -4 SYCL exception; others from the oneDNN path.

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <atomic>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>

extern "C" __declspec(dllimport) void* laiath_get_active_queue_ptr(void);
extern "C" __declspec(dllimport) uint8_t* laiath_pgq_staging_scratch(size_t need);
extern "C" __declspec(dllimport) uint64_t laiath_pgq_staging_generation(void);
extern "C" __declspec(dllimport) int laiath_esimd_gemm_ptq1_0_onednn(
    const uint8_t* packed, const float* input_f32, float* output_f32, int M, int N, int K);

#if defined(_WIN32)
  #define LAIATH_LGRF_API __declspec(dllexport)
#else
  #define LAIATH_LGRF_API __attribute__((visibility("default")))
#endif

namespace {

namespace esimd_ns = sycl::ext::intel::esimd;
namespace xesimd = sycl::ext::intel::experimental::esimd;
namespace xmx_ns = sycl::ext::intel::esimd::xmx;
using namespace esimd_ns;
using fp16 = sycl::half;
using bf16 = sycl::ext::oneapi::bfloat16;

constexpr int FU_TM = 4;      // DPAS M tiles (8 rows each) per thread
constexpr int FU_TN = 4;      // DPAS N tiles (16 cols each) per thread
constexpr int FU_NBUF = 2;    // SLM weight-tile buffers
constexpr int FU_SLM_WORDS_PER_BUF = 16 * 1024;           // 16 ntiles * 1024 words
constexpr uint32_t FU_SLM_BYTES = FU_NBUF * FU_SLM_WORDS_PER_BUF * 4;
constexpr int XS_R = 4;       // X staging: 128-float units per thread
constexpr int XS_WG = 32;     // X staging: work-group size

// ---- X f32 -> bf16 staging (fat thread, XS_R x 128 floats) ------------------
void stage_x_bf16(sycl::queue& q, const float* x, uint16_t* o, int M, int K) {
  const size_t total = (size_t)M * K / 128;   // 128-float units
  const size_t nthr = (total + XS_R - 1) / XS_R;
  const size_t global = ((nthr + XS_WG - 1) / XS_WG) * XS_WG;
  q.submit([&](sycl::handler& h) {
    h.parallel_for(sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(XS_WG)),
        [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
      const size_t tid = it.get_global_id(0);
      const size_t u0 = tid * XS_R;
      if (u0 >= total) return;
      if (u0 + XS_R <= total) {
        simd<float, 128 * XS_R> v;
        #pragma unroll
        for (int r = 0; r < XS_R; ++r) v.template select<128, 1>(128 * r) = block_load<float, 128>(x + (u0 + r) * 128);
        simd<bf16, 128 * XS_R> b = v;
        simd<uint16_t, 128 * XS_R> bu = b.template bit_cast_view<uint16_t>();
        #pragma unroll
        for (int r = 0; r < XS_R; ++r) block_store<uint16_t, 128>(o + (u0 + r) * 128, bu.template select<128, 1>(128 * r));
      } else {
        for (size_t u = u0; u < total; ++u) {
          simd<float, 128> v = block_load<float, 128>(x + u * 128);
          simd<bf16, 128> b = v;
          block_store<bf16, 128>((bf16*)o + u * 128, b);
        }
      }
    });
  });
}

// ---- fused decode + bf16 DPAS GEMM -----------------------------------------
template <int C>
inline simd<uint16_t, C> trit_bits(simd<uint16_t, C> bytes, uint16_t p, simd<uint16_t, C> dbc, simd<uint16_t, C> nbc) {
  simd<uint16_t, C> qv = (bytes * p) & (uint16_t)0xFF;
  simd<uint16_t, C> t3 = qv * (uint16_t)3;
  simd<uint16_t, C> o = 0;
  o.merge(dbc, t3 >= (uint16_t)512);
  o.merge(nbc, t3 < (uint16_t)256);
  return o;
}

struct DecRegs { simd<uint32_t, 16> g[7]; };

inline void dec_load2d(DecRegs& r, xesimd::config_2d_mem_access<uint32_t, 8, 16, 1>& pw, uint32_t blk) {
  pw.set_x(blk * 7u);
  simd<uint32_t, 128> t = xesimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false,
      xesimd::cache_hint::cached, xesimd::cache_hint::cached>(pw);
  #pragma unroll
  for (int j = 0; j < 7; ++j) r.g[j] = t.template select<16, 1>(j * 16);
}

inline simd<uint16_t, 16> dec_scale_bits(DecRegs& r) {
  simd<uint16_t, 16> dbits = r.g[6].template bit_cast_view<uint16_t>().template select<16, 2>(1);
  simd<fp16, 16> dh = dbits.template bit_cast_view<fp16>();
  simd<float, 16> df = dh;
  simd<bf16, 16> dbf = df;
  return dbf.template bit_cast_view<uint16_t>();
}

// plane A step s: elements 16*s + q (q 0..15) -> kpair words s*8 .. s*8+7
inline void dec_A(DecRegs& r, int s, simd<uint16_t, 16> db, uint32_t slm_byte_base) {
  simd<uint32_t, 64> a4;
  #pragma unroll
  for (int i = 0; i < 4; ++i) a4.template select<16, 1>(i * 16) = r.g[i];
  auto bytes = a4.template bit_cast_view<uint8_t>();
  simd<uint16_t, 256> a16;
  #pragma unroll
  for (int q = 0; q < 16; ++q) a16.template select<16, 1>(q * 16) = bytes.template select<16, 4>((q / 4) * 64 + (q % 4));
  simd<uint16_t, 16> nb = db ^ (uint16_t)0x8000;
  uint16_t p = (s == 0) ? 1 : (s == 1) ? 3 : (s == 2) ? 9 : (s == 3) ? 27 : 81;
  simd<uint16_t, 256> o = trit_bits<256>(a16, p, db.template replicate<16>(), nb.template replicate<16>());
  auto o2 = o.template bit_cast_view<uint16_t, 8, 32>();
  simd<uint16_t, 128> lo = o2.template select<8, 1, 16, 1>(0, 0);
  simd<uint16_t, 128> hi = o2.template select<8, 1, 16, 1>(0, 16);
  simd<uint16_t, 256> w16;
  w16.template select<128, 2>(0) = lo;
  w16.template select<128, 2>(1) = hi;
  slm_block_store<uint32_t, 128>(slm_byte_base + (uint32_t)(s * 128 * 4), simd<uint32_t, 128>(w16.template bit_cast_view<uint32_t>()));
}

// plane B step s: elements 80 + 8*s + q (q 0..7) -> kpair words 40+4s .. 43+4s
inline void dec_B(DecRegs& r, int s, simd<uint16_t, 16> db, uint32_t slm_byte_base) {
  simd<uint32_t, 32> b4;
  b4.template select<16, 1>(0) = r.g[4];
  b4.template select<16, 1>(16) = r.g[5];
  auto bytes = b4.template bit_cast_view<uint8_t>();
  simd<uint16_t, 128> b16;
  #pragma unroll
  for (int q = 0; q < 8; ++q) b16.template select<16, 1>(q * 16) = bytes.template select<16, 4>((q / 4) * 64 + (q % 4));
  simd<uint16_t, 16> nb = db ^ (uint16_t)0x8000;
  uint16_t p = (s == 0) ? 1 : (s == 1) ? 3 : (s == 2) ? 9 : (s == 3) ? 27 : 81;
  simd<uint16_t, 128> o = trit_bits<128>(b16, p, db.template replicate<8>(), nb.template replicate<8>());
  auto o2 = o.template bit_cast_view<uint16_t, 4, 32>();
  simd<uint16_t, 64> lo = o2.template select<4, 1, 16, 1>(0, 0);
  simd<uint16_t, 64> hi = o2.template select<4, 1, 16, 1>(0, 16);
  simd<uint16_t, 128> w16;
  w16.template select<64, 2>(0) = lo;
  w16.template select<64, 2>(1) = hi;
  slm_block_store<uint32_t, 64>(slm_byte_base + (uint32_t)((40 + 4 * s) * 16 * 4), simd<uint32_t, 64>(w16.template bit_cast_view<uint32_t>()));
}

// plane H: elements 120 + 2*s + q (q 0..1) -> kpair word 60+s
inline void dec_H(DecRegs& r, simd<uint16_t, 16> db, uint32_t slm_byte_base) {
  auto g6b = r.g[6].template bit_cast_view<uint8_t>();
  simd<uint16_t, 32> h16;
  h16.template select<16, 1>(0) = g6b.template select<16, 4>(0);
  h16.template select<16, 1>(16) = g6b.template select<16, 4>(1);
  simd<uint16_t, 16> nb = db ^ (uint16_t)0x8000;
  simd<uint16_t, 128> w16;
  #pragma unroll
  for (int s = 0; s < 4; ++s) {
    uint16_t p = (s == 0) ? 1 : (s == 1) ? 3 : (s == 2) ? 9 : 27;
    simd<uint16_t, 32> o = trit_bits<32>(h16, p, db.template replicate<2>(), nb.template replicate<2>());
    w16.template select<16, 2>(s * 32) = o.template select<16, 1>(0);
    w16.template select<16, 2>(s * 32 + 1) = o.template select<16, 1>(16);
  }
  slm_block_store<uint32_t, 64>(slm_byte_base + (uint32_t)(60 * 16 * 4), simd<uint32_t, 64>(w16.template bit_cast_view<uint32_t>()));
}

// piece p (0..7) of this thread's decode share. half h: 0 -> A0..A4 ; 1 -> H B0..B4
inline void dec_piece(DecRegs& r, simd<uint16_t, 16> db, int h, int p, uint32_t slm_byte_base) {
  if (h == 0) {
    if (p < 5) dec_A(r, p, db, slm_byte_base);
  } else {
    if (p == 0) dec_H(r, db, slm_byte_base);
    else if (p < 6) dec_B(r, p - 1, db, slm_byte_base);
  }
}

void fused_gemm(sycl::queue& q, const uint8_t* packed, const bf16* x, float* out, int M, int N, int K) {
  const int nwg_n = (N + 255) / 256;
  const int nwg_m = (M + 255) / 256;
  const size_t nwg = (size_t)nwg_n * nwg_m;
  const int nk = K / 128;
  q.submit([&](sycl::handler& h) {
    h.parallel_for(sycl::nd_range<1>(sycl::range<1>(nwg * 32), sycl::range<1>(32)),
        [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
      slm_init<FU_SLM_BYTES>();
      const int wg = (int)it.get_group(0);
      const int lid = (int)it.get_local_id(0);
      const int n_tile = wg % nwg_n;
      const int m_tile = wg / nwg_n;
      const int n0 = n_tile * 256;
      constexpr int NTHR_N = 16 / FU_TN;
      const int m_start = m_tile * 256 + (lid / NTHR_N) * (8 * FU_TM);
      const int tn = lid % NTHR_N;
      const int n_start = n0 + tn * (16 * FU_TN);
      // ---- decode role
      const int dnt = lid >> 1;     // ntile 0..15 decoded by this thread
      const int dh = lid & 1;
      const int bpr = K / 128;
      const uint32_t dst_ntile_byte = (uint32_t)(dnt * 1024 * 4);

      DecRegs dr;
      xesimd::config_2d_mem_access<uint32_t, 8, 16, 1> payW((uint32_t*)packed, (uint32_t)(bpr * 28 - 1), (uint32_t)(N - 1), (uint32_t)(bpr * 28 - 1), 0u, (uint32_t)(n0 + dnt * 16));
      // prologue: decode block 0 into buf 0
      dec_load2d(dr, payW, 0u);
      {
        simd<uint16_t, 16> db = dec_scale_bits(dr);
        #pragma unroll
        for (int p = 0; p < 8; ++p) dec_piece(dr, db, dh, p, dst_ntile_byte);
      }
      barrier();

      const uint32_t surfWX = (uint32_t)K * 2u - 1u;
      const uint32_t surfHX = (uint32_t)M - 1u;
      const uint32_t surfWC = (uint32_t)N * 4u - 1u;
      xesimd::config_2d_mem_access<bf16, 16, 8, 2> payX2(x, surfWX, surfHX, surfWX, 0u, 0u);
      simd<bf16, 256> at2[FU_TM];
      simd<float, 128> acc[FU_TM][FU_TN];
      #pragma unroll
      for (int m = 0; m < FU_TM; ++m)
        #pragma unroll
        for (int n = 0; n < FU_TN; ++n) acc[m][n] = 0.0f;

      for (int blk = 0; blk < nk; ++blk) {
        const uint32_t cur_byte = (uint32_t)((blk & (FU_NBUF - 1)) * FU_SLM_WORDS_PER_BUF * 4);
        const uint32_t nxt_byte = (uint32_t)(((blk + 1) & (FU_NBUF - 1)) * FU_SLM_WORDS_PER_BUF * 4);
        const bool has_next = (blk + 1) < nk;
        if (has_next) dec_load2d(dr, payW, (uint32_t)(blk + 1));
        simd<uint16_t, 16> db;
        if (has_next) db = dec_scale_bits(dr);
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
          if ((ks & 1) == 0) {
            payX2.set_x((uint32_t)(blk * 128 + ks * 16));
            #pragma unroll
            for (int m = 0; m < FU_TM; ++m) {
              payX2.set_y((uint32_t)(m_start + m * 8));
              at2[m] = xesimd::lsc_load_2d<bf16, 16, 8, 2, false, false,
                  xesimd::cache_hint::cached, xesimd::cache_hint::cached>(payX2);
            }
          }
          simd<bf16, 128> at[FU_TM];
          #pragma unroll
          for (int m = 0; m < FU_TM; ++m) at[m] = at2[m].template select<128, 1>((ks & 1) * 128);
          #pragma unroll
          for (int n = 0; n < FU_TN; ++n) {
            simd<uint32_t, 128> bw = slm_block_load<uint32_t, 128>(cur_byte + (uint32_t)(((tn * FU_TN + n) * 1024 + ks * 128) * 4));
            simd<bf16, 256> bt = bw.template bit_cast_view<bf16>();
            #pragma unroll
            for (int m = 0; m < FU_TM; ++m)
              acc[m][n] = xmx_ns::dpas<8, 8, float, float, bf16, bf16>(acc[m][n], bt, at[m]);
          }
          if (has_next) dec_piece(dr, db, dh, ks, nxt_byte + dst_ntile_byte);
        }
        barrier();
      }
      #pragma unroll
      for (int m = 0; m < FU_TM; ++m)
        #pragma unroll
        for (int n = 0; n < FU_TN; ++n)
          xesimd::lsc_store_2d<float, 16, 8, xesimd::cache_hint::write_back, xesimd::cache_hint::write_back>(
              out, surfWC, surfHX, surfWC, (uint32_t)(n_start + n * 16), (uint32_t)(m_start + m * 8), acc[m][n]);
    });
  });
}

// ---- short-K / large-N path: persistent fused decode + bf16 DPAS GEMM ------
// Source: kernel_optimizer run laiath_ptq1_0_gemm_17408x5120_s1perf_prefill_r4, node 3 (doubleGRF).
// SK_NPWG resident WGs (one per Xe core on Xe3-PTL 12XE) grid-stride a static tile order
// (M-major, N serpentine per M row); the weight block stream is continuous across tiles (the
// last K block of tile t decodes block 0 of tile t+G). The per-K-block barrier() is split into
// two named barriers: id 0 = R (RAW: next block's weights decoded), id 1 = W (WAR: every thread
// finished reading the buffer being overwritten). Same tile/SLM layout, fixed K order
// (deterministic). Trit decode uses one wrapping u16 multiply (R = (P*3^s mod 256) << 8).
namespace sk {

constexpr int SK_NPWG = 12;
constexpr int SK_DEC_KS0 = 1;   // first ks step that carries next-block decode pieces
constexpr int SK_PPK = 2;       // decode pieces per ks step

template <int C>
inline simd<uint16_t, C> sk_trit_bits(simd<uint16_t, C> bytes, uint16_t p256, simd<uint16_t, C> dbc, simd<uint16_t, C> nbc) {
  simd<uint16_t, C> R = bytes * p256;
  simd<uint16_t, C> o = 0;
  o.merge(dbc, R >= (uint16_t)43776);
  o.merge(nbc, R < (uint16_t)22016);
  return o;
}

inline void sk_dec_A(DecRegs& r, int s, simd<uint16_t, 16> db, uint32_t slm_byte_base) {
  simd<uint32_t, 64> a4;
  #pragma unroll
  for (int i = 0; i < 4; ++i) a4.template select<16, 1>(i * 16) = r.g[i];
  auto bytes = a4.template bit_cast_view<uint8_t>();
  simd<uint16_t, 256> a16;
  #pragma unroll
  for (int q = 0; q < 16; ++q) a16.template select<16, 1>(q * 16) = bytes.template select<16, 4>((q / 4) * 64 + (q % 4));
  simd<uint16_t, 16> nb = db ^ (uint16_t)0x8000;
  uint16_t p = (s == 0) ? 256 : (s == 1) ? 768 : (s == 2) ? 2304 : (s == 3) ? 6912 : 20736;
  simd<uint16_t, 256> o = sk_trit_bits<256>(a16, p, db.template replicate<16>(), nb.template replicate<16>());
  auto o2 = o.template bit_cast_view<uint16_t, 8, 32>();
  simd<uint16_t, 128> lo = o2.template select<8, 1, 16, 1>(0, 0);
  simd<uint16_t, 128> hi = o2.template select<8, 1, 16, 1>(0, 16);
  simd<uint16_t, 256> w16;
  w16.template select<128, 2>(0) = lo;
  w16.template select<128, 2>(1) = hi;
  slm_block_store<uint32_t, 128>(slm_byte_base + (uint32_t)(s * 128 * 4), simd<uint32_t, 128>(w16.template bit_cast_view<uint32_t>()));
}

inline void sk_dec_B(DecRegs& r, int s, simd<uint16_t, 16> db, uint32_t slm_byte_base) {
  simd<uint32_t, 32> b4;
  b4.template select<16, 1>(0) = r.g[4];
  b4.template select<16, 1>(16) = r.g[5];
  auto bytes = b4.template bit_cast_view<uint8_t>();
  simd<uint16_t, 128> b16;
  #pragma unroll
  for (int q = 0; q < 8; ++q) b16.template select<16, 1>(q * 16) = bytes.template select<16, 4>((q / 4) * 64 + (q % 4));
  simd<uint16_t, 16> nb = db ^ (uint16_t)0x8000;
  uint16_t p = (s == 0) ? 256 : (s == 1) ? 768 : (s == 2) ? 2304 : (s == 3) ? 6912 : 20736;
  simd<uint16_t, 128> o = sk_trit_bits<128>(b16, p, db.template replicate<8>(), nb.template replicate<8>());
  auto o2 = o.template bit_cast_view<uint16_t, 4, 32>();
  simd<uint16_t, 64> lo = o2.template select<4, 1, 16, 1>(0, 0);
  simd<uint16_t, 64> hi = o2.template select<4, 1, 16, 1>(0, 16);
  simd<uint16_t, 128> w16;
  w16.template select<64, 2>(0) = lo;
  w16.template select<64, 2>(1) = hi;
  slm_block_store<uint32_t, 64>(slm_byte_base + (uint32_t)((40 + 4 * s) * 16 * 4), simd<uint32_t, 64>(w16.template bit_cast_view<uint32_t>()));
}

inline void sk_dec_H(DecRegs& r, simd<uint16_t, 16> db, uint32_t slm_byte_base) {
  auto g6b = r.g[6].template bit_cast_view<uint8_t>();
  simd<uint16_t, 32> h16;
  h16.template select<16, 1>(0) = g6b.template select<16, 4>(0);
  h16.template select<16, 1>(16) = g6b.template select<16, 4>(1);
  simd<uint16_t, 16> nb = db ^ (uint16_t)0x8000;
  simd<uint16_t, 128> w16;
  #pragma unroll
  for (int s = 0; s < 4; ++s) {
    uint16_t p = (s == 0) ? 256 : (s == 1) ? 768 : (s == 2) ? 2304 : 6912;
    simd<uint16_t, 32> o = sk_trit_bits<32>(h16, p, db.template replicate<2>(), nb.template replicate<2>());
    w16.template select<16, 2>(s * 32) = o.template select<16, 1>(0);
    w16.template select<16, 2>(s * 32 + 1) = o.template select<16, 1>(16);
  }
  slm_block_store<uint32_t, 64>(slm_byte_base + (uint32_t)(60 * 16 * 4), simd<uint32_t, 64>(w16.template bit_cast_view<uint32_t>()));
}

// piece p (0..7) of this thread's decode share. half 0 -> A0..A3 ; half 1 -> A4, B0..B4, H
inline void sk_dec_piece(DecRegs& r, simd<uint16_t, 16> db, int h, int p, uint32_t slm_byte_base) {
  if (h == 0) {
    if (p < 4) sk_dec_A(r, p, db, slm_byte_base);
  } else {
    if (p == 0) sk_dec_A(r, 4, db, slm_byte_base);
    else if (p < 6) sk_dec_B(r, p - 1, db, slm_byte_base);
    else if (p == 6) sk_dec_H(r, db, slm_byte_base);
  }
}

inline void nb_signal(int id) { __esimd_nbarrier_arrive((uint8_t)id, 0, 32, 32); }
inline void nb_wait(int id) { __esimd_nbarrier(0, (uint8_t)id, 32); }
inline int tile_n(int tt, int nwg_n) { int r = tt % nwg_n; return ((tt / nwg_n) & 1) ? (nwg_n - 1 - r) : r; }

void pt_fused_gemm(sycl::queue& q, const uint8_t* packed, const bf16* x, float* out, int M, int N, int K) {
  const int nwg_n = (N + 255) / 256;
  const int nwg_m = (M + 255) / 256;
  const int ntiles = nwg_n * nwg_m;
  const int G = ntiles < SK_NPWG ? ntiles : SK_NPWG;
  const int nk = K / 128;
  q.submit([&](sycl::handler& h) {
    h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t)G * 32), sycl::range<1>(32)),
        [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
      slm_init<FU_SLM_BYTES>();
      __esimd_nbarrier_init(2);
      const int wg = (int)it.get_group(0);
      const int lid = (int)it.get_local_id(0);
      constexpr int NTHR_N = 16 / FU_TN;
      const int tn = lid % NTHR_N;
      const int dnt = lid >> 1;     // ntile 0..15 decoded by this thread
      const int dh = lid & 1;
      const int bpr = K / 128;
      const uint32_t dst_ntile_byte = (uint32_t)(dnt * 1024 * 4);

      DecRegs dr;
      int t = wg;
      int n0 = tile_n(t, nwg_n) * 256;
      xesimd::config_2d_mem_access<uint32_t, 8, 16, 1> payW((uint32_t*)packed, (uint32_t)(bpr * 28 - 1), (uint32_t)(N - 1), (uint32_t)(bpr * 28 - 1), 0u, (uint32_t)(n0 + dnt * 16));
      // prologue (once per WG): decode block 0 of the first tile into buf 0
      dec_load2d(dr, payW, 0u);
      {
        simd<uint16_t, 16> db = dec_scale_bits(dr);
        #pragma unroll
        for (int p = 0; p < 8; ++p) sk_dec_piece(dr, db, dh, p, dst_ntile_byte);
      }
      esimd_ns::fence<esimd_ns::fence_mask::local_barrier>();
      nb_signal(0);
      nb_wait(0);     // the one full rendezvous of R (block 0 weights decoded)

      const uint32_t surfWX = (uint32_t)K * 2u - 1u;
      const uint32_t surfHX = (uint32_t)M - 1u;
      const uint32_t surfWC = (uint32_t)N * 4u - 1u;
      xesimd::config_2d_mem_access<bf16, 16, 8, 2> payX2(x, surfWX, surfHX, surfWX, 0u, 0u);
      simd<bf16, 256> at2[2][FU_TM];
      simd<float, 128> acc[FU_TM][FU_TN];
      {  // X prologue: pair 0 of block 0 of the first tile
        payX2.set_x(0u);
        #pragma unroll
        for (int m = 0; m < FU_TM; ++m) {
          payX2.set_y((uint32_t)((t / nwg_n) * 256 + (lid / NTHR_N) * (8 * FU_TM) + m * 8));
          at2[0][m] = xesimd::lsc_load_2d<bf16, 16, 8, 2, false, false,
              xesimd::cache_hint::cached, xesimd::cache_hint::cached>(payX2);
        }
      }

      bool first_blk = true;     // global block 0 of this WG (its R wait is the prologue's; no W wait)
      for (; t < ntiles; t += G) {
        const int m_start = (t / nwg_n) * 256 + (lid / NTHR_N) * (8 * FU_TM);
        const int n_start = n0 + tn * (16 * FU_TN);
        const int tnext = t + G;
        const bool has_next_tile = tnext < ntiles;
        const int n0_next = tile_n(tnext, nwg_n) * 256;
        const int m_start_next = ((has_next_tile ? tnext : t) / nwg_n) * 256 + (lid / NTHR_N) * (8 * FU_TM);
        #pragma unroll
        for (int m = 0; m < FU_TM; ++m)
          #pragma unroll
          for (int n = 0; n < FU_TN; ++n) acc[m][n] = 0.0f;

        for (int blk = 0; blk < nk; ++blk) {
          const uint32_t cur_byte = (uint32_t)((blk & (FU_NBUF - 1)) * FU_SLM_WORDS_PER_BUF * 4);
          const uint32_t nxt_byte = (uint32_t)(((blk + 1) & (FU_NBUF - 1)) * FU_SLM_WORDS_PER_BUF * 4);
          const bool last = (blk + 1) == nk;
          const bool has_next = !last || has_next_tile;
          if (has_next) {
            if (last) payW.set_y((uint32_t)(n0_next + dnt * 16));
            dec_load2d(dr, payW, last ? 0u : (uint32_t)(blk + 1));
          }
          simd<uint16_t, 16> db;
          if (!first_blk) nb_wait(0);      // R: all threads' decode stores of THIS block are done
          #pragma unroll
          for (int ks = 0; ks < 8; ++ks) {
            if ((ks & 1) == 0) {
              // prefetch the next K pair (or next block / next tile pair 0) into the other buffer
              const int kp = ks >> 1;
              uint32_t nx, my;
              if (kp < 3) { nx = (uint32_t)(blk * 128 + (kp + 1) * 32); my = (uint32_t)m_start; }
              else { nx = last ? 0u : (uint32_t)((blk + 1) * 128); my = (uint32_t)(last ? m_start_next : m_start); }
              payX2.set_x(nx);
              #pragma unroll
              for (int m = 0; m < FU_TM; ++m) {
                payX2.set_y(my + (uint32_t)(m * 8));
                at2[(kp + 1) & 1][m] = xesimd::lsc_load_2d<bf16, 16, 8, 2, false, false,
                    xesimd::cache_hint::cached, xesimd::cache_hint::cached>(payX2);
              }
            }
            simd<bf16, 128> at[FU_TM];
            #pragma unroll
            for (int m = 0; m < FU_TM; ++m) at[m] = at2[(ks >> 1) & 1][m].template select<128, 1>((ks & 1) * 128);
            #pragma unroll
            for (int n = 0; n < FU_TN; ++n) {
              simd<uint32_t, 128> bw = slm_block_load<uint32_t, 128>(cur_byte + (uint32_t)(((tn * FU_TN + n) * 1024 + ks * 128) * 4));
              simd<bf16, 256> bt = bw.template bit_cast_view<bf16>();
              #pragma unroll
              for (int m = 0; m < FU_TM; ++m)
                acc[m][n] = xmx_ns::dpas<8, 8, float, float, bf16, bf16>(acc[m][n], bt, at[m]);
            }
            if (ks == SK_DEC_KS0) {
              if (!first_blk) nb_wait(1);  // W: every thread finished reading the buffer we now overwrite
              if (has_next) db = dec_scale_bits(dr);
            }
            if (has_next && ks >= SK_DEC_KS0 && ks < SK_DEC_KS0 + (8 + SK_PPK - 1) / SK_PPK) {
              #pragma unroll
              for (int j = 0; j < SK_PPK; ++j) {
                const int p = (ks - SK_DEC_KS0) * SK_PPK + j;
                if (p < 8) sk_dec_piece(dr, db, dh, p, nxt_byte + dst_ntile_byte);
              }
            }
            if (has_next && ks == SK_DEC_KS0 + 7 / SK_PPK) {
              esimd_ns::fence<esimd_ns::fence_mask::local_barrier>();
              nb_signal(0);
            }
          }
          if (has_next) nb_signal(1);    // W: this thread is done reading the current buffer
          first_blk = false;
        }
        #pragma unroll
        for (int m = 0; m < FU_TM; ++m)
          #pragma unroll
          for (int n = 0; n < FU_TN; ++n)
            xesimd::lsc_store_2d<float, 16, 8, xesimd::cache_hint::write_back, xesimd::cache_hint::write_back>(
                out, surfWC, surfHX, surfWC, (uint32_t)(n_start + n * 16), (uint32_t)(m_start + m * 8), acc[m][n]);
        n0 = n0_next;
      }
    });
  });
}

}  // namespace sk

sycl::queue* get_lgrf_queue_ptq1_0_gemm() {
  // Re-fetch the shared queue on every call (laiath_gpu_shutdown()/init() may replace it).
  return static_cast<sycl::queue*>(laiath_get_active_queue_ptr());
}

bool fused_enabled() {
  static const bool en = [] {
    const char* v = std::getenv("LAIATH_PTQ1_0_GEMM_FUSED");
    return !(v && (std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0));
  }();
  return en;
}

// Last bf16 X stage written by this entry into the shared pgq arena. Valid only while
// the arena generation equals `gen` (no other pgq_scratch user or teardown since).
struct XStageRec {
  const float* input = nullptr;
  int M = 0, K = 0;
  uint8_t* xb = nullptr;
  sycl::queue* q = nullptr;
  uint64_t gen = 0;
};
std::mutex g_xrec_mtx;
XStageRec g_xrec;

}  // namespace

// flags bit0 (LAIATH_PTQ1_0_REUSE_X): the caller guarantees input_f32[0..M*K) is unchanged
// since the previous call of this entry. The bf16 X stage is then skipped iff that previous
// call staged the same (input, M, K) on the same queue and the pgq arena generation has not
// moved since (no other arena user ran); otherwise the stage runs as usual. Output is bitwise
// identical either way (same bf16 X, same kernel). flags == 0 is laiath_esimd_gemm_ptq1_0.
extern "C" LAIATH_LGRF_API int laiath_esimd_gemm_ptq1_0_ex(
    const uint8_t* packed, const float* input_f32, float* output_f32,
    int M, int N, int K, int flags)
{
  if (M <= 0 || N <= 0 || K <= 0 || (K % 128) != 0) return -1;
  const int bpr = K / 128;
  const bool tile_ok = (N % 16 == 0) && (bpr % 4 == 0);
  const bool fused_shape = (K >= 16384) && (K > N) && tile_ok;
  // Out proj (N=5120 K=6144: GDN ssm_out + attention attn_output) takes the same
  // persistent short-K kernel (kernel_optimizer r6 node 1); other K>N shapes such as
  // attn_k/attn_v N=1024 K=5120 stay on the oneDNN chain.
  const bool outproj_shape = (N == 5120) && (K == 6144) && tile_ok;
  const bool shortk_shape = (K < 16384) && ((K < N) || outproj_shape) && tile_ok;
  const bool aligned = (((uintptr_t)packed) % 64 == 0) && (((uintptr_t)output_f32) % 64 == 0) &&
                       (((uintptr_t)input_f32) % 16 == 0);
  if ((fused_shape || shortk_shape) && !aligned && fused_enabled()) {
    static std::atomic<bool> warned{false};
    if (!warned.exchange(true)) {
      std::fprintf(stderr,
                   "[laiath] ptq1_0 gemm: fused/short-K shape M=%d N=%d K=%d falls back to oneDNN: "
                   "misaligned pointers (packed %% 64 = %u, output %% 64 = %u, input %% 16 = %u)\n",
                   M, N, K, (unsigned)(((uintptr_t)packed) % 64), (unsigned)(((uintptr_t)output_f32) % 64),
                   (unsigned)(((uintptr_t)input_f32) % 16));
    }
  }
  std::lock_guard<std::mutex> lk(g_xrec_mtx);
  // Snapshot + invalidate: any path below that does not re-stage leaves no record.
  const XStageRec prev = g_xrec;
  g_xrec = XStageRec{};
  sycl::queue* qp = nullptr;
  if ((fused_shape || shortk_shape) && aligned && fused_enabled()) qp = get_lgrf_queue_ptq1_0_gemm();
  if (!qp) return laiath_esimd_gemm_ptq1_0_onednn(packed, input_f32, output_f32, M, N, K);
  const bool reuse = (flags & 1) && prev.xb && prev.input == input_f32 && prev.M == M &&
                     prev.K == K && prev.q == qp && prev.gen == laiath_pgq_staging_generation();
  uint8_t* xb = reuse ? prev.xb : laiath_pgq_staging_scratch((size_t)M * K * sizeof(uint16_t) + 64);
  if (!xb || ((uintptr_t)xb % 64) != 0)
    return laiath_esimd_gemm_ptq1_0_onednn(packed, input_f32, output_f32, M, N, K);
  try {
    if (!reuse) stage_x_bf16(*qp, input_f32, (uint16_t*)xb, M, K);
    if (fused_shape) fused_gemm(*qp, packed, (const bf16*)xb, output_f32, M, N, K);
    else sk::pt_fused_gemm(*qp, packed, (const bf16*)xb, output_f32, M, N, K);
    g_xrec = XStageRec{input_f32, M, K, xb, qp, reuse ? prev.gen : laiath_pgq_staging_generation()};
    return 0;
  } catch (const sycl::exception& e) {
    std::fprintf(stderr, "[LAIATH-LGRF] ptq1_0 gemm kernel error: %s\n", e.what());
    return -4;
  }
}

extern "C" LAIATH_LGRF_API int laiath_esimd_gemm_ptq1_0(
    const uint8_t* packed, const float* input_f32, float* output_f32,
    int M, int N, int K)
{
  return laiath_esimd_gemm_ptq1_0_ex(packed, input_f32, output_f32, M, N, K, 0);
}

// 12-10 S1 item C. 1 iff laiath_esimd_gemm_ptq1_0_ex takes the LGRF fused / short-K
// path (the one that stages bf16 X) for this shape, ignoring pointer alignment
// (the caller checks that); else 0. Same predicate as the entry above.
extern "C" LAIATH_LGRF_API int laiath_esimd_gemm_ptq1_0_lgrf_shape(int M, int N, int K)
{
  if (M <= 0 || N <= 0 || K <= 0 || (K % 128) != 0) return 0;
  const int bpr = K / 128;
  const bool tile_ok = (N % 16 == 0) && (bpr % 4 == 0);
  const bool fused_shape = (K >= 16384) && (K > N) && tile_ok;
  const bool outproj_shape = (N == 5120) && (K == 6144) && tile_ok;
  const bool shortk_shape = (K < 16384) && ((K < N) || outproj_shape) && tile_ok;
  return ((fused_shape || shortk_shape) && fused_enabled()) ? 1 : 0;
}

// 12-10 S1 item C. Seed the X-stage record: a producer kernel already wrote the bf16 copy
// of input_f32[0..M*K) (stage_x_bf16's layout and conversion) into `xb`, a pgq arena block
// obtained at arena generation `gen`, on the shared queue. A following
// laiath_esimd_gemm_ptq1_0_ex(flags bit0) on the same (input, M, K) skips its stage iff the
// arena generation is still `gen` (the same check as for its own record). Any other entry
// call replaces / invalidates the record, so a stale seed is never used.
extern "C" LAIATH_LGRF_API void laiath_esimd_gemm_ptq1_0_seed_x(
    const float* input_f32, int M, int K, uint8_t* xb, uint64_t gen)
{
  std::lock_guard<std::mutex> lk(g_xrec_mtx);
  if (!input_f32 || M <= 0 || K <= 0 || !xb || ((uintptr_t)xb % 64) != 0) {
    g_xrec = XStageRec{};
    return;
  }
  g_xrec = XStageRec{input_f32, M, K, xb, get_lgrf_queue_ptq1_0_gemm(), gen};
}
