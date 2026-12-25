// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// MXFP4 GEMV (M=1) / small-M GEMM (M=8,16), ESIMD. W = MXFP4 (GGUF block_mxfp4, SoA split),
// x / y = BF16, DPAS bf16 with fp32 accumulation.
//
//  * thread = 16 output rows (DPAS N) x KS k-slice; WG = KT threads along K; persistent RB blocks
//  * qs: transposed 2D block loads (16 rows x 8 dwords), lane = row
//  * one qs byte = (elem j, elem j+16) of a 32-block -> one VNNI dword of B; the A tiles are
//    permuted to match (k pair (2r, 2r+1) of chunk c = elements (8c+r, 8c+r+16))
//  * decode, value scaled by 2^-14 (so the E8M0 scale is 2^(e-113)):
//      DQ=0 SLM LUT byte -> bf16x2 (1 KB), DQ=1 ALU (fp16 bit build -> f32 -> bf16),
//      DQ=3 bytes 0,1 of each dword via LUT, 2,3 via ALU
//  * per 32-block: 2 chained DPAS into cg, acc += scale * cg (FMALAG: one block late)
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include "mxfp4_common.hpp"

using namespace sycl;
using namespace sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

constexpr int N = 4096, K = 4096;
#ifndef KT
#define KT 32
#endif
#ifndef RB
#define RB 8
#endif
#ifndef MM
#define MM 1
#endif
#ifndef DQ
#define DQ 0
#endif
#ifndef LATE1
#define LATE1 1
#endif
#ifndef FMALAG
#define FMALAG 1
#endif
#ifndef PFL2
#define PFL2 0
#endif
#ifndef REDALL
#define REDALL (RB * KT * MM * 64 <= 65536 - 1024)
#endif
constexpr int KS = K / KT;          // k per thread
constexpr int GPT = KS / 32;        // 32-blocks per thread
constexpr int NQ = KS / 64;         // 2D loads per block (8 dwords = 64 k each)
constexpr int RC = MM < 8 ? MM : 8;
constexpr int MT = (MM + 7) / 8;
constexpr int NCH = KS / 16;
constexpr int TAB = 1024;
constexpr int REDB = KT * MM * 64;
static_assert(KS % 64 == 0, "KS must cover whole 2D loads");

struct Blk {
  simd<uint32_t, 128> q[NQ];       // [dword][row]
  simd<uint32_t, GPT * 4> e;       // e bytes [g][row]
};

ESIMD_INLINE void load_blk(Blk& b, const uint32_t* qs, const uint8_t* eptr, int t, int row0) {
#pragma unroll
  for (int i = 0; i < NQ; i++)
    b.q[i] = load_2d<uint32_t, 8, 16, 1, true, false>(qs, K / 2 - 1, N - 1, K / 2 - 1,
                                                       t * (KS / 8) + i * 8, row0);
  b.e = block_load<uint32_t, GPT * 4>(
      (const uint32_t*)(eptr + ((size_t)(row0 / 16) * (K / 32) + t * GPT) * 16));
}

ESIMD_INLINE void pf_blk(const uint32_t* qs, int t, int row0) {
  namespace ex = sycl::ext::oneapi::experimental;
  constexpr auto props = ex::properties{cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::cached>};
#pragma unroll
  for (int i = 0; i < NQ; i++)
    prefetch_2d<uint32_t, 8, 16, 1>(qs, K / 2 - 1, N - 1, K / 2 - 1, t * (KS / 8) + i * 8, row0, props);
}

// ALU decode of 64 bytes (lanes) -> 64 bf16x2 dwords (value * 2^-14)
template <int L>
ESIMD_INLINE simd<uint32_t, L> alu_dec(simd<uint32_t, L> v) {
  simd<uint32_t, L> h = ((v & 0x7u) << 9) | ((v & 0x8u) << 12) | ((v & 0x70u) << 21) | ((v & 0x80u) << 24);
  simd<sycl::half, 2 * L> hv = h.template bit_cast_view<sycl::half>();
  simd<float, 2 * L> f = hv;
  simd<bf16, 2 * L> bb = f;
  return bb.template bit_cast_view<uint32_t>();
}

// B tiles (2 x 16k x 16 rows, VNNI) of local block g. Q dwords of block g: w = (g%2)*4 + 0..3.
ESIMD_INLINE void make_b(simd<uint32_t, 128>& Q, int g, simd<bf16, 256>* Bc) {
  simd<uint32_t, 64> dw = Q.select<64, 1>((g % 2) * 64);  // [w 0..3][row]
#pragma unroll
  for (int c = 0; c < 2; c++) {
    auto Bd = Bc[c].bit_cast_view<uint32_t>();   // [r 0..7][row], r = 4*(w-2c) + byte
#pragma unroll
    for (int ww = 0; ww < 2; ww++) {
      simd<uint32_t, 16> d = dw.select<16, 1>(16 * (2 * c + ww));
#pragma unroll
      for (int b = 0; b < 4; b++) {
        const int r = 4 * ww + b;
        bool lut = DQ == 0 || (DQ == 3 && b < 2);
        if (lut) {
          simd<uint32_t, 16> off = b == 0 ? simd<uint32_t, 16>((d << 2) & 0x3FCu)
                                          : simd<uint32_t, 16>((d >> (8 * b - 2)) & 0x3FCu);
          Bd.select<16, 1>(16 * r) = slm_gather<uint32_t, 16>(off);
        }
      }
#if DQ != 0
      {
        constexpr int B0 = DQ == 3 ? 2 : 0, NB = 4 - B0;
        simd<uint32_t, 16 * NB> v;
#pragma unroll
        for (int b = B0; b < 4; b++) v.select<16, 1>(16 * (b - B0)) = (d >> (8 * b)) & 0xFFu;
        simd<uint32_t, 16 * NB> o = alu_dec<16 * NB>(v);
#pragma unroll
        for (int b = B0; b < 4; b++) Bd.select<16, 1>(16 * (4 * ww + b)) = o.select<16, 1>(16 * (b - B0));
      }
#endif
    }
  }
}

ESIMD_INLINE void mxfp4_k(const uint32_t* qs, const uint8_t* eptr, const uint32_t* tab, const bf16* x,
                          bf16* y, nd_item<1> it) {
  slm_init<TAB + (REDALL ? RB : 2) * REDB>();
  const int t = it.get_local_id(0);
  const int rowb = it.get_group(0) * RB * 16;
  Blk ring[2];
  load_blk(ring[0], qs, eptr, t, rowb);
#if !LATE1
  if (RB > 1) load_blk(ring[1], qs, eptr, t, rowb + 16);
#endif
  for (int o = t * 8; o < TAB / 4; o += KT * 8) {
    simd<uint32_t, 8> v = block_load<uint32_t, 8>(tab + o);
    slm_block_store<uint32_t, 8>(o * 4, v);
  }
  // A tiles [chunk][mt], permuted: half 2r <- elem 8c+r, half 2r+1 <- elem 8c+r+16
  simd<bf16, RC * 16> At[NCH][MT];
#pragma unroll
  for (int g = 0; g < GPT; g++)
#pragma unroll
    for (int mt = 0; mt < MT; mt++) {
      simd<uint16_t, RC * 32> xr;
#if MM == 1
      xr = block_load<uint16_t, 32>((const uint16_t*)x + t * KS + g * 32);
#else
      xr = load_2d<uint16_t, 32, RC, 1, false, false>((const uint16_t*)x, K * 2 - 1, MM - 1, K * 2 - 1,
                                                      t * KS + g * 32, mt * 8);
#endif
#pragma unroll
      for (int c = 0; c < 2; c++) {
        simd<uint16_t, RC * 16> a;
#pragma unroll
        for (int m = 0; m < RC; m++) {
          a.select<8, 2>(m * 16) = xr.select<8, 1>(m * 32 + 8 * c);
          a.select<8, 2>(m * 16 + 1) = xr.select<8, 1>(m * 32 + 16 + 8 * c);
        }
        At[2 * g + c][mt] = a.bit_cast_view<bf16>();
      }
    }
  barrier();

#pragma unroll
  for (int rb = 0; rb < RB; rb++) {
    Blk& cb = ring[rb & 1];
    simd<float, RC * 16> acc[MT];
#pragma unroll
    for (int i = 0; i < MT; i++) acc[i] = 0;
    simd<float, 16> scp;
    simd<float, RC * 16> cgp[MT];
#pragma unroll
    for (int g = 0; g < GPT; g++) {
      simd<uint32_t, 16> eb = cb.e.bit_cast_view<uint8_t>().select<16, 1>(16 * g);
      // decoded value = val * 2^-14, true scale = 2^(e-127) -> multiply by 2^(e-113) = bits (e+14)<<23
      simd<uint32_t, 16> sbits = (eb + 14u) << 23;
      simd<float, 16> sc = sbits.bit_cast_view<float>();
#if LATE1
      if (rb == 0 && g == 0) {
        if (RB > 1) load_blk(ring[1], qs, eptr, t, rowb + 16);
#if PFL2
#pragma unroll
        for (int i = 2; i < 2 + PFL2 && i < RB; i++) pf_blk(qs, t, rowb + 16 * i);
#endif
      }
#endif
      simd<bf16, 256> Bc[2];
      make_b(cb.q[g / 2], g, Bc);
      simd<float, RC * 16> cg[MT];
#pragma unroll
      for (int c = 0; c < 2; c++)
#pragma unroll
        for (int mt = 0; mt < MT; mt++)
          cg[mt] = c == 0 ? xmx::dpas<8, RC, float, float, bf16, bf16>(simd<float, RC * 16>(0), Bc[c], At[2 * g][mt])
                          : xmx::dpas<8, RC, float, float, bf16, bf16>(cg[mt], Bc[c], At[2 * g + 1][mt]);
#if FMALAG
      if (g > 0)
#pragma unroll
        for (int mt = 0; mt < MT; mt++)
#pragma unroll
          for (int m = 0; m < RC; m++) acc[mt].select<16, 1>(m * 16) += scp * cgp[mt].select<16, 1>(m * 16);
      scp = sc;
#pragma unroll
      for (int mt = 0; mt < MT; mt++) cgp[mt] = cg[mt];
      if (g == GPT - 1)
#pragma unroll
        for (int mt = 0; mt < MT; mt++)
#pragma unroll
          for (int m = 0; m < RC; m++) acc[mt].select<16, 1>(m * 16) += scp * cgp[mt].select<16, 1>(m * 16);
#else
#pragma unroll
      for (int mt = 0; mt < MT; mt++)
#pragma unroll
        for (int m = 0; m < RC; m++) acc[mt].select<16, 1>(m * 16) += sc * cg[mt].select<16, 1>(m * 16);
#endif
    }
    if (rb + 2 < RB) load_blk(cb, qs, eptr, t, rowb + 16 * (rb + 2));
#if PFL2
    if (rb + 2 + PFL2 < RB) pf_blk(qs, t, rowb + 16 * (rb + 2 + PFL2));
#endif
#if REDALL
#pragma unroll
    for (int mt = 0; mt < MT; mt++)
      slm_block_store<float, RC * 16>(TAB + rb * REDB + (t * MM + mt * 8) * 64, acc[mt]);
  }
  barrier();
#pragma unroll
  for (int j = t; j < RB * MM; j += KT) {
    const int rb = j / MM, m = j % MM;
    simd<float, 16> tot = 0;
#pragma unroll
    for (int i = 0; i < KT; i++) tot += slm_block_load<float, 16>(TAB + rb * REDB + (i * MM + m) * 64);
    simd<bf16, 16> o = tot;
    block_store<uint16_t, 16>((uint16_t*)y + (size_t)m * N + rowb + rb * 16, o.bit_cast_view<uint16_t>());
  }
#else
    namespace xesimd = sycl::ext::intel::experimental::esimd;
    auto reduce_blk = [&](int b) {
      const int slot = TAB + (b & 1) * REDB;
#pragma unroll
      for (int m = t; m < MM; m += KT) {
        simd<float, 16> tot = 0;
#pragma unroll
        for (int i = 0; i < KT; i++) tot += slm_block_load<float, 16>(slot + (i * MM + m) * 64);
        simd<bf16, 16> o = tot;
        block_store<uint16_t, 16>((uint16_t*)y + (size_t)m * N + rowb + b * 16, o.bit_cast_view<uint16_t>());
      }
    };
    if (rb > 0) {
      xesimd::split_barrier<xesimd::split_barrier_action::wait>();
      reduce_blk(rb - 1);
    }
    {
      const int slot = TAB + (rb & 1) * REDB;
#pragma unroll
      for (int mt = 0; mt < MT; mt++) slm_block_store<float, RC * 16>(slot + (t * MM + mt * 8) * 64, acc[mt]);
    }
    fence<memory_kind::local>();
    xesimd::split_barrier<xesimd::split_barrier_action::signal>();
    if (rb == RB - 1) {
      xesimd::split_barrier<xesimd::split_barrier_action::wait>();
      reduce_blk(rb);
    }
  }
#endif
}

int main() {
  queue q(gpu_selector_v, property::queue::enable_profiling{});
  printf("Device: %s  M=%d KT=%d RB=%d KS=%d DQ=%d REDALL=%d\n",
         q.get_device().get_info<sycl::info::device::name>().c_str(), MM, KT, RB, KS, DQ, (int)REDALL);
  HostMX w = make_mx(N, K, 1);
  int copies = env_int("COPIES", 24);
  DevMX dv = upload(q, w, copies);
  std::vector<bf16> xh((size_t)MM * K);
  std::mt19937 rng(7);
  std::uniform_real_distribution<float> dx(-1, 1);
  for (auto& v : xh) v = bf16(dx(rng));
  bf16* x = malloc_device<bf16>((size_t)MM * K, q);
  bf16* y = malloc_device<bf16>((size_t)MM * N, q);
  // LUT: byte -> (bf16(val(lo) * 2^-14), bf16(val(hi) * 2^-14)), val = kvalues / 2
  std::vector<uint32_t> tabh(256);
  for (int b = 0; b < 256; b++) {
    bf16 lo = bf16(kv_mxfp4[b & 15] * 0.5f * std::ldexp(1.0f, -14));
    bf16 hi = bf16(kv_mxfp4[b >> 4] * 0.5f * std::ldexp(1.0f, -14));
    uint16_t l, h;
    memcpy(&l, &lo, 2);
    memcpy(&h, &hi, 2);
    tabh[b] = l | (uint32_t)h << 16;
  }
  uint32_t* tab = malloc_device<uint32_t>(256, q);
  q.memcpy(x, xh.data(), xh.size() * 2);
  q.memcpy(tab, tabh.data(), 1024).wait();
  auto launch = [&](int c) {
    const uint32_t* a = (const uint32_t*)dv.qs[c];
    const uint8_t* b = dv.e[c];
    return q.parallel_for(nd_range<1>(N / (16 * RB) * KT, KT),
                          [=](nd_item<1> it) SYCL_ESIMD_KERNEL { mxfp4_k(a, b, tab, x, y, it); });
  };
  launch(0).wait();
  std::vector<bf16> yh((size_t)MM * N);
  q.memcpy(yh.data(), y, yh.size() * 2).wait();
  std::vector<double> ref;
  ref_gemm(w, xh, MM, ref);
  check(yh, ref, "esimd_mxfp4");
  report("esimd_mxfp4", w, MM, time_kernel(q, copies, launch));
  return 0;
}
