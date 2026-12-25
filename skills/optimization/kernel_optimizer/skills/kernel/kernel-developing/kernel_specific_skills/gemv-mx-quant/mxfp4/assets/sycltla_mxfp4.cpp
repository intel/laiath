// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// MXFP4 GEMV / small-M GEMM, sycl-tla version (SYCL SPMD + CuTe Xe atoms). W = MXFP4 (GGUF
// block_mxfp4, SoA split), x / y = BF16, DPAS bf16 -> fp32. Same algorithm as esimd_mxfp4.cpp:
//   sub-group = 16-row block, WI n = output row n
//   * qs: CuTe XE_2D_U32x16x8_LD_T (transposed), WI n gets 8 dwords of row n
//   * byte j of a 32-block = VNNI dword (elem j, elem j+16); A fragments permuted to match
//   * decode (value * 2^-14): DQ=0 SLM LUT (per-WI tab[byte] = one SIMD16 SLM gather),
//     DQ=1 ALU, DQ=3 bytes 0,1 of each dword LUT, 2,3 ALU
//   * DPAS bf16 via inline vISA with B typed UD (WI n owns row n's dwords, see IQ2 version)
#include <cute/tensor.hpp>
#include "mxfp4_common.hpp"

using namespace sycl;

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
#ifndef RROT
#define RROT 1
#endif
#ifndef RBUNROLL
#define RBUNROLL RB
#endif
#ifndef REDALL
#define REDALL (RB * KT * MM * 64 <= 65536 - 1024)
#endif
constexpr int KS = K / KT;
constexpr int GPT = KS / 32;
constexpr int NQ = KS / 64;
constexpr int RC = MM < 8 ? MM : 8;
constexpr int MT = (MM + 7) / 8;
constexpr int NCH = KS / 16;
constexpr int TABW = 256;
constexpr int REDW = (REDALL ? RB : 2) * (KT + 1) * MM * 16;
static_assert(KS % 64 == 0, "KS must cover whole 2D loads");

#ifdef __SYCL_DEVICE_ONLY__
using Bvec = cute::intel::vector_t<uint32_t, 8>;
using Avec = cute::intel::vector_t<uint16_t, RC>;
using Dvec = cute::intel::vector_t<float, RC>;
struct Dpas {
  template <bool NoAcc = false>
  static inline void fma(Dvec& d, Avec const& a, Bvec const& b) {
    if constexpr (NoAcc) {
      asm("{\n"
          ".decl DST     v_type=G type=f num_elts=%5 alias=<%0,0>\n"
          ".decl SRC1_UD v_type=G type=UD num_elts=128 alias=<%2,0>\n"
          ".decl SRC2_UD v_type=G type=UD num_elts=%4 alias=<%1,0>\n"
          "dpas.bf.bf.8.%3 (M1, 16) DST.0 %%null.0 SRC1_UD.0 SRC2_UD(0,0)\n"
          "}\n"
          : "=rw"(d) : "rw"(a), "rw"(b), "P"(RC), "P"(RC * 8), "P"(RC * 16));
    } else {
      asm("{\n"
          ".decl DST     v_type=G type=f num_elts=%5 alias=<%0,0>\n"
          ".decl SRC1_UD v_type=G type=UD num_elts=128 alias=<%2,0>\n"
          ".decl SRC2_UD v_type=G type=UD num_elts=%4 alias=<%1,0>\n"
          "dpas.bf.bf.8.%3 (M1, 16) DST.0 DST.0 SRC1_UD.0 SRC2_UD(0,0)\n"
          "}\n"
          : "+rw"(d) : "rw"(a), "rw"(b), "P"(RC), "P"(RC * 8), "P"(RC * 16));
    }
  }
};

static inline void wg_barrier_local() {
  __spirv_ControlBarrier(__spv::Scope::Workgroup, __spv::Scope::Workgroup,
                         __spv::MemorySemanticsMask::SequentiallyConsistent |
                             __spv::MemorySemanticsMask::WorkgroupMemory);
}

struct Blk {
  uint32_t q[NQ][8];
  cute::intel::vector_t<uint8_t, GPT> e;
};

static inline void load_blk(Blk& b, const uint32_t* qs, const uint8_t* eptr, int t, int row0) {
#pragma unroll
  for (int i = 0; i < NQ; i++)
    cute::XE_2D_U32x16x8_LD_T::copy(qs, K / 2, N, K / 2, cute::intel::coord_t{t * (KS / 8) + i * 8, row0},
                                    b.q[i]);
  // e16 layout: byte (16 g + lane) of the thread's GPT*16 B chunk = scale of row lane, block g
  b.e = __spirv_SubgroupBlockReadINTEL<cute::intel::vector_t<uint8_t, GPT>>(
      (const __attribute__((opencl_global)) uint8_t*)(eptr + ((size_t)(row0 / 16) * (K / 32) + t * GPT) * 16));
}

static inline void pf_blk(const uint32_t* qs, int t, int row0) {
#pragma unroll
  for (int i = 0; i < NQ; i++) {
    int* pl = __builtin_IB_subgroup_createBlock2DAddressPayload((long)qs, K / 2 - 1, N - 1, K / 2 - 1,
                                                                t * (KS / 8) + i * 8, row0, 8, 16, 1);
    asm volatile("lsc_load_block2d.ugm.uc.ca (M1, 1)  %%null:d32.8x16nn flat[%0+(0,0)]" ::"rw.u"(pl));
  }
}

// ALU decode of one byte -> bf16x2 dword (value * 2^-14), via fp16 bit build
static inline uint32_t alu_dec(uint32_t v) {
  uint32_t h = ((v & 0x7u) << 9) | ((v & 0x8u) << 12) | ((v & 0x70u) << 21) | ((v & 0x80u) << 24);
  sycl::half2 hv = sycl::bit_cast<sycl::half2>(h);
  bf16 lo = bf16((float)hv[0]), hi = bf16((float)hv[1]);
  return (uint32_t)sycl::bit_cast<uint16_t>(lo) | (uint32_t)sycl::bit_cast<uint16_t>(hi) << 16;
}

// B fragment of chunk c of local block g: dword r = byte r of dwords (g%2)*4 + 2c, +1
static inline void make_b(const uint32_t* q8, int g, int c, const __attribute__((opencl_local)) uint32_t* tab,
                          Bvec& B) {
#pragma unroll
  for (int ww = 0; ww < 2; ww++) {
    const uint32_t d = q8[(g % 2) * 4 + 2 * c + ww];
#pragma unroll
    for (int b = 0; b < 4; b++) {
      const uint32_t v = (d >> (8 * b)) & 0xFFu;
      const bool lut = DQ == 0 || (DQ == 3 && b < 2);
      B[4 * ww + b] = lut ? tab[v] : alu_dec(v);
    }
  }
}
#endif

struct MXKernel {
  const uint32_t* qs;
  const uint8_t* eptr;
  const uint32_t* tabg;
  const bf16* x;
  bf16* y;
  local_accessor<uint32_t, 1> slm;

  [[sycl::reqd_sub_group_size(16)]] void operator()(nd_item<1> it) const {
#ifdef __SYCL_DEVICE_ONLY__
    auto sg = it.get_sub_group();
    const int lane = sg.get_local_id()[0];
    const int t = sg.get_group_linear_id();
    const int rowb = it.get_group(0) * RB * 16;
    using LU = __attribute__((opencl_local)) uint32_t;
    using LF = __attribute__((opencl_local)) float;
    LU* tab = reinterpret_cast<LU*>(slm.template get_multi_ptr<sycl::access::decorated::yes>().get());
    LF* red = reinterpret_cast<LF*>(tab + TABW);

    Blk ring[2];
    load_blk(ring[0], qs, eptr, t, rowb);
#if !LATE1
    if (RB > 1) load_blk(ring[1], qs, eptr, t, rowb + 16);
#endif
    for (int i = it.get_local_linear_id(); i < TABW; i += KT * 16) tab[i] = tabg[i];
    wg_barrier_local();
    // A fragments: WI k of chunk (g, c) holds x[m][g*32 + 8c + k/2 + 16*(k&1)]
    const uint16_t* xu = reinterpret_cast<const uint16_t*>(x);
    Avec At[NCH][MT];
    const int koff = (lane >> 1) + 16 * (lane & 1);
#pragma unroll
    for (int ch = 0; ch < NCH; ch++)
#pragma unroll
      for (int mt = 0; mt < MT; mt++)
#pragma unroll
        for (int m = 0; m < RC; m++)
          At[ch][mt][m] = xu[(size_t)(mt * 8 + m) * K + t * KS + (ch / 2) * 32 + 8 * (ch % 2) + koff];

#pragma unroll RBUNROLL
    for (int rb = 0; rb < RB; rb++) {
      Blk& cb = ring[rb & 1];
      Dvec acc[MT];
#pragma unroll
      for (int mt = 0; mt < MT; mt++)
#pragma unroll
        for (int m = 0; m < RC; m++) acc[mt][m] = 0.f;
      float scb[2];
      Dvec cgb[2][MT];
#pragma unroll
      for (int g = 0; g < GPT; g++) {
#if LATE1
        if (rb == 0 && g == 0) {
          if (RB > 1) load_blk(ring[1], qs, eptr, t, rowb + 16);
#if PFL2
          for (int i = 2; i < 2 + PFL2 && i < RB; i++) pf_blk(qs, t, rowb + 16 * i);
#endif
        }
#endif
        const float sc = sycl::bit_cast<float>(((uint32_t)cb.e[g] + 14u) << 23);
        Dvec* cg = cgb[g & 1];
        scb[g & 1] = sc;
#pragma unroll
        for (int c = 0; c < 2; c++) {
          Bvec B;
          make_b(cb.q[g / 2], g, c, tab, B);
#pragma unroll
          for (int mt = 0; mt < MT; mt++) {
            if (c == 0) Dpas::fma<true>(cg[mt], At[2 * g][mt], B);
            else Dpas::fma(cg[mt], At[2 * g + 1][mt], B);
          }
        }
#if FMALAG
        if (g > 0)
#pragma unroll
          for (int mt = 0; mt < MT; mt++)
#pragma unroll
            for (int m = 0; m < RC; m++) acc[mt][m] += scb[(g - 1) & 1] * cgb[(g - 1) & 1][mt][m];
      }
#pragma unroll
      for (int mt = 0; mt < MT; mt++)
#pragma unroll
        for (int m = 0; m < RC; m++) acc[mt][m] += scb[(GPT - 1) & 1] * cgb[(GPT - 1) & 1][mt][m];
#else
#pragma unroll
        for (int mt = 0; mt < MT; mt++)
#pragma unroll
          for (int m = 0; m < RC; m++) acc[mt][m] += sc * cg[mt][m];
      }
#endif
#if PFL2
      if (rb + 2 + PFL2 < RB) pf_blk(qs, t, rowb + 16 * (rb + 2 + PFL2));
#endif
      if (rb + 2 < RB) load_blk(cb, qs, eptr, t, rowb + 16 * (rb + 2));
#if REDALL
#pragma unroll
      for (int mt = 0; mt < MT; mt++)
#pragma unroll
        for (int m = 0; m < RC; m++) red[((rb * KT + t) * MM + mt * 8 + m) * 16 + lane] = acc[mt][m];
    }
    wg_barrier_local();
    for (int j = t; j < RB * MM; j += KT) {
      const int rb = j / MM, m = j % MM;
      float tot = 0;
#pragma unroll
      for (int i = 0; i < KT; i++) tot += red[((rb * KT + i) * MM + m) * 16 + lane];
      reinterpret_cast<uint16_t*>(y)[(size_t)m * N + rowb + rb * 16 + lane] = sycl::bit_cast<uint16_t>(bf16(tot));
    }
#else
      auto reduce_blk = [&](int b) {
        LF* sl = red + (b & 1) * (KT + 1) * MM * 16;
#if RROT
        const int mr = (t - (b * MM) % KT + KT) % KT;
        for (int m = mr; m < MM; m += KT) {
#else
        for (int m = t; m < MM; m += KT) {
#endif
          float tot = 0;
#pragma unroll
          for (int i = 0; i < KT; i++) tot += sl[(i * MM + m) * 16 + lane];
          reinterpret_cast<uint16_t*>(y)[(size_t)m * N + rowb + b * 16 + lane] = sycl::bit_cast<uint16_t>(bf16(tot));
        }
      };
      if (rb > 0) {
        cute::barrier_wait(ScopeWorkgroup, SemanticsAcquire | SemanticsWGMemory);
        reduce_blk(rb - 1);
      }
      LF* slot = red + (rb & 1) * (KT + 1) * MM * 16;
#pragma unroll
      for (int mt = 0; mt < MT; mt++)
#pragma unroll
        for (int m = 0; m < RC; m++) slot[(t * MM + mt * 8 + m) * 16 + lane] = acc[mt][m];
      cute::barrier_arrive(ScopeWorkgroup, SemanticsRelease | SemanticsWGMemory);
      if (rb == RB - 1) {
        cute::barrier_wait(ScopeWorkgroup, SemanticsAcquire | SemanticsWGMemory);
        reduce_blk(rb);
      }
    }
#endif
#endif
  }
};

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
  std::vector<uint32_t> tabh(256);
  for (int b = 0; b < 256; b++) {
    bf16 lo = bf16(kv_mxfp4[b & 15] * 0.5f * std::ldexp(1.0f, -14));
    bf16 hi = bf16(kv_mxfp4[b >> 4] * 0.5f * std::ldexp(1.0f, -14));
    tabh[b] = (uint32_t)sycl::bit_cast<uint16_t>(lo) | (uint32_t)sycl::bit_cast<uint16_t>(hi) << 16;
  }
  uint32_t* tab = malloc_device<uint32_t>(256, q);
  q.memcpy(x, xh.data(), xh.size() * 2);
  q.memcpy(tab, tabh.data(), 1024).wait();
  auto launch = [&](int c) {
    return q.submit([&](handler& h) {
      local_accessor<uint32_t, 1> slm(TABW + REDW, h);
      h.parallel_for(nd_range<1>(N / (16 * RB) * KT * 16, KT * 16),
                     MXKernel{(const uint32_t*)dv.qs[c], dv.e[c], tab, x, y, slm});
    });
  };
  launch(0).wait();
  std::vector<bf16> yh((size_t)MM * N);
  q.memcpy(yh.data(), y, yh.size() * 2).wait();
  std::vector<double> ref;
  ref_gemm(w, xh, MM, ref);
  check(yh, ref, "sycltla_mxfp4");
  report("sycltla_mxfp4", w, MM, time_kernel(q, copies, launch));
  return 0;
}
