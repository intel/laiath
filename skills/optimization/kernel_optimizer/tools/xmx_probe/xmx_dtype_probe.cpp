// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Multi-dtype XMX (DPAS / block-scaled BDPAS) and XVE (FMA) throughput probe.
//
// Companion to xmx_probe.cpp (FP16-only, BMG-era). This one sweeps every
// DPAS input type the ESIMD xmx API exposes, so a new GPU's per-type engine
// rate can be read off one run:
//
//   dpas  : bf16, fp16, s8, hf8 (e4m3), bf8 (e5m2), e2m1 (fp4)
//   bdpas : block-scaled (E8M0 scales) bf16, hf8, e2m1      -- MX formats
//   xve   : fp32 and fp16 FMA on registers                  -- vector ALU
//
// The fp8/fp4/bdpas rows only build for targets whose ESIMD headers and
// hardware support them (e.g. internal platforms); build with -DXMX_NO_LOWP to drop them.
//
// Method (same rules as xmx_probe.cpp, see its header for the evidence):
//   - CHAINS independent accumulators per thread hide DPAS latency; the
//     chain count is a template parameter, sweep it (too few under-measures,
//     too many spills -- check the IGC spill report).
//   - Operand tiles are reloaded every iteration from a tiny device buffer
//     and the loop bound is read from device memory, which defeats constant
//     folding / DCE. One accumulator element per thread is written out.
//   - Long launches (default 200k iterations), median of NUM_ITER timed
//     launches using event profiling, after WARMUP launches.
//   - Thread count = max_compute_units (EU count) x OVERSUB.
//
// FLOPs per instruction (M=RepeatCount 8, N=ExecSize 16, K=SystolicDepth 8 x
// ops-per-channel): 16-bit K=16 -> 4096, 8-bit K=32 -> 8192, 4-bit K=64 ->
// 16384. BDPAS counts the same MACs (the scale multiply is not counted).
//
// Build:  icpx -fsycl -O2 -fsycl-targets=<target> xmx_dtype_probe.cpp -o xmx_dtype_probe
// Run:    ./xmx_dtype_probe [case|all] [iters] [oversub]
//         case = pair_bf16 pair_hf8 pair_e2m1 (two dependent DPAS per chain)
//                dpas_bf16 dpas_fp16 dpas_s8 dpas_hf8 dpas_bf8 dpas_e2m1
//                bdpas_bf16 bdpas_hf8 bdpas_e2m1 xve_fp32 xve_fp16
//                bpair_bf16 bpair_hf8 bpair_e2m1 (two dependent BDPAS per chain)
//         each case runs at CHAINS = 4, 8 and 12; the best one is the reading.
// Output: one "RESULT <case> chains=<c> <ms> ms <T> TFLOPS" line per run.

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

using namespace sycl;
using namespace sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using xmx::dpas_argument_type;
using bf16 = sycl::ext::oneapi::bfloat16;

static constexpr int WARMUP = 3;
static constexpr int NUM_ITER = 7;

// ---------------------------------------------------------------- DPAS ----
// AT/BT: storage element type. AN/BN: storage element counts for one 8xK A
// tile and one Kx16 B tile. AP/BP: DPAS precision. T: accumulator type.
template <int CHAINS, typename T, typename AT, typename BT, dpas_argument_type AP,
          dpas_argument_type BP, int AN, int BN>
struct DpasKernel {
  const AT* a_src; const BT* b_src; const int* n_ptr; T* out;
  void operator()(id<1> idx) const SYCL_ESIMD_KERNEL {
    int n = *n_ptr;
    simd<T, 128> acc[CHAINS];
#pragma unroll
    for (int c = 0; c < CHAINS; c++) acc[c] = T(0);
#pragma nounroll
    for (int i = 0; i < n; i++) {
      simd<AT, AN> a; a.copy_from(a_src);
      simd<BT, BN> b; b.copy_from(b_src);
#pragma unroll
      for (int c = 0; c < CHAINS; c++)
        acc[c] = xmx::dpas<8, 8, T, T, BT, AT, BP, AP>(acc[c], b, a);
    }
    T s = 0;
#pragma unroll
    for (int c = 0; c < CHAINS; c++) s += acc[c][0];
    out[idx[0]] = s;
  }
};

// Same, but every chain issues two back-to-back dependent DPAS with
// different A/B tiles (the k-loop shape of a GEMM). Checks whether the
// compiler/hardware pairs them into one deeper systolic operation.
template <int CHAINS, typename T, typename AT, typename BT, dpas_argument_type AP,
          dpas_argument_type BP, int AN, int BN>
struct DpasPairKernel {
  const AT* a_src; const BT* b_src; const int* n_ptr; T* out;
  void operator()(id<1> idx) const SYCL_ESIMD_KERNEL {
    int n = *n_ptr;
    simd<T, 128> acc[CHAINS];
#pragma unroll
    for (int c = 0; c < CHAINS; c++) acc[c] = T(0);
#pragma nounroll
    for (int i = 0; i < n; i++) {
      simd<AT, AN> a0; a0.copy_from(a_src);
      simd<AT, AN> a1; a1.copy_from(a_src + AN);
      simd<BT, BN> b0; b0.copy_from(b_src);
      simd<BT, BN> b1; b1.copy_from(b_src + BN);
#pragma unroll
      for (int c = 0; c < CHAINS; c++) {
        acc[c] = xmx::dpas<8, 8, T, T, BT, AT, BP, AP>(acc[c], b0, a0);
        acc[c] = xmx::dpas<8, 8, T, T, BT, AT, BP, AP>(acc[c], b1, a1);
      }
    }
    T s = 0;
#pragma unroll
    for (int c = 0; c < CHAINS; c++) s += acc[c][0];
    out[idx[0]] = s;
  }
};

// --------------------------------------------------------------- BDPAS ----
#ifndef XMX_NO_LOWP
template <int CHAINS, typename AT, typename BT, dpas_argument_type AP,
          dpas_argument_type BP, int AN, int BN, int ASN, int BSN, bool PAIR = false>
struct BdpasKernel {
  const AT* a_src; const BT* b_src; const uint8_t* s_src; const int* n_ptr; float* out;
  void operator()(id<1> idx) const SYCL_ESIMD_KERNEL {
    int n = *n_ptr;
    simd<float, 128> acc[CHAINS];
#pragma unroll
    for (int c = 0; c < CHAINS; c++) acc[c] = 0.f;
#pragma nounroll
    for (int i = 0; i < n; i++) {
      simd<AT, AN> a; a.copy_from(a_src);
      simd<BT, BN> b; b.copy_from(b_src);
      simd<uint8_t, ASN> as; as.copy_from(s_src);
      simd<uint8_t, BSN> bs; bs.copy_from(s_src + 64);
      if constexpr (PAIR) {
        // Two dependent BDPAS per chain on different tiles (forwarding check).
        simd<AT, AN> a1; a1.copy_from(a_src + AN);
        simd<BT, BN> b1; b1.copy_from(b_src + BN);
#pragma unroll
        for (int c = 0; c < CHAINS; c++) {
          acc[c] = xmx::bdpas<float, float, BT, AT, BP, AP>(acc[c], b, a, bs, as);
          acc[c] = xmx::bdpas<float, float, BT, AT, BP, AP>(acc[c], b1, a1, bs, as);
        }
      } else {
#pragma unroll
        for (int c = 0; c < CHAINS; c++)
          acc[c] = xmx::bdpas<float, float, BT, AT, BP, AP>(acc[c], b, a, bs, as);
      }
    }
    float s = 0;
#pragma unroll
    for (int c = 0; c < CHAINS; c++) s += acc[c][0];
    out[idx[0]] = s;
  }
};
#endif

// ----------------------------------------------------------------- XVE ----
// acc = acc * x + y on SIMD16 registers; x, y come from memory so nothing
// folds. Counted as 2 FLOPs per lane per FMA.
template <int CHAINS, typename T, int W>
struct XveKernel {
  const T* src; const int* n_ptr; float* out;
  void operator()(id<1> idx) const SYCL_ESIMD_KERNEL {
    int n = *n_ptr;
    simd<T, W> x; x.copy_from(src);
    simd<T, W> y; y.copy_from(src + W);
    simd<T, W> acc[CHAINS];
#pragma unroll
    for (int c = 0; c < CHAINS; c++) acc[c] = y + T(c);
#pragma nounroll
    for (int i = 0; i < n; i++) {
#pragma unroll
      for (int r = 0; r < 8; r++) {
#pragma unroll
        for (int c = 0; c < CHAINS; c++) acc[c] = acc[c] * x + y;
      }
    }
    // Reduce every lane, otherwise IGC keeps only lane 0 alive and the loop
    // shrinks to scalar mads (seen in the ISA dump: all "mad (1|M0)").
    simd<T, W> tot = acc[0];
#pragma unroll
    for (int c = 1; c < CHAINS; c++) tot += acc[c];
    simd<float, W> f = tot;
    out[idx[0]] = reduce<float>(f, std::plus<>());
  }
};

// --------------------------------------------------------------- driver ----
struct Ctx {
  queue q; int threads; int iters; void* a; void* b; uint8_t* s; int* n; float* out;
};

template <typename K> double time_ms(Ctx& c, K k) {
  auto run = [&] { return c.q.parallel_for(range<1>(c.threads), k); };
  for (int i = 0; i < WARMUP; i++) run().wait();
  std::vector<double> t;
  for (int i = 0; i < NUM_ITER; i++) {
    auto e = run(); e.wait();
    t.push_back((e.template get_profiling_info<sycl::info::event_profiling::command_end>() -
                 e.template get_profiling_info<sycl::info::event_profiling::command_start>()) / 1e6);
  }
  std::sort(t.begin(), t.end());
  return t[NUM_ITER / 2];
}

static void report(const char* name, int chains, double ms, double flops) {
  printf("RESULT %-11s chains=%-2d %9.3f ms %9.2f TFLOPS\n", name, chains, ms, flops / (ms * 1e-3) / 1e12);
  fflush(stdout);
}

template <int CH, typename T, typename AT, typename BT, dpas_argument_type AP, dpas_argument_type BP, int AN, int BN>
void dpas_one(Ctx& c, const char* name, double flops_per_inst) {
  double ms = time_ms(c, DpasKernel<CH, T, AT, BT, AP, BP, AN, BN>{(const AT*)c.a, (const BT*)c.b, c.n, (T*)c.out});
  report(name, CH, ms, (double)c.threads * c.iters * CH * flops_per_inst);
}
template <typename T, typename AT, typename BT, dpas_argument_type AP, dpas_argument_type BP, int AN, int BN>
void dpas_case(Ctx& c, const char* name, double f) {
  dpas_one<4, T, AT, BT, AP, BP, AN, BN>(c, name, f);
  dpas_one<8, T, AT, BT, AP, BP, AN, BN>(c, name, f);
  dpas_one<12, T, AT, BT, AP, BP, AN, BN>(c, name, f);
}

template <int CH, typename T, typename AT, typename BT, dpas_argument_type AP, dpas_argument_type BP, int AN, int BN>
void pair_one(Ctx& c, const char* name, double f) {
  double ms = time_ms(c, DpasPairKernel<CH, T, AT, BT, AP, BP, AN, BN>{(const AT*)c.a, (const BT*)c.b, c.n, (T*)c.out});
  report(name, CH, ms, (double)c.threads * c.iters * CH * 2 * f);
}
template <typename T, typename AT, typename BT, dpas_argument_type AP, dpas_argument_type BP, int AN, int BN>
void pair_case(Ctx& c, const char* name, double f) {
  pair_one<4, T, AT, BT, AP, BP, AN, BN>(c, name, f);
  pair_one<8, T, AT, BT, AP, BP, AN, BN>(c, name, f);
}

#ifndef XMX_NO_LOWP
template <int CH, typename AT, typename BT, dpas_argument_type AP, dpas_argument_type BP, int AN, int BN, int ASN, int BSN, bool PAIR = false>
void bdpas_one(Ctx& c, const char* name, double f) {
  double ms = time_ms(c, BdpasKernel<CH, AT, BT, AP, BP, AN, BN, ASN, BSN, PAIR>{(const AT*)c.a, (const BT*)c.b, c.s, c.n, c.out});
  report(name, CH, ms, (double)c.threads * c.iters * CH * (PAIR ? 2 : 1) * f);
}
template <typename AT, typename BT, dpas_argument_type AP, dpas_argument_type BP, int AN, int BN, int ASN, int BSN>
void bpair_case(Ctx& c, const char* name, double f) {
  bdpas_one<4, AT, BT, AP, BP, AN, BN, ASN, BSN, true>(c, name, f);
  bdpas_one<8, AT, BT, AP, BP, AN, BN, ASN, BSN, true>(c, name, f);
}
template <typename AT, typename BT, dpas_argument_type AP, dpas_argument_type BP, int AN, int BN, int ASN, int BSN>
void bdpas_case(Ctx& c, const char* name, double f) {
  bdpas_one<4, AT, BT, AP, BP, AN, BN, ASN, BSN>(c, name, f);
  bdpas_one<8, AT, BT, AP, BP, AN, BN, ASN, BSN>(c, name, f);
  bdpas_one<12, AT, BT, AP, BP, AN, BN, ASN, BSN>(c, name, f);
}
#endif

template <int CH, typename T, int W> void xve_one(Ctx& c, const char* name) {
  double ms = time_ms(c, XveKernel<CH, T, W>{(const T*)c.a, c.n, c.out});
  report(name, CH, ms, (double)c.threads * c.iters * 8 * CH * W * 2.0);
}

int main(int argc, char** argv) {
  std::string which = argc > 1 ? argv[1] : "all";
  int iters = argc > 2 ? atoi(argv[2]) : 200000;
  int oversub = argc > 3 ? atoi(argv[3]) : 16;
  Ctx c{queue(gpu_selector_v, property::queue::enable_profiling())};
  auto dev = c.q.get_device();
  int eus = dev.get_info<sycl::info::device::max_compute_units>();
  c.threads = eus * oversub; c.iters = iters;
  printf("device: %s  compute_units=%d  threads=%d  iters=%d\n",
         dev.get_info<sycl::info::device::name>().c_str(), eus, c.threads, iters);

  // 1 KB operand buffers: small values so no type overflows to inf/NaN.
  std::vector<uint8_t> h(1024);
  for (int i = 0; i < 1024; i++) h[i] = 0x30 + (i * 7) % 8;      // fp8: ~small normals; e2m1 nibbles 0..7
  std::vector<uint16_t> h16(512);
  for (int i = 0; i < 512; i++) h16[i] = 0x3c00 + (i % 7);        // fp16 ~1.0 (also used as raw bits for bf16)
  std::vector<uint16_t> hb16(512);
  for (int i = 0; i < 512; i++) hb16[i] = 0x3f80 + (i % 7);       // bf16 ~1.0
  std::vector<uint8_t> hs(128, 127);                              // E8M0 scale = 2^0
  // XMX_RANDOM=1: random sign / mantissa bits (exponent kept near 1.0, no
  // inf/NaN). XMX power depends on how many multiplier bits toggle; the
  // default near-constant operands draw much less power than real data.
  // XMX_RANDOM=1 sign+mantissa random, 2 mantissa only, 3 sign only,
  // 4 all 8 bits of s8 random (int case). Exponent kept near 1.0, no inf/NaN.
  if (int mode = getenv("XMX_RANDOM") ? atoi(getenv("XMX_RANDOM")) : 0) {
    uint32_t r = 0x12345678u;
    auto nx = [&] { r ^= r << 13; r ^= r >> 17; r ^= r << 5; return r; };
    uint32_t m8 = mode == 1 ? 0x87u : mode == 2 ? 0x07u : mode == 3 ? 0x80u : 0xffu;
    uint32_t m16 = mode == 1 ? 0x83ffu : mode == 2 ? 0x03ffu : 0x8000u;
    uint32_t mb16 = mode == 1 ? 0x807fu : mode == 2 ? 0x007fu : 0x8000u;
    for (auto& v : h) v = mode == 4 ? (uint8_t)nx() : (uint8_t)((nx() & m8) | 0x30u);
    for (auto& v : h16) v = (uint16_t)((nx() & m16) | 0x3800u);
    for (auto& v : hb16) v = (uint16_t)((nx() & mb16) | 0x3f00u);
    printf("operands: random mode %d\n", mode);
  }
  c.a = malloc_device<uint8_t>(1024, c.q); c.b = malloc_device<uint8_t>(1024, c.q);
  c.s = malloc_device<uint8_t>(128, c.q); c.n = malloc_device<int>(1, c.q);
  c.out = malloc_device<float>(c.threads, c.q);
  c.q.memcpy(c.s, hs.data(), 128).wait();
  c.q.memcpy(c.n, &iters, sizeof(int)).wait();
  auto load = [&](const void* p) { c.q.memcpy(c.a, p, 1024).wait(); c.q.memcpy(c.b, p, 1024).wait(); };
  auto want = [&](const char* n) { return which == "all" || which == n; };

  using DA = dpas_argument_type;
  if (want("dpas_bf16")) { load(hb16.data()); dpas_case<float, bf16, bf16, DA::bf16, DA::bf16, 128, 256>(c, "dpas_bf16", 4096); }
  if (want("dpas_fp16")) { load(h16.data()); dpas_case<float, half, half, DA::fp16, DA::fp16, 128, 256>(c, "dpas_fp16", 4096); }
  if (want("pair_bf16")) { load(hb16.data()); pair_case<float, bf16, bf16, DA::bf16, DA::bf16, 128, 256>(c, "pair_bf16", 4096); }
  if (want("dpas_s8"))   { load(h.data()); dpas_case<int, int8_t, int8_t, DA::s8, DA::s8, 256, 512>(c, "dpas_s8", 8192); }
#ifndef XMX_NO_LOWP
  if (want("dpas_hf8"))  { load(h.data()); dpas_case<float, uint8_t, uint8_t, DA::hf8, DA::hf8, 256, 512>(c, "dpas_hf8", 8192); }
  if (want("dpas_bf8"))  { load(h.data()); dpas_case<float, uint8_t, uint8_t, DA::bf8, DA::bf8, 256, 512>(c, "dpas_bf8", 8192); }
  if (want("dpas_e2m1")) { load(h.data()); dpas_case<float, uint8_t, uint8_t, DA::e2m1, DA::e2m1, 256, 512>(c, "dpas_e2m1", 16384); }
  if (want("pair_hf8"))  { load(h.data()); pair_case<float, uint8_t, uint8_t, DA::hf8, DA::hf8, 256, 512>(c, "pair_hf8", 8192); }
  if (want("pair_e2m1")) { load(h.data()); pair_case<float, uint8_t, uint8_t, DA::e2m1, DA::e2m1, 256, 512>(c, "pair_e2m1", 16384); }
  if (want("bdpas_bf16")) { load(hb16.data()); bdpas_case<bf16, bf16, DA::bf16, DA::bf16, 128, 256, 8, 16>(c, "bdpas_bf16", 4096); }
  if (want("bdpas_hf8"))  { load(h.data()); bdpas_case<uint8_t, uint8_t, DA::hf8, DA::hf8, 256, 512, 8, 16>(c, "bdpas_hf8", 8192); }
  if (want("bdpas_e2m1")) { load(h.data()); bdpas_case<uint8_t, uint8_t, DA::e2m1, DA::e2m1, 256, 512, 16, 32>(c, "bdpas_e2m1", 16384); }
  if (want("bpair_bf16")) { load(hb16.data()); bpair_case<bf16, bf16, DA::bf16, DA::bf16, 128, 256, 8, 16>(c, "bpair_bf16", 4096); }
  if (want("bpair_hf8"))  { load(h.data()); bpair_case<uint8_t, uint8_t, DA::hf8, DA::hf8, 256, 512, 8, 16>(c, "bpair_hf8", 8192); }
  if (want("bpair_e2m1")) { load(h.data()); bpair_case<uint8_t, uint8_t, DA::e2m1, DA::e2m1, 256, 512, 16, 32>(c, "bpair_e2m1", 16384); }
#endif
  if (want("xve_fp32")) {
    std::vector<float> hf(64, 0.999f); c.q.memcpy(c.a, hf.data(), 256).wait();
    xve_one<8, float, 16>(c, "xve_fp32"); xve_one<16, float, 16>(c, "xve_fp32"); xve_one<8, float, 32>(c, "xve_fp32");
  }
  if (want("xve_fp16")) {
    std::vector<half> hh(128, half(0.999f)); c.q.memcpy(c.a, hh.data(), 256).wait();
    xve_one<8, half, 32>(c, "xve_fp16"); xve_one<16, half, 32>(c, "xve_fp16"); xve_one<8, half, 64>(c, "xve_fp16");
  }
  free(c.a, c.q); free(c.b, c.q); free(c.s, c.q); free(c.n, c.q); free(c.out, c.q);
  return 0;
}
