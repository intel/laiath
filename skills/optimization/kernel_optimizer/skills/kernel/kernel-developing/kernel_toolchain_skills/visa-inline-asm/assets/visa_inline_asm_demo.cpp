// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// vISA inline assembly in a SYCL (SIMT, sub-group 16) kernel: two patterns, each checked against plain C++.
//   1. per-lane LSC load with an explicit cache policy (here: stream through L1, do not allocate in L2/L3);
//   2. a vISA ALU op on named register aliases (.decl ... alias=<%N,0>).
// Build (pick the target that matches your GPU; the asm text differs only in the cache-policy field count):
//   icpx -fsycl -O3 -fsycl-targets=spir64_gen -Xs "-device bmg" visa_inline_asm_demo.cpp -o demo
//   (targets whose vISA wants one cache field per level: add -DKO_LSC_3LEVEL)
// Verify the generated ISA: IGC_ShaderDumpEnable=1 IGC_DumpToCustomDir=dump icpx ... ; grep -n "send\|load" dump/*.asm
#include <sycl/sycl.hpp>
#include <cstdint>
#include <cstdio>
#include <vector>

using u32x8 = uint32_t __attribute__((ext_vector_type(8)));
constexpr int SG = 16;

// Pattern 1: lane-private 32-byte load (8 dwords per lane) as ONE SIMD16 LSC message.
// Constraints: "=rw" = the whole register block holding the variable for all lanes (output),
// "rw" = same as input; the address is a per-lane 64-bit value.
template <bool STREAM>
inline u32x8 lane_load8(const uint32_t* p) {
  u32x8 v{};
#if defined(__SYCL_DEVICE_ONLY__)
  const uintptr_t a = reinterpret_cast<uintptr_t>(p);
#if defined(KO_LSC_3LEVEL)
  if constexpr (STREAM)
    asm volatile("{\n lsc_load.ugm.ca.uc.uc (M1, 16) %0:d32x8 flat[%1]:a64\n}\n" : "=rw"(v) : "rw"(a));
  else
    asm volatile("{\n lsc_load.ugm.ca.ca.ca (M1, 16) %0:d32x8 flat[%1]:a64\n}\n" : "=rw"(v) : "rw"(a));
#else
  if constexpr (STREAM)
    asm volatile("{\n lsc_load.ugm.ca.uc (M1, 16) %0:d32x8 flat[%1]:a64\n}\n" : "=rw"(v) : "rw"(a));
  else
    asm volatile("{\n lsc_load.ugm.ca.ca (M1, 16) %0:d32x8 flat[%1]:a64\n}\n" : "=rw"(v) : "rw"(a));
#endif
#else
  for (int j = 0; j < 8; j++) v[j] = p[j];  // host compile pass only
#endif
  return v;
}

// Pattern 2: c = a + b on the 8 x 16 = 128 dwords of a sub-group's u32x8 values, written in vISA.
// Each operand is re-declared as a flat 128-element UD variable aliasing the C++ variable's registers.
// Register layout: dword j of all 16 lanes is contiguous (SoA), so 16 elements per j; (M1, 16) handles
// one j at a time, and region offsets are given as (row, column) of the declared type.
inline u32x8 add_u32x8(u32x8 a, u32x8 b) {
  u32x8 c;
#if defined(__SYCL_DEVICE_ONLY__)
  asm volatile(
      "{\n"
      ".decl CA v_type=G type=UD num_elts=128 alias=<%0,0>\n"
      ".decl AA v_type=G type=UD num_elts=128 alias=<%1,0>\n"
      ".decl BA v_type=G type=UD num_elts=128 alias=<%2,0>\n"
      "add (M1, 16) CA(0,0)<1> AA(0,0)<1;1,0> BA(0,0)<1;1,0>\n"
      "add (M1, 16) CA(0,16)<1> AA(0,16)<1;1,0> BA(0,16)<1;1,0>\n"
      "add (M1, 16) CA(0,32)<1> AA(0,32)<1;1,0> BA(0,32)<1;1,0>\n"
      "add (M1, 16) CA(0,48)<1> AA(0,48)<1;1,0> BA(0,48)<1;1,0>\n"
      "add (M1, 16) CA(0,64)<1> AA(0,64)<1;1,0> BA(0,64)<1;1,0>\n"
      "add (M1, 16) CA(0,80)<1> AA(0,80)<1;1,0> BA(0,80)<1;1,0>\n"
      "add (M1, 16) CA(0,96)<1> AA(0,96)<1;1,0> BA(0,96)<1;1,0>\n"
      "add (M1, 16) CA(0,112)<1> AA(0,112)<1;1,0> BA(0,112)<1;1,0>\n"
      "}\n"
      : "=rw"(c)
      : "rw"(a), "rw"(b));
#else
  c = a + b;
#endif
  return c;
}

template <bool STREAM, bool ASM>
sycl::event run(sycl::queue& q, const uint32_t* in, const uint32_t* in2, uint32_t* out, size_t lanes) {
  return q.parallel_for(sycl::nd_range<1>(lanes, 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
    const size_t i = it.get_global_id(0);
    u32x8 a, b;
    if constexpr (ASM) {
      a = lane_load8<STREAM>(in + i * 8);
      b = lane_load8<STREAM>(in2 + i * 8);
    } else {
      for (int j = 0; j < 8; j++) { a[j] = in[i * 8 + j]; b[j] = in2[i * 8 + j]; }
    }
    u32x8 c = ASM ? add_u32x8(a, b) : a + b;
    for (int j = 0; j < 8; j++) out[i * 8 + j] = c[j];
  });
}

int main() {
  sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::enable_profiling{});
  const size_t lanes = size_t(1) << 22, n = lanes * 8;  // 2 x 128 MB in, 128 MB out
  uint32_t *a = sycl::malloc_device<uint32_t>(n, q), *b = sycl::malloc_device<uint32_t>(n, q),
           *c = sycl::malloc_device<uint32_t>(n, q), *r = sycl::malloc_device<uint32_t>(n, q);
  q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { a[i] = (uint32_t)i * 2654435761u; b[i] = (uint32_t)i ^ 0x5a5a5a5au; }).wait();
  run<false, false>(q, a, b, r, lanes).wait();
  std::vector<uint32_t> hr(n), hc(n);
  q.memcpy(hr.data(), r, n * 4).wait();
  auto check = [&](const char* name, sycl::event e) {
    e.wait();
    q.memcpy(hc.data(), c, n * 4).wait();
    size_t bad = 0;
    for (size_t i = 0; i < n; i++) bad += hc[i] != hr[i];
    double best = 1e30;
    for (int it = 0; it < 20; it++) {
      auto ev = name[0] == 's' ? run<true, true>(q, a, b, c, lanes) : name[0] == 'c' ? run<false, true>(q, a, b, c, lanes)
                                                                                    : run<false, false>(q, a, b, c, lanes);
      ev.wait();
      double us = (ev.get_profiling_info<sycl::info::event_profiling::command_end>() -
                   ev.get_profiling_info<sycl::info::event_profiling::command_start>()) * 1e-3;
      best = std::min(best, us);
    }
    std::printf("%-26s %s  %8.1f us  %7.1f GB/s\n", name, bad ? "FAIL" : "PASS", best, 3.0 * n * 4 / (best * 1e-6) / 1e9);
  };
  check("plain C++", run<false, false>(q, a, b, c, lanes));
  check("cached asm load + asm add", run<false, true>(q, a, b, c, lanes));
  check("stream asm load + asm add", run<true, true>(q, a, b, c, lanes));
  return 0;
}
