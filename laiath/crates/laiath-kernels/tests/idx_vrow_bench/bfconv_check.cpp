// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// bfconv_check.cpp: exhaustive check of k1v's x rounding (vrow, VROW_K1V=1) against the integer bf_round that k1,
// mrow/mrow2 and the m = 1 AR kernel (esimd_qwen4moe_idx_attn_decode.cpp) use.
//   k1v : simd<float,64>(simd<bfloat16,64>(x))           (hardware f32 -> bf16 RNE mov, then shl 16 back)
//   AR  : u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000 (integer RNE)
// All 2^32 f32 bit patterns are run through the device conversion (same compile flags as the engine's JIT
// spir64 laiath-kernels TUs: -O2 -fno-associative-math -fno-reciprocal-math -ffp-contract=off); the host compares
// the bits with the integer formula and classifies every mismatch (zero / denormal / normal / Inf / NaN input).
// Also checks run-to-run: the conversion is run twice for one chunk and the bits compared.
// Build: icpx -fsycl -O2 -std=c++20 -fno-associative-math -fno-reciprocal-math -ffp-contract=off bfconv_check.cpp -o bfc
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>
using namespace sycl::ext::intel::esimd;

static inline uint32_t bf_round_int(uint32_t u) { return (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u; }
static const char* cls_out(uint32_t u) {
  uint32_t e = (u >> 23) & 0xFF, f = u & 0x7FFFFF;
  if (e == 0) return f ? "denormal" : "zero";
  if (e == 0xFF) return f ? "nan" : "inf";
  return "normal";
}

int main() {
  sycl::queue q{sycl::gpu_selector_v};
  printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
  constexpr size_t CH = size_t(1) << 26;          // values per launch
  uint32_t* d = sycl::malloc_device<uint32_t>(CH, q);
  std::vector<uint32_t> h(CH), h2(CH);
  // counters [input class][output relation]
  const char* in_names[5] = {"zero", "denormal", "normal", "inf", "nan"};
  auto ci = [](uint32_t u) { uint32_t e = (u >> 23) & 0xFF, f = u & 0x7FFFFF;
    return e == 0 ? (f ? 1 : 0) : e == 0xFF ? (f ? 4 : 3) : 2; };
  uint64_t tot[5] = {}, mis[5] = {};
  // mismatch kinds per class: key = "<sw out class>-><hw out class>"
  struct Kind { int c; char k[40]; uint64_t n; uint32_t ex_in, ex_sw, ex_hw; };
  std::vector<Kind> kinds;
  bool r2r_ok = true;
  for (uint64_t base = 0; base < (uint64_t(1) << 32); base += CH) {
    uint32_t b0 = (uint32_t)base;
    for (int rep = 0; rep < (base == 0 ? 2 : 1); ++rep) {
      q.parallel_for(sycl::range<1>(CH / 64), [=](sycl::id<1> i) SYCL_ESIMD_KERNEL {
        simd<uint32_t, 64> u(b0 + (uint32_t)i[0] * 64u, 1u);
        simd<float, 64> x = u.template bit_cast_view<float>();
        simd<float, 64> y = simd<float, 64>(simd<sycl::ext::oneapi::bfloat16, 64>(x));
        simd<uint32_t, 64> o = y.template bit_cast_view<uint32_t>();
        block_store<uint32_t, 64>(d + (size_t)i[0] * 64, o);
      }).wait();
      q.memcpy(rep ? h2.data() : h.data(), d, CH * 4).wait();
    }
    if (base == 0 && memcmp(h.data(), h2.data(), CH * 4) != 0) r2r_ok = false;
    for (size_t j = 0; j < CH; ++j) {
      uint32_t u = b0 + (uint32_t)j, sw = bf_round_int(u), hw = h[j];
      int c = ci(u); ++tot[c];
      if (sw == hw) continue;
      ++mis[c];
      char k[40]; snprintf(k, sizeof k, "%s->%s", cls_out(sw), cls_out(hw));
      bool f = false;
      for (auto& K : kinds) if (K.c == c && !strcmp(K.k, k)) { ++K.n; f = true; break; }
      if (!f) { Kind K{c, {}, 1, u, sw, hw}; strcpy(K.k, k); kinds.push_back(K); }
    }
  }
  printf("r2r (first chunk twice): %s\n", r2r_ok ? "bitwise identical" : "DIFFERENT");
  for (int c = 0; c < 5; ++c)
    printf("input %-8s total %11llu  mismatch %11llu\n", in_names[c], (unsigned long long)tot[c], (unsigned long long)mis[c]);
  for (auto& K : kinds)
    printf("  %-8s int(sw)->hw %-22s n=%11llu  e.g. in=0x%08x sw=0x%08x hw=0x%08x\n", in_names[K.c], K.k,
           (unsigned long long)K.n, K.ex_in, K.ex_sw, K.ex_hw);
  // identical-on-finite-normal check (the only class real activations hit)
  printf("RESULT finite_normal_and_zero_match=%s\n", (mis[0] == 0 && mis[2] == 0) ? "YES" : "NO");
  sycl::free(d, q);
  return 0;
}
