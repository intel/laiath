// SPDX-License-Identifier: Apache-2.0
// Byte-truth check of layout_b_loads.hpp: a random fp8 matrix [N][K] is stored as Layout-B (K rows
// of N bytes); one sub-group loads 16 / 32 / 64 columns x 32 K rows with ld_kcols / ld_kcols2 /
// ld_kcols4 and every lane's registers are compared with the bytes of its [N][K] row (16 B of K a
// uint4, byte j of dword i = K row 4i + j). Prints PASS / FAIL per helper.
#include <sycl/sycl.hpp>
#include <cstdio>
#include <cstdint>
#include <random>
#include <vector>
#include "layout_b_loads.hpp"

int main() {
  constexpr int N = 512, K = 2048;  // one w13 expert of the Qwen3.5 / 3.6 MoE at TP2
  sycl::queue q{sycl::gpu_selector_v};
  std::vector<uint8_t> nk((size_t)N * K), kn((size_t)K * N);
  std::mt19937 rng(3);
  for (auto& b : nk) b = (uint8_t)rng();
  for (int n = 0; n < N; ++n)
    for (int k = 0; k < K; ++k) kn[(size_t)k * N + n] = nk[(size_t)n * K + k];
  uint8_t* d = sycl::aligned_alloc_device<uint8_t>(64, kn.size(), q);
  q.memcpy(d, kn.data(), kn.size()).wait();
  const int n0 = 192, k0 = 1024;  // any 16-column / 32-row aligned block
  // out[helper][lane][tile][8 dwords]
  uint32_t* out = sycl::malloc_shared<uint32_t>(3 * 16 * 4 * 8, q);
  q.parallel_for(sycl::nd_range<1>(16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
     const int lane = it.get_sub_group().get_local_id()[0];
     auto put = [&](int h, int t, const sycl::uint4& lo, const sycl::uint4& hi) {
       uint32_t* o = out + ((h * 16 + lane) * 4 + t) * 8;
       for (int i = 0; i < 4; ++i) {
         o[i] = lo[i];
         o[4 + i] = hi[i];
       }
     };
     sycl::uint4 a, b, c, e;
     ld_kcols(a, b, d, N, K, n0, k0);
     put(0, 0, a, b);
     ld_kcols2(a, b, c, e, d, N, K, n0, k0);
     put(1, 0, a, b);
     put(1, 1, c, e);
     sycl::uint4 w[4][2];
     ld_kcols4(w, d, N, K, n0, k0);
     for (int t = 0; t < 4; ++t) put(2, t, w[t][0], w[t][1]);
   }).wait();
  const char* name[3] = {"ld_kcols  (16 cols)", "ld_kcols2 (32 cols)", "ld_kcols4 (64 cols)"};
  const int tiles[3] = {1, 2, 4};
  int bad_all = 0;
  for (int h = 0; h < 3; ++h) {
    int bad = 0;
    for (int lane = 0; lane < 16; ++lane)
      for (int t = 0; t < tiles[h]; ++t)
        for (int i = 0; i < 8; ++i) {
          const int n = n0 + 16 * t + lane;
          uint32_t want = 0;
          for (int j = 0; j < 4; ++j) want |= (uint32_t)nk[(size_t)n * K + k0 + 4 * i + j] << (8 * j);
          bad += out[((h * 16 + lane) * 4 + t) * 8 + i] != want;
        }
    printf("%s: %s (%d wrong dwords)\n", name[h], bad ? "FAIL" : "PASS", bad);
    bad_all += bad;
  }
  sycl::free(d, q);
  sycl::free(out, q);
  return bad_all ? 1 : 0;
}
