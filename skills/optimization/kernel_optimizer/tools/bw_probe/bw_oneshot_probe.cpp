// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// One-shot DRAM read probe: every work-item issues exactly one vector load
// (no loop), so a launch is millions of short threads and the hardware
// thread dispatcher, not the kernel, keeps the memory system busy. This is
// the pattern of the fastest read kernels seen on Intel dGPUs; compare with
// bw_esimd_read_probe (few long-lived streaming threads).
//
// Build: icpx -fsycl -O3 -fsycl-targets=<target> bw_oneshot_probe.cpp -o bw_oneshot_probe
// Run:   ./bw_oneshot_probe [GiB=2]
// Output: "RESULT <variant> <GB/s>"

#include <sycl/sycl.hpp>
#include <algorithm>
#include <cstdio>
#include <vector>

using namespace sycl;

template <int SG, int VEC, int WG>
struct OneShot {
  const uint32_t* src; uint32_t* sink;
  [[sycl::reqd_sub_group_size(SG)]] void operator()(nd_item<1> it) const {
    using V = sycl::vec<uint32_t, VEC>;
    size_t i = it.get_global_id(0);
    V v = reinterpret_cast<const V*>(src)[i];
    uint32_t x = v[0];
#pragma unroll
    for (int k = 1; k < VEC; k++) x ^= v[k];
    if (x == 0x9E3779B9u) sink[i & 1023] = x;   // never true for the fill pattern
  }
};

template <int SG, int VEC, int WG>
void run(queue& q, const uint32_t* src, uint32_t* sink, size_t bytes, const char* name) {
  size_t items = bytes / (VEC * 4);
  auto f = [&] { return q.parallel_for(nd_range<1>(items, WG), OneShot<SG, VEC, WG>{src, sink}); };
  for (int i = 0; i < 3; i++) f().wait();
  std::vector<double> t;
  for (int i = 0; i < 9; i++) {
    auto e = f(); e.wait();
    t.push_back((e.template get_profiling_info<sycl::info::event_profiling::command_end>() -
                 e.template get_profiling_info<sycl::info::event_profiling::command_start>()) * 1e-9);
  }
  std::sort(t.begin(), t.end());
  printf("RESULT %-28s %8.1f GB/s\n", name, bytes / t[4] / 1e9);
  fflush(stdout);
}

int main(int argc, char** argv) {
  size_t gib = argc > 1 ? atoi(argv[1]) : 2;
  queue q(gpu_selector_v, property::queue::enable_profiling());
  size_t bytes = gib << 30;
  auto* src = malloc_device<uint32_t>(bytes / 4, q);
  auto* sink = malloc_device<uint32_t>(1024, q);
  q.memset(src, 1, bytes).wait();
  run<32, 4, 256>(q, src, sink, bytes, "sg32_16B_wg256");
  run<16, 8, 256>(q, src, sink, bytes, "sg16_32B_wg256");
  run<16, 4, 256>(q, src, sink, bytes, "sg16_16B_wg256");
  run<32, 8, 256>(q, src, sink, bytes, "sg32_32B_wg256");
  run<16, 16, 256>(q, src, sink, bytes, "sg16_64B_wg256");
  run<32, 4, 1024>(q, src, sink, bytes, "sg32_16B_wg1024");
  run<16, 8, 512>(q, src, sink, bytes, "sg16_32B_wg512");
  run<32, 4, 128>(q, src, sink, bytes, "sg32_16B_wg128");
  free(src, q); free(sink, q);
  return 0;
}
