// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// DRAM read-bandwidth variants (ESIMD block loads), companion to bw_sweep_probe.
// Each thread streams BYTES_PER_LOAD-byte block loads over a contiguous
// chunk; variants differ in load size, L1/L3 cache hints, and threads.
//
// Build: icpx -fsycl -O3 -fsycl-targets=<target> bw_esimd_read_probe.cpp -o bw_esimd_read_probe
// Run:   [BW_MODE=read|write|copy] ./bw_esimd_read_probe [GiB=4] [threads-per-EU ...]
//        (copy counts read + written bytes)
// Output: "RESULT <variant> threads=<n> <GB/s>"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace sycl;
namespace esimd = sycl::ext::intel::esimd;
using esimd::simd;

// HINT: 0 = default, 1 = L1 uncached / L3 cached, 2 = L1 streaming / L3 uncached
// IL = 1: interleaved -- step k of thread t reads block (k * threads + t), so
// neighbouring threads read neighbouring blocks at the same time. IL = 0:
// each thread streams its own contiguous chunk (chunk starts are a large
// power-of-two apart, which piles all threads onto the same DRAM channels).
template <int BYTES, int UNROLL, int HINT, int IL = 1>
struct ReadK {
  const uint32_t* src; uint32_t* sink; size_t per_thread_u32; size_t threads;
  void operator()(id<1> idx) const SYCL_ESIMD_KERNEL {
    constexpr int N = BYTES / 4;
    const uint32_t* p = IL ? src + idx[0] * N : src + idx[0] * per_thread_u32;
    const size_t step = IL ? (size_t)N * threads : N;   // u32 between this thread's blocks
    simd<uint32_t, N> acc = 0;
    for (size_t blk = 0; blk < per_thread_u32 / N; blk += UNROLL) {
#pragma unroll
      for (int u = 0; u < UNROLL; u++) {
        const size_t o = (blk + u) * step;
        simd<uint32_t, N> v;
        if constexpr (HINT == 0) {
          v = esimd::block_load<uint32_t, N>(p + o);
        } else if constexpr (HINT == 1) {
          esimd::properties props{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                  esimd::cache_hint_L2<esimd::cache_hint::cached>,
                                  esimd::alignment<64>};
          v = esimd::block_load<uint32_t, N>(p + o, props);
        } else {
          esimd::properties props{esimd::cache_hint_L1<esimd::cache_hint::streaming>,
                                  esimd::cache_hint_L2<esimd::cache_hint::uncached>,
                                  esimd::alignment<64>};
          v = esimd::block_load<uint32_t, N>(p + o, props);
        }
        acc ^= v;
      }
    }
    // Fold to 16 lanes and store them unconditionally. reduce<>(.., bit_xor)
    // is not a supported ESIMD reduction: with it IGC treated the result as
    // undefined and dropped every load (ISA had no sends, "88 TB/s").
    simd<uint32_t, 16> r = acc.template select<16, 1>(0);
#pragma unroll
    for (int k = 1; k < N / 16; k++) r ^= acc.template select<16, 1>(16 * k);
    r.copy_to(sink + (idx[0] % 65536) * 16);
  }
};

// Write (MODE 1) and copy (MODE 2) with the same interleaved layout.
// Stores use L1 uncached / L3 write-back when HINT = 1.
template <int MODE, int BYTES, int UNROLL, int HINT>
struct WriteK {
  const uint32_t* src; uint32_t* dst; size_t per_thread_u32; size_t threads;
  void operator()(id<1> idx) const SYCL_ESIMD_KERNEL {
    constexpr int N = BYTES / 4;
    const size_t step = (size_t)N * threads, base = idx[0] * N;
    simd<uint32_t, N> v(idx[0]);
    for (size_t blk = 0; blk < per_thread_u32 / N; blk += UNROLL) {
#pragma unroll
      for (int u = 0; u < UNROLL; u++) {
        const size_t o = base + (blk + u) * step;
        if constexpr (MODE == 2) {
          if constexpr (HINT == 1) {
            esimd::properties lp{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                 esimd::cache_hint_L2<esimd::cache_hint::cached>, esimd::alignment<64>};
            v = esimd::block_load<uint32_t, N>(src + o, lp);
          } else {
            v = esimd::block_load<uint32_t, N>(src + o);
          }
        }
        if constexpr (HINT == 1) {
          esimd::properties sp{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                               esimd::cache_hint_L2<esimd::cache_hint::write_back>, esimd::alignment<64>};
          esimd::block_store<uint32_t, N>(dst + o, v, sp);
        } else {
          esimd::block_store<uint32_t, N>(dst + o, v);
        }
      }
    }
  }
};

template <int MODE, int BYTES, int UNROLL, int HINT>
void run_w(queue& q, const uint32_t* src, uint32_t* dst, size_t total_bytes, size_t threads, const char* name) {
  size_t per = total_bytes / 4 / threads;
  per -= per % ((BYTES / 4) * UNROLL);
  auto f = [&] { return q.parallel_for(range<1>(threads), WriteK<MODE, BYTES, UNROLL, HINT>{src, dst, per, threads}); };
  for (int i = 0; i < 3; i++) f().wait();
  std::vector<double> t;
  for (int i = 0; i < 9; i++) {
    auto e = f(); e.wait();
    t.push_back((e.template get_profiling_info<sycl::info::event_profiling::command_end>() -
                 e.template get_profiling_info<sycl::info::event_profiling::command_start>()) * 1e-9);
  }
  std::sort(t.begin(), t.end());
  double bytes = (double)per * 4 * threads * (MODE == 2 ? 2 : 1);
  printf("RESULT %-24s threads=%-6zu %8.1f GB/s\n", name, threads, bytes / t[4] / 1e9);
  fflush(stdout);
}

template <int BYTES, int UNROLL, int HINT, int IL = 1>
void run(queue& q, const uint32_t* src, uint32_t* sink, size_t total_bytes, size_t threads, const char* name) {
  size_t per = total_bytes / 4 / threads;
  per -= per % ((BYTES / 4) * UNROLL);
  auto f = [&] { return q.parallel_for(range<1>(threads), ReadK<BYTES, UNROLL, HINT, IL>{src, sink, per, threads}); };
  for (int i = 0; i < 3; i++) f().wait();
  std::vector<double> t;
  for (int i = 0; i < 9; i++) {
    auto e = f(); e.wait();
    t.push_back((e.template get_profiling_info<sycl::info::event_profiling::command_end>() -
                 e.template get_profiling_info<sycl::info::event_profiling::command_start>()) * 1e-9);
  }
  std::sort(t.begin(), t.end());
  double bytes = (double)per * 4 * threads;
  printf("RESULT %-24s threads=%-6zu %8.1f GB/s\n", name, threads, bytes / t[4] / 1e9);
  fflush(stdout);
}

int main(int argc, char** argv) {
  size_t gib = argc > 1 ? atoi(argv[1]) : 4;
  queue q(gpu_selector_v, property::queue::enable_profiling());
  size_t total = gib << 30;
  auto* src = malloc_device<uint32_t>(total / 4, q);
  auto* sink = malloc_device<uint32_t>(1 << 20, q);
  q.memset(src, 1, total).wait();
  int eus = q.get_device().get_info<sycl::info::device::max_compute_units>();
  // Fewer, wider streams won on an internal platform; sweep down to 1 thread per EU.
  std::string mode = getenv("BW_MODE") ? getenv("BW_MODE") : "read";
  std::vector<size_t> mults = {1, 2, 3, 4, 6, 8, 16, 32};
  if (argc > 2) { mults.clear(); for (int i = 2; i < argc; i++) mults.push_back(atoi(argv[i])); }
  uint32_t* dst = mode == "read" ? nullptr : malloc_device<uint32_t>(total / 4, q);
  for (size_t mult : mults) {
    size_t th = (size_t)eus * mult;
    if (mode == "read") {
      run<512, 2, 1, 0>(q, src, sink, total, th, "chunk_blk512x2_L1uc");
      run<512, 2, 0>(q, src, sink, total, th, "il_blk512x2_default");
      run<512, 1, 1>(q, src, sink, total, th, "il_blk512x1_L1uc_L3c");
      run<512, 2, 1>(q, src, sink, total, th, "il_blk512x2_L1uc_L3c");
      run<512, 4, 1>(q, src, sink, total, th, "il_blk512x4_L1uc_L3c");
      run<512, 8, 1>(q, src, sink, total, th, "il_blk512x8_L1uc_L3c");
      run<512, 2, 2>(q, src, sink, total, th, "il_blk512x2_L1st_L3uc");
    } else if (mode == "write") {
      run_w<1, 512, 2, 0>(q, src, dst, total, th, "write_blk512x2_default");
      run_w<1, 512, 2, 1>(q, src, dst, total, th, "write_blk512x2_L1uc_wb");
      run_w<1, 512, 4, 1>(q, src, dst, total, th, "write_blk512x4_L1uc_wb");
    } else {
      run_w<2, 512, 2, 0>(q, src, dst, total, th, "copy_blk512x2_default");
      run_w<2, 512, 2, 1>(q, src, dst, total, th, "copy_blk512x2_hint");
      run_w<2, 512, 4, 1>(q, src, dst, total, th, "copy_blk512x4_hint");
    }
  }
  if (dst) free(dst, q);
  free(src, q); free(sink, q);
  return 0;
}
