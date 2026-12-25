// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// cross-card probe: peer access caps, then ping-pong latency with system-scope stores
// rank r kernel (1 WG): for i: write data+flag into PEER memory, wait own flag == i
#include <sycl/sycl.hpp>
#include <cstdio>
#include <chrono>
#include <thread>
using namespace sycl;
namespace pa = sycl::ext::oneapi;
int main(int argc, char** argv) {
  int iters = argc > 1 ? atoi(argv[1]) : 1000;
  int mode = argc > 2 ? atoi(argv[2]) : 0;  // 0 = push (remote store + local poll), 1 = pull (local store + remote poll)
  auto devs = device::get_devices(info::device_type::gpu);
  printf("ndev %zu\n", devs.size());
  if (devs.size() < 2) return 1;
  device d0 = devs[0], d1 = devs[1];
  printf("access %d %d atomics %d %d\n",
         (int)d0.ext_oneapi_can_access_peer(d1, pa::peer_access::access_supported),
         (int)d1.ext_oneapi_can_access_peer(d0, pa::peer_access::access_supported),
         (int)d0.ext_oneapi_can_access_peer(d1, pa::peer_access::atomics_supported),
         (int)d1.ext_oneapi_can_access_peer(d0, pa::peer_access::atomics_supported));
  d0.ext_oneapi_enable_peer_access(d1);
  d1.ext_oneapi_enable_peer_access(d0);
  context ctx({d0, d1});
  queue q0(ctx, d0, property::queue::in_order()), q1(ctx, d1, property::queue::in_order());
  const int N = argc > 3 ? atoi(argv[3]) : 2048;
  const int FEN = argc > 4 ? atoi(argv[4]) : 2;  // 0 none, 1 device-scope, 2 system-scope release fence
  float* buf0 = malloc_device<float>(N > 0 ? N : 1, q0);
  float* buf1 = malloc_device<float>(N > 0 ? N : 1, q1);
  unsigned* f0 = malloc_device<unsigned>(64, q0);
  unsigned* f1 = malloc_device<unsigned>(64, q1);
  q0.memset(f0, 0, 256).wait(); q1.memset(f1, 0, 256).wait();
  q0.memset(buf0, 0, 4).wait(); q1.memset(buf1, 0, 4).wait();
  auto launch = [&](queue& q, int rank, float* mine, float* peer, unsigned* fmine, unsigned* fpeer, unsigned* err) {
    return q.parallel_for(nd_range<1>(512, 512), [=](nd_item<1> it) {
      int l = it.get_local_id(0);
      for (int i = 1; i <= iters; i++) {
        // rank 0 sends first, rank 1 replies: one round trip per iteration
        if (rank == 1 || true) {}
        auto send = [&]() {
          for (int k = l; k < N; k += 512) {
            if (mode == 0) peer[k] = (float)(i * 4096 + k + rank);  // push into peer memory
            else mine[k] = (float)(i * 4096 + k + rank);
          }
          if (FEN == 2) atomic_fence(memory_order::release, memory_scope::system);
          else if (FEN == 1) atomic_fence(memory_order::release, memory_scope::device);
          group_barrier(it.get_group());
          if (l == 0) {
            if (mode == 0) atomic_ref<unsigned, memory_order::relaxed, memory_scope::system>(fpeer[0]).store(i, memory_order::release);
            else atomic_ref<unsigned, memory_order::relaxed, memory_scope::system>(fmine[1]).store(i, memory_order::release);
          }
        };
        auto recv = [&]() {
          if (l == 0) {
            if (mode == 0) { auto a = atomic_ref<unsigned, memory_order::relaxed, memory_scope::system>(fmine[0]); while (a.load(memory_order::acquire) < (unsigned)i) {} }
            else { auto a = atomic_ref<unsigned, memory_order::relaxed, memory_scope::system>(fpeer[1]); while (a.load(memory_order::acquire) < (unsigned)i) {} }
          }
          group_barrier(it.get_group());
          atomic_fence(memory_order::acquire, memory_scope::system);
          float s = 0;
          for (int k = l; k < N; k += 512) {
            float v = mode == 0 ? mine[k] : peer[k];
            if (v != (float)(i * 4096 + k + (1 - rank))) s += 1;
          }
          if (s != 0) atomic_ref<unsigned, memory_order::relaxed, memory_scope::device>(err[0]).fetch_add(1);
        };
        if (rank == 0) { send(); recv(); } else { recv(); send(); }
      }
    });
  };
  unsigned* e0 = malloc_device<unsigned>(1, q0); unsigned* e1 = malloc_device<unsigned>(1, q1);
  q0.memset(e0, 0, 4).wait(); q1.memset(e1, 0, 4).wait();
  // warm (both must be in flight concurrently)
  auto t0 = std::chrono::steady_clock::now();
  auto ev1 = launch(q1, 1, buf1, buf0, f1, f0, e1);
  auto ev0 = launch(q0, 0, buf0, buf1, f0, f1, e0);
  ev0.wait(); ev1.wait();
  auto t1 = std::chrono::steady_clock::now();
  unsigned h0, h1; q0.memcpy(&h0, e0, 4).wait(); q1.memcpy(&h1, e1, 4).wait();
  
  printf("N %d fence %d mode %d iters %d wall %.1f us -> round trip %.3f us (one-way ~%.3f), errors %u %u\n", N, FEN, mode, iters,
         std::chrono::duration<double, std::micro>(t1 - t0).count(),
         std::chrono::duration<double, std::micro>(t1 - t0).count() / iters,
         std::chrono::duration<double, std::micro>(t1 - t0).count() / iters / 2, h0, h1);
  
  return 0;
}
