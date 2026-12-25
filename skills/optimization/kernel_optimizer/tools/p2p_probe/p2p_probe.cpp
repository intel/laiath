// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// p2p_probe.cpp -- multi-GPU PCIe probe for director_agent's TP preflight (platform.tp).
//
//   usage: ZE_AFFINITY_MASK=<gpu_ids in rank order> ./p2p_probe.exe [MB=256] [reps=10]
//
// One process, one SYCL context over every visible Level Zero GPU (the TP golden ULT's setup).
// Per device:   H2D / D2H copy bandwidth from pinned host memory (the card's PCIe link health).
// Per ordered pair (r -> s):
//   * peer access (access / atomics supported), enabled both ways;
//   * kernel peer-WRITE bandwidth: a kernel on r stores MB megabytes into s's memory (16 B/item);
//   * one-way latency: ping-pong of a flag pushed into the peer's memory, own memory polled,
//     system-scope release/acquire, round trip / 2;
//   * kernel peer-READ check: a kernel on r loads a pattern from s's memory -- OK or WRONG;
//   * copy-engine peer copy check: q_r.memcpy(s's buffer <- r's buffer) -- OK or WRONG, and GB/s.
// Lines:
//   P2P_PROBE_DEVICES=<n>
//   P2P_PROBE_H2D: dev=<r> h2d_gbps=<x> d2h_gbps=<x>
//   P2P_PROBE_PAIR: <r>-><s> access=<0|1> atomics=<0|1> write_gbps=<x> oneway_us=<x> read=<OK|WRONG> copy=<OK|WRONG> copy_gbps=<x>
//   P2P_PROBE_MIN_WRITE_GBPS=<x>  P2P_PROBE_MAX_ONEWAY_US=<x>  P2P_PROBE_MIN_H2D_GBPS=<x>
// Reference values: multi-gpu-tp-kernel-testing/references/preflight.md. read= / copy= differ by
// box: 2x B70 with driver 25.44 returned zeros for kernel loads of peer memory (read=WRONG),
// 2x B70 with driver 25.48 read correctly. This probe is ONE process with SYCL peer access;
// the golden ULT and serving map peer memory through Level Zero IPC (checked by the TP ULT at
// start-up). Peer stores worked everywhere: a TP candidate must push, never pull.
#include <sycl/sycl.hpp>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
using namespace sycl;
namespace pa = sycl::ext::oneapi;

static double secs(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
  return std::chrono::duration<double>(b - a).count();
}
using sys_u32 = atomic_ref<unsigned, memory_order::relaxed, memory_scope::system, access::address_space::global_space>;

int main(int argc, char** argv) {
  const size_t MB = argc > 1 ? (size_t)atoi(argv[1]) : 256;
  const int reps = argc > 2 ? atoi(argv[2]) : 10;
  std::vector<device> devs;
  for (auto& d : device::get_devices(info::device_type::gpu))
    if (d.get_backend() == backend::ext_oneapi_level_zero) devs.push_back(d);
  const int n = (int)devs.size();
  printf("P2P_PROBE_DEVICES=%d\n", n);
  if (n < 1) return 1;
  for (int r = 0; r < n; ++r)
    for (int s = 0; s < n; ++s)
      if (r != s && devs[r].ext_oneapi_can_access_peer(devs[s], pa::peer_access::access_supported))
        devs[r].ext_oneapi_enable_peer_access(devs[s]);
  context ctx(devs);
  std::vector<queue> q;
  for (int r = 0; r < n; ++r) q.emplace_back(ctx, devs[r], property::queue::in_order());

  const size_t bytes = MB << 20, n16 = bytes / 16;
  std::vector<uint4*> buf(n);
  for (int r = 0; r < n; ++r) { buf[r] = malloc_device<uint4>(n16, q[r]); q[r].memset(buf[r], 0, bytes).wait(); }
  char* host = malloc_host<char>(bytes, ctx);
  memset(host, 1, bytes);

  double min_h2d = 1e30;
  for (int r = 0; r < n; ++r) {
    q[r].memcpy(buf[r], host, bytes).wait();
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) q[r].memcpy(buf[r], host, bytes);
    q[r].wait();
    auto t1 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) q[r].memcpy(host, buf[r], bytes);
    q[r].wait();
    auto t2 = std::chrono::steady_clock::now();
    double h2d = reps * bytes / secs(t0, t1) / 1e9, d2h = reps * bytes / secs(t1, t2) / 1e9;
    min_h2d = std::min(min_h2d, h2d);
    printf("P2P_PROBE_H2D: dev=%d h2d_gbps=%.2f d2h_gbps=%.2f\n", r, h2d, d2h);
  }

  double min_w = 1e30, max_lat = 0.0;
  unsigned* flags[64] = {};
  for (int r = 0; r < n && r < 64; ++r) { flags[r] = malloc_device<unsigned>(16, q[r]); q[r].memset(flags[r], 0, 64).wait(); }
  for (int r = 0; r < n; ++r)
    for (int s = 0; s < n; ++s) {
      if (r == s) continue;
      const int acc = devs[r].ext_oneapi_can_access_peer(devs[s], pa::peer_access::access_supported);
      const int atom = devs[r].ext_oneapi_can_access_peer(devs[s], pa::peer_access::atomics_supported);
      if (!acc) { printf("P2P_PROBE_PAIR: %d->%d access=0\n", r, s); min_w = 0; continue; }
      uint4* dst = buf[s];
      // write bandwidth
      q[r].parallel_for(range<1>(n16), [=](id<1> i) { dst[i] = uint4((unsigned)i, 1u, 2u, 3u); }).wait();
      auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < reps; ++i) q[r].parallel_for(range<1>(n16), [=](id<1> k) { dst[k] = uint4((unsigned)k, 1u, 2u, 3u); });
      q[r].wait();
      double wg = reps * bytes / secs(t0, std::chrono::steady_clock::now()) / 1e9;
      // read check: s writes a pattern into its own memory, r loads it into r's memory
      uint4* src = buf[s]; uint4* mine = buf[r];
      q[s].parallel_for(range<1>(1024), [=](id<1> i) { src[i] = uint4(7u, (unsigned)i, 9u, 11u); }).wait();
      q[r].parallel_for(range<1>(1024), [=](id<1> i) { mine[i] = src[i]; }).wait();
      uint4 h[2];
      q[r].memcpy(h, mine + 1000, sizeof(h)).wait();
      const bool rd = h[0].x() == 7u && h[0].y() == 1000u && h[1].y() == 1001u;
      // copy-engine peer copy: r's buffer -> s's buffer, checked on s
      q[r].parallel_for(range<1>(n16), [=](id<1> i) { mine[i] = uint4(5u, (unsigned)i, 6u, 8u); }).wait();
      auto c0 = std::chrono::steady_clock::now();
      q[r].memcpy(dst, mine, bytes).wait();
      double cg = bytes / secs(c0, std::chrono::steady_clock::now()) / 1e9;
      q[s].memcpy(h, dst + 4242, sizeof(h)).wait();
      const bool cp = h[0].x() == 5u && h[0].y() == 4242u && h[1].y() == 4243u;
      // one-way latency: r and s ping-pong a counter through each other's flag word
      const int iters = 2000;
      unsigned* fr = flags[r]; unsigned* fs = flags[s];
      q[r].memset(fr, 0, 64).wait(); q[s].memset(fs, 0, 64).wait();
      auto l0 = std::chrono::steady_clock::now();
      auto ea = q[r].single_task([=]() {
        for (unsigned i = 1; i <= (unsigned)iters; ++i) {
          sys_u32(fs[0]).store(i);                 // push into the peer
          unsigned spins = 0;
          while (sys_u32(fr[0]).load() != i && ++spins < (1u << 28)) {}
        }
      });
      auto eb = q[s].single_task([=]() {
        for (unsigned i = 1; i <= (unsigned)iters; ++i) {
          unsigned spins = 0;
          while (sys_u32(fs[0]).load() != i && ++spins < (1u << 28)) {}
          sys_u32(fr[0]).store(i);
        }
      });
      ea.wait(); eb.wait();
      double lat_us = secs(l0, std::chrono::steady_clock::now()) / iters / 2 * 1e6;  // includes launch, amortized
      unsigned last = 0; q[r].memcpy(&last, fr, 4).wait();
      const bool lat_ok = last == (unsigned)iters;
      printf("P2P_PROBE_PAIR: %d->%d access=%d atomics=%d write_gbps=%.2f oneway_us=%s%.2f read=%s copy=%s copy_gbps=%.2f\n",
             r, s, acc, atom, wg, lat_ok ? "" : "TIMEOUT:", lat_us, rd ? "OK" : "WRONG", cp ? "OK" : "WRONG", cg);
      min_w = std::min(min_w, wg);
      max_lat = std::max(max_lat, lat_ok ? lat_us : 1e9);
    }
  if (n < 2) { min_w = 0; }
  printf("P2P_PROBE_MIN_WRITE_GBPS=%.2f\nP2P_PROBE_MAX_ONEWAY_US=%.2f\nP2P_PROBE_MIN_H2D_GBPS=%.2f\n", min_w, max_lat, min_h2d);
  for (int r = 0; r < n; ++r) { free(buf[r], ctx); if (r < 64) free(flags[r], ctx); }
  free(host, ctx);
  return 0;
}
