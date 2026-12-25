// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// In-kernel TP2 all-reduce through a peer mailbox (PCIe P2P push), the protocol of the
// mono decode kernels, reduced to a self-contained demo.
//
// One process, two GPUs in one SYCL context with peer access. Each rank launches the same
// kernel: 32 WG x 512 work-items, WG w owns rows [w*64, w*64+64) of a HID-wide fp32 vector.
// The first 64 work-items of every WG
//   1. push their row's value into the PEER's mailbox (one contiguous 64-word block per WG),
//   2. poll their OWN mailbox word until the tag of this call appears in both 32-bit halves,
//   3. add the two values in rank order (rank0 + rank1 on both ranks -> bitwise equal outputs).
// Mailbox word (8 B) = [tag16 | hi16(value)] [tag16 | lo16(value)]: a peer write that lands as two
// 4-byte halves can never match (see references/protocol.md). The wait is bounded by the
// sub-group clock; a timeout is counted instead of hanging.
//
// Two mailbox slots, chosen by tag parity: a rank writes tag t+1 only after it received the peer's
// tag t, and the peer sent t only after it had read our t-1, so slot (t+1)&1 is free again. With one
// slot, a fast rank's next write can overwrite a word the peer has not read yet (lost word -> the
// peer waits forever; the bounded wait turns that into a counted timeout).
//
// usage: ./p2p_allreduce_demo [iters=500] [mode=1] [reps=64]
//   every launch does `reps` back-to-back all-reduces of the same 2048 rows (tags call*reps+k).
//   mode 1: all-reduce with dual 16-bit tags; mode 0: same kernel without communication;
//   mode 2: legacy word (value | tag<<32), no protection against torn writes.
//   per all-reduce cost ~= (us per launch at reps=R - us per launch at reps=1) / (R - 1).
// prints per-launch wall time (both ranks in flight), timeouts, wrong values, rank0 == rank1.
#include <sycl/sycl.hpp>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace syclex = sycl::ext::oneapi::experimental;
constexpr int HID = 2048, NWG = 32, WGS = 512, ROWS = 64;
constexpr uint64_t WAIT_CYCLES = 1ull << 33;  // ~3 s at ~2.8 GHz sub-group clock

using mb_ref = sycl::atomic_ref<uint64_t, sycl::memory_order::relaxed, sycl::memory_scope::system,
                                sycl::access::address_space::global_space>;
using u32_ref = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                 sycl::access::address_space::global_space>;

inline uint64_t mb_word(uint32_t v, uint32_t tag) {
  const uint64_t t = tag & 0xffffu;
  return (t << 48) | ((uint64_t)(v >> 16) << 32) | (t << 16) | (v & 0xffffu);
}
inline bool mb_match(uint64_t w, uint32_t tag) {
  const uint32_t t = tag & 0xffffu;
  return (uint32_t)(w >> 48) == t && ((uint32_t)(w >> 16) & 0xffffu) == t;
}
inline uint32_t mb_val(uint64_t w) { return ((uint32_t)(w >> 32) << 16) | ((uint32_t)w & 0xffffu); }

// the value rank r contributes for row i at call c (exactly representable, so sums are exact)
inline float contrib(uint32_t c, int i, int r) { return (float)((c * 7u + (uint32_t)i * 3u + (uint32_t)r) & 1023u); }

int main(int argc, char** argv) {
  const int iters = argc > 1 ? atoi(argv[1]) : 500;
  const int mode = argc > 2 ? atoi(argv[2]) : 1;
  const int reps = argc > 3 ? atoi(argv[3]) : 64;
  auto devs = sycl::device::get_devices(sycl::info::device_type::gpu);
  if (devs.size() < 2) { printf("need 2 GPUs, found %zu\n", devs.size()); return 1; }
  namespace pa = sycl::ext::oneapi;
  printf("peer access 0->1 %d 1->0 %d, peer atomics 0->1 %d\n",
         (int)devs[0].ext_oneapi_can_access_peer(devs[1], pa::peer_access::access_supported),
         (int)devs[1].ext_oneapi_can_access_peer(devs[0], pa::peer_access::access_supported),
         (int)devs[0].ext_oneapi_can_access_peer(devs[1], pa::peer_access::atomics_supported));
  devs[0].ext_oneapi_enable_peer_access(devs[1]);
  devs[1].ext_oneapi_enable_peer_access(devs[0]);
  sycl::context ctx({devs[0], devs[1]});
  sycl::queue q[2] = {sycl::queue(ctx, devs[0], sycl::property::queue::in_order()),
                      sycl::queue(ctx, devs[1], sycl::property::queue::in_order())};
  uint64_t* mbox[2]; float* out[2]; uint32_t* stat[2];
  for (int r = 0; r < 2; ++r) {
    mbox[r] = sycl::malloc_device<uint64_t>(2 * HID, q[r]);
    out[r] = sycl::malloc_device<float>(HID, q[r]);
    stat[r] = sycl::malloc_device<uint32_t>(4, q[r]);
    q[r].memset(mbox[r], 0, 2 * HID * 8).wait();  // cleared once; tags start at 1 and only grow
    q[r].memset(stat[r], 0, 16).wait();
  }
  auto launch = [&](int r, uint32_t call) {
    uint64_t* mine = mbox[r]; uint64_t* peer = mbox[1 - r]; float* o = out[r]; uint32_t* st = stat[r];
    q[r].parallel_for(sycl::nd_range<1>(NWG * WGS, WGS), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      const int lid = it.get_local_linear_id();
      if (lid >= ROWS) return;
      const int row = it.get_group(0) * ROWS + lid;
      float acc = 0.f;  // chain the reps so none can be skipped
      for (int k = 0; k < reps; ++k) {
        const uint32_t tag = call * (uint32_t)reps + (uint32_t)k;
        const float v = contrib(tag, row, r) + (acc != acc ? 1.f : 0.f);
        if (mode == 0) { acc = v + contrib(tag, row, 1 - r); continue; }
        const int slot = (tag & 1u) * HID + row;
        const uint32_t bits = sycl::bit_cast<uint32_t>(v);
        const uint64_t w = mode == 1 ? mb_word(bits, tag) : (((uint64_t)tag << 32) | bits);
        mb_ref(peer[slot]).store(w);  // posted PCIe write into the peer's memory
        const uint64_t t0 = syclex::clock<syclex::clock_scope::sub_group>();
        uint64_t g;
        bool ok = true;
        for (uint32_t n = 1;; ++n) {  // poll own memory only (reading peer memory is a round trip)
          g = mb_ref(mine[slot]).load();
          if (mode == 1 ? mb_match(g, tag) : (uint32_t)(g >> 32) == tag) break;
          if ((n & 255u) == 0 && syclex::clock<syclex::clock_scope::sub_group>() - t0 > WAIT_CYCLES) { ok = false; break; }
        }
        if (!ok) u32_ref(st[0]).fetch_add(1u);
        const float pv = sycl::bit_cast<float>(mode == 1 ? mb_val(g) : (uint32_t)g);
        if (pv != contrib(tag, row, 1 - r)) u32_ref(st[1]).fetch_add(1u);
        acc = r == 0 ? v + pv : pv + v;  // fixed order: rank0 + rank1 on both ranks
      }
      o[row] = acc;
    });
  };
  uint32_t call = 0;
  for (int i = 0; i < 20; ++i) { ++call; launch(1, call); launch(0, call); }  // warmup, both in flight
  q[0].wait(); q[1].wait();
  auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < iters; ++i) { ++call; launch(1, call); launch(0, call); }
  q[0].wait(); q[1].wait();
  const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
  std::vector<float> h[2] = {std::vector<float>(HID), std::vector<float>(HID)};
  uint32_t s[2][4];
  int wrong = 0;
  for (int r = 0; r < 2; ++r) {
    q[r].memcpy(h[r].data(), out[r], HID * 4).wait();
    q[r].memcpy(s[r], stat[r], 16).wait();
    const uint32_t last = call * (uint32_t)reps + (uint32_t)reps - 1u;
    for (int i = 0; i < HID; ++i) wrong += h[r][i] != contrib(last, i, 0) + contrib(last, i, 1);
  }
  const bool same = std::memcmp(h[0].data(), h[1].data(), HID * 4) == 0;
  printf("mode %d reps %d iters %d: %.2f us per launch | timeouts %u %u | wrong peer values %u %u | final rows wrong %d | rank0==rank1 %s\n",
         mode, reps, iters, us, s[0][0], s[1][0], s[0][1], s[1][1], wrong, same ? "yes" : "NO");
  return (s[0][0] | s[1][0] | s[0][1] | s[1][1] | wrong) == 0 && same ? 0 : 2;
}
