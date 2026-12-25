// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// tp2_gemv_allreduce_slot.cpp -- example kernel_slot.cpp for the TP golden ULT
// (workflow/knowledge/templates/kernel_ult_cpp/ult_framework_tp.cpp.template:
// one process per rank, cross-rank buffers through Level Zero IPC).
//
// Module: y[N] (fp32) = W[N, K] (fp16) x x[K] (fp16), row-parallel over TP ranks:
// rank r holds W_r = W[:, r*K/T:(r+1)*K/T] and x_r. Each rank computes its partial
// p_r[N] and the ranks all-reduce y = p_0 + p_1 INSIDE the same kernel:
//   * one kernel launch per rank per call (fusion_scope 'one_kernel' compliant);
//   * mailboxes from ult_tp_alloc_symmetric (each rank owns one, the peer
//     gets it mapped through IPC);
//   * a sub-group per row: dot product, then push the partial into the peer's
//     mailbox as two 32-bit words (16-bit value half | 16-bit epoch tag) -- a
//     torn 64-bit peer store cannot fake a match (in-kernel-p2p-allreduce,
//     references/protocol.md);
//   * poll the OWN mailbox only, bounded (spin limit -> NaN + fail flag);
//   * mailbox double-buffered by epoch parity (a fast rank may start call t+1
//     before the slow one read call t);
//   * sum in rank order on every rank -> byte-identical outputs across ranks.
// The epoch is a host counter passed as a kernel argument: fine in the ULT, NOT
// under graph capture (the recorded value replays unchanged) -- keep it in device
// memory there.
// TP2 only: with more ranks every sender needs its own mailbox region.
//
// Inputs (ult_config.h order): 0 = W shard [N, K/T] fp16, 1 = x shard [K/T] fp16.
// Output: 0 = y [N] fp32 (replicated: same on every rank).

#include <sycl/sycl.hpp>
#include <cstdint>
#include <vector>
#include "ult_config.h"

#ifndef TPX_N
#define TPX_N 4096
#endif
#ifndef TPX_KR
#define TPX_KR 2048          // K per rank
#endif
constexpr int SG = 16;        // sub-group size
constexpr int WG = 256;       // work-items per work-group -> 16 rows per WG
constexpr uint32_t SPIN_LIMIT = 1u << 26;

static uint32_t* g_own = nullptr;    // this rank's mailbox: 2 parities x N rows x 2 words
static uint32_t* g_peer = nullptr;   // the other rank's mailbox (IPC mapping)
static uint32_t* g_fail = nullptr;   // this rank's fail flag
static uint32_t g_epoch = 0;

using sys_atomic = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                                    sycl::memory_scope::system, sycl::access::address_space::global_space>;

int kernel_slot_tp_alloc_intermediates(sycl::queue& q, int rank, int world) {
  void* peers[ULT_TP];
  ult_tp_alloc_symmetric(sizeof(uint32_t) * 2 * TPX_N * 2, peers);   // collective
  g_own = static_cast<uint32_t*>(peers[rank]);
  g_peer = static_cast<uint32_t*>(peers[(rank + 1) % world]);       // TP2: the other rank
  g_fail = sycl::malloc_device<uint32_t>(1, q);
  q.memset(g_fail, 0, sizeof(uint32_t)).wait();
  return 2;
}

void kernel_slot_tp_free_intermediates(sycl::queue& q, int rank, int world) {
  (void)rank; (void)world;
  sycl::free(g_fail, q);   // the mailboxes belong to the framework
}

void kernel_slot_tp_run(sycl::queue& q, int rank, int world, void** dev_ptrs, int n) {
  (void)n; (void)world;
  ++g_epoch;                                       // same sequence on every rank
  const uint32_t tag = (g_epoch % 65535u) + 1u;   // never 0 (fresh memory is 0)
  const uint32_t par = g_epoch & 1u;
  const sycl::half* W = static_cast<const sycl::half*>(dev_ptrs[0]);
  const sycl::half* x = static_cast<const sycl::half*>(dev_ptrs[1]);
  float* y = static_cast<float*>(dev_ptrs[ULT_N_IN]);
  uint32_t* peer = g_peer;
  uint32_t* own = g_own;
  uint32_t* fail = g_fail;
  const int rk = rank;
  q.parallel_for(
      sycl::nd_range<1>(TPX_N / (WG / SG) * WG, WG),
      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        auto sg = it.get_sub_group();
        const int row = it.get_group(0) * (WG / SG) + sg.get_group_linear_id();
        const int lane = sg.get_local_linear_id();
        float acc = 0.f;
        // 8 contiguous halves (16 B) per lane per step: coalesced 256 B per sub-group
        const sycl::half* wr = W + (size_t)row * TPX_KR;
        for (int k = lane * 8; k < TPX_KR; k += SG * 8) {
          sycl::vec<sycl::half, 8> wv = *reinterpret_cast<const sycl::vec<sycl::half, 8>*>(wr + k);
          sycl::vec<sycl::half, 8> xv = *reinterpret_cast<const sycl::vec<sycl::half, 8>*>(x + k);
#pragma unroll
          for (int j = 0; j < 8; ++j) acc += (float)wv[j] * (float)xv[j];
        }
        acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
        const uint32_t bits = sycl::bit_cast<uint32_t>(acc);
        const uint32_t w_hi = (bits & 0xFFFF0000u) | tag, w_lo = (bits << 16) | tag;
        const size_t slot = ((size_t)par * TPX_N + row) * 2;
        // push: lanes 0 / 1 store the two words into the peer's mailbox (stores only)
        if (lane < 2) sys_atomic(peer[slot + lane]).store(lane == 0 ? w_hi : w_lo);
        // wait for the peer's words in the OWN mailbox, bounded
        uint32_t a = 0, b = 0, spins = 0;
        if (lane == 0) {
          do { a = sys_atomic(own[slot]).load(); b = sys_atomic(own[slot + 1]).load(); }
          while (((a & 0xFFFFu) != tag || (b & 0xFFFFu) != tag) && ++spins < SPIN_LIMIT);
        }
        a = sycl::group_broadcast(sg, a, 0);
        b = sycl::group_broadcast(sg, b, 0);
        const bool ok = (a & 0xFFFFu) == tag && (b & 0xFFFFu) == tag;
        const float other = sycl::bit_cast<float>((a & 0xFFFF0000u) | (b >> 16));
        // rank order on every rank: p0 + p1
        const float sum = rk == 0 ? acc + other : other + acc;
        if (lane == 0) {
          if (!ok) { y[row] = sycl::nan(0u); sys_atomic(*fail).store(1u); }
          else y[row] = sum;
        }
      });
}
