// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// MoE routing (sigmoid + bias + top-16 of 160 + renormalize, fp16 logits): the moe-routing skill's ESIMD kernel
// (one thread per token, 16 rounds of hmax32 over 5 x 32) vs a plain-SYCL sub-group kernel (KO: one sub-group per
// token, lane L owns experts L, L+16, ... (10 per lane), 16 rounds of lane-local argmax -> sub-group argmax by
// value then index; R tokens per sub-group in flight).
// Bytes / token = 160 x 2 (logits) + 16 x 8 (weights + ids); bias stays in cache.
// Build: icpx -fsycl -O3 -fsycl-targets=spir64_gen -Xs "-device cri" -I. -I<moe-routing>/assets moe_routing_bench.cpp
#include "utils.h"
#include "moe_sigmoid_topk.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

constexpr int E = 160, TOPK = 16, PL = E / 16;

sycl::event sg_route(sycl::queue& q, const sycl::half* logits, const float* bias, float* w, int* ids, int M) {
  const size_t ng = ((size_t)M + 7) / 8;  // 8 sub-groups (tokens) per work-group
  return q.parallel_for(sycl::nd_range<1>(ng * 128, 128), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
    auto sg = it.get_sub_group();
    const int lane = (int)sg.get_local_linear_id();
    const int tok = (int)(it.get_global_id(0) / 16);
    if (tok >= M) return;
    const sycl::half* row = logits + (size_t)tok * E;
    float s[PL];
#pragma unroll
    for (int j = 0; j < PL; j++) {
      const float x = (float)row[j * 16 + lane];
      s[j] = 1.f / (1.f + sycl::exp(-x)) + bias[j * 16 + lane];
    }
    float myw = 0.f; int myid = 0, sum_dummy = 0;
    float wsum = 0.f;
#pragma unroll
    for (int k = 0; k < TOPK; k++) {
      float bv = s[0]; int bj = 0;
#pragma unroll
      for (int j = 1; j < PL; j++) if (s[j] > bv) { bv = s[j]; bj = j; }
      int bid = bj * 16 + lane;
      // sub-group argmax (value, then lower id)
#pragma unroll
      for (int o = 8; o >= 1; o >>= 1) {
        const float ov = sycl::permute_group_by_xor(sg, bv, o);
        const int oi = sycl::permute_group_by_xor(sg, bid, o);
        if (ov > bv || (ov == bv && oi < bid)) { bv = ov; bid = oi; }
      }
      if ((bid & 15) == lane) {
#pragma unroll
        for (int j = 0; j < PL; j++) if (j == (bid >> 4)) s[j] = -INFINITY;
      }
      if (lane == k) { myw = bv; myid = bid; }
      wsum += bv;
    }
    (void)sum_dummy;
    w[(size_t)tok * TOPK + lane] = wsum > 0.f ? myw / wsum : myw;
    ids[(size_t)tok * TOPK + lane] = myid;
  });
}

int main() {
  sycl::queue q(sycl::gpu_selector_v, sycl::property_list{sycl::property::queue::in_order(), sycl::property::queue::enable_profiling()});
  std::mt19937 rng(3); std::normal_distribution<float> nd(0.f, 2.f);
  std::vector<float> hb(E); for (auto& x : hb) x = nd(rng) * 0.05f;
  float* bias = sycl::malloc_device<float>(E, q); q.memcpy(bias, hb.data(), E * 4).wait();
  for (int M : {1, 64, 1024, 4096, 16384, 65536}) {
    const int NC = std::max(2, (int)(96e6 / ((double)M * E * 2)));  // rotate > 3x L3
    const int NCc = std::min(NC, 64);
    std::vector<sycl::half> hl((size_t)M * E);
    for (auto& x : hl) x = (sycl::half)nd(rng);
    std::vector<sycl::half*> L(NCc);
    for (auto& p : L) { p = sycl::malloc_device<sycl::half>(hl.size(), q); q.memcpy(p, hl.data(), hl.size() * 2); }
    float* w = sycl::malloc_device<float>((size_t)M * TOPK, q); int* id = sycl::malloc_device<int>((size_t)M * TOPK, q);
    q.wait();
    // reference on token 0 .. min(M, 64)
    auto check = [&]() {
      std::vector<float> hw((size_t)M * TOPK); std::vector<int> hi((size_t)M * TOPK);
      q.memcpy(hw.data(), w, hw.size() * 4); q.memcpy(hi.data(), id, hi.size() * 4); q.wait();
      int bad = 0;
      for (int t = 0; t < std::min(M, 256); t++) {
        std::vector<std::pair<float, int>> v(E);
        for (int e = 0; e < E; e++) { float x = (float)hl[(size_t)t * E + e]; v[e] = {1.f / (1.f + std::exp(-x)) + hb[e], e}; }
        std::partial_sort(v.begin(), v.begin() + TOPK, v.end(), [](auto a, auto b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
        float s = 0; for (int k = 0; k < TOPK; k++) s += v[k].first;
        std::vector<int> want(TOPK), got(TOPK);
        for (int k = 0; k < TOPK; k++) { want[k] = v[k].second; got[k] = hi[(size_t)t * TOPK + k]; }
        std::vector<int> ws = want, gs = got; std::sort(ws.begin(), ws.end()); std::sort(gs.begin(), gs.end());
        if (ws != gs) bad++;
        for (int k = 0; k < TOPK; k++) {
          const int e = got[k]; if (e < 0 || e >= E) { bad++; break; }
          float x = (float)hl[(size_t)t * E + e]; float ref = (1.f / (1.f + std::exp(-x)) + hb[e]) / s;
          if (std::fabs(hw[(size_t)t * TOPK + k] - ref) > 1e-4f) { bad++; break; }
        }
      }
      return bad;
    };
    auto time = [&](auto&& launch) {
      std::vector<double> ev;
      for (int i = 0; i < 60; i++) {
        sycl::event e = launch(L[i % NCc]); e.wait();
        if (i >= 10) ev.push_back((e.get_profiling_info<sycl::info::event_profiling::command_end>() - e.get_profiling_info<sycl::info::event_profiling::command_start>()) * 1e-3);
      }
      std::sort(ev.begin(), ev.end()); return ev[ev.size() / 2];
    };
    const double bytes = (double)M * (E * 2 + TOPK * 8);
    auto es = [&](sycl::half* l) { return moe_fused_sigmoid_topk<sycl::half>(q, l, bias, w, id, M); };
    auto ss = [&](sycl::half* l) { return sg_route(q, l, bias, w, id, M); };
    es(L[0]).wait(); const int be = check(); const double te = time(es);
    ss(L[0]).wait(); const int bs = check(); const double ts = time(ss);
    std::printf("RESULT moe_routing M=%d: ESIMD %.2f us (%.0f GB/s, bad %d) | SYCL sub-group %.2f us (%.0f GB/s, bad %d)\n", M, te,
                bytes / te * 1e-3, be, ts, bytes / ts * 1e-3, bs);
    for (auto p : L) sycl::free(p, q); sycl::free(w, q); sycl::free(id, q);
  }
  return 0;
}
