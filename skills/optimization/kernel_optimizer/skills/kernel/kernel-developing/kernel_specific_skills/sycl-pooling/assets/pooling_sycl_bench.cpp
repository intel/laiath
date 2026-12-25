// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// intel-esimd-pooling, plain SYCL (SIMT) version: same semantics as the ESIMD template
// (window start max(i*PS-1,0), WINDOW_SIZE=6, upper clamp to nb-1). One work-item = OPW consecutive
// outputs: one vector load of 4*OPW inputs + two halo elements (L1 hits), then a 4-wide max per output
// plus the halos. Requires nb % (4*OPW) == 0 and np == nb / 4; otherwise falls back to the template.
// Build: icpx -fsycl -O3 -fsycl-targets=spir64_gen -Xs "-device cri" -I$KO_ROOT pooling_sycl_bench.cpp
#include "bench_common.hpp"
#include "skills/kernel/kernel-developing/kernel_specific_skills/intel-esimd-pooling/templates/qk_max_pooling_esimd.cpp"

using bench::h2f;
using sycl::half;
static const char* SKILL = "intel-esimd-pooling-sycl";

template <int OPW, int WG>
sycl::event pool_sycl(sycl::queue& q, const half* in, half* out, int bsz, int seq, int nb, int np) {
  constexpr int IPW = 4 * OPW;
  if (nb % IPW != 0 || np * POOLING_STRIDE != nb) return qk_max_pooling(q, in, out, bsz, seq, nb, np);
  const size_t rows = (size_t)bsz * NUM_KV_HEADS * seq;
  const size_t wpr = nb / IPW, total = rows * wpr;
  const size_t glob = (total + WG - 1) / WG * WG;
  return q.parallel_for(sycl::nd_range<1>(glob, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
    const size_t g = it.get_global_id(0);
    if (g >= total) return;
    const size_t r = g / wpr; const int c = (int)(g % wpr);
    const half* row = in + r * nb;
    const int i0 = c * IPW;
    using V = sycl::vec<uint32_t, IPW / 2>;
    V raw = *reinterpret_cast<const V*>(row + i0);
    const half left = row[i0 > 0 ? i0 - 1 : 0];
    const half right = row[i0 + IPW < nb ? i0 + IPW : nb - 1];
    half x[IPW];
#pragma unroll
    for (int j = 0; j < IPW / 2; j++) {
      const uint32_t w = raw[j];
      x[2 * j] = sycl::bit_cast<half>((uint16_t)(w & 0xffffu));
      x[2 * j + 1] = sycl::bit_cast<half>((uint16_t)(w >> 16));
    }
    using O = sycl::vec<uint16_t, OPW>;
    O res;
#pragma unroll
    for (int o = 0; o < OPW; o++) {
      half m = sycl::fmax(sycl::fmax(x[4 * o], x[4 * o + 1]), sycl::fmax(x[4 * o + 2], x[4 * o + 3]));
      const half l = (o == 0) ? (i0 > 0 ? left : x[4]) : x[4 * o - 1];   // pool 0 window = [0,5]
      const half rr = (o == OPW - 1) ? (i0 + IPW < nb ? right : x[IPW - 1]) : x[4 * o + 4];
      m = sycl::fmax(m, sycl::fmax(l, rr));
      if (i0 == 0 && o == 0) m = sycl::fmax(m, x[5]);
      res[o] = sycl::bit_cast<uint16_t>(m);
    }
    *reinterpret_cast<O*>(out + r * np + i0 / 4) = res;
  });
}

static float ref_impl(const half* row, int nb, int i) {
  int base = std::max(i * POOLING_STRIDE - 1, 0);
  float m = -65504.f;
  for (int w = 0; w < WINDOW_SIZE; w++) m = std::max(m, h2f(row[std::min(base + w, nb - 1)]));
  return m;
}

template <int OPW, int WG>
static void check(sycl::queue& q, int bsz, int seq, int nb, int np) {
  size_t ni = (size_t)bsz * NUM_KV_HEADS * seq * nb, no = (size_t)bsz * NUM_KV_HEADS * seq * np;
  std::vector<half> hi(ni), ho(no);
  bench::fill_uniform(hi, -8.f, 8.f, 11);
  half *I = sycl::malloc_device<half>(ni, q), *O = sycl::malloc_device<half>(no, q);
  q.memcpy(I, hi.data(), ni * 2).wait();
  pool_sycl<OPW, WG>(q, I, O, bsz, seq, nb, np).wait();
  q.memcpy(ho.data(), O, no * 2).wait();
  double max_err = 0;
  for (size_t r = 0; r < (size_t)bsz * NUM_KV_HEADS * seq; r++)
    for (int i = 0; i < np; i++) max_err = std::max(max_err, (double)std::fabs(h2f(ho[r * np + i]) - ref_impl(&hi[r * nb], nb, i)));
  char what[96]; std::snprintf(what, sizeof what, "OPW%d_WG%d_b%d_s%d_nb%d_np%d", OPW, WG, bsz, seq, nb, np);
  bench::print_check(SKILL, what, max_err == 0.0, max_err, "(vs template semantics)");
  sycl::free(I, q); sycl::free(O, q);
}

template <int OPW, int WG>
static void perf(sycl::queue& q, int bsz, int seq, int nb, int np) {
  size_t ni = (size_t)bsz * NUM_KV_HEADS * seq * nb, no = (size_t)bsz * NUM_KV_HEADS * seq * np;
  double bytes = (double)(ni + no) * 2;
  int nc = bench::num_copies((size_t)bytes);   // rotated copies: total working set >> L3
  std::vector<half> hi(ni); bench::fill_uniform(hi, -8.f, 8.f, 12);
  auto I = bench::alloc_copies(q, ni, nc, &hi);
  auto O = bench::alloc_copies<half>(q, no, nc, nullptr);
  double us = bench::time_us1(q, [&](int i) { int c = i % nc; return pool_sycl<OPW, WG>(q, I[c], O[c], bsz, seq, nb, np); });
  char shape[96]; std::snprintf(shape, sizeof shape, "OPW%d_WG%d_b%d_s%d_nb%d_np%d_copies%d", OPW, WG, bsz, seq, nb, np, nc);
  bench::print_result(SKILL, shape, us, bytes, 0, false);
  bench::free_copies(q, I); bench::free_copies(q, O);
}

int main() {
  sycl::queue q = bench::make_queue();
  check<4, 256>(q, 1, 64, 512, 128); check<8, 256>(q, 1, 64, 512, 128); check<8, 128>(q, 2, 16, 2048, 512);
  check<4, 256>(q, 2, 16, 400, 100);
  for (int s : {8192, 32768}) {
    perf<4, 256>(q, 1, s, 512, 128); perf<8, 256>(q, 1, s, 512, 128);
    perf<8, 128>(q, 1, s, 512, 128); perf<8, 512>(q, 1, s, 512, 128);
  }
  perf<8, 256>(q, 1, 8192, 2048, 512); perf<4, 256>(q, 1, 8192, 2048, 512);
  perf<8, 256>(q, 4, 8192, 512, 128); perf<4, 256>(q, 4, 8192, 512, 128);
  return 0;
}
