// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// intel-esimd-pooling v2: same contract/semantics as templates/qk_max_pooling_esimd.cpp
// (window start max(i*PS-1,0), WINDOW_SIZE=6, upper clamp to nb-1), but each thread block-loads a
// contiguous 128-element chunk (32 outputs) instead of 6 gathers per output, then reduces with
// stride-4 selects plus one halo element on each side. Requires num_blocks % 128 == 0 and
// num_pooled == num_blocks / PS (the template's shapes); other shapes fall back to the template.
// Build: icpx -fsycl -O3 -fsycl-targets=spir64_gen -Xs "-device cri -options -doubleGRF" -I$KO_ROOT pooling_v2_bench.cpp
#include "bench_common.hpp"
#include "skills/kernel/kernel-developing/kernel_specific_skills/intel-esimd-pooling/templates/qk_max_pooling_esimd.cpp"

using bench::h2f;
using sycl::half;
static const char* SKILL = "intel-esimd-pooling-v2";

template <int CH, int R = 1>  // CH chunks of 128 inputs per row-slice, R rows per thread; all loads issued first
sycl::event pool_v2(sycl::queue& q, const half* in, half* out, int bsz, int seq, int nb, int np) {
  const size_t rows = (size_t)bsz * NUM_KV_HEADS * seq;
  if (nb % (128 * CH) != 0 || np * POOLING_STRIDE != nb || rows % R != 0) return qk_max_pooling(q, in, out, bsz, seq, nb, np);
  const uint32_t cpr = nb / (128 * CH);
  const uint32_t nthr = (uint32_t)(rows / R) * cpr;
  return q.parallel_for(sycl::nd_range<1>(nthr, 16), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    using namespace sycl::ext::intel::esimd;
    const uint32_t g = (uint32_t)it.get_global_id(0), r0 = (g / cpr) * R, c = g % cpr;
    simd<half, 128 * CH * R> x;
    simd<half, 8 * CH * R> lh, rh;
#pragma unroll
    for (int rr_ = 0; rr_ < R; rr_++) {
      const half* row = in + (size_t)(r0 + rr_) * nb;
#pragma unroll
      for (int k = 0; k < CH; k++) {
        const int i0 = (c * CH + k) * 128, j = rr_ * CH + k;
        x.template select<128, 1>(j * 128) = block_load<half, 128>(row + i0);
        lh.template select<8, 1>(j * 8) = block_load<half, 8>(row + (i0 > 0 ? i0 - 8 : 0));
        rh.template select<8, 1>(j * 8) = block_load<half, 8>(row + (i0 + 128 < nb ? i0 + 128 : i0 + 120));
      }
    }
#pragma unroll
    for (int rr_ = 0; rr_ < R; rr_++) {
      half* orow = out + (size_t)(r0 + rr_) * np;
#pragma unroll
      for (int k = 0; k < CH; k++) {
        const int i0 = (c * CH + k) * 128, j = rr_ * CH + k;
        auto xv = x.template select<128, 1>(j * 128);
        simd<half, 32> a0 = xv.template select<32, 4>(0), a1 = xv.template select<32, 4>(1),
                       a2 = xv.template select<32, 4>(2), a3 = xv.template select<32, 4>(3);
        simd<half, 32> m = max(max(a0, a1), max(a2, a3));
        simd<half, 32> l, rr;
        l.template select<31, 1>(1) = xv.template select<31, 4>(3);   // x[4i-1]
        rr.template select<31, 1>(0) = xv.template select<31, 4>(4);  // x[4i+4]
        l[0] = i0 > 0 ? (half)lh[j * 8 + 7] : (half)xv[4];  // pool 0 window = [0,5]
        rr[31] = i0 + 128 < nb ? (half)rh[j * 8] : (half)xv[127];
        if (i0 == 0) { const half x4 = xv[4], x5 = xv[5]; rr[0] = x5 > x4 ? x5 : x4; }
        m = max(m, max(l, rr));
        block_store<half, 32>(orow + i0 / 4, m);
      }
    }
  });
}

static float ref_impl(const half* row, int nb, int i) {
  int base = std::max(i * POOLING_STRIDE - 1, 0);
  float m = -65504.f;
  for (int w = 0; w < WINDOW_SIZE; w++) m = std::max(m, h2f(row[std::min(base + w, nb - 1)]));
  return m;
}

template <int CH, int R = 1>
static void check(sycl::queue& q, int bsz, int seq, int nb, int np) {
  size_t ni = (size_t)bsz * NUM_KV_HEADS * seq * nb, no = (size_t)bsz * NUM_KV_HEADS * seq * np;
  std::vector<half> hi(ni), ho(no);
  bench::fill_uniform(hi, -8.f, 8.f, 11);
  half *I = sycl::malloc_device<half>(ni, q), *O = sycl::malloc_device<half>(no, q);
  q.memcpy(I, hi.data(), ni * 2).wait();
  pool_v2<CH, R>(q, I, O, bsz, seq, nb, np).wait();
  q.memcpy(ho.data(), O, no * 2).wait();
  double max_err = 0;
  for (size_t r = 0; r < (size_t)bsz * NUM_KV_HEADS * seq; r++)
    for (int i = 0; i < np; i++) max_err = std::max(max_err, (double)std::fabs(h2f(ho[r * np + i]) - ref_impl(&hi[r * nb], nb, i)));
  char what[96]; std::snprintf(what, sizeof what, "CH%d_R%d_b%d_s%d_nb%d_np%d", CH, R, bsz, seq, nb, np);
  bench::print_check(SKILL, what, max_err == 0.0, max_err, "(vs template semantics)");
  sycl::free(I, q); sycl::free(O, q);
}

template <int CH, int R = 1>
static void perf(sycl::queue& q, int bsz, int seq, int nb, int np) {
  size_t ni = (size_t)bsz * NUM_KV_HEADS * seq * nb, no = (size_t)bsz * NUM_KV_HEADS * seq * np;
  double bytes = (double)(ni + no) * 2;
  int nc = bench::num_copies((size_t)bytes);
  std::vector<half> hi(ni); bench::fill_uniform(hi, -8.f, 8.f, 12);
  auto I = bench::alloc_copies(q, ni, nc, &hi);
  auto O = bench::alloc_copies<half>(q, no, nc, nullptr);
  double us = bench::time_us1(q, [&](int i) { int c = i % nc; return pool_v2<CH, R>(q, I[c], O[c], bsz, seq, nb, np); });
  char shape[96]; std::snprintf(shape, sizeof shape, "CH%d_R%d_b%d_s%d_nb%d_np%d_copies%d", CH, R, bsz, seq, nb, np, nc);
  bench::print_result(SKILL, shape, us, bytes, 0, false);
  bench::free_copies(q, I); bench::free_copies(q, O);
}

int main() {
  sycl::queue q = bench::make_queue();
  check<4, 1>(q, 1, 64, 512, 128); check<4, 2>(q, 1, 64, 512, 128); check<2, 4>(q, 2, 16, 2048, 512); check<1, 1>(q, 2, 16, 400, 100);
  perf<4, 1>(q, 1, 8192, 512, 128); perf<4, 2>(q, 1, 8192, 512, 128); perf<2, 2>(q, 1, 8192, 512, 128); perf<2, 4>(q, 1, 8192, 512, 128); perf<1, 4>(q, 1, 8192, 512, 128);
  perf<4, 1>(q, 1, 32768, 512, 128); perf<4, 2>(q, 1, 32768, 512, 128); perf<2, 4>(q, 1, 32768, 512, 128);
  perf<4, 1>(q, 1, 8192, 2048, 512); perf<4, 2>(q, 1, 8192, 2048, 512); perf<8, 1>(q, 1, 8192, 2048, 512);
  perf<4, 2>(q, 4, 8192, 512, 128); perf<2, 4>(q, 4, 8192, 512, 128);
  return 0;
}
